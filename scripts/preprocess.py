"""Wycinanie początku klipów i zapis klatek gotowych do treningu.

Użycie:
    python scripts/preprocess.py frames --data-dir <folder z filmami> --output-dir <folder>
    python scripts/preprocess.py stats --output-dir <folder>

frames: dla każdego klipu z splits.csv (wynik audit_and_split.py) czyta cały
film (albo tylko pierwsze --window sekund, jeśli podano), wybiera --frames klatek
rozłożonych równomiernie w czasie, zamienia BGR na RGB, skaluje do --size x --size
i zapisuje jako uint8
(T, H, W, C) w pliku .npy. Zapisane są całe liczby 0-255, a nie znormalizowane
floaty: plik jest 4 razy mniejszy, a skalowanie do (0, 1) i standaryzację robi
normalize_clip() przy wczytywaniu. Dzięki temu zmiana średniej i odchylenia
(np. pod inny model) nie wymaga ponownego dekodowania filmów, a augmentacje
działają na zwykłych obrazach.

stats: liczy średnią i odchylenie każdego kanału RGB na zbiorze train (tylko
train, żeby val/test nie wpływały na trening) i zapisuje je w stats.json.
Przydatne przy treningu od zera; model wstępnie wytrenowany powinien dostać
średnią i odchylenie, z którymi był trenowany.

Domyślne wartości pochodzą ze zmiennych środowiskowych:
    SKATING_DATA_DIR          folder z filmami (ścieżki w splits.csv są względem niego)
    SKATING_OUTPUT_DIR        folder z splits.csv
    SKATING_PREPROCESSED_DIR  folder na klatki, index.csv i stats.json

Przerwane przetwarzanie jest wznawiane: gotowe pliki .npy są pomijane, o ile
ustawienia w preprocess_config.json się nie zmieniły. Oryginalne filmy są
tylko czytane.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from audit_and_split import CLASSES, read_csv, write_csv

INDEX_FIELDS = [
    "path", "video", "label", "label_id", "split", "fps", "window_frames", "short_clip",
]
RESIZE_MODES = ("crop", "pad", "stretch")
# Średnia i odchylenie ImageNet (RGB, skala 0-1), standard dla modeli z torchvision
# trenowanych na ImageNet. Dla innego modelu trzeba podać jego wartości.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resize_frame(frame, size, mode):
    """Zmienia rozmiar klatki na size x size.

    crop: krótszy bok do size i wycięcie środka (bez zniekształceń, ucina brzegi),
    pad: dłuższy bok do size i czarne pasy (cały kadr, ale mniej pikseli na łyżwiarza),
    stretch: bezpośrednie skalowanie (cały kadr, proporcje zniekształcone).
    """
    height, width = frame.shape[:2]
    if mode == "stretch":
        return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    scale = size / (min(height, width) if mode == "crop" else max(height, width))
    new_w = max(size if mode == "crop" else 1, round(width * scale))
    new_h = max(size if mode == "crop" else 1, round(height * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if mode == "crop":
        top, left = (new_h - size) // 2, (new_w - size) // 2
        return resized[top:top + size, left:left + size]
    canvas = np.zeros((size, size, 3), dtype=frame.dtype)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def sample_indices(available, count):
    """count indeksów rozłożonych równomiernie od pierwszej do ostatniej klatki.

    Gdy klatek jest mniej niż count, niektóre się powtarzają.
    """
    return np.linspace(0, available - 1, count).round().astype(int)


def load_clip(video_path, window_s, num_frames, size, mode):
    """Zwraca (klatki uint8 (T, H, W, 3) w RGB, fps, liczba przeczytanych klatek).

    window_s=None: cały klip, liczba: tylko klatki z czasem < window_s.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("nie można otworzyć pliku")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"błędne fps: {fps}")
        # Klatka i ma czas i / fps; przy oknie bierzemy te z czasem < window_s.
        wanted = math.inf if window_s is None else math.ceil(window_s * fps - 1e-6)
        # Przeczytanych klatek jest zwykle kilka razy więcej, niż zostaje (klipy
        # SkatingVerse mają do ok. 4,5 s); zmniejszamy je od razu, żeby nie trzymać
        # w pamięci pełnej rozdzielczości.
        frames = []
        while len(frames) < wanted:
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(resize_frame(frame, size, mode))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError("brak klatek")
    clip = np.stack([frames[i] for i in sample_indices(len(frames), num_frames)])
    return clip, fps, len(frames)


def normalize_clip(clip, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """uint8 (..., 3) -> float32: najpierw skala (0, 1), potem (x - mean) / std na kanał."""
    clip = clip.astype(np.float32) / 255.0
    return (clip - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)


def output_path(output_dir, row):
    return output_dir / row["split"] / Path(row["path"]).with_suffix(".npy")


def process_row(data_dir, output_dir, row, args):
    """Przetwarza jeden klip i zwraca wiersz index.csv albo (ścieżka, błąd)."""
    target = output_path(output_dir, row)
    try:
        clip, fps, window_frames = load_clip(
            data_dir / row["path"], args.window, args.frames, args.size, args.resize
        )
    except (RuntimeError, cv2.error) as error:
        return None, (row["path"], str(error))
    target.parent.mkdir(parents=True, exist_ok=True)
    # Zapis przez plik tymczasowy, żeby przerwanie nie zostawiło uciętego .npy.
    temporary = target.with_name(target.stem + ".tmp.npy")
    np.save(temporary, clip)
    os.replace(temporary, target)
    return index_row(output_dir, row, fps, window_frames, args), None


def index_row(output_dir, row, fps, window_frames, args):
    # short_clip ma sens tylko przy oknie: klip krótszy niż --window.
    short = args.window is not None and window_frames < math.ceil(args.window * fps - 1e-6)
    return {
        "path": output_path(output_dir, row).relative_to(output_dir).as_posix(),
        "video": row["path"],
        "label": row["label"],
        "label_id": CLASSES.index(row["label"]),
        "split": row["split"],
        "fps": round(fps, 4),
        "window_frames": window_frames,
        "short_clip": int(short),
    }


def check_config(output_dir, config, overwrite):
    """Nie pozwala dopisać klatek z innymi ustawieniami do istniejącego folderu."""
    path = output_dir / "preprocess_config.json"
    if path.exists() and not overwrite:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != config:
            raise SystemExit(
                f"{path} ma inne ustawienia: {saved}\nObecne: {config}\n"
                "Wybierz inny --output-dir albo użyj --overwrite."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def run_frames(args):
    if not args.data_dir:
        raise SystemExit("Podaj --data-dir albo ustaw SKATING_DATA_DIR.")
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Folder z danymi nie istnieje: {data_dir}")
    splits_path = args.splits_dir / "splits.csv"
    if not splits_path.exists():
        raise SystemExit(f"Brak {splits_path}. Najpierw uruchom audit_and_split.py split.")
    if args.frames < 1 or args.size < 1 or (args.window is not None and args.window <= 0):
        raise SystemExit("--frames, --size i --window muszą być dodatnie.")

    output_dir = args.output_dir
    config = {
        "window_s": args.window, "frames": args.frames, "size": args.size,
        "resize": args.resize, "color": "RGB", "dtype": "uint8", "layout": "THWC",
        "splits_csv": str(splits_path),
    }
    check_config(output_dir, config, args.overwrite)

    rows = read_csv(splits_path)
    index_path = output_dir / "index.csv"
    previous = {}
    if index_path.exists() and not args.overwrite:
        previous = {row["video"]: row for row in read_csv(index_path)}
    done, todo = [], []
    for row in rows:
        old = previous.get(row["path"])
        if old and old["split"] == row["split"] and (output_dir / old["path"]).exists():
            done.append(old)
        else:
            todo.append(row)
    if done:
        print(f"Wznawiam, gotowe klipy: {len(done)}")

    results, errors = list(done), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_row, data_dir, output_dir, row, args) for row in todo]
        for number, future in enumerate(as_completed(futures), start=1):
            result, error = future.result()
            if error:
                errors.append(error)
            else:
                results.append(result)
            if number % 100 == 0 or number == len(todo):
                print(f"Przetworzono {number}/{len(todo)}", flush=True)
                # Zapis co 100 klipów, żeby wznowienie po przerwaniu nie liczyło wszystkiego od nowa.
                write_csv(index_path, INDEX_FIELDS, sorted(results, key=lambda r: r["path"]))

    write_csv(index_path, INDEX_FIELDS, sorted(results, key=lambda r: r["path"]))
    print_summary(results, errors, args)
    print(f"\nZapisano: {index_path}")


def print_summary(results, errors, args):
    counts = Counter((row["label"], row["split"]) for row in results)
    print(f"\n{'klasa':<10}{'train':>7}{'val':>7}{'test':>7}")
    for label in CLASSES:
        print(f"{label:<10}" + "".join(f"{counts[label, s]:>7}" for s in ("train", "val", "test")))

    short = [row for row in results if int(row["short_clip"])]
    repeated = sum(int(row["window_frames"]) < args.frames for row in results)
    window_frames = np.array([int(row["window_frames"]) for row in results])
    scope = "w klipie" if args.window is None else f"w oknie {args.window:g} s"
    if window_frames.size:
        print(
            f"\nKlatek {scope}: min {window_frames.min()}, "
            f"mediana {np.median(window_frames):g}, max {window_frames.max()}"
        )
    if args.window is not None:
        print(f"Klipy krótsze niż okno: {len(short)}")
    print(f"Klipy z powtórzonymi klatkami (mniej niż {args.frames} {scope}): {repeated}")
    if errors:
        print(f"Błędy ({len(errors)}), np.:")
        for path, message in errors[:10]:
            print(f"  {path}: {message}")


def run_stats(args):
    index_path = args.output_dir / "index.csv"
    if not index_path.exists():
        raise SystemExit(f"Brak {index_path}. Najpierw uruchom polecenie frames.")
    stats_path = args.output_dir / "stats.json"
    if stats_path.exists() and not args.overwrite:
        raise SystemExit(f"{stats_path} już istnieje. Użyj --overwrite, aby go zastąpić.")
    train = [row for row in read_csv(index_path) if row["split"] == "train"]
    if not train:
        raise SystemExit("W index.csv nie ma klipów train.")

    # Sumy w float64, żeby przy milionach pikseli nie tracić dokładności.
    total = np.zeros(3)
    total_sq = np.zeros(3)
    pixels = 0
    for row in train:
        clip = np.load(args.output_dir / row["path"]).reshape(-1, 3).astype(np.float64) / 255.0
        total += clip.sum(axis=0)
        total_sq += (clip ** 2).sum(axis=0)
        pixels += clip.shape[0]
    mean = total / pixels
    std = np.sqrt(total_sq / pixels - mean ** 2)
    stats = {"mean": mean.round(6).tolist(), "std": std.round(6).tolist(), "train_clips": len(train)}
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Średnia RGB: {stats['mean']}\nOdchylenie RGB: {stats['std']}\nZapisano: {stats_path}")


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output-dir", type=Path, default=os.environ.get("SKATING_PREPROCESSED_DIR"),
        help="folder na klatki (domyślnie SKATING_PREPROCESSED_DIR)",
    )
    common.add_argument("--overwrite", action="store_true", help="zastąp istniejące wyniki")

    parser = argparse.ArgumentParser(description="Preprocessing klipów do treningu")
    commands = parser.add_subparsers(dest="command", required=True)

    frames = commands.add_parser("frames", parents=[common], help="wytnij i zapisz klatki")
    frames.add_argument(
        "--data-dir", default=os.environ.get("SKATING_DATA_DIR"),
        help="folder z filmami (domyślnie SKATING_DATA_DIR)",
    )
    frames.add_argument(
        "--splits-dir", type=Path, default=Path(os.environ.get("SKATING_OUTPUT_DIR", "outputs")),
        help="folder z splits.csv (domyślnie SKATING_OUTPUT_DIR albo outputs)",
    )
    frames.add_argument(
        "--window", type=float, default=None,
        help="tylko początek klipu o tej długości w s (domyślnie cały klip)",
    )
    frames.add_argument("--frames", type=int, default=32, help="liczba klatek na klip")
    frames.add_argument("--size", type=int, default=224, help="bok klatki w pikselach")
    frames.add_argument(
        "--resize", choices=RESIZE_MODES, default="crop",
        help="crop: środek kadru, pad: czarne pasy, stretch: zniekształcenie (domyślnie crop)",
    )
    frames.add_argument("--workers", type=int, default=4, help="liczba wątków")
    frames.set_defaults(run=run_frames)

    stats = commands.add_parser("stats", parents=[common], help="średnia i odchylenie na train")
    stats.set_defaults(run=run_stats)

    args = parser.parse_args()
    if args.output_dir is None:
        parser.error("Podaj --output-dir albo ustaw SKATING_PREPROCESSED_DIR.")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    arguments = parse_args()
    arguments.run(arguments)
