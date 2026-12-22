"""Audyt klipów wideo i podział na zbiory train/val/test.

Użycie:
    python scripts/audit_and_split.py audit --data-dir <folder z filmami> --labels <train.txt>
    python scripts/audit_and_split.py split

Dane: zbiór SkatingVerse, czyli folder z filmami i plik train.txt z wierszami
"nazwa_filmu numer_klasy" (numery opisuje configs/class_mapping.txt). Bez
--labels klasa jest nazwą lub numerem podfolderu, w którym leży film.
Liczba obrotów jest pomijana: 1Lutz-4Lutz tworzą klasę lutz. Klipy bez
pojedynczego skoku (piruety, "No Basic", "Sequence") nie wchodzą do zbioru.
Oryginalne pliki wideo są tylko odczytywane.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CLASSES = ("toe_loop", "axel", "lutz", "flip", "loop", "salchow")
NON_JUMPS = {"camelspin", "sitspin", "uprightspin", "nobasic", "sequence"}
DEFAULT_MAPPING = Path(__file__).resolve().parent.parent / "configs" / "class_mapping.txt"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
AUDIT_FIELDS = [
    "path", "label", "source_label", "status", "size_bytes", "sha256", "fps", "width", "height",
    "metadata_frames", "decoded_frames", "duration_s",
]
SPLIT_FIELDS = [
    "path", "label", "source_label", "group", "split", "fps", "decoded_frames", "duration_s",
]

# 20 części po 5%: 14/3/3 daje podział 70/15/15.
N_FOLDS = 20
VAL_FOLDS = {14, 15, 16}
TEST_FOLDS = {17, 18, 19}


def read_mapping(path):
    """Czyta wiersze "nazwa klasy   numer" i zwraca słownik numer -> nazwa."""
    mapping = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*(.+?)\s+(\d+)\s*", line)
        if not match or int(match.group(2)) in mapping:
            raise SystemExit(f"Błędny lub powtórzony wiersz w {path}: {line!r}")
        mapping[int(match.group(2))] = match.group(1)
    return mapping


def normalize_label(name):
    """Zamienia np. "3Toeloop" i "Toe Loop" na "toe_loop", a klasy bez skoku na "non_jump"."""
    compact = re.sub(r"[\s_-]+", "", name).lower()
    if compact in NON_JUMPS:
        return "non_jump"
    jump = re.sub(r"^[1-4]", "", compact)
    for label in CLASSES:
        if jump == label.replace("_", ""):
            return label
    return None


def read_labels(labels_path):
    """Czyta wiersze "nazwa_filmu numer_klasy" i zwraca listę (ścieżka filmu, numer klasy)."""
    raw = []
    for line in labels_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise SystemExit(f"Błędny wiersz w {labels_path}: {line!r}")
        name, label = parts
        # train.txt podaje nazwy bez rozszerzenia.
        path = name if Path(name).suffix.lower() in VIDEO_EXTENSIONS else f"{name}.mp4"
        raw.append((path, label))
    return raw


def find_videos(data_dir, labels_path, mapping):
    """Zwraca posortowaną listę krotek (ścieżka względna, typ skoku, klasa źródłowa)."""
    if labels_path:
        raw = read_labels(labels_path)
    else:
        raw = []
        for path in data_dir.rglob("*"):
            if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file():
                relative = path.relative_to(data_dir)
                folder = relative.parts[0] if len(relative.parts) > 1 else "(brak folderu klasy)"
                raw.append((relative.as_posix(), folder))

    raw = [
        (path, mapping.get(int(name), name) if name.strip().isdecimal() else name.strip())
        for path, name in raw
    ]
    unknown = Counter(name for _, name in raw if normalize_label(name) is None)
    if unknown:
        raise SystemExit(
            f"Nierozpoznane klasy (nazwa: liczba klipów): {dict(unknown)}\n"
            f"Oczekiwane: {', '.join(CLASSES)}. Popraw --data-dir albo użyj --labels."
        )
    repeated = [path for path, n in Counter(path for path, _ in raw).items() if n > 1]
    if repeated:
        raise SystemExit(f"Powtórzone filmy w etykietach, np.: {repeated[:5]}")
    if not raw:
        raise SystemExit(f"Nie znaleziono filmów w {data_dir}")
    skipped = Counter(name for _, name in raw if normalize_label(name) == "non_jump")
    if skipped:
        print(f"Pominięte klasy bez pojedynczego skoku: {dict(skipped)}")
    jumps = [(path, normalize_label(name), name) for path, name in raw]
    return sorted(video for video in jumps if video[1] != "non_jump")


def audit_video(data_dir, relative_path, label, source_label):
    row = dict.fromkeys(AUDIT_FIELDS, "")
    row.update(path=relative_path, label=label, source_label=source_label)
    path = data_dir / relative_path

    try:
        row["size_bytes"] = path.stat().st_size
        with open(path, "rb") as f:
            row["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    except OSError as error:
        row["status"] = f"read_error: {error.strerror}"
        return row

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            row["status"] = "cannot_open"
            return row
        fps = capture.get(cv2.CAP_PROP_FPS)
        row["width"] = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        row["height"] = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        row["metadata_frames"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        # Liczba klatek w metadanych bywa błędna, dlatego liczymy klatki naprawdę.
        decoded = 0
        while capture.grab():
            decoded += 1
    finally:
        capture.release()

    row["decoded_frames"] = decoded
    if decoded == 0:
        row["status"] = "no_frames"
    elif not math.isfinite(fps) or fps <= 0:
        row["status"] = "bad_fps"
    else:
        row["fps"] = round(fps, 4)
        row["duration_s"] = round(decoded / fps, 4)
        row["status"] = "ok"
    return row


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def refuse_overwrite(paths, overwrite):
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise SystemExit(f"Pliki już istnieją: {existing}. Użyj --overwrite, aby je zastąpić.")


def exclude_rows(rows):
    """Odrzuca uszkodzone klipy i identyczne pliki. Zwraca (dobre, odrzucone)."""
    kept, excluded = [], []
    by_hash = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            by_hash[row["sha256"]].append(row)
        else:
            excluded.append({"path": row["path"], "label": row["label"], "reason": row["status"]})

    for copies in by_hash.values():
        if len({row["label"] for row in copies}) > 1:
            # Nie wiadomo, która etykieta jest poprawna, więc odpadają wszystkie kopie.
            rejected, reason = copies, "duplicate_conflicting_labels"
        else:
            kept.append(copies[0])
            rejected, reason = copies[1:], f"duplicate_of: {copies[0]['path']}"
        excluded.extend(
            {"path": row["path"], "label": row["label"], "reason": reason} for row in rejected
        )
    return kept, excluded


def print_audit_summary(rows, window):
    kept, excluded = exclude_rows(rows)
    print(f"\nKlipy: {len(rows)}, poprawne: {len(kept)}, do odrzucenia: {len(excluded)}")
    for reason, count in Counter(row["reason"].split(":")[0] for row in excluded).items():
        print(f"  {reason}: {count}")
    if not kept:
        return

    print(f"\n{'klasa':<10}{'klipy':>7}{'min s':>8}{'mediana':>9}{'max s':>8}{f'< {window:g} s':>8}")
    for label in CLASSES:
        durations = np.array([float(row["duration_s"]) for row in kept if row["label"] == label])
        if durations.size == 0:
            print(f"{label:<10}{0:>7}")
            continue
        print(
            f"{label:<10}{durations.size:>7}{durations.min():>8.2f}{np.median(durations):>9.2f}"
            f"{durations.max():>8.2f}{(durations < window).sum():>8}"
        )

    print("\nKlipy według klasy źródłowej:")
    for source_label, count in sorted(Counter(row["source_label"] for row in kept).items()):
        print(f"  {source_label}: {count}")

    fps = Counter(round(float(row["fps"]), 2) for row in kept)
    sizes = Counter(f"{row['width']}x{row['height']}" for row in kept)
    incomplete = sum(
        int(row["decoded_frames"]) < 0.9 * int(row["metadata_frames"]) for row in kept
    )
    print(f"\nNajczęstsze fps: {fps.most_common(5)}")
    print(f"Najczęstsze rozdzielczości: {sizes.most_common(5)}")
    print(f"Klipy z ponad 10% brakujących klatek względem metadanych: {incomplete}")


def run_audit(args):
    if not args.data_dir:
        raise SystemExit("Podaj --data-dir albo ustaw zmienną SKATING_DATA_DIR.")
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Folder z danymi nie istnieje: {data_dir}")

    output = args.output_dir / "audit.csv"
    partial = args.output_dir / "audit.partial.csv"
    refuse_overwrite([output], args.overwrite)
    videos = find_videos(data_dir, args.labels, read_mapping(args.mapping))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Przerwany audyt (np. rozłączony Colab) jest wznawiany; błędne pliki są sprawdzane ponownie.
    done = []
    if partial.exists() and not args.overwrite:
        wanted = set(videos)
        done = [
            row for row in read_csv(partial)
            if row["status"] == "ok" and row["duration_s"]
            and (row["path"], row["label"], row["source_label"]) in wanted
        ]
        print(f"Wznawiam audyt, gotowe klipy: {len(done)}")
    finished = {row["path"] for row in done}
    todo = [video for video in videos if video[0] not in finished]

    write_csv(partial, AUDIT_FIELDS, done)
    rows = list(done)
    with open(partial, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(audit_video, data_dir, *video) for video in todo]
            for number, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                rows.append(row)
                writer.writerow(row)
                f.flush()
                if number % 100 == 0 or number == len(todo):
                    print(f"Sprawdzono {number}/{len(todo)}", flush=True)

    # Stała kolejność wierszy jest potrzebna do odtwarzalnego podziału.
    rows.sort(key=lambda row: row["path"])
    write_csv(output, AUDIT_FIELDS, rows)
    partial.unlink()
    print_audit_summary(rows, args.window)
    print(f"\nZapisano: {output}")


def assign_groups(rows, group_regex):
    if not group_regex:
        for row in rows:
            row["group"] = row["path"]
        return
    pattern = re.compile(group_regex)
    if pattern.groups < 1:
        raise SystemExit("--group-regex musi zawierać grupę w nawiasach, np. '^([^_]+)_'")
    unmatched = []
    for row in rows:
        match = pattern.search(Path(row["path"]).stem)
        if match and match.group(1):
            row["group"] = match.group(1)
        else:
            unmatched.append(row["path"])
    if unmatched:
        raise SystemExit(
            f"--group-regex nie pasuje do {len(unmatched)} nazw, np.: {unmatched[:5]}"
        )


def run_split(args):
    audit_path = args.output_dir / "audit.csv"
    if not audit_path.exists():
        raise SystemExit(f"Brak {audit_path}. Najpierw uruchom polecenie audit.")
    split_path = args.output_dir / "splits.csv"
    excluded_path = args.output_dir / "excluded.csv"
    config_path = args.output_dir / "split_config.json"
    refuse_overwrite([split_path, excluded_path, config_path], args.overwrite)

    rows, excluded = exclude_rows(read_csv(audit_path))
    assign_groups(rows, args.group_regex)

    labels = [row["label"] for row in rows]
    groups = [row["group"] for row in rows] if args.group_regex else None
    groups_per_class = {
        label: len({row["group"] for row in rows if row["label"] == label}) for label in CLASSES
    }
    too_small = {label: n for label, n in groups_per_class.items() if n < N_FOLDS}
    if too_small:
        raise SystemExit(f"Każda klasa musi mieć co najmniej {N_FOLDS} grup, a jest: {too_small}")

    splitter_class = StratifiedGroupKFold if args.group_regex else StratifiedKFold
    splitter = splitter_class(n_splits=N_FOLDS, shuffle=True, random_state=args.seed)
    for fold, (_, indices) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
        split = "val" if fold in VAL_FOLDS else "test" if fold in TEST_FOLDS else "train"
        for index in indices:
            rows[index]["split"] = split

    splits_of_group = defaultdict(set)
    for row in rows:
        splits_of_group[row["group"]].add(row["split"])
    if any(len(splits) > 1 for splits in splits_of_group.values()):
        raise RuntimeError("Ta sama grupa trafiła do więcej niż jednego zbioru.")

    write_csv(split_path, SPLIT_FIELDS, [{key: row[key] for key in SPLIT_FIELDS} for row in rows])
    write_csv(excluded_path, ["path", "label", "reason"], excluded)
    config = {
        "seed": args.seed,
        "group_regex": args.group_regex,
        "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    counts = Counter((row["label"], row["split"]) for row in rows)
    print(f"{'klasa':<10}{'train':>7}{'val':>7}{'test':>7}")
    for label in CLASSES:
        print(f"{label:<10}" + "".join(f"{counts[label, s]:>7}" for s in ("train", "val", "test")))
    totals = Counter(row["split"] for row in rows)
    print(f"{'RAZEM':<10}" + "".join(f"{totals[s]:>7}" for s in ("train", "val", "test")))
    print(f"\nGrupy: {len(splits_of_group)}, odrzucone klipy: {len(excluded)}")
    if not args.group_regex:
        print("UWAGA: podział bez grupowania, ten sam zawodnik może być w kilku zbiorach.")
    print(f"Zapisano: {split_path}")


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output-dir", type=Path, default=Path(os.environ.get("SKATING_OUTPUT_DIR", "outputs")),
        help="folder wynikowy (domyślnie SKATING_OUTPUT_DIR albo outputs)",
    )
    common.add_argument("--overwrite", action="store_true", help="zastąp istniejące wyniki")

    parser = argparse.ArgumentParser(description="Audyt klipów i podział train/val/test")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit", parents=[common], help="sprawdź pliki wideo")
    audit.add_argument(
        "--data-dir", default=os.environ.get("SKATING_DATA_DIR"),
        help="folder z danymi (domyślnie SKATING_DATA_DIR)",
    )
    audit.add_argument("--labels", type=Path, help="plik z wierszami: nazwa_filmu numer_klasy")
    audit.add_argument(
        "--mapping", type=Path, default=DEFAULT_MAPPING, help="plik z nazwami i numerami klas"
    )
    audit.add_argument("--window", type=float, default=2.0, help="okno wybicia w sekundach")
    audit.add_argument("--workers", type=int, default=4, help="liczba wątków")
    audit.set_defaults(run=run_audit)

    split = commands.add_parser("split", parents=[common], help="podziel dane 70/15/15")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument(
        "--group-regex",
        help="wyrażenie wyciągające z nazwy pliku zawodnika lub zawody, np. '^([^_]+)_'",
    )
    split.set_defaults(run=run_split)
    return parser.parse_args()


if __name__ == "__main__":
    # Konsola Windows może nie obsługiwać polskich znaków w domyślnym kodowaniu.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    arguments = parse_args()
    arguments.run(arguments)
