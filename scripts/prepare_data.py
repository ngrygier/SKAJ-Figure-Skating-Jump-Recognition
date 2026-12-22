"""Rozpakowanie zbioru SkatingVerse z Google Drive na dysk lokalny (np. Colab).

Użycie:
    python scripts/prepare_data.py --zip <plik .zip> --summary --labels <train.txt>
    python scripts/prepare_data.py --zip <plik .zip> --extract-dir <folder docelowy> \
        [--splits train] [--only-jumps --labels <train.txt>]

Domyślne wartości pochodzą ze zmiennych środowiskowych:
    SKATING_RAW_ZIP     ścieżka do archiwum z filmami
    SKATING_EXTRACT_DIR folder, do którego archiwum zostanie rozpakowane
    SKATING_LABELS      plik z etykietami (train.txt)

--summary czyta tylko spis plików archiwum i wypisuje liczbę klipów oraz rozmiar
dla każdej klasy, bez rozpakowywania. --only-jumps rozpakowuje z części train
tylko klipy, które audit_and_split.py zostawia w zbiorze (pojedyncze skoki);
klasyfikacja etykiet pochodzi z tego samego skryptu, więc oba działają spójnie.

Archiwum jest tylko czytane, nic na Google Drive nie jest zmieniane. Rozpakowanie
odbywa się na dysk lokalny maszyny, bo czytanie tysięcy małych plików wideo
bezpośrednio z zamontowanego Drive jest bardzo wolne. Po udanym rozpakowaniu
zapisywany jest plik-znacznik, więc ponowne uruchomienie w tej samej sesji nie
rozpakowuje danych drugi raz. Na końcu wypisywane są foldery z filmami
treningowymi i testowymi, które można przekazać do audit_and_split.py.
"""

import argparse
import json
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from audit_and_split import DEFAULT_MAPPING, find_videos, normalize_label, read_labels, read_mapping

MARKER_NAME = ".extracted.json"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
# README zbioru podaje nazwy "train_vedios" i "test_vedios" (z literówką), więc
# akceptujemy obie pisownie.
SPLIT_FOLDER_NAMES = {
    "train": {"train_vedios", "train_videos"},
    "test": {"test_vedios", "test_videos"},
}
# Zapas wolnego miejsca ponad rozmiar rozpakowanych danych.
FREE_SPACE_MARGIN = 1.05


def check_zip(zip_path):
    """Sprawdza, czy plik jest kompletnym archiwum ZIP, i zwraca listę jego wpisów."""
    if not zip_path.is_file():
        raise SystemExit(f"Nie znaleziono archiwum: {zip_path}")
    if zip_path.suffix.lower() != ".zip":
        print(
            f"UWAGA: plik nie ma rozszerzenia .zip ({zip_path.name}). Końcówka "
            "'.incomplete' zwykle oznacza przerwane pobieranie lub wysyłanie."
        )
    # is_zipfile szuka katalogu centralnego na końcu pliku, którego brakuje
    # w archiwum uciętym w trakcie pobierania.
    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(
            f"{zip_path} nie jest kompletnym archiwum ZIP (brak katalogu centralnego). "
            f"Rozmiar pliku: {zip_path.stat().st_size / 1e6:.1f} MB. "
            "Najpewniej plik jest ucięty: pobierz zbiór ponownie i wgraj pełne archiwum."
        )
    with zipfile.ZipFile(zip_path) as archive:
        return archive.infolist()


def locate(entry_name):
    """Zwraca (część, ścieżka względem folderu części) albo (None, None) dla innych wpisów."""
    parts = Path(entry_name).parts
    for index, part in enumerate(parts):
        for split, names in SPLIT_FOLDER_NAMES.items():
            if part.lower() in names:
                return split, Path(*parts[index + 1:]).as_posix() if parts[index + 1:] else ""
    return None, None


def train_sizes(entries):
    """Słownik: ścieżka filmu względem folderu train -> rozmiar po rozpakowaniu."""
    sizes = {}
    for entry in entries:
        split, relative = locate(entry.filename)
        if split == "train" and not entry.is_dir() and relative:
            sizes[relative] = entry.file_size
    return sizes


def jump_paths(labels_path, mapping_path):
    """Ścieżki klipów ze skokami, tak jak wybiera je audit_and_split.py."""
    return {path for path, _, _ in find_videos(None, Path(labels_path), read_mapping(Path(mapping_path)))}


def summarize(zip_path, labels_path, mapping_path=DEFAULT_MAPPING):
    """Wypisuje liczbę klipów i rozmiar każdej klasy bez rozpakowywania archiwum."""
    entries = check_zip(Path(zip_path))
    sizes = train_sizes(entries)
    mapping = read_mapping(Path(mapping_path))
    labels = read_labels(Path(labels_path))

    clips, total = defaultdict(int), defaultdict(int)
    missing = 0
    for path, number in labels:
        name = mapping.get(int(number), number) if number.isdecimal() else number
        if path not in sizes:
            missing += 1
            continue
        clips[name] += 1
        total[name] += sizes[path]

    print(f"{'klasa źródłowa':<16}{'typ':<10}{'klipy':>7}{'GB':>8}")
    group_bytes = defaultdict(int)
    for name in sorted(total, key=total.get, reverse=True):
        kind = normalize_label(name) or "?"
        group_bytes["skoki" if kind not in ("non_jump", "?") else kind] += total[name]
        print(f"{name:<16}{kind:<10}{clips[name]:>7}{total[name] / 1e9:>8.2f}")

    labelled = {path for path, _ in labels}
    unlabelled = sum(size for path, size in sizes.items() if path not in labelled)
    test = sum(e.file_size for e in entries if locate(e.filename)[0] == "test")
    print(f"\nSkoki (do rozpakowania z --only-jumps): {group_bytes['skoki'] / 1e9:.2f} GB")
    print(f"Klasy bez skoku: {group_bytes['non_jump'] / 1e9:.2f} GB")
    print(f"Część test (bez etykiet): {test / 1e9:.2f} GB")
    print(f"Pliki train bez etykiety: {unlabelled / 1e9:.2f} GB")
    print(f"Całe archiwum po rozpakowaniu: {sum(e.file_size for e in entries) / 1e9:.2f} GB")
    if missing:
        print(f"UWAGA: {missing} klipów z {labels_path} nie ma w archiwum.")


def check_free_space(entries, extract_dir):
    needed = sum(entry.file_size for entry in entries)
    extract_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(extract_dir).free
    print(f"Rozmiar po rozpakowaniu: {needed / 1e9:.2f} GB, wolne miejsce: {free / 1e9:.2f} GB")
    if needed * FREE_SPACE_MARGIN > free:
        raise SystemExit("Za mało miejsca na dysku do rozpakowania archiwum.")


def find_split_dirs(extract_dir):
    """Szuka folderów z filmami treningowymi i testowymi w rozpakowanych danych."""
    found = {}
    for path in sorted(extract_dir.rglob("*")):
        if not path.is_dir():
            continue
        for split, names in SPLIT_FOLDER_NAMES.items():
            if path.name.lower() in names:
                if split in found:
                    raise SystemExit(f"Kilka folderów dla '{split}': {found[split]} i {path}")
                found[split] = path
    return found


def count_videos(folder):
    return sum(1 for path in folder.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS)


def prepare(
    zip_path, extract_dir, splits=("train", "test"), verify_crc=False,
    only_jumps=False, labels_path=None, mapping_path=DEFAULT_MAPPING,
):
    """Rozpakowuje wybrane części archiwum (jeśli jeszcze nie było) i zwraca słownik split -> folder.

    Zbiór testowy SkatingVerse nie ma etykiet w train.txt, więc do treningu wystarczy
    splits=("train",). only_jumps=True zostawia z części train tylko klipy ze skokami
    (wymaga labels_path); część test, jeśli wybrana, jest rozpakowywana w całości.
    """
    if only_jumps and labels_path is None:
        raise SystemExit("--only-jumps wymaga pliku z etykietami (--labels albo SKATING_LABELS).")
    zip_path, extract_dir = Path(zip_path), Path(extract_dir)
    splits = sorted(set(splits))
    unknown = set(splits) - set(SPLIT_FOLDER_NAMES)
    if unknown:
        raise SystemExit(f"Nieznane części: {sorted(unknown)}. Dozwolone: {sorted(SPLIT_FOLDER_NAMES)}")
    marker = extract_dir / MARKER_NAME
    source = {
        "zip": str(zip_path),
        "size_bytes": zip_path.stat().st_size if zip_path.exists() else None,
        "splits": splits,
        "only_jumps": only_jumps,
    }

    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == source:
        print(f"Dane są już rozpakowane w {extract_dir}, pomijam rozpakowanie.")
    else:
        entries = [entry for entry in check_zip(zip_path) if locate(entry.filename)[0] in splits]
        if only_jumps:
            wanted = jump_paths(labels_path, mapping_path)
            entries = [
                entry for entry in entries
                if locate(entry.filename)[0] != "train" or locate(entry.filename)[1] in wanted
            ]
            found = {
                locate(entry.filename)[1] for entry in entries
                if locate(entry.filename)[0] == "train"
            }
            absent = len(wanted - found)
            print(f"Klipy ze skokami: {len(wanted)}, w archiwum: {len(wanted) - absent}")
            if absent:
                print(f"UWAGA: {absent} klipów ze skokami z pliku etykiet nie ma w archiwum.")
        if not entries:
            raise SystemExit(f"W archiwum nie ma plików do rozpakowania z części {splits}.")
        check_free_space(entries, extract_dir)
        with zipfile.ZipFile(zip_path) as archive:
            if verify_crc:
                # Czyta całe archiwum, więc przy dużym pliku trwa długo.
                broken = archive.testzip()
                if broken:
                    raise SystemExit(f"Uszkodzony plik w archiwum: {broken}")
            print(f"Rozpakowuję {len(entries)} wpisów do {extract_dir} ...")
            archive.extractall(extract_dir, members=entries)
        marker.write_text(json.dumps(source), encoding="utf-8")

    split_dirs = find_split_dirs(extract_dir)
    missing = set(splits) - set(split_dirs)
    if missing:
        raise SystemExit(
            f"Nie znaleziono folderów {sorted(missing)} w {extract_dir}. "
            "Sprawdź strukturę archiwum."
        )
    for split, folder in split_dirs.items():
        print(f"{split}: {folder} ({count_videos(folder)} filmów)")
    return split_dirs


def parse_args():
    parser = argparse.ArgumentParser(description="Rozpakowanie zbioru SkatingVerse")
    parser.add_argument(
        "--zip", type=Path, default=os.environ.get("SKATING_RAW_ZIP"),
        help="archiwum z filmami (domyślnie SKATING_RAW_ZIP)",
    )
    parser.add_argument(
        "--extract-dir", type=Path, default=os.environ.get("SKATING_EXTRACT_DIR"),
        help="folder docelowy na dysku lokalnym (domyślnie SKATING_EXTRACT_DIR)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "test"], choices=sorted(SPLIT_FOLDER_NAMES),
        help="które części rozpakować (domyślnie obie)",
    )
    parser.add_argument(
        "--labels", type=Path, default=os.environ.get("SKATING_LABELS"),
        help="plik z etykietami train.txt (domyślnie SKATING_LABELS)",
    )
    parser.add_argument(
        "--mapping", type=Path, default=DEFAULT_MAPPING, help="plik z nazwami i numerami klas"
    )
    parser.add_argument(
        "--only-jumps", action="store_true",
        help="z części train rozpakuj tylko klipy z pojedynczymi skokami",
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="tylko wypisz liczbę klipów i rozmiar każdej klasy, bez rozpakowywania",
    )
    parser.add_argument(
        "--verify-crc", action="store_true",
        help="przed rozpakowaniem sprawdź sumy kontrolne wszystkich plików (wolne)",
    )
    args = parser.parse_args()
    if args.zip is None:
        parser.error("Podaj --zip albo ustaw SKATING_RAW_ZIP.")
    if args.summary and args.labels is None:
        parser.error("--summary wymaga --labels albo SKATING_LABELS.")
    if not args.summary and args.extract_dir is None:
        parser.error("Podaj --extract-dir albo ustaw SKATING_EXTRACT_DIR.")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    arguments = parse_args()
    if arguments.summary:
        summarize(arguments.zip, arguments.labels, arguments.mapping)
    else:
        prepare(
            arguments.zip, arguments.extract_dir, arguments.splits, arguments.verify_crc,
            arguments.only_jumps, arguments.labels, arguments.mapping,
        )
