"""Rozpakowanie zbioru SkatingVerse z Google Drive na dysk lokalny (np. Colab).

Użycie:
    python scripts/prepare_data.py --zip <plik .zip> --extract-dir <folder docelowy> [--splits train]

Domyślne wartości pochodzą ze zmiennych środowiskowych:
    SKATING_RAW_ZIP     ścieżka do archiwum z filmami
    SKATING_EXTRACT_DIR folder, do którego archiwum zostanie rozpakowane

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
from pathlib import Path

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


def split_of(entry_name):
    """Zwraca "train"/"test" dla wpisu leżącego w folderze danej części, inaczej None."""
    for part in Path(entry_name).parts:
        for split, names in SPLIT_FOLDER_NAMES.items():
            if part.lower() in names:
                return split
    return None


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


def prepare(zip_path, extract_dir, splits=("train", "test"), verify_crc=False):
    """Rozpakowuje wybrane części archiwum (jeśli jeszcze nie było) i zwraca słownik split -> folder.

    Zbiór testowy SkatingVerse nie ma etykiet w train.txt, więc do treningu wystarczy
    splits=("train",), co mniej więcej o połowę skraca czas i zajęte miejsce.
    """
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
    }

    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == source:
        print(f"Dane są już rozpakowane w {extract_dir}, pomijam rozpakowanie.")
    else:
        entries = [entry for entry in check_zip(zip_path) if split_of(entry.filename) in splits]
        if not entries:
            raise SystemExit(f"W archiwum nie ma plików z części {splits}.")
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
        "--verify-crc", action="store_true",
        help="przed rozpakowaniem sprawdź sumy kontrolne wszystkich plików (wolne)",
    )
    args = parser.parse_args()
    if args.zip is None or args.extract_dir is None:
        parser.error("Podaj --zip i --extract-dir albo ustaw SKATING_RAW_ZIP i SKATING_EXTRACT_DIR.")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    arguments = parse_args()
    prepare(arguments.zip, arguments.extract_dir, arguments.splits, arguments.verify_crc)
