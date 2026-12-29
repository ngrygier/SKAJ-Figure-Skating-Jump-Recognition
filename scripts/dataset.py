"""Wczytywanie klipów z preprocess.py jako tensorów dla PyTorch.

Jeden klip na dysku to uint8 (T, H, W, C). Conv3d w PyTorch oczekuje (C, T, H, W),
więc ClipDataset przestawia osie, a DataLoader skleja klipy w tensor 5D
(N, C, T, H, W): N klipów w batchu, C = 3 kanały RGB, T klatek, H x W pikseli.

Klipy są czytane z dysku po jednym (cały zbiór 32x224x224 to ok. 29 GB, więcej
niż RAM w Colabie). Średnią i odchylenie do standaryzacji bierze z stats.json
(preprocess.py stats, liczone tylko na train).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from audit_and_split import CLASSES, read_csv
from preprocess import normalize_clip


def load_stats(preprocessed_dir):
    path = Path(preprocessed_dir) / "stats.json"
    if not path.exists():
        raise SystemExit(f"Brak {path}. Najpierw uruchom: python scripts/preprocess.py stats")
    stats = json.loads(path.read_text(encoding="utf-8"))
    return stats["mean"], stats["std"]


class ClipDataset(Dataset):
    """Klipy jednego zbioru (train/val/test) z index.csv.

    frames i size pozwalają zmniejszyć klip przy wczytywaniu (np. 16 klatek 112x112),
    bez ponownego preprocessingu. None oznacza wartość zapisaną na dysku.
    """

    def __init__(self, preprocessed_dir, split, mean, std, frames=None, size=None):
        self.root = Path(preprocessed_dir)
        index_path = self.root / "index.csv"
        if not index_path.exists():
            raise SystemExit(f"Brak {index_path}. Najpierw uruchom: python scripts/preprocess.py frames")
        self.rows = [row for row in read_csv(index_path) if row["split"] == split]
        if not self.rows:
            raise SystemExit(f"W {index_path} nie ma klipów ze zbioru {split}.")
        self.labels = [int(row["label_id"]) for row in self.rows]
        self.mean, self.std = mean, std
        self.frames, self.size = frames, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        clip = np.load(self.root / self.rows[index]["path"])  # uint8 (T, H, W, C)
        if self.frames and self.frames != clip.shape[0]:
            clip = clip[np.linspace(0, clip.shape[0] - 1, self.frames).round().astype(int)]
        clip = torch.from_numpy(normalize_clip(clip, self.mean, self.std))
        clip = clip.permute(3, 0, 1, 2).contiguous()  # (C, T, H, W)
        if self.size and self.size != clip.shape[-1]:
            # Klatki są kwadratowe po preprocessingu; skalujemy tylko H i W, nie czas.
            clip = F.interpolate(clip, size=(self.size, self.size), mode="bilinear",
                                 align_corners=False, antialias=True)
        return clip, self.labels[index]

    def class_counts(self):
        return np.bincount(self.labels, minlength=len(CLASSES))


class BalancedClassSampler(Sampler):
    """Undersampling: w każdej epoce każda klasa daje tyle klipów, ile ma najmniej liczna.

    Klipy liczniejszych klas są losowane bez powtórzeń, w każdej epoce inny podzbiór,
    więc z czasem model widzi wszystkie klipy. Żaden klip nie jest powtarzany.

    Losowanie zależy od seed i numeru epoki (set_epoch), więc po --resume
    kolejne epoki dostają te same próbki co w nieprzerwanym treningu.
    Stosować tylko do train; val i test zostają w naturalnych proporcjach.
    """

    def __init__(self, labels, seed=0):
        labels = np.asarray(labels)
        counts = np.bincount(labels, minlength=len(CLASSES))
        if (counts == 0).any():
            empty = [CLASSES[i] for i in np.flatnonzero(counts == 0)]
            raise SystemExit(f"Brak klipów klas {empty} w zbiorze; nie da się wyrównać klas.")
        self.by_class = [np.flatnonzero(labels == label) for label in range(len(CLASSES))]
        self.per_class = int(counts.min())
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.per_class * len(self.by_class)

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        chosen = [rng.choice(indices, self.per_class, replace=False) for indices in self.by_class]
        return iter(rng.permutation(np.concatenate(chosen)).tolist())
