"""Modele dla klipów (N, C, T, H, W)."""

import torch.nn as nn


class Baseline3DCNN(nn.Module):
    """Conv3D(32)-BN-ReLU-MaxPool -> Conv3D(64)-BN-ReLU-MaxPool -> GAP -> Dropout -> FC.

    Zwraca logity. Softmax jest częścią nn.CrossEntropyLoss przy treningu
    (log-softmax liczony razem ze stratą jest stabilniejszy numerycznie), a przy
    predykcji prawdopodobieństwa daje torch.softmax(logits, dim=1).
    """

    def __init__(self, num_classes, in_channels=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # bias=False: BatchNorm i tak dodaje własne przesunięcie.
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)  # Global Average Pooling po T, H, W
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


def conv_bn_relu(in_channels, out_channels):
    # bias=False: BatchNorm i tak dodaje własne przesunięcie.
    return [
        nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
    ]


class Deeper3DCNN(nn.Module):
    """Sześć warstw Conv3D w czterech blokach (32, 64, 128x2, 256x2) -> GAP -> Dropout -> FC.

    Ok. 3,4 mln parametrów wobec ok. 58 tys. w Baseline3DCNN. Pierwszy blok zmniejsza
    tylko H i W (pool 1x2x2), żeby nie tracić rozdzielczości czasowej na samym
    początku (jak w C3D, Tran i in. 2015); kolejne zmniejszają też czas.
    Zwraca logity, tak jak Baseline3DCNN.
    """

    def __init__(self, num_classes, in_channels=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            *conv_bn_relu(in_channels, 32),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            *conv_bn_relu(32, 64),
            nn.MaxPool3d(kernel_size=2),
            *conv_bn_relu(64, 128),
            *conv_bn_relu(128, 128),
            nn.MaxPool3d(kernel_size=2),
            *conv_bn_relu(128, 256),
            *conv_bn_relu(256, 256),
            nn.MaxPool3d(kernel_size=2),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


# Nazwa klasy -> klasa; train.py zapisuje nazwę w config.json, evaluate odtwarza z niej model.
MODELS = {model.__name__: model for model in (Baseline3DCNN, Deeper3DCNN)}
