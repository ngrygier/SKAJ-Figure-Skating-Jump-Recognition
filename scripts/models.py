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
