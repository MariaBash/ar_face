"""Компактная CNN для классификации эмоций на лице (вход 1x48x48, grayscale).
~1.2M параметров: на CPU инференс занимает единицы миллисекунд на лицо."""
import torch.nn as nn


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class EmotionNet(nn.Module):
    def __init__(self, num_classes: int = 7):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 32),     # 48 -> 24
            block(32, 64),    # 24 -> 12
            block(64, 128),   # 12 -> 6
            block(128, 256),  # 6  -> 3
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
