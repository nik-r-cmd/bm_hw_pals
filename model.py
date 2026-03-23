# path: model.py

import torch
import torch.nn as nn
import torchvision.models as models


class FusionModel(nn.Module):
    def __init__(self, n):
        super().__init__()

        base = models.efficientnet_b0(weights="DEFAULT")

        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.img_fc = nn.Linear(1280, 256)

        self.mlp = nn.Sequential(
            nn.Linear(63, 128),  # FIXED
            nn.ReLU(),
            nn.Linear(128, 128)
        )

        self.fc = nn.Linear(256 + 128, n)

    def forward(self, img, lm):
        x1 = self.pool(self.features(img)).view(img.size(0), -1)
        x1 = self.img_fc(x1)

        x2 = self.mlp(lm)

        x = torch.cat([x1, x2], dim=1)
        return self.fc(x)