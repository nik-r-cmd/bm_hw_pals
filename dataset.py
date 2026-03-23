# path: dataset.py

import torch
from torch.utils.data import Dataset
import cv2

from preprocess import preprocess


class ISLDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])

        if img is None:
            return self.__getitem__((i + 1) % len(self.paths))

        crop, lm, _ = preprocess(img)

        # retry if bad sample
        if crop is None or lm is None:
            return self.__getitem__((i + 1) % len(self.paths))

        # image tensor
        img = torch.tensor(crop).permute(2, 0, 1).float() / 255.0
        img = (img - 0.5) / 0.5

        # landmarks tensor
        lm = torch.tensor(lm).float()

        # ✅ DEBUG (remove later)
        if lm.shape[0] != 63:
            print("ERROR LM SHAPE:", lm.shape)

        return img, lm, self.labels[i]