# path: train_alphabets.py

import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import ISLDataset
from model import FusionModel
from loss import FocalLabelSmoothing

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4


def load_data(root):
    paths, labels = [], []
    classes = sorted(os.listdir(root))

    classes = [c for c in classes if c.isalpha()]  # ONLY alphabets

    class_to_idx = {c: i for i, c in enumerate(classes)}

    for c in classes:
        folder = os.path.join(root, c)
        for img in os.listdir(folder):
            paths.append(os.path.join(folder, img))
            labels.append(class_to_idx[c])

    return paths, labels, classes


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for img, lm, y in loader:
            img, lm, y = img.to(DEVICE), lm.to(DEVICE), y.to(DEVICE)
            out = model(img, lm)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return correct / total


def train():
    paths, labels, classes = load_data("data/isl")

    Xtr, Xv, ytr, yv = train_test_split(
        paths, labels, test_size=0.2, stratify=labels
    )

    train_ds = ISLDataset(Xtr, ytr)
    val_ds = ISLDataset(Xv, yv)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = FusionModel(len(classes)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = FocalLabelSmoothing()

    best_acc = 0

    for epoch in range(EPOCHS):
        model.train()
        losses = []

        for img, lm, y in tqdm(train_dl):
            img, lm, y = img.to(DEVICE), lm.to(DEVICE), y.to(DEVICE)

            out = model(img, lm)
            loss = criterion(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        val_acc = evaluate(model, val_dl)

        print(f"Epoch {epoch} | Loss: {np.mean(losses):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "models/alphabets.pth")

    print("Training complete. Best Acc:", best_acc)


if __name__ == "__main__":
    train()