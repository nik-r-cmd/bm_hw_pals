# detect.py

import torch
import cv2
import numpy as np
from model import FusionModel
from preprocess import preprocess

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- LOAD NUMBERS MODEL ----------
num_model = FusionModel(9).to(DEVICE)
num_model.load_state_dict(torch.load("models/numbers.pth", map_location=DEVICE))
num_model.eval()

CLASSES = [str(i) for i in range(1, 10)]


def detect(frame):
    crop, lm, hands = preprocess(frame)

    if crop is None:
        return frame, None, 0.0, None

    img = cv2.resize(crop, (224, 224)) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    lm = torch.tensor(lm.flatten(), dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = num_model(img, lm)
        prob = torch.softmax(out, dim=1)
        conf, pred = torch.max(prob, 1)

    label = CLASSES[pred.item()]
    confidence = conf.item()

    cv2.putText(
        frame,
        f"{label} ({confidence:.2f})",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    return frame, label, confidence, None