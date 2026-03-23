# detect.py

import torch
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from model import FusionModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- MEDIAPIPE ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------- SMOOTHING ----------
buffer = deque(maxlen=5)

# ---------- MODEL ----------
num_model = FusionModel(9).to(DEVICE)
num_model.load_state_dict(torch.load("models/numbers.pth", map_location=DEVICE))
num_model.eval()

CLASSES = [str(i) for i in range(1, 10)]

# ---------- FINGER MAP ----------
FINGERS = {
    "Left": {
        0: [1,2,3,4],
        1: [5,6,7,8],
        2: [9,10,11,12],
        3: [13,14,15,16],
        4: [17,18,19,20]
    },
    "Right": {
        5: [1,2,3,4],
        6: [5,6,7,8],
        7: [9,10,11,12],
        8: [13,14,15,16],
        9: [17,18,19,20]
    }
}


def preprocess(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return []

    outputs = []
    h, w, _ = frame.shape

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks,
        result.multi_handedness
    ):
        hand_label = handedness.classification[0].label

        lm = []
        for pt in hand_landmarks.landmark:
            lm.append([pt.x, pt.y, pt.z])
        lm = np.array(lm)

        x_list = [pt.x for pt in hand_landmarks.landmark]
        y_list = [pt.y for pt in hand_landmarks.landmark]

        x_min, x_max = int(min(x_list) * w), int(max(x_list) * w)
        y_min, y_max = int(min(y_list) * h), int(max(y_list) * h)

        pad = 20
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(w, x_max + pad)
        y_max = min(h, y_max + pad)

        crop = frame[y_min:y_max, x_min:x_max]

        outputs.append((crop, lm, hand_landmarks, hand_label))

    return outputs


def compute_bad_finger(lm, hand_label):
    lm = lm - np.mean(lm, axis=0)
    finger_map = FINGERS[hand_label]

    scores = {}

    for finger_id, points in finger_map.items():
        pts = lm[points]
        deviation = np.linalg.norm(pts - np.mean(pts, axis=0))
        scores[finger_id] = deviation

    return max(scores, key=scores.get)


def detect(frame):
    processed = preprocess(frame)

    if len(processed) == 0:
        return frame, []

    outputs = []

    for crop, lm, hand_landmarks, hand_label in processed:

        # ---------- IMAGE ----------
        img = cv2.resize(crop, (224, 224)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # ---------- LANDMARK ----------
        lm_norm = lm - np.mean(lm, axis=0)
        lm_norm = lm_norm / (np.std(lm_norm) + 1e-6)
        lm_tensor = torch.tensor(lm_norm.flatten(), dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # ---------- MODEL ----------
        with torch.no_grad():
            out = num_model(img, lm_tensor)

            temperature = 0.5
            prob = torch.softmax(out / temperature, dim=1)
            conf, pred = torch.max(prob, 1)

        buffer.append((pred.item(), conf.item()))

        preds = [p for p, _ in buffer]
        confs = [c for _, c in buffer]

        final_pred = max(set(preds), key=preds.count)
        final_conf = sum(confs) / len(confs)

        label = CLASSES[final_pred]

        # ---------- BAD FINGER ----------
        bad_finger = compute_bad_finger(lm, hand_label)

        # ---------- DRAW ----------
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cx = int(hand_landmarks.landmark[0].x * frame.shape[1])
        cy = int(hand_landmarks.landmark[0].y * frame.shape[0])

        cv2.putText(frame, f"{label} ({final_conf:.2f})",
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.putText(frame, f"Bad: {bad_finger}",
                    (cx, cy + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        outputs.append((label, final_conf, bad_finger))

    return frame, outputs