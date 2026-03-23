# path: preprocess.py

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

def preprocess(img):
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    res = mp_hands.process(rgb)

    if not res.multi_hand_landmarks:
        return None, None, None

    hand = res.multi_hand_landmarks[0]

    h, w, _ = img.shape

    xs = [lm.x for lm in hand.landmark]
    ys = [lm.y for lm in hand.landmark]

    xmin, xmax = int(min(xs)*w), int(max(xs)*w)
    ymin, ymax = int(min(ys)*h), int(max(ys)*h)

    crop = img[ymin:ymax, xmin:xmax]

    if crop.size == 0:
        return None, None, None

    crop = cv2.resize(crop, (224, 224))

    # ✅ FIXED: 63 landmarks
    lm = []
    for p in hand.landmark:
        lm.extend([p.x, p.y, p.z])

    lm = np.array(lm, dtype=np.float32)

    # ✅ HARD CHECK
    if lm.shape[0] != 63:
        return None, None, None

    return crop, lm, hand