# detect.py

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

EXPECTED = {
    "1": [0,1,0,0,0],
    "2": [0,1,1,0,0],
    "3": [1,1,1,0,0],
    "4": [0,1,1,1,1],
    "5": [1,1,1,1,1],
    "6": [0,1,1,1,0],
    "7": [0,1,1,0,1],
    "8": [0,1,0,1,1],
    "9": [0,0,1,1,1],
}

TIPS = [4, 8, 12, 16, 20]
PIPS = [3, 6, 10, 14, 18]


def get_finger_state(lm):
    fingers = []

    # thumb
    fingers.append(1 if lm[4][0] > lm[3][0] else 0)

    # other fingers
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        fingers.append(1 if lm[tip][1] < lm[pip][1] else 0)

    return fingers


def compute_confidence(fingers, pattern):
    matches = sum([1 for f, p in zip(fingers, pattern) if f == p])
    return matches / 5.0


def match_number(fingers):
    best_label = "?"
    best_conf = 0.0

    for num, pattern in EXPECTED.items():
        conf = compute_confidence(fingers, pattern)

        if conf > best_conf:
            best_conf = conf
            best_label = num

    return best_label, best_conf


def detect(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return frame, []

    hand_landmarks = result.multi_hand_landmarks[0]

    lm = np.array([[pt.x, pt.y] for pt in hand_landmarks.landmark])

    fingers = get_finger_state(lm)

    label, conf = match_number(fingers)

    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"{label} ({conf:.2f})",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    return frame, [(label, conf)]