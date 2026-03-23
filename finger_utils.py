import numpy as np

def compute_angles(lm):
    tips = [4,8,12,16,20]
    base = [2,5,9,13,17]

    angles = []
    for t,b in zip(tips,base):
        dx = lm[t][0] - lm[b][0]
        dy = lm[t][1] - lm[b][1]
        angles.append(np.arctan2(dy,dx))
    return np.array(angles)

def compute_lengths(lm):
    tips = [4,8,12,16,20]
    base = [2,5,9,13,17]

    return np.array([
        np.linalg.norm(lm[t]-lm[b]) for t,b in zip(tips,base)
    ])

def finger_scores(current, ideal):
    ang_err = np.abs(current[0] - ideal[0])
    len_err = np.abs(current[1] - ideal[1])
    return ang_err + len_err