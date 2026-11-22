"""Hand-shape features for ONE still hand (letters). Same idea as the word features:
21 points relative to the wrist, divided by hand size. Left hands are mirrored so every hand
looks like a right hand (works for left- and right-handed signers, mirrored or not)."""
import numpy as np

def hand_features(pts, is_left):
    p = np.asarray(pts, np.float32)[:, :3].copy()          # (21, 3) MediaPipe x, y, z
    if is_left: p[:, 0] = -p[:, 0]
    p -= p[0]                                               # wrist at 0
    size = float(np.linalg.norm(p[9, :2])) + 1e-6           # wrist -> middle-finger knuckle
    p /= size
    tips = [4, 8, 12, 16, 20]
    d = [np.linalg.norm(p[a, :2] - p[b, :2]) for i, a in enumerate(tips) for b in tips[i + 1:]]   # fingertip distances
    return np.concatenate([p.ravel(), np.array(d, np.float32)]).astype(np.float32)               # 63 + 10 = 73 numbers


# ── v2 (20 Nov): extra hints for look-alike letters, computed from the SAME 21 points ──────────────
# U vs R : are the index and middle fingers crossed?   M/N/T/S/A : where is the thumb tip in the fist?
def hints_from_points(p):
    """p: (21, 3) points already wrist-relative, mirrored to right hand and divided by hand size."""
    p = np.asarray(p, np.float32)
    h = []
    # crossing: the order of index/middle TIPS compared with the order of their KNUCKLES (flips sign when crossed)
    tip_dx, base_dx = p[8, 0] - p[12, 0], p[5, 0] - p[9, 0]
    h += [tip_dx, base_dx, tip_dx * np.sign(base_dx), p[8, 2] - p[12, 2]]
    # thumb tip compared with the knuckles of index, middle, ring, little finger (x, y, depth)
    for k in (5, 9, 13, 17):
        h += [p[4, 0] - p[k, 0], p[4, 1] - p[k, 1], p[4, 2] - p[k, 2]]
    # thumb tip compared with the middle joints of index / middle / ring (is it tucked under them?)
    for k in (6, 10, 14):
        h += [float(np.linalg.norm(p[4, :2] - p[k, :2]))]
    return np.array(h, np.float32)                                            # 4 + 12 + 3 = 19 numbers

def hand_features_v2(pts, is_left):
    v = hand_features(pts, is_left)
    return np.concatenate([v, hints_from_points(v[:63].reshape(21, 3))])      # 73 + 19 = 92 numbers

def upgrade_v1_to_v2(X):
    """Turn saved v1 features (73 numbers) into v2 (92) without running MediaPipe again."""
    X = np.asarray(X, np.float32)
    return np.concatenate([X, np.stack([hints_from_points(x[:63].reshape(21, 3)) for x in X])], 1)
