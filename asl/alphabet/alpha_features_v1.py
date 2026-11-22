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
