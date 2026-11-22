"""
asl_features.py - turn one clip's landmarks into a fixed-length feature vector.

Same code is used in training and (later) in the live app, so they cannot drift.

Per frame, for each of 2 hands (slot 0 = MediaPipe 'Right', slot 1 = 'Left'):
  * 21 (x, y) points relative to that hand's wrist, divided by hand size
    (wrist -> middle-finger knuckle). Removes camera distance and resolution.
  * wrist position relative to the first visible wrist, in hand-size units
    (the movement path of the sign).
  * 1 presence flag (hand seen or not).
The clip is trimmed to the frames where a hand is visible and resampled to
T_STEPS time steps, which removes differences in fps and signing speed.
"""
import numpy as np

PER_HAND = 42 + 2 + 1


def _hand(h):
    xy = h[:, :2] - h[0, :2]
    size = float(np.linalg.norm(xy[9])) + 1e-6
    return (xy / size).ravel(), h[0, :2], size


def clip_features(lm, present, t_steps=16, mirror=False):
    """lm: (T, 2, 21, 3) MediaPipe coords in [0,1]; present: (T, 2). Returns 1-D float32 vector or None."""
    lm = np.asarray(lm, np.float32); present = np.asarray(present, np.float32)
    if mirror:                                   # left/right mirror (augmentation only)
        lm = lm.copy()
        lm[..., 0] = np.where(present[..., None] > 0, 1 - lm[..., 0], 0)
        lm, present = lm[:, ::-1], present[:, ::-1]
    seen = np.where(present.max(1) > 0)[0]
    if len(seen) == 0:
        return None
    lm, present = lm[seen[0]:seen[-1] + 1], present[seen[0]:seen[-1] + 1]
    sizes = [_hand(lm[i, s])[2] for i in range(len(present)) for s in range(2) if present[i, s]]
    S = float(np.median(sizes))
    i0 = int(np.where(present.max(1) > 0)[0][0]); s0 = int(np.argmax(present[i0]))
    ref = lm[i0, s0, 0, :2]
    idx = np.linspace(0, len(present) - 1, t_steps).round().astype(int)
    rows = []
    for i in idx:
        v = []
        for s in range(2):
            if present[i, s]:
                shape, wrist, _ = _hand(lm[i, s])
                v += list(shape) + list((wrist - ref) / S) + [1.0]
            else:
                v += [0.0] * PER_HAND
        rows.append(v)
    rows = np.array(rows, np.float32)                             # (t_steps, 90)
    vel = np.diff(rows, axis=0, prepend=rows[:1])                 # wrist velocities of both hands
    return np.concatenate([rows.ravel(), vel[:, [42, 43, 42 + PER_HAND, 43 + PER_HAND]].ravel()]).astype(np.float32)


def feature_size(t_steps=16):
    return t_steps * 2 * PER_HAND + t_steps * 4
