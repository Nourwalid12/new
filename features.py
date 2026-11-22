"""
features.py — single source of truth for sequence feature extraction.

The math here is copied UNCHANGED from collect_sequence_data.py / app.py /
import_video_dataset.py so that recordings, imported videos and live
prediction all produce the same 144-feature vector.

Per frame : (norm_42, wrist_x, wrist_y)
    norm_42 = (x, y) of the 21 landmarks relative to the wrist
Per window: 20 frames -> 144 features
    8 wrist-trajectory + 42 start shape + 42 end shape + 42 mean shape
    + 10 fingertip displacements
"""
import math

SEQ_LEN = 20
TIP_IDS = [4, 8, 12, 16, 20]


def landmarks_to_seq_entry(hand_landmarks):
    """MediaPipe hand -> (norm_42, wrist_x, wrist_y)."""
    lm = hand_landmarks.landmark
    return xyz_to_seq_entry([(p.x, p.y) for p in lm])


def xyz_to_seq_entry(points):
    """List of 21 (x, y[, z]) -> (norm_42, wrist_x, wrist_y). Used when replaying raw samples."""
    base_x, base_y = points[0][0], points[0][1]
    norm = [v for p in points for v in (p[0] - base_x, p[1] - base_y)]
    return norm, base_x, base_y


def sequence_to_features(frames):
    """20 x (norm_42, wx, wy) -> 144 features. Identical to app.buffer_to_features."""
    norm_frames = [f[0] for f in frames]
    wrists_x    = [f[1] for f in frames]
    wrists_y    = [f[2] for f in frames]
    n = len(frames)

    total_dx = wrists_x[-1] - wrists_x[0]
    total_dy = wrists_y[-1] - wrists_y[0]
    path_len = sum(math.hypot(wrists_x[i] - wrists_x[i - 1], wrists_y[i] - wrists_y[i - 1])
                   for i in range(1, n))
    angle  = math.atan2(total_dy, total_dx) / math.pi
    mean_x = sum(wrists_x) / n
    mean_y = sum(wrists_y) / n
    var_x  = sum((x - mean_x) ** 2 for x in wrists_x) / n
    var_y  = sum((y - mean_y) ** 2 for y in wrists_y) / n
    dxs    = [wrists_x[i] - wrists_x[i - 1] for i in range(1, n)]
    dys    = [wrists_y[i] - wrists_y[i - 1] for i in range(1, n)]
    rev_x  = sum(1 for i in range(1, len(dxs)) if dxs[i] * dxs[i - 1] < 0)
    rev_y  = sum(1 for i in range(1, len(dys)) if dys[i] * dys[i - 1] < 0)
    traj   = [total_dx, total_dy, path_len, angle, var_x, var_y, rev_x, rev_y]

    start_shape = norm_frames[0]
    end_shape   = norm_frames[-1]
    mean_shape  = [sum(norm_frames[t][i] for t in range(n)) / n for i in range(42)]

    tip_disp = []
    for tip in TIP_IDS:
        xi, yi = tip * 2, tip * 2 + 1
        tip_disp.extend([norm_frames[-1][xi] - norm_frames[0][xi],
                         norm_frames[-1][yi] - norm_frames[0][yi]])
    return traj + start_shape + end_shape + mean_shape + tip_disp


def feature_header():
    h  = [f"traj_{i}"  for i in range(8)]
    h += [f"start_{i}" for i in range(42)]
    h += [f"end_{i}"   for i in range(42)]
    h += [f"mean_{i}"  for i in range(42)]
    h += [f"tip_{i}"   for i in range(10)]
    return h


def window_motion(frames):
    """Total wrist path length of a window (the same quantity app.py gates on)."""
    return sum(math.hypot(frames[i][1] - frames[i - 1][1], frames[i][2] - frames[i - 1][2])
               for i in range(1, len(frames)))


def hand_size(norm_42):
    """Wrist -> middle-finger base distance, in frame units. Used only for validation."""
    return math.hypot(norm_42[18], norm_42[19])
