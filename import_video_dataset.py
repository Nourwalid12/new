"""
import_video_dataset.py — Convert a sign-language VIDEO dataset (words) into rows
in the same format as sequence_dataset.csv (144 features + label).

It reproduces exactly what app.py sees live:
  * MediaPipe Hands runs on every frame (tracking mode, like the webcam loop)
  * only the FIRST detected hand is used (app.py uses hand_landmarks_list[0])
  * a window = 20 consecutive frames that all have a hand
    (app.py clears its buffer as soon as the hand disappears)
  * windows with too little wrist motion are dropped
    (app.py only runs the dynamic model when motion > 0.04)
  * each window → the same 144 features as collect_sequence_data.py

Several windows are cut from each video (sliding window), so one video gives
several training rows.

Expected layout (label = name of the folder the video is in):
    dataset_root/
        hello/   v1.mp4  v2.mp4 ...
        thanks/  ...
If all videos sit in ONE folder and the word is in the file name
(e.g. hello_01.mp4), use --label-from-filename.

Usage (Windows PowerShell, from the project folder):
    python import_video_dataset.py "C:\\Users\\HP\\Downloads\\dataset - rebirth" --out esl_sequences.csv --limit 2
    python import_video_dataset.py "C:\\Users\\HP\\Downloads\\dataset - rebirth" --out esl_sequences.csv

Options:
    --out FILE              output CSV (default: video_sequences.csv)
    --limit N               max videos per class (quick test run)
    --frame-step N          use every Nth video frame (default 2). The dataset is 30 FPS,
                            but app.py usually runs at ~12-18 FPS on a laptop and slower
                            on the Pi, so 20 buffered frames cover more real time there.
                            Step 2 makes training windows match that.
    --stride N              move the window N frames each time (default 4)
    --max-windows N         max windows kept per video (default 10)
    --min-motion F          drop windows with less wrist motion than this (default 0.04)
    --no-mirror             do NOT add mirrored copies (mirroring ON by default because
                            app.py flips the webcam image)
    --label-from-filename   take the label from the file name instead of the folder

Output:
    <out>.csv           144 features + label  (same header as sequence_dataset.csv)
    <out>_meta.csv      one line per row: video file + mirrored flag
                        (needed later to split train/test BY VIDEO, not by row)
    <out>_report.txt    per-class: videos, videos with a hand, windows written
"""

import argparse
import csv
import math
import os
import re
import sys
import time
from collections import defaultdict

import cv2

try:
    import mediapipe as mp
except ImportError:
    sys.exit("MediaPipe not installed. Run: pip install mediapipe")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
SEQ_LEN    = 20

mp_hands = mp.solutions.hands


# ── Feature extraction: IDENTICAL to collect_sequence_data.py / app.py ────────
def extract_frame_features(hand_landmarks):
    lms = hand_landmarks.landmark
    base_x, base_y = lms[0].x, lms[0].y
    norm = [v for lm in lms for v in (lm.x - base_x, lm.y - base_y)]
    return norm, base_x, base_y


def sequence_to_features(frames):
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
    for tip in (4, 8, 12, 16, 20):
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
    return h + ["label"]


def window_motion(frames):
    return sum(math.hypot(frames[i][1] - frames[i - 1][1], frames[i][2] - frames[i - 1][2])
               for i in range(1, len(frames)))


# ── Video handling ────────────────────────────────────────────────────────────
def label_for(path, from_filename):
    if from_filename:
        stem = os.path.splitext(os.path.basename(path))[0]
        stem = re.sub(r"[\s_\-()]*\d+$", "", stem)      # "hello_01" → "hello"
        return stem.strip() or "unknown"
    return os.path.basename(os.path.dirname(path))


def find_videos(root, from_filename):
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() in VIDEO_EXTS:
                p = os.path.join(dirpath, name)
                yield label_for(p, from_filename), p


def video_to_runs(path, mirror, frame_step, max_gap=2):
    """Return lists of consecutive per-frame features (one list per unbroken hand run)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    runs, current, idx, gap = [], [], 0, 0
    with mp_hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0,
                        min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % frame_step:
                continue
            h, w = frame.shape[:2]
            if w > 960:                                   # speed: shrink big frames
                frame = cv2.resize(frame, (960, int(h * 960 / w)))
            if mirror:
                frame = cv2.flip(frame, 1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                current.append(extract_frame_features(res.multi_hand_landmarks[0]))
                gap = 0
            elif current:
                gap += 1
                if gap <= max_gap:                        # bridge short dropouts
                    current.append(current[-1])           # repeat last frame
                else:
                    del current[-gap + 1:]                # drop the padding
                    runs.append(current)
                    current = []
                    gap = 0
    cap.release()
    if current:
        runs.append(current)
    return runs


def windows_from_runs(runs, stride, max_windows, min_motion):
    wins = []
    for run in runs:
        for start in range(0, len(run) - SEQ_LEN + 1, stride):
            win = run[start:start + SEQ_LEN]
            if window_motion(win) > min_motion:
                wins.append(win)
    if len(wins) > max_windows:                           # keep evenly spread windows
        step = len(wins) / max_windows
        wins = [wins[int(i * step)] for i in range(max_windows)]
    return wins


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Convert a video dataset to sequence CSV.")
    ap.add_argument("root")
    ap.add_argument("--out", default="video_sequences.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-windows", type=int, default=8)
    ap.add_argument("--min-motion", type=float, default=0.02)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--label-from-filename", action="store_true")
    ap.add_argument("--only", help="text file: one class name per line; others are skipped")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        sys.exit(f"ERROR: folder not found: {args.root}")

    keep = None
    if args.only:
        keep = {l.strip() for l in open(args.only, encoding="utf-8") if l.strip()}
    by_class = defaultdict(list)
    for label, path in find_videos(args.root, args.label_from_filename):
        if keep is not None and label not in keep:
            continue
        if args.limit and len(by_class[label]) >= args.limit:
            continue
        by_class[label].append(path)
    if not by_class:
        sys.exit("ERROR: no videos found. Check the folder path.")

    total = sum(len(v) for v in by_class.values())
    print(f"Found {len(by_class)} classes, {total} videos.")
    print(f"frame-step={args.frame_step}  stride={args.stride}  max-windows={args.max_windows}  "
          f"mirror={'off' if args.no_mirror else 'on'}\n")

    stats = defaultdict(lambda: {"videos": 0, "with_hand": 0, "windows": 0})
    meta_path   = os.path.splitext(args.out)[0] + "_meta.csv"
    report_path = os.path.splitext(args.out)[0] + "_report.txt"
    start_t, done, rows = time.time(), 0, 0
    mirrors = [False] if args.no_mirror else [False, True]

    with open(args.out, "w", newline="", encoding="utf-8") as f_out, \
         open(meta_path, "w", newline="", encoding="utf-8") as f_meta:
        w_out, w_meta = csv.writer(f_out), csv.writer(f_meta)
        w_out.writerow(feature_header())
        w_meta.writerow(["row", "label", "video", "mirrored"])

        for label in sorted(by_class):
            for path in by_class[label]:
                done += 1
                stats[label]["videos"] += 1
                had_hand = False
                for mirror in mirrors:
                    runs = video_to_runs(path, mirror, args.frame_step)
                    if runs is None:
                        print(f"  ! cannot open {path}")
                        break
                    if runs:
                        had_hand = True
                    for win in windows_from_runs(runs, args.stride, args.max_windows,
                                                 args.min_motion):
                        w_out.writerow(sequence_to_features(win) + [label])
                        w_meta.writerow([rows, label, os.path.relpath(path, args.root), int(mirror)])
                        rows += 1
                        stats[label]["windows"] += 1
                if had_hand:
                    stats[label]["with_hand"] += 1

                if done % 10 == 0:
                    rate = done / max(time.time() - start_t, 1e-6)
                    print(f"  {done}/{total} videos  |  {rows} rows  |  "
                          f"~{(total - done) / max(rate, 1e-6) / 60:.1f} min left")

            s = stats[label]
            print(f"  {label:<20} videos {s['videos']:>3}  with hand {s['with_hand']:>3}  "
                  f"windows {s['windows']:>4}")

    with open(report_path, "w", encoding="utf-8") as r:
        r.write(f"Source folder : {args.root}\nOutput CSV    : {args.out}\n")
        r.write(f"frame-step={args.frame_step} stride={args.stride} max-windows={args.max_windows} "
                f"min-motion={args.min_motion} mirror={'no' if args.no_mirror else 'yes'}\n\n")
        r.write(f"{'class':<20} {'videos':>6} {'w/hand':>7} {'windows':>8}\n")
        for label in sorted(stats):
            s = stats[label]
            r.write(f"{label:<20} {s['videos']:>6} {s['with_hand']:>7} {s['windows']:>8}\n")
        empty = [l for l, s in stats.items() if s["windows"] == 0]
        r.write(f"\nRows written: {rows}\n")
        if empty:
            r.write(f"Classes with NO windows (check them): {', '.join(empty)}\n")

    print(f"\nDone in {(time.time() - start_t) / 60:.1f} min.  {rows} rows → {args.out}")
    print(f"Meta   → {meta_path}\nReport → {report_path}")


if __name__ == "__main__":
    main()
