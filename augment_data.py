"""
augment_data.py — Expand your existing Hello & Bye landmark samples.

Run:  python augment_data.py

Reads  : hand_dataset.csv  (your existing recordings)
Writes : hand_dataset.csv  (original samples + augmented ones merged)

What it does
────────────
Each real sample is duplicated several times with tiny realistic changes:
  • Small random rotation    (hand tilted slightly clockwise / anticlockwise)
  • Small random scale       (hand closer / farther from camera)
  • Small Gaussian noise     (natural hand tremor simulation)
  • Random horizontal flip   (mirrors the hand — simulates different angles)

Target: 600 samples per sign minimum (raises accuracy noticeably).
"""

import csv
import math
import os
import random

import numpy as np
import pandas as pd

DATASET_PATH  = "hand_dataset.csv"
FOCUS_SIGNS   = ["Hello", "Yes"]   # only augment these
TARGET_PER_SIGN = 1000             # more samples = better generalization
NOISE_STD     = 0.018              # slightly more jitter for variety
MAX_ROTATION  = 25                 # wider rotation range
SCALE_RANGE   = (0.82, 1.18)       # wider scale range

random.seed(42)
np.random.seed(42)


# ── Helpers ───────────────────────────────────────────────────────────────────

def to_xy(row: np.ndarray):
    """42-element row → (21, 2) array of (x, y) pairs."""
    return row.reshape(21, 2)


def to_row(pts: np.ndarray):
    """(21, 2) array → 42-element flat row."""
    return pts.reshape(-1)


def rotate(pts, angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T


def augment_sample(row: np.ndarray) -> np.ndarray:
    pts = to_xy(row)

    # Random rotation
    angle = random.uniform(-MAX_ROTATION, MAX_ROTATION)
    pts = rotate(pts, angle)

    # Random scale
    scale = random.uniform(*SCALE_RANGE)
    pts = pts * scale

    # Gaussian noise
    pts += np.random.normal(0, NOISE_STD, pts.shape)

    # 40 % chance of horizontal flip (mirror the hand)
    if random.random() < 0.4:
        pts[:, 0] = -pts[:, 0]

    return to_row(pts)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading '{DATASET_PATH}' ...")
    df = pd.read_csv(DATASET_PATH)
    original_len = len(df)

    feature_cols = [c for c in df.columns if c != "label"]
    if len(feature_cols) != 42:
        print(f"ERROR: Expected 42 feature columns, found {len(feature_cols)}. Aborting.")
        return

    counts_before = df["label"].value_counts().to_dict()
    print(f"Samples before augmentation: {counts_before}")

    new_rows = []
    for sign in FOCUS_SIGNS:
        sign_df = df[df["label"] == sign]
        current  = len(sign_df)
        needed   = max(0, TARGET_PER_SIGN - current)

        if needed == 0:
            print(f"  {sign}: already has {current} samples — skipping.")
            continue

        print(f"  {sign}: {current} real → adding {needed} augmented samples ...")
        X = sign_df[feature_cols].values

        for i in range(needed):
            base = X[i % len(X)]          # cycle through real samples
            aug  = augment_sample(base)
            new_rows.append(list(aug) + [sign])

    if not new_rows:
        print("Nothing to augment — all signs already at target.")
        return

    aug_df = pd.DataFrame(new_rows, columns=feature_cols + ["label"])
    merged = pd.concat([df, aug_df], ignore_index=True)

    # Shuffle so augmented rows are mixed in
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)

    merged.to_csv(DATASET_PATH, index=False)
    counts_after = merged["label"].value_counts().to_dict()
    print(f"\nSamples after augmentation:  {counts_after}")
    print(f"Total rows: {original_len} → {len(merged)}  (+{len(merged)-original_len})")
    print(f"\nDataset saved → '{DATASET_PATH}'")
    print("Next step:  python train_model.py")


if __name__ == "__main__":
    main()
