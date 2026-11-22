"""
migrate_dataset.py — One-time migration from 42-feature to 84-feature format.

Run ONCE:  python migrate_dataset.py

Reads  : hand_dataset.csv  (old 42-feature format)
Writes : hand_dataset.csv  (new 84-feature format, second hand padded with zeros)
"""

import os
import pandas as pd

DATASET_PATH = "hand_dataset.csv"
BACKUP_PATH  = "hand_dataset_backup.csv"

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: '{DATASET_PATH}' not found.")
        return

    df = pd.read_csv(DATASET_PATH)
    n_features = len(df.columns) - 1  # exclude label column

    if n_features == 84:
        print("Dataset already in 84-feature format. Nothing to do.")
        return

    if n_features != 42:
        print(f"ERROR: Unexpected number of features: {n_features}. Expected 42 or 84.")
        return

    print(f"Found {len(df)} rows with 42 features. Migrating to 84 features...")

    # Back up first
    df.to_csv(BACKUP_PATH, index=False)
    print(f"Backup saved to '{BACKUP_PATH}'")

    # Build new header
    h1 = [f"{'x' if j == 0 else 'y'}{i}_h1" for i in range(21) for j in range(2)]
    h2 = [f"{'x' if j == 0 else 'y'}{i}_h2" for i in range(21) for j in range(2)]
    new_cols = h1 + h2 + ["label"]

    # Pad existing rows with 42 zeros (second hand not present)
    feature_cols = [c for c in df.columns if c != "label"]
    zeros = pd.DataFrame(
        [[0.0] * 42] * len(df),
        columns=h2
    )

    old_features = df[feature_cols].copy()
    old_features.columns = h1

    merged = pd.concat([old_features, zeros, df["label"].reset_index(drop=True)], axis=1)
    merged = merged[new_cols]
    merged.to_csv(DATASET_PATH, index=False)

    print(f"Done! {len(merged)} rows now have 84 features.")
    print(f"Label counts: {merged['label'].value_counts().to_dict()}")
    print("\nNext step: record Help and I, then run train_model.py")

if __name__ == "__main__":
    main()
