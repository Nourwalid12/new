"""
train_sequence_model.py — Train the dynamic gesture classifier.

Run:  python train_sequence_model.py
Produces sequence_model.pkl in the project root.
Requires sequence_dataset.csv created by collect_sequence_data.py.
"""

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATASET_PATH = "sequence_dataset.csv"
MODEL_PATH   = "sequence_model.pkl"


def main():
    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"[1/5] Loading dataset from '{DATASET_PATH}' ...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"ERROR: '{DATASET_PATH}' not found.")
        print("       Run collect_sequence_data.py first to record your gestures.")
        sys.exit(1)

    print(f"      Rows: {len(df)}  |  Signs: {sorted(df['label'].unique())}")

    counts = df["label"].value_counts().to_dict()
    min_count = min(counts.values())
    if min_count < 10:
        short = [k for k, v in counts.items() if v < 10]
        print(f"\nWARNING: {short} have fewer than 10 samples — accuracy will be low.")
        print("         Collect more data and re-run this script.\n")

    X     = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    # ── Encode labels ─────────────────────────────────────────────────────────
    print("[2/5] Encoding labels ...")
    le     = LabelEncoder()
    y      = le.fit_transform(y_raw)
    labels = list(le.classes_)
    print(f"      Classes ({len(labels)}): {labels}")

    # ── Split ─────────────────────────────────────────────────────────────────
    print("[3/5] Splitting 80/20 (stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print("[4/5] Training RandomForestClassifier (300 trees) ...")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("[5/5] Evaluating ...")
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'─' * 50}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    print(f"{'─' * 50}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump({"classifier": clf, "labels": labels}, MODEL_PATH)
    print(f"Model saved -> '{MODEL_PATH}'")
    print("Now run:  python app.py")


if __name__ == "__main__":
    main()
