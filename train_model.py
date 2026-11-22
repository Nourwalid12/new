"""
train_model.py — Train the sign language word classifier.
Run:  python train_model.py
Produces sign_model.pkl in the project root.
Requires hand_dataset.csv created by collect_data.py.
"""

import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATASET_PATH = "hand_dataset.csv"
MODEL_PATH   = "sign_model.pkl"

# ── Set to a list of labels to train on only those signs.
# ── Leave empty [] to train on every sign in the CSV.
FOCUS_SIGNS = ["Bye", "Hello", "I", "No", "Perfect", "Thank You", "help", "name", "my", "want"]


def main():
    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"[1/5] Loading dataset from '{DATASET_PATH}' ...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"ERROR: '{DATASET_PATH}' not found.")
        print("       Run collect_data.py first to record your sign samples.")
        sys.exit(1)

    print(f"      Rows: {len(df)}  |  Signs: {sorted(df['label'].unique())}")

    # ── Filter to focus signs if specified ───────────────────────────────────
    if FOCUS_SIGNS:
        df = df[df["label"].isin(FOCUS_SIGNS)]
        if df.empty:
            print(f"ERROR: None of {FOCUS_SIGNS} found in dataset. Check label names.")
            sys.exit(1)
        print(f"      Filtered to {FOCUS_SIGNS}  →  {len(df)} rows remaining")

    X = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    if X.shape[1] != 84:
        print(f"ERROR: Expected 84 landmark features (2 hands), got {X.shape[1]}.")
        sys.exit(1)

    # ── Encode labels ─────────────────────────────────────────────────────────
    print("[2/5] Encoding labels ...")
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    labels = list(le.classes_)
    print(f"      Classes ({len(labels)}): {labels}")

    # ── Split ─────────────────────────────────────────────────────────────────
    print("[3/5] Splitting 80/20 (stratified) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print("[4/5] Training RandomForestClassifier (300 estimators) ...")
    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",    # treats Hello and Yes equally
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("[5/5] Evaluating ...")
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'─'*50}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    print(f"{'─'*50}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump({"classifier": clf, "labels": labels}, MODEL_PATH)
    print(f"\nModel saved → '{MODEL_PATH}'")
    print("Now run:  python app.py")


if __name__ == "__main__":
    main()
