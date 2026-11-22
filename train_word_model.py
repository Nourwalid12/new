"""
train_word_model.py — Train the dynamic WORD classifier from imported videos.

Input : esl_words.csv + esl_words_meta.csv  (from import_video_dataset.py)
Output: sequence_model.pkl  (same format app.py loads: {"classifier", "labels", ...})
        word_model_report.txt

Why not train_sequence_model.py?  That script splits rows at random.  Rows cut
from the same video are almost identical, so a random split leaks test data
into training and prints a fake ~100 %.  Here the split is BY VIDEO:
  * leave-one-video-out cross-validation gives an honest per-word score
  * words with too few videos or too low a score are dropped
  * the final model is then trained on all remaining rows

Usage:
    python train_word_model.py                      # defaults
    python train_word_model.py --min-videos 4 --min-acc 0.5
"""
import argparse, sys, collections
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="esl_words.csv")
ap.add_argument("--meta", default="esl_words_meta.csv")
ap.add_argument("--out",  default="sequence_model.pkl")
ap.add_argument("--min-videos", type=int, default=4, help="drop words with fewer source videos")
ap.add_argument("--min-rows",   type=int, default=15)
ap.add_argument("--min-acc",    type=float, default=0.5, help="drop words scoring below this")
ap.add_argument("--extra", default="", help="optional extra CSV in the same format (e.g. your own recordings)")
ap.add_argument("--exclude", default="", help="comma-separated labels to drop before training")
args = ap.parse_args()

df   = pd.read_csv(args.data)
meta = pd.read_csv(args.meta)
assert len(df) == len(meta), "CSV and meta row counts differ"
# group id = source video (mirrored copy stays with its original)
groups = (meta["label"] + "/" + meta["video"]).values

# ── 1. drop words with too little data ───────────────────────────────────────
if args.exclude:
    ex = {e.strip() for e in args.exclude.split(",") if e.strip()}
    print("Excluded by request:", sorted(ex & set(df["label"])))
    keep_mask = ~df["label"].isin(ex).values
    df, meta = df[keep_mask].reset_index(drop=True), meta[keep_mask].reset_index(drop=True)
    groups = groups[keep_mask]
vid_count = meta.groupby("label")["video"].nunique()
row_count = df["label"].value_counts()
keep = [w for w in vid_count.index if vid_count[w] >= args.min_videos and row_count[w] >= args.min_rows]
dropped = sorted(set(vid_count.index) - set(keep))
print(f"Words with >= {args.min_videos} videos and >= {args.min_rows} rows: {len(keep)}")
if dropped: print("  dropped (too little data):", dropped)
mask = df["label"].isin(keep).values
df, groups = df[mask].reset_index(drop=True), groups[mask]

X = df.drop(columns=["label"]).values
le = LabelEncoder(); y = le.fit_transform(df["label"].values)

def make_clf():
    return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                  min_samples_leaf=2, random_state=42, n_jobs=-1)

# ── 2. honest score: every video is tested by a model that never saw it ──────
n_splits = min(5, min(vid_count[w] for w in keep))
print(f"\nCross-validating by video ({n_splits} folds) ...")
pred = cross_val_predict(make_clf(), X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
rep  = classification_report(y, pred, target_names=le.classes_, output_dict=True, zero_division=0)
print(classification_report(y, pred, target_names=le.classes_, zero_division=0))

# ── 3. drop weak words and re-score ──────────────────────────────────────────
weak_all = []
for _round in range(5):
    weak = [w for w in le.classes_ if rep[w]["recall"] < args.min_acc]
    if not weak:
        break
    print(f"Words below {args.min_acc:.0%} recall, dropped:", weak)
    weak_all += weak
    mask = ~df["label"].isin(weak).values
    df, groups, X = df[mask].reset_index(drop=True), groups[mask], X[mask]
    le = LabelEncoder(); y = le.fit_transform(df["label"].values)
    pred = cross_val_predict(make_clf(), X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    rep  = classification_report(y, pred, target_names=le.classes_, output_dict=True, zero_division=0)
    print("\nAfter dropping weak words:")
    print(classification_report(y, pred, target_names=le.classes_, zero_division=0))
weak = weak_all

acc = (pred == y).mean()
labels = list(le.classes_)
print(f"Final words ({len(labels)}): {labels}")
print(f"Honest accuracy (unseen videos): {acc:.1%}")

# ── 4. train final model on everything that is left ──────────────────────────
clf = make_clf().fit(X, y)
joblib.dump({"classifier": clf, "labels": labels, "features": list(df.columns[:-1]),
             "dataset": args.data, "cv_accuracy": float(acc)}, args.out)
print(f"Saved -> {args.out}")

cm = confusion_matrix(y, pred)
with open("word_model_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Words: {len(labels)}   honest accuracy (leave-videos-out): {acc:.1%}\n")
    f.write(f"Dropped for little data: {dropped}\nDropped for low score: {weak}\n\n")
    f.write(classification_report(y, pred, target_names=labels, zero_division=0))
    f.write("\nMost confused pairs:\n")
    pairs = [(cm[i][j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i][j] > 0]
    for n, a, b in sorted(pairs, reverse=True)[:15]:
        f.write(f"  {a:<16} -> {b:<16} {n}\n")
print("Report -> word_model_report.txt")
