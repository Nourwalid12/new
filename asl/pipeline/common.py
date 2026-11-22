"""
common.py - shared by every model script (RF, SVM, LSTM, GRU) so they all use
EXACTLY the same clips, the same signer split and the same report format.
"""
import csv, json, os, collections
import numpy as np
import config as C
from asl_features import clip_features

# ── data ──────────────────────────────────────────────────────────────────────
def load_clips():
    """Clips that passed steps 3-4, are not in exclude.csv, and (for portal clips) are verified signs."""
    man = list(csv.DictReader(open(C.MANIFEST, encoding="utf-8")))
    det = {r["clip_id"]: r for r in csv.DictReader(open(os.path.join(C.REPORTS, "04_detection.csv"), encoding="utf-8"))}
    exc = set()
    if os.path.exists(C.EXCLUDE):
        exc = {r["clip_id"] for r in csv.DictReader(open(C.EXCLUDE, encoding="utf-8-sig"))}
    out, why = [], collections.Counter()
    for r in man:
        if det.get(r["clip_id"], {}).get("usable") != "1": why["too few hand frames / invalid"] += 1; continue
        if r["clip_id"] in exc: why["in exclude.csv"] += 1; continue
        if r["label"] in getattr(C, "REMOVED_SIGNS", set()): why["sign removed from dictionary"] += 1; continue
        if r["source"] == "portal" and r["label"] not in C.VERIFIED_PORTAL_SIGNS: why["portal sign not verified"] += 1; continue
        out.append(r)
    return out, dict(why)

def load_landmarks(clip_id):
    z = np.load(os.path.join(C.LANDMARKS, clip_id + ".npz"))
    return z["lm"], z["present"]

def feature_matrix(clips):
    X = []
    for r in clips:
        lm, pr = load_landmarks(r["clip_id"])
        X.append(clip_features(lm, pr, C.T_STEPS))
    return np.stack(X)

# ── signer split, shared by all models ────────────────────────────────────────
def make_or_load_splits(clips, new=False):
    """signer -> fold (0..N_FOLDS-1). Created once and saved to splits.csv; every model reuses it.
    Friends (portal signers) are put in different folds so each fold tests a different friend.
    WLASL signers are spread so folds have similar numbers of clips."""
    if os.path.exists(C.SPLITS) and not new:
        m = {r["signer"]: int(r["fold"]) for r in csv.DictReader(open(C.SPLITS, encoding="utf-8"))}
        missing = {r["signer"] for r in clips} - set(m)
        if not missing:
            return m, False
        raise SystemExit(f"splits.csv does not contain signers {sorted(missing)[:5]}... (new data?) "
                         f"-> run again with --new-split, and retrain ALL models on the new split.")
    rng = np.random.default_rng(C.RANDOM_SEED)
    n = collections.Counter(r["signer"] for r in clips)
    friends = sorted({r["signer"] for r in clips if r["source"] == "portal"})
    wl = sorted({r["signer"] for r in clips if r["source"] == "wlasl"})
    m = {}
    # 1) WLASL signers: spread evenly by their WLASL clip count (friends are ignored here,
    #    otherwise one friend with many takes fills a whole fold alone)
    load, cnt = [0] * C.N_FOLDS, [0] * C.N_FOLDS
    wl = [wl[i] for i in rng.permutation(len(wl))]
    for s in sorted(wl, key=lambda s: -n[s]):
        k = min(range(C.N_FOLDS), key=lambda j: (load[j], cnt[j])); m[s] = k; load[k] += n[s]; cnt[k] += 1
    # 2) friends: one per fold (round-robin), so each fold tests a different friend
    for i, f in enumerate(friends):
        m[f] = i % C.N_FOLDS
    with open(C.SPLITS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["signer", "fold", "source", "clips"])
        for s in sorted(m): w.writerow([s, m[s], "portal" if s in friends else "wlasl", n[s]])
    return m, True

def rotations():
    """(test_fold, val_fold) pairs: each fold is the test set once; the next fold is validation."""
    return [(k, (k + 1) % C.N_FOLDS) for k in range(C.N_FOLDS)]

def cap_training(idx, clips, rng):
    """Keep at most MAX_PER_SIGNER_SIGN takes per (signer, sign) in a TRAINING index list."""
    g = collections.defaultdict(list)
    for i in idx: g[(clips[i]["signer"], clips[i]["label"])].append(i)
    out = []
    for v in g.values():
        if len(v) > C.MAX_PER_SIGNER_SIGN:
            v = list(rng.choice(v, C.MAX_PER_SIGNER_SIGN, replace=False))
        out += v
    return np.array(sorted(out))

# ── reporting ─────────────────────────────────────────────────────────────────
def perf_class(f1, n_test):
    if n_test < 5: return "Too few test clips"
    return next(name for thr, name in C.PERF_CLASSES if f1 >= thr)

def evaluate(y, pred, P, labels, mask=None):
    from sklearn.metrics import f1_score, precision_score, recall_score
    m = np.ones(len(y), bool) if mask is None else mask
    if m.sum() == 0: return None
    yy, pp = y[m], pred[m]; present = np.unique(yy)
    return dict(test_clips=int(m.sum()), correct=int((yy == pp).sum()), incorrect=int((yy != pp).sum()),
                accuracy=round(float((yy == pp).mean()), 4),
                macro_precision=round(precision_score(yy, pp, labels=present, average="macro", zero_division=0), 4),
                macro_recall=round(recall_score(yy, pp, labels=present, average="macro", zero_division=0), 4),
                macro_f1=round(f1_score(yy, pp, labels=present, average="macro", zero_division=0), 4),
                weighted_f1=round(f1_score(yy, pp, labels=present, average="weighted", zero_division=0), 4),
                top3_accuracy=round(float(np.mean([yy[i] in np.argsort(-P[m][i])[:3] for i in range(len(yy))])), 4))

def per_class_table(y, pred, labels, clips, train_counts):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(labels)), zero_division=0)
    cm = confusion(y, pred, len(labels)); rows = []
    for i, l in enumerate(labels):
        m = y == i; row = cm[i].copy(); row[i] = 0
        rows.append(dict(sign=l,
            total_clips=int(m.sum()), wlasl_clips=int(sum(1 for j in np.where(m)[0] if clips[j]["source"] == "wlasl")),
            friend_clips=int(sum(1 for j in np.where(m)[0] if clips[j]["source"] == "portal")),
            signers=len({clips[j]["signer"] for j in np.where(m)[0]}),
            friend_signers=len({clips[j]["signer"] for j in np.where(m)[0] if clips[j]["source"] == "portal"}),
            avg_train_clips_per_fold=round(train_counts[i], 1), test_clips=int(m.sum()),
            correct=int(cm[i, i]), incorrect=int(m.sum() - cm[i, i]),
            precision=round(float(p[i]), 3), recall=round(float(r[i]), 3), f1=round(float(f[i]), 3),
            performance=perf_class(f[i], int(m.sum())),
            most_confused_with="; ".join(f"{labels[j]} ({row[j]})" for j in np.argsort(-row)[:3] if row[j] > 0)))
    return rows

def confusion(y, pred, n):
    cm = np.zeros((n, n), int)
    for a, b in zip(y, pred): cm[a, b] += 1
    return cm

def confusion_pairs(y, pred, labels, clips):
    c = collections.Counter(); who = collections.defaultdict(set)
    for i, (a, b) in enumerate(zip(y, pred)):
        if a != b: c[(labels[a], labels[b])] += 1; who[(labels[a], labels[b])].add(clips[i]["source"])
    return [dict(true_sign=a, predicted_as=b, times=n, test_clip_sources="+".join(sorted(who[(a, b)])))
            for (a, b), n in c.most_common()]

def recommendations(rows):
    out = []
    for r in rows:
        if r["performance"] in ("Poor",) or r["f1"] < 0.5:
            pr, adv = "HIGH", "3+ new friends x 20 takes"
        elif r["performance"] == "Moderate" or r["friend_signers"] == 0 and r["signers"] < 8:
            pr, adv = "MEDIUM", "2 new friends x 15-20 takes"
        elif r["friend_signers"] == 1 and r["friend_clips"] > 0:
            pr, adv = "MEDIUM", "1-2 more friends x 15-20 takes (only one friend so far)"
        else:
            pr, adv = "LOW", "no more recordings needed for now"
        out.append(dict(sign=r["sign"], priority=pr, f1=r["f1"], signers=r["signers"],
                        friend_signers=r["friend_signers"], suggestion=adv,
                        main_confusion=r["most_confused_with"].split(";")[0] if r["most_confused_with"] else ""))
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return sorted(out, key=lambda d: (order[d["priority"]], d["f1"]))

def write_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def plot_confusion(cm, labels, title, path):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return False
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * .36), max(8, len(labels) * .32)))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("predicted sign"); ax.set_ylabel("true sign"); ax.set_title(title, fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(); return True
