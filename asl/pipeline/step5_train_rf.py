"""STEP 5 - Model A: Random Forest on WLASL + friends, evaluated on people it has never seen.

How the evaluation works (no signer is ever in two of train / validation / test):
  * The 53 signers are split ONCE into 5 groups (folds) -> asl/combined/splits.csv.
    Each friend is in a different fold. SVM / LSTM / GRU will reuse this exact file.
  * 5 rotations: fold k = TEST, fold k+1 = VALIDATION, the other 3 folds = TRAIN.
      - several RF settings are trained on TRAIN and compared on VALIDATION
      - the best setting is retrained on TRAIN+VALIDATION and predicts TEST once
    After 5 rotations every clip has exactly one prediction from a model that never saw its signer.
  * The same is done twice, on the SAME test clips:
      A. WLASL-only model   (training clips from WLASL only)
      B. Combined model     (training clips from WLASL + friends)
    -> the difference shows what your recordings add.
  * Training takes per (signer, sign) are capped at 20; test clips are never capped or changed.

Outputs: asl/combined/reports/rf_run_<date_time>/   (one folder per run, never overwritten)
         asl/models/rf/asl_combined_rf.pkl          (final combined model, trained on all clips)
         asl/models/rf/asl_wlasl_only_rf.pkl        (final WLASL-only model, for comparison)
Options: --quick      fewer trees/settings: a 1-minute check that everything runs
         --new-split  rebuild splits.csv (only after new signers were added; then retrain ALL models)
"""
import argparse, json, os, sys, time, shutil, platform
from datetime import datetime
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as K
from asl_features import feature_size

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true"); ap.add_argument("--new-split", action="store_true")
args = ap.parse_args()
TREES = 150 if args.quick else C.RF_TREES
GRID = [dict(max_features="sqrt", min_samples_leaf=1)] if args.quick else [
    dict(max_features=mf, min_samples_leaf=ml) for mf in ("sqrt", 0.1, 0.25) for ml in (1, 2)]
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN = os.path.join(C.REPORTS, f"rf_run_{stamp}" + ("_quick" if args.quick else "")); os.makedirs(RUN)
MOD = os.path.join(C.MODELS, "rf"); os.makedirs(MOD, exist_ok=True)
rng = np.random.default_rng(C.RANDOM_SEED)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

T0 = time.time()
# ── data ──────────────────────────────────────────────────────────────────────
clips, dropped = K.load_clips()
labels = sorted({r["label"] for r in clips}); L = {l: i for i, l in enumerate(labels)}
y = np.array([L[r["label"]] for r in clips]); src = np.array([r["source"] for r in clips])
signer = np.array([r["signer"] for r in clips])
log(f"clips used: {len(clips)} (WLASL {int((src=='wlasl').sum())}, friends {int((src=='portal').sum())}) | left out: {dropped}")
log(f"signs: {len(labels)} | signers: {len(set(signer))} (WLASL {len(set(signer[src=='wlasl']))}, friends {', '.join(sorted(str(x) for x in set(signer[src=='portal'])))})")
t = time.time(); X = K.feature_matrix(clips)
log(f"features: {X.shape} (expected {feature_size(C.T_STEPS)} per clip), {time.time()-t:.0f}s")
fold_of, created = K.make_or_load_splits(clips, new=args.new_split)
fold = np.array([fold_of[s] for s in signer])
log(f"signer split: {'created' if created else 'reused'} {C.SPLITS}")
for k in range(C.N_FOLDS):
    m = fold == k
    log(f"  fold {k}: {len(set(signer[m]))} signers, {m.sum()} clips, friends {', '.join(sorted(str(x) for x in set(signer[m & (src=='portal')]))) or '-'}")

def rf(params, trees=TREES):
    return RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                  random_state=C.RANDOM_SEED, n_jobs=-1, **params)

def proba(m, Xt):
    P = np.zeros((len(Xt), len(labels))); P[:, m.classes_] = m.predict_proba(Xt); return P

# ── cross-validated predictions for A (WLASL-only) and B (combined) ───────────
res = {}
leak = []
for name, allowed in [("A_wlasl_only", src == "wlasl"), ("B_combined", np.ones(len(y), bool))]:
    log(f"\n[{name}] training data: {'WLASL clips only' if name.startswith('A') else 'WLASL + friends'}")
    P = np.zeros((len(y), len(labels))); chosen = []; train_counts = np.zeros(len(labels)); t_fit = 0.0
    for k, v in K.rotations():
        te = np.where(fold == k)[0]
        va = np.where((fold == v) & allowed)[0]
        tr = K.cap_training(np.where((fold != k) & (fold != v) & allowed)[0], clips, rng)
        trva = K.cap_training(np.where((fold != k) & allowed)[0], clips, rng)
        s_tr, s_va, s_te = set(signer[tr]), set(signer[va]), set(signer[te])
        assert not (s_tr & s_te) and not (s_va & s_te) and not (s_tr & s_va), "signer leakage"
        leak.append(dict(model=name, test_fold=k, val_fold=v, train_signers=len(s_tr), val_signers=len(s_va),
                         test_signers=len(s_te), overlap_train_test=len(s_tr & s_te), overlap_val_test=len(s_va & s_te),
                         overlap_train_val=len(s_tr & s_va)))
        best, best_f1 = GRID[0], -1
        if len(GRID) > 1:                                  # choose the setting on VALIDATION signers only
            for g in GRID:
                pv = rf(g, 300).fit(X[tr], y[tr]).predict(X[va])
                f = f1_score(y[va], pv, average="macro", labels=np.unique(y[va]), zero_division=0)
                if f > best_f1: best, best_f1 = g, f
        t = time.time(); m = rf(best).fit(X[trva], y[trva]); t_fit += time.time() - t
        P[te] = proba(m, X[te]); chosen.append(dict(fold=k, **best, val_macro_f1=round(best_f1, 4)))
        for i in range(len(labels)): train_counts[i] += (y[trva] == i).sum() / C.N_FOLDS
        log(f"  test fold {k}: train {len(trva)} clips / {len(s_tr)+len(s_va)} signers -> test {len(te)} clips / "
            f"{len(s_te)} signers | chosen {best}" + (f" (val macro-F1 {best_f1:.3f})" if best_f1 >= 0 else ""))
    pred = P.argmax(1)
    res[name] = dict(P=P, pred=pred, chosen=chosen, train_counts=train_counts, fit_s=t_fit)

# ── reports ───────────────────────────────────────────────────────────────────
summary = dict(run=RUN, quick=args.quick, created=datetime.now().isoformat(timespec="seconds"), labels=labels,
               clips=len(y), wlasl_clips=int((src == "wlasl").sum()), friend_clips=int((src == "portal").sum()),
               signers=len(set(signer)), chance_accuracy=round(1 / len(labels), 4), left_out=dropped, results={})
import csv as _csv
for name, R in res.items():
    d = os.path.join(RUN, name); os.makedirs(d)
    pred, P = R["pred"], R["P"]
    ev = {"ALL test clips": K.evaluate(y, pred, P, labels),
          "test clips from WLASL signers": K.evaluate(y, pred, P, labels, src == "wlasl"),
          "test clips from FRIENDS": K.evaluate(y, pred, P, labels, src == "portal")}
    for f in sorted(set(signer[src == "portal"])):
        ev[f"friend {f}"] = K.evaluate(y, pred, P, labels, signer == f)
    summary["results"][name] = ev
    rows = K.per_class_table(y, pred, labels, clips, R["train_counts"])
    K.write_csv(os.path.join(d, "per_sign.csv"), sorted(rows, key=lambda r: -r["f1"]))
    K.write_csv(os.path.join(d, "confusions.csv"), K.confusion_pairs(y, pred, labels, clips))
    K.write_csv(os.path.join(d, "chosen_settings.csv"), R["chosen"])
    cm = K.confusion(y, pred, len(labels))
    with open(os.path.join(d, "confusion_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f); w.writerow(["true\\pred"] + labels); [w.writerow([labels[i]] + list(cm[i])) for i in range(len(labels))]
    K.plot_confusion(cm, labels, f"Random Forest {name} - unseen signers, {len(y)} test clips", os.path.join(d, "confusion_matrix.png"))
    top3 = np.argsort(-P, 1)[:, :3]
    K.write_csv(os.path.join(d, "predictions.csv"), [dict(clip_id=c["clip_id"], source=c["source"], signer=c["signer"],
        test_fold=int(fold[i]), true_sign=labels[y[i]], predicted_sign=labels[pred[i]], correct=int(y[i] == pred[i]),
        confidence=round(float(P[i, pred[i]]), 3), top3=" | ".join(labels[j] for j in top3[i])) for i, c in enumerate(clips)])
    if name == "B_combined":
        K.write_csv(os.path.join(RUN, "recording_recommendations.csv"), K.recommendations(rows))
K.write_csv(os.path.join(RUN, "leakage_check.csv"), leak)

# per-sign A vs B on the same test clips
rows_cmp = []
from sklearn.metrics import f1_score as F1
for i, l in enumerate(labels):
    for part, mask in [("WLASL test clips", src == "wlasl"), ("friend test clips", src == "portal")]:
        m = (y == i) & mask
        if m.sum() == 0: continue
        a, b = res["A_wlasl_only"]["pred"][m], res["B_combined"]["pred"][m]
        rows_cmp.append(dict(sign=l, test_part=part, test_clips=int(m.sum()),
                             wlasl_only_correct=int((a == i).sum()), combined_correct=int((b == i).sum()),
                             change=int((b == i).sum() - (a == i).sum())))
K.write_csv(os.path.join(RUN, "A_vs_B_per_sign.csv"), rows_cmp)

# ── final models on ALL clips (most chosen setting) ───────────────────────────
from collections import Counter
for name, allowed, fname in [("A_wlasl_only", src == "wlasl", "asl_wlasl_only_rf.pkl"), ("B_combined", np.ones(len(y), bool), "asl_combined_rf.pkl")]:
    best = Counter(json.dumps({k: v for k, v in c.items() if k in ("max_features", "min_samples_leaf")}) for c in res[name]["chosen"]).most_common(1)[0][0]
    best = json.loads(best); idx = K.cap_training(np.where(allowed)[0], clips, rng)
    t = time.time(); m = rf(best).fit(X[idx], y[idx]); fit_s = time.time() - t
    t = time.time(); [m.predict(X[i:i+1]) for i in range(min(50, len(X)))]; infer_ms = (time.time() - t) / min(50, len(X)) * 1000
    out = os.path.join(RUN, "model_" + fname) if args.quick else os.path.join(MOD, fname)
    if not args.quick and os.path.exists(out):
        shutil.copy2(out, out.replace(".pkl", "_" + datetime.fromtimestamp(os.path.getmtime(out)).strftime("%Y%m%d_%H%M%S") + ".pkl"))
    vocab = {r["gloss"]: r for r in _csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig"))}
    joblib.dump(dict(classifier=m, model_type="RandomForest", params=best, n_estimators=TREES, labels=labels,
                     names={l: dict(arabic=vocab.get(l, {}).get("arabic", ""), english=vocab.get(l, {}).get("english", l)) for l in labels},
                     feature="asl_features.clip_features", t_steps=C.T_STEPS, flip_like_app=C.FLIP_LIKE_APP,
                     trained_on=dict(clips=len(idx), sources="WLASL only" if name.startswith("A") else "WLASL + friends"),
                     evaluation_run=RUN, evaluation=summary["results"][name], created=stamp,
                     sklearn=__import__("sklearn").__version__, status="not connected to app.py"), out, compress=3)
    size_mb = os.path.getsize(out) / 1e6
    summary["results"][name]["model_file"] = out
    summary["results"][name]["final_fit_seconds"] = round(fit_s, 1)
    summary["results"][name]["cv_fit_seconds_total"] = round(res[name]["fit_s"], 1)
    summary["results"][name]["inference_ms_per_sign"] = round(infer_ms, 2)
    summary["results"][name]["model_size_mb"] = round(size_mb, 1)
    summary["results"][name]["settings"] = best
summary["total_minutes"] = round((time.time() - T0) / 60, 1)
summary["machine"] = platform.platform()
json.dump(summary, open(os.path.join(RUN, "summary.json"), "w"), indent=2)

# ── screen summary + report.md ────────────────────────────────────────────────
log("\n================ RESULTS (unseen signers only) ================")
log(f"chance level (random guess): {1/len(labels):.1%} with {len(labels)} signs\n")
log(f"{'':34}{'A: WLASL-only':>16}{'B: combined':>16}")
for part in summary["results"]["B_combined"]:
    if not (isinstance(summary["results"]["B_combined"][part], dict) and "accuracy" in summary["results"]["B_combined"][part]): continue
    a, b = summary["results"]["A_wlasl_only"].get(part), summary["results"]["B_combined"][part]
    if a and b:
        log(f"{part:<34}{'acc ' + format(a['accuracy'], '.3f'):>16}{'acc ' + format(b['accuracy'], '.3f'):>16}   ({b['test_clips']} clips)")
        log(f"{'':<34}{'F1  ' + format(a['macro_f1'], '.3f'):>16}{'F1  ' + format(b['macro_f1'], '.3f'):>16}")
rows = list(_csv.DictReader(open(os.path.join(RUN, "B_combined", "per_sign.csv"), encoding="utf-8")))
log("\nB combined - best signs : " + ", ".join(f"{r['sign']} {float(r['f1']):.2f}" for r in rows[:5]))
log("B combined - weakest    : " + ", ".join(f"{r['sign']} {float(r['f1']):.2f}" for r in rows[::-1][:5]))
log(f"\nleakage check: {'PASSED - no signer in two of train/val/test' if all(r['overlap_train_test']==0 and r['overlap_val_test']==0 and r['overlap_train_val']==0 for r in leak) else 'FAILED'}")
for name in res:
    s = summary["results"][name]
    log(f"{name}: final model {s['model_file']} ({s['model_size_mb']} MB, fit {s['final_fit_seconds']}s, {s['inference_ms_per_sign']} ms/sign)")
log(f"\nreports: {RUN}\ntotal time: {summary['total_minutes']} min")
open(os.path.join(RUN, "log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
