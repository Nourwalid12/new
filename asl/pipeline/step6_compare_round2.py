"""STEP 6 - Did round 2 help?  OLD model vs NEW model on people NEITHER model has seen.

  OLD = frozen round-1 Random Forest   (asl/combined/baseline_round1/asl_combined_rf_round1.pkl)
  NEW = same Random Forest settings, trained on WLASL + ALL friends' clips (round 1 + round 2)
        EXCEPT the hold-out people (config.HOLDOUT_SIGNERS: Badea S05, Yossef S01)
  TEST = every usable clip of the hold-out people for the 16 round-2 signs.
         Both models predict exactly the same clips. Nothing about them is used in training.

Run after steps 2, 3, 4:     python asl\\pipeline\\step6_compare_round2.py
Outputs: asl/combined/reports/round2_compare_<date_time>/  (summary.json, per_sign.csv, predictions.csv, report.txt)
         asl/models/rf/asl_round2_rf_holdout.pkl   (the NEW model used for this test)
The old model and all earlier reports are only read, never changed.
"""
import json, os, sys, time, collections
from datetime import datetime
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as K

T0 = time.time()
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN = os.path.join(C.REPORTS, f"round2_compare_{stamp}"); os.makedirs(RUN)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ── data ──────────────────────────────────────────────────────────────────────
clips, dropped = K.load_clips()
signer = np.array([r["signer"] for r in clips]); src = np.array([r["source"] for r in clips])
lab = np.array([r["label"] for r in clips])
hold = np.isin(signer, list(C.HOLDOUT_SIGNERS))
test = hold & np.isin(lab, C.ROUND2_SIGNS)
train = ~hold
if test.sum() == 0:
    raise SystemExit(f"No usable clips from {sorted(C.HOLDOUT_SIGNERS)} - did steps 2-4 run after Badea recorded?")
log(f"usable clips: {len(clips)} | left out: {dropped}")
log(f"TEST  (never seen by either model): {int(test.sum())} clips from {sorted(set(signer[test]))}")
log(f"TRAIN (new model): {int(train.sum())} clips = WLASL {int((train & (src=='wlasl')).sum())} + friends {int((train & (src=='portal')).sum())} "
    f"({', '.join(sorted(set(signer[train & (src=='portal')])))})")
X = K.feature_matrix(clips)

# ── OLD model ─────────────────────────────────────────────────────────────────
old = joblib.load(C.BASELINE_MODEL)
old_labels = list(old["labels"])
log(f"OLD model: {os.path.basename(C.BASELINE_MODEL)}  ({len(old_labels)} signs, settings {old['params']})")

# ── NEW model: same settings as the old one, more data ───────────────────────
labels = sorted(set(lab[train]))
L = {l: i for i, l in enumerate(labels)}
y_tr = np.array([L[l] for l in lab[train]])
idx_all = np.where(train)[0]
rng = np.random.default_rng(C.RANDOM_SEED)
capped = K.cap_training(idx_all, clips, rng)              # max 20 takes per (signer, sign)
pos = {i: k for k, i in enumerate(idx_all)}
t = time.time()
new = RandomForestClassifier(n_estimators=old.get("n_estimators", C.RF_TREES), class_weight="balanced_subsample",
                             random_state=C.RANDOM_SEED, n_jobs=-1, **old["params"])
new.fit(X[capped], y_tr[[pos[i] for i in capped]])
log(f"NEW model trained on {len(capped)} clips (after the 20-per-person cap) in {time.time()-t:.0f}s")

# ── predict the same test clips with both ────────────────────────────────────
def predict(model, model_labels, Xt):
    P = np.zeros((len(Xt), len(model_labels))); P[:, model.classes_] = model.predict_proba(Xt)
    return P
ti = np.where(test)[0]
truth = lab[ti]
res = {}
for name, model, mlabels in [("OLD", old["classifier"], old_labels), ("NEW", new, labels)]:
    P = predict(model, mlabels, X[ti]); order = np.argsort(-P, 1)
    pred = np.array([mlabels[j] for j in order[:, 0]])
    top3 = [[mlabels[j] for j in order[i, :3]] for i in range(len(ti))]
    res[name] = dict(pred=pred, top3=top3, conf=P.max(1))

def scores(pred, top3, mask):
    yt, yp = truth[mask], pred[mask]
    return dict(clips=int(mask.sum()), accuracy=round(float((yt == yp).mean()), 4),
                macro_f1=round(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0), 4),
                top3=round(float(np.mean([truth[i] in top3[i] for i in np.where(mask)[0]])), 4))

parts = {"ALL hold-out clips": np.ones(len(ti), bool)}
for s in sorted(set(signer[ti])): parts[f"signer {s}"] = signer[ti] == s
PRIO = ["stop", "enough", "ok", "hello", "no", "help"]
parts["Part A signs (stop enough ok hello no help)"] = np.isin(truth, PRIO)
parts["Part B signs"] = ~np.isin(truth, PRIO)
summary = dict(run=RUN, created=stamp, holdout=sorted(C.HOLDOUT_SIGNERS), test_signers=sorted(set(signer[ti])),
               baseline_model=C.BASELINE_MODEL, train_clips_new=len(capped), results={})
for p, m in parts.items():
    summary["results"][p] = {n: scores(res[n]["pred"], res[n]["top3"], m) for n in ("OLD", "NEW")}

# bootstrap: is the macro-F1 gain real? (resample test clips 2000x)
rng2 = np.random.default_rng(0); gains = []
for _ in range(2000):
    b = rng2.integers(0, len(ti), len(ti)); yt = truth[b]; ls = sorted(set(yt))
    gains.append(f1_score(yt, res["NEW"]["pred"][b], labels=ls, average="macro", zero_division=0)
                 - f1_score(yt, res["OLD"]["pred"][b], labels=ls, average="macro", zero_division=0))
lo, hi = np.percentile(gains, [2.5, 97.5])
summary["macro_f1_gain_95ci"] = [round(float(lo), 4), round(float(hi), 4)]

# per sign
per = []
for s in C.ROUND2_SIGNS:
    m = truth == s
    if not m.any(): continue
    o, n = res["OLD"]["pred"][m], res["NEW"]["pred"][m]
    per.append(dict(sign=s, test_clips=int(m.sum()),
                    old_correct=int((o == s).sum()), new_correct=int((n == s).sum()),
                    old_acc=round(float((o == s).mean()), 3), new_acc=round(float((n == s).mean()), 3),
                    change=round(float((n == s).mean() - (o == s).mean()), 3),
                    old_mostly_confused_with=collections.Counter(o[o != s]).most_common(1)[0][0] if (o != s).any() else "",
                    new_mostly_confused_with=collections.Counter(n[n != s]).most_common(1)[0][0] if (n != s).any() else ""))
K.write_csv(os.path.join(RUN, "per_sign.csv"), per)
K.write_csv(os.path.join(RUN, "predictions.csv"), [dict(clip_id=clips[i]["clip_id"], signer=signer[i], true_sign=truth[k],
    old_pred=res["OLD"]["pred"][k], new_pred=res["NEW"]["pred"][k],
    old_top3=" | ".join(res["OLD"]["top3"][k]), new_top3=" | ".join(res["NEW"]["top3"][k]),
    new_confidence=round(float(res["NEW"]["conf"][k]), 3)) for k, i in enumerate(ti)])

# success criteria fixed BEFORE the results (asl/round2/MEASUREMENT_PLAN.md)
a = summary["results"]["ALL hold-out clips"]
improved_A = sum(1 for r in per if r["sign"] in PRIO and r["change"] > 0)
crit = {"macro-F1 up by >= 0.10": a["NEW"]["macro_f1"] - a["OLD"]["macro_f1"] >= 0.10,
        "95% interval of the gain above 0": lo > 0,
        "at least 4 of 6 Part-A signs improved": improved_A >= 4}
crit = {k: bool(v) for k, v in crit.items()}          # numpy bool -> plain bool (for json)
summary["criteria"] = crit

# save the NEW model (does not replace any existing model)
os.makedirs(os.path.join(C.MODELS, "rf"), exist_ok=True)
out = os.path.join(C.MODELS, "rf", "asl_round2_rf_holdout.pkl")
if os.path.exists(out):
    os.replace(out, out.replace(".pkl", "_" + datetime.fromtimestamp(os.path.getmtime(out)).strftime("%Y%m%d_%H%M%S") + ".pkl"))
joblib.dump(dict(classifier=new, model_type="RandomForest", params=old["params"], labels=labels, names=old.get("names", {}),
                 feature="asl_features.clip_features", t_steps=C.T_STEPS, flip_like_app=C.FLIP_LIKE_APP,
                 trained_on=dict(clips=len(capped), excludes=sorted(C.HOLDOUT_SIGNERS)), created=stamp,
                 status="round-2 test model (hold-out people excluded)"), out, compress=3)
summary["new_model_file"] = out
summary["minutes"] = round((time.time() - T0) / 60, 1)
json.dump(summary, open(os.path.join(RUN, "summary.json"), "w"), indent=2)

# ── screen report ─────────────────────────────────────────────────────────────
log("\n============ ROUND 2 TEST: people neither model has seen ============")
log(f"{'':46}{'OLD':>9}{'NEW':>9}{'change':>9}")
for p, d in summary["results"].items():
    log(f"{p:<46}{d['OLD']['accuracy']:>9.1%}{d['NEW']['accuracy']:>9.1%}{d['NEW']['accuracy']-d['OLD']['accuracy']:>+9.1%}   accuracy  ({d['NEW']['clips']} clips)")
    log(f"{'':<46}{d['OLD']['macro_f1']:>9.3f}{d['NEW']['macro_f1']:>9.3f}{d['NEW']['macro_f1']-d['OLD']['macro_f1']:>+9.3f}   macro-F1")
    log(f"{'':<46}{d['OLD']['top3']:>9.1%}{d['NEW']['top3']:>9.1%}{d['NEW']['top3']-d['OLD']['top3']:>+9.1%}   top-3")
log(f"\nmacro-F1 gain, 95% interval: {lo:+.3f} to {hi:+.3f}")
log("\nper sign (accuracy OLD -> NEW):")
for r in sorted(per, key=lambda r: r["change"]):
    log(f"  {r['sign']:<9} {r['old_acc']:>5.0%} -> {r['new_acc']:>5.0%}  ({r['change']:+.0%})   {r['test_clips']} clips"
        + (f"   now confused with: {r['new_mostly_confused_with']}" if r['new_mostly_confused_with'] else ""))
log("\nsuccess criteria (set before the test):")
for k, v in crit.items(): log(f"  [{'PASS' if v else 'FAIL'}] {k}")
log(f"\nreports: {RUN}\nnew model: {out}\ntime: {summary['minutes']} min")
open(os.path.join(RUN, "report.txt"), "w", encoding="utf-8").write("\n".join(LOG))
