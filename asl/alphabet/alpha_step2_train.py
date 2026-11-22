"""ALPHABET STEP 2 - train the letter model and test it on VOLUNTEERS IT HAS NEVER SEEN.

  * 5 rounds: each round 2 of the 10 volunteers are the test people, the other 8 train the model.
    -> every image is predicted once by a model that never saw that person.
  * Two small models are compared: Random Forest and a small neural network (MLP). Both are light.
  * The final model is then trained on all 10 volunteers and saved.

    python asl\\alphabet\\alpha_step2_train.py
Outputs: asl/alphabet/report_<date_time>/ (summary, per_letter.csv, confusions.csv)
         asl/models/alphabet/asl_alphabet.pkl  (older file kept with a date if it exists)
"""
import collections, json, os, sys, time
from datetime import datetime
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
d = np.load(os.path.join(HERE, "landmarks.npz"), allow_pickle=True)
X, y, vol = d["X"], d["y"].astype(str), d["vol"].astype(str)
V2 = "--v1" not in sys.argv              # default: v2 features (with the extra hints)
if V2:
    sys.path.insert(0, HERE); from alpha_features import upgrade_v1_to_v2
    X = upgrade_v1_to_v2(X)
print(f"features: {'v2 (with hints)' if V2 else 'v1'} - {X.shape[1]} numbers per image")
labels = sorted(set(y)); L = {l: i for i, l in enumerate(labels)}; yi = np.array([L[l] for l in y]); vols = sorted({str(v) for v in vol}, key=lambda s: int(s[1:]))
print(f"{len(X)} images, {len(labels)} classes, volunteers {vols}")
stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); RUN = os.path.join(HERE, f"report_{stamp}" + ("_v2" if V2 else "_v1")); os.makedirs(RUN)
models = {
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=42),
    "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300,
                                                                  early_stopping=True, random_state=42)),
}
groups = [vols[i:i + 2] for i in range(0, len(vols), 2)]
res = {}
for name, make in models.items():
    pred = np.empty(len(y), dtype=object); t = time.time()
    for g in groups:
        te = np.isin(vol, g); m = make().fit(X[~te], yi[~te]); pred[te] = [labels[j] for j in m.predict(X[te])]
        print(f"  {name}: test volunteers {g} -> accuracy {np.mean(pred[te] == y[te]):.1%}")
    acc = float(np.mean(pred == y)); f1 = f1_score(y, pred, average="macro")
    res[name] = dict(pred=pred, accuracy=round(acc, 4), macro_f1=round(float(f1), 4), seconds=round(time.time() - t, 1))
    print(f"{name}: accuracy on unseen volunteers {acc:.1%}  macro-F1 {f1:.3f}\n")
best = max(res, key=lambda k: res[k]["macro_f1"])
pred = res[best]["pred"]
per = []
for l in labels:
    m = y == l; wrong = collections.Counter(pred[m & (pred != y)])
    per.append(dict(letter=l, images=int(m.sum()), accuracy=round(float(np.mean(pred[m] == l)), 3),
                    confused_with="; ".join(f"{k} ({v})" for k, v in wrong.most_common(2))))
import csv
with open(os.path.join(RUN, "per_letter.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
pairs = collections.Counter((a, b) for a, b in zip(y, pred) if a != b).most_common(15)
final = models[best]().fit(X, yi)   # predicts label INDEXES -> labels[i]
t = time.time(); [final.predict(X[i:i + 1]) for i in range(100)]; ms = (time.time() - t) / 100 * 1000
outdir = os.path.join(PROJECT, "asl", "models", "alphabet"); os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, "asl_alphabet.pkl")
if os.path.exists(out): os.replace(out, out.replace(".pkl", "_" + datetime.fromtimestamp(os.path.getmtime(out)).strftime("%Y%m%d_%H%M%S") + ".pkl"))
joblib.dump(dict(classifier=final, model_type=best, labels=labels, feature="alpha_features.hand_features_v2" if V2 else "alpha_features.hand_features",
                 trained_on=f"ASL-HG raw images, {len(X)} images, 10 volunteers", created=stamp,
                 note="J and Z are moving letters; the still photos cannot show the movement"), out, compress=3)
json.dump(dict({k: {kk: vv for kk, vv in v.items() if kk != "pred"} for k, v in res.items()}, best=best,
               ms_per_letter=round(ms, 2), model_file=out, top_confusions=[[a, b, n] for (a, b), n in pairs]),
          open(os.path.join(RUN, "summary.json"), "w"), indent=2)
print("========== LETTERS: tested on volunteers the model never saw ==========")
for k, v in res.items(): print(f"  {k:<13} accuracy {v['accuracy']:.1%}   macro-F1 {v['macro_f1']:.3f}   ({v['seconds']}s)")
print(f"best: {best}  |  {ms:.1f} ms per letter  |  size {os.path.getsize(out)/1e6:.1f} MB")
print("weakest letters:", ", ".join(f"{p['letter']} {p['accuracy']:.0%}" for p in sorted(per, key=lambda p: p["accuracy"])[:6]))
print("most confused  :", ", ".join(f"{a}->{b} ({n})" for (a, b), n in pairs[:8]))
print(f"model: {out}\nreport: {RUN}")
