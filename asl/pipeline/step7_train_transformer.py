"""STEP 7 - Model 5: Landmark-based Transformer (SPOTER-style), compared with Random Forest
on the SAME round-2 test as step 6: people neither model has ever seen.

  Input  : MediaPipe hand landmarks -> 32 time steps x 94 numbers per step
           (per hand: 21 points relative to the wrist / hand size, wrist path, "hand seen" flag;
            + wrist speed of both hands). Same features as Random Forest, kept as a SEQUENCE.
  Model  : linear embedding -> + position -> [CLS] token -> Transformer Encoder
           (multi-head self-attention, every time step looks at every other) -> sign probabilities
  Train  : WLASL + friends (S02 S03 S04 S06), the hold-out people are NEVER used (config.HOLDOUT_SIGNERS)
           1) train with a validation group (one friend + some WLASL people) to find the best number of epochs
           2) retrain on all training people for that many epochs
  Test   : every usable clip of the hold-out people for the 16 round-2 signs (same clips as step 6).
           Random Forest (same settings as step 6) is trained on the same clips and tested too.

Run:   python asl\\pipeline\\step7_train_transformer.py            (full, ~10-20 min on a laptop CPU)
       python asl\\pipeline\\step7_train_transformer.py --quick    (2-3 min check that everything runs)
Outputs: asl/combined/reports/transformer_<date_time>/   summary.json, per_sign.csv, predictions.csv,
                                                          training_curve.csv/png, report.txt
         asl/models/transformer/asl_transformer_holdout.pt   (+ .onnx if the onnx package is installed)
Nothing existing is changed or overwritten (older model files are kept with a date in the name).
"""
import argparse, collections, json, os, sys, time, platform
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import common as K
from asl_features import clip_features, PER_HAND

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="few epochs, only to check that everything runs")
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--steps", type=int, default=32, help="time steps per clip")
args = ap.parse_args()
EPOCHS = 12 if args.quick else args.epochs
T = args.steps
torch.manual_seed(C.RANDOM_SEED); np.random.seed(C.RANDOM_SEED)
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

T0 = time.time()
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN = os.path.join(C.REPORTS, f"transformer_{stamp}" + ("_quick" if args.quick else "")); os.makedirs(RUN)
MOD = os.path.join(C.MODELS, "transformer"); os.makedirs(MOD, exist_ok=True)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ── data ──────────────────────────────────────────────────────────────────────
clips, dropped = K.load_clips()
signer = np.array([r["signer"] for r in clips]); src = np.array([r["source"] for r in clips])
lab = np.array([r["label"] for r in clips])
hold = np.isin(signer, list(C.HOLDOUT_SIGNERS))
test_idx = np.where(hold & np.isin(lab, C.ROUND2_SIGNS))[0]
train_all = np.where(~hold)[0]
if len(test_idx) == 0:
    raise SystemExit(f"No usable clips from {sorted(C.HOLDOUT_SIGNERS)} - run steps 2-4 first.")
labels = sorted(set(lab[train_all])); L = {l: i for i, l in enumerate(labels)}
y = np.array([L.get(l, -1) for l in lab])
rng = np.random.default_rng(C.RANDOM_SEED)
train_all = K.cap_training(train_all, clips, rng)            # max 20 takes per (signer, sign), as for RF

# validation group (only to choose the number of epochs): one friend + ~15% of WLASL people
friends = sorted(set(signer[train_all][src[train_all] == "portal"]))
val_friend = "P_S04" if "P_S04" in friends else friends[-1]
wl = sorted(set(signer[train_all][src[train_all] == "wlasl"]))
val_wl = set(rng.choice(wl, max(1, len(wl) // 7), replace=False))
is_val = np.array([(signer[i] == val_friend) or (signer[i] in val_wl) for i in train_all])
tr_idx, va_idx = train_all[~is_val], train_all[is_val]
log(f"usable clips: {len(clips)} | left out: {dropped}")
log(f"signs: {len(labels)} | time steps: {T} | features per step: {2*PER_HAND + 4}")
log(f"TRAIN {len(train_all)} clips (after 20-per-person cap) = WLASL {int((src[train_all]=='wlasl').sum())} + friends {int((src[train_all]=='portal').sum())} {friends}")
log(f"  epoch-selection split: train {len(tr_idx)} / validation {len(va_idx)} (friend {val_friend} + {len(val_wl)} WLASL people)")
log(f"TEST {len(test_idx)} clips from {sorted(set(signer[test_idx]))} - never used for training or choosing anything")

LM = {}
for i in set(train_all) | set(test_idx):
    LM[i] = K.load_landmarks(clips[i]["clip_id"])

def seq_features(lm, pr, steps):
    v = clip_features(lm, pr, steps)
    if v is None: return np.zeros((steps, 2 * PER_HAND + 4), np.float32)
    a = v[:steps * 2 * PER_HAND].reshape(steps, 2 * PER_HAND)
    b = v[steps * 2 * PER_HAND:].reshape(steps, 4)
    return np.concatenate([a, b], 1)

def augment(lm, pr):
    """random small changes, training only: trim start/end, speed, rotation"""
    lm = lm.copy(); n = len(pr)
    if n > 8:
        a = rng.integers(0, max(1, n // 10) + 1); b = n - rng.integers(0, max(1, n // 10) + 1)
        k = max(4, int((b - a) * rng.uniform(0.8, 1.2)))
        idx = np.clip(np.linspace(a, b - 1, k).round().astype(int), 0, n - 1)
        lm, pr = lm[idx], pr[idx]
    th = np.deg2rad(rng.uniform(-12, 12)); c, s = np.cos(th), np.sin(th)
    x, yv = lm[..., 0] - 0.5, lm[..., 1] - 0.5
    lm[..., 0] = np.where(pr[..., None] > 0, c * x - s * yv + 0.5, 0)
    lm[..., 1] = np.where(pr[..., None] > 0, s * x + c * yv + 0.5, 0)
    return lm, pr

def batch_features(idx, aug):
    out = []
    for i in idx:
        lm, pr = LM[i]
        if aug: lm, pr = augment(lm, pr)
        out.append(seq_features(lm, pr, T))
    return np.stack(out)

X_test = batch_features(test_idx, False)

# ── model ─────────────────────────────────────────────────────────────────────
class LandmarkTransformer(nn.Module):
    def __init__(self, n_in, n_cls, steps, d=96, heads=4, layers=3, ff=192, drop=0.2):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, steps + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, n_cls))
    def forward(self, x):                                   # x: (batch, steps, features)
        h = self.emb(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
        h = self.enc(h)
        return self.head(self.norm(h[:, 0]))

n_in = 2 * PER_HAND + 4
def make_model(): return LandmarkTransformer(n_in, len(labels), T)

def norm_stats(Xs):
    m = Xs.reshape(-1, Xs.shape[-1]).mean(0); s = Xs.reshape(-1, Xs.shape[-1]).std(0) + 1e-4
    return m.astype(np.float32), s.astype(np.float32)

def run(train_idx, epochs, val_idx=None, tag=""):
    model = make_model()
    mu, sd = norm_stats(batch_features(train_idx, False))
    cnt = np.bincount(y[train_idx], minlength=len(labels)).astype(np.float32)
    w = torch.tensor(np.where(cnt > 0, cnt.sum() / (len(labels) * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(train_idx) / 64)), pct_start=0.15)
    Xv = torch.tensor((batch_features(val_idx, False) - mu) / sd) if val_idx is not None else None
    hist = []
    for ep in range(1, epochs + 1):
        model.train(); perm = rng.permutation(train_idx); tl = 0.0
        for b in range(0, len(perm), 64):
            ib = perm[b:b + 64]
            xb = torch.tensor((batch_features(ib, True) - mu) / sd); yb = torch.tensor(y[ib])
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item() * len(ib)
        row = dict(epoch=ep, train_loss=round(tl / len(perm), 4))
        if Xv is not None:
            model.eval()
            with torch.no_grad(): pv = model(Xv).argmax(1).numpy()
            yv = y[val_idx]
            row.update(val_accuracy=round(float((pv == yv).mean()), 4),
                       val_macro_f1=round(f1_score(yv, pv, labels=np.unique(yv), average="macro", zero_division=0), 4))
        hist.append(row)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            log(f"  {tag} epoch {ep:>3}/{epochs}  loss {row['train_loss']:.3f}" +
                (f"  val acc {row['val_accuracy']:.3f}  val F1 {row['val_macro_f1']:.3f}" if Xv is not None else "") +
                f"   ({(time.time()-T0)/60:.1f} min)")
    return model, mu, sd, hist

# 1) choose the number of epochs on the validation people
log("\n[1/3] Transformer: choosing the number of epochs on validation people")
_, _, _, hist = run(tr_idx, EPOCHS, va_idx, "select")
f1s = np.array([h["val_macro_f1"] for h in hist])
smooth = np.convolve(f1s, np.ones(5) / 5, mode="same") if len(f1s) >= 5 else f1s
best_ep = int(np.argmax(smooth)) + 1
best_ep = max(best_ep, min(10, EPOCHS))
log(f"  best number of epochs: {best_ep} (validation macro-F1 {f1s[best_ep-1]:.3f})")

# 2) retrain on ALL training people
log(f"\n[2/3] Transformer: final training on all {len(train_all)} training clips for {best_ep} epochs")
t = time.time(); model, mu, sd, hist2 = run(train_all, best_ep, None, "final"); fit_s = time.time() - t
model.eval()
with torch.no_grad():
    P_tr = torch.softmax(model(torch.tensor((X_test - mu) / sd)), 1).numpy()
xs = torch.tensor((X_test[:1] - mu) / sd); t = time.time()
with torch.no_grad():
    for _ in range(50): model(xs)
tr_ms = (time.time() - t) / 50 * 1000

# 3) Random Forest on exactly the same training clips (same settings as step 6)
log("\n[3/3] Random Forest on the same training clips (for a fair comparison)")
import joblib
params = joblib.load(C.BASELINE_MODEL)["params"] if os.path.exists(C.BASELINE_MODEL) else dict(max_features="sqrt", min_samples_leaf=2)
Xrf = np.stack([clip_features(*LM[i], C.T_STEPS) for i in train_all])
rf = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced_subsample", random_state=C.RANDOM_SEED,
                            n_jobs=-1, **params).fit(Xrf, y[train_all])
Xrf_te = np.stack([clip_features(*LM[i], C.T_STEPS) for i in test_idx])
P_rf = np.zeros((len(test_idx), len(labels))); P_rf[:, rf.classes_] = rf.predict_proba(Xrf_te)
t = time.time(); [rf.predict_proba(Xrf_te[:1]) for _ in range(20)]; rf_ms = (time.time() - t) / 20 * 1000

# ── results ───────────────────────────────────────────────────────────────────
truth = lab[test_idx]
res = {}
for name, P in [("RandomForest", P_rf), ("Transformer", P_tr)]:
    o = np.argsort(-P, 1)
    res[name] = dict(pred=np.array([labels[j] for j in o[:, 0]]), top3=[[labels[j] for j in o[i, :3]] for i in range(len(o))],
                     conf=P.max(1))
def scores(name, m):
    yt, yp = truth[m], res[name]["pred"][m]
    return dict(clips=int(m.sum()), accuracy=round(float((yt == yp).mean()), 4),
                macro_f1=round(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0), 4),
                top3=round(float(np.mean([truth[i] in res[name]["top3"][i] for i in np.where(m)[0]])), 4))
PRIO = ["stop", "enough", "ok", "hello", "no", "help"]
parts = {"ALL hold-out clips": np.ones(len(test_idx), bool),
         "Part A signs": np.isin(truth, PRIO), "Part B signs": ~np.isin(truth, PRIO)}
summary = dict(run=RUN, quick=args.quick, created=stamp, test_signers=sorted(set(signer[test_idx])), time_steps=T,
               epochs=best_ep, train_clips=len(train_all), labels=labels, results={})
for p, m in parts.items():
    summary["results"][p] = {n: scores(n, m) for n in res}

rng2 = np.random.default_rng(0); gains = []
for _ in range(2000):
    b = rng2.integers(0, len(truth), len(truth)); ls = sorted(set(truth[b]))
    gains.append(f1_score(truth[b], res["Transformer"]["pred"][b], labels=ls, average="macro", zero_division=0)
                 - f1_score(truth[b], res["RandomForest"]["pred"][b], labels=ls, average="macro", zero_division=0))
lo, hi = np.percentile(gains, [2.5, 97.5])
summary["transformer_minus_rf_macro_f1_95ci"] = [round(float(lo), 4), round(float(hi), 4)]

per = []
for s in C.ROUND2_SIGNS:
    m = truth == s
    if not m.any(): continue
    a, b = res["RandomForest"]["pred"][m], res["Transformer"]["pred"][m]
    per.append(dict(sign=s, test_clips=int(m.sum()), rf_acc=round(float((a == s).mean()), 3), transformer_acc=round(float((b == s).mean()), 3),
                    difference=round(float((b == s).mean() - (a == s).mean()), 3),
                    transformer_confused_with=collections.Counter(b[b != s]).most_common(1)[0][0] if (b != s).any() else ""))
K.write_csv(os.path.join(RUN, "per_sign.csv"), per)
K.write_csv(os.path.join(RUN, "training_curve.csv"), hist)
K.write_csv(os.path.join(RUN, "predictions.csv"), [dict(clip_id=clips[i]["clip_id"], signer=signer[i], true_sign=truth[k],
    rf_pred=res["RandomForest"]["pred"][k], transformer_pred=res["Transformer"]["pred"][k],
    transformer_top3=" | ".join(res["Transformer"]["top3"][k]), transformer_confidence=round(float(res["Transformer"]["conf"][k]), 3))
    for k, i in enumerate(test_idx)])
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["epoch"] for h in hist], [h["val_macro_f1"] for h in hist], label="validation macro-F1")
    ax.axvline(best_ep, ls="--", c="gray", label=f"chosen: {best_ep} epochs"); ax.set_xlabel("epoch"); ax.legend()
    ax.set_title("Transformer - choosing the number of epochs"); plt.tight_layout(); plt.savefig(os.path.join(RUN, "training_curve.png"), dpi=120); plt.close()
except Exception:
    pass

# save model (never overwrite)
out = os.path.join(MOD, "asl_transformer_holdout.pt" if not args.quick else f"quick_{stamp}.pt")
if os.path.exists(out):
    os.replace(out, out.replace(".pt", "_" + datetime.fromtimestamp(os.path.getmtime(out)).strftime("%Y%m%d_%H%M%S") + ".pt"))
torch.save(dict(state_dict=model.state_dict(), labels=labels, mean=mu, std=sd, time_steps=T, n_in=n_in,
                arch=dict(d=96, heads=4, layers=3, ff=192), feature="asl_features.clip_features (as sequence)",
                excludes=sorted(C.HOLDOUT_SIGNERS), epochs=best_ep, created=stamp, torch=torch.__version__), out)
n_params = sum(p.numel() for p in model.parameters())
size_mb = os.path.getsize(out) / 1e6
onnx_path = ""
try:
    onnx_path = out.replace(".pt", ".onnx")
    torch.onnx.export(model, torch.zeros(1, T, n_in), onnx_path, input_names=["landmarks"], output_names=["logits"], dynamo=False)
except Exception as e:
    onnx_path = f"not exported ({type(e).__name__}) - only needed later for the Raspberry Pi"
summary.update(model_file=out, onnx=onnx_path, parameters=int(n_params), model_size_mb=round(size_mb, 2),
               transformer_fit_seconds=round(fit_s, 1), inference_ms_per_sign=dict(transformer=round(tr_ms, 2), random_forest=round(rf_ms, 2)),
               minutes=round((time.time() - T0) / 60, 1), machine=platform.platform())
json.dump(summary, open(os.path.join(RUN, "summary.json"), "w"), indent=2)

log("\n============ TRANSFORMER vs RANDOM FOREST: people neither model has seen ============")
log(f"{'':28}{'RandomForest':>14}{'Transformer':>14}{'difference':>12}")
for p, d in summary["results"].items():
    a, b = d["RandomForest"], d["Transformer"]
    log(f"{p:<28}{a['accuracy']:>14.1%}{b['accuracy']:>14.1%}{b['accuracy']-a['accuracy']:>+12.1%}   accuracy ({a['clips']} clips)")
    log(f"{'':<28}{a['macro_f1']:>14.3f}{b['macro_f1']:>14.3f}{b['macro_f1']-a['macro_f1']:>+12.3f}   macro-F1")
    log(f"{'':<28}{a['top3']:>14.1%}{b['top3']:>14.1%}{b['top3']-a['top3']:>+12.1%}   top-3")
log(f"\nTransformer - RF macro-F1, 95% interval: {lo:+.3f} to {hi:+.3f}"
    + ("  -> Transformer clearly better" if lo > 0 else "  -> RF clearly better" if hi < 0 else "  -> no clear winner"))
log("\nper sign (accuracy RF -> Transformer):")
for r in sorted(per, key=lambda r: r["difference"]):
    log(f"  {r['sign']:<9} {r['rf_acc']:>5.0%} -> {r['transformer_acc']:>5.0%}  ({r['difference']:+.0%})   {r['test_clips']} clips"
        + (f"   confused with: {r['transformer_confused_with']}" if r["transformer_confused_with"] else ""))
log(f"\nTransformer: {n_params:,} parameters, {size_mb:.2f} MB, {tr_ms:.1f} ms per sign | Random Forest {rf_ms:.1f} ms per sign")
log(f"model: {out}\nonnx : {onnx_path}\nreports: {RUN}\ntime: {summary['minutes']} min")
open(os.path.join(RUN, "report.txt"), "w", encoding="utf-8").write("\n".join(LOG))
