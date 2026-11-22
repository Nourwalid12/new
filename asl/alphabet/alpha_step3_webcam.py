"""ALPHABET STEP 3 - add your friends' WEBCAM letter clips (round 4) to the dataset photos, and test fairly.

  * Reads the round-4 letter clips from the recording portal (labels letter_a ... letter_z), only clips that are
    not in asl/combined/exclude.csv / not EXCLUDE in asl/round2/relabel.csv.
  * MediaPipe on 5 frames of every clip (mirrored like the live tool) -> same 92 hint features as step 2.
  * Fair test, "leave one friend out": for each friend, train on ALL dataset photos + the OTHER friends' webcam
    clips, then test on that friend's clips. Compared with the photo-only model on the same clips.
    -> shows how much the webcam clips help on people the model has never seen.
  * Final model = photos + ALL friends' webcam clips -> asl/models/alphabet/asl_alphabet.pkl (old one kept with a date).
  J and Z move, so their still frames are trained but reported separately.

    python asl\\alphabet\\alpha_step3_webcam.py
Outputs: asl/alphabet/report_<date_time>_webcam/ (summary.json, per_letter.csv, per_friend.csv)
"""
import collections, csv, json, os, sqlite3, sys, time
from datetime import datetime
import cv2, numpy as np, joblib, mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from alpha_features import hand_features_v2, upgrade_v1_to_v2
DB = os.path.join(PROJECT, "dataset", "asl_remote", "portal.db"); VIDEOS = os.path.join(PROJECT, "dataset", "asl_remote", "videos")
CACHE = os.path.join(HERE, "webcam_landmarks_v2.npz")   # v2: frames read in order
T0 = time.time()

# ── 1. webcam clips -> features (cached: only new clips are processed) ────────────────
excl = set()
p = os.path.join(PROJECT, "asl", "combined", "exclude.csv")
if os.path.exists(p): excl = {r["clip_id"] for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
p = os.path.join(PROJECT, "asl", "round2", "relabel.csv")
if os.path.exists(p): excl |= {"portal_" + r["recording_id"][:12] for r in csv.DictReader(open(p, encoding="utf-8")) if r["correct_label"] == "EXCLUDE"}
import shutil, tempfile; _tmp = os.path.join(tempfile.gettempdir(), "portal_copy_letters.db"); shutil.copy2(DB, _tmp)   # read a copy, never the live database
con = sqlite3.connect(_tmp)
clips = [r for r in con.execute("select id, upper(trim(signer)), label, filename from recordings where label like 'letter_%'")
         if "portal_" + r[0][:12] not in excl]
cache = {}
if os.path.exists(CACHE):
    d = np.load(CACHE, allow_pickle=True); cache = {k: v for k, v in zip(d["ids"], d["feats"])}
todo = [c for c in clips if c[0] not in cache]
print(f"webcam letter clips: {len(clips)} ({len(todo)} new to process)")
with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, model_complexity=1, min_detection_confidence=0.5) as H:
    for k, (rid, s, lab, fn) in enumerate(todo):
        cap = cv2.VideoCapture(os.path.join(VIDEOS, fn)); frames = []
        while True:                                   # read the whole clip in order (jumping inside WebM gives broken frames)
            ok, fr = cap.read()
            if not ok: break
            frames.append(fr)
        feats = []
        for idx in np.linspace(len(frames) * 0.25, len(frames) * 0.8, 6).astype(int) if frames else []:
            fr = frames[min(idx, len(frames) - 1)]
            r = H.process(cv2.cvtColor(cv2.flip(fr, 1), cv2.COLOR_BGR2RGB))
            if r.multi_hand_landmarks:
                pts = [(q.x, q.y, q.z) for q in r.multi_hand_landmarks[0].landmark]
                feats.append(hand_features_v2(pts, r.multi_handedness[0].classification[0].label == "Left"))
        cap.release()
        cache[rid] = np.array(feats, np.float32) if feats else np.zeros((0, 92), np.float32)
        if (k + 1) % 50 == 0: print(f"  {k+1}/{len(todo)}  {(time.time()-T0)/60:.1f} min", flush=True)
ids = list(cache); np.savez_compressed(CACHE, ids=np.array(ids), feats=np.array([cache[i] for i in ids], dtype=object))
W = [(s, lab.replace("letter_", "").upper(), cache[rid]) for rid, s, lab, fn in clips if len(cache[rid])]
friends = sorted({w[0] for w in W})
print(f"usable webcam clips: {len(W)} from {friends}")

# ── 2. dataset photos ─────────────────────────────────────────────────────────
d = np.load(os.path.join(HERE, "landmarks.npz"), allow_pickle=True)
Xp, yp = upgrade_v1_to_v2(d["X"]), d["y"].astype(str)
labels = sorted(set(yp)); L = {l: i for i, l in enumerate(labels)}
WEIGHT = 30          # one webcam frame counts like 30 photos (photos: 26,000, webcam frames: a few thousand)
def make(): return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
def clip_pred(m, F):
    P = m.predict_proba(F).mean(0); o = np.argsort(-P); return labels[m.classes_[o[0]]], [labels[m.classes_[j]] for j in o[:3]]

# ── 3. leave one friend out ───────────────────────────────────────────────────
base = make().fit(Xp, [L[y] for y in yp])
rows, per_friend = [], []
for f in friends:
    tr = [w for w in W if w[0] != f]; te = [w for w in W if w[0] == f]
    Xw = np.concatenate([w[2] for w in tr]); yw = np.concatenate([[L[w[1]]] * len(w[2]) for w in tr])
    m = make().fit(np.concatenate([Xp, Xw]), np.concatenate([[L[y] for y in yp], yw]),
                   sample_weight=np.concatenate([np.ones(len(Xp)), np.full(len(Xw), WEIGHT)]))
    for s, t, F in te:
        a, a3 = clip_pred(base, F); b, b3 = clip_pred(m, F)
        rows.append(dict(friend=s, letter=t, photos_only=a, with_webcam=b, photos_only_top3=int(t in a3), with_webcam_top3=int(t in b3)))
    r = [x for x in rows if x["friend"] == f and x["letter"] not in "JZ"]
    per_friend.append(dict(friend=f, clips=len(r), photos_only=round(np.mean([x["photos_only"] == x["letter"] for x in r]), 3),
                           with_webcam=round(np.mean([x["with_webcam"] == x["letter"] for x in r]), 3)))
    print(f"  test on {f}: photos only {per_friend[-1]['photos_only']:.0%}  ->  + other friends' webcam clips {per_friend[-1]['with_webcam']:.0%}  ({len(r)} clips)")

# ── 4. report + final model ───────────────────────────────────────────────────
stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); RUN = os.path.join(HERE, f"report_{stamp}_webcam"); os.makedirs(RUN)
noJZ = [x for x in rows if x["letter"] not in "JZ"]
acc = lambda k: float(np.mean([x[k] == x["letter"] for x in noJZ])); top3 = lambda k: float(np.mean([x[k + "_top3"] for x in noJZ]))
per = []
for l in labels:
    r = [x for x in rows if x["letter"] == l]
    if r: per.append(dict(letter=l, clips=len(r), photos_only=round(np.mean([x["photos_only"] == l for x in r]), 2),
                          with_webcam=round(np.mean([x["with_webcam"] == l for x in r]), 2),
                          now_confused_with=collections.Counter(x["with_webcam"] for x in r if x["with_webcam"] != l).most_common(1)[0][0] if any(x["with_webcam"] != l for x in r) else ""))
for name, data in (("per_letter.csv", per), ("per_friend.csv", per_friend)):
    with open(os.path.join(RUN, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
Xw = np.concatenate([w[2] for w in W]); yw = np.concatenate([[L[w[1]]] * len(w[2]) for w in W])
final = make().fit(np.concatenate([Xp, Xw]), np.concatenate([[L[y] for y in yp], yw]),
                   sample_weight=np.concatenate([np.ones(len(Xp)), np.full(len(Xw), WEIGHT)]))
out = os.path.join(PROJECT, "asl", "models", "alphabet", "asl_alphabet.pkl")
if os.path.exists(out): os.replace(out, out.replace(".pkl", "_" + datetime.fromtimestamp(os.path.getmtime(out)).strftime("%Y%m%d_%H%M%S") + ".pkl"))
joblib.dump(dict(classifier=final, model_type="RandomForest", labels=labels, feature="alpha_features.hand_features_v2",
                 trained_on=f"ASL-HG photos ({len(Xp)}) + webcam clips of {friends} ({len(W)} clips)", created=stamp), out, compress=3)
summary = dict(webcam_clips=len(W), friends=friends, accuracy_photos_only=round(acc("photos_only"), 4), accuracy_with_webcam=round(acc("with_webcam"), 4),
               top3_photos_only=round(top3("photos_only"), 4), top3_with_webcam=round(top3("with_webcam"), 4), per_friend=per_friend, model=out,
               minutes=round((time.time() - T0) / 60, 1))
json.dump(summary, open(os.path.join(RUN, "summary.json"), "w"), indent=2)
print("\n======= LETTERS ON WEBCAM - each friend tested by a model that never saw them =======")
print(f"  photos only                 : {acc('photos_only'):.1%}   (top-3 {top3('photos_only'):.1%})")
print(f"  photos + friends' webcam    : {acc('with_webcam'):.1%}   (top-3 {top3('with_webcam'):.1%})    [{len(noJZ)} clips, J/Z not counted]")
print("  weakest now:", ", ".join(f"{p['letter']} {p['with_webcam']:.0%}" for p in sorted(per, key=lambda p: p["with_webcam"])[:7]))
print("  J / Z (moving letters, still frames):", ", ".join(f"{p['letter']} {p['photos_only']:.0%} -> {p['with_webcam']:.0%}" for p in per if p["letter"] in "JZ"))
print(f"model: {out}\nreport: {RUN}\ntime: {summary['minutes']} min")
