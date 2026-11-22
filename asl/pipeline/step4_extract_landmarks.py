"""STEP 4 - MediaPipe hand landmarks for every valid clip (the slow step).

* Frames are mirrored like app.py does with the webcam (config.FLIP_LIKE_APP).
* Up to 2 hands per frame; slot 0 = MediaPipe 'Right', slot 1 = 'Left'.
* Saves asl/combined/landmarks/<clip_id>.npz with lm (T,2,21,3), present (T,2), t (T,)
* Already-processed clips are skipped, so you can stop (Ctrl+C) and run it again to continue.
Options:  --limit N   process only N clips (quick test)
Output: landmarks/*.npz and reports/04_detection.csv
"""
import argparse, csv, os, sys, time
import cv2, numpy as np
import mediapipe as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); args = ap.parse_args()
os.makedirs(C.LANDMARKS, exist_ok=True); os.makedirs(C.REPORTS, exist_ok=True)
val = {r["clip_id"]: r for r in csv.DictReader(open(C.VALIDATION, encoding="utf-8"))}
rows = [r for r in csv.DictReader(open(C.MANIFEST, encoding="utf-8")) if val.get(r["clip_id"], {}).get("ok") == "1"]
if args.limit: rows = rows[:args.limit]
todo = [r for r in rows if not os.path.exists(os.path.join(C.LANDMARKS, r["clip_id"] + ".npz"))]
print(f"{len(rows)} valid clips, {len(rows)-len(todo)} already done, {len(todo)} to process")

t0 = time.time()
with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=C.MP_MODEL_COMPLEXITY,
                              min_detection_confidence=C.MP_MIN_DETECTION, min_tracking_confidence=0.5) as hands:
    for k, r in enumerate(todo):
        cap = cv2.VideoCapture(os.path.join(C.OUT, r["path"]))
        LM, PR, T = [], [], []
        while True:
            ok, fr = cap.read()
            if not ok: break
            if C.FLIP_LIKE_APP: fr = cv2.flip(fr, 1)
            res = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            lm = np.zeros((2, 21, 3), np.float32); pr = np.zeros(2, np.float32)
            if res.multi_hand_landmarks:
                for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    s = 0 if hd.classification[0].label == "Right" else 1
                    if pr[s]:
                        s = 1 - s
                        if pr[s]: continue
                    lm[s] = [(p.x, p.y, p.z) for p in hl.landmark]; pr[s] = 1
            LM.append(lm); PR.append(pr); T.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        cap.release()
        np.savez_compressed(os.path.join(C.LANDMARKS, r["clip_id"] + ".npz"),
                            lm=np.array(LM, np.float32), present=np.array(PR, np.float32), t=np.array(T, np.float32))
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            el = time.time() - t0
            print(f"  {k+1}/{len(todo)}   {el/60:.1f} min elapsed, ~{el/(k+1)*(len(todo)-k-1)/60:.1f} min left", flush=True)

# detection report for all valid clips
out = []
for r in rows:
    p = os.path.join(C.LANDMARKS, r["clip_id"] + ".npz")
    if not os.path.exists(p): continue
    z = np.load(p); pr = z["present"]
    anyh = pr.max(1) if len(pr) else np.zeros(0)
    out.append(dict(clip_id=r["clip_id"], source=r["source"], signer=r["signer"], label=r["label"],
                    frames=len(pr), hand_frames=int(anyh.sum()), hand_rate=round(float(anyh.mean()) if len(pr) else 0, 3),
                    two_hand_frames=int((pr.sum(1) == 2).sum()) if len(pr) else 0,
                    usable=int(anyh.sum() >= C.MIN_HAND_FRAMES)))
with open(os.path.join(C.REPORTS, "04_detection.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
for src in ("wlasl", "portal"):
    s = [o for o in out if o["source"] == src]
    if s:
        print(f"{src}: {len(s)} clips, usable {sum(o['usable'] for o in s)}, median hand-detection rate {sorted(o['hand_rate'] for o in s)[len(s)//2]:.2f}")
low = [o for o in out if not o["usable"]]
print(f"clips with too few hand frames (excluded from training): {len(low)}")
for o in low[:15]: print(f"  {o['clip_id']:<22} {o['label']:<10} hand in {o['hand_frames']}/{o['frames']} frames")
print(f"Saved: {os.path.join(C.REPORTS, '04_detection.csv')}   ({(time.time()-t0)/60:.1f} min)")
