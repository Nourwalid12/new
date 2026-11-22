"""ALPHABET STEP 1 - MediaPipe hand points for every image in the ASL-HG dataset (read straight from the zip).

    python asl\\alphabet\\alpha_step1_landmarks.py                (letters A-Z, ~26,000 images, ~20-40 min)
    python asl\\alphabet\\alpha_step1_landmarks.py --digits       (also 0-9)
    python asl\\alphabet\\alpha_step1_landmarks.py --limit 200    (quick test)

Reads   : Downloads\\ASL_Raw_Images.zip   (never changed or unzipped)
Writes  : asl/alphabet/landmarks.npz  (features, letters, volunteers, file names) + detection report
Can be stopped (Ctrl+C) and run again: it saves progress every 1000 images.
"""
import argparse, collections, csv, os, sys, time, zipfile
import cv2, numpy as np, mediapipe as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from alpha_features import hand_features

ap = argparse.ArgumentParser(); ap.add_argument("--digits", action="store_true"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--zip", default=os.environ.get("ASL_ALPHA_ZIP") or os.path.join(os.path.expanduser("~"), "Downloads", "ASL_Raw_Images.zip"))
args = ap.parse_args()
OUT = os.path.join(HERE, "landmarks.npz"); PART = OUT + ".partial.npz"

z = zipfile.ZipFile(args.zip)
names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
keep = lambda c: c.isalpha() or (args.digits and c.isdigit())
names = [n for n in names if keep(n.split("/")[-2])]
if args.limit: names = names[::max(1, len(names) // args.limit)][:args.limit]
done = {}
if os.path.exists(PART):
    d = np.load(PART, allow_pickle=True); done = {f: (x, l, v) for f, x, l, v in zip(d["files"], d["X"], d["y"], d["vol"])}
todo = [n for n in names if n not in done]
print(f"{len(names)} images ({len({n.split('/')[-2] for n in names})} classes), {len(done)} already done, {len(todo)} to process")

miss = collections.Counter(); t0 = time.time()
def save(path):
    f = list(done); np.savez_compressed(path, X=np.stack([done[k][0] for k in f]), y=np.array([done[k][1] for k in f]),
                                        vol=np.array([done[k][2] for k in f]), files=np.array(f))
with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, model_complexity=1, min_detection_confidence=0.5) as hands:
    for k, n in enumerate(todo):
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        letter = n.split("/")[-2]; vol = n.split("/")[-1].split("_")[0]
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) if img is not None else None
        if not res or not res.multi_hand_landmarks:
            miss[letter] += 1; continue
        hl, hd = res.multi_hand_landmarks[0], res.multi_handedness[0]
        done[n] = (hand_features([(p.x, p.y, p.z) for p in hl.landmark], hd.classification[0].label == "Left"), letter, vol)
        if (k + 1) % 1000 == 0:
            save(PART); el = time.time() - t0
            print(f"  {k+1}/{len(todo)}  {el/60:.1f} min, ~{el/(k+1)*(len(todo)-k-1)/60:.1f} min left", flush=True)
save(OUT)
if os.path.exists(PART): os.remove(PART)
tot = collections.Counter(n.split("/")[-2] for n in names)
with open(os.path.join(HERE, "alpha_detection.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["letter", "images", "hand_not_found", "found_rate"])
    for c in sorted(tot): w.writerow([c, tot[c], miss[c], round(1 - miss[c] / tot[c], 3)])
print(f"hand found in {len(done)}/{len(names)} images ({len(done)/len(names):.1%})")
print("letters with most misses:", ", ".join(f"{c} {miss[c]}" for c, _ in miss.most_common(6)) or "none")
print(f"saved {OUT}   ({(time.time()-t0)/60:.1f} min)")
