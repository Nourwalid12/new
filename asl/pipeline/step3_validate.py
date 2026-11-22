"""STEP 3 - open every clip in the manifest and check it can be used.

Reads frames one by one (browser .webm files often report a wrong frame count
in their header, so the header is not trusted). Real duration comes from the
frame timestamps. Flags: unreadable, too few frames, too short / too long.
Output: asl/combined/validation.csv  (+ a summary on screen)
"""
import csv, os, sys, collections
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

os.makedirs(C.REPORTS, exist_ok=True)
rows = list(csv.DictReader(open(C.MANIFEST, encoding="utf-8")))
out = []
for k, r in enumerate(rows):
    p = os.path.join(C.OUT, r["path"])
    cap = cv2.VideoCapture(p)
    n, t_last, w, h = 0, 0.0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_hdr = cap.get(cv2.CAP_PROP_FPS)
    while cap.isOpened():
        ok, _ = cap.read()
        if not ok: break
        n += 1; t_last = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    cap.release()
    dur = t_last if t_last > 0 else (n / fps_hdr if 0 < fps_hdr < 120 else 0)
    problems = []
    if n == 0: problems.append("unreadable")
    elif n < C.MIN_FRAMES: problems.append(f"only {n} frames")
    if n and not (C.MIN_DURATION_S <= dur <= C.MAX_DURATION_S): problems.append(f"duration {dur:.2f}s")
    out.append(dict(clip_id=r["clip_id"], source=r["source"], signer=r["signer"], label=r["label"], frames=n,
                    duration_s=round(dur, 2), fps=round(n / dur, 1) if dur else 0, width=w, height=h,
                    ok=int(not problems), problem="; ".join(problems)))
    if k % 50 == 0: print(f"  {k}/{len(rows)}", flush=True)
with open(C.VALIDATION, "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
bad = [o for o in out if not o["ok"]]
print(f"\nchecked {len(out)}   usable {len(out)-len(bad)}   problems {len(bad)}")
for o in bad[:20]: print(f"  {o['clip_id']:<22} {o['label']:<10} {o['problem']}")
for src in ("wlasl", "portal"):
    s = [o for o in out if o["source"] == src and o["ok"]]
    if s:
        res = collections.Counter(str(o["width"]) + "x" + str(o["height"]) for o in s).most_common(3)
        print(f"{src}: {len(s)} ok | resolutions {res} | duration {min(o['duration_s'] for o in s)}-{max(o['duration_s'] for o in s)} s")
print(f"Saved: {C.VALIDATION}")
