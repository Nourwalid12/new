"""Move clips that were uploaded under the wrong sign to the correct sign.

Reads asl/round2/relabel.csv (rows whose correct_label is a sign, not EXCLUDE).
For each clip:  database label -> correct label,  video file -> correct sign folder.
Nothing is deleted. A backup of portal.db is made first.

    python asl\\round2\\apply_relabel.py            (preview only, changes nothing)
    python asl\\round2\\apply_relabel.py --apply    (does it)
"""
import csv, os, sqlite3, shutil, sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = os.path.join(ROOT, "dataset", "asl_remote", "portal.db")
VIDEOS = os.path.join(ROOT, "dataset", "asl_remote", "videos")
RELABEL = os.path.join(ROOT, "asl", "round2", "relabel.csv")
LOG = os.path.join(ROOT, "asl", "round2", "relabel_applied.csv")
apply = "--apply" in sys.argv

rows = [r for r in csv.DictReader(open(RELABEL, encoding="utf-8")) if r["correct_label"] != "EXCLUDE"]
con = sqlite3.connect(DB, timeout=30)
plan, skipped = [], []
for r in rows:
    db = con.execute("select label, filename from recordings where id=?", (r["recording_id"],)).fetchone()
    if not db:
        skipped.append((r["recording_id"], "not in database")); continue
    label, fn = db
    if label == r["correct_label"]:
        skipped.append((r["recording_id"], "already fixed")); continue
    if label != r["uploaded_as"]:
        skipped.append((r["recording_id"], f"label is {label}, expected {r['uploaded_as']}")); continue
    parts = fn.split("/")                        # session/signer/label/file
    base = parts[-1].replace(f"_{label}_", f"_{r['correct_label']}_", 1)
    new_fn = "/".join(parts[:-2] + [r["correct_label"], base])
    plan.append((r["recording_id"], label, r["correct_label"], fn, new_fn))

from collections import Counter
print(f"Clips to move: {len(plan)}   skipped: {len(skipped)}")
for (a, b), n in Counter((p[1], p[2]) for p in plan).items():
    print(f"   {a:>8}  ->  {b:<8} {n} clips")
for s in skipped[:10]:
    print("   skipped:", *s)

if not apply:
    print("\nPreview only. Nothing changed. Run again with --apply to do it.")
    sys.exit()

backup = DB + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S")
shutil.copy2(DB, backup)
print("Database backup:", backup)
done = 0
with open(LOG, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for rid, old, new, fn, new_fn in plan:
        src, dst = os.path.join(VIDEOS, fn), os.path.join(VIDEOS, new_fn)
        if not os.path.exists(src):
            print("   missing file, skipped:", fn); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(src, dst)
        con.execute("update recordings set label=?, filename=? where id=?", (new, new_fn, rid))
        con.commit()
        w.writerow([datetime.now().isoformat(timespec="seconds"), rid, old, new, fn, new_fn])
        done += 1
print(f"Done: {done} clips moved to the correct sign.")
