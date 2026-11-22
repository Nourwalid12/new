"""STEP 2 - build the combined training dataset as COPIES.

* WLASL clips of our signs are copied out of the zip into asl/combined/videos/wlasl/<label>/
* Portal recordings are copied into asl/combined/videos/portal/<signer>/<label>/
* Originals are only read, never changed.
* Exact duplicate files (same md5) are kept once; the dropped copy is listed.
* Signer IDs are made unique per source: WLASL signer 12 -> "W12", portal S03 -> "P_S03".
* Clips listed in asl/combined/exclude.csv (column clip_id) are skipped.
* Running again only copies what is missing (safe to repeat).
Output: asl/combined/manifest.csv
"""
import csv, json, os, sqlite3, sys, zipfile, hashlib, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

os.makedirs(C.VIDEOS, exist_ok=True); os.makedirs(C.REPORTS, exist_ok=True)
vocab = {r["gloss"] for r in csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig"))}
label = lambda g: C.MERGE.get(g, g)
excluded = {}
if os.path.exists(C.EXCLUDE):
    excluded = {r["clip_id"]: r.get("reason", "") for r in csv.DictReader(open(C.EXCLUDE, encoding="utf-8-sig"))}

relabel = {}
if os.path.exists(getattr(C, "RELABEL", "")):
    relabel = {r["recording_id"]: r["correct_label"] for r in csv.DictReader(open(C.RELABEL, encoding="utf-8"))}
n_relab = n_relab_ex = 0

rows, seen, dups = [], {}, []

def add(row, path_for_md5):
    h = hashlib.md5(open(path_for_md5, "rb").read()).hexdigest()
    if h in seen:
        dups.append((row["clip_id"], seen[h])); return False
    seen[h] = row["clip_id"]; row["md5"] = h; rows.append(row); return True

# WLASL
z = zipfile.ZipFile(C.WLASL_ZIP); names = z.namelist()
member = {n.split("/")[-1][:-4]: n for n in names if n.endswith(".mp4")}
index = json.loads(z.read(next(n for n in names if n.endswith("WLASL_v0.3.json"))))
n_w = 0
for g in index:
    if g["gloss"] not in vocab: continue
    for i in g["instances"]:
        vid = i["video_id"]
        if vid not in member: continue
        cid = f"wlasl_{vid}"
        if cid in excluded: continue
        lab = label(g["gloss"])
        dst = os.path.join(C.VIDEOS, "wlasl", lab.replace(" ", "_"), f"{vid}.mp4")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f: f.write(z.read(member[vid]))
        n_w += add(dict(clip_id=cid, source="wlasl", signer=f"W{i['signer_id']}", gloss=g["gloss"], label=lab,
                        original=f"{os.path.basename(C.WLASL_ZIP)}::{member[vid]}", path=os.path.relpath(dst, C.OUT),
                        split_wlasl=i.get("split", ""), variation=i.get("variation_id", ""), fps_meta=i.get("fps", "")), dst)

# Portal
con = sqlite3.connect(C.PORTAL_DB); con.row_factory = sqlite3.Row
n_p = 0
for r in con.execute("SELECT * FROM recordings ORDER BY server_ts"):
    src = os.path.join(C.PORTAL_VIDEOS, r["filename"])
    cid = f"portal_{r['id'][:12]}"
    gloss = r["label"]
    if r["id"] in relabel:                       # uploaded under the wrong sign (asl/round2/relabel.csv)
        if relabel[r["id"]] == "EXCLUDE": n_relab_ex += 1; continue
        if relabel[r["id"]] != gloss: gloss = relabel[r["id"]]; n_relab += 1
    if cid in excluded or not os.path.exists(src) or gloss not in vocab: continue
    lab = label(gloss)
    dst = os.path.join(C.VIDEOS, "portal", r["signer"].strip().upper(), lab.replace(" ", "_"), os.path.basename(src))
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)
    n_p += add(dict(clip_id=cid, source="portal", signer=f"P_{r['signer'].strip().upper()}", gloss=gloss, label=lab,
                    original=os.path.relpath(src, C.PROJECT), path=os.path.relpath(dst, C.OUT),
                    split_wlasl="", variation="", fps_meta=""), dst)

with open(C.MANIFEST, "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
with open(os.path.join(C.REPORTS, "02_duplicates_dropped.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["dropped_clip_id", "identical_to"]); wr.writerows(dups)
print(f"WLASL clips: {n_w}   portal clips: {n_p}   exact duplicates dropped: {len(dups)}   excluded by you: {len(excluded)}")
print(f"labels: {len({r['label'] for r in rows})}   signers: {len({r['signer'] for r in rows})} "
      f"(WLASL {len({r['signer'] for r in rows if r['source']=='wlasl'})}, portal {len({r['signer'] for r in rows if r['source']=='portal'})})")
print(f"relabelled (wrong sign at upload): {n_relab}   dropped by relabel.csv: {n_relab_ex}")
print(f"Manifest: {C.MANIFEST}")
