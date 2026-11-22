"""STEP 1 - inventory of both sources. Read-only: writes only a report.

Counts clips per sign per source, unique signers, duplicates, and which signs
can be combined. Output: asl/combined/reports/01_inventory.csv and .txt
"""
import csv, json, os, sqlite3, sys, zipfile, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

os.makedirs(C.REPORTS, exist_ok=True)
vocab = {r["gloss"]: r for r in csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig"))}
label = lambda g: C.MERGE.get(g, g)

# WLASL: index + which mp4 files actually exist in the zip
z = zipfile.ZipFile(C.WLASL_ZIP)
names = z.namelist()
present = {n.split("/")[-1][:-4] for n in names if n.endswith(".mp4")}
index = json.loads(z.read(next(n for n in names if n.endswith("WLASL_v0.3.json"))))
wl = [dict(gloss=g["gloss"], **i) for g in index for i in g["instances"] if g["gloss"] in vocab]
wl_have = [w for w in wl if w["video_id"] in present]

# Portal
con = sqlite3.connect(C.PORTAL_DB); con.row_factory = sqlite3.Row
pr = [dict(r) for r in con.execute("SELECT * FROM recordings")]
pr_missing = [r for r in pr if not os.path.exists(os.path.join(C.PORTAL_VIDEOS, r["filename"]))]
pr_unknown = sorted({r["label"] for r in pr} - set(vocab))

rows = []
for lab in sorted({label(g) for g in vocab}):
    w = [x for x in wl_have if label(x["gloss"]) == lab]
    p = [x for x in pr if label(x["label"]) == lab and x not in pr_missing]
    rows.append(dict(label=lab, wlasl_listed=sum(label(x["gloss"]) == lab for x in wl), wlasl_clips=len(w),
                     wlasl_signers=len({x["signer_id"] for x in w}), portal_clips=len(p),
                     portal_signers=len({x["signer"] for x in p}),
                     portal_by_signer=" ".join(f"{s}:{n}" for s, n in sorted(collections.Counter(x["signer"] for x in p).items())),
                     total_signers=len({x["signer_id"] for x in w}) + len({x["signer"] for x in p})))
with open(os.path.join(C.REPORTS, "01_inventory.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

lines = [f"WLASL zip: {C.WLASL_ZIP}", f"  mp4 files in zip: {len(present)}",
         f"  instances of our {len(vocab)} glosses listed in WLASL: {len(wl)}; present in zip: {len(wl_have)}",
         f"  WLASL signers (our glosses): {len({x['signer_id'] for x in wl_have})}",
         f"Portal DB: {C.PORTAL_DB}", f"  recordings: {len(pr)}; missing files: {len(pr_missing)}",
         f"  signers: {sorted({r['signer'] for r in pr})}", f"  labels not in vocabulary: {pr_unknown or 'none'}",
         f"Label merges applied: {C.MERGE}", "",
         f"{'label':<12}{'WLASL':>6}{'W-sign':>7}{'portal':>7}{'P-sign':>7}  portal per signer"]
for r in rows:
    lines.append(f"{r['label']:<12}{r['wlasl_clips']:>6}{r['wlasl_signers']:>7}{r['portal_clips']:>7}{r['portal_signers']:>7}  {r['portal_by_signer']}")
lines.append(f"\nTOTAL  WLASL {sum(r['wlasl_clips'] for r in rows)}  portal {sum(r['portal_clips'] for r in rows)}")
txt = "\n".join(lines); print(txt)
open(os.path.join(C.REPORTS, "01_inventory.txt"), "w", encoding="utf-8").write(txt)
print(f"\nSaved: {os.path.join(C.REPORTS, '01_inventory.txt')}")
