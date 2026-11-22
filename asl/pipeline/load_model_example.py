"""How to reload a saved ASL model and classify one clip (no training).
    python asl\\pipeline\\load_model_example.py asl\\models\\rf\\asl_combined_rf.pkl portal_xxxxxxxxxxxx
"""
import sys, os, joblib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from asl_features import clip_features
bundle = joblib.load(sys.argv[1])
print("model:", bundle["model_type"], "| signs:", len(bundle["labels"]), "| trained on:", bundle["trained_on"])
if len(sys.argv) > 2:
    z = np.load(os.path.join(C.LANDMARKS, sys.argv[2] + ".npz"))
    x = clip_features(z["lm"], z["present"], bundle["t_steps"])[None]
    p = bundle["classifier"].predict_proba(x)[0]; cls = bundle["classifier"].classes_
    for j in np.argsort(-p)[:3]:
        l = bundle["labels"][cls[j]]
        print(f"  {l:<12} {p[j]:.2f}  ->  {bundle['names'][l]['arabic']} / {bundle['names'][l]['english']}")
