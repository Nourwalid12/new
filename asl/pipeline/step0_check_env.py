"""STEP 0 - check that this computer has everything the pipeline needs. Changes nothing."""
import importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

ok = True
print(f"Python {sys.version.split()[0]}  ({sys.executable})")
for mod, need in [("cv2", True), ("mediapipe", True), ("numpy", True), ("pandas", True),
                  ("sklearn", True), ("joblib", True), ("matplotlib", False)]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok] {mod:<11} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  [{'MISSING' if need else 'optional'}] {mod:<11} -> pip install {'opencv-python' if mod=='cv2' else 'scikit-learn' if mod=='sklearn' else mod}")
        ok &= not need
try:
    import mediapipe as mp
    mp.solutions.hands
    print("  [ok] mediapipe.solutions.hands available (same API as app.py)")
except Exception as e:
    print("  [MISSING] mediapipe.solutions.hands:", e); ok = False

for name, path in [("WLASL zip", C.WLASL_ZIP), ("portal DB", C.PORTAL_DB), ("portal videos", C.PORTAL_VIDEOS), ("vocab", C.VOCAB_CSV)]:
    e = os.path.exists(path); ok &= e
    print(f"  [{'ok' if e else 'NOT FOUND'}] {name:<14} {path}")

# can OpenCV decode a browser .webm recording?
try:
    import cv2
    webm = next((os.path.join(d, f) for d, _, fs in os.walk(C.PORTAL_VIDEOS) for f in fs if f.endswith(".webm")), None)
    if webm:
        cap = cv2.VideoCapture(webm); n = 0
        while True:
            r, _ = cap.read()
            if not r: break
            n += 1
        print(f"  [{'ok' if n >= 15 else 'PROBLEM'}] OpenCV read {n} frames from a .webm recording")
        ok &= n >= 15
except Exception as e:
    print("  [PROBLEM] webm test:", e); ok = False
print("\nREADY - go to step 1" if ok else "\nFix the items above, then run step 0 again.")
