"""Try MediaPipe (and the ASL model) live with your webcam.

    python asl\\tools\\live_test.py            (webcam 0)
    python asl\\tools\\live_test.py --cam 1    (another camera, e.g. if 0 is DroidCam)

What you see: the camera (mirrored like app.py), the 21 hand points MediaPipe finds on each hand,
and how many hands are detected.
Press SPACE  -> 3-2-1, then it records 2.5 s, then the ASL model guesses the sign (top 3).
Press Q      -> quit.
Nothing is saved; this only reads the model file.
"""
import argparse, os, sys, time
import cv2, numpy as np, joblib
import mediapipe as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import config as C
from asl_features import clip_features

ap = argparse.ArgumentParser(); ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--model", default=os.path.join(C.MODELS, "rf", "asl_round2_rf_holdout.pkl"))
args = ap.parse_args()

bundle = joblib.load(args.model) if os.path.exists(args.model) else None
names = bundle.get("names", {}) if bundle else {}
print("model:", args.model if bundle else "none found - showing MediaPipe only")

cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.cam)
if not cap.isOpened(): raise SystemExit(f"Camera {args.cam} did not open. Try --cam 1")
draw, styles, HANDS = mp.solutions.drawing_utils, mp.solutions.drawing_styles, mp.solutions.hands
state, t_state, frames, result = "idle", 0, [], []

with HANDS.Hands(max_num_hands=2, model_complexity=C.MP_MODEL_COMPLEXITY, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while True:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.flip(fr, 1)
        res = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        lm = np.zeros((2, 21, 3), np.float32); pr = np.zeros(2, np.float32); n = 0
        if res.multi_hand_landmarks:
            for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                draw.draw_landmarks(fr, hl, HANDS.HAND_CONNECTIONS, styles.get_default_hand_landmarks_style(), styles.get_default_hand_connections_style())
                s = 0 if hd.classification[0].label == "Right" else 1
                if pr[s]: s = 1 - s
                if pr[s]: continue
                lm[s] = [(p.x, p.y, p.z) for p in hl.landmark]; pr[s] = 1; n += 1
        now = time.time()
        if state == "count":
            left = 3 - (now - t_state)
            if left <= 0: state, t_state, frames = "rec", now, []
            else: cv2.putText(fr, str(int(left) + 1), (fr.shape[1] // 2 - 30, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 200, 255), 6)
        elif state == "rec":
            frames.append((lm, pr)); cv2.circle(fr, (30, 30), 14, (0, 0, 255), -1)
            if now - t_state >= 2.5:
                state = "idle"
                L = np.stack([f[0] for f in frames]); P = np.stack([f[1] for f in frames])
                v = clip_features(L, P, bundle["t_steps"]) if bundle else None
                if bundle is None: result = ["(no model)"]
                elif v is None: result = ["no hands seen - try again"]
                else:
                    p = bundle["classifier"].predict_proba(v[None])[0]
                    top = np.argsort(-p)[:3]; labels = bundle["labels"]; cls = bundle["classifier"].classes_
                    result = [f"{labels[cls[j]]}  {p[j]:.0%}" for j in top]
                print("prediction:", " | ".join(result))
        cv2.putText(fr, f"hands: {n}", (10, fr.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if n else (0, 0, 255), 2)
        cv2.putText(fr, "SPACE = test a sign   Q = quit", (10, 25 if state != "rec" else 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for i, r in enumerate(result):
            cv2.putText(fr, ("-> " if i == 0 else "   ") + r, (10, 100 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9 if i == 0 else 0.7, (0, 255, 255) if i == 0 else (200, 200, 200), 2)
        cv2.imshow("MediaPipe + ASL test", fr)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27): break
        if k == 32 and state == "idle": state, t_state, result = "count", now, []
cap.release(); cv2.destroyAllWindows()
