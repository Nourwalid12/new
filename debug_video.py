"""Print, frame by frame, whether MediaPipe sees a hand in a few videos."""
import glob, os, sys, cv2, math
import mediapipe as mp
root = sys.argv[1]
words = sys.argv[2:] or ["tmam", "3ieb", "flos", "whashny"]
mp_hands = mp.solutions.hands
for w in words:
    for path in sorted(glob.glob(os.path.join(root, w, "*.mp4")))[:1]:
        cap = cv2.VideoCapture(path)
        line, wrists = "", []
        with mp_hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0,
                            min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
            while True:
                ok, f = cap.read()
                if not ok: break
                r = hands.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                if r.multi_hand_landmarks:
                    lm = r.multi_hand_landmarks[0].landmark[0]
                    wrists.append((lm.x, lm.y)); line += "#"
                else:
                    line += "."
        motion = sum(math.hypot(wrists[i][0]-wrists[i-1][0], wrists[i][1]-wrists[i-1][1]) for i in range(1, len(wrists)))
        print(f"{w:<12} frames={len(line):<3} hand={line.count('#'):<3} total_motion={motion:.3f}")
        print("   ", line)
