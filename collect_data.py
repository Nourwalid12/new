"""
collect_data.py — Record hand sign samples for training.

Controls:
  LEFT / RIGHT arrows  →  switch between signs
  SPACE                →  capture one sample (hand must be visible)
  H                    →  hold mode: auto-capture every 0.4 s while hand is shown
  ESC                  →  quit and save

Run:  python collect_data.py
"""

import csv
import os
import time

import cv2

try:
    import mediapipe as mp
except ImportError:
    raise SystemExit("MediaPipe not installed. Run: pip install mediapipe")

# ── Signs to collect ──────────────────────────────────────────────────────────
# Edit this list to add / remove signs you want to recognise.
SIGNS = [
    # ── Words ──────────────────────────────────────────────────
    "hello",
    "thank_you",
    "yes",
    "no",
    "please",
    "sorry",
    "good",
    "bad",
    "help",
    "i_love_you",
    "I",
    "my",
    "name",
    "is",
    "want",
    # ── A-Z Letters (for fingerspelling) ───────────────────────
    "A", "B", "C", "D", "E", "F", "G", "H", "I_letter",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
]

DATASET_PATH      = "hand_dataset.csv"
TARGET_PER_SIGN   = 200   # samples to aim for per sign
AUTO_INTERVAL     = 0.4   # seconds between auto-captures in hold mode

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils


# ── Helpers ───────────────────────────────────────────────────────────────────
def normalize_landmarks(landmarks):
    """Return 42 values: each (x, y) relative to the wrist."""
    base_x, base_y = landmarks[0].x, landmarks[0].y
    return [v for lm in landmarks for v in (lm.x - base_x, lm.y - base_y)]


def extract_two_hand_features(multi_hand_landmarks):
    """Return 84 features: hand1 (42) + hand2 (42), sorted by wrist x-position.
    If only one hand is detected, the second half is zeros."""
    hands_feat = []
    for hand_lm in multi_hand_landmarks[:2]:
        hands_feat.append(normalize_landmarks(hand_lm.landmark))

    # Sort by wrist x so ordering is consistent across frames
    hands_feat.sort(key=lambda f: f[0])

    # Pad with zeros if only one hand detected
    while len(hands_feat) < 2:
        hands_feat.append([0.0] * 42)

    return hands_feat[0] + hands_feat[1]


def load_existing_counts():
    counts = {s: 0 for s in SIGNS}
    if not os.path.exists(DATASET_PATH):
        return counts
    with open(DATASET_PATH, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row and row[-1] in counts:
                counts[row[-1]] += 1
    return counts


def append_sample(features, label):
    file_exists = os.path.exists(DATASET_PATH)
    with open(DATASET_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ([f"{'x' if j == 0 else 'y'}{i}_h1" for i in range(21) for j in range(2)] +
                      [f"{'x' if j == 0 else 'y'}{i}_h2" for i in range(21) for j in range(2)])
            header.append("label")
            writer.writerow(header)
        writer.writerow(features + [label])


def draw_ui(frame, sign, count, hold_mode, hand_visible, signs, sample_counts):
    h, w = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 100), (15, 15, 15), -1)

    status_color = (0, 220, 100) if hand_visible else (60, 60, 200)
    cv2.circle(frame, (30, 30), 10, status_color, -1)

    cv2.putText(frame, f"Sign:  {sign}   ({count}/{TARGET_PER_SIGN})",
                (55, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)

    mode_text = "AUTO-CAPTURE ON (H to stop)" if hold_mode else "SPACE: capture  |  H: hold  |  ESC: quit"
    mode_color = (0, 200, 255) if hold_mode else (160, 160, 160)
    cv2.putText(frame, mode_text,
                (55, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 1)

    # Side panel — sign list
    panel_x = w - 220
    cv2.rectangle(frame, (panel_x - 8, 0), (w, h), (10, 10, 10), -1)
    cv2.putText(frame, "SIGNS", (panel_x, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 220, 180), 2)

    for i, s in enumerate(signs):
        y_pos = 55 + i * 26
        is_current = (s == sign)
        bar_w = int((sample_counts[s] / TARGET_PER_SIGN) * 190)
        bar_color = (0, 130, 80) if is_current else (30, 60, 40)
        cv2.rectangle(frame, (panel_x, y_pos - 14), (panel_x + bar_w, y_pos + 6), bar_color, -1)

        text_color = (0, 255, 160) if is_current else (140, 140, 140)
        cv2.putText(frame, f"{s}  {sample_counts[s]}",
                    (panel_x + 4, y_pos + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, text_color, 1)

    # Arrow hints at bottom
    cv2.putText(frame, "< LEFT  RIGHT >  to change sign",
                (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    sign_idx      = 0
    sample_counts = load_existing_counts()
    hold_mode     = False
    last_capture  = 0.0

    if any(c > 0 for c in sample_counts.values()):
        print(f"Resuming existing dataset. Counts: {sample_counts}")
    else:
        print("Starting fresh dataset.")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.55,
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame       = cv2.flip(frame, 1)
            rgb         = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results     = hands.process(rgb)
            rgb.flags.writeable = True

            current_sign = SIGNS[sign_idx]
            hand_visible = results.multi_hand_landmarks is not None

            if hand_visible:
                for lm in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            draw_ui(frame, current_sign, sample_counts[current_sign],
                    hold_mode, hand_visible, SIGNS, sample_counts)

            # Auto-capture in hold mode
            if hold_mode and hand_visible:
                now = time.time()
                if now - last_capture >= AUTO_INTERVAL:
                    features = extract_two_hand_features(results.multi_hand_landmarks)
                    append_sample(features, current_sign)
                    sample_counts[current_sign] += 1
                    last_capture = now
                    print(f"  Auto: {current_sign} → {sample_counts[current_sign]}")

            cv2.imshow("Hand Sign — Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:                         # ESC — quit
                break
            elif key == 32 and not hold_mode:     # SPACE — single capture
                if hand_visible:
                    features = extract_two_hand_features(results.multi_hand_landmarks)
                    append_sample(features, current_sign)
                    sample_counts[current_sign] += 1
                    print(f"  Saved: {current_sign} → {sample_counts[current_sign]}")
                else:
                    print("  No hand detected — show your hand to the camera.")
            elif key == ord("h") or key == ord("H"):
                hold_mode     = not hold_mode
                last_capture  = 0.0
                print(f"  Hold mode: {'ON' if hold_mode else 'OFF'}")
            elif key in (81, ord("a"), ord("A")):  # LEFT
                sign_idx = (sign_idx - 1) % len(SIGNS)
                hold_mode = False
            elif key in (83, ord("d"), ord("D")):  # RIGHT
                sign_idx = (sign_idx + 1) % len(SIGNS)
                hold_mode = False

    cap.release()
    cv2.destroyAllWindows()
    print("\n── Final sample counts ──")
    for s, c in sample_counts.items():
        bar = "█" * (c // 10)
        print(f"  {s:<14} {c:>4}  {bar}")
    print(f"\nDataset saved to '{DATASET_PATH}'")
    print("Next step:  python train_model.py")


if __name__ == "__main__":
    main()
