"""
prepare_dataset.py — Convert a folder of sign images → hand_dataset.csv
Handles images that already have landmark dots drawn on them.

Run:
    python prepare_dataset.py --input "C:\path\to\dataset"
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    sys.exit("MediaPipe not installed. Run: pip install mediapipe")

DEFAULT_INPUT  = "dataset_images"
DEFAULT_OUTPUT = "hand_dataset.csv"
IMAGE_EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

mp_hands = mp.solutions.hands


def normalize_landmarks(landmarks):
    base_x, base_y = landmarks[0].x, landmarks[0].y
    return [v for lm in landmarks for v in (lm.x - base_x, lm.y - base_y)]


def remove_border(img):
    """Crop away any solid-colour border around the image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    return img[y:y+h, x:x+w]


def remove_landmark_overlay(img):
    """
    Paint over the red dots and white lines that were drawn on the hand,
    replacing them with the surrounding skin colour so MediaPipe is not confused.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Mask red dots (two hue ranges for red)
    red1 = cv2.inRange(hsv, (0,  120, 80), (10,  255, 255))
    red2 = cv2.inRange(hsv, (165,120, 80), (180, 255, 255))
    red_mask = cv2.bitwise_or(red1, red2)

    # Mask white lines
    white_mask = cv2.inRange(hsv, (0, 0, 200), (180, 40, 255))

    combined = cv2.bitwise_or(red_mask, white_mask)
    # Dilate slightly to cover edges
    kernel = np.ones((5, 5), np.uint8)
    combined = cv2.dilate(combined, kernel, iterations=1)

    # Inpaint (fill with surrounding pixels)
    cleaned = cv2.inpaint(img, combined, 7, cv2.INPAINT_TELEA)
    return cleaned


def try_detect(img_bgr, hands):
    """Try multiple variations to find hand landmarks."""
    variants = []

    # 1. Original
    variants.append(img_bgr)

    # 2. Remove border
    no_border = remove_border(img_bgr)
    variants.append(no_border)

    # 3. Remove landmark overlay (red dots + white lines)
    try:
        cleaned = remove_landmark_overlay(no_border)
        variants.append(cleaned)
    except Exception:
        pass

    # 4. Resized larger
    h, w = no_border.shape[:2]
    if max(h, w) < 500:
        scale = 500 / max(h, w)
        variants.append(cv2.resize(no_border, (int(w*scale), int(h*scale))))

    # 5. Flipped
    variants.append(cv2.flip(no_border, 1))

    # 6. Contrast boosted
    variants.append(cv2.convertScaleAbs(no_border, alpha=1.4, beta=20))

    for v in variants:
        rgb = cv2.cvtColor(v, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            return normalize_landmarks(result.multi_hand_landmarks[0].landmark)

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"ERROR: Folder '{args.input}' not found.")
        sys.exit(1)

    labels = sorted([
        d for d in os.listdir(args.input)
        if os.path.isdir(os.path.join(args.input, d))
    ])

    if not labels:
        print(f"ERROR: No subfolders found.")
        sys.exit(1)

    print(f"Found {len(labels)} signs: {labels}\n")

    header = [f"{'x' if j==0 else 'y'}{i}" for i in range(21) for j in range(2)]
    header.append("label")

    total_saved = total_failed = 0
    counts = {}

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        with mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.1,
        ) as hands:

            for label in labels:
                folder = os.path.join(args.input, label)
                images = [
                    fn for fn in os.listdir(folder)
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
                ]

                saved = failed = 0
                for fn in images:
                    img = cv2.imread(os.path.join(folder, fn))
                    if img is None:
                        failed += 1
                        continue
                    features = try_detect(img, hands)
                    if features:
                        writer.writerow(features + [label])
                        saved += 1
                    else:
                        failed += 1

                counts[label]  = saved
                total_saved   += saved
                total_failed  += failed
                bar = "█" * (saved // 5)
                print(f"  {label:<16} {saved:>4} saved   {failed:>3} failed   {bar}")

    print(f"\n{'─'*55}")
    print(f"  Total saved  : {total_saved}")
    print(f"  Total failed : {total_failed}")
    print(f"  Output       : {args.output}")
    print(f"{'─'*55}")

    zero = [s for s, c in counts.items() if c == 0]
    low  = [s for s, c in counts.items() if 0 < c < 30]

    if zero:
        print(f"\nWARNING: 0 hands detected for: {zero}")
    if low:
        print(f"\nWARNING: Very few samples for: {low}")

    if total_saved >= 30:
        print("\nNext step:  python train_model.py")
    else:
        print("\nERROR: Not enough samples detected. The images may need a different approach.")


if __name__ == "__main__":
    main()
