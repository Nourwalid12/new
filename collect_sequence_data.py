"""
collect_sequence_data.py — Record dynamic sign sequences with signer/session IDs.

Run:
    python collect_sequence_data.py --signer S01
    python collect_sequence_data.py --signer S02 --session 2 --camera 1

Keys (in the camera window):
    SPACE        record one sample (3-s countdown, then 20 frames)
    LEFT / RIGHT previous / next word          1-9  jump to word number
    H            hold mode: auto-record every 4 s (SPACE/H to stop)
    U            undo: move the last saved sample to dataset/custom/trash/
    T            print dataset statistics in the terminal
    ESC          quit

What is saved (dataset/custom/):
    words.csv                 word id, Arabic, English  (edit to change the vocabulary)
    signers.csv               signer id, handedness, first seen
    sequences.csv             144 features + label + signer + session + sample_id  (training file)
    metadata.csv              one row per sample: who, when, fps, hand, motion, hand size, file
    recording_report.csv      every attempt, accepted or rejected, with the reason
    samples/<word>/<id>.json  RAW landmarks (21 x,y,z per frame) + timestamps, so features
                              can be recomputed later without re-recording
    trash/                    undone samples (never deleted automatically)

Feature math comes from features.py — the same code app.py uses live.
"""
import argparse, csv, json, math, os, shutil, sys, time
from datetime import datetime

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (SEQ_LEN, xyz_to_seq_entry, sequence_to_features,
                      feature_header, window_motion, hand_size)

# ── Vocabulary (first round). Edit dataset/custom/words.csv after the first run. ──
DEFAULT_WORDS = [
    # id        Arabic          English
    ("ahlan",   "أهلاً",         "Hello"),
    ("shukran", "شكراً",         "Thank you"),
    ("naam",    "نعم",           "Yes"),
    ("la",      "لا",            "No"),
    ("saadni",  "ساعدني",        "Help me"),
    ("maya",    "ماء",           "Water"),
    ("akl",     "أكل",           "Food"),
    ("awez",    "عاوز",          "Want"),
    ("kefaya",  "كفاية",         "Enough"),
    ("doctor",  "دكتور",         "Doctor"),
    ("alam",    "ألم",           "Pain"),
    ("tamam",   "تمام",          "OK"),
    ("no_sign", "(بدون إشارة)",  "no sign / random movement"),
]

COUNTDOWN_SECS   = 3
AUTO_INTERVAL    = 4.0
TARGET_PER_WORD  = 20        # per signer
MAX_RECORD_SECS  = 4.0       # give up if 20 hand-frames don't arrive in this time
MAX_GAP_FRAMES   = 2         # tolerated consecutive frames without a hand while recording
MIN_HAND_SIZE    = 0.03      # wrist->middle-MCP, frame units; smaller = too far / bad detection
MIN_MOTION       = 0.015     # wrist path length; below this a "word" was probably not performed

# ── Arabic text on the OpenCV frame (optional: pip install pillow arabic-reshaper python-bidi) ──
try:
    from PIL import Image, ImageDraw, ImageFont
    import arabic_reshaper
    from bidi.algorithm import get_display
    _font = None
    for _p in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\tahoma.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(_p):
            _font = ImageFont.truetype(_p, 34); break
    ARABIC_OK = _font is not None
except Exception:
    ARABIC_OK = False

def put_arabic(frame, text, xy, color=(255, 255, 255)):
    if not ARABIC_OK:
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(img).text(xy, get_display(arabic_reshaper.reshape(text)),
                             font=_font, fill=color[::-1])
    return cv2.cvtColor(__import__("numpy").array(img), cv2.COLOR_RGB2BGR)


# ── Dataset layout ────────────────────────────────────────────────────────────
class Dataset:
    def __init__(self, root):
        self.root = root
        self.samples = os.path.join(root, "samples")
        self.trash   = os.path.join(root, "trash")
        for d in (self.samples, self.trash):
            os.makedirs(d, exist_ok=True)
        self.words_csv  = os.path.join(root, "words.csv")
        self.signers_csv= os.path.join(root, "signers.csv")
        self.seq_csv    = os.path.join(root, "sequences.csv")
        self.meta_csv   = os.path.join(root, "metadata.csv")
        self.report_csv = os.path.join(root, "recording_report.csv")
        self.words = self._load_words()
        self._init_csv(self.seq_csv, feature_header() + ["label", "signer", "session", "sample_id"])
        self._init_csv(self.meta_csv, ["sample_id", "label", "signer", "session", "timestamp",
                                       "n_frames", "duration_s", "fps", "handedness",
                                       "motion", "hand_size", "frame_w", "frame_h", "file"])
        self._init_csv(self.report_csv, ["timestamp", "signer", "session", "label", "accepted", "reason"])
        self._init_csv(self.signers_csv, ["signer", "handedness", "first_seen", "notes"])

    @staticmethod
    def _init_csv(path, header):
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(header)

    def _load_words(self):
        if not os.path.exists(self.words_csv):
            with open(self.words_csv, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f); w.writerow(["id", "arabic", "english"]); w.writerows(DEFAULT_WORDS)
        with open(self.words_csv, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r.get("id")]
        return [(r["id"].strip(), r.get("arabic", ""), r.get("english", "")) for r in rows]

    def counts(self, signer=None):
        c = {w[0]: 0 for w in self.words}
        if os.path.exists(self.meta_csv):
            with open(self.meta_csv, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if (signer is None or r["signer"] == signer) and r["label"] in c:
                        c[r["label"]] += 1
        return c

    def register_signer(self, signer, handedness):
        with open(self.signers_csv, newline="", encoding="utf-8") as f:
            if any(r["signer"] == signer for r in csv.DictReader(f)):
                return
        with open(self.signers_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([signer, handedness, datetime.now().isoformat(timespec="seconds"), ""])

    def log(self, signer, session, label, accepted, reason):
        with open(self.report_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), signer, session,
                                    label, int(accepted), reason])

    def save(self, label, signer, session, raw_frames, times, handedness, frame_wh, features, motion, hsize):
        ts = datetime.now()
        sample_id = f"{signer}_s{session}_{label}_{ts.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
        folder = os.path.join(self.samples, label); os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, sample_id + ".json")
        dur = times[-1] - times[0] if len(times) > 1 else 0.0
        fps = (len(times) - 1) / dur if dur > 0 else 0.0
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"sample_id": sample_id, "label": label, "signer": signer, "session": session,
                       "timestamp": ts.isoformat(timespec="milliseconds"), "handedness": handedness,
                       "frame_size": list(frame_wh), "fps": round(fps, 2),
                       "timestamps": [round(t - times[0], 4) for t in times],
                       "landmarks": raw_frames,            # n_frames x 21 x [x, y, z]
                       "feature_version": "v1_144"}, f)
        with open(self.seq_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(list(features) + [label, signer, session, sample_id])
        with open(self.meta_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([sample_id, label, signer, session, ts.isoformat(timespec="seconds"),
                                    len(raw_frames), round(dur, 3), round(fps, 1), handedness,
                                    round(motion, 4), round(hsize, 4), frame_wh[0], frame_wh[1],
                                    os.path.relpath(path, self.root)])
        return sample_id, path

    def undo(self, sample_id):
        """Move the sample's JSON to trash and drop its rows from the CSVs."""
        moved = None
        for csv_path in (self.seq_csv, self.meta_csv):
            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            keep = [rows[0]] + [r for r in rows[1:] if sample_id not in r]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(keep)
        for dirpath, _, files in os.walk(self.samples):
            for n in files:
                if n.startswith(sample_id):
                    moved = os.path.join(self.trash, n)
                    shutil.move(os.path.join(dirpath, n), moved)
        return moved

    def stats_text(self, signer):
        allc, mine = self.counts(), self.counts(signer)
        lines = [f"{'word':<10}{'arabic':<14}{'you':>5}{'all':>6}"]
        for wid, ar, _ in self.words:
            lines.append(f"{wid:<10}{ar:<14}{mine[wid]:>5}{allc[wid]:>6}")
        lines.append(f"{'TOTAL':<24}{sum(mine.values()):>5}{sum(allc.values()):>6}")
        return "\n".join(lines)


# ── Validation ────────────────────────────────────────────────────────────────
def validate(label, frames, raw_frames, last_features):
    """Return (ok, reason, features, motion, hand_size)."""
    if len(frames) < SEQ_LEN:
        return False, f"only {len(frames)}/{SEQ_LEN} frames with a hand (keep the hand in view)", None, 0, 0
    flat = [v for fr in raw_frames for pt in fr for v in pt]
    if any(v != v or abs(v) > 10 for v in flat):
        return False, "corrupted landmark values", None, 0, 0
    hs = sum(hand_size(f[0]) for f in frames) / len(frames)
    if hs < MIN_HAND_SIZE:
        return False, f"hand too small/far (size {hs:.3f} < {MIN_HAND_SIZE})", None, 0, hs
    motion = window_motion(frames)
    if label != "no_sign" and motion < MIN_MOTION:
        return False, f"almost no movement (motion {motion:.3f}); perform the sign during recording", None, motion, hs
    feats = sequence_to_features(frames)
    if len(feats) != 144:
        return False, f"feature length {len(feats)} != 144", None, motion, hs
    if last_features is not None and all(abs(a - b) < 1e-9 for a, b in zip(feats, last_features)):
        return False, "identical to the previous sample (frozen camera?)", None, motion, hs
    return True, "ok", feats, motion, hs


# ── UI ────────────────────────────────────────────────────────────────────────
def draw_ui(frame, ds, widx, signer, session, state, counts_me, countdown=0, n_rec=0, msg="", msg_color=(255,255,255)):
    h, w = frame.shape[:2]
    wid, ar, en = ds.words[widx]
    cv2.rectangle(frame, (0, 0), (w, 110), (15, 15, 15), -1)
    col = {"idle": (0, 220, 100), "countdown": (0, 200, 255), "recording": (0, 0, 255)}[state]
    cv2.circle(frame, (28, 30), 11, col, -1)
    cv2.putText(frame, f"{widx+1}/{len(ds.words)}  {wid}  ({en})", (52, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    frame = put_arabic(frame, ar, (w - 330, 8), (255, 230, 120))
    if state == "countdown":
        txt = f"GET READY  {countdown}"
    elif state == "recording":
        txt = f"RECORDING  {n_rec}/{SEQ_LEN}"
    else:
        txt = "SPACE record | H hold | U undo | T stats | ESC quit"
    cv2.putText(frame, txt, (52, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2 if state != "idle" else 1)
    cv2.putText(frame, f"signer {signer}   session {session}   this word: {counts_me[wid]}/{TARGET_PER_WORD}",
                (52, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
    # right panel: counts for this signer
    px = w - 190
    cv2.rectangle(frame, (px - 6, 110), (w, h), (10, 10, 10), -1)
    for i, (k, _, _) in enumerate(ds.words):
        y = 135 + i * 24
        bar = int(min(counts_me[k], TARGET_PER_WORD) / TARGET_PER_WORD * 160)
        cv2.rectangle(frame, (px, y - 13), (px + bar, y + 5), (0, 130, 80) if i == widx else (30, 60, 40), -1)
        cv2.putText(frame, f"{k} {counts_me[k]}", (px + 3, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 160) if i == widx else (140, 140, 140), 1)
    if msg:
        cv2.rectangle(frame, (0, h - 36), (px - 6, h), (20, 20, 20), -1)
        cv2.putText(frame, msg[:70], (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_color, 1)
    if state == "countdown" and countdown:
        cv2.putText(frame, str(countdown), (w // 2 - 40, h // 2 + 30), cv2.FONT_HERSHEY_DUPLEX, 3.5, (0, 200, 255), 5)
    return frame


# ── Frame sources ─────────────────────────────────────────────────────────────
def open_camera(index):
    for backend in ([cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
    return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Record dynamic sign samples.")
    ap.add_argument("--signer", help="signer id, e.g. S01 (asked if omitted)")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--hand", default="", help="signer's dominant hand: right / left")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--dataset", default=os.path.join("dataset", "custom"))
    ap.add_argument("--video", help="use a video file instead of the webcam (testing)")
    ap.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)  # synthetic landmarks, self-test only
    ap.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--auto-quit", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    signer = (args.signer or input("Signer ID (e.g. S01): ")).strip().upper()
    if not signer:
        sys.exit("A signer ID is required.")
    hand = args.hand or (input("Dominant hand (right/left) [right]: ").strip().lower() or "right")

    ds = Dataset(args.dataset)
    ds.register_signer(signer, hand)
    counts_me = ds.counts(signer)
    print(f"\nDataset: {os.path.abspath(ds.root)}\nSigner: {signer}  session {args.session}  hand {hand}")
    print(ds.stats_text(signer)); print()
    if not ARABIC_OK:
        print("Note: Arabic text on the video needs:  pip install pillow arabic-reshaper python-bidi")

    # landmark source
    if args.fake:
        import random
        class _Fake:
            def process(self, rgb):
                t = time.time()
                self.k = getattr(self, 'k', 0) + 1; a = self.k * 0.4
                pts = [(0.5 + 0.15 * math.sin(a) + 0.02 * i, 0.5 + 0.15 * math.cos(a) + 0.02 * (i % 5), 0.0) for i in range(21)]
                class P:  # mimic mediapipe objects
                    def __init__(s, x, y, z): s.x, s.y, s.z = x, y, z
                class H:
                    landmark = [P(*p) for p in pts]
                class R:
                    multi_hand_landmarks = [H()]
                    multi_handedness = None
                return R()
            def __enter__(self): return self
            def __exit__(self, *a): pass
        hands_ctx = _Fake()
        cap = None
    else:
        try:
            import mediapipe as mp
        except ImportError:
            sys.exit("MediaPipe not installed. Run: pip install mediapipe")
        mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
        hands_ctx = mp_hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0,
                                   min_detection_confidence=0.7, min_tracking_confidence=0.55)
        cap = cv2.VideoCapture(args.video) if args.video else open_camera(args.camera)
        if cap is None or not cap.isOpened():
            sys.exit("Cannot open the camera. Try --camera 1 (or close other apps using the webcam).")

    import numpy as np
    widx, state, hold, last_auto = 0, "idle", False, 0.0
    countdown_end, rec_start = 0.0, 0.0
    frames, raw, times, gap = [], [], [], 0
    last_feats, last_saved, msg, msg_color, msg_until = None, None, "", (255, 255, 255), 0
    t0 = time.time()

    def say(text, color=(255, 255, 255), secs=3):
        nonlocal msg, msg_color, msg_until
        msg, msg_color, msg_until = text, color, time.time() + secs
        print("  " + text)

    with hands_ctx as hands:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    if args.video: break
                    continue
                frame = cv2.flip(frame, 1)
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            now = time.time()
            visible = bool(res.multi_hand_landmarks)
            if visible and not args.fake:
                for lm in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            label = ds.words[widx][0]

            if state == "countdown":
                remaining = max(0, math.ceil(countdown_end - now))
                if now >= countdown_end:
                    state, frames, raw, times, gap, rec_start = "recording", [], [], [], 0, now
                frame = draw_ui(frame, ds, widx, signer, args.session, "countdown", counts_me, countdown=remaining)

            elif state == "recording":
                if visible:
                    h0 = res.multi_hand_landmarks[0]
                    pts = [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in h0.landmark]
                    raw.append(pts)
                    frames.append(xyz_to_seq_entry(pts))   # features from the SAME values saved to JSON
                    times.append(now); gap = 0
                elif frames:
                    gap += 1
                finished = len(frames) >= SEQ_LEN
                failed = (gap > MAX_GAP_FRAMES and frames) or (now - rec_start > MAX_RECORD_SECS)
                if finished or failed:
                    handedness = "unknown"
                    try:
                        handedness = res.multi_handedness[0].classification[0].label.lower()
                    except Exception:
                        pass
                    ok, reason, feats, motion, hs = validate(label, frames, raw, last_feats)
                    if ok:
                        sid, _ = ds.save(label, signer, args.session, raw, times, handedness,
                                         (frame.shape[1], frame.shape[0]), feats, motion, hs)
                        counts_me[label] += 1; last_feats, last_saved = feats, sid
                        fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
                        say(f"saved {label} #{counts_me[label]}  ({fps:.0f} fps, motion {motion:.2f})", (0, 255, 120))
                        ds.log(signer, args.session, label, True, "ok")
                    else:
                        say("REJECTED: " + reason, (0, 80, 255), 4)
                        ds.log(signer, args.session, label, False, reason)
                    state, last_auto = "idle", now
                frame = draw_ui(frame, ds, widx, signer, args.session, "recording", counts_me, n_rec=len(frames))

            else:
                if hold and now - last_auto >= AUTO_INTERVAL:
                    state, countdown_end = "countdown", now + COUNTDOWN_SECS
                frame = draw_ui(frame, ds, widx, signer, args.session, "idle", counts_me,
                                msg=msg if now < msg_until else ("HOLD MODE ON" if hold else ""), msg_color=msg_color)

            if not args.headless:
                cv2.imshow("Sign Recorder", frame)
                key = cv2.waitKeyEx(1)
            else:
                key = -1
                if args.auto_quit and now - t0 > args.auto_quit: break
                if state == "idle" and not hold and now - last_auto > 0.3:
                    state, countdown_end = "countdown", now + 0.2   # self-test: keep recording
            k = key & 0xFF if key != -1 else -1

            if k == 27: break
            elif k == 32:
                if state == "idle": state, countdown_end = "countdown", now + COUNTDOWN_SECS
                elif hold: hold = False
            elif k in (ord("h"), ord("H")):
                hold = not hold; last_auto = now if hold else 0.0; say(f"hold mode {'ON' if hold else 'OFF'}")
            elif k in (ord("u"), ord("U")) and state == "idle":
                if last_saved:
                    moved = ds.undo(last_saved); counts_me = ds.counts(signer)
                    say(f"undone -> trash/{os.path.basename(moved) if moved else last_saved}", (0, 200, 255)); last_saved = None
                else:
                    say("nothing to undo")
            elif k in (ord("t"), ord("T")):
                print("\n" + ds.stats_text(signer) + "\n")
            elif state == "idle" and (key in (2424832, 65361) or k in (ord("a"), ord("A"))):
                widx = (widx - 1) % len(ds.words); hold = False
            elif state == "idle" and (key in (2555904, 65363) or k in (ord("d"), ord("D"))):
                widx = (widx + 1) % len(ds.words); hold = False
            elif state == "idle" and ord("1") <= k <= ord("9") and k - ord("1") < len(ds.words):
                widx = k - ord("1"); hold = False

    if cap is not None: cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print("\n" + ds.stats_text(signer))
    print(f"\nSaved in {os.path.abspath(ds.root)}")


if __name__ == "__main__":
    main()
