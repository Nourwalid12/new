import atexit
import collections
import math
import os
import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template, request

try:
    import mediapipe as mp
except Exception as exc:
    raise RuntimeError(f"MediaPipe failed to load: {exc}") from exc

try:
    import joblib
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

app = Flask(__name__, template_folder="templates")
def _load_secret():
    """Persistent secret for login cookies (portal admin). Created once, kept out of git."""
    env = os.environ.get("APP_SECRET")
    if env:
        return env
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "asl_remote", ".flask_secret")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p):
        import secrets as _sec
        with open(p, "w") as f:
            f.write(_sec.token_hex(32))
    return open(p).read().strip()
app.secret_key = _load_secret()
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
from portal import portal_bp
app.register_blueprint(portal_bp)

# PORTAL_ONLY=1  ->  only /portal/* is served (use this while a public tunnel is open)
PORTAL_ONLY = os.environ.get("PORTAL_ONLY", "0") == "1"

@app.before_request
def _portal_only_guard():
    # Requests through the Cloudflare tunnel carry a Cf-Ray header; local browser requests do not.
    via_tunnel = bool(request.headers.get("Cf-Ray") or request.headers.get("Cf-Connecting-Ip"))
    if PORTAL_ONLY and via_tunnel and not (request.path.startswith("/portal") or request.path.startswith("/static")):
        return "Recording portal only. Ask the project owner for your recording link.", 403

mp_hands  = mp.solutions.hands
mp_draw   = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ── Load static model ─────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "sign_model.pkl")
sign_model = None

if SKLEARN_AVAILABLE and os.path.exists(MODEL_PATH):
    try:
        sign_model = joblib.load(MODEL_PATH)
        print(f"[INFO] Static model loaded: {sign_model['labels']}")
    except Exception as e:
        print(f"[WARN] Could not load static model: {e}")
else:
    print("[WARN] No sign_model.pkl found. Run collect_data.py then train_model.py first.")

# ── Load dynamic (sequence) model ─────────────────────────────────────────────
SEQ_MODEL_PATH = os.path.join(os.path.dirname(__file__), "sequence_model.pkl")
seq_model = None

if SKLEARN_AVAILABLE and os.path.exists(SEQ_MODEL_PATH):
    try:
        seq_model = joblib.load(SEQ_MODEL_PATH)
        print(f"[INFO] Dynamic model loaded: {seq_model['labels']}")
    except Exception as e:
        print(f"[WARN] Could not load dynamic model: {e}")
else:
    print("[INFO] No sequence_model.pkl yet — dynamic signs disabled until trained.")

# ── Frame buffer for dynamic sign detection ───────────────────────────────────
SEQ_LEN      = 20          # frames to buffer
frame_buffer = collections.deque(maxlen=SEQ_LEN)   # each item: (norm_42, wx, wy)
frame_counter = 0          # only run dynamic model every N frames
SEQ_SKIP      = 5          # run dynamic prediction every 5 frames

# ── Cached dynamic prediction (updated in background) ─────────────────────────
dynamic_cache = {"label": None, "conf": 0.0}

# ── Fingerspelling / word builder ─────────────────────────────────────────────
# Single uppercase letters (A-Z) + I_letter are treated as fingerspelling.
LETTER_LABELS = set(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["I_letter"])

# ── Word signs (dynamic model) ────────────────────────────────────────────────
# label in sequence_model.pkl → (Arabic, English).  Edit freely.
WORDS = {
    "3amel eh":      ("عامل ايه",        "How are you?"),
    "3rabia":        ("عربية",           "Car"),
    "alam":          ("ألم",             "Pain"),
    "bkrh":          ("بكره",            "I hate"),
    "docktor":       ("دكتور",           "Doctor"),
    "ehtrem nfsk":   ("احترم نفسك",      "Respect yourself"),
    "ermy wra dhrk": ("ارمي ورا ضهرك",   "Forget about it"),
    "fatan":         ("فطن",             "Smart"),
    "flos":          ("فلوس",            "Money"),
    "fokk many":     ("فك مني",          "Leave me alone"),
    "hba hba":       ("حبة حبة",         "Little by little"),
    "khatbty":       ("خطيبتي",          "My fiancée"),
    "ktab":          ("كتاب",            "Book"),
    "makar":         ("مكار",            "Cunning"),
    "manzel":        ("منزل",            "House"),
    "meraty":        ("مراتي",           "My wife"),
    "mohands":       ("مهندس",           "Engineer"),
    "moshwash":      ("مشوش",            "Confused"),
    "msh 3waz":      ("مش عاوز",         "I don't want"),
    "sadak":         ("صداع",            "Headache"),
    "shbak":         ("شباك",            "Window"),
    "whashny":       ("وحشني",           "I miss you"),
    "whda whda":     ("واحدة واحدة",     "Slowly"),
    "yshtm":         ("يشتم",            "Curses"),
    "want":          ("عاوز",            "Want"),
}
WORD_LABELS    = set(WORDS)
DEBUG_WORDS    = True   # print word-model guesses in the terminal
WORD_MIN_CONF  = 0.45   # below this the word prediction is ignored (14 classes → 0.45 is confident)
WORD_HOLD_SEC  = 0.8    # same word must stay predicted this long before it is added to the sentence
WORD_REPEAT_SEC = 2.5   # ignore the same word again for this long (avoid "دكتور دكتور دكتور")
word_state = {"last": None, "since": 0.0, "added_at": 0.0}

# ── Sentence builder (sign → sentence architecture) ──────────────────────────
from sentence_builder import SentenceBuilder, LABEL_TO_GLOSS, VOCAB as GLOSS_VOCAB, load_vocab_csv, scenario_table
load_vocab_csv(os.path.join(os.path.dirname(__file__), "dataset", "custom", "words.csv"))
sentence = SentenceBuilder()
SIGN_HOLD_SEC = 0.8        # a sign must be stable this long before it enters the sentence
_sign_hold = {"label": None, "since": 0.0, "added": False}
STATIC_SENTENCE_LABELS = {k for k, v in LABEL_TO_GLOSS.items() if v} | set(GLOSS_VOCAB)


def update_sentence(label, confidence):
    """Feed every frame's prediction; a stable, confident sign is added once."""
    now = time.time()
    is_word  = label in WORD_LABELS and confidence >= WORD_MIN_CONF
    is_static = label in STATIC_SENTENCE_LABELS and label not in WORD_LABELS and confidence >= 0.85
    if not (is_word or is_static):
        _sign_hold.update(label=None, since=0.0, added=False)
        return
    if label != _sign_hold["label"]:
        _sign_hold.update(label=label, since=now, added=False)
        return
    if not _sign_hold["added"] and now - _sign_hold["since"] >= SIGN_HOLD_SEC:
        _sign_hold["added"] = True
        with lock:
            sentence.add(label, now=now)


def update_word_state(label, confidence):
    """Add a recognised word sign to the sentence once it has been held briefly."""
    s, now = spell_state, time.time()
    if label not in WORD_LABELS or confidence < WORD_MIN_CONF:
        word_state["last"] = None
        return
    s["no_hand_since"] = None
    if label != word_state["last"]:
        word_state["last"], word_state["since"] = label, now
        return
    if now - word_state["since"] < WORD_HOLD_SEC:
        return
    last_word = s["sentence"].rstrip().split(" ")[-1] if s["sentence"].strip() else None
    if last_word == label.replace(" ", "_") and now - word_state["added_at"] < WORD_REPEAT_SEC:
        return
    if s["current_word"]:                               # finish any half-spelled word first
        s["sentence"] = (s["sentence"] + s["current_word"] + " ").lstrip()
        s["current_word"] = ""
    s["sentence"] = (s["sentence"] + label.replace(" ", "_") + " ").lstrip()
    word_state["added_at"] = now
    word_state["since"]    = now + 9999                 # don't re-add until the word changes

spell_state = {
    "current_word":     "",       # letters being spelled right now
    "sentence":         "",       # full sentence built so far
    "last_letter":      None,     # last letter added (for debounce)
    "last_letter_time": 0.0,      # when that letter was first seen
    "no_hand_since":    None,     # when hand disappeared
}
LETTER_HOLD_SEC  = 1.0   # hold a letter this long before it registers
WORD_BREAK_SEC   = 1.5   # no hand for this long = add space between words
CLEAR_SEC        = 4.0   # no hand for this long = clear the sentence

def update_spell_state(label, confidence):
    """Call once per frame with the current prediction."""
    now = time.time()
    s   = spell_state

    # ── Hand disappeared ──────────────────────────────────────────────────────
    if label in ("No Hand", "No Model", "Frame Too Dark", "Camera Error"):
        if s["no_hand_since"] is None:
            s["no_hand_since"] = now
        gap = now - s["no_hand_since"]

        if gap >= CLEAR_SEC:
            s["current_word"]     = ""
            s["sentence"]         = ""
            s["last_letter"]      = None
            s["last_letter_time"] = 0.0
            s["no_hand_since"]    = now   # reset so it doesn't keep clearing
        elif gap >= WORD_BREAK_SEC and s["current_word"]:
            # Commit current word to sentence and add space
            s["sentence"]     = (s["sentence"] + s["current_word"] + " ").lstrip()
            s["current_word"] = ""
            s["last_letter"]  = None
        return

    # Hand is visible — reset no-hand timer
    s["no_hand_since"] = None

    # ── Only process letter labels with decent confidence ─────────────────────
    if label not in LETTER_LABELS or confidence < 0.85:
        return

    actual_letter = "I" if label == "I_letter" else label

    # Debounce: same letter must be held for LETTER_HOLD_SEC before registering
    if label != s["last_letter"]:
        s["last_letter"]      = label
        s["last_letter_time"] = now
        return

    if now - s["last_letter_time"] >= LETTER_HOLD_SEC:
        # Only add once per hold (reset timer so it doesn't keep adding)
        s["current_word"]    += actual_letter
        s["last_letter_time"] = now + 9999   # won't trigger again until hand moves


# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "frame":      None,
    "prediction": "No Hand",
    "confidence": 0.0,
}
lock          = threading.Lock()
stop_event    = threading.Event()
camera_thread = None


# ── Feature extraction ────────────────────────────────────────────────────────
def normalize_hand(landmarks):
    """Return 42 normalized features for one hand."""
    base_x, base_y = landmarks[0].x, landmarks[0].y
    return [val for lm in landmarks for val in (lm.x - base_x, lm.y - base_y)]


def landmarks_to_features(multi_hand_landmarks):
    """Return 84 features: two hands sorted by wrist x, zero-padded if only one hand."""
    hands_feat = [normalize_hand(h.landmark) for h in multi_hand_landmarks[:2]]
    hands_feat.sort(key=lambda f: f[0])
    while len(hands_feat) < 2:
        hands_feat.append([0.0] * 42)
    return hands_feat[0] + hands_feat[1]


def landmarks_to_seq_entry(hand_landmarks):
    """Return (norm_42, wrist_x, wrist_y) for the sequence buffer."""
    lm = hand_landmarks.landmark
    base_x, base_y = lm[0].x, lm[0].y
    norm = [val for lm_pt in lm for val in (lm_pt.x - base_x, lm_pt.y - base_y)]
    return norm, base_x, base_y


def buffer_to_features(frames):
    """Convert SEQ_LEN buffered frames into a 144-element feature vector."""
    norm_frames = [f[0] for f in frames]
    wrists_x    = [f[1] for f in frames]
    wrists_y    = [f[2] for f in frames]
    n = len(frames)

    total_dx = wrists_x[-1] - wrists_x[0]
    total_dy = wrists_y[-1] - wrists_y[0]
    path_len = sum(
        math.hypot(wrists_x[i] - wrists_x[i - 1], wrists_y[i] - wrists_y[i - 1])
        for i in range(1, n)
    )
    angle  = math.atan2(total_dy, total_dx) / math.pi
    mean_x = sum(wrists_x) / n
    mean_y = sum(wrists_y) / n
    var_x  = sum((x - mean_x) ** 2 for x in wrists_x) / n
    var_y  = sum((y - mean_y) ** 2 for y in wrists_y) / n
    dxs    = [wrists_x[i] - wrists_x[i - 1] for i in range(1, n)]
    dys    = [wrists_y[i] - wrists_y[i - 1] for i in range(1, n)]
    rev_x  = sum(1 for i in range(1, len(dxs)) if dxs[i] * dxs[i - 1] < 0)
    rev_y  = sum(1 for i in range(1, len(dys)) if dys[i] * dys[i - 1] < 0)
    traj   = [total_dx, total_dy, path_len, angle, var_x, var_y, rev_x, rev_y]

    start_shape = norm_frames[0]
    end_shape   = norm_frames[-1]
    mean_shape  = [sum(norm_frames[t][i] for t in range(n)) / n for i in range(42)]

    TIP_IDS  = [4, 8, 12, 16, 20]
    tip_disp = []
    for tip in TIP_IDS:
        xi, yi = tip * 2, tip * 2 + 1
        tip_disp.extend([
            norm_frames[-1][xi] - norm_frames[0][xi],
            norm_frames[-1][yi] - norm_frames[0][yi],
        ])

    return traj + start_shape + end_shape + mean_shape + tip_disp


def count_fingers(hand_landmarks, handedness_label):
    """Rule-based finger counter used as fallback when no model is loaded."""
    lm = hand_landmarks.landmark
    count = 0
    thumb_margin = 0.015
    if handedness_label == "Right":
        if lm[4].x < lm[3].x - thumb_margin:
            count += 1
    else:
        if lm[4].x > lm[3].x + thumb_margin:
            count += 1
    for tip_id, pip_id, mcp_id in ((8,6,5),(12,10,9),(16,14,13),(20,18,17)):
        if lm[tip_id].y < lm[pip_id].y and lm[pip_id].y < lm[mcp_id].y:
            count += 1
    return str(count)


def predict_sign(hand_landmarks_list, handedness_list):
    """Return (label, confidence).
    Runs the static model on the current frame and, when the buffer is full,
    also runs the dynamic model. Returns whichever has higher confidence."""

    static_label, static_conf = "No Model", 0.0
    dynamic_label, dynamic_conf = None, 0.0

    # Signs that should only trigger with ONE hand visible
    ONE_HAND_ONLY = {"my"}
    num_hands = len(hand_landmarks_list)

    # ── Static model ──────────────────────────────────────────────────────────
    if sign_model is not None:
        features = landmarks_to_features(hand_landmarks_list)
        X        = np.array(features).reshape(1, -1)
        clf      = sign_model["classifier"]
        labels   = sign_model["labels"]
        pred_idx = clf.predict(X)[0]
        static_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)

        # If 2 hands visible and predicted sign is one-hand-only, suppress it
        if num_hands > 1 and static_label in ONE_HAND_ONLY:
            static_label = "No Hand"
            static_conf  = 0.0

        try:
            proba        = clf.predict_proba(X)[0]
            static_conf  = float(proba[pred_idx])
        except Exception:
            static_conf  = 1.0

    # ── Update sequence buffer ────────────────────────────────────────────────
    global frame_counter
    entry = landmarks_to_seq_entry(hand_landmarks_list[0])
    frame_buffer.append(entry)
    frame_counter += 1

    # ── Dynamic model: only run every SEQ_SKIP frames when buffer is full ─────
    if seq_model is not None and len(frame_buffer) == SEQ_LEN and frame_counter % SEQ_SKIP == 0:
        try:
            frames   = list(frame_buffer)
            wrists_x = [f[1] for f in frames]
            wrists_y = [f[2] for f in frames]
            motion   = sum(
                math.hypot(wrists_x[i] - wrists_x[i-1], wrists_y[i] - wrists_y[i-1])
                for i in range(1, len(frames))
            )
            if motion > 0.04:
                seq_feat     = buffer_to_features(frames)
                X_seq        = np.array(seq_feat).reshape(1, -1)
                clf_seq      = seq_model["classifier"]
                labels_seq   = seq_model["labels"]
                pred_seq_idx = clf_seq.predict(X_seq)[0]
                dynamic_label = labels_seq[pred_seq_idx] if pred_seq_idx < len(labels_seq) else str(pred_seq_idx)
                try:
                    proba_seq    = clf_seq.predict_proba(X_seq)[0]
                    dynamic_conf = float(proba_seq[pred_seq_idx])
                except Exception:
                    dynamic_conf = 1.0
                dynamic_cache["label"] = dynamic_label
                dynamic_cache["conf"]  = dynamic_conf
                if DEBUG_WORDS:
                    top = sorted(zip(proba_seq, labels_seq), reverse=True)[:3]
                    print(f"[WORD] motion={motion:.2f}  " + "  ".join(f"{l}={p:.2f}" for p, l in top))
            else:
                dynamic_cache["label"] = None
                dynamic_cache["conf"]  = 0.0
                if DEBUG_WORDS:
                    print(f"[WORD] motion={motion:.2f}  (too little motion)")
        except Exception as e:
            if DEBUG_WORDS:
                print(f"[WORD] error: {e}")

    # Use cached dynamic result
    dynamic_label = dynamic_cache["label"]
    dynamic_conf  = dynamic_cache["conf"]

    # ── Pick winner ───────────────────────────────────────────────────────────
    # A word sign needs real motion; a letter is held still.  So when the hand is
    # moving and the word model is confident, the word wins.  When the hand is
    # still (no fresh dynamic result) the static letter model wins.
    if dynamic_label is not None and dynamic_conf >= WORD_MIN_CONF and dynamic_label != "idle":
        return dynamic_label, dynamic_conf
    if sign_model is not None:
        return static_label, static_conf

    # ── Fallback: finger counter ───────────────────────────────────────────────
    total = 0
    for idx, hand_lm in enumerate(hand_landmarks_list):
        side = handedness_list[idx].classification[0].label if idx < len(handedness_list) else "Right"
        total += int(count_fingers(hand_lm, side))
    return str(total), 1.0


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_prediction(frame, label, confidence):
    conf_pct = int(confidence * 100)
    text     = f"{label}  {conf_pct}%" if label not in {"No Hand", "No Model", "Frame Too Dark"} else label
    color    = (0, 220, 0) if label not in {"No Hand", "No Model", "Frame Too Dark"} else (0, 0, 255)

    cv2.rectangle(frame, (12, 12), (520, 78), (20, 20, 20), -1)
    cv2.putText(frame, text, (24, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)


def enhance_frame(frame):
    gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < 45:
        frame = cv2.convertScaleAbs(frame, alpha=2.8, beta=55)
    return frame, brightness


# ── Camera loop ───────────────────────────────────────────────────────────────
def process_frame(frame, hands):
    analysis_frame, brightness = enhance_frame(frame)
    rgb = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = hands.process(rgb)
    rgb.flags.writeable = True

    if brightness < 3:
        draw_prediction(frame, "Frame Too Dark", 0.0)
        return frame, "Frame Too Dark", 0.0

    if results.multi_hand_landmarks:
        for hand_lm in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_lm,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

        handedness = results.multi_handedness or []
        label, confidence = predict_sign(results.multi_hand_landmarks, handedness)
    else:
        frame_buffer.clear()   # reset sequence buffer when hand disappears
        label, confidence = "No Hand", 0.0

    draw_prediction(frame, label, confidence)
    return frame, label, confidence


def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.6)
            cap.set(cv2.CAP_PROP_CONTRAST,   0.6)
            for _ in range(20):
                ok, _ = cap.read()
                time.sleep(0.05 if ok else 0.08)
            return cap
    return None


def camera_loop():
    cap = open_camera()
    if cap is None:
        with lock:
            state["prediction"] = "Camera Error"
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            frame, label, confidence = process_frame(frame, hands)

            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue

            update_spell_state(label, confidence)
            update_sentence(label, confidence)

            with lock:
                state["frame"]      = buffer.tobytes()
                state["prediction"] = label
                state["confidence"] = confidence
                state["word"]       = spell_state["current_word"]
                state["sentence"]   = spell_state["sentence"]

    cap.release()


def ensure_camera_thread():
    global camera_thread
    if camera_thread and camera_thread.is_alive():
        return
    stop_event.clear()
    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    camera_thread.start()


atexit.register(lambda: stop_event.set())


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    ensure_camera_thread()
    return render_template("index.html")


def generate_frames():
    ensure_camera_thread()
    while True:
        with lock:
            frame = state["frame"]
        if frame is None:
            time.sleep(0.03)
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    ensure_camera_thread()
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate",
                 "Pragma": "no-cache", "Expires": "0"},
    )


@app.route("/predict")
def predict():
    ensure_camera_thread()
    with lock:
        return jsonify({
            "sign":       state["prediction"],
            "confidence": round(state["confidence"] * 100),
            "word":       state.get("word", ""),
            "sentence":   state.get("sentence", ""),
            "sentence_ar": " ".join(WORDS.get(w.replace("_", " "), (w, w))[0] for w in state.get("sentence", "").split()),
            "sentence_en": " ".join(WORDS.get(w.replace("_", " "), (w, w))[1] for w in state.get("sentence", "").split()),
            "builder":    sentence.state(),
            "sign_ar":    WORDS.get(state["prediction"], (None,))[0],
            "sign_en":    WORDS.get(state["prediction"], (None, None))[1],
        })


@app.route("/sentence")
def sentence_get():
    with lock:
        return jsonify(sentence.state())


@app.route("/sentence/add/<path:sign>", methods=["POST"])
def sentence_add(sign):
    """Manual add (editing / testing mode)."""
    with lock:
        ok = sentence.add(sign, now=time.time() - 999)   # bypass the repeat debounce
        return jsonify({"added": ok, **sentence.state()})


@app.route("/sentence/undo", methods=["POST"])
def sentence_undo():
    with lock:
        sentence.undo(); return jsonify(sentence.state())


@app.route("/sentence/delete/<int:index>", methods=["POST"])
def sentence_delete(index):
    with lock:
        sentence.delete(index); return jsonify(sentence.state())


@app.route("/sentence/clear", methods=["POST"])
def sentence_clear():
    with lock:
        sentence.clear(); return jsonify(sentence.state())


@app.route("/sentence/confirm", methods=["POST"])
def sentence_confirm():
    """User confirmed the sentence: returns the texts the UI should speak."""
    with lock:
        r = sentence.confirm()
        return jsonify({"ok": r is not None, "speak_ar": r["ar"] if r else "",
                        "speak_en": r["en"] if r else "", **sentence.state()})


@app.route("/sentence/scenarios")
def sentence_scenarios():
    return jsonify({"vocab": {k: {"ar": v[0], "en": v[1], "role": v[2]} for k, v in GLOSS_VOCAB.items()},
                    "templates": scenario_table()})


@app.route("/camera/release", methods=["POST"])
def camera_release():
    """Stop the server's webcam loop so another app (e.g. the recording portal in the browser) can use the camera."""
    stop_event.set()
    t = camera_thread
    if t and t.is_alive():
        t.join(timeout=3)
    with lock:
        state["frame"] = None
    return jsonify({"released": True})


@app.route("/clear_spelling", methods=["POST"])
def clear_spelling():
    """Reset the spelled sentence manually (e.g. from a button in the UI)."""
    spell_state["current_word"]     = ""
    spell_state["sentence"]         = ""
    spell_state["last_letter"]      = None
    spell_state["last_letter_time"] = 0.0
    spell_state["no_hand_since"]    = None
    word_state.update({"last": None, "since": 0.0, "added_at": 0.0})
    with lock:
        sentence.clear()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    # camera starts lazily when "/" or /video_feed is opened, so the recording portal can use the webcam
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)
