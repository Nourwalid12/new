"""Spelling mode (ASL alphabet) - live with your webcam. ASL only; Egyptian SL is not touched.

    python asl\\tools\\spell_live.py            (webcam 0)
    python asl\\tools\\spell_live.py --cam 1    (another camera)

How to spell:  hold each letter steady ~0.5 s -> it is added.
               same letter twice (the SS in YOSSEF): move/bounce the hand a little, then hold again.
               J / Z: draw them in the air (I-hand drawing J, index finger drawing Z).
               lower your hand (~1 s) or press SPACE -> word finished -> English + Arabic shown, Arabic printed in the terminal.
Keys: BACKSPACE = delete last letter,  C = clear,  SPACE = finish word,  Q = quit.
Sound: needs  pip install pyttsx3  (uses the Windows voices; Arabic if an Arabic voice is installed).
Nothing is saved.
"""
import argparse, collections, csv, difflib, os, sys, time
import cv2, numpy as np, joblib, mediapipe as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "alphabet")); sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import alpha_features as AF
import config as C

ap = argparse.ArgumentParser(); ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--hold", type=int, default=12, help="frames a letter must be held (higher = slower, fewer mistakes)")
ap.add_argument("--model", default=os.path.join(C.MODELS, "alphabet", "asl_alphabet.pkl")); args = ap.parse_args()
B = joblib.load(args.model); CLF, LABELS = B["classifier"], B["labels"]
if hasattr(CLF, "n_jobs"): CLF.n_jobs = 1          # one image at a time: parallel threads only add delay
FEAT = AF.hand_features_v2 if B.get("feature", "").endswith("_v2") else AF.hand_features
print("letter model:", os.path.basename(args.model), "|", B.get("model_type"), "|", B.get("feature"))

# ── English -> Arabic ─────────────────────────────────────────────────────────
NAMES = {"YOSSEF": "يوسف", "YOUSSEF": "يوسف", "YOUSEF": "يوسف", "YOSEF": "يوسف", "MALAK": "ملك", "NOUR": "نور", "NOOR": "نور",
         "YAKOUT": "ياقوت", "NADER": "نادر", "BADEA": "بديع", "MOHAMED": "محمد", "MOHAMMED": "محمد", "AHMED": "أحمد",
         "MAHMOUD": "محمود", "MOSTAFA": "مصطفى", "MUSTAFA": "مصطفى", "OMAR": "عمر", "ALI": "علي", "HASSAN": "حسن",
         "HUSSEIN": "حسين", "KHALED": "خالد", "KARIM": "كريم", "AMR": "عمرو", "TAREK": "طارق", "SARA": "سارة", "SARAH": "سارة",
         "MARIAM": "مريم", "MARYAM": "مريم", "FATMA": "فاطمة", "AYA": "آية", "NADA": "ندى", "HANA": "هنا", "MONA": "منى",
         "SALMA": "سلمى", "ESRAA": "إسراء", "YASMIN": "ياسمين", "HAGAR": "هاجر", "ZEINAB": "زينب", "ABDELRAHMAN": "عبدالرحمن",
         "IBRAHIM": "إبراهيم", "YOUSRA": "يسرا", "MAI": "مي", "ADAM": "آدم", "EYAD": "إياد", "ZIAD": "زياد", "SEIF": "سيف"}
WORDS = {}
try:
    for r in csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig")):
        if r.get("english") and r.get("arabic"): WORDS[r["english"].upper().replace(" ", "")] = r["arabic"]
except Exception: pass
DIGRAPH = [("SH", "ش"), ("KH", "خ"), ("TH", "ث"), ("GH", "غ"), ("OU", "و"), ("OO", "و"), ("EE", "ي"), ("AA", "ا")]
SINGLE = dict(A="ا", B="ب", C="ك", D="د", E="ي", F="ف", G="ج", H="ه", I="ي", J="ج", K="ك", L="ل", M="م", N="ن", O="و",
              P="ب", Q="ق", R="ر", S="س", T="ت", U="و", V="ف", W="و", X="كس", Y="ي", Z="ز")
def transliterate(w):
    out, i = "", 0
    while i < len(w):
        two = w[i:i + 2]; hit = next((a for p, a in DIGRAPH if p == two), None)
        if hit: out += hit; i += 2; continue
        ch = w[i]
        if ch in "AE" and 0 < i < len(w) - 1: i += 1; continue   # short a/e inside a word are not written in Arabic
        out += SINGLE.get(ch, ""); i += 1
    return out
# letters the model often mixes up (tested on unseen people): try swapping them to find a known word
LOOKALIKE = {"M": "N", "N": "M", "C": "O", "O": "C", "U": "R", "R": "U", "S": "TAE", "T": "SNX", "A": "TSE", "E": "MAS",
             "X": "ZT", "Z": "X"}
def lookalike_variants(w):
    out = {w}
    for i, ch in enumerate(w):
        for alt in LOOKALIKE.get(ch, ""):
            for v in list(out): out.add(v[:i] + alt + v[i + 1:])
        if len(out) > 4000: break
    return out
def to_arabic(word):
    known = {**NAMES, **WORDS}
    if word in known: return word, known[word], "exact"
    hits = [v for v in lookalike_variants(word) if v in known]
    if hits:
        best = min(hits, key=lambda v: sum(a != b for a, b in zip(v, word)))
        return best, known[best], f"look-alike letters fixed {word} -> {best}"
    m = [c for c in difflib.get_close_matches(word, list(known), n=3, cutoff=0.8) if abs(len(c) - len(word)) <= 1][:1]   # only small spelling slips
    if m: return m[0], known[m[0]], f"corrected {word} -> {m[0]}"
    return word, transliterate(word), "by sound"


# ── voice (offline, Windows voices through pyttsx3) ───────────────────────────
import queue, threading
SAY = queue.Queue()
def _voice_worker():
    try:
        import pyttsx3
    except ImportError:
        print("(no sound: run  pip install pyttsx3)"); return
    eng = pyttsx3.init()
    ar = [v for v in eng.getProperty("voices") if any(k in (v.name + v.id).lower() for k in ("arab", "ar-", "ar_", "hoda", "naayf", "salma", "shakir"))]
    if ar: eng.setProperty("voice", ar[0].id); print("Arabic voice:", ar[0].name)
    else: print("No Arabic voice on this computer -> speaking English. To add one: Windows Settings > Time & language > Speech > Add voices > Arabic (Egypt)")
    while True:
        a, e = SAY.get()
        try: eng.say(a if ar else e); eng.runAndWait()
        except Exception as ex: print("voice error:", ex)
threading.Thread(target=_voice_worker, daemon=True).start()

# ── live loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.cam)
if not cap.isOpened(): raise SystemExit(f"Camera {args.cam} did not open. Try --cam 1")
HOLD, CONF, GONE = args.hold, 0.5, 18                       # frames to hold a letter, min (averaged) confidence, frames without hand = word end
GROUPS = [set("MN"), set("AEST"), set("CO"), set("UR"), set("XZ")]   # letters that look alike: they may flicker, so they count together
probs = collections.deque(maxlen=HOLD)
COOL = 25; cool = 0; travel_since = 0.0                                   # frames to wait after a letter is added (time to change hand shape)
win = collections.deque(maxlen=HOLD); path = collections.deque(maxlen=20)
word, last_add, moved, no_hand, result = "", None, True, 0, ""
draw, HANDS = mp.solutions.drawing_utils, mp.solutions.hands
with HANDS.Hands(max_num_hands=1, model_complexity=0, min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
    while True:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.flip(fr, 1)
        res = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        cur, conf, second = "", 0.0, ""
        if res.multi_hand_landmarks:
            no_hand = 0
            hl, hd = res.multi_hand_landmarks[0], res.multi_handedness[0]
            draw.draw_landmarks(fr, hl, HANDS.HAND_CONNECTIONS)
            pts = np.array([(p.x, p.y, p.z) for p in hl.landmark], np.float32)
            p = CLF.predict_proba(FEAT(pts, hd.classification[0].label == "Left")[None])[0]
            o = np.argsort(-p); j = int(o[0]); cur, conf = LABELS[CLF.classes_[j]], float(p[j]); second = f"{LABELS[CLF.classes_[o[1]]]} {p[o[1]]:.0%}"
            size = float(np.linalg.norm(pts[9, :2] - pts[0, :2])) + 1e-6
            path.append((pts[8, :2] / size, pts[20, :2] / size, pts[0, :2] / size))
            if len(path) >= 2: travel_since += float(np.linalg.norm(path[-1][2] - path[-2][2]))
            if travel_since > 1.0: moved = True     # a clear bounce/slide (about one hand-length) -> allows the same letter again
            if cool > 0: cool -= 1; probs.clear(); win.clear()
            pv = np.zeros(len(LABELS)); pv[CLF.classes_] = p; probs.append(pv)
            avg = np.mean(probs, 0); top = int(np.argmax(avg)); L0 = LABELS[top]
            grp = next((g for g in GROUPS if L0 in g), {L0})
            gp = sum(avg[LABELS.index(x)] for x in grp if x in LABELS)
            steady = avg[top] >= CONF or gp >= 0.6          # sure of the letter, or sure it is one of a look-alike group
            win.append(L0 if steady else "")
            if len(probs) == HOLD and win[-1] and sum(1 for x in win if x and (x in grp)) >= HOLD - 1:
                L = L0
                tip = np.array([q[0] for q in path]); pinky = np.array([q[1] for q in path])
                travel = lambda a: float(np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1))) if len(a) > 2 else 0.0
                if L in ("I", "J") and travel(pinky) > 1.2: L = "J"                   # I-hand drawing in the air
                elif L in ("D", "X", "Z") and travel(tip) > 1.5: L = "Z"            # index finger drawing in the air
                if L != last_add or moved:
                    word += L; last_add, moved = L, False; win.clear(); path.clear(); probs.clear(); cool = COOL; travel_since = 0.0
        else:
            no_hand += 1; win.clear(); path.clear(); probs.clear(); moved = True
        k = cv2.waitKey(1) & 0xFF
        if (no_hand == GONE and word) or (k == 32 and word):
            eng, ar, how = to_arabic(word)
            result = f"{word}  ->  {eng}  ({how})"; print(f"\nWORD: {word}   ->   {eng}   =   {ar}   [{how}]", flush=True); SAY.put((ar, eng))
            word, last_add = "", None
        if k == 8: word = word[:-1]; last_add = word[-1] if word else None
        if k in (ord("c"), ord("C")): word, last_add, result = "", None, ""
        if k in (ord("q"), 27): break
        h, w = fr.shape[:2]
        cv2.rectangle(fr, (0, 0), (w, 120), (20, 20, 20), -1)
        cv2.putText(fr, f"letter: {cur or '-'}  {conf:.0%}   (2nd: {second})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        bar = int(200 * min(1, len([x for x in win if x]) / HOLD))
        cv2.rectangle(fr, (330, 12), (330 + bar, 32), (0, 200, 0), -1); cv2.rectangle(fr, (330, 12), (530, 32), (200, 200, 200), 1)
        cv2.putText(fr, f"word: {word}_", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        cv2.putText(fr, result, (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 2)
        cv2.putText(fr, "BACKSPACE delete | C clear | SPACE finish | Q quit (Arabic is printed in the terminal)", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow("ASL spelling", fr)
cap.release(); cv2.destroyAllWindows()
