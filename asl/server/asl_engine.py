"""
asl_engine.py - the ASL "brain" that any app can call (her Expo app, a Flask page, the Raspberry Pi).

You give it HAND POINTS for one camera frame at a time (not images). It answers:
  * WORDS mode  : waits for a whole sign (hands come up -> sign -> hands go down), then runs the
                  Transformer (78% on a person it never saw) and returns English + Arabic + confidence.
                  Only the 14 words our friends recorded can be answered. Below 50% -> "not sure".
  * LETTERS mode: the same spelling logic as asl/tools/spell_live.py (hold a letter ~0.5 s, J/Z from
                  the movement path, lower the hand -> word finished -> Arabic name/word).

Points must look like the training data: the camera frame MIRRORED (selfie view) BEFORE MediaPipe,
and MediaPipe's own "Left"/"Right" label for each hand. If a client cannot mirror the frame, send
mirrored=False and the engine converts (x -> 1-x, Left <-> Right).

Nothing here touches the Egyptian (ESL) system, the datasets or the saved models (read only).
"""
import csv, difflib, os, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ASL, "pipeline")); sys.path.insert(0, os.path.join(ASL, "alphabet"))
import config as C                                   # noqa: E402
from asl_features import clip_features, PER_HAND     # noqa: E402
import alpha_features as AF                          # noqa: E402

WORD_MODEL = os.environ.get("ASL_WORD_MODEL") or os.path.join(C.MODELS, "transformer", "asl_transformer_holdout.pt")
LETTER_MODEL = os.environ.get("ASL_LETTER_MODEL") or os.path.join(C.MODELS, "alphabet", "asl_alphabet.pkl")

# ── settings (seconds, so they do not depend on the client's frame rate) ─────────────────────────
SURE = 0.50            # below this the word is "not sure" (on Badea: 75% of signs answered, 87% of those right)
CAPTURE_FPS = 30.0     # training clips were ~30 fps: every sign is re-timed to this before the model sees it
# Words work like the recording portal: one sign = one 2.5 s window that starts when the hands come up.
# (MediaPipe often loses a hand for 0.2-0.8 s in the MIDDLE of a sign, so "hand gone" alone cannot end a sign.)
W_START_FRAMES = 2     # hand seen in this many frames in a row (after the hands were down) -> a sign starts
W_PREROLL_S = 0.30     # also keep this much from just before the start
W_WINDOW_S = 2.5       # same length as the portal recordings
W_EARLY_MIN_S = 1.0    # after at least this long...
W_EARLY_GONE_S = 0.8   # ...no hand for this long -> answer early (no need to wait for the full window)
W_REARM_S = 0.30       # after an answer: hands must be down this long before the next sign
W_MIN_HAND_FRAMES = 4  # fewer frames with a hand -> ignored (a hand just passing by)
L_HOLD_S, L_CONF, L_GONE_S, L_COOL_S = 0.50, 0.5, 0.70, 1.0   # spell_live: 12 / 18 / 25 frames at ~25 fps
L_MIN_FRAMES = 4
L_PATH_S = 0.80        # movement path kept for J / Z (spell_live: 20 frames)
GROUPS = [set("MN"), set("AEST"), set("CO"), set("UR"), set("XZ")]


# ── word model (Transformer, same class as asl/pipeline/step7_train_transformer.py) ──────────────
class WordModel:
    def __init__(self, path=WORD_MODEL):
        import torch, torch.nn as nn
        torch.set_num_threads(1)
        self.torch = torch

        class LandmarkTransformer(nn.Module):
            def __init__(self, n_in, n_cls, steps, d=96, heads=4, layers=3, ff=192, drop=0.2):
                super().__init__()
                self.emb = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
                self.cls = nn.Parameter(torch.zeros(1, 1, d))
                self.pos = nn.Parameter(torch.randn(1, steps + 1, d) * 0.02)
                enc = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(enc, layers)
                self.norm = nn.LayerNorm(d)
                self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, n_cls))

            def forward(self, x):
                h = self.emb(x)
                h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
                return self.head(self.norm(self.enc(h)[:, 0]))

        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.labels = [str(x) for x in ck["labels"]]
        self.steps = int(ck["time_steps"])
        self.net = LandmarkTransformer(ck["n_in"], len(self.labels), self.steps, **ck["arch"])
        self.net.load_state_dict(ck["state_dict"]); self.net.eval()
        self.mu, self.sd = np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32)
        self.path = path

    def proba(self, lm, pr):
        """lm (T,2,21,3), pr (T,2) at ~30 fps -> probabilities over self.labels, or None."""
        v = clip_features(lm, pr, self.steps)
        if v is None:
            return None
        T = self.steps
        a = v[:T * 2 * PER_HAND].reshape(T, 2 * PER_HAND); b = v[T * 2 * PER_HAND:].reshape(T, 4)
        x = (np.concatenate([a, b], 1) - self.mu) / self.sd
        with self.torch.no_grad():
            return self.torch.softmax(self.net(self.torch.tensor(x[None], dtype=self.torch.float32)), 1)[0].numpy()


class LetterModel:
    def __init__(self, path=LETTER_MODEL):
        import joblib
        b = joblib.load(path)
        self.clf, self.labels = b["classifier"], [str(x) for x in b["labels"]]
        if hasattr(self.clf, "n_jobs"):
            self.clf.n_jobs = 1
        self.feat = AF.hand_features_v2 if str(b.get("feature", "")).endswith("_v2") else AF.hand_features
        self.path = path

    def proba(self, pts, is_left):
        p = self.clf.predict_proba(self.feat(pts, is_left)[None])[0]
        out = np.zeros(len(self.labels)); out[self.clf.classes_] = p
        return out


# ── vocabulary: English / Arabic ─────────────────────────────────────────────────────────────────
def _load_vocab():
    voc = {}
    for r in csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig")):
        ar = (r.get("arabic") or "").split("/")[0].strip()      # "قف / كفاية" -> "قف"
        voc[r["gloss"]] = {"english": r.get("english") or r["gloss"], "arabic": ar}
    return voc


VOCAB = _load_vocab()
RECORDED = [g for g in C.ROUND2_SIGNS if g not in getattr(C, "REMOVED_SIGNS", set())]   # the 14 friend-recorded words

# names / word lookup for spelled words (copied from asl/tools/spell_live.py - keep the two in sync)
NAMES = {"YOSSEF": "يوسف", "YOUSSEF": "يوسف", "YOUSEF": "يوسف", "YOSEF": "يوسف", "MALAK": "ملك", "NOUR": "نور", "NOOR": "نور",
         "YAKOUT": "ياقوت", "NADER": "نادر", "BADEA": "بديع", "MOHAMED": "محمد", "MOHAMMED": "محمد", "AHMED": "أحمد",
         "MAHMOUD": "محمود", "MOSTAFA": "مصطفى", "MUSTAFA": "مصطفى", "OMAR": "عمر", "ALI": "علي", "HASSAN": "حسن",
         "HUSSEIN": "حسين", "KHALED": "خالد", "KARIM": "كريم", "AMR": "عمرو", "TAREK": "طارق", "SARA": "سارة", "SARAH": "سارة",
         "MARIAM": "مريم", "MARYAM": "مريم", "FATMA": "فاطمة", "AYA": "آية", "NADA": "ندى", "HANA": "هنا", "MONA": "منى",
         "SALMA": "سلمى", "ESRAA": "إسراء", "YASMIN": "ياسمين", "HAGAR": "هاجر", "ZEINAB": "زينب", "ABDELRAHMAN": "عبدالرحمن",
         "IBRAHIM": "إبراهيم", "YOUSRA": "يسرا", "MAI": "مي", "ADAM": "آدم", "EYAD": "إياد", "ZIAD": "زياد", "SEIF": "سيف"}
SPELL_WORDS = {v["english"].upper().replace(" ", ""): v["arabic"] for v in VOCAB.values() if v["arabic"]}
DIGRAPH = [("SH", "ش"), ("KH", "خ"), ("TH", "ث"), ("GH", "غ"), ("OU", "و"), ("OO", "و"), ("EE", "ي"), ("AA", "ا")]
SINGLE = dict(A="ا", B="ب", C="ك", D="د", E="ي", F="ف", G="ج", H="ه", I="ي", J="ج", K="ك", L="ل", M="م", N="ن", O="و",
              P="ب", Q="ق", R="ر", S="س", T="ت", U="و", V="ف", W="و", X="كس", Y="ي", Z="ز")
LOOKALIKE = {"M": "N", "N": "M", "C": "O", "O": "C", "U": "R", "R": "U", "S": "TAE", "T": "SNX", "A": "TSE", "E": "MAS",
             "X": "ZT", "Z": "X"}


def transliterate(w):
    out, i = "", 0
    while i < len(w):
        two = w[i:i + 2]; hit = next((a for p, a in DIGRAPH if p == two), None)
        if hit:
            out += hit; i += 2; continue
        ch = w[i]
        if ch in "AE" and 0 < i < len(w) - 1:
            i += 1; continue
        out += SINGLE.get(ch, ""); i += 1
    return out


def _variants(w):
    out = {w}
    for i, ch in enumerate(w):
        for alt in LOOKALIKE.get(ch, ""):
            for v in list(out):
                out.add(v[:i] + alt + v[i + 1:])
        if len(out) > 4000:
            break
    return out


def spelled_to_arabic(word):
    known = {**NAMES, **SPELL_WORDS}
    if word in known:
        return word, known[word], "exact"
    hits = [v for v in _variants(word) if v in known]
    if hits:
        best = min(hits, key=lambda v: sum(a != b for a, b in zip(v, word)))
        return best, known[best], f"look-alike letters fixed {word} -> {best}"
    m = [c for c in difflib.get_close_matches(word, list(known), n=3, cutoff=0.8) if abs(len(c) - len(word)) <= 1][:1]
    if m:
        return m[0], known[m[0]], f"corrected {word} -> {m[0]}"
    return word, transliterate(word), "by sound"


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────
def parse_hands(hands, mirrored=True, swap=False):
    """hands: [{"label": "Left"|"Right", "points": [[x,y,z] x21]}] -> list of (slot, points(21,3), label)."""
    out = []
    for h in hands or []:
        p = np.asarray(h.get("points"), np.float32)
        if p.shape[0] != 21:
            continue
        if p.shape[1] == 2:
            p = np.concatenate([p, np.zeros((21, 1), np.float32)], 1)
        p = p[:, :3].copy()
        lab = str(h.get("label", "Right"))
        if not mirrored:                         # client sent a raw (non-mirrored) frame: mirror it here
            p[:, 0] = 1.0 - p[:, 0]
            lab = "Left" if lab == "Right" else "Right"
        if swap:
            lab = "Left" if lab == "Right" else "Right"
        out.append((0 if lab == "Right" else 1, p, lab))
    return out


def retime(frames, fps=CAPTURE_FPS):
    """frames: list of (t_seconds, lm(2,21,3), pr(2)) -> (lm, pr) re-sampled to `fps` by linear interpolation,
    so a phone sending 12 frames/s gives the model the same kind of clip as the 30 fps training videos."""
    t = np.array([f[0] for f in frames], np.float64)
    LM = np.stack([f[1] for f in frames]); PR = np.stack([f[2] for f in frames])
    if len(t) < 2 or t[-1] - t[0] <= 0:
        return LM, PR
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    j = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 2)
    w = ((grid - t[j]) / np.maximum(t[j + 1] - t[j], 1e-9)).clip(0, 1).astype(np.float32)
    lm = np.zeros((len(grid), 2, 21, 3), np.float32); pr = np.zeros((len(grid), 2), np.float32)
    for s in range(2):
        a, b = PR[j, s] > 0, PR[j + 1, s] > 0
        both = a & b
        ww = w[:, None, None]
        lm[both, s] = (1 - ww[both]) * LM[j[both], s] + ww[both] * LM[j[both] + 1, s]
        only_a = a & ~b & (w < 0.5); only_b = b & ~a & (w >= 0.5)
        lm[only_a, s] = LM[j[only_a], s]; lm[only_b, s] = LM[j[only_b] + 1, s]
        pr[both | only_a | only_b, s] = 1.0
    return lm, pr


# ── per-user state ──────────────────────────────────────────────────────────────────────────────
class WordSession:
    """waiting -> (hands come up) -> signing (2.5 s window) -> answer -> hands_down_please -> waiting"""

    def __init__(self, engine):
        self.e = engine; self.reset()

    def reset(self):
        self.state, self.frames, self.pre, self.run = "waiting", [], [], 0
        self.start_t, self.last_hand_t, self.no_hand_since = None, None, None
        self.result, self.result_id, self.expect = None, 0, ""

    def _start(self, t):
        self.state, self.start_t = "signing", t
        self.frames = [f for f in self.pre if t - f[0] <= W_PREROLL_S]
        self.pre, self.run = [], 0

    def _finish(self, t, why):
        frames, self.frames = self.frames, []
        self.state = "hands_down_please"
        hand_frames = sum(1 for f in frames if f[2].max() > 0)
        if hand_frames < W_MIN_HAND_FRAMES:
            return
        lm, pr = retime(frames)
        p = self.e.words.proba(lm, pr)
        if p is None:
            return
        self.result = self.e.describe_word(p, hand_frames=hand_frames, seconds=round(frames[-1][0] - frames[0][0], 2), ended=why)
        self.result_id += 1
        if self.e.debug_dir:                      # diagnostic: keep this sign's hand points (no pictures)
            os.makedirs(self.e.debug_dir, exist_ok=True)
            name = time.strftime("%Y%m%d_%H%M%S") + f"_{self.result_id:03d}_{self.expect or 'x'}_{self.result['sign']}"
            np.savez_compressed(os.path.join(self.e.debug_dir, name + ".npz"),
                                t=np.array([f[0] for f in frames]), lm=np.stack([f[1] for f in frames]),
                                present=np.stack([f[2] for f in frames]), labels=np.array([f[3] for f in frames], dtype=object),
                                expect=self.expect or "", answer=self.result["sign"], confidence=self.result["confidence"],
                                model_top3=np.array(self.result.get("model_top3", []), dtype=object))

    def frame(self, t, hands):
        """t in seconds (any clock that only goes forward). Returns the status dict for the client."""
        lm = np.zeros((2, 21, 3), np.float32); pr = np.zeros(2, np.float32)
        raw_labels = "+".join(lab for _, _, lab in hands)
        for slot, p, _ in hands:
            if pr[slot]:
                slot = 1 - slot
                if pr[slot]:
                    continue
            lm[slot], pr[slot] = p, 1.0
        seen = pr.max() > 0
        if seen:
            self.last_hand_t, self.no_hand_since = t, None
        elif self.no_hand_since is None:
            self.no_hand_since = t
        gone = 0.0 if seen else t - self.no_hand_since

        if self.state == "hands_down_please" and not seen and gone >= W_REARM_S:
            self.state = "waiting"
        if self.state == "waiting":
            self.pre.append((t, lm, pr, raw_labels)); self.pre = [f for f in self.pre if t - f[0] <= W_PREROLL_S]
            self.run = self.run + 1 if seen else 0
            if self.run >= W_START_FRAMES:
                self._start(self.pre[0][0] if self.pre else t)
        elif self.state == "signing":
            self.frames.append((t, lm, pr, raw_labels))
            if t - self.start_t >= W_WINDOW_S:
                self._finish(t, "2.5 s window")
            elif t - self.start_t >= W_EARLY_MIN_S and gone >= W_EARLY_GONE_S:
                self._finish(t, "hands down")
        return {"mode": "words", "state": self.state, "hand_count": int(pr.sum()),
                "seconds_left": round(max(0.0, W_WINDOW_S - (t - self.start_t)), 1) if self.state == "signing" else None,
                "result_id": self.result_id, "result": self.result}

    def start_now(self, t):
        """Button: start a sign now (for people who keep their hands in view)."""
        self._start(t)
        return {"mode": "words", "state": self.state, "result_id": self.result_id, "result": self.result}

    def end_now(self, t):
        """Button: answer now with what was captured."""
        if self.state == "signing":
            self._finish(t, "ended by button")
        self.state = "waiting"
        return {"mode": "words", "state": self.state, "result_id": self.result_id, "result": self.result}


class LetterSession:
    def __init__(self, engine):
        self.e = engine; self.reset()

    def reset(self):
        self.probs, self.win, self.path = [], [], []
        self.word, self.last_add, self.moved, self.cool_until, self.travel = "", None, True, 0.0, 0.0
        self.no_hand_since, self.finished, self.finished_id = None, None, 0

    def _finish_word(self):
        if self.word:
            eng, ar, how = spelled_to_arabic(self.word)
            self.finished = {"spelled": self.word, "english": eng, "arabic": ar, "how": how}
            self.finished_id += 1
        self.word, self.last_add = "", None

    def frame(self, t, hands):
        labels = self.e.letters.labels
        cur = {"letter": "", "confidence": 0.0, "second": ""}
        added = ""
        if hands:
            self.no_hand_since = None
            _, pts, lab = hands[0]
            p = self.e.letters.proba(pts, lab == "Left")
            o = np.argsort(-p)
            cur = {"letter": labels[o[0]], "confidence": round(float(p[o[0]]), 3),
                   "second": f"{labels[o[1]]} {p[o[1]]:.0%}"}
            size = float(np.linalg.norm(pts[9, :2] - pts[0, :2])) + 1e-6
            self.path.append((t, pts[8, :2] / size, pts[20, :2] / size, pts[0, :2] / size))
            self.path = [q for q in self.path if t - q[0] <= L_PATH_S]
            if len(self.path) >= 2:
                self.travel += float(np.linalg.norm(self.path[-1][3] - self.path[-2][3]))
            if self.travel > 1.0:
                self.moved = True
            if t < self.cool_until:
                self.probs, self.win = [], []
            self.probs.append((t, p)); self.probs = [q for q in self.probs if t - q[0] <= L_HOLD_S]
            avg = np.mean([q[1] for q in self.probs], 0); top = int(np.argmax(avg)); L0 = labels[top]
            grp = next((g for g in GROUPS if L0 in g), {L0})
            gp = sum(avg[labels.index(x)] for x in grp if x in labels)
            steady = avg[top] >= L_CONF or gp >= 0.6
            self.win.append((t, L0 if steady else "")); self.win = [q for q in self.win if t - q[0] <= L_HOLD_S]
            full = len(self.probs) >= L_MIN_FRAMES and t - self.probs[0][0] >= L_HOLD_S * 0.8
            if full and t >= self.cool_until and self.win[-1][1] and \
                    sum(1 for q in self.win if q[1] and q[1] in grp) >= len(self.win) - 1:
                L = L0
                tip = np.array([q[1] for q in self.path]); pinky = np.array([q[2] for q in self.path])
                travel = lambda a: float(np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1))) if len(a) > 2 else 0.0
                if L in ("I", "J") and travel(pinky) > 1.2:
                    L = "J"
                elif L in ("D", "X", "Z") and travel(tip) > 1.5:
                    L = "Z"
                if L != self.last_add or self.moved:
                    self.word += L; added = L
                    self.last_add, self.moved, self.travel = L, False, 0.0
                    self.win, self.path, self.probs = [], [], []
                    self.cool_until = t + L_COOL_S
        else:
            if self.no_hand_since is None:
                self.no_hand_since = t
            self.win, self.path, self.probs, self.moved = [], [], [], True
            if self.word and t - self.no_hand_since >= L_GONE_S:
                self._finish_word()
        hold = len([q for q in self.win if q[1]]) / max(1, len(self.win)) if self.win else 0.0
        return {"mode": "letters", "hand_count": len(hands), **cur, "hold": round(hold, 2), "added": added,
                "word": self.word, "finished_id": self.finished_id, "finished": self.finished}

    def finish_now(self):
        self._finish_word()
        return {"mode": "letters", "word": self.word, "finished_id": self.finished_id, "finished": self.finished}

    def backspace(self):
        self.word = self.word[:-1]; self.last_add = self.word[-1] if self.word else None
        return {"mode": "letters", "word": self.word}


class Engine:
    """Loads both models once; keeps one state per user/session id."""

    def __init__(self, load_words=True, load_letters=True, debug_dir=None):
        self.debug_dir = debug_dir
        self.words = WordModel() if load_words else None
        self.letters = LetterModel() if load_letters else None
        if self.words:
            keep = [g for g in RECORDED if g in self.words.labels]
            self.keep = np.array([1.0 if g in keep else 0.0 for g in self.words.labels])
            self.word_list = keep
        self.sessions, self.lock = {}, threading.Lock()

    def describe_word(self, p, **extra):
        q = p * self.keep                               # only the 14 recorded words can be answered
        o = [int(i) for i in np.argsort(-q)[:3]]
        def item(i):
            g = self.words.labels[i]; v = VOCAB.get(g, {})
            return {"sign": g, "english": v.get("english", g), "arabic": v.get("arabic", ""), "confidence": round(float(q[i]), 3)}
        best = item(o[0])
        raw = [int(i) for i in np.argsort(-p)[:3]]          # diagnostic: the model's guess over ALL its words
        raw3 = [f"{self.words.labels[i]} {p[i]:.0%}" for i in raw]
        print(f"[word] answer: {best['english']} {best['confidence']:.0%}  | model's own top 3 (all words): {', '.join(raw3)}", flush=True)
        return {**best, "sure": best["confidence"] >= SURE, "top3": [item(i) for i in o], "model_top3": raw3, **extra}

    def session(self, sid, mode):
        key = (str(sid), mode)
        with self.lock:
            s = self.sessions.get(key)
            if s is None:
                s = self.sessions[key] = (WordSession if mode == "words" else LetterSession)(self)
                s.lock, s.seen = threading.Lock(), time.time()
            if len(self.sessions) > 200:               # forget users idle for 10 minutes
                for k in [k for k, v in self.sessions.items() if time.time() - v.seen > 600]:
                    self.sessions.pop(k, None)
        s.seen = time.time()
        return s

    def frame(self, sid, mode, t, hands, mirrored=True, swap=False, expect=None):
        if mode not in ("words", "letters"):
            raise ValueError("mode must be 'words' or 'letters'")
        if (mode == "words" and not self.words) or (mode == "letters" and not self.letters):
            raise ValueError(f"{mode} model is not loaded")
        s = self.session(sid, mode)
        with s.lock:
            if expect is not None and mode == "words":
                s.expect = str(expect)
            return s.frame(float(t), parse_hands(hands, mirrored, swap))

    # ── hand finder on the server: the SAME Python MediaPipe (mp.solutions.hands 0.10.14) as the training ──
    # The browser sends a mirrored camera picture (selfie view, like the training videos after their flip);
    # the server finds the hands itself, so the points match the training data exactly.
    def _hand_finder(self, s, mode):
        if getattr(s, "finder", None) is None:
            import mediapipe as mp
            if mode == "words":     # settings of the training landmark extraction (config.py)
                s.finder = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                                    model_complexity=C.MP_MODEL_COMPLEXITY,
                                                    min_detection_confidence=C.MP_MIN_DETECTION, min_tracking_confidence=0.5)
            else:                   # settings of asl/tools/spell_live.py
                s.finder = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0,
                                                    min_detection_confidence=0.6, min_tracking_confidence=0.5)
        return s.finder

    def frame_image(self, sid, mode, t, image_bytes, expect=None):
        import cv2
        if mode not in ("words", "letters"):
            raise ValueError("mode must be 'words' or 'letters'")
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not read the picture")
        light = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        if light < 90:            # dim room: brighten (only helps MediaPipe FIND the hand; points stay in the same place)
            gain = min(2.5, 110.0 / max(light, 1.0))
            img = cv2.convertScaleAbs(img, alpha=gain, beta=10)
        s = self.session(sid, mode)
        with s.lock:
            res = self._hand_finder(s, mode).process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            hands = []
            if res.multi_hand_landmarks:
                for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    hands.append({"label": hd.classification[0].label, "points": [[p.x, p.y, p.z] for p in hl.landmark]})
            if expect is not None and mode == "words":
                s.expect = str(expect)
            out = s.frame(float(t), parse_hands(hands, mirrored=True, swap=False))
        out["hands"] = [{"label": h["label"], "points": [p[:2] for p in h["points"]]} for h in hands]
        out["light"] = round(light)
        return out

    def info(self):
        return {"words": [{"sign": g, **VOCAB.get(g, {})} for g in (self.word_list if self.words else [])],
                "letters": self.letters.labels if self.letters else [],
                "word_model": os.path.basename(self.words.path) if self.words else None,
                "letter_model": os.path.basename(self.letters.path) if self.letters else None,
                "sure_threshold": SURE}
