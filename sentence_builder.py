"""
sentence_builder.py — turn a sequence of recognised signs into a communication sentence.

Design rules
  * The recognised signs ("glosses") are kept exactly as they arrived; they are
    never reordered or deleted by the builder (requirement 8).
  * The sentence is produced by matching the glosses against SCENARIO TEMPLATES.
    A template may add only grammatical glue (pronouns, "عندي", copula, articles);
    it never adds a content word the user did not sign (requirement 9).
  * Matching is order-independent, because Egyptian Sign Language (ESL) does not
    follow spoken-Arabic word order: it is topic–comment, verbs and negation tend
    to come last, question words come last, pronouns are often dropped or pointed
    (requirement 10).  Each template records the typical ESL signing order as
    `esl_order` for the dictionary / demo screens — this must still be verified
    with Deaf signers; it is a working hypothesis, not a grammar reference.
  * If no template matches, the fallback is the plain glosses joined in the order
    signed, so the output never says more than the user did.

Public API
    sb = SentenceBuilder()
    sb.add("awez")              -> True if added (debounces repeats)
    sb.undo(); sb.delete(i); sb.clear(); text = sb.confirm()
    sb.state()  -> dict for the UI / API
"""
from __future__ import annotations
import csv, os, time
from dataclasses import dataclass, field

# ── Sign vocabulary: gloss id → (Arabic gloss, English gloss, role) ───────────
# role: PRON pronoun, V verb, N noun, ADJ state/adjective, NEG negation,
#       Q question word, MOD modal/politeness, SOC social formula, CTRL control
VOCAB = {
    "ana":       ("أنا",       "I",            "PRON"),
    "enta":      ("انت",       "you",          "PRON"),
    "awez":      ("عاوز",      "want",         "V"),
    "mehtag":    ("محتاج",     "need",         "V"),
    "aroh":      ("أروح",      "go",           "V"),
    "saadni":    ("ساعدني",    "help",         "V"),
    "estanna":   ("استنى",     "wait",         "V"),
    "fahem":     ("فاهم",      "understand",   "V"),
    "kalam":     ("كلام",      "speech",       "N"),
    "maya":      ("ماء",       "water",        "N"),
    "akl":       ("أكل",       "food",         "N"),
    "doctor":    ("دكتور",     "doctor",       "N"),
    "mostashfa": ("مستشفى",    "hospital",     "N"),
    "beit":      ("بيت",       "home",         "N"),
    "hammam":    ("حمام",      "bathroom",     "N"),
    "mosaada":   ("مساعدة",    "help",         "N"),
    "taaban":    ("تعبان",     "tired/sick",   "ADJ"),
    "sodaa":     ("صداع",      "headache",     "N"),
    "alam":      ("ألم",       "pain",         "N"),
    "atshan":    ("عطشان",     "thirsty",      "ADJ"),
    "gaan":      ("جعان",      "hungry",       "ADJ"),
    "kowayes":   ("كويس",      "fine",         "ADJ"),
    "metaalak":  ("متقلق",     "worried",      "ADJ"),
    "kefaya":    ("كفاية",     "enough",       "ADJ"),
    "tamam":     ("تمام",      "OK",           "ADJ"),
    "la":        ("لا",        "no",           "NEG"),
    "mesh":      ("مش",        "not",          "NEG"),
    "naam":      ("نعم",       "yes",          "SOC"),
    "ahlan":     ("أهلاً",      "hello",        "SOC"),
    "shukran":   ("شكراً",      "thank you",    "SOC"),
    "asef":      ("آسف",       "sorry",        "SOC"),
    "bye":       ("مع السلامة", "goodbye",      "SOC"),
    "momken":    ("ممكن",      "can/please",   "MOD"),
    "men_fadlak":("من فضلك",   "please",       "MOD"),
    "fein":      ("فين",       "where",        "Q"),
    "esmi":      ("اسمي",      "my name",      "N"),
}

# ── Sentence-signs: one recorded sign = one complete sentence (ids match dataset/custom/words.csv) ──
SENTENCE_SIGNS = {
    "need_help": ("أنا محتاج مساعدة", "I need help", "Asking for help"),
    "tired": ("أنا تعبان", "I feel sick / tired", "Health"),
    "headache": ("عندي صداع", "I have a headache", "Medical"),
    "pain": ("عندي ألم", "I have pain", "Medical"),
    "need_doctor": ("محتاج دكتور", "I need a doctor", "Medical"),
    "go_hospital": ("عاوز أروح المستشفى", "I want to go to the hospital", "Emergency"),
    "thirsty_water": ("أنا عطشان، عاوز ماء", "I'm thirsty, I want water", "Basic needs"),
    "hungry_food": ("أنا جعان، عاوز أكل", "I'm hungry, I want food", "Basic needs"),
    "not_understand": ("مش فاهم الكلام", "I don't understand", "Communication"),
    "can_help": ("ممكن تساعدني؟", "Can you help me?", "Asking for help"),
    "thanks": ("شكراً ليك", "Thank you", "Social"),
    "wait_please": ("استنى من فضلك", "Wait, please", "Communication"),
    "go_home": ("أنا عاوز أروح البيت", "I want to go home", "Daily life"),
    "where_bathroom": ("فين الحمام؟", "Where is the bathroom?", "Questions"),
    "fine_worried": ("أنا كويس، متقلقش", "I'm fine, don't worry", "Daily life"),
}
for _id, (_ar, _en, _pu) in SENTENCE_SIGNS.items():
    VOCAB[_id] = (_ar, _en, "SENT")

# Labels produced by the EXISTING models → gloss ids (so nothing has to be retrained)
LABEL_TO_GLOSS = {
    # static sign_model.pkl
    "Hello": "ahlan", "Bye": "bye", "Thank You": "shukran", "No": "la", "Perfect": "tamam",
    "I": "ana", "help": "saadni", "want": "awez", "my": None, "name": "esmi",
    # dynamic sequence_model.pkl (Egyptian video set)
    "docktor": "doctor", "alam": "alam", "msh 3waz": "mesh_awez", "whashny": None,
    "idle": None, "want_seq": "awez",
}
# compound glosses that expand to two vocabulary glosses
COMPOUND = {"mesh_awez": ["mesh", "awez"]}

# ── Scenario templates ───────────────────────────────────────────────────────
# signs: the set of glosses that must ALL be present (order-free).
# optional: glosses that may also be present without breaking the match.
# ar/en: the sentence. Only glue words are added.  esl_order: typical signing order.
@dataclass(frozen=True)
class Template:
    id: str
    scenario: str
    signs: frozenset
    ar: str
    en: str
    esl_order: tuple
    optional: frozenset = frozenset({"ana"})

def T(id, scenario, signs, ar, en, esl_order, optional=("ana",)):
    return Template(id, scenario, frozenset(signs), ar, en, tuple(esl_order), frozenset(optional))

TEMPLATES = [
    T("need_help_sign", "Asking for help", ["need_help"], "أنا محتاج مساعدة", "I need help", ["need_help"], optional=()),
    T("tired_sign", "Health", ["tired"], "أنا تعبان", "I feel sick / tired", ["tired"], optional=()),
    T("headache_sign", "Medical", ["headache"], "عندي صداع", "I have a headache", ["headache"], optional=()),
    T("pain_sign", "Medical", ["pain"], "عندي ألم", "I have pain", ["pain"], optional=()),
    T("need_doctor_sign", "Medical", ["need_doctor"], "محتاج دكتور", "I need a doctor", ["need_doctor"], optional=()),
    T("go_hospital_sign", "Emergency", ["go_hospital"], "عاوز أروح المستشفى", "I want to go to the hospital", ["go_hospital"], optional=()),
    T("thirsty_water_sign", "Basic needs", ["thirsty_water"], "أنا عطشان، عاوز ماء", "I'm thirsty, I want water", ["thirsty_water"], optional=()),
    T("hungry_food_sign", "Basic needs", ["hungry_food"], "أنا جعان، عاوز أكل", "I'm hungry, I want food", ["hungry_food"], optional=()),
    T("not_understand_sign", "Communication", ["not_understand"], "مش فاهم الكلام", "I don't understand", ["not_understand"], optional=()),
    T("can_help_sign", "Asking for help", ["can_help"], "ممكن تساعدني؟", "Can you help me?", ["can_help"], optional=()),
    T("thanks_sign", "Social", ["thanks"], "شكراً ليك", "Thank you", ["thanks"], optional=()),
    T("wait_please_sign", "Communication", ["wait_please"], "استنى من فضلك", "Wait, please", ["wait_please"], optional=()),
    T("go_home_sign", "Daily life", ["go_home"], "أنا عاوز أروح البيت", "I want to go home", ["go_home"], optional=()),
    T("where_bathroom_sign", "Questions", ["where_bathroom"], "فين الحمام؟", "Where is the bathroom?", ["where_bathroom"], optional=()),
    T("fine_worried_sign", "Daily life", ["fine_worried"], "أنا كويس، متقلقش", "I'm fine, don't worry", ["fine_worried"], optional=()),
    # Asking for help
    T("need_help",   "Asking for help", ["mehtag", "mosaada"], "أنا محتاج مساعدة",     "I need help",            ["mosaada", "mehtag"]),
    T("help_me",     "Asking for help", ["saadni"],            "ساعدني",               "Help me",                ["saadni"]),
    T("can_help",    "Asking for help", ["momken", "saadni"],  "ممكن تساعدني؟",        "Can you help me?",       ["saadni", "momken"]),
    # Health / medical
    T("tired",       "Health",   ["taaban"],                   "أنا تعبان",            "I feel sick / tired",    ["taaban"]),
    T("headache",    "Medical",  ["sodaa"],                    "عندي صداع",            "I have a headache",      ["sodaa"]),
    T("pain",        "Medical",  ["alam"],                     "عندي ألم",             "I have pain",            ["alam"]),
    T("need_doctor", "Medical",  ["mehtag", "doctor"],         "محتاج دكتور",          "I need a doctor",        ["doctor", "mehtag"]),
    T("want_doctor", "Medical",  ["awez", "doctor"],           "عاوز دكتور",           "I want a doctor",        ["doctor", "awez"]),
    T("go_hospital", "Emergency",["aroh", "mostashfa"],        "عاوز أروح المستشفى",   "I want to go to the hospital", ["mostashfa", "aroh"], optional=("ana", "awez")),
    # Basic needs
    T("thirsty_water","Basic needs", ["atshan", "maya"],       "أنا عطشان، عاوز ماء",  "I'm thirsty, I want water", ["atshan", "maya", "awez"], optional=("ana", "awez")),
    T("want_water",  "Basic needs",  ["awez", "maya"],         "عاوز ماء",             "I want water",           ["maya", "awez"]),
    T("thirsty",     "Basic needs",  ["atshan"],               "أنا عطشان",            "I'm thirsty",            ["atshan"]),
    T("hungry_food", "Basic needs",  ["gaan", "akl"],          "أنا جعان، عاوز أكل",   "I'm hungry, I want food", ["gaan", "akl", "awez"], optional=("ana", "awez")),
    T("want_food",   "Basic needs",  ["awez", "akl"],          "عاوز أكل",             "I want food",            ["akl", "awez"]),
    T("hungry",      "Basic needs",  ["gaan"],                 "أنا جعان",             "I'm hungry",             ["gaan"]),
    T("not_want",    "Basic needs",  ["mesh", "awez"],         "مش عاوز",              "I don't want",           ["awez", "mesh"]),
    # Communication
    T("not_understand","Communication", ["mesh", "fahem"],     "مش فاهم الكلام",       "I don't understand",     ["kalam", "fahem", "mesh"], optional=("ana", "kalam")),
    T("wait_please", "Communication", ["estanna"],             "استنى من فضلك",        "Wait, please",           ["estanna", "men_fadlak"], optional=("men_fadlak", "momken")),
    T("enough",      "Communication", ["kefaya"],              "كفاية",                "Enough",                 ["kefaya"]),
    # Social
    T("thanks",      "Social",  ["shukran"],                   "شكراً ليك",            "Thank you",              ["shukran"], optional=("enta",)),
    T("hello",       "Social",  ["ahlan"],                     "أهلاً",                "Hello",                  ["ahlan"]),
    T("sorry",       "Social",  ["asef"],                      "آسف",                  "Sorry",                  ["asef"]),
    T("bye",         "Social",  ["bye"],                       "مع السلامة",           "Goodbye",                ["bye"]),
    T("yes",         "Social",  ["naam"],                      "نعم",                  "Yes",                    ["naam"]),
    T("no",          "Social",  ["la"],                        "لا",                   "No",                     ["la"]),
    # Daily life
    T("go_home",     "Daily life", ["aroh", "beit"],           "أنا عاوز أروح البيت",  "I want to go home",      ["beit", "aroh"], optional=("ana", "awez")),
    T("fine_worried","Daily life", ["kowayes", "metaalak"],    "أنا كويس، متقلقش",     "I'm fine, don't worry",  ["kowayes", "metaalak", "la"], optional=("ana", "la", "mesh")),
    T("fine",        "Daily life", ["kowayes"],                "أنا كويس",             "I'm fine",               ["kowayes"]),
    T("ok",          "Daily life", ["tamam"],                  "تمام",                 "OK",                     ["tamam"]),
    # Questions (question word last in ESL)
    T("where_bathroom","Questions", ["fein", "hammam"],        "فين الحمام؟",          "Where is the bathroom?", ["hammam", "fein"]),
    T("where_doctor","Questions",   ["fein", "doctor"],        "فين الدكتور؟",         "Where is the doctor?",   ["doctor", "fein"]),
    T("where_hospital","Questions", ["fein", "mostashfa"],     "فين المستشفى؟",        "Where is the hospital?", ["mostashfa", "fein"]),
]


def load_vocab_csv(path):
    """Merge dataset/custom/words.csv (id, arabic, english) into VOCAB, so new signs show up."""
    if not path or not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gid = (r.get("id") or "").strip()
            if gid and gid not in VOCAB and gid != "no_sign":
                VOCAB[gid] = (r.get("arabic", gid), r.get("english", gid), "N")


@dataclass
class SentenceBuilder:
    repeat_sec: float = 2.0            # same sign again within this time is ignored
    max_signs: int = 8
    signs: list = field(default_factory=list)       # glosses as recognised, in order
    _last_add: tuple = (None, 0.0)
    confirmed_at: float = 0.0
    history: list = field(default_factory=list)     # confirmed sentences

    # ── editing ──────────────────────────────────────────────────────────────
    def add(self, label_or_gloss: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        gloss = LABEL_TO_GLOSS.get(label_or_gloss, label_or_gloss)
        if gloss is None:
            return False
        parts = COMPOUND.get(gloss, [gloss])
        if any(p not in VOCAB for p in parts):
            return False
        if self._last_add[0] == gloss and now - self._last_add[1] < self.repeat_sec:
            return False
        if self.signs and self.signs[-len(parts):] == parts and now - self._last_add[1] < self.repeat_sec * 2:
            return False
        self.signs.extend(parts)
        self.signs = self.signs[-self.max_signs:]
        self._last_add = (gloss, now)
        self.confirmed_at = 0.0
        return True

    def undo(self):
        if self.signs:
            self.signs.pop(); self._last_add = (None, 0.0)

    def delete(self, index: int):
        if 0 <= index < len(self.signs):
            del self.signs[index]; self._last_add = (None, 0.0)

    def clear(self):
        self.signs.clear(); self._last_add = (None, 0.0); self.confirmed_at = 0.0

    def confirm(self):
        """User confirmed: freeze the sentence, add to history, return texts to speak."""
        s = self.compose()
        if not self.signs:
            return None
        self.confirmed_at = time.time()
        self.history.append({"time": self.confirmed_at, "signs": list(self.signs), **s})
        return s

    # ── composing ────────────────────────────────────────────────────────────
    def compose(self, signs=None) -> dict:
        signs = self.signs if signs is None else signs
        present = set(signs)
        best, best_cover = None, -1
        for t in TEMPLATES:
            if t.signs <= present and present <= (t.signs | t.optional):
                cover = len(t.signs)
                if cover > best_cover:
                    best, best_cover = t, cover
        glosses_ar = [VOCAB[g][0] for g in signs]
        glosses_en = [VOCAB[g][1] for g in signs]
        if best:
            return {"ar": best.ar, "en": best.en, "template": best.id, "scenario": best.scenario,
                    "esl_order": [VOCAB[g][0] for g in best.esl_order if g in VOCAB],
                    "glosses_ar": glosses_ar, "glosses_en": glosses_en, "matched": True}
        # fallback: never say more than was signed
        return {"ar": " ".join(glosses_ar), "en": " ".join(glosses_en), "template": None,
                "scenario": None, "esl_order": [], "glosses_ar": glosses_ar,
                "glosses_en": glosses_en, "matched": False}

    def state(self) -> dict:
        s = self.compose()
        return {"signs": list(self.signs), "sentence_ar": s["ar"], "sentence_en": s["en"],
                "glosses_ar": s["glosses_ar"], "glosses_en": s["glosses_en"],
                "template": s["template"], "scenario": s["scenario"], "matched": s["matched"],
                "confirmed": bool(self.confirmed_at), "history": self.history[-10:]}


def scenario_table():
    """All templates as rows (for the dictionary screen / docs)."""
    return [{"id": t.id, "scenario": t.scenario, "signs": sorted(t.signs),
             "esl_order": list(t.esl_order), "ar": t.ar, "en": t.en} for t in TEMPLATES]
