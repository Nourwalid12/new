/* ── State ── */
let currentLang     = "en";
let lastSpokenSign  = null;
let lastSpokenAt    = 0;
let voiceEnabled    = false;
let availableVoices = [];

/* ── DOM refs ── */
const signVal     = document.getElementById("signVal");
const signWrap    = document.getElementById("signWrap");
const badge       = document.getElementById("badge");
const meterFill   = document.getElementById("meterFill");
const meterLabel  = document.getElementById("meterLabel");
const camStatus   = document.getElementById("camStatus");
const liveDot     = document.getElementById("liveDot");
const feed        = document.getElementById("feed");
const voiceToggle = document.getElementById("voiceToggle");

/* ── Arabic translations for sign labels ── */
/* Keys must match the exact labels from the trained model (sign_model.pkl) */
const signArabic = {
  // Capitalized labels (current model)
  "Hello":     "مرحباً",
  "Bye":       "مع السلامة",
  "Thank You": "شكراً",
  "Yes":       "نعم",
  "No":        "لا",
  "Perfect":   "رائع",
  // Lowercase/underscore labels (collect_data.py style — kept for compatibility)
  "hello":       "مرحباً",
  "thank_you":   "شكراً",
  "yes":         "نعم",
  "no":          "لا",
  "please":      "من فضلك",
  "sorry":       "آسف",
  "good":        "جيد",
  "bad":         "سيئ",
  "help":        "مساعدة",
  "i_love_you":  "أحبك",
  "bye":         "مع السلامة",
  "perfect":     "رائع",
};

/* ── Number words (fallback mode, no model) ── */
const numberWords = {
  en: { 0:"zero",1:"one",2:"two",3:"three",4:"four",5:"five",6:"six",7:"seven",8:"eight",9:"nine",10:"ten" },
  ar: { 0:"صفر",1:"واحد",2:"اثنان",3:"ثلاثة",4:"أربعة",5:"خمسة",6:"ستة",7:"سبعة",8:"ثمانية",9:"تسعة",10:"عشرة" },
};

let serverNames = { ar: null, en: null };   // filled from /predict for word signs

function translateSign(sign) {
  if (currentLang === "ar" && serverNames.ar) return serverNames.ar;
  if (currentLang === "en" && serverNames.en) return serverNames.en;
  // Pure number → use number words
  if (/^\d+$/.test(sign)) {
    const n = Number(sign);
    return numberWords[currentLang][n] ?? sign;
  }
  if (currentLang === "ar" && signArabic[sign]) return signArabic[sign];
  return sign.replace(/_/g, " ");
}

/* ── UI Strings ── */
const i18n = {
  en: {
    dir: "ltr",
    voiceEnable:   "Enable Voice",
    voiceReady:    "Voice Ready",
    feedStatusLbl: "Feed status",
    connecting:    "Connecting...",
    liveTracking:  "Live and tracking",
    reconnect:     "Trying to reconnect...",
    videoUnavail:  "Video feed unavailable",
    camConnected:  "Camera connected",
    serverUnavail: "Server unavailable",
    predictionLbl: "Prediction",
    levelLbl:      "Confidence",
    sentenceLbl:   "Sentence",
    clearLbl:      "Clear",
    undoLbl:       "Undo",
    speakLbl:      "Speak",
    signsLbl:      "Recognized signs",
    tapRemove:     "click to remove",
    tipsLbl:       "Tips",
    noHand:        "No Hand",
    noModel:       "No Model",
    signDetected:  (s) => /^\d+$/.test(s) ? `Sign detected: ${s}` : `Sign detected: ${s.replace(/_/g, " ")}`,
    tips: [
      "Show your hand clearly inside the frame.",
      "Face your palm toward the camera.",
      "Use brighter light if the camera looks dim.",
    ],
    eyebrow:  "MediaPipe Hand Tracking",
    heroText: "Real-time sign language recognition — show a sign and the app speaks the word.",
  },
  ar: {
    dir: "rtl",
    voiceEnable:   "تفعيل الصوت",
    voiceReady:    "الصوت جاهز",
    feedStatusLbl: "حالة البث",
    connecting:    "جارٍ الاتصال...",
    liveTracking:  "مباشر ويتتبع",
    reconnect:     "محاولة إعادة الاتصال...",
    videoUnavail:  "البث المرئي غير متاح",
    camConnected:  "الكاميرا متصلة",
    serverUnavail: "الخادم غير متاح",
    predictionLbl: "التنبؤ",
    levelLbl:      "الثقة",
    sentenceLbl:   "الجملة",
    clearLbl:      "مسح",
    undoLbl:       "تراجع",
    speakLbl:      "انطق",
    signsLbl:      "الإشارات المتعرف عليها",
    tapRemove:     "اضغط للحذف",
    tipsLbl:       "نصائح",
    noHand:        "لا توجد يد",
    noModel:       "لا يوجد نموذج",
    signDetected:  (s) => /^\d+$/.test(s) ? `إشارة مكتشفة: ${s}` : `إشارة مكتشفة: ${signArabic[s] || s.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase())}`,
    tips: [
      "أظهر يدك بوضوح داخل الإطار.",
      "وجّه راحة يدك نحو الكاميرا.",
      "استخدم إضاءة أقوى إذا بدت الكاميرا خافتة.",
    ],
    eyebrow:  "تتبع اليد بـ MediaPipe",
    heroText: "التعرف على لغة الإشارة في الوقت الفعلي — أظهر إشارة وسيقول التطبيق الكلمة بصوت عالٍ.",
  },
};

/* ── Language switch ── */
function setLanguage(lang) {
  currentLang = lang;
  const t = i18n[lang];

  document.getElementById("htmlRoot").setAttribute("lang", lang);
  document.getElementById("htmlRoot").setAttribute("dir", t.dir);

  document.getElementById("btnEn").classList.toggle("active", lang === "en");
  document.getElementById("btnAr").classList.toggle("active", lang === "ar");

  document.getElementById("eyebrow").textContent        = t.eyebrow;
  document.getElementById("heroText").textContent       = t.heroText;
  document.getElementById("feedStatusLabel").textContent = t.feedStatusLbl;
  document.getElementById("predictionLabel").textContent = t.predictionLbl;
  document.getElementById("levelLabel").textContent     = t.levelLbl;
  document.getElementById("sentenceLabel").textContent  = t.sentenceLbl;
  document.getElementById("clearBtn").textContent       = t.clearLbl;
  document.getElementById("undoBtn").textContent        = t.undoLbl;
  document.getElementById("speakBtn").textContent       = t.speakLbl;
  document.getElementById("signsLabel").textContent     = t.signsLbl;
  document.getElementById("tipsLabel").textContent      = t.tipsLbl;

  const ul = document.getElementById("tipsList");
  ul.innerHTML = t.tips.map((tip) => `<li>${tip}</li>`).join("");

  updateVoiceButton();
  lastSpokenSign = null; // re-announce next detection in new language
}

/* ── Voice ── */
function updateVoiceButton() {
  const t = i18n[currentLang];
  voiceToggle.textContent = voiceEnabled ? t.voiceReady : t.voiceEnable;
  voiceToggle.classList.toggle("enabled", voiceEnabled);
}

function loadVoices() {
  if (!("speechSynthesis" in window)) return;
  availableVoices = window.speechSynthesis.getVoices();
}

function unlockVoice() {
  if (!("speechSynthesis" in window)) {
    voiceToggle.textContent = "Voice Unsupported";
    voiceToggle.disabled = true;
    return;
  }
  loadVoices();
  voiceEnabled = true;
  updateVoiceButton();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(""));
}

function pickVoice(lang) {
  if (lang === "ar") return availableVoices.find((v) => /ar/i.test(v.lang)) || null;
  return (
    availableVoices.find(
      (v) => /en/i.test(v.lang) && /female|zira|aria|samantha|google us/i.test(v.name)
    ) ||
    availableVoices.find((v) => /en/i.test(v.lang)) ||
    null
  );
}

function speakSign(sign) {
  if (!voiceEnabled || !("speechSynthesis" in window)) return;

  const now = Date.now();
  if (lastSpokenSign === sign && now - lastSpokenAt < 2000) return;

  window.speechSynthesis.cancel();

  const word      = translateSign(sign);
  const utterance = new SpeechSynthesisUtterance(word);
  utterance.lang  = currentLang === "ar" ? "ar-SA" : "en-US";
  const voice     = pickVoice(currentLang);
  if (voice) utterance.voice = voice;
  utterance.rate = 0.95; utterance.pitch = 1; utterance.volume = 1;

  window.speechSynthesis.speak(utterance);
  lastSpokenSign = sign;
  lastSpokenAt   = now;
}

/* ── Prediction rendering ── */
const SILENT = new Set(["No Hand", "No Model", "Frame Too Dark",
                         "لا توجد يد", "لا يوجد نموذج", "Server unavailable"]);

function setPrediction(sign, confidence) {
  const t          = i18n[currentLang];
  const isNoModel  = sign === "No Model";
  const isNoHand   = sign === "No Hand" || sign === "Frame Too Dark";
  const isDetected = !isNoModel && !isNoHand && sign !== "Server unavailable";

  if (isDetected) {
    const isNumber   = /^\d+$/.test(sign);
    const displayWord = translateSign(sign);
    // Numbers: show digit big + word below; words: show word directly
    signVal.textContent = isNumber ? `${sign}  ${displayWord}` : displayWord;
    signWrap.classList.add("active");
    badge.textContent = t.signDetected(serverNames.ar || serverNames.en ? displayWord : sign);
    badge.classList.add("active");
    meterFill.style.width = `${confidence}%`;
    meterLabel.textContent = `${confidence}%`;
  } else {
    const label = isNoModel ? t.noModel : t.noHand;
    signVal.textContent = "-";
    signWrap.classList.remove("active");
    badge.classList.remove("active");
    badge.textContent = label;
    meterFill.style.width = "0%";
    meterLabel.textContent = "-";
    lastSpokenSign = null;
  }
}

/* ── Sentence builder ── */
let builderState = { signs: [], glosses_ar: [], glosses_en: [], sentence_ar: "", sentence_en: "", scenario: null, matched: false };

function renderSentence(data) {
  const b = data.builder; if (!b) return;
  builderState = b;
  const t = i18n[currentLang];
  const chips = document.getElementById("signChips");
  chips.innerHTML = "";
  b.signs.forEach((g, i) => {
    const el = document.createElement("button");
    el.type = "button"; el.title = t.tapRemove;
    el.textContent = (currentLang === "ar" ? b.glosses_ar[i] : b.glosses_en[i]) || g;
    el.style.cssText = "padding:4px 10px;border-radius:999px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.08);color:inherit;cursor:pointer;font-size:.9rem";
    el.onclick = () => sentenceAction(`/sentence/delete/${i}`);
    chips.appendChild(el);
  });
  document.getElementById("sentenceAr").textContent = b.sentence_ar || "-";
  document.getElementById("sentenceEn").textContent = b.sentence_en || "-";
  document.getElementById("scenarioTag").textContent = b.scenario ? b.scenario : (b.signs.length ? (currentLang === "ar" ? "بدون قالب" : "no template") : "");
  document.getElementById("currentWordVal").textContent = data.word || "";
  document.getElementById("sentenceCard").style.outline = b.confirmed ? "2px solid rgba(0,255,160,.5)" : "none";
}

async function sentenceAction(url) {
  try {
    const r = await fetch(url, { method: "POST" });
    const b = await r.json();
    renderSentence({ builder: b, word: "" });
    return b;
  } catch (e) { return null; }
}

function speakText(text, lang) {
  if (!("speechSynthesis" in window)) return;
  if (!voiceEnabled) unlockVoice();
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "ar" ? "ar-EG" : "en-US";
  const v = pickVoice(lang);
  if (v) u.voice = v;
  u.rate = 0.95;
  window.speechSynthesis.speak(u);
}

document.getElementById("speakBtn").addEventListener("click", async () => {
  const b = await sentenceAction("/sentence/confirm");
  if (!b || !b.ok) return;
  speakText(currentLang === "ar" ? b.speak_ar : b.speak_en, currentLang);
});
document.getElementById("undoBtn").addEventListener("click",  () => sentenceAction("/sentence/undo"));
document.getElementById("clearBtn").addEventListener("click", () => sentenceAction("/sentence/clear"));

/* ── Polling ── */
async function pollPrediction() {
  const t = i18n[currentLang];
  try {
    const response = await fetch("/predict", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    serverNames = { ar: data.sign_ar || null, en: data.sign_en || null };
    setPrediction(data.sign ?? "No Hand", data.confidence ?? 0);
    renderSentence(data);
    liveDot.classList.add("ok");
    camStatus.textContent = t.liveTracking;
  } catch (err) {
    setPrediction("Server unavailable", 0);
    liveDot.classList.remove("ok");
    camStatus.textContent = t.reconnect;
  }
}

/* ── Init ── */
feed.addEventListener("load",  () => { camStatus.textContent = i18n[currentLang].camConnected; });
feed.addEventListener("error", () => {
  liveDot.classList.remove("ok");
  camStatus.textContent = i18n[currentLang].videoUnavail;
});

if ("speechSynthesis" in window) {
  loadVoices();
  window.speechSynthesis.onvoiceschanged = loadVoices;
}

voiceToggle.addEventListener("click", unlockVoice);
updateVoiceButton();
pollPrediction();
setInterval(pollPrediction, 400);
