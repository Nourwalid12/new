import os, csv, json
OUT = "asl/round2"; os.makedirs(OUT, exist_ok=True)

SIGNS = {  # gloss: (arabic, how-to EN, how-to AR) -- checked against WLASL dictionary clips (see asl/round2_references.json)
 "stop":    ("قف", "Flat hand chops down onto the other flat palm (palm up).", "كف مفرود ينزل بحرفه على كف اليد التانية (مفتوح لفوق)."),
 "enough":  ("كفاية", "Flat hand brushes forward over the top of your other fist, twice.", "كف مفرود يمسح لقدام فوق قبضة اليد التانية مرتين."),
 "ok":      ("تمام", "Spell the letters O then K with one hand.", "اعمل حرف O وبعده حرف K بإيد واحدة."),
 "hello":   ("أهلاً", "Flat hand at your forehead (like a salute) moves out and away.", "كف مفرود عند الجبهة زي التحية العسكرية ويتحرك لبره."),
 "no":      ("لا", "Index + middle finger snap shut onto the thumb (twice).", "السبابة والوسطى يقفلوا على الإبهام بسرعة (مرتين)."),
 "help":    ("مساعدة", "Thumbs-up fist sits on your other flat palm; lift both up together.", "قبضة والإبهام لفوق فوق كف اليد التانية، وارفعهم مع بعض لفوق."),
 "worry":   ("قلق", "Both flat hands circle in front of your forehead, one after the other.", "الكفين مفرودين يلفوا قدام الجبهة واحدة ورا التانية."),
 "medicine":("دواء", "Middle-finger tip in the centre of your other palm, rock it a few times.", "طرف الإصبع الأوسط في نص كف اليد التانية ويتهز كام مرة."),
 "sorry":   ("آسف", "Closed fist (thumb on the side) circles on your chest.", "قبضة مقفولة (الإبهام على الجنب) تلف دوائر على الصدر."),
 "hospital":("مستشفى", "Index + middle fingers together draw a small cross on your upper arm.", "السبابة والوسطى مع بعض يرسموا علامة + صغيرة على أعلى الدراع."),
 "where":   ("فين", "Index finger up, palm forward, shake it side to side.", "السبابة لفوق والكف لقدام، وهزها يمين وشمال."),
 "need":    ("محتاج", "Bent index finger (hook shape) moves down twice.", "السبابة معكوفة (زي الخطاف) وتنزل لتحت مرتين."),
 "hungry":  ("جعان", "C-shaped hand slides down the middle of your chest once.", "إيد على شكل حرف C تنزل على نص الصدر مرة واحدة."),
 "pain":    ("ألم", "Both index fingers point at each other and twist in opposite directions.", "السبابتين بيشاوروا على بعض ويلفوا عكس بعض."),
 "i":       ("أنا (I)", "LITTLE finger up (letter I), hand on your chest. NOT the index finger!", "الخنصر (الصباع الصغير) لفوق وإيدك على صدرك. مش السبابة!"),
 "me":      ("أنا (me)", "Index finger points to / touches the middle of your chest.", "السبابة تشاور على نص صدرك أو تلمسه."),
}
P1 = ["stop", "enough", "ok", "hello", "no", "help"]
P2 = ["worry", "medicine", "sorry", "hospital", "where", "need", "hungry", "pain", "i", "me"]

# existing VALID clips (portal DB 17 Nov, after excluding Nour's wrong "i" and side/too-close takes that must be redone)
HAVE = {"S02": {"enough": 20}, "S03": {"no": 26, "ok": 24}, "S04": {"help": 8}}
REDO = {("S02", "stop"): ("Re-record FROM THE FRONT (old takes were filmed from the side).", "سجّلي تاني وإنتي في وش الكاميرا (التسجيل القديم كان من الجنب)."),
        ("S03", "i"):    ("Redo with the LITTLE finger up, not the index finger.", "سجّلي تاني بالخنصر لفوق، مش السبابة."),
        ("S06", "hello"):("Redo standing about 1 metre from the camera (old takes were too close).", "سجّل تاني وإنت بعيد عن الكاميرا حوالي متر."),
        ("S06", "help"): ("Redo standing about 1 metre from the camera (old takes were too close).", "سجّل تاني وإنت بعيد عن الكاميرا حوالي متر."),
        ("S04", "help"): ("Only 12 more needed. Stand about 1 metre from the camera.", "محتاجين 12 بس كمان. اقفي بعيد عن الكاميرا حوالي متر.")}
PEOPLE = [("S01", "Yossef", "يوسف"), ("S02", "Malak", "ملك"), ("S03", "Nour", "نور"),
          ("S04", "Yakout", "ياقوت"), ("S05", "Badea", "Badea"), ("S06", "Nader", "نادر")]
TARGET = 20

def plan(sid):
    out = []
    for g in P1 + P2:
        have = HAVE.get(sid, {}).get(g, 0)
        n = max(0, TARGET - have) if g != "help" or sid != "S04" else 12
        out.append((g, n, have))
    return out

RULES_EN = ["Face the camera. Upper body + BOTH hands visible the whole time.",
            "Stand about 1 metre (an arm and a half) from the camera.",
            "Good light in front of you, not a window behind you.",
            "Start with hands down, do the sign ONCE, hands down again, then stop.",
            "Hands must never leave the picture.",
            "Watch the example video on the recording page before each new sign.",
            "Small natural variation is good (speed, position) – don't be a robot.",
            "Made a mistake? Just record another one and tell Yossef the bad take number."]
RULES_AR = ["بص للكاميرا. نص جسمك اللي فوق والإيدين الاتنين باينين طول الوقت.",
            "اقف بعيد عن الكاميرا حوالي متر.",
            "خلي النور قدامك، مش شباك وراك.",
            "ابدأ وإيديك تحت، اعمل الإشارة مرة واحدة، رجّع إيديك تحت، ووقف.",
            "الإيدين ماتخرجش برا الصورة أبداً.",
            "اتفرج على فيديو المثال في صفحة التسجيل قبل كل إشارة جديدة.",
            "اختلاف بسيط طبيعي كويس (السرعة، المكان) – مش لازم تبقى زي الروبوت.",
            "لو غلطت سجّل واحدة كمان وقول ليوسف رقم التسجيل الغلط."]

summary = []
css = "body{font-family:Segoe UI,Tahoma,sans-serif;max-width:820px;margin:20px auto;padding:0 12px;color:#222}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px 8px;vertical-align:top}th{background:#f2f2f2}.ar{direction:rtl;text-align:right}.p1{background:#fff4e5}.skip{color:#999}.note{color:#b00020;font-weight:600}h2{margin-top:28px}"
for sid, en, ar in PEOPLE:
    rows = plan(sid); total = sum(n for _, n, _ in rows)
    summary.append((sid, en, total, sum(n for g, n, _ in rows if g in P1), sum(n for g, n, _ in rows if g in P2)))
    # HTML
    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>Round 2 – {en}</title><style>{css}</style></head><body>",
         f"<h1>ASL recording – Round 2 – {en} ({sid})</h1><p class='ar'><b>تسجيل لغة الإشارة الأمريكية – الجولة التانية – {ar}</b></p>",
         f"<p><b>Total: {total} clips.</b> Do <b>Part A</b> first (most important), then Part B. Aim for {TARGET} good clips per sign.</p>",
         f"<p class='ar'><b>المجموع: {total} تسجيل.</b> ابدأ بالجزء A الأول (الأهم) وبعدين الجزء B.</p>"]
    for part, lst, title in [("A", P1, "Part A – most important / الجزء A – الأهم"), ("B", P2, "Part B / الجزء B")]:
        h.append(f"<h2>{title}</h2><table><tr><th>Sign</th><th>Clips</th><th>How (EN)</th><th class='ar'>إزاي</th></tr>")
        for g, n, have in rows:
            if g not in lst: continue
            a, hen, har = SIGNS[g]; note = REDO.get((sid, g))
            cls = "skip" if n == 0 else ("p1" if part == "A" else "")
            cnt = f"<b>{n}</b>" if n else f"0 – done ✔ (you have {have})"
            extra_en = f"<div class='note'>{note[0]}</div>" if note else ""
            extra_ar = f"<div class='note'>{note[1]}</div>" if note else ""
            h.append(f"<tr class='{cls}'><td><b>{g.upper()}</b><br>{a}</td><td>{cnt}</td><td>{hen}{extra_en}</td><td class='ar'>{har}{extra_ar}</td></tr>")
        h.append("</table>")
    h.append("<h2>Rules / القواعد</h2><table>" + "".join(f"<tr><td>{e}</td><td class='ar'>{r}</td></tr>" for e, r in zip(RULES_EN, RULES_AR)) + "</table>")
    h.append(f"<p>In the portal choose your name <b>{en} ({sid})</b> and the session <b>Round 2</b>.</p></body></html>")
    open(f"{OUT}/{sid}_{en}.html", "w", encoding="utf-8").write("\n".join(h))
    # WhatsApp text
    t = [f"*ASL Round 2 – {en}* ({total} clips)", f"*الجولة التانية – {ar}*", "",
         "*Part A (first / الأول):*"]
    for g, n, _ in rows:
        if g in P1:
            note = REDO.get((sid, g))
            t.append(f"• {g.upper()} ({SIGNS[g][0]}): {n if n else 'done ✔'}" + (f" ⚠️ {note[0]}" if note else ""))
    t.append("\n*Part B:*")
    for g, n, _ in rows:
        if g in P2:
            note = REDO.get((sid, g))
            t.append(f"• {g.upper()} ({SIGNS[g][0]}): {n if n else 'done ✔'}" + (f" ⚠️ {note[0]}" if note else ""))
    t += ["", "*Rules:*"] + [f"{i+1}. {r}" for i, r in enumerate(RULES_EN)] + ["", "*القواعد:*"] + [f"{i+1}. {r}" for i, r in enumerate(RULES_AR)]
    open(f"{OUT}/{sid}_{en}_whatsapp.txt", "w", encoding="utf-8").write("\n".join(t))

with open(f"{OUT}/round2_assignment.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["signer_id", "name", "sign", "priority", "clips_to_record", "valid_clips_already", "note"])
    for sid, en, _ in PEOPLE:
        for g, n, have in plan(sid):
            w.writerow([sid, en, g, "A" if g in P1 else "B", n, have, (REDO.get((sid, g)) or ("",))[0]])
for s in summary: print(*s, sep="\t")
print("TOTAL", sum(s[2] for s in summary))
