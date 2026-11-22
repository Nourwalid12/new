"""
portal.py — Remote ASL recording portal (Flask blueprint).

Mounted at /portal by app.py.  Nothing here touches the recognition models.

Admin   : /portal/admin            (password: dataset/asl_remote/admin_secret.txt, created on first run)
Friends : /portal/r/<session_code> (link the admin shares)

Storage (kept separate from Egyptian data):
    dataset/asl_remote/portal.db                      sessions, signers, recordings (SQLite)
    dataset/asl_remote/videos/<session>/<signer>/<label>/<uuid>.webm|mp4   ORIGINAL uploads, never modified
    dataset/asl_remote/admin_secret.txt               admin password
"""
import csv, json, os, re, secrets, sqlite3, time, uuid
from datetime import datetime
from functools import wraps

from flask import (Blueprint, abort, jsonify, redirect, render_template, request,
                   send_from_directory, session as flask_session, url_for)

ROOT        = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "asl_remote")
VIDEO_DIR   = os.path.join(ROOT, "videos")
DB_PATH     = os.path.join(ROOT, "portal.db")
SECRET_PATH = os.path.join(ROOT, "admin_secret.txt")
VOCAB_CSV   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asl", "asl_vocab.csv")

MAX_BYTES     = 15 * 1024 * 1024      # per clip
MIN_BYTES     = 20 * 1024
MIN_DUR, MAX_DUR = 0.6, 6.0           # seconds, reported by the browser
TARGET_PER_SIGN  = 25
SIGNER_RE  = re.compile(r"^[A-Za-z0-9_\-]{2,24}$")
LABEL_RE   = re.compile(r"^[a-z0-9 _'\-]{1,40}$")

portal_bp = Blueprint("portal", __name__, url_prefix="/portal",
                      template_folder="templates", static_folder="static")


# ── storage ──────────────────────────────────────────────────────────────────
def _db():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript("""
    CREATE TABLE IF NOT EXISTS sessions(
        code TEXT PRIMARY KEY, name TEXT, created TEXT, signs TEXT, target INTEGER, active INTEGER DEFAULT 1);
    CREATE TABLE IF NOT EXISTS recordings(
        id TEXT PRIMARY KEY, session_code TEXT, signer TEXT, label TEXT, filename TEXT,
        bytes INTEGER, duration REAL, width INTEGER, height INTEGER, mime TEXT,
        user_agent TEXT, client_ts TEXT, server_ts TEXT, ip TEXT, lang TEXT DEFAULT 'asl', notes TEXT DEFAULT '');
    CREATE INDEX IF NOT EXISTS ix_rec ON recordings(session_code, signer, label);
    """)
    return con


def admin_password():
    if not os.path.exists(SECRET_PATH):
        os.makedirs(ROOT, exist_ok=True)
        with open(SECRET_PATH, "w") as f:
            f.write(secrets.token_urlsafe(9))
    return open(SECRET_PATH).read().strip()


LETTERS_CSV = os.path.join(os.path.dirname(VOCAB_CSV), "asl_letters.csv")   # ASL alphabet (round 4); kept separate from the words


def load_vocab():
    rows = []
    for path in (VOCAB_CSV, LETTERS_CSV):
      if os.path.exists(path):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("gloss"):
                    rows.append({"gloss": r["gloss"].strip(), "arabic": r.get("arabic", ""),
                                 "english": r.get("english", ""), "scenario": r.get("scenario", ""),
                                 "reference_url": r.get("reference_url", "") or
                                     "https://www.youtube.com/results?search_query=ASL+sign+" + r["gloss"].strip().replace(" ", "+")})
    return rows


def admin_required(fn):
    @wraps(fn)
    def w(*a, **k):
        if not flask_session.get("portal_admin"):
            return redirect(url_for("portal.admin_login", next=request.path))
        return fn(*a, **k)
    return w


def _session_or_404(code):
    with _db() as con:
        s = con.execute("SELECT * FROM sessions WHERE code=? AND active=1", (code,)).fetchone()
    if not s:
        abort(404)
    return s


def signer_names():
    p = os.path.join(ROOT, "signers.csv")
    names = {}
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("signer_id"):
                    names[r["signer_id"].strip().upper()] = r.get("name", "")
    return names


def _counts(con, code):
    rows = con.execute("SELECT signer, label, COUNT(*) n FROM recordings WHERE session_code=? "
                       "GROUP BY signer, label", (code,)).fetchall()
    per_sign, per_signer, matrix = {}, {}, {}
    for r in rows:
        per_sign[r["label"]] = per_sign.get(r["label"], 0) + r["n"]
        per_signer[r["signer"]] = per_signer.get(r["signer"], 0) + r["n"]
        matrix.setdefault(r["signer"], {})[r["label"]] = r["n"]
    return per_sign, per_signer, matrix


# ── admin ────────────────────────────────────────────────────────────────────
@portal_bp.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    err = ""
    if request.method == "POST":
        if secrets.compare_digest(request.form.get("password", ""), admin_password()):
            flask_session["portal_admin"] = True
            return redirect(request.args.get("next") or url_for("portal.admin"))
        err = "Wrong password"
        time.sleep(1)
    return render_template("portal_login.html", err=err)


@portal_bp.route("/admin/logout")
def admin_logout():
    flask_session.pop("portal_admin", None)
    return redirect(url_for("portal.admin_login"))


@portal_bp.route("/admin", methods=["GET", "POST"])
@admin_required
def admin():
    vocab = load_vocab()
    with _db() as con:
        if request.method == "POST":
            signs = [s for s in request.form.getlist("signs") if LABEL_RE.match(s)]
            if signs:
                code = secrets.token_urlsafe(6).replace("-", "x").replace("_", "y")
                con.execute("INSERT INTO sessions(code,name,created,signs,target) VALUES(?,?,?,?,?)",
                            (code, request.form.get("name", "")[:60] or "session",
                             datetime.now().isoformat(timespec="seconds"), json.dumps(signs),
                             int(request.form.get("target") or TARGET_PER_SIGN)))
            return redirect(url_for("portal.admin"))
        sessions = con.execute("SELECT * FROM sessions ORDER BY created DESC").fetchall()
        summary = []
        for s in sessions:
            per_sign, per_signer, _ = _counts(con, s["code"])
            summary.append({"s": s, "signs": json.loads(s["signs"]), "total": sum(per_sign.values()),
                            "signers": len(per_signer)})
    return render_template("portal_admin.html", vocab=vocab, sessions=summary,
                           base=request.url_root.rstrip("/"))


@portal_bp.route("/admin/session/<code>")
@admin_required
def admin_session(code):
    s = _session_or_404(code)
    signs = json.loads(s["signs"])
    with _db() as con:
        per_sign, per_signer, matrix = _counts(con, code)
        recent = con.execute("SELECT * FROM recordings WHERE session_code=? ORDER BY server_ts DESC LIMIT 50",
                             (code,)).fetchall()
    return render_template("portal_session.html", s=s, signs=signs, per_sign=per_sign,
                           per_signer=per_signer, matrix=matrix, recent=recent, names=signer_names(),
                           link=request.url_root.rstrip("/") + url_for("portal.record", code=code))


@portal_bp.route("/admin/session/<code>/toggle", methods=["POST"])
@admin_required
def admin_toggle(code):
    with _db() as con:
        con.execute("UPDATE sessions SET active = 1 - active WHERE code=?", (code,))
    return redirect(url_for("portal.admin"))


@portal_bp.route("/admin/session/<code>/export.csv")
@admin_required
def admin_export(code):
    with _db() as con:
        rows = con.execute("SELECT * FROM recordings WHERE session_code=? ORDER BY server_ts", (code,)).fetchall()
    out = ",".join(rows[0].keys()) + "\n" if rows else ""
    for r in rows:
        out += ",".join('"%s"' % str(v).replace('"', "'") for v in r) + "\n"
    return out, 200, {"Content-Type": "text/csv; charset=utf-8",
                      "Content-Disposition": f"attachment; filename=recordings_{code}.csv"}


@portal_bp.route("/admin/video/<rec_id>")
@admin_required
def admin_video(rec_id):
    with _db() as con:
        r = con.execute("SELECT * FROM recordings WHERE id=?", (rec_id,)).fetchone()
    if not r:
        abort(404)
    return send_from_directory(VIDEO_DIR, r["filename"], as_attachment=False)


# ── friends ──────────────────────────────────────────────────────────────────
@portal_bp.route("/r/<code>")
def record(code):
    s = _session_or_404(code)
    signs = json.loads(s["signs"])
    vocab = {v["gloss"]: v for v in load_vocab()}
    items = [vocab.get(g, {"gloss": g, "arabic": "", "english": g, "reference_url": ""}) for g in signs]
    return render_template("portal_record.html", code=code, session_name=s["name"],
                           signs=items, target=s["target"])


@portal_bp.route("/api/<code>/progress")
def progress(code):
    _session_or_404(code)
    signer = request.args.get("signer", "")
    if not SIGNER_RE.match(signer):
        return jsonify({"error": "bad signer id"}), 400
    with _db() as con:
        rows = con.execute("SELECT label, COUNT(*) n FROM recordings WHERE session_code=? AND signer=? GROUP BY label",
                           (code, signer)).fetchall()
    return jsonify({r["label"]: r["n"] for r in rows})


def _sniff(head: bytes):
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "mp4"
    return None


@portal_bp.route("/api/<code>/upload", methods=["POST"])
def upload(code):
    s = _session_or_404(code)
    signs = set(json.loads(s["signs"]))
    signer = request.form.get("signer", "")
    label  = request.form.get("label", "")
    if not SIGNER_RE.match(signer):
        return jsonify({"ok": False, "error": "invalid signer id"}), 400
    if label not in signs:
        return jsonify({"ok": False, "error": "sign not in this session"}), 400
    f = request.files.get("video")
    if not f:
        return jsonify({"ok": False, "error": "no file"}), 400
    data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return jsonify({"ok": False, "error": "file too large (max 15 MB)"}), 413
    if len(data) < MIN_BYTES:
        return jsonify({"ok": False, "error": "file too small / empty recording"}), 400
    kind = _sniff(data[:16])
    if not kind:
        return jsonify({"ok": False, "error": "not a WebM/MP4 video"}), 415
    try:
        duration = float(request.form.get("duration", "0"))
        width, height = int(request.form.get("width", 0)), int(request.form.get("height", 0))
    except ValueError:
        return jsonify({"ok": False, "error": "bad metadata"}), 400
    if not (MIN_DUR <= duration <= MAX_DUR):
        return jsonify({"ok": False, "error": f"duration {duration:.1f}s outside {MIN_DUR}-{MAX_DUR}s"}), 400

    rec_id = uuid.uuid4().hex
    safe_label = label.replace(" ", "_")
    rel = os.path.join(code, signer, safe_label, f"{signer}_{safe_label}_{rec_id[:8]}.{kind}")
    path = os.path.join(VIDEO_DIR, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        out.write(data)
    with _db() as con:
        con.execute("INSERT INTO recordings VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (rec_id, code, signer, label, rel.replace(os.sep, "/"), len(data), duration, width, height,
                     f"video/{kind}", request.headers.get("User-Agent", "")[:200],
                     request.form.get("client_ts", ""), datetime.now().isoformat(timespec="seconds"),
                     request.remote_addr or "", "asl", ""))
        n = con.execute("SELECT COUNT(*) FROM recordings WHERE session_code=? AND signer=? AND label=?",
                        (code, signer, label)).fetchone()[0]
    return jsonify({"ok": True, "id": rec_id, "count": n})
