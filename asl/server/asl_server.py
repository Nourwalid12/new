"""
asl_server.py - ASL words + letters as a small web service, for the SignBridge app (or any app).

    python asl\\server\\asl_server.py           -> only this laptop       http://127.0.0.1:5002
    python asl\\server\\asl_server.py --lan     -> phones on the same Wi-Fi can reach it too
    python asl\\server\\asl_server.py --stream "http://<pi-ip>:8000/stream.mjpg?token=<token>"
                                                 -> use the Raspberry Pi camera on the main test page

Open http://127.0.0.1:5002 for the built-in test page (camera -> MediaPipe in the browser -> points -> server).

API (JSON):
  GET  /api/info                       words, letters, models, threshold
  POST /api/frame   {session, mode: "words"|"letters", t: seconds, mirrored: true,
                     hands: [{label: "Left"|"Right", points: [[x,y,z] x 21]}]}
  POST /api/words/start  {session}     button: start a sign now
  POST /api/words/end    {session}     button: answer now
  POST /api/letters/finish {session}   finish the spelled word now
  POST /api/letters/backspace {session}
  POST /api/reset   {session}
MediaPipe can run in the browser or on this local server. Frames and points are not sent to third-party services or saved.
"""
import argparse, os, sys, time
from flask import Flask, Response, jsonify, redirect, request, send_from_directory, url_for

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import asl_engine as E   # noqa: E402

app = Flask(__name__)
ENGINE = None
STREAM = None      # PiStream, only when started with --stream


@app.after_request
def cors(resp):                      # the SignBridge app runs on another port (Expo), so allow it to call us
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def body():
    return request.get_json(silent=True) or {}


def now(b):
    return float(b.get("t", time.time()))


@app.route("/api/<path:_any>", methods=["OPTIONS"])
def preflight(_any):
    return ("", 204)


PROJECT = os.path.dirname(os.path.dirname(HERE))
REF_DIR = os.path.join(PROJECT, "static", "asl_ref")      # example videos (words) + pictures (letters)


def guide():
    """How-to examples: one video per word, one picture + short tip per letter."""
    import csv
    words = [{**w, "video": f"/ref/{w['sign']}.mp4"} for w in ENGINE.info()["words"]
             if os.path.exists(os.path.join(REF_DIR, f"{w['sign']}.mp4"))]
    letters = []
    path = os.path.join(PROJECT, "asl", "asl_letters.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            L = r["gloss"].replace("letter_", "").upper()
            letters.append({"letter": L, "image": f"/ref/letters/letter_{L.lower()}.jpg", "how": r.get("how", "")})
    return {"word_videos": words, "letter_pictures": letters}


@app.get("/api/info")
def info():
    return jsonify({**ENGINE.info(), **guide(), "pi_camera": STREAM is not None})


@app.get("/ref/<path:name>")
def ref(name):
    return send_from_directory(REF_DIR, name)


@app.get("/health")
def health():
    return jsonify(status="ok", **ENGINE.info())


@app.post("/api/frame")
def frame():
    b = body()
    try:
        out = ENGINE.frame(b.get("session", "default"), b.get("mode", "words"), now(b), b.get("hands", []),
                           mirrored=bool(b.get("mirrored", True)), swap=bool(b.get("swap", False)), expect=b.get("expect"))
        return jsonify(out)
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/frame_image")
def frame_image():
    """Same as /api/frame, but the client sends the mirrored camera PICTURE (JPEG) and the server finds the hands
    with the same MediaPipe as the training. Form fields: image, session, mode, t, expect."""
    f = request.files.get("image")
    if f is None:
        return jsonify(error="no picture"), 400
    m = request.form
    try:
        return jsonify(ENGINE.frame_image(m.get("session", "default"), m.get("mode", "words"),
                                          float(m.get("t", time.time())), f.read(), expect=m.get("expect")))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/words/start")
def words_start():
    b = body(); s = ENGINE.session(b.get("session", "default"), "words")
    with s.lock:
        return jsonify(s.start_now(now(b)))


@app.post("/api/words/end")
def words_end():
    b = body(); s = ENGINE.session(b.get("session", "default"), "words")
    with s.lock:
        return jsonify(s.end_now(now(b)))


@app.post("/api/letters/finish")
def letters_finish():
    b = body(); s = ENGINE.session(b.get("session", "default"), "letters")
    with s.lock:
        return jsonify(s.finish_now())


@app.post("/api/letters/backspace")
def letters_backspace():
    b = body(); s = ENGINE.session(b.get("session", "default"), "letters")
    with s.lock:
        return jsonify(s.backspace())


@app.post("/api/reset")
def reset():
    b = body()
    for mode in ("words", "letters"):
        s = ENGINE.session(b.get("session", "default"), mode)
        with s.lock:
            s.reset()
    return jsonify(ok=True)


# ── Raspberry Pi camera (--stream) ──────────────────────────────────────────────────────────
@app.get("/pi")
def pi_page():
    if STREAM is None:
        return 'Start the server with --stream "http://<pi-ip>:8000/stream.mjpg?token=<token>" to use the Raspberry Pi camera.', 404
    return redirect(url_for("page"))


@app.get("/pi/video.mjpg")
def pi_video():
    """Proxy the Pi's raw frames to the existing MediaPipe test page."""
    if STREAM is None:
        return "not started with --stream", 404

    def generate():
        last_seq = -1
        while True:
            seq, jpeg = STREAM.frame()
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream_status")
def stream_status():
    if STREAM is None:
        return jsonify(error="not started with --stream"), 404
    return jsonify(STREAM.status())


@app.get("/")
def page():
    return send_from_directory(HERE, "asl_test_page.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--lan", action="store_true", help="let phones on the same Wi-Fi connect (not the internet)")
    ap.add_argument("--save-debug", action="store_true", help="save the hand points of each word sign in asl/server/_debug (for checking problems)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the test page automatically")
    ap.add_argument("--stream", metavar="URL", help='use the Raspberry Pi camera, e.g. "http://192.168.1.21:8000/stream.mjpg?token=..."')
    a = ap.parse_args()
    print("Loading the ASL models ...")
    ENGINE = E.Engine(debug_dir=os.path.join(HERE, "_debug") if a.save_debug else None)
    if a.save_debug:
        print("Saving the hand points of each sign in asl/server/_debug (points only, no video)")
    i = ENGINE.info()
    print(f"words  : {i['word_model']} ({len(i['words'])} words)")
    print(f"letters: {i['letter_model']} ({len(i['letters'])} letters)")
    if a.stream:
        from pi_stream import PiStream
        STREAM = PiStream(a.stream)
        STREAM.start()
        print("Raspberry Pi camera enabled in the MediaPipe test page")
    print(f"Open http://127.0.0.1:{a.port}   (close this window to stop)")
    if not a.no_browser:                     # open the page only now, when the models are loaded
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    app.run(host="0.0.0.0" if a.lan else "127.0.0.1", port=a.port, debug=False, threaded=True)
