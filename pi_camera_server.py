"""
Raspberry Pi camera MJPEG server for the ASL project.

Run on the Raspberry Pi:
    python3 pi_camera_server.py --token YOUR_TOKEN

Then run this project on the Windows laptop:
    python asl\\server\\asl_server.py --stream "http://192.168.1.21:8000/stream.mjpg?token=malak123"

Install once on Raspberry Pi OS:
    sudo apt update
    sudo apt install python3-opencv
    sudo apt install python3-picamera2
"""
import argparse
import cv2
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs


def new_jpeg_generator(width, height, fps):
    try:
        from picamera2 import Picamera2
    except ImportError as error:
        raise RuntimeError(
            "picamera2 is not installed. Install it with: sudo apt install python3-picamera2"
        ) from error

    camera = Picamera2()
    config = camera.create_video_configuration(
        main={"size": (width, height), "format": "RGB888"},
        controls={"FrameRate": fps},
    )
    camera.configure(config)
    camera.start()
    try:
        while True:
            frame = camera.capture_array()
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield encoded.tobytes()
            time.sleep(1.0 / fps)
    finally:
        camera.stop()


class CameraState:
    def __init__(self, width, height, fps):
        self.frame = None
        self.error = ""
        self.lock = threading.Lock()
        self.started = threading.Event()
        thread = threading.Thread(
            target=self.capture_loop,
            args=(width, height, fps),
            daemon=True,
            name="pi-camera",
        )
        thread.start()
        self.started.wait(timeout=15)
        with self.lock:
            if self.error:
                raise RuntimeError(f"Could not start the Raspberry Pi camera: {self.error}")
            if self.frame is None:
                raise TimeoutError("Timed out waiting for the Raspberry Pi camera to produce a frame")

    def capture_loop(self, width, height, fps):
        try:
            for jpeg in new_jpeg_generator(width, height, fps):
                with self.lock:
                    self.frame = jpeg
                self.started.set()
        except Exception as error:
            with self.lock:
                self.error = str(error)
            self.started.set()


class Handler(BaseHTTPRequestHandler):
    server_version = "ASLPiCamera/1.0"

    def authorized(self):
        token = getattr(self.server, "token", "")
        if not token:
            return True
        query = self.path.partition("?")[2]
        supplied = parse_qs(query, keep_blank_values=True).get("token", [""])[0]
        return secrets.compare_digest(supplied, token)

    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/health":
            with self.server.camera.lock:
                frame_available = self.server.camera.frame is not None
            body = b'{"status":"ok"}' if frame_available else b'{"status":"starting"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path != "/stream.mjpg":
            self.send_error(404)
            return
        if not self.authorized():
            self.send_error(401)
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            last = None
            while True:
                with self.server.camera.lock:
                    jpeg = self.server.camera.frame
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" +
                        jpeg + b"\r\n"
                    )
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--token", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    camera = CameraState(args.width, args.height, args.fps)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.camera = camera
    server.token = args.token
    print(f"ASL camera server running on port {args.port}")
    print("MJPEG stream ready; use the configured token in the laptop's stream URL.")
    server.serve_forever()
