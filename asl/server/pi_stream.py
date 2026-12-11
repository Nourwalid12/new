"""Read the newest JPEG from a Raspberry Pi MJPEG stream for the browser test page."""
import threading
import time
import urllib.request
from urllib.parse import urlsplit
from collections import deque


def _safe_stream_error(error):
    text = str(error) or error.__class__.__name__
    parts = urlsplit(text)
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}"
    return text


class PiStream:
    def __init__(self, url):
        self.url = url
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._raw = None              # newest JPEG from the Pi (not mirrored)
        self._raw_seq = 0
        self._raw_time = 0.0
        self._recv = deque(maxlen=200)
        self.connected = False
        self.error = ""

    def start(self):
        threading.Thread(target=self._read_loop, daemon=True, name="pi-reader").start()

    def stop(self):
        self._stop.set()

    def _read_loop(self):
        while not self._stop.is_set():
            try:
                request = urllib.request.Request(self.url, headers={"User-Agent": "asl-server"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    with self._lock:
                        self.connected, self.error = True, ""
                    buf = bytearray()
                    while not self._stop.is_set():
                        chunk = response.read1(8192)
                        if not chunk:
                            raise ConnectionError("the Raspberry Pi closed the stream")
                        buf += chunk
                        while True:
                            start = buf.find(b"\xff\xd8")           # JPEG start
                            if start < 0:
                                del buf[:-1]
                                break
                            end = buf.find(b"\xff\xd9", start + 2)  # JPEG end
                            if end < 0:
                                del buf[:start]
                                break
                            jpeg = bytes(buf[start:end + 2])
                            del buf[:end + 2]
                            now = time.monotonic()
                            with self._lock:
                                self._raw, self._raw_time = jpeg, now
                                self._raw_seq += 1
                                self._recv.append(now)
            except Exception as error:  # noqa: BLE001 - keep trying; show the reason on the page
                with self._lock:
                    self.connected = False
                    self.error = _safe_stream_error(error)
                time.sleep(2)

    def frame(self):
        with self._lock:
            return self._raw_seq, self._raw

    def status(self):
        now = time.monotonic()
        with self._lock:
            camera = sum(1 for t in self._recv if now - t <= 2) / 2
            return {
                "connected": self.connected,
                "error": self.error,
                "camera_fps": round(camera, 1),
                "picture_age_ms": round((now - self._raw_time) * 1000) if self._raw_time else None,
            }
