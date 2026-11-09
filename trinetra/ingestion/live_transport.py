"""Private child-process pipes for one camera and an optional GUI viewer.

Only capture receives the secret URL (through stdin). Native capture logs go to
DEVNULL. Frames remain in memory; no listening socket, media file or URL log.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 3840 * 2160 * 3


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            raise EOFError("Private frame pipe closed")
        data.extend(part)
    return bytes(data)


def send_packet(stream, metadata, payload=b""):
    header = json.dumps(metadata).encode("utf-8")
    stream.write(struct.pack("!I", len(header)))
    stream.write(header)
    stream.write(payload)
    stream.flush()


def receive_packet(stream):
    size = struct.unpack("!I", read_exact(stream, 4))[0]
    if size > 4096:
        raise ValueError("Invalid frame header")
    meta = json.loads(read_exact(stream, size))
    if meta.get("kind") != "frame":
        return meta, None
    h, w = meta["height"], meta["width"]
    if type(h) is not int or type(w) is not int or h <= 0 or w <= 0 or h * w * 3 > MAX_BYTES:
        raise ValueError("Frame exceeds supported size")
    frame = np.frombuffer(read_exact(stream, h * w * 3), dtype=np.uint8).reshape(h, w, 3)
    return meta, frame


class LatestFrame:
    """One replaceable slot; count frames superseded before the consumer reads."""
    def __init__(self):
        self.condition = threading.Condition()
        self.item = None
        self.dropped = 0
        self.received = 0
        self.closed = False

    def put(self, item):
        with self.condition:
            if self.closed:
                return
            if self.item is not None:
                self.dropped += 1
            self.item = item
            self.received += 1
            self.condition.notify_all()

    def get(self, timeout=0.1):
        with self.condition:
            self.condition.wait_for(lambda: self.item is not None or self.closed, timeout)
            item, self.item = self.item, None
            return item

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


def child_environment():
    env = os.environ.copy()
    env.pop("RTSP_URL", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", OPENCV_LOG_LEVEL="SILENT",
               OPENCV_FFMPEG_LOGLEVEL="-8", OPENCV_FFMPEG_DEBUG="0")
    return env


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


class LiveCapture:
    def __init__(self, url, open_timeout_ms=20000, read_timeout_ms=5000,
                 first_frame_timeout_ms=15000, capture_retries=1, retry_delay_seconds=1.0):
        self.frames = LatestFrame()
        self.status = "starting"
        self.status_at = time.perf_counter()
        self.diagnostics = deque(maxlen=32)
        self.closing = False
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "scripts/live_io.py"), "capture"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=child_environment(), cwd=ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        config = {"url": url, "open_timeout_ms": open_timeout_ms,
                  "read_timeout_ms": read_timeout_ms, "first_frame_timeout_ms": first_frame_timeout_ms,
                  "capture_retries": capture_retries, "retry_delay_seconds": retry_delay_seconds}
        try:
            self.process.stdin.write(json.dumps(config).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except Exception:
            stop_process(self.process)
            raise RuntimeError("Capture startup failed") from None
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self):
        try:
            while True:
                meta, frame = receive_packet(self.process.stdout)
                if frame is None:
                    self.status = meta.get("status") if meta.get("status") in (
                        "opening", "opened", "streaming", "retry_wait", "cancelled", "first_frame_failed",
                        "open_timeout", "first_frame_timeout", "read_stall",
                        "read_failed", "open_failed", "frame_too_large", "capture_failed") else "capture_failed"
                    self.status_at = time.perf_counter()
                    safe = {"status": self.status}
                    for key in ("attempt", "elapsed_seconds", "open_seconds", "first_frame_seconds", "read_seconds"):
                        value = meta.get(key)
                        if type(value) in (int, float) and np.isfinite(value):
                            safe[key] = value
                    # Exception messages, URLs and arbitrary worker fields never enter reports.
                    if "error_type" in meta:
                        safe["error_type"] = meta["error_type"] if meta["error_type"] in (
                            "ConnectionError", "ImportError", "ModuleNotFoundError", "ValueError",
                            "RuntimeError", "OSError", "TimeoutError") else "Exception"
                    self.diagnostics.append(safe)
                else:
                    self.frames.put((meta, frame))
        except EOFError:
            if self.status in ("starting", "opening", "opened", "streaming", "retry_wait"):
                self.status = "cancelled" if self.closing else "worker_crashed"
        except Exception:
            self.status = "capture_protocol_failed"
        finally:
            self.frames.close()

    def close(self):
        # Ask the worker to release its capture between reads. A blocked backend
        # receives a bounded grace period, then OS process cleanup takes over.
        self.closing = True
        try:
            self.process.stdin.close()
            self.process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            stop_process(self.process)
        self.thread.join(timeout=1)
        self.process.stdout.close()
        self.frames.close()


class LivePreview:
    def __init__(self, python):
        self.frames = LatestFrame()
        self.process = subprocess.Popen(
            [str(python), "-B", str(ROOT / "scripts/live_io.py"), "preview"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=child_environment(), cwd=ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.thread = threading.Thread(target=self._send, daemon=True)
        self.thread.start()
        self.ready = threading.Event()
        def ready_reader():
            if self.process.stdout.readline().strip() == b"READY":
                self.ready.set()
        threading.Thread(target=ready_reader, daemon=True).start()

    def _send(self):
        try:
            while not self.frames.closed:
                item = self.frames.get()
                if item is not None:
                    frame = item
                    send_packet(self.process.stdin, {"kind": "frame", "height": frame.shape[0],
                                                    "width": frame.shape[1]}, frame.tobytes())
        except (OSError, ValueError):
            pass
        finally:
            self.frames.close()

    def show(self, frame):
        self.frames.put(frame.copy())

    def close(self):
        self.frames.close()
        self.thread.join(timeout=.5)
        if self.thread.is_alive():
            stop_process(self.process)
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            stop_process(self.process)
        self.thread.join(timeout=1)
        self.process.stdout.close()
