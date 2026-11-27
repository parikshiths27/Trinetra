"""Bridge one supervised live session to a bounded, in-memory browser view."""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

from trinetra.dashboard.fences import FenceLibrary, source_key

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def source_url(value):
    try:
        url = value.strip()
        parts = urlsplit(url)
        if (len(url) <= 2048 and parts.scheme in ("rtsp", "rtsps") and parts.hostname
                and parts.port != 0 and not any(c.isspace() or ord(c) < 32 for c in url)):
            return url
    except (AttributeError, ValueError):
        pass
    raise ValueError("Enter a valid rtsp:// or rtsps:// camera address.")


def identity(observation):
    if not observation:
        return None
    if observation.get("status") == "possible_match":
        return {"status": "possible_match", "label": observation["label"]}
    return {"status": "rejected", "label": "Unknown"}


def event_view(kind, event):
    item = {"kind": kind, "type": event["event_type"], "at": event.get("timestamp") or now(),
            "track": event.get("track_id")}
    for key in ("fence_id", "fence_name"):
        if key in event:
            item[key] = event[key]
    if kind in ("crossing", "intrusion", "status", "risk"):
        for key in ("timestamp", "observed_at", "time_base", "frame_number", "video_time_sec", "reference_point",
                    "object_class", "confidence", "confirmation", "uncertainty_reasons", "reason", "quality"):
            if key in event:
                item[key] = event[key]
    if kind == "face":
        item.update(identity(event))
    if kind == "risk":
        item.update(event_id=event.get("event_id"), score=event.get("score"), level=event.get("level"), reasons=event.get("reasons", []),
                    evidence=event.get("evidence", []), policy=event.get("policy"), alert=event.get("alert"))
    return item


def run_worker(config, channel):
    import cv2
    from trinetra.engine.live_runtime import run_session
    lock = threading.Lock()
    previous_detections = 0

    def send(message, data=b""):
        with lock:
            channel.write(json.dumps(message).encode() + b"\n")
            channel.write(data)
            channel.flush()

    def frame(image, engine, dropped):
        nonlocal previous_detections
        detected = engine.detector_observations - previous_detections
        previous_detections = engine.detector_observations
        start = time.perf_counter()
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        engine.metrics["jpeg_encode_ms"].add((time.perf_counter() - start) * 1000)
        security = engine.security
        tracks = [{"id": t["track_id"], "class": t["class_name"], "confidence": t["confidence"],
                   "face": identity(security.face_cache.get(t["track_id"])) if security else None}
                  for t in engine.current_tracks]
        risk = bool(security and getattr(security, "risk", None))
        if risk:
            for track in tracks:
                result = security.risk_cache.get(track["id"])
                if result:
                    track["risk"] = result.to_dict()
        start = time.perf_counter()
        send({"riskAvailable": risk, "fenceRevision": getattr(engine, "fence_revision", 0),
              "fenceSuspended": getattr(engine, "fence_suspended", False),
              "mode": "line" if getattr(engine, "line", None) else "polygon" if getattr(engine, "zone", None) else "detection-only",
              "size": jpeg.nbytes, "frame": engine.frames, "at": now(), "tracks": tracks, "detected": detected,
              "resolution": [image.shape[1], image.shape[0]], "dropped": dropped,
              "intrusions": engine.logger.total_events, "faces": bool(security and security.faces
              and not security.faces.gallery_unavailable)}, jpeg.tobytes())
        engine.metrics["dashboard_pipe_ms"].add((time.perf_counter() - start) * 1000)

    # Capture the applied fence revision at emission, before the next frame packet.
    fence_revision = 0
    epoch = 0

    def on_event(kind, event):
        nonlocal epoch
        if event["event_type"] == "TRACKING_RESET":
            epoch = event["epoch"]
        item = event_view(kind, event)
        if kind in ("crossing", "intrusion", "risk", "status"):
            item.update(fence_revision=fence_revision, epoch=epoch)
        send({"event": item})

    callbacks = dict(on_frame=frame, on_event=on_event)
    if "fence_db" not in config:
        return run_session(config, **callbacks)
    with closing(sqlite3.connect(config["fence_db"])) as db:
        session_id = Path(config["output_dir"]).name
        def refresh(engine):
            nonlocal fence_revision
            row = db.execute("SELECT revision, fence FROM selections WHERE session=?", (session_id,)).fetchone()
            if row and row[0] != engine.fence_revision:
                engine.apply_fence(row[0], json.loads(row[1]))
                fence_revision = engine.fence_revision
        return run_session(config, before_frame=refresh, **callbacks)


class Session:
    def __init__(self, config):
        self.config = config
        self.output_root = ROOT / "outputs/dashboard"
        self.changed = threading.Condition()
        self.state = "Disconnected"
        self.message = "Connect a camera to start monitoring."
        self.worker = None
        self.directory = None
        self.stopping = False
        self.requested_faces = False
        self.latest = {}
        self.jpeg = None
        self.http_writes = 0
        self.http_write_ms = 0.0
        self.last_received = 0
        self.events = deque(maxlen=80)
        self.event_count = 0
        self.activity = deque(maxlen=24)
        self.library = None
        self.environment_url = os.environ.get("RTSP_URL", "")

    def transition(self, state, message):
        self.state, self.message = state, message
        self.activity.appendleft({"at": now(), "type": state, "detail": message})
        self.changed.notify_all()

    def connect(self, body):
        if not isinstance(body, dict) or set(body) - {"source", "faceConsent"}:
            raise ValueError("Invalid connection settings.")
        requested = body.get("faceConsent", False)
        if type(requested) is not bool or not isinstance(body.get("source", ""), str):
            raise ValueError("Invalid connection settings.")
        url = source_url(body.get("source") or self.environment_url)
        with self.changed:
            if self.worker is not None:
                raise RuntimeError("A camera session is already running.")
            if not (ROOT / "models/detection/yolo11n.pt").is_file():
                raise ValueError("Local object detector checkpoint is missing.")
            directory = self.output_root / uuid.uuid4().hex
            directory.mkdir(parents=True)
            config = dict(self.config, url=url, output_dir=str(directory), faces=requested, face_consent=requested)
            library = FenceLibrary(self.output_root / "fences.sqlite3", source_key(url, self.config.get("camera_id")), directory.name)
            library.initialize()
            config["fence_db"] = str(library.path)
            env = os.environ.copy()
            env.pop("RTSP_URL", None)
            env.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(ROOT / "outputs"))
            process = subprocess.Popen([sys.executable, "-B", str(ROOT / "scripts/run_dashboard.py"), "--worker"],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                start_new_session=os.name != "nt", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            self.library = library
            self.worker, self.directory, self.stopping = process, directory, False
            self.requested_faces, self.latest, self.jpeg = requested, {}, None
            self.http_writes = 0
            self.http_write_ms = 0.0
            self.events.clear()
            self.event_count = 0
            self.transition("Connecting", "Starting the local detector and opening the camera.")
            threading.Thread(target=self.supervise, args=(process, directory), daemon=True).start()
            try:
                process.stdin.write(json.dumps(config).encode())
                process.stdin.close()
            except OSError:
                process.stdin.close()
                raise RuntimeError("Camera worker failed to start.") from None

    def read_worker(self, process):
        stream = process.stdout
        while line := stream.readline():
            packet = json.loads(line)
            if "event" in packet:
                with self.changed:
                    if process is not self.worker:
                        return
                    self.event_count += 1
                    self.events.appendleft(dict(packet["event"], sequence=self.event_count))
                continue
            size = packet.pop("size")
            if not 0 < size <= 32 * 1024 * 1024:
                raise ValueError("Invalid frame size")
            data = stream.read(size)
            if len(data) != size:
                raise EOFError
            with self.changed:
                if process is not self.worker:
                    return
                if self.stopping:
                    continue
                self.latest, self.jpeg, self.last_received = packet, data, time.monotonic()
                if self.state != "Live":
                    self.transition("Live", "Receiving annotated frames.")
                self.changed.notify_all()

    def supervise(self, process, directory):
        from scripts.run_live import terminate_session
        def drain():
            try:
                self.read_worker(process)
            except (OSError, ValueError, EOFError, KeyError):
                pass
            finally:
                process.stdout.close()
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        start = time.monotonic()
        reason = None
        try:
            while process.poll() is None:
                with self.changed:
                    self.changed.wait(.25)
                    if self.stopping and time.monotonic() - self.stop_at > 10:
                        reason = "interrupted"
                    elif not self.stopping and time.monotonic() - start > 255 + self.config["seconds"]:
                        reason = "session_deadline"
                    elif not self.stopping and self.latest and time.monotonic() - self.last_received > 20:
                        reason = "read_deadline"
                if reason:
                    terminate_session(process)
                    break
            reader.join(timeout=3)
            if reason is None:
                report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                reason = report["stop_reason"]
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            reason = "worker_failed"
        finally:
            with self.changed:
                self.jpeg = None
                if self.stopping or reason == "duration_limit":
                    message = "Camera disconnected." if self.stopping else "Session time limit reached. Reconnect to continue."
                    self.transition("Disconnected", message)
                else:
                    errors = {"open_timeout": (
                                  "Camera connection failed (open_timeout). OpenCV timed out opening the stream "
                                  "before receiving a frame. Check the address and start the dashboard from "
                                  "the same network-enabled PowerShell session as the working camera test."),
                              "models_failed": "Local detector setup failed. Check the checkpoint and Python environment.",
                              "inference_failed": "Frame processing failed. Inspect the local session summary.",
                              "read_deadline": "The camera stopped delivering usable frames.",
                              "session_deadline": "The camera session exceeded its startup or processing deadline."}
                    self.transition("Error", errors.get(reason, f"Camera connection failed ({reason}). Check the phone stream, network and credentials."))
                self.worker, self.stopping = None, False
                self.changed.notify_all()

    def disconnect(self, wait=False):
        with self.changed:
            if self.worker is None:
                return
            if not self.stopping:
                (self.directory / "stop.request").touch()
                self.stopping, self.stop_at, self.jpeg = True, time.monotonic(), None
                self.transition("Disconnected", "Closing the camera session.")
            if wait:
                self.changed.wait_for(lambda: self.worker is None, timeout=24)

    def update_fence(self, body):
        with self.changed:
            if (not isinstance(body, dict) or not self.library or body.get("session") != self.library.session
                    or self.state != "Live" or self.stopping or time.monotonic() - self.last_received >= 4):
                raise RuntimeError("Connect to the current live camera before editing its fences.")
            self.library.update(body, self.latest["resolution"])

    def snapshot(self):
        with self.changed:
            live = self.state == "Live" and time.monotonic() - self.last_received < 4
            stale = self.state == "Live" and not live
            return {"state": "Connecting" if stale else self.state,
                    "message": "Waiting for a fresh processed frame." if stale else self.message,
                    "running": self.worker is not None, "stopping": self.stopping,
                    "session": self.directory.name if self.directory else None,
                    "sourceConfigured": bool(self.environment_url), "faceRequested": self.requested_faces,
                    "faceEnabled": bool(live and self.latest.get("faces")), "riskEnabled": self.config["risk"],
                    "library": self.library.state() if self.library else None,
                    "fenceRevision": self.latest.get("fenceRevision", 0),
                    "fenceSuspended": self.latest.get("fenceSuspended", False),
                    "riskAvailable": live and self.latest.get("riskAvailable", False),
                    "mode": self.latest.get("mode", self.config["monitoring_mode"]), "seconds": self.config["seconds"],
                    "lastFrame": self.latest.get("at"), "resolution": self.latest.get("resolution"),
                    "detected": self.latest.get("detected") if live else None,
                    "frames": self.latest.get("frame"), "dropped": self.latest.get("dropped"),
                    "intrusions": self.latest.get("intrusions"), "tracks": self.latest.get("tracks", []) if live else [],
                    "httpWriteMs": {"samples": self.http_writes,
                                    "mean": round(self.http_write_ms / self.http_writes, 3) if self.http_writes else None},
                    "historyTruncated": self.event_count > len(self.events),
                    "events": list(self.events), "activity": list(self.activity)}

    def next_frame(self, session, previous):
        with self.changed:
            def ended():
                return self.worker is None or self.stopping or self.directory.name != session
            def fresh():
                return (self.jpeg is not None and self.latest["frame"] != previous
                        and time.monotonic() - self.last_received < 4)

            self.changed.wait_for(lambda: ended() or fresh(), timeout=5)
            if ended():
                return None
            if fresh():
                return self.latest["frame"], self.jpeg
            return previous, None
