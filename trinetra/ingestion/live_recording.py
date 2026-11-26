"""Optional bounded MP4 sink, isolated from capture, inference and preview.

Kept beside frame transport so the encoder worker imports only OpenCV/NumPy,
without importing the engine package and its AI dependencies.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

import cv2
import numpy as np

from trinetra.ingestion.live_transport import LatestFrame, ROOT, child_environment, send_packet, stop_process


def recording_metadata(enabled=False, path=None, fps=None):
    return {"enabled": enabled, "output_path": str(path) if path else None,
            "codec": "mp4v" if enabled else None,
            "resolution": None, "encoded_fps": fps, "written_frames": 0,
            "write_attempts": 0,
            "duration_seconds": 0.0, "file_size_bytes": 0, "held_frame_writes": 0,
            "decoded_frames": 0, "finalized": False, "errors": [],
            "status": "waiting_for_frames" if enabled else "disabled"}


class PacedMP4Writer:
    """CFR sample-and-hold using session-relative monotonic annotation timestamps.

    Tick n/fps uses the latest available annotation at that time. The first
    annotation also fills the initial interval. No interpolation or new AI work.
    """
    def __init__(self, path, fps):
        self.path = Path(path)
        if not math.isfinite(fps) or not 0 < fps <= 60:
            raise ValueError("Invalid recording FPS")
        self.fps = float(fps)
        self.info = recording_metadata(True, self.path, self.fps)
        self.writer = None
        self.frame = None
        self.source_shape = None
        self.last_timestamp = 0.0
        self.sample = 0
        self.last_written_sample = None

    def error(self, code):
        if code not in self.info["errors"]:
            self.info["errors"].append(code)
        self.info["status"] = "failed"

    def _prepare(self, frame):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Invalid annotated BGR frame")
        if self.source_shape is None:
            self.source_shape = frame.shape[:2]
        h, w = self.source_shape
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        # MPEG-4 encoders need even dimensions; preserve all pixels by padding.
        if h % 2 or w % 2:
            frame = cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
        return np.ascontiguousarray(frame)

    def _until(self, timestamp):
        target = math.ceil(max(0.0, timestamp) * self.fps - 1e-9)
        while self.info["written_frames"] < target:
            self.writer.write(self.frame)
            if self.last_written_sample == self.sample:
                self.info["held_frame_writes"] += 1
            self.last_written_sample = self.sample
            self.info["written_frames"] += 1

    def accept(self, frame, timestamp):
        if self.info["errors"]:
            return
        try:
            if not math.isfinite(timestamp) or not self.last_timestamp <= timestamp <= 360:
                raise ValueError("Invalid recording timestamp")
            prepared = self._prepare(frame)
            first = self.writer is None
            if first:
                if self.path.exists():
                    self.error("output_already_exists")
                    return
                h, w = prepared.shape[:2]
                self.info["resolution"] = [w, h]
                self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps, (w, h))
                if not self.writer.isOpened():
                    self.error("writer_initialization_failed")
                    return
                self.frame = prepared
                self.sample = 1
            self._until(timestamp)  # Hold the preceding annotation until this update.
            if not first:
                self.sample += 1
            self.frame = prepared
            self.last_timestamp = timestamp
        except Exception:
            self.error("frame_encoding_failed")

    def finish(self, end_seconds):
        try:
            if self.writer is not None and not self.info["errors"]:
                if not math.isfinite(end_seconds) or not self.last_timestamp <= end_seconds <= 360:
                    raise ValueError("Invalid recording end time")
                self._until(max(end_seconds, 1 / self.fps))
        except Exception:
            self.error("final_frame_encoding_failed")
        finally:
            if self.writer is not None:
                try:
                    self.writer.release()
                except Exception:
                    self.error("writer_release_failed")
                self.writer = None
        self.info["duration_seconds"] = round(self.info["written_frames"] / self.fps, 6)
        self.info["write_attempts"] = self.info["written_frames"]
        self.info["timeline_seconds"] = end_seconds
        self.info["file_size_bytes"] = self.path.stat().st_size if self.path.is_file() else 0
        if not self.info["written_frames"]:
            if not self.info["errors"]:
                self.info["status"] = "no_frames"
            return self.info
        # VideoWriter.write can fail silently; decode the finalized file to verify.
        cap = None
        try:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise RuntimeError("Cannot reopen MP4")
            measured_fps = float(cap.get(cv2.CAP_PROP_FPS))
            self.info["verified_fps"] = measured_fps
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if [frame.shape[1], frame.shape[0]] != self.info["resolution"]:
                    raise RuntimeError("Encoded dimensions differ")
                self.info["decoded_frames"] += 1
            if self.info["decoded_frames"] != self.info["written_frames"] or abs(measured_fps-self.fps) > .1:
                raise RuntimeError("Encoded frame count or rate differs")
            self.info["finalized"] = not self.info["errors"]
            if self.info["finalized"]:
                self.info["status"] = "saved"
        except Exception:
            self.error("encoded_video_validation_failed")
        finally:
            if cap is not None:
                cap.release()
        # Report decoded frames on silent/partial failures, retaining write-call
        # counts separately rather than claiming every attempt was saved.
        self.info["written_frames"] = self.info["decoded_frames"]
        self.info["duration_seconds"] = round(self.info["decoded_frames"] / self.fps, 6)
        return self.info


class LiveRecorder:
    """One pending annotated frame; slow disk calls execute only in the child."""
    def __init__(self, output_dir, fps=20):
        self.path = Path(output_dir) / "annotated_live.mp4"
        self.info = recording_metadata(True, self.path, fps)
        self.frames = LatestFrame()
        self.end_seconds = 0.0
        self.process = subprocess.Popen([sys.executable, "-B", str(ROOT / "scripts/live_record.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=child_environment(), cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self.process.stdin.write(json.dumps({"path": str(self.path), "fps": fps}).encode() + b"\n")
            self.process.stdin.flush()
        except OSError:
            stop_process(self.process)
            self.process.stdin.close()
            self.process.stdout.close()
            raise
        self.thread = threading.Thread(target=self._send, daemon=True)
        self.thread.start()

    def submit(self, annotated, seconds):
        if not self.frames.closed and self.process.poll() is None:
            self.frames.put((annotated.copy(), seconds))

    def _send(self):
        try:
            while True:
                item = self.frames.get()
                if item is not None:
                    frame, seconds = item
                    send_packet(self.process.stdin, {"kind": "frame", "width": frame.shape[1],
                        "height": frame.shape[0], "seconds": seconds}, frame.tobytes())
                elif self.frames.closed:
                    break
            send_packet(self.process.stdin, {"kind": "finish", "seconds": self.end_seconds})
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        finally:
            self.frames.close()

    def close(self, end_seconds, timeout=10):
        self.end_seconds = end_seconds
        self.frames.close()
        try:
            self.process.wait(timeout=timeout)
            self.thread.join(timeout=1)
            self.info = json.loads(self.process.stdout.read())
        except subprocess.TimeoutExpired:
            stop_process(self.process)
            self.info["errors"].append("writer_shutdown_timeout_mp4_may_be_incomplete")
            self.info["status"] = "failed"
            self.info.update(written_frames=None, decoded_frames=None, duration_seconds=None, write_attempts=None)
        except (ValueError, OSError):
            self.info["errors"].append("writer_worker_failed")
            self.info["status"] = "failed"
        finally:
            self.thread.join(timeout=1)
            try:
                self.process.stdin.close()
            except OSError:
                pass
            self.process.stdout.close()
        self.info["input_frames"] = self.frames.received
        self.info["input_frames_overwritten"] = self.frames.dropped
        if self.path.is_file():
            self.info["file_size_bytes"] = self.path.stat().st_size
        return self.info
