"""Shared optional security modules for recorded and live decoded frames."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a finite positive number")
    return number


def cosine(value):
    number = float(value)
    if not math.isfinite(number) or not -1 <= number <= 1:
        raise ValueError("Expected cosine in [-1,1]")
    return number


def add_security_args(parser):
    parser.add_argument("--faces", action="store_true", help="Optional offline consented volunteer recognition")
    parser.add_argument("--face-consent", action="store_true", help="Confirm consent and a controlled test scenario")
    parser.add_argument("--face-model-dir", default="models/face")
    parser.add_argument("--face-gallery", default="data/faces/gallery.json")
    parser.add_argument("--face-threshold", type=cosine, default=.5)
    parser.add_argument("--face-margin", type=positive, default=.05)
    parser.add_argument("--face-interval", type=positive, default=1.0)
    parser.add_argument("--face-ttl", type=positive, default=3.0)
    parser.add_argument("--face-tracks", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--face-sync", action="store_true", help="Synchronous face evaluation for deterministic offline tests")
    parser.add_argument("--risk", action="store_true", help="Explainable event-driven rule scores")
    parser.add_argument("--risk-config", help="Risk rule JSON/YAML (defaults match configs/risk_rules.json)")


def validate_security_args(args, parser):
    if args.faces and not args.face_consent:
        parser.error("--faces requires --face-consent in a controlled test with consenting participants")
    if args.faces and getattr(args, "mode", None) == "anpr":
        parser.error("Face recognition needs the surveillance or unified person detector")
    if args.face_margin > 2 or max(args.face_interval, args.face_ttl) > 300:
        parser.error("Face scheduling or margin bound exceeded")
    if args.risk_config and not args.risk:
        parser.error("--risk-config requires --risk")
    if args.risk:
        from trinetra.risk.engine import RiskRules
        try:
            RiskRules.load(args.risk_config)
        except (OSError, ValueError, TypeError, KeyError):
            parser.error("Invalid risk rules")


class SecurityModules:
    def __init__(self, *, faces=None, risk=None, event_sink=None, time_base="monotonic_decode",
                 faces_requested=False, risk_requested=False, errors=None):
        self.faces, self.risk = faces, risk
        self.event_sink = event_sink or (lambda k, e: None)
        self.time_base = time_base
        self.faces_requested, self.risk_requested = faces_requested or faces is not None, risk_requested or risk is not None
        self.errors = list(errors or [])
        self.risk_cache, self.face_cache = {}, {}
        self.steps = 0
        self.total_ms = self.max_ms = 0.0
        self.shutdown_clean = True
        self.closed = False
        if self.faces is not None:
            self.faces.event_sink = self.emit

    def emit(self, kind, event):
        self.event_sink(kind, dict(event, timestamp=event.get("timestamp", datetime.now(timezone.utc).isoformat()),
                                   time_base=self.time_base))

    def reset(self):
        if self.faces:
            self.faces.reset()
        if self.risk:
            self.risk.reset()
        self.risk_cache.clear()
        self.face_cache.clear()

    def step(self, frame, tracks, now):
        started = time.perf_counter()
        if self.faces:
            try:
                self.face_cache = self.faces.step(frame, tracks, now)
            except Exception:
                self.errors.append("face_step_failed")
                self.emit("status", dict(event_type="FACE_MODULE_FAILED", observed_at=now))
                self.shutdown_clean = self.faces.close(now) and self.shutdown_clean
                self.faces = None
                self.face_cache.clear()
        if self.risk:
            try:
                for result in self.risk.expire(now, [t["track_id"] for t in tracks]):
                    self.emit("risk", result.to_dict())
                current = {}
                for track in tracks:
                    result = self.risk.observe(int(track["track_id"]), track["class_name"], now,
                        restricted=track.get("inside", False), confirmed=track.get("confirmed", False),
                        vehicle=track.get("vehicle", False),
                        position=((track["bbox"][0]+track["bbox"][2])/2, track["bbox"][3]))
                    current[track["track_id"]] = result
                    if result.emit:
                        self.emit("risk", result.to_dict())
                self.risk_cache = current
            except Exception:
                self.errors.append("risk_step_failed")
                self.emit("status", dict(event_type="RISK_MODULE_FAILED", observed_at=now))
                self.risk = None
                self.risk_cache.clear()
        elapsed = (time.perf_counter()-started)*1000
        self.steps += 1
        self.total_ms += elapsed
        self.max_ms = max(self.max_ms, elapsed)

    def annotate(self, output, tracks, now):
        for track in tracks:
            tid, box = track["track_id"], track["bbox"]
            labels = []
            risk = self.risk_cache.get(tid)
            if risk and risk.score:
                labels.append(f"{risk.level} {risk.score}/100")
            face = self.face_cache.get(tid)
            if face:
                if face["status"] == "possible_match":
                    labels.append(f'possible {face["label"][:20]} cos {face["similarity"]:.2f}')
                else:
                    labels.append("face Unknown")
            if labels:
                cv2.putText(output, " | ".join(labels),
                    (max(0, int(box[0])), min(output.shape[0]-5, max(65, int(box[1])+16))),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 210, 255), 1)
        return output

    def close(self, now=None):
        if self.closed:
            return self.shutdown_clean
        self.closed = True
        if self.faces:
            self.shutdown_clean = self.faces.close(now) and self.shutdown_clean
        return self.shutdown_clean

    def summary(self):
        return dict(faces_requested=self.faces_requested, faces_available=self.faces is not None,
            face=self.faces.summary() if self.faces else None, risk_requested=self.risk_requested,
            risk=self.risk.summary() if self.risk else None, errors=self.errors,
            shutdown_clean=self.shutdown_clean, time_base=self.time_base,
            foreground_ms=dict(samples=self.steps, mean=round(self.total_ms/max(1, self.steps), 3), max=round(self.max_ms, 3)))

    @property
    def degraded(self):
        return bool(self.errors or not self.shutdown_clean or (self.faces and self.faces.errors))


def build_security(config, event_sink):
    if not (config.get("faces") or config.get("risk")):
        return None
    risk = faces = None
    errors = []
    if config.get("risk"):
        from trinetra.risk.engine import RiskEngine, RiskRules
        risk = RiskEngine(RiskRules.load(config.get("risk_config")))
    if config.get("faces"):
        if not config.get("face_consent"):
            raise ValueError("Face recognition requires explicit consent")
        try:
            from trinetra.faces.backend import OpenCVFaceBackend
            from trinetra.faces.gallery import Gallery, Matcher
            from trinetra.faces.service import FaceService
            backend = OpenCVFaceBackend(config.get("face_model_dir", "models/face"))
            matcher = Matcher(Gallery(config.get("face_gallery", "data/faces/gallery.json"), backend.model_id, backend.dimension),
                              config.get("face_threshold", .5), config.get("face_margin", .05))
            faces = FaceService(backend, matcher, interval=config.get("face_interval", 1.0),
                ttl=config.get("face_ttl", 3.0), max_tracks=config.get("face_tracks", 2),
                background=not config.get("face_sync", False))
        except Exception:
            errors.append("face_setup_unavailable")
    modules = SecurityModules(faces=faces, risk=risk, event_sink=event_sink,
        time_base=config.get("time_base", "monotonic_decode"), faces_requested=config.get("faces", False),
        risk_requested=config.get("risk", False), errors=errors)
    if errors:
        modules.emit("status", dict(event_type="FACE_UNAVAILABLE", reason="check_local_models_gallery_and_opencv"))
    return modules


class SecurityEventFiles:
    """Private optional-module reports for the legacy recorded-video pipeline."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = {kind: (self.directory / name).open("x", encoding="utf-8") for kind, name in (
            ("face", "face_observations.jsonl"), ("risk", "risk_events.jsonl"), ("status", "status.jsonl"))}

    def write(self, kind, event):
        stream = self.files[kind]
        stream.write(json.dumps(event, allow_nan=False) + "\n")
        stream.flush()

    def close(self, summary):
        for stream in self.files.values():
            stream.close()
        (self.directory / "security_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
