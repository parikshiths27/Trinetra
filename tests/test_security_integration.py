import json
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import supervision as sv

from scripts.run_live import parse_args
from scripts.run_system import run_recorded, parse_args as recorded_args
from trinetra.engine.live import LiveEngine
from trinetra.engine.live_runtime import EventFiles
from trinetra.engine.pipeline import TrinetraPipeline
from trinetra.engine.security import SecurityModules, SecurityEventFiles, build_security
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.faces.backend import Face, unit_vector
from trinetra.faces.gallery import Gallery, Matcher
from trinetra.faces.service import FaceService
from trinetra.risk.engine import RiskEngine
from trinetra.zones.virtual_fence import PolygonVirtualFence
from trinetra.zones.configuration import make_profile

FRAME = np.zeros((200, 200, 3), dtype=np.uint8)
POLYGON = [(0, 0), (1, 0), (1, 1), (0, 1)]


class Detector:
    calls = 0
    def detect(self, frame):
        self.calls += 1
        return sv.Detections(xyxy=np.array([[10, 10, 90, 190]], dtype=float),
            confidence=np.array([.9]), class_id=np.array([0]), data={"class_name": np.array(["person"])})


class Tracker:
    def update(self, detections):
        detections.tracker_id = np.ones(len(detections), dtype=int)
        return detections
    def reset(self): pass


def modules(tmp_path, sink):
    gallery = Gallery(tmp_path / "gallery.json", "test", 3)
    gallery.enroll("volunteer_a", [[1, 0, 0], [1, .1, 0]], consent=True)
    backend = Mock()
    backend.detect.return_value = [Face((30, 20, 60, 50), unit_vector([1, 0, 0]))]
    faces = FaceService(backend, Matcher(gallery), background=False)
    return SecurityModules(faces=faces, risk=RiskEngine(), event_sink=sink, time_base="video_seconds")


def test_live_fusion_uses_same_decoded_frames_and_track_namespaces(tmp_path):
    events = []
    sink = lambda k, e: events.append((k, e))
    security = modules(tmp_path, sink)
    detector = Detector()
    engine = LiveEngine(detector, Tracker(), POLYGON, debounce=.1, security=security,
                        event_sink=sink, time_base="video_seconds")
    for stamp in (0, .1, .2):
        output = engine.process(FRAME, stamp)
    assert detector.calls == 3 and output.shape == FRAME.shape
    assert security.faces.backend.detect.call_count == 1
    assert security.face_cache[2]["label"] == "volunteer_a"
    assert security.risk_cache[2].score is None
    assert "entry_not_observed" in security.risk_cache[2].reasons
    assert {kind for kind, _ in events} >= {"intrusion", "face", "risk"}
    for kind, event in events:
        if kind in ("intrusion", "face", "risk"):
            assert event["track_id"] == 2 and event["time_base"] == "video_seconds"
            assert "observed_at" in event
    assert "embedding" not in json.dumps(events)
    engine.reset_tracking("test_reset")
    assert not security.face_cache and not security.risk.tracks
    security.close(.2)


def test_legacy_video_pipeline_optional_modules_and_output(tmp_path):
    events = SecurityEventFiles(tmp_path / "reports")
    security = modules(tmp_path, events.write)
    source = Mock()
    source.get_width.return_value = source.get_height.return_value = 200
    source.get_fps.return_value = 10
    source.read.side_effect = [(True, FRAME.copy()) for _ in range(4)] + [(False, None)]
    pipeline = TrinetraPipeline(source, Detector(), Tracker(),
        PolygonVirtualFence([(0, 0), (199, 0), (199, 199), (0, 199)]),
        IntrusionEventLogger(fps=10, debounce_seconds=.1), str(tmp_path / "result.mp4"), security=security)
    stats = pipeline.run()
    events.close(security.summary())
    assert stats["frames_processed"] == 4 and stats["security"]["risk"]["events"] >= 1
    risk = [json.loads(line) for line in (tmp_path / "reports/risk_events.jsonl").read_text().splitlines()]
    assert risk[0]["track_id"] == 1 and risk[0]["observed_at"] == 0
    capture = cv2.VideoCapture(str(tmp_path / "result.mp4"))
    assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    capture.release()


def test_disabled_modules_do_not_load_face_models():
    with patch("trinetra.faces.backend.OpenCVFaceBackend") as backend:
        assert build_security({}, lambda *args: None) is None
    backend.assert_not_called()


def test_missing_face_model_keeps_detection_and_risk_working(tmp_path):
    events = []
    security = build_security(dict(faces=True, face_consent=True, risk=True, face_model_dir=str(tmp_path)),
                              lambda k, e: events.append((k, e)))
    detector = Detector()
    engine = LiveEngine(detector, Tracker(), POLYGON, debounce=0, security=security)
    engine.process(FRAME, 0)
    assert detector.calls == 1 and security.risk_cache[2].score is None
    assert security.degraded and security.summary()["errors"] == ["face_setup_unavailable"]
    assert events[0][1]["event_type"] == "FACE_UNAVAILABLE"


@pytest.mark.parametrize("options", [["--faces"], ["--faces", "--face-consent", "--mode", "anpr"],
    ["--face-threshold", "nan"], ["--face-margin", "3"], ["--risk-config", "missing.json"]])
def test_cli_rejects_invalid_optional_module_settings(options):
    with pytest.raises(SystemExit):
        parse_args(options)


def test_recorded_unified_engine_reports_and_recording(tmp_path, monkeypatch):
    source_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(source_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (200, 200))
    for _ in range(5):
        writer.write(FRAME)
    writer.release()
    directory = tmp_path / "run"
    directory.mkdir()
    args = recorded_args(["--source", str(source_path), "--mode", "surveillance", "--device", "cpu", "--risk", "--save-video"])
    config = dict(vars(args), output_dir=str(directory))
    def build(config, sink):
        return LiveEngine(Detector(), Tracker(), POLYGON, debounce=0, security=modules(tmp_path, sink),
                          event_sink=sink, time_base="video_seconds")
    monitor = Mock()
    monitor.close.return_value = {}
    monkeypatch.setattr("scripts.run_system.build_engine", build)
    monkeypatch.setattr("scripts.run_system.ResourceMonitor", lambda: monitor)
    assert run_recorded(config) == 0
    report = json.loads((directory / "summary.json").read_text())
    assert report["frames_processed"] == report["video"]["decoded_frames"] == 5
    assert report["video"]["finalized"] and report["security"]["risk"]["events"] >= 1
    assert (directory / "face_observations.jsonl").stat().st_size > 0


def test_recorded_source_bound_profile_validation(tmp_path):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"binding fixture")
    profile = tmp_path / "zone.json"
    profile.write_text(json.dumps(make_profile(source, (200, 200), [(0, 0), (199, 0), (199, 199)])))
    args = recorded_args(["--source", str(source), "--zone-config", str(profile), "--camera-fixed"])
    assert args.zone_profile["source"]["kind"] == "video"
    source.write_bytes(b"different video")
    with pytest.raises(SystemExit):
        recorded_args(["--source", str(source), "--zone-config", str(profile), "--camera-fixed"])


def test_module_failure_does_not_crash_core_surveillance():
    risk = Mock()
    risk.expire.side_effect = RuntimeError("private details")
    events = []
    security = SecurityModules(risk=risk, event_sink=lambda k, e: events.append(e))
    engine = LiveEngine(Detector(), Tracker(), None, security=security)
    engine.process(FRAME, 0)
    engine.process(FRAME, .1)
    assert engine.frames == 2 and security.degraded
    assert events[0]["event_type"] == "RISK_MODULE_FAILED" and "private" not in json.dumps(events)


def test_recorded_session_survives_intrusion_write_failure(tmp_path, monkeypatch):
    source_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(source_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (200, 200))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(FRAME)
    writer.release()

    def broken_sink(directory):
        events = EventFiles(directory)
        events.files["intrusion"].write('{"event_type":')
        events.files["intrusion"].close()
        return events

    def build(config, sink):
        return LiveEngine(Detector(), Tracker(), POLYGON, debounce=0, security=modules(tmp_path, sink),
                          event_sink=sink, time_base="video_seconds")

    directory = tmp_path / "run"
    args = recorded_args(["--source", str(source_path), "--mode", "surveillance", "--risk"])
    monkeypatch.setattr("scripts.run_system.EventFiles", broken_sink)
    monkeypatch.setattr("scripts.run_system.build_engine", build)
    monitor = Mock()
    monitor.close.return_value = {}
    monkeypatch.setattr("scripts.run_system.ResourceMonitor", lambda: monitor)

    assert run_recorded(dict(vars(args), output_dir=str(directory))) == 1
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["frames_processed"] == 4 and summary["intrusion_events"] == 1
    assert summary["degraded"] and not summary["ok"]
    assert summary["event_persistence_errors"] == {"write:intrusion": 1, "incomplete:intrusion": 1}
    assert json.loads((directory / "events.json").read_text()) == []
    risk = json.loads((directory / "risk_events.jsonl").read_text().splitlines()[0])
    assert risk["track_id"] == 2 and not risk["alert"] and risk["confirmation"] == "uncertain"
