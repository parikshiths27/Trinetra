"""Offline live-integration checks; all network capture is mocked."""
import io
import json
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import supervision as sv

from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.ingestion import create_video_source
from trinetra.ingestion.live_transport import LatestFrame, send_packet, receive_packet
from trinetra.engine.live import LiveEngine


def update(logger, frame, stamp, inside=True):
    return logger.update_track(1, (30, 40), inside, frame, "person", .9, observation_time=stamp)


def test_live_debounce_uses_elapsed_time_and_requires_contiguous_observations():
    logger = IntrusionEventLogger(fps=40, debounce_seconds=1, is_live_stream=True)
    assert update(logger, 1, 0) is None
    assert update(logger, 2, .8) is None
    assert update(logger, 4, 1.1) is None  # Missing frame breaks candidate dwell.
    assert update(logger, 5, 2) is None
    event = update(logger, 6, 2.2)
    assert event["event_type"] == "INTRUSION" and "video_time_sec" not in event
    assert update(logger, 7, 3) is None
    update(logger, 8, 3.1, inside=False)
    assert not logger.is_active_intrusion()


def test_event_history_is_bounded_without_losing_total():
    logger = IntrusionEventLogger(debounce_seconds=0, max_events=2)
    for frame in range(1, 10):
        update(logger, frame * 2, frame, True)
        update(logger, frame * 2 + 1, frame, False)
    assert logger.total_events == 9
    assert len(logger.events) == 2
    logger.clear_tracking()
    assert logger.total_events == 9 and not logger.get_track_history(1)


def test_empty_detection_advances_bytetrack_clock():
    tracker = ByteTrackTracker()
    before = tracker.tracker.frame_id
    tracker.update(sv.Detections.empty())
    assert tracker.tracker.frame_id == before + 1


def test_timed_source_routes_through_existing_factory_and_hides_errors():
    with patch("cv2.VideoCapture") as constructor:
        cap = constructor.return_value
        cap.isOpened.return_value = False
        with pytest.raises(ConnectionError) as error:
            create_video_source("rtsp://user:secret@camera/live", open_timeout_ms=123, read_timeout_ms=456)
        assert "secret" not in str(error.value)
        args = cap.open.call_args.args
        assert args[-1][1::2] == [123, 456]
        cap.release.assert_called()


def test_recent_frame_slot_is_bounded_and_counts_overwrites():
    slot = LatestFrame()
    for i in range(10000):
        slot.put(i)
    assert slot.get(0) == 9999
    assert slot.dropped == 9999 and slot.received == 10000
    assert slot.get(0) is None


def test_lossless_frame_pipe_and_size_guard():
    stream = io.BytesIO()
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    send_packet(stream, {"kind": "frame", "height": 4, "width": 5}, frame.tobytes())
    stream.seek(0)
    _, decoded = receive_packet(stream)
    np.testing.assert_array_equal(decoded, frame)
    stream = io.BytesIO()
    send_packet(stream, {"kind": "frame", "height": 99999, "width": 99999})
    stream.seek(0)
    with pytest.raises(ValueError):
        receive_packet(stream)


def detections(name="person", box=(10, 10, 30, 50)):
    return sv.Detections(xyxy=np.array([box], dtype=float), confidence=np.array([.9]),
                         class_id=np.array([0]), data={"class_name": np.array([name])})


class Detector:
    def __init__(self, name="person"):
        self.name = name
        self.box = (10, 10, 30, 50)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return detections(self.name, self.box)


class Tracker:
    resets = 0

    def update(self, detected):
        detected.tracker_id = np.ones(len(detected), dtype=int)
        return detected

    def reset(self):
        self.resets += 1


POLYGON = [(0.5, 0), (1, 0), (1, 1), (0.5, 1)]
FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


def test_live_person_fence_crossings_debounce_and_reset():
    detector, tracker, events = Detector(), Tracker(), []
    engine = LiveEngine(detector, tracker, POLYGON, debounce=.2,
                        event_sink=lambda kind, e: events.append((kind, e)))
    stamp = time.perf_counter()
    engine.process(FRAME, stamp)
    detector.box = (60, 10, 80, 50)
    engine.process(FRAME, stamp + .1)
    engine.process(FRAME, stamp + .4)
    assert engine.logger.total_events == 1
    assert [e["event_type"] for k, e in events] == ["ZONE_ENTRY", "INTRUSION"]
    detector.box = (10, 10, 30, 50)
    engine.process(FRAME, stamp + .5)
    assert events[-1][1]["event_type"] == "ZONE_EXIT"
    assert not engine.logger.is_active_intrusion()
    engine.process(FRAME, stamp + 3)
    assert tracker.resets == 1 and engine.epoch == 1
    assert engine.logger.total_events == 1


def test_unified_paths_reuse_vehicle_detections_and_namespace_ids():
    objects, vehicles = Detector("car"), Detector("Sedan")
    fake_anpr = MagicMock()
    fake_anpr.poll.return_value = None
    fake_anpr.submit.return_value = True
    engine = LiveEngine(objects, Tracker(), POLYGON, vehicle_detector=vehicles, vehicle_tracker=Tracker(),
                        anpr=fake_anpr, anpr_interval=1)
    stamp = time.perf_counter()
    for delta in (0, .1, .2):
        engine.process(FRAME, stamp + delta)
    assert objects.calls == vehicles.calls == 3
    assert fake_anpr.submit.call_count == 1
    submitted = fake_anpr.submit.call_args.args[1]
    assert len(submitted) == 1 and submitted[0]["class_name"] == "Sedan"
    assert submitted[0]["track_id"] == 3
    assert engine.detector_observations == 3  # COCO car removed, UVH Sedan retained.


def test_real_bytetrack_identity_across_ordinary_movement():
    tracker = ByteTrackTracker()
    ids = []
    for dx in range(5):
        tracks = tracker.update(detections(box=(10+dx, 10, 30+dx, 50)))
        ids.extend(tracks.tracker_id.tolist())
    assert len(ids) >= 4 and len(set(ids)) == 1


def test_anpr_worker_has_no_backlog_and_closes():
    from trinetra.anpr.live import LiveANPR
    blocked = threading.Event()
    integrator = MagicMock()
    integrator.process_frame_tracks.side_effect = lambda *a, **k: (blocked.wait(2), [])[1]
    worker = LiveANPR(integrator)
    assert worker.submit(FRAME, [], 1, 0)
    assert not worker.submit(FRAME, [], 2, .1)
    blocked.set()
    worker.thread.join(2)
    assert worker.poll()["records"] == []
    assert worker.close()


def test_incremental_reports_have_existing_event_schema(tmp_path):
    from trinetra.engine.live_runtime import EventFiles
    events = EventFiles(tmp_path)
    event = {"event_type": "INTRUSION", "track_id": 2}
    events.write("intrusion", event)
    assert json.loads((tmp_path / "events.jsonl").read_text()) == event
    events.close()
    assert json.loads((tmp_path / "events.json").read_text()) == [event]


@pytest.mark.parametrize("options", [["--seconds", "inf"], ["--seconds", "301"],
    ["--zone", "[[0,0],[0,0],[0,0]]"], ["--zone", "[[0,0],[2,0],[1,1]]"], ["--confidence", "2"]])
def test_live_cli_rejects_invalid_bounds(options):
    from scripts.run_live import parse_args
    with pytest.raises(SystemExit):
        parse_args(options)


def test_anpr_live_dispatch_preserves_file_cli(monkeypatch):
    from scripts import run_anpr_video
    with patch("scripts.run_live.main", return_value=0) as live:
        monkeypatch.setattr("sys.argv", ["run_anpr_video.py", "--live", "--seconds", "30"])
        assert run_anpr_video.main() == 0
        assert live.call_args.args[0] == ["--seconds", "30", "--mode", "anpr"]
    monkeypatch.setattr("sys.argv", ["run_anpr_video.py", "--source", "video.mp4", "--save-video"])
    args = run_anpr_video.parse_args()
    assert args.source == "video.mp4" and args.save_video and not args.live


def test_anpr_pipeline_uses_existing_cropping_and_normalization():
    from trinetra.anpr.models import PlateDetection, OCRResult
    from trinetra.anpr.processor import ANPRProcessor
    from trinetra.anpr.track_integrator import VehicleTrackANPRIntegrator
    plate = MagicMock()
    plate.detect.return_value = [PlateDetection(bbox=(2, 3, 20, 12), confidence=.95)]
    ocr = MagicMock()
    ocr.read.return_value = OCRResult(raw_text="ka 01 ab 1234", confidence=.9)
    integrator = VehicleTrackANPRIntegrator(ANPRProcessor(plate, ocr), vehicle_classes=["sedan"])
    result = integrator.process_frame_tracks(FRAME, [{"track_id": 3, "bbox": (10,10,90,90), "class_name": "Sedan"}])
    assert result[0].plate_text == "KA01AB1234"
    assert result[0].plate_bbox == (12, 13, 30, 22)
    assert ocr.read.call_args.args[0].shape == (9, 18, 3)
    ocr.read.return_value = OCRResult(raw_text="", confidence=0)
    result = integrator.process_frame_tracks(FRAME, [{"track_id": 3, "bbox": (10,10,90,90), "class_name": "Sedan"}])
    assert result[0].plate_text == ""


def test_plate_cache_expiration_and_late_results_after_reset():
    from trinetra.anpr.track_integrator import VehicleTrackANPRRecord
    worker = MagicMock()
    worker.poll.return_value = None
    worker.submit.return_value = True
    vehicle = Detector("Sedan")
    engine = LiveEngine(None, None, POLYGON, vehicle_detector=vehicle, vehicle_tracker=Tracker(), anpr=worker)
    stamp = time.perf_counter()
    engine.process(FRAME, stamp)
    track = worker.submit.call_args.args[1][0]
    record = VehicleTrackANPRRecord(3, "Sedan", "KA01AB1234", .9, 1, plate_bbox=(12,12,25,25))
    result = {"records": [record], "tracks": [track], "observed_at": stamp, "error": False, "milliseconds": 5}
    worker.poll.return_value = result
    engine.process(FRAME, stamp+.1)
    assert 3 in engine.plate_cache
    worker.poll.return_value = dict(result, records=[])
    engine.process(FRAME, stamp+.2)
    assert not engine.plate_cache  # A no-plate refresh clears old text.
    worker.poll.return_value = result
    engine.process(FRAME, stamp+5)
    assert engine.epoch == 1 and not engine.plate_cache


def test_anpr_worker_failure_does_not_block_surveillance():
    from trinetra.anpr.live import LiveANPR
    integrator = MagicMock()
    integrator.process_frame_tracks.side_effect = RuntimeError("private detail")
    worker = LiveANPR(integrator)
    worker.submit(FRAME, [], 1, 0)
    worker.thread.join(1)
    result = worker.poll()
    assert result["error"] and "private" not in str(result)
    assert worker.close()


def test_resolution_change_resets_identity_and_suspends_zone():
    engine = LiveEngine(Detector(), Tracker(), POLYGON)
    stamp = time.perf_counter()
    engine.process(FRAME, stamp)
    engine.process(np.zeros((200, 300, 3), dtype=np.uint8), stamp+.1)
    assert engine.epoch == 1
    assert engine.zone is None and engine.fence_suspended
    engine.process(FRAME, stamp+.2)
    assert engine.zone is None  # Returning to the old size cannot re-enable a moved view.


def test_disappearing_track_clears_visible_alert_and_does_not_invent_exit():
    detector = Detector()
    detector.box = (60,10,80,50)
    events = []
    engine = LiveEngine(detector, Tracker(), POLYGON, debounce=0,
                        event_sink=lambda k,e: events.append((k,e)))
    stamp = time.perf_counter()
    engine.process(FRAME, stamp)
    assert engine.logger.is_active_intrusion()
    detector.detect = lambda frame: sv.Detections.empty()
    engine.process(FRAME, stamp+.1)
    assert not engine.logger.is_active_intrusion()
    assert [e["event_type"] for k,e in events] == ["INTRUSION", "TRACK_OBSERVATION_LOST"]
    assert events[-1][1]["confirmation"] == "uncertain"


def test_network_url_is_not_echoed_by_file_anpr_cli(monkeypatch, capsys):
    from scripts.run_anpr_video import main
    monkeypatch.setattr("sys.argv", ["run_anpr_video.py", "--source", "rtsp://user:secret@camera/live"])
    assert main() == 1
    assert "secret" not in capsys.readouterr().err


def test_session_disconnect_flushes_reports_without_url(tmp_path, monkeypatch):
    from scripts.run_live import parse_args
    from trinetra.engine import live_runtime
    config = vars(parse_args(["--mode", "surveillance"]))
    config.update(url="rtsp://user:secret@camera/live", output_dir=str(tmp_path))
    class FakeCapture:
        def __init__(self, *args):
            self.frames = LatestFrame()
            self.status = "read_failed"
            self.frames.close()
        def close(self): pass
    class Monitor:
        def close(self): return {}
    monkeypatch.setattr(live_runtime, "LiveCapture", FakeCapture)
    monkeypatch.setattr(live_runtime, "ResourceMonitor", Monitor)
    monkeypatch.setattr(live_runtime, "build_engine", lambda config, sink:
                        LiveEngine(Detector(), Tracker(), POLYGON, event_sink=sink))
    assert live_runtime.run_session(config) == 1
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["stop_reason"] == "read_failed" and report["frames_processed"] == 0
    assert "secret" not in (tmp_path / "summary.json").read_text()
    assert json.loads((tmp_path / "events.json").read_text()) == []


@pytest.mark.parametrize("first_delivery,seconds,expected_stop,expected_frames", [
    (6.0, 1, "duration_limit", 1),  # Worker startup/open exceeds the 4s read grace.
    (None, 30, "open_deadline", 0),  # Startup still has its own finite deadline.
    (.5, 30, "read_deadline", 1),  # Read deadline still applies after delivery.
])
def test_capture_deadlines_separate_startup_from_receiving(
        tmp_path, monkeypatch, first_delivery, seconds, expected_stop, expected_frames):
    from scripts.run_live import parse_args
    from trinetra.engine import live_runtime
    clock = [0.0]
    monkeypatch.setattr(live_runtime.time, "perf_counter", lambda: clock[0])
    config = vars(parse_args(["--mode", "surveillance", "--seconds", str(seconds)]))
    config.update(url="rtsp://user:secret@camera/live", output_dir=str(tmp_path))

    class Frames:
        closed = False
        received = 0
        dropped = 0

        def get(self, timeout):
            clock[0] += .5
            if first_delivery is not None and not self.received and clock[0] >= first_delivery:
                self.received = 1
                return {"captured_at": clock[0]}, FRAME
            return None

    class Capture:
        def __init__(self, *args):
            self.frames = Frames()
            self.status = "starting"
        def close(self): pass

    class Engine:
        frames = 0
        anpr = None
        anpr_errors = 0
        def process(self, frame, *args):
            self.frames += 1
            return frame
        def summary(self): return {"frames_processed": self.frames}

    class Monitor:
        def close(self): return {}

    monkeypatch.setattr(live_runtime, "LiveCapture", Capture)
    monkeypatch.setattr(live_runtime, "ResourceMonitor", Monitor)
    monkeypatch.setattr(live_runtime, "build_engine", lambda *args: Engine())
    code = live_runtime.run_session(config)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["stop_reason"] == expected_stop
    assert report["frames_processed"] == expected_frames
    assert code == (0 if expected_stop == "duration_limit" else 1)


def test_capture_child_suppresses_native_url_logs(tmp_path, monkeypatch):
    # Actual private pipe/child lifecycle with a fake OpenCV module. No network.
    from trinetra.ingestion.live_transport import LiveCapture
    (tmp_path / "cv2.py").write_text('''
import os
import numpy as np
CAP_FFMPEG=1900
CAP_PROP_OPEN_TIMEOUT_MSEC=53
CAP_PROP_READ_TIMEOUT_MSEC=54
CAP_PROP_FPS=5
CAP_PROP_FRAME_WIDTH=3
CAP_PROP_FRAME_HEIGHT=4
class VideoCapture:
    def __init__(self): self.count=0
    def open(self, url, *args):
        os.write(1, url.encode()); os.write(2, url.encode()); return True
    def isOpened(self): return True
    def get(self, prop): return 25 if prop==5 else (640 if prop==3 else 480)
    def read(self):
        self.count+=1
        return (True, np.zeros((480,640,3), dtype=np.uint8)) if self.count<=3 else (False,None)
    def release(self): pass
''', encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    capture = LiveCapture("rtsp://user:secret@camera/live", capture_retries=0)
    try:
        capture.thread.join(10)
        assert capture.frames.closed and capture.status == "read_failed"
        assert capture.frames.received == 3
        assert capture.frames.get(0)[1].shape == (480,640,3)
    finally:
        capture.close()


def test_uncertain_crossing_stays_unscored_through_debounce_and_resets_on_exit():
    from trinetra.engine.security import SecurityModules
    from trinetra.risk.engine import RiskEngine

    events = []
    detector = Detector()
    security = SecurityModules(risk=RiskEngine())
    engine = LiveEngine(detector, Tracker(), POLYGON, debounce=.2, security=security,
                        event_sink=lambda kind, event: events.append(event), time_base="video_seconds")
    def frame(sequence, x):
        detector.box = (x, 10, x+12, 50)
        engine.capture_sequence = sequence
        engine.process(FRAME, sequence / 8)
        return security.risk_cache[2]

    frame(1, 10)
    frame(3, 60)
    frame(4, 60)
    result = frame(5, 60)
    assert result.score is None and not result.alert and "decoded_frames_skipped" in result.reasons
    entry, presence = events
    assert entry["event_type"] == "ZONE_ENTRY" and entry["quality"]["skipped_decoded_frames"] == 1
    assert presence["confirmation"] == entry["confirmation"] == "uncertain"
    assert presence["fence_id"] and presence["fence_name"] and presence["timestamp"]

    frame(6, 10)
    frame(7, 60)
    frame(8, 60)
    result = frame(9, 60)
    assert result.score == 35 and result.confirmation == "confirmed"
    assert [e["event_type"] for e in events[2:]] == ["ZONE_EXIT", "ZONE_ENTRY", "INTRUSION"]
    assert events[-1]["confirmation"] == "debounce_confirmed"


def test_line_contact_remembers_skipped_frames_until_side_is_resolved():
    detector = Detector()
    events = []
    engine = LiveEngine(detector, Tracker(), None, event_sink=lambda k, e: events.append(e))
    engine.apply_fence(1, dict(kind="line", id="line", name="Gate", resolution=[100,100],
                               points=[[.5,0],[.5,1]]))
    for sequence, x in [(1, 20), (3, 50), (4, 50), (5, 60), (6, 60), (7, 20)]:
        detector.box = (x-5, 10, x+5, 75)
        engine.capture_sequence = sequence
        engine.process(FRAME, sequence/8)
    assert [e["confirmation"] for e in events] == ["uncertain", "observed_transition"]
    assert "decoded_frames_skipped" in events[0]["quality"]["contact_flags"]
