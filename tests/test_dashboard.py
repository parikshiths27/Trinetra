"""Local-only dashboard contract and frame bridge checks. No camera or gallery access."""
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from trinetra.dashboard.server import DashboardServer
from trinetra.dashboard.session import event_view, run_worker, source_url

CONFIG = {"risk": False, "seconds": 30, "monitoring_mode": "detection-only"}


@pytest.fixture
def server():
    with DashboardServer(0, CONFIG) as app:
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:
            yield app, f"http://127.0.0.1:{app.server_port}"
        finally:
            app.shutdown()
            thread.join()


def test_disconnected_ui_and_control_boundary(server):
    app, url = server
    page = urlopen(url).read().decode()
    assert 'id="video"' in page and 'id="faces"' in page and 'id="control"' in page
    assert urlopen(url + "/monitor.js").status == 200
    status = json.load(urlopen(url + "/api/status"))
    assert status["state"] == "Disconnected" and not status["faceEnabled"]
    assert status["tracks"] == [] and status["frames"] is None
    assert "source" not in status and "url" not in status
    for path, origin, body, expected in (
        ("/api/connect", "https://other.example", b"{}", 403),
        ("/api/connect", url, b'{"source":"file:///private"}', 400),
        ("/api/connect", url, b'{"source":"rtsp://host","faceConsent":"yes"}', 400),
        ("/api/disconnect", url, b"{", 400),
    ):
        req = Request(url + path, data=body, headers={"Content-Type":"application/json", "Origin":origin})
        with pytest.raises(HTTPError) as failure:
            urlopen(req)
        assert failure.value.code == expected
    for path, expected in ("/api/stream?old", 409), ("/data/faces/gallery.json", 404):
        with pytest.raises(HTTPError) as failure:
            urlopen(url + path)
        assert failure.value.code == expected
    with pytest.raises(HTTPError) as failure:
        urlopen(Request(url, headers={"Host":"external.invalid"}))
    assert failure.value.code == 403


def test_private_field_filter_and_source_validation():
    assert source_url("rtsps://user:pass@phone:8554/live").startswith("rtsps:")
    for source in ("rtsp://", "rtsp://host:0", "rtsp://host:bad", "rtsp://a b"):
        with pytest.raises(ValueError):
            source_url(source)
    event = {"event_type":"FACE_OBSERVATION", "track_id":12, "status":"rejected",
             "label":"private_candidate", "embedding":[123], "quality":{}, "similarity":.4}
    view = event_view("face", event)
    assert view["label"] == "Unknown" and view["track"] == 12
    assert set(view) == {"kind","type","at","track","label","status"}


def test_annotated_jpeg_reaches_http_with_its_tracks(server, monkeypatch):
    import trinetra.engine.live_runtime as runtime
    app, url = server
    image = np.zeros((100, 180, 3), dtype=np.uint8)
    cv2.rectangle(image, (25, 25), (85, 85), (0, 230, 70), 3)
    observation = {"status":"possible_match", "label":"test_id", "embedding":[0.1]}
    from trinetra.engine.live import RunningMetric
    engine = SimpleNamespace(metrics={k: RunningMetric() for k in ("jpeg_encode_ms", "dashboard_pipe_ms")}, frames=1, detector_observations=2, logger=SimpleNamespace(total_events=0),
        current_tracks=[{"track_id":8, "class_name":"person", "confidence":.75}],
        security=SimpleNamespace(face_cache={8:observation}, faces=SimpleNamespace(gallery_unavailable=False)))
    def emit(config, on_frame, on_event):
        on_event("face", dict(observation, event_type="FACE_OBSERVATION", track_id=8))
        on_frame(image, engine, 3)
        return 0
    monkeypatch.setattr(runtime, "run_session", emit)
    pipe = io.BytesIO()
    assert run_worker({}, pipe) == 0
    pipe.seek(0)
    session = app.session
    session.directory = Path("test")
    session.worker = SimpleNamespace(stdout=pipe)
    try:
        session.read_worker(session.worker)
        s = json.load(urlopen(url + "/api/status"))
        assert s["state"] == "Live" and s["dropped"] == 3 and s["detected"] == 2
        assert s["tracks"][0]["face"] == {"status":"possible_match","label":"test_id"}
        assert "embedding" not in json.dumps(s)
        with urlopen(url + "/api/stream?test", timeout=2) as stream:
            assert stream.headers.get_content_type() == "multipart/x-mixed-replace"
            assert stream.readline().strip() == b"--trinetra"
            assert stream.readline().strip() == b"Content-Type: image/jpeg"
            size = int(stream.readline().split(b":")[1])
            assert stream.readline() == b"\r\n"
            jpeg = cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), cv2.IMREAD_COLOR)
            assert jpeg.shape == image.shape and jpeg[25, 40, 1] > 180
        session.last_received = time.monotonic() - 6
        assert session.snapshot()["state"] == "Connecting" and session.snapshot()["tracks"] == []
    finally:
        with session.changed:
            session.worker = None
            session.changed.notify_all()


def test_worker_tags_events_with_applied_fence_revision_and_tracking_epoch(tmp_path, monkeypatch):
    import sqlite3
    import trinetra.engine.live_runtime as runtime

    db = tmp_path / "fences.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE selections(session,revision,fence)")
        connection.execute("INSERT INTO selections VALUES ('run', 2, 'null')")
    def replay(config, on_frame, on_event, before_frame):
        engine = SimpleNamespace(fence_revision=0)
        engine.apply_fence = lambda revision, fence: setattr(engine, "fence_revision", revision)
        crossing = dict(event_type="ZONE_ENTRY", track_id=1, observed_at=0, time_base="video_seconds")
        on_event("crossing", crossing)
        before_frame(engine)
        on_event("crossing", crossing)
        on_event("status", dict(event_type="TRACKING_RESET", epoch=1, reason="observation_gap"))
        on_event("crossing", crossing)

    monkeypatch.setattr(runtime, "run_session", replay)
    pipe = io.BytesIO()
    run_worker(dict(fence_db=str(db), output_dir=str(tmp_path / "run")), pipe)
    events = [json.loads(line)["event"] for line in pipe.getvalue().splitlines()]
    assert [(e["epoch"], e["fence_revision"]) for e in events] == [(0, 0), (0, 2), (1, 2), (1, 2)]
    assert all("timestamp" not in e for e in events)
    assert "observed_at" not in events[2]


@pytest.mark.parametrize("reason,opening_timeout", [("open_timeout", True), ("models_failed", False)])
def test_failure_message_distinguishes_camera_open_from_model_setup(tmp_path, reason, opening_timeout):
    from unittest.mock import Mock
    from trinetra.dashboard.session import Session

    (tmp_path / "summary.json").write_text(json.dumps({"stop_reason": reason}), encoding="utf-8")
    session = Session(CONFIG)
    process = Mock(stdout=io.BytesIO())
    process.poll.return_value = 1
    session.supervise(process, tmp_path)
    assert session.state == "Error"
    assert ("OpenCV timed out opening the stream" in session.message) == opening_timeout
    assert ("Local detector setup failed" in session.message) != opening_timeout
