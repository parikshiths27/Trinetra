"""Offline connection lifecycle regression tests, without cameras or sleeps."""
import io
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.live_io import capture_stream
from scripts.run_live import parse_args
from trinetra.ingestion.live_transport import LiveCapture, LatestFrame, receive_packet


def packets(channel):
    channel.seek(0)
    result = []
    while True:
        try:
            result.append(receive_packet(channel))
        except EOFError:
            return result


def config(**changes):
    return dict(url="rtsp://user:private@camera/live", open_timeout_ms=20000,
                read_timeout_ms=5000, first_frame_timeout_ms=15000, capture_retries=0,
                retry_delay_seconds=.001, **changes)


def test_slow_open_and_delayed_first_frame_have_separate_diagnostics():
    clock = [0.0]
    source = Mock()
    def read():
        clock[0] += 3.55
        if source.read.call_count == 1:
            return True, np.zeros((4, 5, 3), dtype=np.uint8)
        return False, None
    source.read.side_effect = read
    def factory(*args, **kwargs):
        clock[0] += 10.11
        assert kwargs["read_timeout_ms"] == 15000
        assert kwargs["probe_resolution"] is False
        return source
    output = io.BytesIO()
    capture_stream(config(), output, threading.Event(), factory, lambda: clock[0])
    metadata = [m for m, _ in packets(output)]
    assert metadata[1]["open_seconds"] == 10.11
    assert metadata[2]["first_frame_seconds"] == 3.55
    assert metadata[-1]["status"] == "read_failed"
    source.release.assert_called_once()


@pytest.mark.parametrize("failure", ["open", "first_frame", "read"])
def test_failures_are_distinct_and_never_serialize_exception_text(failure):
    source = Mock()
    source.read.side_effect = ([ (True, np.zeros((4, 5, 3), dtype=np.uint8)) ] if failure == "read" else []) + [RuntimeError("private URL")]
    factory = Mock(return_value=source)
    if failure == "open":
        factory.side_effect = ConnectionError("private URL")
    output = io.BytesIO()
    capture_stream(config(), output, threading.Event(), factory)
    result = packets(output)
    assert result[-1][0]["status"] == failure + "_failed"
    assert b"private" not in output.getvalue()


def test_retries_release_connection_before_opening_another():
    output, source = io.BytesIO(), Mock()
    source.read.return_value = False, None
    def factory(*args, **kwargs):
        if factory_mock.call_count > 1:
            assert source.release.call_count == factory_mock.call_count - 1
        return source
    factory_mock = Mock(side_effect=factory)
    settings = config()
    settings["capture_retries"] = 2
    capture_stream(settings, output, threading.Event(), factory_mock)
    assert factory_mock.call_count == source.release.call_count == 3
    assert packets(output)[-1][0]["status"] == "first_frame_failed"


def test_cancellation_opens_no_camera():
    stopped, output, factory = threading.Event(), io.BytesIO(), Mock()
    stopped.set()
    capture_stream(config(), output, stopped, factory)
    factory.assert_not_called()
    assert packets(output)[0][0]["status"] == "cancelled"


@pytest.mark.parametrize("status,expected", [("starting", "worker_crashed"), ("streaming", "worker_crashed"),
    ("first_frame_failed", "first_frame_failed"), ("open_failed", "open_failed")])
def test_unexpected_worker_eof_preserves_terminal_failure(status, expected):
    from collections import deque
    capture = LiveCapture.__new__(LiveCapture)
    capture.process = Mock(stdout=io.BytesIO())
    capture.frames, capture.status = LatestFrame(), status
    capture.diagnostics, capture.closing = deque(maxlen=32), False
    capture._drain()
    assert capture.frames.closed and capture.status == expected


def test_close_bounds_stalled_worker_cleanup():
    import subprocess
    capture = LiveCapture.__new__(LiveCapture)
    capture.process, capture.thread, capture.frames = Mock(), Mock(), LatestFrame()
    capture.process.wait.side_effect = [subprocess.TimeoutExpired("worker", 3), None]
    capture.process.poll.return_value = None
    capture.close()
    capture.process.terminate.assert_called_once()
    capture.process.stdin.close.assert_called_once()
    assert capture.frames.closed and capture.closing


def test_default_timeouts_accommodate_reported_camera_startup():
    args = parse_args([])
    assert args.open_timeout_ms > 10110
    assert args.first_frame_timeout_ms > 3550
    assert args.read_timeout_ms >= 5000


@pytest.mark.parametrize("stage,expected", [("opening", "open_deadline"), ("opened", "first_frame_deadline")])
def test_supervisor_bounds_open_and_first_frame_hangs(tmp_path, monkeypatch, stage, expected):
    import json
    from trinetra.engine import live_runtime
    clock = [0.0]
    closed = []
    monkeypatch.setattr(live_runtime.time, "perf_counter", lambda: clock[0])
    settings = vars(parse_args(["--mode", "surveillance", "--open-timeout-ms", "1000", "--first-frame-timeout-ms", "1000"]))
    settings.update(output_dir=str(tmp_path), url="rtsp://private@camera/live")
    class Frames:
        closed = False
        received = dropped = 0
        def get(self, timeout):
            clock[0] += .5
    class Capture:
        status = stage
        status_at = 0
        def __init__(self, *args): self.frames = Frames()
        def close(self): closed.append(True)
    engine = Mock(anpr=None, anpr_errors=0, frames=0)
    engine.summary.return_value = {"frames_processed": 0}
    engine.security = None
    monitor = Mock()
    monitor.close.return_value = {}
    monkeypatch.setattr(live_runtime, "LiveCapture", Capture)
    monkeypatch.setattr(live_runtime, "ResourceMonitor", lambda: monitor)
    monkeypatch.setattr(live_runtime, "build_engine", lambda *args: engine)
    assert live_runtime.run_session(settings) == 1
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["stop_reason"] == expected and closed == [True]
    assert clock[0] < 5


@pytest.mark.parametrize("first,expected", [(True, "first_frame_timeout"), (False, "read_stall")])
def test_worker_reports_timed_out_reads(first, expected):
    clock, source = [0.0], Mock()
    def read():
        if source.read.call_count == 1 and not first:
            return True, np.zeros((4, 5, 3), dtype=np.uint8)
        clock[0] += 16
        return False, None
    source.read.side_effect = read
    output = io.BytesIO()
    capture_stream(config(), output, threading.Event(), Mock(return_value=source), lambda: clock[0])
    assert packets(output)[-1][0]["status"] == expected
