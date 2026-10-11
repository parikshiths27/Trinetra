"""Offline checks for the standalone probe. Never opens a real network source."""

import json
import subprocess
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

import test_rtsp as probe


def configuration(**overrides):
    values = dict(url="rtsp://user:secret@invalid.example/live?token=private",
                  preview=False, seconds=0.05, max_frames=3,
                  open_timeout_ms=1, read_timeout_ms=1)
    values.update(overrides)
    return values


class FakeCapture:
    def __init__(self, fail_read=False):
        self.released = False
        self.fail_read = fail_read

    def open(self, *args):
        self.open_args = args
        return True

    def isOpened(self):
        return True

    def read(self):
        if self.fail_read:
            return False, None
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


def fake_cv(cap):
    return SimpleNamespace(VideoCapture=lambda: cap, CAP_FFMPEG=1900,
                           CAP_PROP_OPEN_TIMEOUT_MSEC=53, CAP_PROP_READ_TIMEOUT_MSEC=54,
                           getBuildInformation=lambda: "  GUI: NONE",
                           destroyAllWindows=lambda: None)


def test_env_url_and_cli_precedence(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://host/stream")
    assert probe.parse_args([]).url == "rtsp://host/stream"
    assert probe.parse_args(["--url", "rtsps://other/stream"]).url == "rtsps://other/stream"


@pytest.mark.parametrize("args", [
    ["--url", "https://user:secret@host/stream"],
    ["--url", "rtsp://host:wrong/secret"],
    ["--seconds", "rtsp://user:secret@host/stream"],
    ["--seconds", "nan"], ["--seconds", "inf"], ["--max-frames", "0"],
    ["--unknown", "rtsp://user:secret@host/stream"],
])
def test_invalid_arguments_do_not_echo_secrets(args, capsys, monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://user:secret@host/stream")
    with pytest.raises(SystemExit) as error:
        probe.parse_args(args)
    assert error.value.code == 2
    output = capsys.readouterr()
    assert "secret" not in output.err + output.out
    assert "rtsp://" not in output.err + output.out


def test_headless_frame_limit_and_timeouts_release_capture():
    cap = FakeCapture()
    result = probe.receive(configuration(seconds=10), fake_cv(cap))
    assert result["ok"] and result["frames"] == 3
    assert result["resolutions"] == [[64, 48]]
    assert result["receiving_fps"] > 0
    assert result["stop"] == "frame_limit"
    assert cap.open_args[1:] == (1900, [53, 1, 54, 1])
    assert cap.released


def test_failed_read_is_not_success_and_releases():
    cap = FakeCapture(fail_read=True)
    result = probe.receive(configuration(), fake_cv(cap))
    assert not result["ok"] and result["frames"] == 0
    assert result["stop"] == "read_failed_or_timed_out"
    assert cap.released


def test_duration_limit_and_measured_fps(monkeypatch):
    ticks = iter([0.0, 0.1, 0.1, 0.1, 0.2, 0.4, 0.4])
    monkeypatch.setattr(probe.time, "perf_counter", lambda: next(ticks))
    cap = FakeCapture()
    result = probe.receive(configuration(seconds=0.2), fake_cv(cap))
    assert result["ok"] and result["frames"] == 1
    assert result["stop"] == "duration_limit"
    assert result["elapsed_seconds"] == 0.3
    assert result["receiving_fps"] == 3.33
    assert cap.released


def test_preview_quit_releases_window_and_capture():
    cap = FakeCapture()
    cv = fake_cv(cap)
    calls = []
    cv.getBuildInformation = lambda: "GUI: WIN32"
    cv.WINDOW_NORMAL = 0
    cv.namedWindow = lambda *args: calls.append("created")
    cv.imshow = lambda *args: calls.append("displayed")
    cv.waitKey = lambda *args: ord("q")
    cv.destroyAllWindows = lambda: calls.append("destroyed")
    result = probe.receive(configuration(preview=True), cv)
    assert result["ok"] and result["stop"] == "preview_closed"
    assert cap.released and calls == ["created", "displayed", "destroyed"]


def test_exception_does_not_leak_url_and_releases():
    cap = FakeCapture()

    def fail(*args):
        raise RuntimeError(configuration()["url"])

    cap.open = fail
    result = probe.receive(configuration(), fake_cv(cap))
    assert result["stop"] == "open_failed" and not result["ok"]
    assert "secret" not in json.dumps(result)
    assert cap.released


def test_preview_rejected_before_connection_when_gui_missing():
    cap = FakeCapture()
    result = probe.receive(configuration(preview=True), fake_cv(cap))
    assert result["stop"] == "gui_unavailable_use_headless"
    assert not hasattr(cap, "open_args")


def test_worker_suppresses_native_and_python_logs(tmp_path, monkeypatch, capsys):
    # An actual subprocess imports this fake module. Its descriptor-level logs
    # simulate a native decoder exposing credentials. No socket is ever opened.
    (tmp_path / "cv2.py").write_text(textwrap.dedent('''
        import os
        from types import SimpleNamespace
        CAP_FFMPEG = 1900
        CAP_PROP_OPEN_TIMEOUT_MSEC = 53
        CAP_PROP_READ_TIMEOUT_MSEC = 54
        class VideoCapture:
            def open(self, url, *args):
                print(url, flush=True)
                os.write(1, url.encode())
                os.write(2, url.encode())
                return True
            def isOpened(self): return True
            def read(self): return True, SimpleNamespace(size=12, shape=(2, 2, 3))
            def release(self): pass
    '''), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    config = configuration(seconds=2)
    result, code = probe.run_probe(config)
    assert code == 0 and result["frames"] == 3
    assert "secret" not in json.dumps(result)
    captured = capsys.readouterr()
    assert "secret" not in captured.out + captured.err


def test_hard_deadline_kills_and_reaps_stuck_worker(monkeypatch):
    class StuckProcess:
        returncode = None
        killed = False

        def communicate(self, *args, **kwargs):
            if not self.killed:
                raise subprocess.TimeoutExpired("worker", 1)
            self.returncode = -9
            return "", None

        def poll(self): return self.returncode
        def kill(self): self.killed = True

    child = StuckProcess()
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **kw: child)
    result, code = probe.run_probe(configuration())
    assert code == 124 and result["stop"] == "hard_deadline_worker_stalled"
    assert child.killed and child.returncode == -9
