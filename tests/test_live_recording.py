"""Offline optional-recording checks; never opens a network camera."""
import json
import threading
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from scripts.run_live import parse_args
from trinetra.ingestion.live_recording import LiveRecorder, PacedMP4Writer, recording_metadata


def annotated(value=0):
    frame = np.full((240, 320, 3), value, dtype=np.uint8)
    cv2.rectangle(frame, (30, 60), (140, 190), (0, 0, 255), 3)
    cv2.putText(frame, "PERSON #2 0.90", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
    return frame


def test_recording_cli_default_and_independent_preview():
    assert not parse_args([]).save_video
    for mode in ("surveillance", "unified"):
        for preview in ([], ["--preview"]):
            args = parse_args(["--mode", mode, "--save-video"] + preview)
            assert args.save_video and args.preview == bool(preview)
            assert args.video_fps == 20
    with pytest.raises(SystemExit):
        parse_args(["--video-fps", "61"])


def test_zero_frames_does_not_create_invalid_mp4(tmp_path):
    path = tmp_path / "annotated_live.mp4"
    result = PacedMP4Writer(path, 20).finish(0)
    assert result["status"] == "no_frames" and result["written_frames"] == 0
    assert not path.exists() and not result["errors"]


def test_timestamp_pacing_with_irregular_annotations_and_early_end(tmp_path):
    path = tmp_path / "annotated_live.mp4"
    writer = PacedMP4Writer(path, 10)
    writer.accept(annotated(10), .05)
    writer.accept(annotated(70), .42)
    writer.accept(annotated(120), .45)  # Update faster than encoded ticks.
    result = writer.finish(.75)
    assert result["finalized"] and result["written_frames"] == 8
    assert result["decoded_frames"] == 8 and result["duration_seconds"] == .8
    assert result["held_frame_writes"] > 0 and not result["errors"]
    assert result["output_path"] == str(path) and result["resolution"] == [320,240]
    assert result["file_size_bytes"] == path.stat().st_size > 0
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        assert ok
        # Compression-tolerant check: actual annotated red box survives encoding.
        assert frame[100,30,2] > frame[100,30,0] + 80
    finally:
        cap.release()


def test_immediate_stop_after_one_annotation_still_finalizes(tmp_path):
    writer = PacedMP4Writer(tmp_path / "annotated_live.mp4", 20)
    writer.accept(annotated(), 0)
    result = writer.finish(0)
    assert result["written_frames"] == result["decoded_frames"] == 1
    assert result["finalized"]


@pytest.mark.parametrize("failure", ["open", "write", "silent"])
def test_writer_failures_are_reported_and_released(tmp_path, monkeypatch, failure):
    encoder = MagicMock()
    encoder.isOpened.return_value = failure != "open"
    if failure == "write":
        encoder.write.side_effect = RuntimeError("private encoder details")
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: encoder)
    writer = PacedMP4Writer(tmp_path / "annotated_live.mp4", 20)
    writer.accept(annotated(), .1)
    result = writer.finish(.5)
    assert result["errors"] and not result["finalized"]
    assert "private" not in json.dumps(result)
    encoder.release.assert_called_once()


def test_existing_output_is_never_overwritten(tmp_path):
    path = tmp_path / "annotated_live.mp4"
    path.write_bytes(b"existing recording")
    writer = PacedMP4Writer(path, 20)
    writer.accept(annotated(), .1)
    assert "output_already_exists" in writer.finish(.5)["errors"]
    assert path.read_bytes() == b"existing recording"


@pytest.mark.parametrize("with_frames", [True,False])
def test_real_recorder_process_finalizes_and_reopens(tmp_path, with_frames):
    recorder = LiveRecorder(tmp_path, fps=10)
    if with_frames:
        for stamp in (0, .2, .7):
            recorder.submit(annotated(), stamp)
    info = recorder.close(1.0 if with_frames else 0.0)
    assert info["output_path"] == str(tmp_path / "annotated_live.mp4")
    if not with_frames:
        assert info["status"] == "no_frames" and not recorder.path.exists()
        return
    assert info["finalized"] and info["written_frames"] == info["decoded_frames"] == 10
    assert info["duration_seconds"] == 1
    assert info["input_frames"] == 3
    assert not info["errors"]


def test_blocked_writer_shutdown_is_bounded(tmp_path, monkeypatch):
    import subprocess
    import trinetra.ingestion.live_recording as module
    recorder = LiveRecorder.__new__(LiveRecorder)
    recorder.path = tmp_path / "annotated_live.mp4"
    recorder.info = recording_metadata(True, recorder.path, 20)
    recorder.frames = MagicMock(received=2, dropped=1)
    recorder.process = MagicMock()
    recorder.process.wait.side_effect = subprocess.TimeoutExpired("writer", 1)
    recorder.thread = MagicMock()
    stopped = MagicMock()
    monkeypatch.setattr(module, "stop_process", stopped)
    result = recorder.close(1, timeout=.1)
    stopped.assert_called_once_with(recorder.process)
    assert result["errors"] == ["writer_shutdown_timeout_mp4_may_be_incomplete"]
    assert not result["finalized"]


@pytest.mark.parametrize("save,preview,termination", [
    (False,False,"duration"),(False,True,"duration"),(True,False,"duration"),(True,True,"duration"),
    (True,True,"preview"),(True,False,"requested"),(True,False,"writer_failure")])
def test_runtime_records_only_annotations_and_preview_is_independent(tmp_path, monkeypatch, save, preview, termination):
    from trinetra.engine import live_runtime
    from trinetra.ingestion.live_transport import LatestFrame
    clock = [0.0]
    monkeypatch.setattr(live_runtime.time, "perf_counter", lambda: clock[0])
    config = vars(parse_args(["--mode", "surveillance", "--seconds", "1"]
                            + (["--save-video"] if save else []) + (["--preview"] if preview else [])))
    config.update(output_dir=str(tmp_path), url="rtsp://user:secret@camera/live")
    raw, output = np.zeros((240,320,3), dtype=np.uint8), annotated()
    class Frames:
        closed=False
        received=0
        dropped=0
        def get(self, timeout):
            clock[0] += .5
            if not self.received:
                self.received = 1
                return {"captured_at": clock[0]}, raw
    class Capture:
        def __init__(self, *args): self.frames=Frames()
        def close(self): pass
    class Engine:
        frames=0
        anpr=None
        anpr_errors=0
        def process(self, frame, *args):
            assert frame is raw
            self.frames+=1
            if termination == "requested":
                (tmp_path / "stop.request").touch()
            return output
        def summary(self): return {"frames_processed":self.frames}
    class Monitor:
        def close(self): return {}
    viewer = MagicMock()
    viewer.ready.wait.return_value = True
    viewer.process.poll.return_value = None
    if termination == "preview":
        viewer.process.poll.side_effect = [None,0]
        viewer.process.returncode = 0
    viewer.frames.dropped = 0
    sink = MagicMock()
    sink.close.return_value = dict(recording_metadata(True, tmp_path/"annotated_live.mp4", 20),
                                   finalized=True, status="saved")
    factory = MagicMock(return_value=sink)
    if termination == "writer_failure":
        factory.side_effect = RuntimeError("private writer detail")
    monkeypatch.setattr(live_runtime,"LiveCapture",Capture)
    monkeypatch.setattr(live_runtime,"ResourceMonitor",Monitor)
    monkeypatch.setattr(live_runtime,"build_engine",lambda *args:Engine())
    monkeypatch.setattr(live_runtime,"LivePreview",lambda *args:viewer)
    monkeypatch.setattr(live_runtime,"LiveRecorder",factory)
    assert live_runtime.run_session(config) == (1 if termination in ("requested","writer_failure") else 0)
    result = json.loads((tmp_path/"summary.json").read_text())
    assert result["recording"] == save and result["video"]["enabled"] == save
    assert "secret" not in json.dumps(result)
    if termination == "writer_failure":
        assert result["degraded"] and result["video"]["errors"] == ["writer_startup_failed"]
        assert result["frames_processed"] == 1
    elif save:
        factory.assert_called_once_with(str(tmp_path),20)
        assert sink.submit.call_args.args[0] is output
        assert sink.close.call_args.args[0] == (0 if termination in ("preview","requested") else 1)
    else:
        factory.assert_not_called()
    assert viewer.show.call_count == int(preview)


def test_resolution_change_keeps_fixed_encoder_dimensions(tmp_path):
    writer = PacedMP4Writer(tmp_path / "annotated_live.mp4", 10)
    writer.accept(np.zeros((241,319,3), dtype=np.uint8), 0)
    writer.accept(annotated(), .1)
    info = writer.finish(.2)
    assert info["resolution"] == [320,242]
    assert info["decoded_frames"] == 2 and info["finalized"]
