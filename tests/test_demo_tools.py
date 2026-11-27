from pathlib import Path
import cv2
import pytest

from scripts.create_demo_video import create_video
from scripts.benchmark_system import measure


def test_synthetic_demo_has_no_external_assets_and_is_decodable(tmp_path):
    path = create_video(tmp_path / "demo.mp4", frames=4, width=160, height=120)
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    finally:
        capture.release()
    with pytest.raises(FileExistsError):
        create_video(path)


def test_benchmark_measure_runs_requested_operations():
    calls = []
    result = measure(lambda: calls.append(True), 3)
    assert len(calls) == result["iterations"] == 3
    assert result["max_ms"] >= result["mean_ms"] >= 0
