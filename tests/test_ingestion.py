import os
import pytest
from unittest.mock import patch, MagicMock
from trinetra.ingestion import (
    create_video_source,
    is_network_stream,
    is_webcam_specifier,
    FileVideoSource,
    RTSPVideoSource,
)


def test_webcam_rejection():
    """Verify webcam indices and device paths are explicitly rejected with ValueError."""
    webcam_inputs = ["0", "1", "/dev/video0", "/dev/video1", "webcam"]

    for src in webcam_inputs:
        assert is_webcam_specifier(src) is True
        with pytest.raises(ValueError) as excinfo:
            create_video_source(src)
        assert "Webcam and laptop-camera inputs are intentionally not supported" in str(excinfo.value)


def test_http_and_network_stream_routing():
    """User Change 1: HTTP/HTTPS MJPEG stream URLs (e.g. phone IP cameras)
    and RTSP URLs are accepted and routed to RTSPVideoSource / stream source,
    not rejected and not treated as local files.
    """
    stream_urls = [
        "http://192.168.1.50:8080/video",
        "https://10.0.0.12:8443/live.mjpg",
        "rtsp://192.168.1.100:554/ch0",
        "rtsps://camera.lan/stream",
    ]

    for url in stream_urls:
        assert is_network_stream(url) is True
        assert is_webcam_specifier(url) is False

        # Mock cv2.VideoCapture so test doesn't require live camera network connectivity
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = True
            mock_cap.get.side_effect = lambda prop: 30.0 if prop == 5 else (1280 if prop == 3 else 720)
            mock_cap_cls.return_value = mock_cap

            source = create_video_source(url)
            assert isinstance(source, RTSPVideoSource)
            mock_cap_cls.assert_called_with(url)


def test_missing_video_file_raises():
    """Providing a non-existent file path must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        create_video_source("data/raw/non_existent_surveillance_tape.mp4")


def test_file_video_source_reading():
    """Verify FileVideoSource accurately reads frames and attributes from test.mp4."""
    test_path = "data/raw/test.mp4"
    if not os.path.exists(test_path):
        pytest.skip(f"Test video '{test_path}' does not exist.")

    source = create_video_source(test_path)
    assert isinstance(source, FileVideoSource)
    assert source.is_opened() is True
    assert source.get_fps() > 0
    assert source.get_width() == 1280
    assert source.get_height() == 720
    assert source.get_total_frames() > 0

    ret, frame = source.read()
    assert ret is True
    assert frame is not None
    assert frame.shape == (720, 1280, 3)

    source.release()
    assert source.is_opened() is False
