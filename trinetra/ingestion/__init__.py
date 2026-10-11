import os
import re
from trinetra.ingestion.base import VideoSource
from trinetra.ingestion.file_source import FileVideoSource
from trinetra.ingestion.rtsp_source import RTSPVideoSource, StreamVideoSource


def is_network_stream(source: str) -> bool:
    """Check if the source string represents a network stream URL."""
    s = str(source).strip().lower()
    return s.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def is_webcam_specifier(source: str) -> bool:
    """Check if the source specifies a local webcam/camera device."""
    s = str(source).strip()
    if s.isdigit():
        return True
    if re.match(r"^/dev/video\d+$", s, re.IGNORECASE):
        return True
    if s.lower() in ("webcam", "camera", "cam"):
        return True
    return False


def create_video_source(source: str, **network_options) -> VideoSource:
    """Factory creating appropriate VideoSource instance or rejecting invalid/unsupported sources.

    Args:
        source: Video file path or RTSP/HTTP stream URL.

    Returns:
        VideoSource: Concrete FileVideoSource or RTSPVideoSource instance.

    Raises:
        ValueError: If webcam input is specified, or source format is unsupported.
        FileNotFoundError: If a file path does not exist.
        ConnectionError: If network stream connection fails.
    """
    if is_webcam_specifier(source):
        raise ValueError(
            f"Input '{source}' rejected. Webcam and laptop-camera inputs are intentionally not supported in TRINETRA V0.1. "
            "Supported sources are recorded video files (.mp4, .avi, etc.) and network streams (rtsp://, http://)."
        )

    if is_network_stream(source):
        return RTSPVideoSource(source, **network_options)

    # Otherwise treated as a local video file
    return FileVideoSource(source)


__all__ = [
    "VideoSource",
    "FileVideoSource",
    "RTSPVideoSource",
    "StreamVideoSource",
    "create_video_source",
    "is_network_stream",
    "is_webcam_specifier",
]
