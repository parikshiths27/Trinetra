import re
from typing import Optional, Tuple
import cv2
import numpy as np
from trinetra.ingestion.base import VideoSource


class RTSPVideoSource(VideoSource):
    """VideoSource implementation for network streams (RTSP, RTSPS, HTTP/HTTPS MJPEG)."""

    VALID_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")

    def __init__(self, stream_url: str):
        self.stream_url = stream_url.strip()
        if not any(self.stream_url.lower().startswith(scheme) for scheme in self.VALID_SCHEMES):
            raise ValueError(
                f"Invalid stream URL '{stream_url}'. Supported schemes: {', '.join(self.VALID_SCHEMES)}"
            )

        self.cap = cv2.VideoCapture(self.stream_url)
        if not self.cap.isOpened():
            raise ConnectionError(
                f"Failed to connect to video stream at '{self.stream_url}'. "
                "Verify camera IP, network connectivity, stream credentials, and availability."
            )

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps <= 0 or np.isnan(self.fps):
            # Many live IP/RTSP streams do not report container FPS; assume standard 25.0 fps
            self.fps = 25.0

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # If resolution is 0, probe first frame
        if self.width <= 0 or self.height <= 0:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.height, self.width = frame.shape[:2]
                self._buffered_frame = frame
            else:
                self._buffered_frame = None
        else:
            self._buffered_frame = None

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._buffered_frame is not None:
            frame = self._buffered_frame
            self._buffered_frame = None
            return True, frame

        if not self.is_opened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def get_fps(self) -> float:
        return self.fps

    def get_width(self) -> int:
        return self.width

    def get_height(self) -> int:
        return self.height

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()


# Alias StreamVideoSource for generic network streams
StreamVideoSource = RTSPVideoSource
