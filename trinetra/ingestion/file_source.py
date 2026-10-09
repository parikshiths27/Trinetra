import os
from typing import Optional, Tuple
import cv2
import numpy as np
from trinetra.ingestion.base import VideoSource


class FileVideoSource(VideoSource):
    """VideoSource implementation for recorded video files (MP4, AVI, MKV, etc.)."""

    def __init__(self, file_path: str):
        self.file_path = file_path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Video file not found: '{file_path}'")

        if not os.path.isfile(file_path):
            raise ValueError(f"Path is not a valid file: '{file_path}'")

        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            raise IOError(f"OpenCV failed to open video file: '{file_path}'. Check codec support.")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps <= 0 or np.isnan(self.fps):
            # Fallback to standard 25.0 if file metadata has corrupt FPS
            self.fps = 25.0

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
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

    def get_total_frames(self) -> int:
        return self.total_frames

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()
