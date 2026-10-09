from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class VideoSource(ABC):
    """Abstract base class for all TRINETRA video input sources."""

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the next frame from the video source.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (success, frame)
        """
        pass

    @abstractmethod
    def release(self) -> None:
        """Release underlying video capture resources."""
        pass

    @abstractmethod
    def get_fps(self) -> float:
        """Return the frames-per-second of the source stream or file."""
        pass

    @abstractmethod
    def get_width(self) -> int:
        """Return frame width in pixels."""
        pass

    @abstractmethod
    def get_height(self) -> int:
        """Return frame height in pixels."""
        pass

    @abstractmethod
    def is_opened(self) -> bool:
        """Check if video source is successfully opened."""
        pass

    def get_total_frames(self) -> int:
        """Return total frame count if known (e.g. for files), or 0 for live streams."""
        return 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
