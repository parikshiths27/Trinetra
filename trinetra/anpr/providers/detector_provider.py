"""Abstract plate detector interface.

All plate detector backends must implement this interface so the
ANPR processor remains backend-agnostic.
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from trinetra.anpr.models import PlateDetection


class PlateDetector(ABC):
    """Base class for license plate detection backends.

    Subclasses provide a concrete ``detect`` implementation that returns
    a list of :class:`PlateDetection` instances for a given image.
    """

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[PlateDetection]:
        """Detect license plates in an image.

        Args:
            image: BGR image as a numpy array (H, W, C).

        Returns:
            List of :class:`PlateDetection` with bounding boxes and confidences.
        """
        ...
