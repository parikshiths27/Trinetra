"""Abstract OCR provider interface.

All OCR backends must implement this interface so the ANPR processor
remains backend-agnostic.
"""

from abc import ABC, abstractmethod

import numpy as np

from trinetra.anpr.models import OCRResult


class OCRProvider(ABC):
    """Base class for OCR backends used to read plate text.

    Subclasses provide a concrete ``read`` implementation that returns
    an :class:`OCRResult` for a given plate crop image.
    """

    @abstractmethod
    def read(self, image: np.ndarray) -> OCRResult:
        """Run OCR on a cropped plate image.

        Args:
            image: BGR plate crop as a numpy array (H, W, C).

        Returns:
            :class:`OCRResult` containing raw text, confidence, etc.
        """
        ...
