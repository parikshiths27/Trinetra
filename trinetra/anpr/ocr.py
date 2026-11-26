"""EasyOCR-based OCR provider for license plate text recognition.

EasyOCR is chosen as the default provider because:
- Pure-pip install (``pip install easyocr``).
- Supports English and many Indic scripts out of the box.
- No system-level dependencies (unlike Tesseract or PaddleOCR).
- Reasonable accuracy for printed alphanumeric text on plates.

The provider is backend-agnostic from the processor's perspective;
swapping to PaddleOCR or Tesseract only requires a new provider class
implementing :class:`OCRProvider`.
"""

from typing import List, Optional

import numpy as np

from trinetra.anpr.models import OCRResult
from trinetra.anpr.providers.ocr_provider import OCRProvider


class EasyOCRProvider(OCRProvider):
    """OCR backend using the EasyOCR library.

    Args:
        languages: Language codes for EasyOCR (default: ``["en"]``).
        gpu: Whether to use GPU acceleration.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: bool = False,
        download_enabled: bool = True,
        model_directory: Optional[str] = None,
    ):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.download_enabled = download_enabled
        self.model_directory = model_directory
        self._reader = None  # Lazy initialization

    @property
    def reader(self):
        """Lazy-load the EasyOCR Reader to avoid import cost at module level."""
        if self._reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise ImportError(
                    "EasyOCR is required for the EasyOCRProvider. "
                    "Install it with: pip install easyocr"
                ) from exc
            options = dict(gpu=self.gpu, download_enabled=self.download_enabled)
            if self.model_directory:
                options["model_storage_directory"] = self.model_directory
            self._reader = easyocr.Reader(self.languages, **options)
        return self._reader

    def read(self, image: np.ndarray) -> OCRResult:
        """Run OCR on a cropped plate image.

        Args:
            image: BGR plate crop as a numpy array (H, W, C).

        Returns:
            :class:`OCRResult` with raw text and confidence.
        """
        if image is None or image.size == 0:
            return OCRResult(raw_text="", confidence=0.0)

        results = self.reader.readtext(image)

        if not results:
            return OCRResult(raw_text="", confidence=0.0)

        # Concatenate all detected text fragments
        texts = []
        confidences = []
        for _bbox, text, conf in results:
            texts.append(text)
            confidences.append(conf)

        raw_text = " ".join(texts)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return OCRResult(
            raw_text=raw_text,
            confidence=round(avg_confidence, 4),
            char_confidences=None,  # EasyOCR does not provide per-char scores
        )
