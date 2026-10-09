"""Unit tests for ANPR OCR result model and provider interface."""

import numpy as np
import pytest

from trinetra.anpr.models import OCRResult
from trinetra.anpr.providers.ocr_provider import OCRProvider


# ---------------------------------------------------------------------------
# Mock OCR provider
# ---------------------------------------------------------------------------


class MockOCRProvider(OCRProvider):
    """Returns pre-configured OCR results for testing."""

    def __init__(self, raw_text="", confidence=None):
        self._raw_text = raw_text
        self._confidence = confidence

    def read(self, image):
        return OCRResult(
            raw_text=self._raw_text,
            confidence=self._confidence,
        )


# ---------------------------------------------------------------------------
# Tests: OCR result model
# ---------------------------------------------------------------------------


class TestOCRResultModel:
    """Verify OCRResult construction and field defaults."""

    def test_basic_result(self):
        result = OCRResult(raw_text="KA 01 AB 1234", confidence=0.88)
        assert result.raw_text == "KA 01 AB 1234"
        assert result.confidence == 0.88
        assert result.normalized_text == ""
        assert result.char_confidences is None

    def test_empty_result(self):
        result = OCRResult(raw_text="")
        assert result.raw_text == ""
        assert result.confidence is None

    def test_result_with_char_confidences(self):
        result = OCRResult(
            raw_text="AB12",
            confidence=0.9,
            char_confidences=[0.95, 0.88, 0.92, 0.87],
        )
        assert len(result.char_confidences) == 4

    def test_normalized_text_is_mutable(self):
        result = OCRResult(raw_text="KA 01 AB 1234")
        result.normalized_text = "KA01AB1234"
        assert result.normalized_text == "KA01AB1234"


# ---------------------------------------------------------------------------
# Tests: OCR provider interface
# ---------------------------------------------------------------------------


class TestOCRProvider:
    """Verify the mock OCR provider satisfies the interface."""

    def test_provider_returns_result(self):
        provider = MockOCRProvider(raw_text="MH 12 DE 1433", confidence=0.92)
        image = np.zeros((50, 150, 3), dtype=np.uint8)
        result = provider.read(image)
        assert result.raw_text == "MH 12 DE 1433"
        assert result.confidence == 0.92

    def test_empty_provider(self):
        provider = MockOCRProvider(raw_text="", confidence=0.0)
        image = np.zeros((50, 150, 3), dtype=np.uint8)
        result = provider.read(image)
        assert result.raw_text == ""
        assert result.confidence == 0.0

    def test_provider_is_abstract(self):
        """OCRProvider cannot be instantiated directly."""
        with pytest.raises(TypeError):
            OCRProvider()
