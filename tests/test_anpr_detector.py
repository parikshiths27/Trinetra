"""Unit tests for ANPR plate detector abstractions and bbox clamping."""

import numpy as np
import pytest

from trinetra.anpr.models import PlateDetection
from trinetra.anpr.processor import ANPRProcessor
from trinetra.anpr.providers.detector_provider import PlateDetector


# ---------------------------------------------------------------------------
# Mock detector for unit testing (no model download required)
# ---------------------------------------------------------------------------


class MockPlateDetector(PlateDetector):
    """Returns pre-configured detections for testing."""

    def __init__(self, detections=None):
        self._detections = detections or []

    def detect(self, image):
        return self._detections


# ---------------------------------------------------------------------------
# Tests: bbox clamping
# ---------------------------------------------------------------------------


class TestBboxClamping:
    """Verify that clamp_bbox correctly handles edge cases."""

    def test_valid_bbox_no_clamp_needed(self):
        result = ANPRProcessor.clamp_bbox((10, 20, 100, 80), 480, 640)
        assert result == (10, 20, 100, 80)

    def test_bbox_exceeding_image_dimensions(self):
        result = ANPRProcessor.clamp_bbox((500, 400, 700, 600), 480, 640)
        assert result == (500, 400, 640, 480)

    def test_bbox_with_negative_coordinates(self):
        result = ANPRProcessor.clamp_bbox((-10, -5, 100, 80), 480, 640)
        assert result == (0, 0, 100, 80)

    def test_zero_width_bbox_returns_none(self):
        result = ANPRProcessor.clamp_bbox((50, 20, 50, 80), 480, 640)
        assert result is None

    def test_zero_height_bbox_returns_none(self):
        result = ANPRProcessor.clamp_bbox((10, 50, 100, 50), 480, 640)
        assert result is None

    def test_inverted_bbox_returns_none(self):
        result = ANPRProcessor.clamp_bbox((100, 80, 10, 20), 480, 640)
        assert result is None

    def test_bbox_fully_outside_image_returns_none(self):
        result = ANPRProcessor.clamp_bbox((700, 500, 800, 600), 480, 640)
        assert result is None

    def test_bbox_at_exact_image_boundary(self):
        result = ANPRProcessor.clamp_bbox((0, 0, 640, 480), 480, 640)
        assert result == (0, 0, 640, 480)


# ---------------------------------------------------------------------------
# Tests: plate crop extraction
# ---------------------------------------------------------------------------


class TestPlateCropExtraction:
    """Verify safe crop extraction from detected plates."""

    def _make_processor(self):
        from trinetra.anpr.providers.ocr_provider import OCRProvider
        from trinetra.anpr.models import OCRResult

        class DummyOCR(OCRProvider):
            def read(self, image):
                return OCRResult(raw_text="")

        return ANPRProcessor(
            detector=MockPlateDetector(),
            ocr=DummyOCR(),
            save_crops=False,
        )

    def test_valid_crop(self):
        proc = self._make_processor()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        det = PlateDetection(bbox=(10, 20, 100, 80), confidence=0.9)
        crop = proc.crop_plate(image, det, source_id="test")
        assert crop is not None
        assert crop.bbox == (10, 20, 100, 80)
        assert crop.image.shape == (60, 90, 3)
        assert crop.confidence == 0.9

    def test_crop_with_clamped_bbox(self):
        proc = self._make_processor()
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        det = PlateDetection(bbox=(80, 80, 150, 150), confidence=0.7)
        crop = proc.crop_plate(image, det)
        assert crop is not None
        assert crop.bbox == (80, 80, 100, 100)
        assert crop.image.shape == (20, 20, 3)

    def test_crop_with_invalid_bbox_returns_none(self):
        proc = self._make_processor()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        det = PlateDetection(bbox=(100, 80, 10, 20), confidence=0.8)
        crop = proc.crop_plate(image, det)
        assert crop is None

    def test_crop_preserves_source_id(self):
        proc = self._make_processor()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        det = PlateDetection(bbox=(10, 10, 50, 50), confidence=0.6)
        crop = proc.crop_plate(image, det, source_id="frame_42")
        assert crop is not None
        assert crop.source_id == "frame_42"

    def test_crop_does_not_modify_original(self):
        proc = self._make_processor()
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[10:50, 10:50] = 128
        original_copy = image.copy()
        det = PlateDetection(bbox=(10, 10, 50, 50), confidence=0.5)
        crop = proc.crop_plate(image, det)
        assert crop is not None
        # Modify crop and verify original is untouched
        crop.image[:] = 255
        assert np.array_equal(image, original_copy)


# ---------------------------------------------------------------------------
# Tests: multiple plate detections
# ---------------------------------------------------------------------------


class TestMultiplePlateDetections:
    """Verify processing of multiple plates in a single image."""

    def test_multiple_detections(self):
        from trinetra.anpr.providers.ocr_provider import OCRProvider
        from trinetra.anpr.models import OCRResult

        class FixedOCR(OCRProvider):
            def read(self, image):
                return OCRResult(raw_text="AB 12 CD 3456", confidence=0.85)

        detections = [
            PlateDetection(bbox=(10, 10, 100, 50), confidence=0.9),
            PlateDetection(bbox=(200, 100, 350, 150), confidence=0.75),
        ]
        detector = MockPlateDetector(detections)
        proc = ANPRProcessor(detector=detector, ocr=FixedOCR())

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = proc.process_image(image, source_id="multi_test", frame_id=5)

        assert len(results) == 2
        for r in results:
            assert r.source_id == "multi_test"
            assert r.frame_id == 5
            assert r.normalized_text == "AB12CD3456"
            assert r.track_id is None
