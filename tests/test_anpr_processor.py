"""Unit tests for the ANPR processor — full integration with mocked providers."""

import json
import os
import tempfile

import numpy as np
import pytest

from trinetra.anpr.models import ANPRResult, OCRResult, PlateDetection
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.processor import ANPRProcessor
from trinetra.anpr.providers.detector_provider import PlateDetector
from trinetra.anpr.providers.ocr_provider import OCRProvider


# ---------------------------------------------------------------------------
# Mock providers
# ---------------------------------------------------------------------------


class FakePlateDetector(PlateDetector):
    """Returns configurable detections."""

    def __init__(self, detections=None):
        self._detections = detections or []

    def detect(self, image):
        return self._detections


class FakeOCRProvider(OCRProvider):
    """Returns configurable OCR results."""

    def __init__(self, raw_text="KA 01 AB 1234", confidence=0.88):
        self._raw_text = raw_text
        self._confidence = confidence

    def read(self, image):
        return OCRResult(raw_text=self._raw_text, confidence=self._confidence)


# ---------------------------------------------------------------------------
# Tests: processor integration
# ---------------------------------------------------------------------------


class TestANPRProcessorIntegration:
    """End-to-end processor tests with mocked detector and OCR."""

    def _make_processor(self, detections=None, raw_text="KA 01 AB 1234", confidence=0.88):
        return ANPRProcessor(
            detector=FakePlateDetector(detections or []),
            ocr=FakeOCRProvider(raw_text=raw_text, confidence=confidence),
        )

    def test_mode_a_standalone(self):
        """Mode A: process full image, no track_id."""
        detections = [PlateDetection(bbox=(50, 100, 200, 140), confidence=0.91)]
        proc = self._make_processor(detections)
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        results = proc.process_image(image, source_id="test_01", frame_id=120)

        assert len(results) == 1
        r = results[0]
        assert r.source_id == "test_01"
        assert r.frame_id == 120
        assert r.track_id is None
        assert r.plate_bbox == [50, 100, 200, 140]
        assert r.plate_confidence == 0.91
        assert r.raw_text == "KA 01 AB 1234"
        assert r.normalized_text == "KA01AB1234"
        assert r.ocr_confidence == 0.88

    def test_mode_b_track_integration(self):
        """Mode B: process vehicle crop with track_id."""
        detections = [PlateDetection(bbox=(10, 20, 80, 40), confidence=0.85)]
        proc = self._make_processor(detections)
        vehicle_crop = np.zeros((200, 300, 3), dtype=np.uint8)

        results = proc.process_vehicle_crop(
            vehicle_crop, track_id=17, source_id="stream_01", frame_id=500
        )

        assert len(results) == 1
        r = results[0]
        assert r.track_id == 17
        assert r.source_id == "stream_01"
        assert r.frame_id == 500
        assert r.normalized_text == "KA01AB1234"

    def test_track_id_propagation(self):
        """Track ID must propagate from input to result."""
        detections = [PlateDetection(bbox=(5, 5, 50, 30), confidence=0.7)]
        proc = self._make_processor(detections)
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        results = proc.process_vehicle_crop(image, track_id=42)
        assert results[0].track_id == 42

        results_standalone = proc.process_image(image)
        assert results_standalone[0].track_id is None

    def test_no_detections(self):
        """Empty result when no plates are detected."""
        proc = self._make_processor(detections=[])
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = proc.process_image(image)
        assert results == []

    def test_empty_ocr_result(self):
        """Processor handles empty OCR text gracefully."""
        detections = [PlateDetection(bbox=(10, 10, 100, 50), confidence=0.6)]
        proc = self._make_processor(detections, raw_text="", confidence=0.0)
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        results = proc.process_image(image, source_id="empty_ocr")
        assert len(results) == 1
        assert results[0].raw_text == ""
        assert results[0].normalized_text == ""
        assert results[0].ocr_confidence == 0.0

    def test_invalid_detection_bbox_skipped(self):
        """Detection with invalid bbox produces no result (not a crash)."""
        detections = [
            PlateDetection(bbox=(200, 100, 50, 10), confidence=0.9),  # Inverted
            PlateDetection(bbox=(10, 10, 100, 50), confidence=0.8),   # Valid
        ]
        proc = self._make_processor(detections)
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        results = proc.process_image(image)
        assert len(results) == 1
        assert results[0].plate_confidence == 0.8


# ---------------------------------------------------------------------------
# Tests: ANPRResult serialization
# ---------------------------------------------------------------------------


class TestANPRResultSerialization:
    """Verify JSON serialization of ANPRResult."""

    def test_to_dict_excludes_none(self):
        result = ANPRResult(
            source_id="test",
            frame_id=10,
            plate_bbox=[10, 20, 100, 50],
            plate_confidence=0.91,
            raw_text="KA 01 AB 1234",
            normalized_text="KA01AB1234",
            ocr_confidence=0.88,
        )
        d = result.to_dict()
        assert "track_id" not in d  # None values excluded
        assert "timestamp" not in d
        assert d["source_id"] == "test"
        assert d["plate_bbox"] == [10, 20, 100, 50]

    def test_to_dict_includes_track_id(self):
        result = ANPRResult(
            source_id="test",
            track_id=17,
            plate_bbox=[10, 20, 100, 50],
            plate_confidence=0.91,
            raw_text="KA 01 AB 1234",
            normalized_text="KA01AB1234",
        )
        d = result.to_dict()
        assert d["track_id"] == 17

    def test_to_json_is_valid(self):
        result = ANPRResult(
            source_id="json_test",
            frame_id=120,
            track_id=17,
            plate_bbox=[420, 280, 570, 330],
            plate_confidence=0.91,
            raw_text="KA 01 AB 1234",
            normalized_text="KA01AB1234",
            ocr_confidence=0.88,
        )
        json_str = result.to_json()
        parsed = json.loads(json_str)
        assert parsed["source_id"] == "json_test"
        assert parsed["plate_bbox"] == [420, 280, 570, 330]
        assert parsed["normalized_text"] == "KA01AB1234"

    def test_list_to_json(self):
        results = [
            ANPRResult(source_id="a", plate_bbox=[1, 2, 3, 4], plate_confidence=0.9,
                       raw_text="X", normalized_text="X"),
            ANPRResult(source_id="b", plate_bbox=[5, 6, 7, 8], plate_confidence=0.8,
                       raw_text="Y", normalized_text="Y"),
        ]
        json_str = ANPRResult.list_to_json(results)
        parsed = json.loads(json_str)
        assert len(parsed) == 2
        assert parsed[0]["source_id"] == "a"
        assert parsed[1]["source_id"] == "b"

    def test_json_round_trip(self):
        """Write JSON to file and read back."""
        result = ANPRResult(
            source_id="roundtrip",
            frame_id=1,
            plate_bbox=[10, 20, 30, 40],
            plate_confidence=0.95,
            raw_text="MH 12 DE 1433",
            normalized_text="MH12DE1433",
            ocr_confidence=0.90,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write(result.to_json())
            path = f.name

        try:
            with open(path, "r") as f:
                loaded = json.load(f)
            assert loaded["normalized_text"] == "MH12DE1433"
            assert loaded["plate_confidence"] == 0.95
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Tests: visualization (no-crash tests — visual correctness is manual)
# ---------------------------------------------------------------------------


class TestVisualization:
    """Verify visualization runs without errors."""

    def test_visualize_returns_annotated_copy(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        results = [
            ANPRResult(
                source_id="viz_test",
                plate_bbox=[50, 100, 200, 140],
                plate_confidence=0.91,
                raw_text="KA 01 AB 1234",
                normalized_text="KA01AB1234",
                ocr_confidence=0.88,
            )
        ]
        annotated = ANPRProcessor.visualize(image, results)
        assert annotated.shape == image.shape
        # Original must not be modified
        assert np.all(image == 0)
        # Annotated should have some non-zero pixels (drawings)
        assert np.any(annotated != 0)

    def test_visualize_empty_results(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        annotated = ANPRProcessor.visualize(image, [])
        assert annotated.shape == image.shape

    def test_visualize_saves_to_file(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        results = [
            ANPRResult(
                source_id="save_test",
                plate_bbox=[10, 10, 80, 40],
                plate_confidence=0.8,
                normalized_text="TEST1234",
            )
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "annotated.jpg")
            ANPRProcessor.visualize(image, results, output_path=out_path)
            assert os.path.exists(out_path)
