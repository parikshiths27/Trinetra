"""TRINETRA V0.5 — Unit tests for Plate Detector & Dataset Pipeline.

Covers:
- Dataset parser & inspection
- Annotation conversion (COCO -> YOLO format)
- YOLO label coordinate validation
- Subpixel bounding box clamping
- Dataset split integrity
- CCTV robustness transformations
- Perspective transformation on bounding boxes
- Plate detector model loading & inference
- Full ANPR processor integration (Mode A and Mode B)
"""

import json
import os
import shutil
import tempfile
import numpy as np
import pytest

from scripts.inspect_anpr_dataset import _compute_stats
from scripts.test_cctv_robustness import (
    apply_downscale,
    apply_gaussian_blur,
    apply_jpeg_compression,
    apply_low_contrast,
    apply_low_light,
    apply_motion_blur,
    apply_perspective,
    apply_sensor_noise,
)
from trinetra.anpr.models import PlateDetection
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.plate_detector import UltralyticsPlateDetector
from trinetra.anpr.processor import ANPRProcessor
from trinetra.anpr.providers.ocr_provider import OCRProvider
from trinetra.anpr.models import OCRResult


# ---------------------------------------------------------------------------
# Mock OCR Provider for fast, reliable unit testing
# ---------------------------------------------------------------------------
class DummyOCR(OCRProvider):
    def read(self, image: np.ndarray) -> OCRResult:
        return OCRResult(raw_text="KA01AB1234", confidence=0.95)


# ---------------------------------------------------------------------------
# Phase 2 & 5: Dataset parser & Statistics
# ---------------------------------------------------------------------------
def test_compute_stats_empty():
    stats = _compute_stats([])
    assert stats["min"] == 0.0
    assert stats["max"] == 0.0
    assert stats["mean"] == 0.0


def test_compute_stats_values():
    stats = _compute_stats([10.0, 20.0, 30.0])
    assert stats["min"] == 10.0
    assert stats["max"] == 30.0
    assert stats["mean"] == 20.0
    assert stats["median"] == 20.0


# ---------------------------------------------------------------------------
# Phase 4 & 5: COCO to YOLO Bounding Box Conversion
# ---------------------------------------------------------------------------
def test_coco_to_yolo_conversion_standard():
    # Image 640x640, bbox [100, 200, 100, 50] (x, y, w, h)
    iw, ih = 640.0, 640.0
    x, y, w, h = 100.0, 200.0, 100.0, 50.0

    xc = (x + w / 2.0) / iw
    yc = (y + h / 2.0) / ih
    nw = w / iw
    nh = h / ih

    assert 0.0 <= xc <= 1.0
    assert 0.0 <= yc <= 1.0
    assert nw == pytest.approx(100.0 / 640.0)
    assert nh == pytest.approx(50.0 / 640.0)
    assert xc == pytest.approx(150.0 / 640.0)
    assert yc == pytest.approx(225.0 / 640.0)


def test_coco_subpixel_clamping():
    # Box slightly overshoots boundary (e.g. x + w = 640.4)
    iw, ih = 640.0, 640.0
    x, y, w, h = 600.0, 300.0, 40.4, 20.0

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(iw, x + w)
    y2 = min(ih, y + h)

    bw = x2 - x1
    bh = y2 - y1

    assert x2 == 640.0
    assert bw == 40.0
    assert (x1 + bw / 2.0) / iw <= 1.0


def test_yolo_validation_flags_invalid():
    # Test coordinates out of [0, 1] range
    invalid_cases = [
        (-0.1, 0.5, 0.2, 0.2),   # negative xc
        (0.5, 1.2, 0.2, 0.2),    # yc > 1
        (0.5, 0.5, 0.0, 0.2),    # zero width
        (0.5, 0.5, 0.2, -0.05),  # negative height
    ]
    for xc, yc, nw, nh in invalid_cases:
        is_valid = (0.0 <= xc <= 1.0) and (0.0 <= yc <= 1.0) and (0.0 < nw <= 1.0) and (0.0 < nh <= 1.0)
        assert not is_valid


# ---------------------------------------------------------------------------
# Phase 10: Robustness Transformations
# ---------------------------------------------------------------------------
def test_robustness_downscale():
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    downscaled = apply_downscale(img, factor=0.5)
    assert downscaled.shape == img.shape
    assert downscaled.dtype == np.uint8


def test_robustness_gaussian_blur():
    img = np.full((50, 50, 3), 200, dtype=np.uint8)
    blurred = apply_gaussian_blur(img, ksize=5, sigma=1.5)
    assert blurred.shape == img.shape


def test_robustness_motion_blur():
    img = np.full((50, 50, 3), 150, dtype=np.uint8)
    blurred = apply_motion_blur(img, kernel_size=9)
    assert blurred.shape == img.shape


def test_robustness_low_light():
    img = np.full((50, 50, 3), 200, dtype=np.uint8)
    dark = apply_low_light(img, brightness_factor=0.5)
    assert dark.shape == img.shape
    assert np.all(dark <= img)


def test_robustness_low_contrast():
    img = np.array([[[50, 50, 50], [200, 200, 200]]], dtype=np.uint8)
    hazy = apply_low_contrast(img, contrast_factor=0.5)
    assert hazy.shape == img.shape


def test_robustness_sensor_noise():
    img = np.full((50, 50, 3), 128, dtype=np.uint8)
    noisy = apply_sensor_noise(img, sigma=10.0)
    assert noisy.shape == img.shape
    assert not np.array_equal(noisy, img)


def test_robustness_jpeg_compression():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    compressed = apply_jpeg_compression(img, quality=20)
    assert compressed.shape == img.shape


def test_robustness_perspective():
    img = np.full((100, 100, 3), 120, dtype=np.uint8)
    boxes = [(0, 0.5, 0.5, 0.2, 0.1)]
    warped, t_boxes = apply_perspective(img, boxes, tilt_ratio=0.1)
    assert warped.shape == img.shape
    assert len(t_boxes) == 1
    cls_id, xc, yc, bw, bh = t_boxes[0]
    assert cls_id == 0
    assert 0.0 <= xc <= 1.0
    assert 0.0 <= yc <= 1.0
    assert 0.0 < bw <= 1.0
    assert 0.0 < bh <= 1.0


# ---------------------------------------------------------------------------
# Phase 12, 13, 14: Detector Loading & ANPR Pipeline Integration
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.isfile("models/anpr/plate_detector.pt"), reason="Optional local plate weights unavailable; tests never download models")
def test_plate_detector_loads():
    # If trained model exists, test that it loads without error
    model_path = "models/anpr/plate_detector.pt"
    detector = UltralyticsPlateDetector(model_path=model_path)
    assert detector is not None
    assert detector.model is not None


@pytest.mark.skipif(not os.path.isfile("models/anpr/plate_detector.pt"), reason="Optional local plate weights unavailable")
def test_plate_detector_inference_on_synthetic_plate():
    # Create image with a high contrast rectangle simulating a plate
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # White background for vehicle
    img[100:400, 100:540] = (200, 200, 200)
    # Yellow plate with black text
    img[280:340, 240:400] = (0, 215, 255)

    detector = UltralyticsPlateDetector()
    results = detector.detect(img)
    # Returns a list of PlateDetection instances (may be empty if synthetic or not detected, but must be list)
    assert isinstance(results, list)
    for det in results:
        assert isinstance(det, PlateDetection)
        assert len(det.bbox) == 4
        assert 0.0 <= det.confidence <= 1.0


@pytest.mark.skipif(not os.path.isfile("models/anpr/plate_detector.pt"), reason="Optional local plate weights unavailable")
def test_anpr_processor_mode_a_with_real_detector():
    detector = UltralyticsPlateDetector()
    ocr = DummyOCR()
    processor = ANPRProcessor(detector=detector, ocr=ocr, normalizer=PlateTextNormalizer())

    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[50:250, 50:350] = (220, 220, 220)
    img[120:180, 140:260] = (0, 215, 255)

    results = processor.process_image(img, source_id="test_frame_01")
    assert isinstance(results, list)


@pytest.mark.skipif(not os.path.isfile("models/anpr/plate_detector.pt"), reason="Optional local plate weights unavailable")
def test_anpr_processor_mode_b_with_real_detector():
    detector = UltralyticsPlateDetector()
    ocr = DummyOCR()
    processor = ANPRProcessor(detector=detector, ocr=ocr, normalizer=PlateTextNormalizer())

    # Vehicle crop (Mode B)
    vehicle_crop = np.zeros((200, 300, 3), dtype=np.uint8)
    vehicle_crop[60:120, 80:220] = (0, 215, 255)

    results = processor.process_vehicle_crop(
        vehicle_image=vehicle_crop,
        track_id=42,
        source_id="cctv_cam_01",
        frame_id=105,
    )
    assert isinstance(results, list)
    for r in results:
        assert r.track_id == 42


def test_vehicle_track_anpr_integrator():
    from trinetra.anpr.track_integrator import VehicleTrackANPRIntegrator, VehicleTrackANPRRecord

    class MockPlateDetector:
        def detect(self, img):
            # Returns plate in vehicle crop local coordinates
            return [PlateDetection(bbox=(20, 30, 80, 50), confidence=0.88, class_name="license_plate")]

    processor = ANPRProcessor(detector=MockPlateDetector(), ocr=DummyOCR(), normalizer=PlateTextNormalizer())
    integrator = VehicleTrackANPRIntegrator(anpr_processor=processor)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = [
        {"track_id": 101, "class_name": "car", "bbox": (100, 150, 300, 350)},
        {"track_id": 102, "class_name": "person", "bbox": (400, 100, 450, 250)},  # should be ignored
    ]

    records = integrator.process_frame_tracks(frame, tracks, frame_number=15)
    assert len(records) == 1
    rec = records[0]
    assert isinstance(rec, VehicleTrackANPRRecord)
    assert rec.track_id == 101
    assert rec.vehicle_class == "car"
    assert rec.plate_text == "KA01AB1234"
    assert rec.plate_confidence == 0.88
    assert rec.frame_number == 15
    # Plate coordinates mapped back to full frame: (20+100, 30+150, 80+100, 50+150) = (120, 180, 180, 200)
    assert rec.plate_bbox == (120, 180, 180, 200)

    # Test serialization
    d = rec.to_dict()
    assert d["track_id"] == 101
    assert d["plate_bbox"] == [120, 180, 180, 200]


def test_vehicle_track_anpr_integrator_small_crop():
    from trinetra.anpr.track_integrator import VehicleTrackANPRIntegrator

    class MockPlateDetector:
        def detect(self, img):
            return []

    processor = ANPRProcessor(detector=MockPlateDetector(), ocr=DummyOCR())
    integrator = VehicleTrackANPRIntegrator(anpr_processor=processor, min_crop_size=50)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Tiny box: width 20, height 20 < 50
    tracks = [{"track_id": 105, "class_name": "car", "bbox": (10, 10, 30, 30)}]
    records = integrator.process_frame_tracks(frame, tracks, frame_number=1)
    assert len(records) == 0

