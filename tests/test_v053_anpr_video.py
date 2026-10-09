"""Tests for TRINETRA V0.5.3 — Generic Video ANPR Diagnostic Pipeline.

Validates:
- Video opening and dynamic metadata extraction
- Frame sampling rate calculations
- Bounding box clamping and crop extraction
- Vehicle class filtering
- Pipeline outcome classification (vehicle_only, vehicle_plate, vehicle_plate_ocr)
- Metric aggregation and summary statistics
- Structured JSON report generation
- Error handling on unreadable, empty, or corrupt videos
- Visualization annotation rendering

All tests use synthetic or mocked fixtures and do not depend on external datasets.
"""

import json
import os
import tempfile
from typing import List, Tuple
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from trinetra.anpr.models import OCRResult, PlateDetection
from trinetra.anpr.video_diagnostic import (
    DEFAULT_VEHICLE_CLASSES,
    FrameDiagnosticResult,
    PlateRecord,
    VehicleRecord,
    VideoANPRDiagnostic,
    VideoMetadata,
    calculate_sample_frame_indices,
    calculate_summary_stats,
    clamp_bbox,
    draw_detection_annotations,
    extract_video_metadata,
)


@pytest.fixture
def synthetic_video_file(tmp_path):
    """Create a lightweight synthetic video file with OpenCV."""
    video_path = str(tmp_path / "mock_test_video.mp4")
    width, height = 320, 240
    fps = 20.0
    num_frames = 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), i * 10, dtype=np.uint8)
        out.write(frame)
    out.release()

    return video_path


class TestVideoMetadata:
    """Test dynamic metadata extraction from video files."""

    def test_extract_valid_video_metadata(self, synthetic_video_file):
        meta = extract_video_metadata(synthetic_video_file)
        assert meta is not None
        assert meta.width == 320
        assert meta.height == 240
        assert abs(meta.fps - 20.0) < 1.0
        assert meta.total_frames == 20
        assert meta.duration_seconds > 0.9

    def test_extract_nonexistent_video(self):
        meta = extract_video_metadata("non_existent_path_xyz123.mp4")
        assert meta is None

    def test_extract_corrupt_video(self, tmp_path):
        corrupt_path = str(tmp_path / "corrupt.mp4")
        with open(corrupt_path, "wb") as f:
            f.write(b"NOT_A_VALID_VIDEO_STREAM_BYTES")
        meta = extract_video_metadata(corrupt_path)
        # OpenCV should fail to open corrupt file or return 0 width/height
        if meta is not None:
            assert meta.width == 0 or meta.total_frames == 0

    def test_metadata_to_dict(self):
        meta = VideoMetadata(
            filename="sample.mp4",
            width=1920,
            height=1080,
            fps=29.97,
            total_frames=300,
            duration_seconds=10.01,
        )
        d = meta.to_dict()
        assert d["filename"] == "sample.mp4"
        assert d["resolution"] == [1920, 1080]
        assert d["fps"] == 29.97
        assert d["total_frames"] == 300
        assert d["duration_seconds"] == 10.01


class TestFrameSampling:
    """Test frame sampling calculation under various configurations."""

    def test_standard_sampling(self):
        # 30 fps, sample at 2 fps -> step = 15
        indices = calculate_sample_frame_indices(total_frames=60, fps=30.0, sample_fps=2.0)
        assert indices == [0, 15, 30, 45]

    def test_sample_fps_equals_native_fps(self):
        # 10 fps, sample at 10 fps -> step = 1
        indices = calculate_sample_frame_indices(total_frames=5, fps=10.0, sample_fps=10.0)
        assert indices == [0, 1, 2, 3, 4]

    def test_sample_fps_higher_than_native(self):
        # 10 fps, sample at 20 fps -> step clamped to 1
        indices = calculate_sample_frame_indices(total_frames=4, fps=10.0, sample_fps=20.0)
        assert indices == [0, 1, 2, 3]

    def test_max_frames_limit(self):
        # 60 frames, step 15 -> would yield 4 frames, but max_frames=2
        indices = calculate_sample_frame_indices(
            total_frames=60, fps=30.0, sample_fps=2.0, max_frames=2
        )
        assert indices == [0, 15]

    def test_zero_total_frames(self):
        indices = calculate_sample_frame_indices(total_frames=0, fps=25.0, sample_fps=2.0)
        assert indices == []

    def test_invalid_fps_fallback(self):
        # fps <= 0 should fallback to safe default (25 fps)
        indices = calculate_sample_frame_indices(total_frames=50, fps=0.0, sample_fps=2.0)
        assert len(indices) > 0
        assert indices[0] == 0


class TestBBoxClamping:
    """Test bounding box coordinate clamping."""

    def test_valid_box_inside(self):
        res = clamp_bbox((10, 20, 100, 200), max_width=640, max_height=480)
        assert res == (10, 20, 100, 200)

    def test_clamp_outside_edges(self):
        res = clamp_bbox((-10, -5, 700, 500), max_width=640, max_height=480)
        assert res == (0, 0, 640, 480)

    def test_degenerate_box(self):
        # x2 <= x1
        res = clamp_bbox((50, 20, 40, 100), max_width=640, max_height=480)
        assert res is None

        # y2 <= y1
        res2 = clamp_bbox((10, 100, 50, 100), max_width=640, max_height=480)
        assert res2 is None


class TestSummaryStats:
    """Test summary statistics calculation."""

    def test_nonempty_stats(self):
        stats = calculate_summary_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        assert stats["min"] == 10.0
        assert stats["mean"] == 30.0
        assert stats["median"] == 30.0
        assert stats["max"] == 50.0

    def test_empty_stats(self):
        stats = calculate_summary_stats([])
        assert stats == {"min": 0.0, "mean": 0.0, "median": 0.0, "max": 0.0}


class TestPipelineMockExecution:
    """Test full pipeline orchestration and outcome logic using mock detectors."""

    def test_mock_pipeline_outcomes(self, synthetic_video_file, tmp_path):
        out_dir = str(tmp_path / "test_out")

        # Mock vehicle detector returning 2 cars on frame 0, none on frame 1
        mock_vdet = MagicMock()
        mock_detections = MagicMock()
        mock_detections.xyxy = np.array([
            [10, 10, 100, 100],  # Car 1
            [120, 10, 220, 100], # Car 2
        ])
        mock_detections.confidence = np.array([0.9, 0.85])
        mock_detections.data = {"class_name": np.array(["car", "car"])}
        mock_detections.__len__ = MagicMock(return_value=2)
        mock_vdet.detect.return_value = mock_detections

        # Mock plate detector: Car 1 gets a plate, Car 2 gets no plate
        mock_pdet = MagicMock()
        mock_pdet.detect.side_effect = [
            [PlateDetection(bbox=(10, 20, 60, 40), confidence=0.88, class_name="number_plate")],
            [],  # Car 2 has no plate
            [],
            [],
        ]

        # Mock OCR provider returning non-empty text for Car 1's plate
        mock_ocr = MagicMock()
        mock_ocr.read.return_value = OCRResult(raw_text="KA 01 AB 1234", confidence=0.92)

        diagnostic = VideoANPRDiagnostic(
            source=synthetic_video_file,
            output_dir=out_dir,
            sample_fps=2.0,
            max_frames=1,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
            save_visualizations=True,
            save_crops=True,
        )

        report = diagnostic.run()

        # Check telemetry counts
        assert report["vehicle_detection"]["total_vehicle_detections"] == 2
        assert report["vehicle_detection"]["car_detections"] == 2
        assert report["plate_detection"]["plate_detections"] == 1
        assert report["plate_detection"]["vehicles_with_plate"] == 1
        assert report["ocr"]["nonempty_ocr_results"] == 1
        assert report["ocr"]["ocr_nonempty_rate"] == 1.0

        # Check outcomes
        outcomes = report["pipeline_outcomes"]
        assert outcomes["vehicle_only"] == 1       # Car 2 had no plate
        assert outcomes["vehicle_plate_ocr"] == 1  # Car 1 had plate + OCR
        assert outcomes["vehicle_plate"] == 0

        # Check report.json was written
        report_json_path = os.path.join(out_dir, "report.json")
        assert os.path.exists(report_json_path)

        with open(report_json_path, "r", encoding="utf-8") as f:
            saved_report = json.load(f)
        assert "conversion_rates" in saved_report
        assert saved_report["conversion_rates"]["vehicle_to_plate_rate"] == 0.5
        assert saved_report["conversion_rates"]["plate_to_ocr_rate"] == 1.0

        # Check visualizations and crops directories
        vis_files = os.listdir(os.path.join(out_dir, "visualizations"))
        assert len(vis_files) == 1

        vcrop_files = os.listdir(os.path.join(out_dir, "vehicle_crops"))
        assert len(vcrop_files) == 2

        pcrop_files = os.listdir(os.path.join(out_dir, "plate_crops"))
        assert len(pcrop_files) == 1

    def test_mock_pipeline_no_vehicles(self, synthetic_video_file, tmp_path):
        out_dir = str(tmp_path / "test_no_veh")

        mock_vdet = MagicMock()
        empty_dets = MagicMock()
        empty_dets.__len__ = MagicMock(return_value=0)
        mock_vdet.detect.return_value = empty_dets

        mock_pdet = MagicMock()
        mock_ocr = MagicMock()

        diagnostic = VideoANPRDiagnostic(
            source=synthetic_video_file,
            output_dir=out_dir,
            sample_fps=2.0,
            max_frames=1,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diagnostic.run()
        assert report["vehicle_detection"]["total_vehicle_detections"] == 0
        assert report["plate_detection"]["plate_detections"] == 0
        assert report["pipeline_outcomes"]["vehicle_only"] == 0
        assert report["conversion_rates"]["vehicle_to_plate_rate"] == 0.0

    def test_mock_pipeline_plate_without_ocr(self, synthetic_video_file, tmp_path):
        out_dir = str(tmp_path / "test_no_ocr_text")

        mock_vdet = MagicMock()
        mock_dets = MagicMock()
        mock_dets.xyxy = np.array([[10, 10, 100, 100]])
        mock_dets.confidence = np.array([0.9])
        mock_dets.data = {"class_name": np.array(["car"])}
        mock_dets.__len__ = MagicMock(return_value=1)
        mock_vdet.detect.return_value = mock_dets

        mock_pdet = MagicMock()
        mock_pdet.detect.return_value = [
            PlateDetection(bbox=(5, 5, 50, 25), confidence=0.75, class_name="number_plate")
        ]

        # OCR returns empty string
        mock_ocr = MagicMock()
        mock_ocr.read.return_value = OCRResult(raw_text="", confidence=0.0)

        diagnostic = VideoANPRDiagnostic(
            source=synthetic_video_file,
            output_dir=out_dir,
            max_frames=1,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diagnostic.run()
        assert report["vehicle_detection"]["total_vehicle_detections"] == 1
        assert report["plate_detection"]["plate_detections"] == 1
        assert report["ocr"]["nonempty_ocr_results"] == 0
        assert report["pipeline_outcomes"]["vehicle_plate"] == 1
        assert report["pipeline_outcomes"]["vehicle_plate_ocr"] == 0


class TestVisualizationRendering:
    """Test bounding box drawing on frames."""

    def test_draw_annotations(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        plate = PlateRecord(
            confidence=0.85,
            crop_bbox=(10, 10, 60, 30),
            frame_bbox=(110, 110, 160, 130),
            width_px=50,
            height_px=20,
            area_px=1000,
            rel_width=0.078,
            rel_area=0.003,
            ocr_raw_text="KA01AB1234",
            ocr_normalized_text="KA01AB1234",
            ocr_confidence=0.88,
        )

        vehicle = VehicleRecord(
            vehicle_class="car",
            confidence=0.92,
            bbox=(100, 100, 300, 300),
            frame_number=0,
            timestamp_seconds=0.0,
            crop_width=200,
            crop_height=200,
            plates=[plate],
            outcome="vehicle_plate_ocr",
        )

        annotated = draw_detection_annotations(frame, [vehicle])
        assert annotated.shape == (480, 640, 3)
        # Ensure frame was modified (pixels written)
        assert np.any(annotated > 0)
        # Ensure original frame was NOT modified (copy was returned)
        assert np.all(frame == 0)


class TestErrorHandling:
    """Test error handling on missing or unreadable files."""

    def test_run_nonexistent_file(self):
        diag = VideoANPRDiagnostic(source="file_does_not_exist_987654.mp4")
        with pytest.raises(FileNotFoundError):
            diag.run()


class TestVehicleClassTaxonomy:
    """Test vehicle class taxonomy, recognition, and category mapping."""

    def test_is_vehicle_class_coco(self):
        from trinetra.anpr.video_diagnostic import is_vehicle_class
        for c in ["car", "motorcycle", "bus", "truck", "bicycle"]:
            assert is_vehicle_class(c) is True

    def test_is_vehicle_class_uvh26(self):
        from trinetra.anpr.video_diagnostic import is_vehicle_class, UVH26_VEHICLE_CLASSES
        for c in UVH26_VEHICLE_CLASSES:
            assert is_vehicle_class(c) is True, f"Failed for {c}"

    def test_is_vehicle_class_non_vehicle(self):
        from trinetra.anpr.video_diagnostic import is_vehicle_class
        for c in ["person", "dog", "traffic light", "bench", "backpack"]:
            assert is_vehicle_class(c) is False

    def test_case_insensitivity(self):
        from trinetra.anpr.video_diagnostic import is_vehicle_class
        assert is_vehicle_class("hatchback") is True
        assert is_vehicle_class("HATCHBACK") is True
        assert is_vehicle_class("Two-Wheeler") is True
        assert is_vehicle_class("two-wheeler") is True

    def test_category_mapping(self):
        from trinetra.anpr.video_diagnostic import map_vehicle_class_to_category
        assert map_vehicle_class_to_category("Hatchback") == "car"
        assert map_vehicle_class_to_category("Sedan") == "car"
        assert map_vehicle_class_to_category("SUV") == "car"
        assert map_vehicle_class_to_category("Two-wheeler") == "motorcycle"
        assert map_vehicle_class_to_category("Three-wheeler") == "three-wheeler"
        assert map_vehicle_class_to_category("Mini-bus") == "bus"
        assert map_vehicle_class_to_category("LCV") == "truck"
        assert map_vehicle_class_to_category("tempo-traveller") == "van"


class TestUVH26PipelineExecution:
    """Test full pipeline execution with UVH-26 class labels."""

    def test_uvh26_classes_preserved_and_categorized(self, synthetic_video_file, tmp_path):
        from trinetra.anpr.video_diagnostic import VideoANPRDiagnostic
        out_dir = str(tmp_path / "uvh26_test_out")

        mock_vdet = MagicMock()
        mock_dets = MagicMock()
        mock_dets.xyxy = np.array([
            [10, 10, 50, 50],
            [60, 10, 100, 50],
            [110, 10, 150, 50],
            [160, 10, 200, 50],
        ])
        mock_dets.confidence = np.array([0.9, 0.85, 0.8, 0.75])
        mock_dets.data = {"class_name": np.array(["Hatchback", "Sedan", "SUV", "Two-wheeler"])}
        mock_dets.__len__ = MagicMock(return_value=4)
        mock_vdet.detect.return_value = mock_dets

        mock_pdet = MagicMock()
        mock_pdet.detect.return_value = []
        mock_ocr = MagicMock()

        diag = VideoANPRDiagnostic(
            source=synthetic_video_file,
            output_dir=out_dir,
            max_frames=1,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diag.run()

        veh = report["vehicle_detection"]
        assert veh["total_vehicle_detections"] == 4

        # Verify fine-grained UVH-26 names are preserved exactly
        assert "class_breakdown" in veh
        assert veh["class_breakdown"]["Hatchback"] == 1
        assert veh["class_breakdown"]["Sedan"] == 1
        assert veh["class_breakdown"]["SUV"] == 1
        assert veh["class_breakdown"]["Two-wheeler"] == 1

        # Verify macro category aggregation
        assert "category_breakdown" in veh
        assert veh["category_breakdown"]["car"] == 3        # Hatchback + Sedan + SUV
        assert veh["category_breakdown"]["motorcycle"] == 1 # Two-wheeler

        # Backward-compatible counts
        assert veh["car_detections"] == 3
        assert veh["motorcycle_detections"] == 1


class TestDeviceResolution:
    """Test explicit device selection (CPU/GPU) resolution and reporting."""

    def test_resolve_device_explicit_cpu(self):
        from trinetra.anpr.video_diagnostic import resolve_device
        yolo_dev, display_dev, gpu_name = resolve_device("cpu")
        assert yolo_dev == "cpu"
        assert display_dev == "cpu"
        assert gpu_name is None

    def test_resolve_device_default_auto(self):
        import torch
        from trinetra.anpr.video_diagnostic import resolve_device

        yolo_dev, display_dev, gpu_name = resolve_device("auto")
        if torch.cuda.is_available():
            assert "cuda" in display_dev or yolo_dev == "0"
            assert gpu_name is not None
        else:
            assert yolo_dev == "cpu"
            assert display_dev == "cpu"
            assert gpu_name is None

    def test_resolve_device_numeric_gpu(self):
        import torch
        from trinetra.anpr.video_diagnostic import resolve_device

        yolo_dev, display_dev, gpu_name = resolve_device("0")
        if torch.cuda.is_available():
            assert yolo_dev == "0"
            assert display_dev == "cuda:0"
            assert gpu_name is not None
        else:
            assert yolo_dev == "cpu"
            assert display_dev == "cpu"

    def test_device_recorded_in_report(self, synthetic_video_file, tmp_path):
        from trinetra.anpr.video_diagnostic import VideoANPRDiagnostic
        out_dir = str(tmp_path / "dev_test_out")

        mock_vdet = MagicMock()
        empty_dets = MagicMock()
        empty_dets.__len__ = MagicMock(return_value=0)
        mock_vdet.detect.return_value = empty_dets

        mock_pdet = MagicMock()
        mock_ocr = MagicMock()

        diag = VideoANPRDiagnostic(
            source=synthetic_video_file,
            output_dir=out_dir,
            device="cpu",
            max_frames=1,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diag.run()
        assert "device" in report
        assert report["device"]["selected"] == "cpu"
        assert report["processing"]["device"] == "cpu"


