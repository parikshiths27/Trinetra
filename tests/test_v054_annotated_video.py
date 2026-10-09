"""Tests for TRINETRA V0.5.4 — Optional Annotated Video Output.

Validates:
- AnnotatedVideoWriter initialization, frame writing, resizing, context manager, and release
- VideoWriter error handling (invalid dimensions, invalid FPS, unopened writer)
- Pipeline behavior with --save-video disabled (video_saved: false, no file created)
- Pipeline behavior with --save-video enabled (annotated_video.mp4 created and readable)
- Frame timing and property preservation (resolution, FPS, continuous duration)
- Sampling behavior (intervening frames reuse latest sampled-frame detections)
- HUD rendering (TRINETRA, Vehicles, Plates, OCR, Frame, Time)
- Visual hierarchy in annotations (vehicle only, plate with OCR, plate with empty OCR)
- report.json output schema containing annotated_video and video_saved

All tests use synthetic video fixtures and do not depend on external datasets.
"""

import json
import os
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from trinetra.anpr.video_diagnostic import (
    AnnotatedVideoWriter,
    PlateRecord,
    VehicleRecord,
    VideoANPRDiagnostic,
    draw_detection_annotations,
    draw_hud,
)


@pytest.fixture
def synthetic_video_fixture(tmp_path):
    """Create a 320x240, 20 fps, 20-frame synthetic video file."""
    video_path = str(tmp_path / "test_synth_video.mp4")
    width, height = 320, 240
    fps = 20.0
    num_frames = 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), i * 12, dtype=np.uint8)
        out.write(frame)
    out.release()

    return video_path


class TestAnnotatedVideoWriter:
    """Unit tests for AnnotatedVideoWriter lifecycle and error handling."""

    def test_writer_valid_initialization_and_writing(self, tmp_path):
        out_path = str(tmp_path / "test_out.mp4")
        width, height, fps = 320, 240, 25.0

        writer = AnnotatedVideoWriter(output_path=out_path, width=width, height=height, fps=fps)
        assert writer.writer.isOpened()
        assert writer.frames_written == 0

        # Write 5 test frames
        dummy_frame = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(5):
            writer.write_frame(dummy_frame)

        assert writer.frames_written == 5
        writer.release()
        assert writer.writer is None

        # Verify output video file on disk
        assert os.path.exists(out_path)
        cap = cv2.VideoCapture(out_path)
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        cap.release()

    def test_writer_context_manager(self, tmp_path):
        out_path = str(tmp_path / "ctx_test.mp4")
        width, height, fps = 160, 120, 10.0

        with AnnotatedVideoWriter(output_path=out_path, width=width, height=height, fps=fps) as w:
            w.write_frame(np.zeros((height, width, 3), dtype=np.uint8))
            assert w.frames_written == 1

        assert os.path.exists(out_path)
        cap = cv2.VideoCapture(out_path)
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1
        cap.release()

    def test_writer_invalid_dimensions(self, tmp_path):
        out_path = str(tmp_path / "invalid_dim.mp4")
        with pytest.raises(ValueError, match="Invalid video dimensions"):
            AnnotatedVideoWriter(output_path=out_path, width=0, height=240, fps=25.0)

        with pytest.raises(ValueError, match="Invalid video dimensions"):
            AnnotatedVideoWriter(output_path=out_path, width=320, height=-10, fps=25.0)

    def test_writer_invalid_fps(self, tmp_path):
        out_path = str(tmp_path / "invalid_fps.mp4")
        with pytest.raises(ValueError, match="Invalid video FPS"):
            AnnotatedVideoWriter(output_path=out_path, width=320, height=240, fps=0.0)

        with pytest.raises(ValueError, match="Invalid video FPS"):
            AnnotatedVideoWriter(output_path=out_path, width=320, height=240, fps=-15.0)

    def test_writer_auto_resize_on_dimension_mismatch(self, tmp_path):
        out_path = str(tmp_path / "resize_test.mp4")
        width, height, fps = 320, 240, 20.0

        writer = AnnotatedVideoWriter(output_path=out_path, width=width, height=height, fps=fps)
        # Pass a 640x480 frame; should be auto-resized to 320x240 without error
        large_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        writer.write_frame(large_frame)
        writer.release()

        cap = cv2.VideoCapture(out_path)
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 240
        cap.release()

    def test_writer_unopened_raises_runtime_error(self, tmp_path):
        out_path = str(tmp_path / "fail_test.mp4")
        with patch("cv2.VideoWriter.isOpened", return_value=False):
            with pytest.raises(RuntimeError, match="Failed to initialize OpenCV VideoWriter"):
                AnnotatedVideoWriter(output_path=out_path, width=320, height=240, fps=25.0)

    def test_write_to_closed_writer_raises_runtime_error(self, tmp_path):
        out_path = str(tmp_path / "closed_test.mp4")
        writer = AnnotatedVideoWriter(output_path=out_path, width=320, height=240, fps=25.0)
        writer.release()
        with pytest.raises(RuntimeError, match="VideoWriter is not open"):
            writer.write_frame(np.zeros((240, 320, 3), dtype=np.uint8))


class TestAnnotatedVideoPipeline:
    """Pipeline integration tests with and without --save-video."""

    def test_pipeline_without_save_video(self, synthetic_video_fixture, tmp_path):
        out_dir = str(tmp_path / "run_no_video")
        mock_vdet = MagicMock()
        mock_vdet.detect.return_value = []
        mock_pdet = MagicMock()
        mock_ocr = MagicMock()

        diag = VideoANPRDiagnostic(
            source=synthetic_video_fixture,
            output_dir=out_dir,
            save_video=False,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diag.run()

        # Check output telemetry
        assert "output" in report
        assert report["output"]["video_saved"] is False
        assert report["output"]["annotated_video"] is None

        # Confirm annotated_video.mp4 was NOT created
        expected_video_path = os.path.join(out_dir, "annotated_video.mp4")
        assert not os.path.exists(expected_video_path)

    def test_pipeline_with_save_video(self, synthetic_video_fixture, tmp_path):
        out_dir = str(tmp_path / "run_with_video")
        mock_vdet = MagicMock()

        # Set up a mock vehicle detection on sampled frames
        mock_dets = MagicMock()
        mock_dets.xyxy = np.array([[20, 20, 100, 100]])
        mock_dets.confidence = np.array([0.88])
        mock_dets.data = {"class_name": np.array(["Sedan"])}
        mock_dets.__len__ = MagicMock(return_value=1)
        mock_vdet.detect.return_value = mock_dets

        mock_pdet = MagicMock()
        mock_pdet.detect.return_value = []
        mock_ocr = MagicMock()

        diag = VideoANPRDiagnostic(
            source=synthetic_video_fixture,
            output_dir=out_dir,
            sample_fps=2.0,
            save_video=True,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diag.run()

        # Check output telemetry in report
        assert "output" in report
        assert report["output"]["video_saved"] is True
        expected_video_path = os.path.join(out_dir, "annotated_video.mp4").replace("\\", "/")
        assert report["output"]["annotated_video"] == expected_video_path

        # Verify output video file on disk
        local_path = os.path.join(out_dir, "annotated_video.mp4")
        assert os.path.exists(local_path)
        assert os.path.getsize(local_path) > 0

        # Verify output video properties match source video
        cap = cv2.VideoCapture(local_path)
        assert cap.isOpened()
        out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_fps = float(cap.get(cv2.CAP_PROP_FPS))
        out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert out_w == 320
        assert out_h == 240
        assert abs(out_fps - 20.0) < 0.1
        assert out_frames == 20  # All 20 frames written (continuous video)

    def test_pipeline_intervening_frames_reuse_detections(self, synthetic_video_fixture, tmp_path):
        """Verify that intervening frames reuse detections without repeating model inference."""
        out_dir = str(tmp_path / "run_intervene")

        mock_vdet = MagicMock()
        mock_dets = MagicMock()
        mock_dets.xyxy = np.array([[30, 30, 80, 80]])
        mock_dets.confidence = np.array([0.91])
        mock_dets.data = {"class_name": np.array(["SUV"])}
        mock_dets.__len__ = MagicMock(return_value=1)
        mock_vdet.detect.return_value = mock_dets

        mock_pdet = MagicMock()
        mock_pdet.detect.return_value = []
        mock_ocr = MagicMock()

        # 20 frames @ 20 native fps with sample_fps=2.0 -> target step = 10 -> 2 sampled frames (0 and 10)
        diag = VideoANPRDiagnostic(
            source=synthetic_video_fixture,
            output_dir=out_dir,
            sample_fps=2.0,
            save_video=True,
            vehicle_detector=mock_vdet,
            plate_detector=mock_pdet,
            ocr_provider=mock_ocr,
        )

        report = diag.run()

        # Inference should only have run 2 times (on frames 0 and 10)
        assert mock_vdet.detect.call_count == 2
        assert report["processing"]["frames_sampled"] == 2

        # But output video should contain all 20 frames
        cap = cv2.VideoCapture(os.path.join(out_dir, "annotated_video.mp4"))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
        cap.release()

    def test_pipeline_zero_fps_handling_with_save_video(self, tmp_path):
        """Verify clear ValueError when source video has zero or corrupt FPS."""
        video_path = str(tmp_path / "zero_fps.mp4")
        # Empty file will fail cap.isOpened()
        open(video_path, "wb").close()

        diag = VideoANPRDiagnostic(
            source=video_path,
            output_dir=str(tmp_path / "zero_fps_out"),
            save_video=True,
        )
        with pytest.raises(ValueError):
            diag.run()


class TestHUDAndAnnotations:
    """Unit tests for HUD rendering and annotation visual hierarchy."""

    def test_draw_hud_renders_correctly(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = draw_hud(
            frame=frame,
            frame_number=42,
            timestamp_seconds=2.10,
            num_vehicles=3,
            num_plates=2,
            num_ocr=1,
        )
        assert rendered.shape == (480, 640, 3)
        # HUD area (top-left) must have non-zero pixels
        hud_roi = rendered[12:125, 12:175]
        assert np.any(hud_roi > 0)

    def test_draw_detection_annotations_vehicle_only(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        vehicle = VehicleRecord(
            vehicle_class="Sedan",
            confidence=0.84,
            bbox=(50, 50, 200, 200),
            frame_number=0,
            timestamp_seconds=0.0,
            crop_width=150,
            crop_height=150,
            plates=[],
            outcome="vehicle_only",
        )
        annotated = draw_detection_annotations(frame, [vehicle])
        assert annotated.shape == (480, 640, 3)
        assert np.any(annotated > 0)
        # Original frame unmodified
        assert np.all(frame == 0)

    def test_draw_detection_annotations_plate_with_ocr(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        plate = PlateRecord(
            confidence=0.92,
            crop_bbox=(20, 20, 80, 50),
            frame_bbox=(70, 150, 130, 180),
            width_px=60,
            height_px=30,
            area_px=1800,
            rel_width=60 / 640,
            rel_area=1800 / (640 * 480),
            ocr_raw_text="KA01AB1234",
            ocr_normalized_text="KA01AB1234",
            ocr_confidence=0.88,
        )
        vehicle = VehicleRecord(
            vehicle_class="Hatchback",
            confidence=0.89,
            bbox=(50, 50, 250, 250),
            frame_number=0,
            timestamp_seconds=0.0,
            crop_width=200,
            crop_height=200,
            plates=[plate],
            outcome="vehicle_plate_ocr",
        )
        annotated = draw_detection_annotations(frame, [vehicle])
        assert annotated.shape == (480, 640, 3)
        assert np.any(annotated > 0)

    def test_draw_detection_annotations_plate_with_empty_ocr(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        plate = PlateRecord(
            confidence=0.79,
            crop_bbox=(20, 20, 80, 50),
            frame_bbox=(70, 150, 130, 180),
            width_px=60,
            height_px=30,
            area_px=1800,
            rel_width=60 / 640,
            rel_area=1800 / (640 * 480),
            ocr_raw_text="",
            ocr_normalized_text="",
            ocr_confidence=None,
        )
        vehicle = VehicleRecord(
            vehicle_class="SUV",
            confidence=0.91,
            bbox=(50, 50, 250, 250),
            frame_number=0,
            timestamp_seconds=0.0,
            crop_width=200,
            crop_height=200,
            plates=[plate],
            outcome="vehicle_plate",
        )
        annotated = draw_detection_annotations(frame, [vehicle])
        assert annotated.shape == (480, 640, 3)
        assert np.any(annotated > 0)
