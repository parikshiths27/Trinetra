"""TRINETRA V0.5.1 — Unit tests for the Pipeline Integration Diagnostic.

Covers:
- Diagnostic data structures (FrameDiagnostic, VehicleCropInfo)
- Aggregate report computation
- Bottleneck identification logic
- Pipeline diagnostic class instantiation
- Frame diagnostic on synthetic images
- Failure classification per stage
"""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

# Ensure project root on sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.run_v051_diagnostic import (
    FrameDiagnostic,
    VehicleCropInfo,
    compute_aggregate_report,
    _identify_bottleneck,
)


# ---------------------------------------------------------------------------
# FrameDiagnostic data model tests
# ---------------------------------------------------------------------------

class TestFrameDiagnostic:
    """Tests for the FrameDiagnostic dataclass."""

    def test_default_construction(self):
        diag = FrameDiagnostic(frame_number=1, timestamp_sec=0.04)
        assert diag.frame_number == 1
        assert diag.timestamp_sec == 0.04
        assert diag.vehicles_detected == 0
        assert diag.any_plate_detected is False
        assert diag.any_ocr_success is False
        assert diag.dominant_failure is None

    def test_with_vehicle_data(self):
        diag = FrameDiagnostic(
            frame_number=10,
            timestamp_sec=0.4,
            vehicles_detected=3,
            vehicle_classes=["car", "truck", "bus"],
            vehicle_confidences=[0.85, 0.72, 0.90],
            any_plate_detected=True,
        )
        assert diag.vehicles_detected == 3
        assert len(diag.vehicle_classes) == 3
        assert diag.any_plate_detected is True

    def test_failure_modes(self):
        """Test different dominant_failure classifications."""
        for failure in ["no_vehicle", "crop_too_small", "no_plate", "ocr_failed"]:
            diag = FrameDiagnostic(frame_number=1, timestamp_sec=0.0, dominant_failure=failure)
            assert diag.dominant_failure == failure


class TestVehicleCropInfo:
    """Tests for the VehicleCropInfo dataclass."""

    def test_default_construction(self):
        info = VehicleCropInfo(
            track_index=0,
            vehicle_class="car",
            vehicle_conf=0.85,
            vehicle_bbox=(100, 200, 300, 400),
            crop_width=200,
            crop_height=200,
            crop_area=40000,
        )
        assert info.crop_width == 200
        assert info.plates_detected == 0
        assert info.failure_stage is None

    def test_with_plate_data(self):
        info = VehicleCropInfo(
            track_index=0,
            vehicle_class="car",
            vehicle_conf=0.85,
            vehicle_bbox=(100, 200, 300, 400),
            crop_width=200,
            crop_height=200,
            crop_area=40000,
            plates_detected=1,
            plate_confidences=[0.92],
            ocr_texts=["KA51AB1234"],
            normalized_texts=["KA51AB1234"],
        )
        assert info.plates_detected == 1
        assert info.ocr_texts[0] == "KA51AB1234"


# ---------------------------------------------------------------------------
# Aggregate report computation
# ---------------------------------------------------------------------------

class TestAggregateReport:
    """Tests for compute_aggregate_report."""

    def test_empty_diagnostics(self):
        report = compute_aggregate_report([])
        assert "error" in report

    def test_all_no_vehicle(self):
        """All frames have no vehicles."""
        diags = [
            FrameDiagnostic(frame_number=i, timestamp_sec=i * 0.04, dominant_failure="no_vehicle")
            for i in range(10)
        ]
        report = compute_aggregate_report(diags)
        assert report["summary"]["total_frames_analyzed"] == 10
        assert report["summary"]["frames_with_vehicles"] == 0
        assert report["failure_analysis"]["dominant_bottleneck"]["stage"] == "no_vehicle"

    def test_mixed_results(self):
        """Mix of successes and failures."""
        diags = []
        # 3 frames with vehicles + plates + OCR (success)
        for i in range(3):
            d = FrameDiagnostic(
                frame_number=i,
                timestamp_sec=i * 0.04,
                vehicles_detected=1,
                vehicle_classes=["car"],
                vehicle_confidences=[0.85],
                any_plate_detected=True,
                any_ocr_success=True,
            )
            d.vehicle_crops.append(VehicleCropInfo(
                track_index=0, vehicle_class="car", vehicle_conf=0.85,
                vehicle_bbox=(10, 10, 200, 200), crop_width=190, crop_height=190,
                crop_area=36100, plates_detected=1, plate_confidences=[0.9],
                plate_bboxes=[(20, 150, 100, 170)], plate_crop_sizes=[(80, 20)],
                ocr_texts=["AB12"], ocr_confidences=[0.8], normalized_texts=["AB12"],
            ))
            diags.append(d)

        # 2 frames with no vehicles
        for i in range(3, 5):
            diags.append(FrameDiagnostic(
                frame_number=i, timestamp_sec=i * 0.04, dominant_failure="no_vehicle"
            ))

        report = compute_aggregate_report(diags)
        assert report["summary"]["total_frames_analyzed"] == 5
        assert report["summary"]["frames_with_vehicles"] == 3
        assert report["summary"]["frames_with_plate_detected"] == 3
        assert report["summary"]["frames_with_ocr_success"] == 3
        assert report["stage_1_vehicle_detection"]["total_vehicles_detected"] == 3

    def test_plate_detection_failure(self):
        """All vehicles found but no plates detected."""
        diags = []
        for i in range(5):
            d = FrameDiagnostic(
                frame_number=i,
                timestamp_sec=i * 0.04,
                vehicles_detected=1,
                vehicle_classes=["car"],
                vehicle_confidences=[0.80],
                dominant_failure="no_plate",
            )
            d.vehicle_crops.append(VehicleCropInfo(
                track_index=0, vehicle_class="car", vehicle_conf=0.80,
                vehicle_bbox=(10, 10, 200, 200), crop_width=190, crop_height=190,
                crop_area=36100, failure_stage="no_plate",
            ))
            diags.append(d)

        report = compute_aggregate_report(diags)
        assert report["summary"]["frames_with_plate_detected"] == 0
        assert report["failure_analysis"]["dominant_bottleneck"]["stage"] == "no_plate"

    def test_ocr_failure(self):
        """Plates detected but OCR fails."""
        diags = []
        for i in range(4):
            d = FrameDiagnostic(
                frame_number=i,
                timestamp_sec=i * 0.04,
                vehicles_detected=1,
                vehicle_classes=["car"],
                vehicle_confidences=[0.85],
                any_plate_detected=True,
                any_ocr_success=False,
                dominant_failure="ocr_failed",
            )
            d.vehicle_crops.append(VehicleCropInfo(
                track_index=0, vehicle_class="car", vehicle_conf=0.85,
                vehicle_bbox=(10, 10, 200, 200), crop_width=190, crop_height=190,
                crop_area=36100, plates_detected=1, plate_confidences=[0.88],
                plate_bboxes=[(30, 160, 100, 180)], plate_crop_sizes=[(70, 20)],
                ocr_texts=[""], ocr_confidences=[0.1], normalized_texts=[""],
                failure_stage="ocr_failed",
            ))
            diags.append(d)

        report = compute_aggregate_report(diags)
        assert report["summary"]["frames_with_ocr_success"] == 0
        assert report["failure_analysis"]["dominant_bottleneck"]["stage"] == "ocr_failed"


# ---------------------------------------------------------------------------
# Bottleneck identification
# ---------------------------------------------------------------------------

class TestBottleneckIdentification:
    """Tests for _identify_bottleneck."""

    def test_no_failures(self):
        result = _identify_bottleneck({"success": 10}, 10)
        assert result["stage"] == "none"

    def test_vehicle_bottleneck(self):
        result = _identify_bottleneck(
            {"no_vehicle": 8, "no_plate": 1, "success": 1}, 10
        )
        assert result["stage"] == "no_vehicle"
        assert result["failure_pct"] == 80.0

    def test_plate_bottleneck(self):
        result = _identify_bottleneck(
            {"no_plate": 6, "no_vehicle": 2, "success": 2}, 10
        )
        assert result["stage"] == "no_plate"

    def test_ocr_bottleneck(self):
        result = _identify_bottleneck(
            {"ocr_failed": 7, "success": 3}, 10
        )
        assert result["stage"] == "ocr_failed"

    def test_crop_bottleneck(self):
        result = _identify_bottleneck(
            {"crop_too_small": 5, "no_plate": 3, "success": 2}, 10
        )
        assert result["stage"] == "crop_too_small"

    def test_empty_failures(self):
        result = _identify_bottleneck({}, 10)
        assert result["stage"] == "unknown"

    def test_recommendation_present(self):
        for failure_type in ["no_vehicle", "crop_too_small", "no_plate", "ocr_failed"]:
            result = _identify_bottleneck({failure_type: 5, "success": 5}, 10)
            assert "recommendation" in result
            assert len(result["recommendation"]) > 20


# ---------------------------------------------------------------------------
# Report structure validation
# ---------------------------------------------------------------------------

class TestReportStructure:
    """Validate the report contains all expected sections."""

    def test_report_has_required_sections(self):
        diags = [FrameDiagnostic(frame_number=1, timestamp_sec=0.04)]
        report = compute_aggregate_report(diags)

        assert "summary" in report
        assert "stage_1_vehicle_detection" in report
        assert "stage_2_vehicle_crop_quality" in report
        assert "stage_3_plate_detection" in report
        assert "stage_4_ocr" in report
        assert "failure_analysis" in report

    def test_summary_fields(self):
        diags = [FrameDiagnostic(frame_number=1, timestamp_sec=0.04)]
        report = compute_aggregate_report(diags)
        summary = report["summary"]

        assert "total_frames_analyzed" in summary
        assert "frames_with_vehicles" in summary
        assert "frames_with_plate_detected" in summary
        assert "frames_with_ocr_success" in summary
        assert "overall_success_rate_pct" in summary

    def test_report_is_json_serializable(self):
        """Entire report must be JSON-serializable."""
        diags = [
            FrameDiagnostic(frame_number=i, timestamp_sec=i * 0.04, dominant_failure="no_vehicle")
            for i in range(5)
        ]
        report = compute_aggregate_report(diags)
        json_str = json.dumps(report, indent=2)
        assert len(json_str) > 100
        parsed = json.loads(json_str)
        assert parsed["summary"]["total_frames_analyzed"] == 5
