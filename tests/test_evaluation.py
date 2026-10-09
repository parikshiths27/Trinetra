import os
import tempfile
import pytest
import supervision as sv
import numpy as np

from trinetra.evaluation import (
    extract_video_metadata,
    format_metadata_display,
    TelemetryCollector,
    format_telemetry_display,
    load_ground_truth_events,
    evaluate_events_ground_truth,
    format_ground_truth_display,
    generate_failure_report_template,
)
from trinetra.events.event_logger import IntrusionEventLogger


def test_extract_video_metadata_valid_file():
    """Verify video metadata extraction on test video."""
    test_path = "data/raw/test.mp4"
    if not os.path.exists(test_path):
        pytest.skip(f"Test video '{test_path}' missing.")

    meta = extract_video_metadata(test_path)
    assert meta["video"] == "test.mp4"
    assert meta["width"] == 1280
    assert meta["height"] == 720
    assert meta["source_fps"] == 25.0
    assert meta["frame_count"] == 120
    assert meta["duration_seconds"] == 4.8


def test_extract_video_metadata_missing_file():
    """Missing video file must raise FileNotFoundError with a clear message."""
    with pytest.raises(FileNotFoundError) as excinfo:
        extract_video_metadata("data/raw/non_existent_surveillance.mp4")
    assert "Video file not found at" in str(excinfo.value)


def test_format_metadata_display():
    """Verify standard metadata and performance display formatting."""
    meta = {
        "video": "virat_test.mp4",
        "width": 1920,
        "height": 1080,
        "source_fps": 30.0,
        "frame_count": 5400,
        "duration_seconds": 180.0,
    }
    perf = {
        "processing_time_sec": 210.0,
        "average_fps": 25.7,
        "intrusion_events": 8,
    }
    display = format_metadata_display(meta, perf)
    assert "VIDEO METADATA" in display
    assert "File: virat_test.mp4" in display
    assert "Resolution: 1920x1080" in display
    assert "TRINETRA PERFORMANCE" in display
    assert "Processing time: 210.0 sec" in display
    assert "Average processing FPS: 25.7" in display


def test_telemetry_collector_and_formatting():
    """Verify lightweight detection and tracking telemetry gathering."""
    collector = TelemetryCollector()

    # Frame 1: 2 persons, 1 car
    xyxy = np.array([[10, 10, 50, 50], [60, 60, 100, 100], [150, 150, 200, 200]])
    data = {"class_name": np.array(["person", "person", "car"])}
    dets = sv.Detections(xyxy=xyxy, data=data)

    tracked = sv.Detections(
        xyxy=xyxy,
        tracker_id=np.array([1, 2, 3]),
        data=data,
    )
    collector.update_frame(dets, tracked)

    # Frame 2: 1 person, track 1
    xyxy2 = np.array([[15, 15, 55, 55]])
    data2 = {"class_name": np.array(["person"])}
    dets2 = sv.Detections(xyxy=xyxy2, data=data2)
    tracked2 = sv.Detections(xyxy=xyxy2, tracker_id=np.array([1]), data=data2)
    collector.update_frame(dets2, tracked2)

    collector.update_events(2)
    summary = collector.get_summary()

    assert summary["total_detections"] == 4
    assert summary["detections_by_class"]["person"] == 3
    assert summary["detections_by_class"]["car"] == 1
    assert summary["unique_tracks"] == 3
    assert summary["max_simultaneous_tracks"] == 3
    assert summary["intrusion_events"] == 2

    text = format_telemetry_display(summary)
    assert "DETECTION SUMMARY" in text
    assert "TRACKING SUMMARY" in text
    assert "EVENT SUMMARY" in text
    assert "Detection confidence is NOT detection accuracy." in text


def test_ground_truth_event_evaluation_matching():
    """Verify event-level matching and metrics calculation against ground truth."""
    gt_events = [
        {"event_type": "INTRUSION", "start_time_sec": 10.0, "end_time_sec": 15.0, "object_class": "person"},
        {"event_type": "INTRUSION", "start_time_sec": 25.0, "end_time_sec": 30.0, "object_class": "car"},
        {"event_type": "INTRUSION", "start_time_sec": 40.0, "end_time_sec": 45.0, "object_class": "person"},
    ]

    detected_events = [
        {"event_type": "INTRUSION", "video_time_sec": 12.0, "object_class": "person", "confidence": 0.85},  # Matches GT 0 (TP)
        {"event_type": "INTRUSION", "video_time_sec": 27.5, "object_class": "car", "confidence": 0.90},     # Matches GT 1 (TP)
        {"event_type": "INTRUSION", "video_time_sec": 55.0, "object_class": "person", "confidence": 0.70},  # False Alarm (FP)
        # GT 2 (at 40-45s) was missed -> FN
    ]

    res = evaluate_events_ground_truth(detected_events, gt_events, time_tolerance_sec=1.0)
    assert res["has_ground_truth"] is True
    assert res["ground_truth_events_count"] == 3
    assert res["system_detected_events_count"] == 3
    assert res["true_positive_events"] == 2
    assert res["missed_events"] == 1
    assert res["false_events"] == 1
    assert res["event_precision"] == round(2 / (2 + 1), 3)  # 0.667
    assert res["event_recall"] == round(2 / (2 + 1), 3)     # 0.667
    assert res["event_f1"] == round(2 * (2/3 * 2/3) / (4/3), 3)  # 0.667

    disp = format_ground_truth_display(res)
    assert "GROUND TRUTH EVENT EVALUATION" in disp
    assert "True Positive Events   : 2" in disp
    assert "Missed Events (FN)     : 1" in disp
    assert "False Events (FP)      : 1" in disp


def test_ground_truth_missing():
    """When ground truth is missing, report explicitly that accuracy is not calculated."""
    disp = format_ground_truth_display(None)
    assert "Ground Truth: NOT AVAILABLE" in disp
    assert "Accuracy/precision/recall not calculated" in disp
    assert "Detection confidence is NOT detection accuracy." in disp


def test_failure_report_template_generation():
    """Verify failure report template file is created with all mandatory sections."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        report_path = os.path.join(tmp_dir, "failure_notes.md")
        content = generate_failure_report_template(
            video_name="virat_test.mp4",
            output_path=report_path,
            environment_desc="Parking lot surveillance camera",
            fps=28.5,
        )

        assert os.path.exists(report_path)
        assert "# TRINETRA Evaluation" in content
        assert "Name: virat_test.mp4" in content
        assert "## Detection observations" in content
        assert "## Tracking observations" in content
        assert "## Virtual fence observations" in content
        assert "## Intrusion observations" in content
        assert "## False alarms" in content
        assert "## Missed detections" in content
        assert "## Occlusion issues" in content
        assert "## Small/far object issues" in content
        assert "## Low-light issues" in content
        assert "## Performance" in content
        assert "FPS: 28.5" in content
        assert "## Recommended next investigation" in content


def test_event_logger_includes_reference_point_and_trajectory():
    """Verify that intrusion events include reference_point and trajectory history for false positive investigation."""
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.2)  # 2 frames
    logger.update_track(track_id=5, ref_point=(150, 250), is_inside_zone=True,
                        frame_number=1, object_class="person", confidence=0.88)
    ev = logger.update_track(track_id=5, ref_point=(152, 255), is_inside_zone=True,
                             frame_number=2, object_class="person", confidence=0.89)

    assert ev is not None
    assert "reference_point" in ev
    assert ev["reference_point"] == [152, 255]
    assert "trajectory" in ev
    assert len(ev["trajectory"]) == 2
    assert ev["trajectory"][0] == [150, 250]
    assert ev["trajectory"][1] == [152, 255]

    all_trajs = logger.get_all_recent_trajectories()
    assert len(all_trajs) == 1
    assert all_trajs[0]["track_id"] == 5
    assert len(all_trajs[0]["trajectory"]) == 2
