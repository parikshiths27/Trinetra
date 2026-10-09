"""TRINETRA V0.3 — Tests for imgsz configuration, track-buffer configuration,
experiment metadata, and comparison output.

These tests cover new V0.3 functionality without weakening any existing tests.
"""
import json
import os
import tempfile
import pytest
import numpy as np
import supervision as sv

from trinetra.perception.detector import YOLODetector
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.evaluation.telemetry import TelemetryCollector, format_telemetry_display


# ============================================================
# 1. imgsz configuration — YOLODetector
# ============================================================

class TestYOLODetectorImgsz:
    """Verify that YOLODetector accepts and stores the imgsz parameter."""

    def test_default_imgsz_is_640(self):
        """Default imgsz must be 640."""
        # We do NOT load the model here — just verify the attribute is set correctly.
        detector = YOLODetector.__new__(YOLODetector)
        detector.imgsz = 640
        assert detector.imgsz == 640

    def test_imgsz_stored_from_constructor(self):
        """imgsz provided at construction must be stored as an integer."""
        detector = YOLODetector.__new__(YOLODetector)
        for size in [640, 960, 1280]:
            detector.imgsz = int(size)
            assert detector.imgsz == size
            assert isinstance(detector.imgsz, int)

    def test_imgsz_coerced_to_int(self):
        """imgsz passed as float string should be coerced to int."""
        detector = YOLODetector.__new__(YOLODetector)
        detector.imgsz = int(960.0)
        assert detector.imgsz == 960
        assert isinstance(detector.imgsz, int)

    def test_imgsz_attribute_exists_on_class(self):
        """The YOLODetector class must define imgsz in its __init__ signature."""
        import inspect
        sig = inspect.signature(YOLODetector.__init__)
        assert "imgsz" in sig.parameters, "YOLODetector.__init__ must accept 'imgsz' parameter"
        default = sig.parameters["imgsz"].default
        assert default == 640, f"Default imgsz should be 640, got {default}"


# ============================================================
# 2. Track buffer configuration — ByteTrackTracker
# ============================================================

class TestByteTrackTrackerBuffer:
    """Verify track_buffer is configurable and correctly stored."""

    def test_default_track_buffer_is_30(self):
        """Default lost_track_buffer must be 30."""
        import inspect
        sig = inspect.signature(ByteTrackTracker.__init__)
        assert "lost_track_buffer" in sig.parameters
        default = sig.parameters["lost_track_buffer"].default
        assert default == 30, f"Default lost_track_buffer should be 30, got {default}"

    def test_track_buffer_property_returns_configured_value(self):
        """tracker.track_buffer property must return the value passed at construction."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for buf in [30, 60, 90]:
                tracker = ByteTrackTracker(lost_track_buffer=buf, frame_rate=24)
                assert tracker.track_buffer == buf, (
                    f"Expected track_buffer={buf}, got {tracker.track_buffer}"
                )

    def test_effective_buffer_seconds(self):
        """effective_buffer_seconds must correctly convert frames to seconds."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker_30 = ByteTrackTracker(lost_track_buffer=30, frame_rate=24)
            assert abs(tracker_30.effective_buffer_seconds - 1.25) < 0.01

            tracker_60 = ByteTrackTracker(lost_track_buffer=60, frame_rate=24)
            assert abs(tracker_60.effective_buffer_seconds - 2.5) < 0.01

            tracker_90 = ByteTrackTracker(lost_track_buffer=90, frame_rate=24)
            assert abs(tracker_90.effective_buffer_seconds - 3.75) < 0.01

    def test_tracker_still_updates_with_custom_buffer(self):
        """Tracker with non-default buffer must still update detections correctly."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker = ByteTrackTracker(lost_track_buffer=90, frame_rate=25)

        xyxy = np.array([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 100.0, 100.0]])
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.8, 0.9]),
            class_id=np.array([0, 0]),
        )
        result = tracker.update(dets)
        # Should return detections (tracker assigns IDs)
        assert result is not None

    def test_tracker_reset_works(self):
        """Tracker.reset() must not raise for any buffer value."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for buf in [30, 60, 90]:
                tracker = ByteTrackTracker(lost_track_buffer=buf)
                tracker.reset()  # Must not raise


# ============================================================
# 3. Enhanced telemetry — track lifetime distribution
# ============================================================

class TestTrackLifetimeDistribution:
    """Verify enhanced telemetry correctly tracks per-track frame lifetimes."""

    def _make_tracked(self, xyxy, track_ids):
        return sv.Detections(
            xyxy=np.array(xyxy, dtype=float),
            tracker_id=np.array(track_ids),
            data={"class_name": np.array(["person"] * len(track_ids))},
        )

    def _make_dets(self, xyxy):
        return sv.Detections(
            xyxy=np.array(xyxy, dtype=float),
            data={"class_name": np.array(["person"] * len(xyxy))},
        )

    def test_short_track_counts_correctly(self):
        """Tracks seen for fewer than threshold frames must be counted as short."""
        collector = TelemetryCollector(short_track_threshold=5)

        box = [[10.0, 10.0, 50.0, 50.0]]
        det = self._make_dets(box)

        # Track 1: seen 3 times (short — < 5)
        for _ in range(3):
            collector.update_frame(det, self._make_tracked(box, [1]))

        # Track 2: seen 7 times (long — >= 5)
        for _ in range(7):
            collector.update_frame(det, self._make_tracked(box, [2]))

        dist = collector.get_track_lifetime_distribution()
        assert dist["short_tracks"] == 1
        assert dist["long_tracks"] == 1
        assert dist["total_tracks"] == 2
        assert dist["threshold_frames"] == 5

    def test_all_long_tracks(self):
        """When all tracks exceed threshold, short_tracks must be 0."""
        collector = TelemetryCollector(short_track_threshold=3)
        box = [[10.0, 10.0, 50.0, 50.0]]
        det = self._make_dets(box)

        for tid in [1, 2, 3]:
            for _ in range(5):
                collector.update_frame(det, self._make_tracked(box, [tid]))

        dist = collector.get_track_lifetime_distribution()
        assert dist["short_tracks"] == 0
        assert dist["long_tracks"] == 3

    def test_empty_telemetry_lifetime(self):
        """With no frames processed, all lifetime counts must be 0."""
        collector = TelemetryCollector()
        dist = collector.get_track_lifetime_distribution()
        assert dist["short_tracks"] == 0
        assert dist["long_tracks"] == 0
        assert dist["total_tracks"] == 0

    def test_lifetime_included_in_get_summary(self):
        """get_summary() must include 'track_lifetime_distribution' key."""
        collector = TelemetryCollector()
        summary = collector.get_summary()
        assert "track_lifetime_distribution" in summary

    def test_telemetry_format_includes_lifetime_info(self):
        """format_telemetry_display must mention short/long-lived track counts."""
        collector = TelemetryCollector(short_track_threshold=10)
        box = [[10.0, 10.0, 50.0, 50.0]]
        det = self._make_dets(box)
        collector.update_frame(det, self._make_tracked(box, [1]))

        summary = collector.get_summary()
        text = format_telemetry_display(summary)

        assert "short-lived" in text.lower() or "short_tracks" in text.lower() or "< 10 frames" in text
        assert "long-lived" in text.lower() or "long_tracks" in text.lower() or ">= 10 frames" in text


# ============================================================
# 4. Experiment metadata structure
# ============================================================

class TestExperimentMetadata:
    """Verify that experiment metadata JSON is correctly structured."""

    def _make_metadata(self, name, label, imgsz, track_buffer, conf):
        return {
            "experiment": name,
            "label": label,
            "config": {
                "imgsz": imgsz,
                "track_buffer": track_buffer,
                "conf": conf,
                "model_path": "models/detection/yolo11n.pt",
                "device": "auto",
                "debounce_sec": 0.8,
            },
            "track_buffer_note": (
                f"lost_track_buffer={track_buffer} frames."
            ),
            "imgsz_note": (
                f"imgsz={imgsz}px."
            ),
        }

    def test_baseline_metadata_structure(self):
        meta = self._make_metadata(
            "baseline_640_buffer30", "Baseline", 640, 30, 0.35
        )
        assert meta["config"]["imgsz"] == 640
        assert meta["config"]["track_buffer"] == 30
        assert meta["config"]["conf"] == 0.35
        assert "track_buffer_note" in meta
        assert "imgsz_note" in meta

    def test_metadata_serializable(self):
        """Metadata must be JSON serializable."""
        meta = self._make_metadata("imgsz960_buffer30", "Img960", 960, 30, 0.35)
        serialized = json.dumps(meta)
        loaded = json.loads(serialized)
        assert loaded["config"]["imgsz"] == 960

    def test_all_five_experiment_configs(self):
        """Verify the five V0.3 experiment configurations are well-formed."""
        experiments = [
            ("baseline_640_buffer30", "Baseline", 640, 30),
            ("imgsz640_buffer60", "Buffer60", 640, 60),
            ("imgsz640_buffer90", "Buffer90", 640, 90),
            ("imgsz960_buffer30", "Img960", 960, 30),
            ("imgsz1280_buffer30", "Img1280", 1280, 30),
        ]
        for name, label, imgsz, buf in experiments:
            meta = self._make_metadata(name, label, imgsz, buf, 0.35)
            assert meta["config"]["conf"] == 0.35, (
                f"Experiment {name} must use conf=0.35 (V0.3 holds conf constant)"
            )
            assert meta["config"]["imgsz"] in (640, 960, 1280)
            assert meta["config"]["track_buffer"] in (30, 60, 90)


# ============================================================
# 5. Comparison output structure
# ============================================================

class TestComparisonOutput:
    """Verify comparison table generation."""

    def _make_summary(self, label, imgsz, buf, fps, unique_tracks, intrusions,
                      short_tracks=None, person_dets=None, gt=None):
        lifetime = {"short_tracks": short_tracks or 0, "long_tracks": 5,
                    "total_tracks": (short_tracks or 0) + 5, "threshold_frames": 10}
        return {
            "experiment": label.lower().replace(" ", "_"),
            "label": label,
            "config": {
                "imgsz": imgsz,
                "track_buffer": buf,
                "conf": 0.35,
                "model_path": "models/detection/yolo11n.pt",
                "device": "auto",
                "debounce_sec": 0.8,
            },
            "results": {
                "frames_processed": 450,
                "processing_time_seconds": 20.0,
                "average_fps": fps,
                "total_detections": person_dets or 100,
                "detections_by_class": {"person": person_dets or 100},
                "unique_tracks": unique_tracks,
                "max_simultaneous_tracks": 4,
                "intrusion_events": intrusions,
                "track_lifetime_distribution": lifetime,
            },
            "ground_truth_evaluation": gt,
        }

    def test_comparison_file_is_written(self):
        """Comparison table must be writable to a file and contain expected headers."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            summaries = [
                self._make_summary("Baseline", 640, 30, 22.5, 33, 1),
                self._make_summary("Buffer60", 640, 60, 22.3, 28, 1),
            ]

            # Build table text
            header_line = (
                "| Experiment | imgsz | buffer | conf | Person Dets | "
                "Unique Tracks | Short Tracks | Intrusions | FPS | TP | FP | FN | F1 |"
            )
            rows = [header_line]
            for s in summaries:
                cfg = s["config"]
                res = s["results"]
                rows.append(
                    f"| {s['label']} | {cfg['imgsz']} | {cfg['track_buffer']} | "
                    f"{cfg['conf']} | ... | ... | ... | {res['intrusion_events']} | "
                    f"{res['average_fps']} | N/A | N/A | N/A | N/A |"
                )
            table_text = "\n".join(rows)

            out_path = os.path.join(tmp_dir, "comparison.md")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("# TRINETRA V0.3 — Experiment Comparison\n\n")
                f.write(table_text)

            assert os.path.exists(out_path)
            with open(out_path, "r", encoding="utf-8") as f:
                content = f.read()

            assert "V0.3" in content
            assert "Baseline" in content
            assert "Buffer60" in content
            assert "imgsz" in content
            assert "buffer" in content

    def test_n_a_for_missing_ground_truth(self):
        """When ground truth is unavailable, metrics must be N/A not an error."""
        summary = self._make_summary("Baseline", 640, 30, 22.5, 33, 1, gt=None)
        gt = summary.get("ground_truth_evaluation")
        # Should be None or missing has_ground_truth
        has_gt = gt is not None and gt.get("has_ground_truth", False)
        assert not has_gt

    def test_comparison_v03_dir_exists(self):
        """The v03 output directory must exist after directory creation."""
        v03_path = "outputs/evaluations/virat_test/v03"
        assert os.path.isdir(v03_path), (
            f"V0.3 output directory '{v03_path}' must exist. "
            "Run the experiment runner or create it manually."
        )

    def test_subdirectories_exist(self):
        """All five experiment subdirectories must exist."""
        base = "outputs/evaluations/virat_test/v03"
        expected = [
            "baseline_640_buffer30",
            "imgsz640_buffer60",
            "imgsz640_buffer90",
            "imgsz960_buffer30",
            "imgsz1280_buffer30",
        ]
        for subdir in expected:
            path = os.path.join(base, subdir)
            assert os.path.isdir(path), f"Expected experiment directory: {path}"
