"""Offline fence workflow tests: synthetic video, fake detections, no model/network access."""
import argparse
import json
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import supervision as sv

from scripts import select_zone
from scripts.run_live import parse_args as live_args
from trinetra.engine.live import LiveEngine
from trinetra.engine.pipeline import TrinetraPipeline
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.zones.configuration import (
    add_monitoring_args, load_profile, make_profile, monitoring_mode, resolve_polygon, validate_polygon,
)
from trinetra.zones.virtual_fence import PolygonVirtualFence


PIXELS = [[0, 0], [319, 0], [319, 239], [0, 239]]


def arguments(options=()):
    parser = argparse.ArgumentParser()
    parser.add_argument("--zone")
    parser.add_argument("--source")
    add_monitoring_args(parser)
    return parser.parse_args(options)


@pytest.mark.parametrize("options,expected", [
    ([], "detection-only"), (["--monitoring-mode", "detection-only"], "detection-only"),
    (["--zone", json.dumps(PIXELS), "--camera-fixed"], "polygon"),
    (["--monitoring-mode", "polygon", "--zone-config", "zone.json", "--camera-fixed"], "polygon"),
])
def test_mode_resolution(options, expected):
    assert monitoring_mode(arguments(options)) == expected


@pytest.mark.parametrize("options", [
    ["--monitoring-mode", "polygon"], ["--zone", "[]"],
    ["--zone-config", "zone.json"],
    ["--monitoring-mode", "detection-only", "--zone", "[]"],
    ["--zone", "[]", "--zone-config", "zone.json", "--camera-fixed"],
    ["--zone", "", "--camera-fixed"], ["--zone-config", "", "--camera-fixed"],
])
def test_ambiguous_or_unacknowledged_modes_rejected(options):
    with pytest.raises(ValueError):
        monitoring_mode(arguments(options))


@pytest.mark.parametrize("polygon", [
    None, {}, [], [[0, 0]]*3, [[0, 0], [1, 1], [2, 2]],
    [[0, 0], [1, 0], [True, 1]], [[0, 0], [1, 0], [float("nan"), 1]],
    [[0, 0], [1, 0], [float("inf"), 1]], [[0, 0], [1, 0], [-1, 1]],
    [[0, 0, 2], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1], [.8, 0]],
])
def test_bad_polygons_rejected(polygon):
    with pytest.raises(ValueError):
        validate_polygon(polygon)


def test_concave_polygon_remains_supported():
    points = [[0,0], [1,0], [.5,.5], [1,1], [0,1]]
    assert len(validate_polygon(points)) == 5


def test_video_profile_binding_resolution_and_pixel_mapping(tmp_path):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video one")
    profile = make_profile(source, (320,240), PIXELS)
    path = tmp_path / "zone.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    args = arguments(["--zone-config", str(path), "--source", str(source), "--camera-fixed"])
    np.testing.assert_allclose(resolve_polygon(args, (320,240)), PIXELS)
    with pytest.raises(ValueError, match="resolution"):
        resolve_polygon(args, (640,480))
    # Same path with different contents is a different source.
    source.write_bytes(b"video two")
    with pytest.raises(ValueError, match="different video"):
        resolve_polygon(args, (320,240))


def test_camera_profile_requires_explicit_matching_identity(tmp_path):
    profile = make_profile("unused", (320,240), PIXELS, camera_id="gate-east-view1")
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    for camera in (None, "gate-west"):
        with pytest.raises(ValueError, match="camera"):
            load_profile(path, camera_id=camera)
    assert load_profile(path, camera_id="gate-east-view1") == profile
    args = live_args(["--zone-config", str(path), "--camera-id", "gate-east-view1", "--camera-fixed"])
    assert args.zone_profile == profile and args.monitoring_mode == "polygon"


@pytest.mark.parametrize("key,value", [
    ("version", 2), ("coordinates", "pixels"), ("fixed_camera", False),
    ("resolution", [320, 0]), ("resolution", [320.0, 240]), ("source", {}),
])
def test_profile_schema_validation(tmp_path, key, value):
    profile = make_profile("unused", (320,240), PIXELS, camera_id="gate")
    profile[key] = value
    path = tmp_path / "zone.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(path, camera_id="gate")


def test_legacy_pixel_json_and_file_are_not_normalized(tmp_path):
    zone = json.dumps(PIXELS)
    path = tmp_path / "legacy.json"
    path.write_text(zone, encoding="utf-8")
    for value in (zone, str(path)):
        args = arguments(["--zone", value, "--camera-fixed"])
        np.testing.assert_allclose(resolve_polygon(args, (320,240)), PIXELS)
        with pytest.raises(ValueError, match="bounds"):
            resolve_polygon(args, (100,100))


def test_live_defaults_and_legacy_normalized_coordinates():
    assert live_args([]).monitoring_mode == "detection-only"
    args = live_args(["--zone", "[[0,0],[1,0],[1,1]]", "--camera-fixed"])
    assert args.zone == [(0,0), (1,0), (1,1)]


class Detector:
    def detect(self, frame):
        return sv.Detections(xyxy=np.array([[100,80,160,190]], dtype=float),
                             confidence=np.array([.9]), class_id=np.array([0]),
                             data={"class_name": np.array(["person"])})


class Tracker:
    def update(self, detections):
        detections.tracker_id = np.array([1])
        return detections

    def reset(self):
        pass


def source_for(frames):
    source = MagicMock()
    source.get_width.return_value = 320
    source.get_height.return_value = 240
    source.get_fps.return_value = 10
    source.read.side_effect = [(True, f.copy()) for f in frames] + [(False, None)]
    return source


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_keeps_detection_tracking_video_telemetry_and_existing_debounce(tmp_path, enabled):
    frame = np.zeros((240,320,3), dtype=np.uint8)
    source = source_for([frame]*4)
    logger = IntrusionEventLogger(fps=10, debounce_seconds=.2)
    path = tmp_path / "annotated.mp4"
    pipeline = TrinetraPipeline(source, Detector(), Tracker(),
        PolygonVirtualFence(PIXELS) if enabled else None, logger, str(path))
    stats = pipeline.run()
    assert stats["frames_processed"] == stats["total_detections"] == 4
    assert stats["unique_tracks"] == stats["max_simultaneous_tracks"] == 1
    assert stats["intrusion_events"] == int(enabled)
    assert stats["monitoring_mode"] == ("polygon" if enabled else "detection-only")
    assert logger.get_track_history(1)
    cap = cv2.VideoCapture(str(path))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
        ok, annotated = cap.read()
        assert ok and annotated[100,100].max() > 100  # Rendered tracked box survives encoding.
    finally:
        cap.release()
    source.release.assert_called_once()


def test_recorded_resolution_change_fails_before_detection_and_releases_resources():
    source = source_for([np.zeros((240,640,3), dtype=np.uint8)])
    detector = MagicMock()
    pipeline = TrinetraPipeline(source, detector, Tracker(), None, IntrusionEventLogger())
    with pytest.raises(ValueError, match="resolution changed"):
        pipeline.run()
    detector.detect.assert_not_called()
    source.release.assert_called_once()


def test_live_detection_only_never_emits_spatial_events():
    events = []
    engine = LiveEngine(Detector(), Tracker(), None, debounce=0, event_sink=lambda *e: events.append(e))
    for i in range(4):
        output = engine.process(np.zeros((240,320,3), dtype=np.uint8), i*.1)
    assert output.max() > 0 and engine.detector_observations == 4
    assert not events and engine.zone is None and engine.logger.total_events == 0
    assert engine.summary()["monitoring_mode"] == "detection-only"


def test_live_profile_resolution_mismatch_suspends_fencing_but_keeps_detection():
    events = []
    engine = LiveEngine(Detector(), Tracker(), [(0,0),(1,0),(1,1)], debounce=0,
                        zone_resolution=(640,480), event_sink=lambda *e: events.append(e))
    engine.process(np.zeros((240,320,3), dtype=np.uint8), 0)
    assert engine.fence_suspended and engine.zone is None and engine.detector_observations == 1
    assert events[0][1]["event_type"] == "FENCE_SUSPENDED"
    assert engine.logger.total_events == 0


def test_selector_maps_preview_edges_and_undo():
    selection = select_zone.ZoneSelection((1920,1080), (960,540))
    selection.click(cv2.EVENT_LBUTTONDOWN, 959, 539)
    assert selection.points == [(1919,1079)]
    selection.click(cv2.EVENT_LBUTTONDOWN, 960, 540)
    assert len(selection.points) == 1
    selection.click(cv2.EVENT_RBUTTONDOWN, 0, 0)
    assert selection.points == []


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320,240))
    assert writer.isOpened()
    for value in (0,80,160):
        writer.write(np.full((240,320,3), value, dtype=np.uint8))
    writer.release()
    return path


def test_selector_representative_frame(video):
    frame = select_zone.representative_frame(video, 1)
    assert frame.shape == (240,320,3) and 70 < frame.mean() < 90
    with pytest.raises(ValueError, match="decode"):
        select_zone.representative_frame(video, 100)


@pytest.mark.parametrize("save", [True, False])
def test_selector_save_and_cancel_without_gui(video, tmp_path, monkeypatch, save):
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    def clicks(title, callback):
        for x,y in PIXELS:
            callback(cv2.EVENT_LBUTTONDOWN, x, y)
    monkeypatch.setattr(cv2, "setMouseCallback", clicks)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: ord('s' if save else 'q'))
    path = tmp_path / "zone.json"
    assert select_zone.main(["--source", str(video), "--output", str(path), "--camera-fixed"]) == 0
    assert path.exists() == save
    if save:
        assert load_profile(path, video)["polygon"] == [[0,0],[1,0],[1,1],[0,1]]
        with pytest.raises(SystemExit):
            select_zone.main(["--source", str(video), "--output", str(path), "--camera-fixed"])


@pytest.mark.parametrize("polygon", [False, True])
def test_recorded_cli_modes_saved_profile_and_old_yaml(video, tmp_path, monkeypatch, polygon):
    from scripts import run_video
    monkeypatch.setattr(run_video, "YOLODetector", lambda **kwargs: Detector())
    monkeypatch.setattr(run_video, "ByteTrackTracker", lambda **kwargs: Tracker())
    config = tmp_path / "old.yaml"
    config.write_text("zone:\n  polygon: [[0,0], [1280,0], [1280,720], [0,720]]\n", encoding="utf-8")
    options = []
    if polygon:
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(make_profile(video, (320,240), PIXELS)), encoding="utf-8")
        options = ["--zone-config", str(path), "--camera-fixed", "--debounce", ".1"]
    monkeypatch.setattr(sys, "argv", ["run_video", "--source", str(video), "--eval",
        "--eval-dir", str(tmp_path/"eval"), "--config", str(config), "--no-display"] + options)
    run_video.main()
    output = tmp_path / "eval" / "input"
    summary = json.loads((output/"summary.json").read_text())
    assert summary["monitoring_mode"] == ("polygon" if polygon else "detection-only")
    assert summary["total_detections"] == 3 and summary["intrusion_events"] == int(polygon)
    assert len(json.loads((output/"events.json").read_text())) == int(polygon)
    assert (output/"result.mp4").stat().st_size > 0


def test_threshold_sweep_supports_detection_only(video, monkeypatch):
    from trinetra.evaluation import threshold_experiment
    monkeypatch.setattr(threshold_experiment, "YOLODetector", lambda **kw: Detector())
    monkeypatch.setattr(threshold_experiment, "ByteTrackTracker", lambda **kw: Tracker())
    results = threshold_experiment.run_threshold_experiment(str(video), None)
    assert len(results) == 4
    assert all(r["detections"] == 3 and r["intrusions"] == 0 for r in results)
