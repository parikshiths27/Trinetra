import json
import os
import tempfile
import pytest
from trinetra.events.event_logger import IntrusionEventLogger, TrackState


def test_time_based_debounce_frame_calculation():
    """Verify runtime debounce frame calculation: max(1, round(fps * debounce_seconds))."""
    logger = IntrusionEventLogger(fps=25.0, debounce_seconds=1.2)
    assert logger.frames_required == 30  # round(25 * 1.2) = 30

    logger_fast = IntrusionEventLogger(fps=10.0, debounce_seconds=0.3)
    assert logger_fast.frames_required == 3  # round(10 * 0.3) = 3

    logger_instant = IntrusionEventLogger(fps=30.0, debounce_seconds=0.01)
    assert logger_instant.frames_required == 1  # max(1, round(...)) = 1


def test_outside_to_inside_transition():
    """Object outside zone transitions to inside after accumulating required frames."""
    # 10 fps, 0.3s -> 3 frames required
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.3)
    assert logger.frames_required == 3

    # Frame 1: inside (count=1, no event)
    ev1 = logger.update_track(track_id=1, ref_point=(100, 200), is_inside_zone=True,
                              frame_number=1, object_class="person", confidence=0.92)
    assert ev1 is None
    assert logger.total_events == 0
    assert logger._states[1] == TrackState.OUTSIDE

    # Frame 2: inside (count=2, no event)
    ev2 = logger.update_track(track_id=1, ref_point=(100, 205), is_inside_zone=True,
                              frame_number=2, object_class="person", confidence=0.93)
    assert ev2 is None
    assert logger.total_events == 0
    assert logger._states[1] == TrackState.OUTSIDE

    # Frame 3: inside (count=3 == frames_required -> EVENT FIRED!)
    ev3 = logger.update_track(track_id=1, ref_point=(100, 210), is_inside_zone=True,
                              frame_number=3, object_class="person", confidence=0.94)
    assert ev3 is not None
    assert ev3["event_type"] == "INTRUSION"
    assert ev3["track_id"] == 1
    assert ev3["object_class"] == "person"
    assert ev3["frame_number"] == 3
    assert logger.total_events == 1
    assert logger._states[1] == TrackState.INSIDE


def test_no_repeated_events_while_remaining_inside():
    """An object staying inside zone for multiple frames does NOT emit repeated events."""
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.2)  # 2 frames required
    assert logger.frames_required == 2

    logger.update_track(1, (100, 200), True, 1, "person", 0.9)
    ev = logger.update_track(1, (100, 201), True, 2, "person", 0.9)
    assert ev is not None
    assert logger.total_events == 1

    # Frames 3, 4, 5 still inside
    for f in range(3, 6):
        ev_subsequent = logger.update_track(1, (100, 202), True, f, "person", 0.9)
        assert ev_subsequent is None

    # Total events must remain exactly 1
    assert logger.total_events == 1


def test_inside_to_outside_transition():
    """Object transitioning outside resets state to OUTSIDE."""
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.1)  # 1 frame required
    logger.update_track(1, (100, 200), True, 1, "car", 0.88)
    assert logger._states[1] == TrackState.INSIDE
    assert logger.is_active_intrusion() is True

    # Move outside
    logger.update_track(1, (50, 50), False, 2, "car", 0.88)
    assert logger._states[1] == TrackState.OUTSIDE
    assert logger.is_active_intrusion() is False


def test_debounce_reset_on_early_exit():
    """User Change 5: If a track exits before reaching debounce threshold:
    a. No INTRUSION event is emitted.
    b. The track's confirmation counter resets to 0.
    c. When re-entering, it must accumulate frames_required fresh confirmation frames.
    """
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.3)
    assert logger.frames_required == 3

    # Frame 1: inside (counter=1)
    logger.update_track(1, (100, 200), True, 1, "person", 0.9)
    assert logger._inside_counters[1] == 1
    assert logger.total_events == 0

    # Frame 2: inside (counter=2, one less than frames_required)
    logger.update_track(1, (100, 205), True, 2, "person", 0.9)
    assert logger._inside_counters[1] == 2
    assert logger.total_events == 0

    # Frame 3: EXITS before reaching threshold!
    logger.update_track(1, (20, 20), False, 3, "person", 0.9)
    # (a) No INTRUSION emitted
    assert logger.total_events == 0
    # (b) Counter resets to 0
    assert logger._inside_counters[1] == 0
    assert logger._states[1] == TrackState.OUTSIDE

    # (c) Re-enters on frame 4: must accumulate 3 fresh frames
    # Frame 4 (re-entry 1): counter=1, no event
    logger.update_track(1, (100, 200), True, 4, "person", 0.9)
    assert logger._inside_counters[1] == 1
    assert logger.total_events == 0

    # Frame 5 (re-entry 2): counter=2, no event
    logger.update_track(1, (100, 205), True, 5, "person", 0.9)
    assert logger._inside_counters[1] == 2
    assert logger.total_events == 0

    # Frame 6 (re-entry 3 == frames_required): EVENT FIRES!
    ev = logger.update_track(1, (100, 210), True, 6, "person", 0.9)
    assert ev is not None
    assert ev["event_type"] == "INTRUSION"
    assert logger.total_events == 1


def test_per_track_trajectory_buffer():
    """User Change 3: Rolling trajectory buffer (maxlen=15) stores (frame_number, (x, y))
    and is purged when track goes stale.
    """
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.1, trajectory_history_len=15, stale_track_timeout=30)

    # Feed 20 frames for track 42
    for f in range(1, 21):
        logger.update_track(42, (f * 10, f * 5), False, f, "person", 0.95)

    history = logger.get_track_history(42)
    # Must only contain the last 15 entries (frames 6 to 20)
    assert len(history) == 15
    assert history[0] == (6, (60, 30))
    assert history[-1] == (20, (200, 100))

    # Fast forward frame counter by 35 frames without observing track 42
    logger.cleanup_stale_tracks(current_frame_number=56)
    # Stale track buffer must be purged
    assert logger.get_track_history(42) == []
    assert 42 not in logger._states


def test_multiple_independent_tracks():
    """State and counters are tracked completely independently across track IDs."""
    logger = IntrusionEventLogger(fps=10.0, debounce_seconds=0.2)  # 2 frames required
    assert logger.frames_required == 2

    # Track 1 inside frame 1
    logger.update_track(1, (100, 100), True, 1, "person", 0.9)
    # Track 2 outside frame 1
    logger.update_track(2, (10, 10), False, 1, "car", 0.8)

    assert logger._inside_counters[1] == 1
    assert logger._inside_counters[2] == 0

    # Track 1 inside frame 2 -> triggers intrusion for track 1
    ev1 = logger.update_track(1, (100, 102), True, 2, "person", 0.9)
    assert ev1 is not None
    assert ev1["track_id"] == 1

    # Track 2 inside frame 2 -> counter becomes 1, no event yet
    ev2 = logger.update_track(2, (100, 100), True, 2, "car", 0.8)
    assert ev2 is None

    # Track 2 inside frame 3 -> triggers intrusion for track 2
    ev2_conf = logger.update_track(2, (100, 102), True, 3, "car", 0.8)
    assert ev2_conf is not None
    assert ev2_conf["track_id"] == 2

    assert logger.total_events == 2


def test_event_json_serialization():
    """Verify saved JSON output is well-formed with all mandatory fields."""
    logger = IntrusionEventLogger(fps=25.0, debounce_seconds=0.04)  # 1 frame
    logger.update_track(17, (500, 300), True, 100, "truck", 0.912)

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_file = os.path.join(tmp_dir, "events.json")
        logger.save_events(json_file)

        assert os.path.exists(json_file)
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert len(data) == 1
        ev = data[0]
        assert ev["event_type"] == "INTRUSION"
        assert ev["track_id"] == 17
        assert ev["object_class"] == "truck"
        assert ev["confidence"] == 0.912
        assert ev["frame_number"] == 100
        assert "timestamp" in ev
        assert ev["video_time_sec"] == 4.0  # 100 / 25


def test_recorded_candidate_after_miss_retains_evidence_without_confirming_entry():
    logger = IntrusionEventLogger(fps=10, debounce_seconds=.2)
    for frame, inside in [(1, False), (2, True), (4, True)]:
        event = logger.update_track(9, (50, 50), inside, frame, "object", .6)
    assert event["event_type"] == "INTRUSION" and event["confirmation"] == "uncertain"
    assert "entry_not_observed" in event["uncertainty_reasons"]
    assert logger.update_track(9, (50, 50), True, 5, "object", .6) is None
