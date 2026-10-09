import warnings
from typing import Optional
import supervision as sv


class ByteTrackTracker:
    """Multi-object tracker utilizing ByteTrack via the supervision library.

    track_buffer (lost_track_buffer) definition
    -------------------------------------------
    Number of frames a lost track can remain 'alive' (buffered) before being
    permanently removed from the tracker's internal state.

    At typical surveillance FPS values:
        30 frames  ≈ 1.25 seconds  @ 24 FPS  (baseline)
        60 frames  ≈ 2.50 seconds  @ 24 FPS
        90 frames  ≈ 3.75 seconds  @ 24 FPS

    A larger buffer allows temporarily missed detections (e.g. occlusion,
    motion blur, small-object misses) to recover their original track ID if
    the object reappears within the buffer window.

    CAUTION: A larger buffer does NOT guarantee correct identity association.
    If two different objects occupy similar positions during the buffer period,
    ID switches can occur. Measure the actual effect; do not assume improvement.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 30,
    ):
        # Store the configured buffer for introspection / logging
        self._lost_track_buffer = int(lost_track_buffer)
        self._frame_rate = int(frame_rate)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            self.tracker = sv.ByteTrack(
                track_activation_threshold=track_activation_threshold,
                lost_track_buffer=lost_track_buffer,
                minimum_matching_threshold=minimum_matching_threshold,
                frame_rate=frame_rate,
            )

    @property
    def track_buffer(self) -> int:
        """Number of frames a lost track is buffered before removal."""
        return self._lost_track_buffer

    @property
    def effective_buffer_seconds(self) -> float:
        """Track buffer converted to approximate seconds at the configured FPS."""
        if self._frame_rate > 0:
            return round(self._lost_track_buffer / self._frame_rate, 2)
        return 0.0

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Update tracker with new detections and assign persistent track IDs.

        Args:
            detections: Detection instances from detector.

        Returns:
            sv.Detections: Detections updated with persistent tracker_id array.
        """
        if len(detections) == 0:
            return detections

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            tracked_detections = self.tracker.update_with_detections(detections)

        return tracked_detections

    def reset(self) -> None:
        """Reset internal tracker state."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            self.tracker.reset()
