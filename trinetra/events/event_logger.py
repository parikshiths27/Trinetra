from collections import deque
from datetime import datetime, timezone
import json
import os
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np


class TrackState:
    OUTSIDE = "OUTSIDE"
    INSIDE = "INSIDE"


class IntrusionEventLogger:
    """Manages spatial state transitions, temporal debouncing, trajectory history, and event logging."""

    def __init__(
        self,
        fps: float = 25.0,
        debounce_seconds: float = 1.2,
        stale_track_timeout: int = 30,
        trajectory_history_len: int = 15,
        is_live_stream: bool = False,
        max_events: Optional[int] = None,
    ):
        self.fps = float(fps) if fps > 0 else 25.0
        self.debounce_seconds = float(debounce_seconds)
        self.frames_required = max(1, round(self.fps * self.debounce_seconds))
        self.stale_track_timeout = int(stale_track_timeout)
        self.trajectory_history_len = int(trajectory_history_len)
        self.is_live_stream = is_live_stream

        # Per-track states
        # track_id -> TrackState.OUTSIDE | TrackState.INSIDE
        self._states: Dict[int, str] = {}
        # track_id -> int (consecutive frames inside zone)
        self._inside_counters: Dict[int, int] = {}
        # track_id -> int (last frame number this track was observed)
        self._last_seen_frame: Dict[int, int] = {}
        # track_id -> collections.deque of (frame_number, (ref_x, ref_y))
        self._trajectories: Dict[int, Deque[Tuple[int, Tuple[int, int]]]] = {}

        # Logged events
        self.events = [] if max_events is None else deque(maxlen=max_events)
        self._event_count = 0
        self._inside_since: Dict[int, float] = {}
        # An empty tuple inside a polygon requires an observed outside position
        # and an uninterrupted transition and debounce interval.
        self.entry_uncertainty: dict[int, tuple] = {}

        # Currently trespassing tracks in the latest frame
        self._currently_intruding_track_ids: set[int] = set()

    @property
    def total_events(self) -> int:
        return self._event_count

    def is_active_intrusion(self) -> bool:
        """Returns True if at least one track is currently confirmed inside the zone."""
        return len(self._currently_intruding_track_ids) > 0

    def has_confirmed_entry(self) -> bool:
        return any(self.entry_uncertainty.get(tid) == () for tid in self._currently_intruding_track_ids)

    def get_track_history(self, track_id: int) -> List[Tuple[int, Tuple[int, int]]]:
        """Retrieve recent trajectory points for a given track ID.

        Args:
            track_id: Integer tracker ID.

        Returns:
            List[Tuple[frame_number, (x, y)]]: Up to trajectory_history_len recent points.
        """
        if track_id in self._trajectories:
            return list(self._trajectories[track_id])
        return []

    def update_track(
        self,
        track_id: int,
        ref_point: Tuple[int, int],
        is_inside_zone: bool,
        frame_number: int,
        object_class: str,
        confidence: float,
        observation_time: Optional[float] = None,
        quality_flags=(),
    ) -> Optional[Dict[str, Any]]:
        """Update spatial state and trajectory for an active track.

        Args:
            track_id: Persistent tracking ID.
            ref_point: Bottom-center reference coordinates (ref_x, ref_y).
            is_inside_zone: Boolean indicating if reference point is in polygon zone.
            frame_number: Current frame index.
            object_class: Detected class name (e.g. 'person').
            confidence: Detection confidence score.

        Returns:
            Optional[Dict[str, Any]]: Intrusion event dict if confirmed on this frame, else None.
        """
        # Opt-in elapsed-time debounce for live frames; file callers retain the
        # existing consecutive-frame algorithm. Missing observations cannot
        # contribute to an unconfirmed live dwell interval.
        adjacent = track_id in self._last_seen_frame and self._last_seen_frame[track_id] == frame_number - 1
        # File-mode thresholds count observed samples. Preserve those candidate
        # records across a miss, but invalidate the evidence needed to score them.
        if (not adjacent and observation_time is not None) or "track_class_changed" in quality_flags:
            self._inside_since.pop(track_id, None)
            self._inside_counters[track_id] = 0
            self._states.pop(track_id, None)
            self._currently_intruding_track_ids.discard(track_id)
        if is_inside_zone:
            reasons = self.entry_uncertainty.get(track_id, ("entry_not_observed",))
            if not adjacent:
                reasons = ("entry_not_observed",)
            self.entry_uncertainty[track_id] = tuple(dict.fromkeys((*reasons, *quality_flags)))
        else:
            self.entry_uncertainty[track_id] = ()
        # 1. Update last observed frame
        self._last_seen_frame[track_id] = frame_number

        # 2. Append to rolling trajectory buffer
        if track_id not in self._trajectories:
            self._trajectories[track_id] = deque(maxlen=self.trajectory_history_len)
        self._trajectories[track_id].append((frame_number, (int(ref_point[0]), int(ref_point[1]))))

        # 3. Initialize track state if new
        if track_id not in self._states:
            self._states[track_id] = TrackState.OUTSIDE
            self._inside_counters[track_id] = 0

        current_state = self._states[track_id]
        event_emitted = None

        if is_inside_zone:
            if current_state == TrackState.OUTSIDE:
                # Accumulate confirmation frames
                self._inside_counters[track_id] += 1

                # Check if confirmation threshold reached
                if observation_time is None:
                    confirmed = self._inside_counters[track_id] >= self.frames_required
                else:
                    since = self._inside_since.setdefault(track_id, observation_time)
                    confirmed = observation_time - since >= self.debounce_seconds
                if confirmed:
                    # Transition to INSIDE
                    self._states[track_id] = TrackState.INSIDE
                    self._currently_intruding_track_ids.add(track_id)

                    # Generate INTRUSION event
                    hist = self.get_track_history(track_id)
                    traj_points = [list(pt) for _, pt in hist]
                    event_emitted = self._create_event(
                        event_type="INTRUSION",
                        track_id=track_id,
                        object_class=object_class,
                        confidence=confidence,
                        frame_number=frame_number,
                        ref_point=ref_point,
                        trajectory=traj_points,
                    )
                    self.events.append(event_emitted)
                    uncertain = self.entry_uncertainty[track_id]
                    event_emitted.update(confirmation="uncertain" if uncertain else "debounce_confirmed",
                                         uncertainty_reasons=list(uncertain))
                    self._event_count += 1
            else:
                # Object is already confirmed INSIDE — keep active, do NOT re-trigger event
                self._currently_intruding_track_ids.add(track_id)
        else:
            # Object is OUTSIDE zone
            self._inside_since.pop(track_id, None)
            if current_state == TrackState.INSIDE:
                # Transition back to OUTSIDE
                self._states[track_id] = TrackState.OUTSIDE
                self._inside_counters[track_id] = 0
                self._currently_intruding_track_ids.discard(track_id)
            else:
                # Track exited or remained outside before reaching confirmation threshold
                # Reset counter to 0 (prevents accumulator carryover)
                self._inside_counters[track_id] = 0
                self._currently_intruding_track_ids.discard(track_id)

        return event_emitted

    def clear_tracking(self) -> None:
        """Forget identity/dwell state after discontinuity, retaining event history."""
        for mapping in (self._states, self._inside_counters, self._inside_since, self.entry_uncertainty,
                        self._last_seen_frame, self._trajectories):
            mapping.clear()
        self._currently_intruding_track_ids.clear()

    def retain_visible_alerts(self, track_ids) -> None:
        """Do not draw a live alert for a target absent from the current frame."""
        self._currently_intruding_track_ids.intersection_update(track_ids)

    def get_all_recent_trajectories(self) -> List[Dict[str, Any]]:
        """Return rolling trajectory history for all tracked targets currently in memory."""
        results = []
        for t_id in sorted(self._trajectories.keys()):
            pts = [list(pt) for _, pt in self._trajectories[t_id]]
            results.append({
                "track_id": t_id,
                "trajectory": pts,
            })
        return results

    def cleanup_stale_tracks(self, current_frame_number: int) -> None:
        """Purge tracks not seen for longer than stale_track_timeout frames."""
        stale_ids = [
            t_id
            for t_id, last_f in self._last_seen_frame.items()
            if (current_frame_number - last_f) > self.stale_track_timeout
        ]

        for t_id in stale_ids:
            self.entry_uncertainty.pop(t_id, None)
            self._states.pop(t_id, None)
            self._inside_counters.pop(t_id, None)
            self._inside_since.pop(t_id, None)
            self._last_seen_frame.pop(t_id, None)
            self._trajectories.pop(t_id, None)
            self._currently_intruding_track_ids.discard(t_id)

    def _create_event(
        self,
        event_type: str,
        track_id: int,
        object_class: str,
        confidence: float,
        frame_number: int,
        ref_point: Optional[Tuple[int, int]] = None,
        trajectory: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        """Construct structured event dictionary."""
        now_utc = datetime.now(timezone.utc).isoformat()
        video_time_sec = round(float(frame_number) / self.fps, 2)

        event: Dict[str, Any] = {
            "event_type": event_type,
            "track_id": int(track_id),
            "object_class": str(object_class),
            "confidence": round(float(confidence), 3),
            "frame_number": int(frame_number),
            "timestamp": now_utc,
        }

        if not self.is_live_stream:
            event["video_time_sec"] = video_time_sec

        if ref_point is not None:
            event["reference_point"] = [int(ref_point[0]), int(ref_point[1])]

        if trajectory is not None:
            event["trajectory"] = trajectory

        return event

    def save_events(self, output_path: str) -> None:
        """Write recorded events to a formatted JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(list(self.events), f, indent=2)
        print(f"[TRINETRA] Saved {len(self.events)} intrusion event(s) to '{output_path}'.")
