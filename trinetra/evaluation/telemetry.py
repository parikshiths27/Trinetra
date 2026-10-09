from collections import Counter
from typing import Any, Dict, List, Optional, Set
import supervision as sv


class TelemetryCollector:
    """Collects runtime detection, tracking, and event telemetry.

    NOTE: Telemetry values represent system activity and runtime metrics only.
    They do NOT represent precision, recall, or accuracy without ground-truth comparison.

    Track Fragmentation (qualitative)
    ----------------------------------
    The number of unique track IDs that remain alive for fewer than
    `short_track_threshold` frames is used as a *qualitative* fragmentation
    indicator.  A high ratio of short-lived tracks relative to the expected
    number of physical objects suggests that ByteTrack is frequently losing
    and re-assigning tracks (fragmentation).

    This is NOT a formal MOTA/IDF1 metric; formal tracking accuracy requires
    matched ground-truth tracklets.
    """

    DEFAULT_SHORT_TRACK_THRESHOLD = 10  # frames

    def __init__(self, short_track_threshold: int = DEFAULT_SHORT_TRACK_THRESHOLD):
        self.total_detections: int = 0
        self.detections_by_class: Counter = Counter()
        self.unique_track_ids: Set[int] = set()
        self.max_simultaneous_tracks: int = 0
        self.intrusion_events: int = 0

        # Per-track lifetime accounting (track_id -> frame count seen)
        self._track_frame_counts: Dict[int, int] = {}

        # Threshold below which a track is considered 'short-lived' (fragmentation indicator)
        self.short_track_threshold: int = int(short_track_threshold)

    def update_frame(self, detections: sv.Detections, tracked: sv.Detections) -> None:
        """Record detection and tracking counts for a single processed frame."""
        # 1. Raw Detections Telemetry
        num_dets = len(detections.xyxy) if detections.xyxy is not None else 0
        self.total_detections += num_dets

        if num_dets > 0 and detections.data and "class_name" in detections.data:
            for cls_name in detections.data["class_name"]:
                self.detections_by_class[str(cls_name)] += 1

        # 2. Tracking Telemetry
        if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
            num_active = len(tracked.tracker_id)
            if num_active > self.max_simultaneous_tracks:
                self.max_simultaneous_tracks = num_active

            for t_id in tracked.tracker_id:
                tid_int = int(t_id)
                self.unique_track_ids.add(tid_int)
                # Increment per-track frame counter
                self._track_frame_counts[tid_int] = self._track_frame_counts.get(tid_int, 0) + 1

    def update_events(self, total_intrusion_events: int) -> None:
        """Update total confirmed intrusion events count."""
        self.intrusion_events = total_intrusion_events

    def get_track_lifetime_distribution(self) -> Dict[str, int]:
        """Return distribution of track lifetimes relative to the short-track threshold.

        Returns:
            dict with keys:
                'short_tracks'  — unique tracks seen for fewer than `short_track_threshold` frames
                'long_tracks'   — unique tracks seen for at least `short_track_threshold` frames
                'total_tracks'  — total unique tracks
                'threshold_frames' — the configured threshold boundary
        """
        short = sum(1 for cnt in self._track_frame_counts.values() if cnt < self.short_track_threshold)
        long_lived = sum(1 for cnt in self._track_frame_counts.values() if cnt >= self.short_track_threshold)
        return {
            "short_tracks": short,
            "long_tracks": long_lived,
            "total_tracks": len(self._track_frame_counts),
            "threshold_frames": self.short_track_threshold,
        }

    def get_summary(self) -> Dict[str, Any]:
        """Return structured summary dictionary of all collected telemetry."""
        lifetime_dist = self.get_track_lifetime_distribution()
        return {
            "total_detections": self.total_detections,
            "detections_by_class": dict(self.detections_by_class),
            "unique_tracks": len(self.unique_track_ids),
            "max_simultaneous_tracks": self.max_simultaneous_tracks,
            "intrusion_events": self.intrusion_events,
            "track_lifetime_distribution": lifetime_dist,
        }


def format_telemetry_display(telemetry: Dict[str, Any]) -> str:
    """Format detection, tracking, and event telemetry into standard terminal report."""
    dets_by_class = telemetry.get("detections_by_class", {})
    unique_tracks = telemetry.get("unique_tracks", 0)
    max_simultaneous = telemetry.get("max_simultaneous_tracks", 0)
    intrusions = telemetry.get("intrusion_events", 0)
    lifetime_dist = telemetry.get("track_lifetime_distribution", {})

    lines = [
        "DETECTION SUMMARY",
        "-----------------",
    ]
    if dets_by_class:
        for cls_name, count in sorted(dets_by_class.items(), key=lambda x: -x[1]):
            lines.append(f"{cls_name}: {count}")
    else:
        lines.append("No detections recorded.")

    lines.extend([
        "",
        "TRACKING SUMMARY",
        "----------------",
        f"unique tracks: {unique_tracks}",
        f"maximum simultaneous tracks: {max_simultaneous}",
    ])

    if lifetime_dist:
        threshold = lifetime_dist.get("threshold_frames", 10)
        short = lifetime_dist.get("short_tracks", 0)
        long_lived = lifetime_dist.get("long_tracks", 0)
        lines.extend([
            f"short-lived tracks (< {threshold} frames): {short}",
            f"long-lived tracks (>= {threshold} frames): {long_lived}",
            f"[NOTE] High short-lived track count may indicate track fragmentation.",
            f"       This is qualitative only — not a formal IDF1/MOTA metric.",
        ])

    lines.extend([
        "",
        "EVENT SUMMARY",
        "-------------",
        f"intrusions: {intrusions}",
        "",
        "[NOTE] System telemetry only. Detection confidence is NOT detection accuracy.",
        "Precision, recall, and accuracy are only evaluated when ground-truth is available.",
    ])

    return "\n".join(lines)
