import os
import time
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
import supervision as sv

from trinetra.evaluation.telemetry import TelemetryCollector
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.ingestion.base import VideoSource
from trinetra.perception.detector import YOLODetector
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.zones.virtual_fence import PolygonVirtualFence, compute_reference_point


class TrinetraPipeline:
    """Core computer vision pipeline for border surveillance.

    Decoupled from ingestion mechanism: executes the same perception, tracking,
    zone analysis, event debouncing, and annotation steps regardless of whether
    frames originate from an MP4 file or an RTSP network stream.
    """

    def __init__(
        self,
        video_source: VideoSource,
        detector: YOLODetector,
        tracker: ByteTrackTracker,
        zone: Optional[PolygonVirtualFence],
        event_logger: IntrusionEventLogger,
        output_video_path: Optional[str] = None,
        display_window: bool = False,
        window_name: str = "TRINETRA V0.1 — Intelligent Surveillance",
        security=None,
    ):
        self.source = video_source
        self.security = security
        self.last_observed_at = None
        self.previous_track_quality = {}
        self.detector = detector
        self.tracker = tracker
        self.zone = zone
        self.logger = event_logger
        self.output_video_path = output_video_path
        self.display_window = display_window
        self.window_name = window_name
        self.telemetry = TelemetryCollector()

        self.width = self.source.get_width()
        self.height = self.source.get_height()
        self.fps = self.source.get_fps()

        # Video writer (for file output mode)
        self.writer: Optional[cv2.VideoWriter] = None
        if self.output_video_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.output_video_path)), exist_ok=True)
            # Use mp4v or avc1 codec
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                self.output_video_path,
                fourcc,
                self.fps,
                (self.width, self.height),
            )
            if not self.writer.isOpened():
                self.source.release()
                raise RuntimeError("Annotated video writer unavailable")

    def run(self, max_frames: Optional[int] = None) -> Dict[str, Any]:
        """Execute the pipeline loop until EOF, stream termination, or user exit ('q').

        Args:
            max_frames: Optional frame limit (useful for testing or batch runs).

        Returns:
            Dict[str, Any]: Processing statistics.
        """
        frame_idx = 0
        start_time = time.perf_counter()
        last_frame_time = start_time
        current_fps = 0.0

        try:
            while self.source.is_opened():
                if max_frames is not None and frame_idx >= max_frames:
                    break

                ret, frame = self.source.read()
                if not ret or frame is None:
                    # End of file or stream loss
                    break

                if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
                    raise ValueError("Decoded frame resolution changed; stop and reselect the zone/output dimensions")

                frame_idx += 1
                now = time.perf_counter()
                dt = now - last_frame_time
                if dt > 0:
                    current_fps = 1.0 / dt
                last_frame_time = now

                # 1. Detection
                detections = self.detector.detect(frame)

                # 2. Tracking
                tracked_detections = self.tracker.update(detections)

                # Record frame telemetry
                self.telemetry.update_frame(detections, tracked_detections)

                # 3. Spatial & Intrusion Analysis
                annotated_frame = self._process_and_annotate(
                    frame=frame,
                    tracked=tracked_detections,
                    frame_number=frame_idx,
                    current_fps=current_fps,
                )

                # 4. Periodic stale track cleanup
                if frame_idx % 15 == 0:
                    self.logger.cleanup_stale_tracks(frame_idx)

                # 5. Output sinks
                if self.writer is not None:
                    self.writer.write(annotated_frame)

                if self.display_window:
                    cv2.imshow(self.window_name, annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print("\n[TRINETRA] Early termination requested by user ('q').")
                        break

        finally:
            self._cleanup()

        total_time = max(0.001, time.perf_counter() - start_time)
        avg_fps = frame_idx / total_time
        self.telemetry.update_events(self.logger.total_events)

        stats = {
            "security": self.security.summary() if self.security else {"faces_requested": False, "risk_requested": False},
            "monitoring_mode": "polygon" if self.zone is not None else "detection-only",
            "frames_processed": frame_idx,
            "processing_time_sec": round(total_time, 2),
            "average_fps": round(avg_fps, 2),
            "intrusion_events": self.logger.total_events,
            "total_detections": self.telemetry.total_detections,
            "detections_by_class": dict(self.telemetry.detections_by_class),
            "unique_tracks": len(self.telemetry.unique_track_ids),
            "max_simultaneous_tracks": self.telemetry.max_simultaneous_tracks,
            "track_lifetime_distribution": self.telemetry.get_track_lifetime_distribution(),
        }
        return stats

    def _process_and_annotate(
        self,
        frame: np.ndarray,
        tracked: sv.Detections,
        frame_number: int,
        current_fps: float,
    ) -> np.ndarray:
        """Evaluate tracks against zone, trigger events, and draw rich HUD overlay."""
        # 1. Evaluate each track against virtual fence
        active_track_ids = []
        security_tracks = []
        current_quality = {}
        fence_fields = {"fence_id": "configured-polygon", "fence_name": self.zone.name} if self.zone else {}
        observed_at = time.perf_counter() if self.logger.is_live_stream else (frame_number-1)/max(.001, self.fps)
        gap = self.last_observed_at is not None and self.security and self.security.risk and (
            observed_at - self.last_observed_at > self.security.risk.rules.max_observation_gap)
        self.last_observed_at = observed_at
        is_any_intrusion_in_frame = False

        if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
            xyxy_boxes = tracked.xyxy
            track_ids = tracked.tracker_id
            confidences = tracked.confidence if tracked.confidence is not None else np.ones(len(track_ids))
            class_names = tracked.data.get("class_name", ["target"] * len(track_ids))

            for i in range(len(track_ids)):
                t_id = int(track_ids[i])
                active_track_ids.append(t_id)
                box = xyxy_boxes[i]
                conf = float(confidences[i])
                c_name = str(class_names[i])

                # Bottom-center reference point
                ref_point = compute_reference_point(box)
                inside = self.zone.contains_point(ref_point) if self.zone is not None else False
                edge = box[0] <= 0 or box[1] <= 0 or box[2] >= frame.shape[1]-1 or box[3] >= frame.shape[0]-1
                prior = self.previous_track_quality.get(t_id)
                flags = []
                if prior is None:
                    flags.append("no_adjacent_track_observation")
                elif prior[0] != c_name:
                    flags.append("track_class_changed")
                if edge or (prior and prior[1]):
                    flags.append("box_at_frame_edge")
                if gap:
                    flags.append("observation_gap")
                current_quality[t_id] = (c_name, edge)

                # Update state machine and debouncer
                event = self.logger.update_track(
                    track_id=t_id,
                    ref_point=ref_point,
                    is_inside_zone=inside,
                    frame_number=frame_number,
                    object_class=c_name,
                    confidence=conf,
                    observation_time=observed_at if self.logger.is_live_stream else None,
                    quality_flags=flags,
                )
                security_tracks.append(dict(track_id=t_id, class_name=c_name, bbox=tuple(float(v) for v in box),
                    inside=inside, confirmed=t_id in self.logger._currently_intruding_track_ids,
                    uncertainty=(self.logger.entry_uncertainty[t_id] if inside else flags) if self.zone else ()))
                if event:
                    event.update(**fence_fields, observed_at=observed_at,
                                 quality=dict(flags=flags, detector_confidence=conf),
                                 time_base="monotonic_decode" if self.logger.is_live_stream else "video_seconds")
                    print(
                        f"\n[{event['confirmation']}] Frame {frame_number} | INTRUSION "
                        f"Track #{t_id} ({c_name}, conf: {conf:.2f})"
                    )

        self.previous_track_quality = current_quality
        self.logger.retain_visible_alerts(active_track_ids)
        if self.security:
            self.security.step(frame, security_tracks, observed_at, fence_fields=fence_fields)
        is_any_intrusion_in_frame = self.logger.is_active_intrusion()

        # 2. Draw Virtual Fence overlay
        if self.zone is not None:
            frame = self.zone.draw(frame, is_alert=self.logger.has_confirmed_entry())

        # 3. Draw tracked targets
        if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
            for i in range(len(tracked.tracker_id)):
                t_id = int(tracked.tracker_id[i])
                box = tracked.xyxy[i]
                conf = float(tracked.confidence[i]) if tracked.confidence is not None else 1.0
                c_name = str(tracked.data.get("class_name", ["target"])[i])
                x1, y1, x2, y2 = [int(v) for v in box]

                ref_point = compute_reference_point(box)
                present = t_id in self.logger._currently_intruding_track_ids
                is_intruding = present and not self.logger.entry_uncertainty[t_id]

                # Colors: Red for intruding, Cyan for normal
                color = (0, 0, 255) if is_intruding else (255, 200, 0)

                # Bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label background & text
                label = f"{c_name.upper()} #{t_id} ({conf:.2f})"
                if present and not is_intruding:
                    label += " | entry uncertain"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                label_y1 = max(0, y1 - th - baseline - 4)
                cv2.rectangle(
                    frame,
                    (x1, label_y1),
                    (x1 + tw + 6, label_y1 + th + baseline + 4),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, label_y1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

                # Reference point dot (bottom center)
                cv2.circle(frame, ref_point, 5, (0, 0, 255) if is_intruding else (0, 255, 0), -1)
                cv2.circle(frame, ref_point, 7, (255, 255, 255), 1)

        # 4. Render HUD Information Bar (Top)
        hud_bg = frame[:40, :].copy()
        cv2.rectangle(frame, (0, 0), (self.width, 38), (20, 20, 20), -1)

        hud_text = (
            f"TRINETRA {'POLYGON' if self.zone is not None else 'DETECTION ONLY'} | FPS: {current_fps:4.1f} | "
            f"Active Tracks: {len(active_track_ids)} | "
            f"Intrusions Logged: {self.logger.total_events}"
        )
        cv2.putText(
            frame,
            hud_text,
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        # 5. Prominent Intrusion Warning Banner if intrusion is active
        if is_any_intrusion_in_frame:
            # Flashing or prominent red banner at top-center
            banner_text = " CONFIRMED ENTRY " if self.logger.has_confirmed_entry() else " INSIDE / ENTRY UNCERTAIN "
            (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
            bx1 = (self.width - bw) // 2
            by1 = 45
            cv2.rectangle(frame, (bx1 - 10, by1), (bx1 + bw + 10, by1 + bh + 14), (0, 0, 220), -1)
            cv2.rectangle(frame, (bx1 - 10, by1), (bx1 + bw + 10, by1 + bh + 14), (255, 255, 255), 2)
            cv2.putText(
                frame,
                banner_text,
                (bx1, by1 + bh + 6),
                cv2.FONT_HERSHEY_DUPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if self.security:
            self.security.annotate(frame, security_tracks, observed_at)
        return frame

    def _cleanup(self) -> None:
        """Release all allocated media resources."""
        if self.security:
            self.security.close(self.last_observed_at)
        self.source.release()
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.display_window:
            cv2.destroyAllWindows()
