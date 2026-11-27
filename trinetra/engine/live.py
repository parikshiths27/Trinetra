"""Frame-level live integration using the existing detectors, tracker and fences.

No camera access or model construction here: dependencies can be tested offline.
"""
from collections import deque
from datetime import datetime, timezone
import time

import cv2
import numpy as np

from trinetra.anpr.video_diagnostic import is_vehicle_class
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.zones.virtual_fence import BoundaryLine, PolygonVirtualFence, compute_reference_point


class RunningMetric:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.maximum = 0.0
        self.recent = deque(maxlen=120)

    def add(self, value):
        value = float(value)
        self.count += 1
        self.total += value
        self.maximum = max(self.maximum, value)
        self.recent.append(value)

    def report(self):
        return {"samples": self.count, "mean": round(self.total / self.count, 3) if self.count else None,
                "max": round(self.maximum, 3) if self.count else None,
                "recent_p95": round(float(np.percentile(self.recent, 95)), 3) if self.recent else None}


class LiveEngine:
    def __init__(self, detector, tracker, polygon, vehicle_detector=None, vehicle_tracker=None,
                 anpr=None, debounce=1.2, max_gap=1.0, anpr_interval=1.0, cache_ttl=3.0,
                 max_anpr_tracks=2, max_tracks=128, event_sink=None, zone_resolution=None,
                 security=None, time_base="monotonic_decode"):
        self.detector, self.tracker = detector, tracker
        self.vehicle_detector, self.vehicle_tracker = vehicle_detector, vehicle_tracker
        self.anpr = anpr
        self.security, self.time_base = security, time_base
        self.polygon = polygon  # normalized decoded-frame coordinates; None disables fencing
        self.zone_resolution = tuple(zone_resolution) if zone_resolution else None
        self.fence_suspended = False
        self.fence = self.line = None
        self.fence_revision = 0
        self.fence_dirty = False
        self.max_gap, self.anpr_interval, self.cache_ttl = max_gap, anpr_interval, cache_ttl
        self.max_anpr_tracks, self.max_tracks = max_anpr_tracks, max_tracks
        self.event_sink = event_sink or (lambda kind, event: None)
        self.logger = IntrusionEventLogger(debounce_seconds=debounce, is_live_stream=True,
                                          max_events=256, trajectory_history_len=15)
        self.frames = 0
        self.epoch = 0
        self.previous_time = None
        self.shape = None
        self.zone = None
        self.positions = {}
        self.last_attempt = {}
        self.plate_cache = {}
        self.metrics = {name: RunningMetric() for name in (
            "object_inference_ms", "vehicle_inference_ms", "tracker_update_ms", "jpeg_encode_ms",
            "dashboard_pipe_ms", "anpr_ms", "pipeline_ms", "frame_age_ms")}
        self.anpr_errors = 0
        self.anpr_batches = 0
        self.plate_observations = 0
        self.ocr_readings = 0
        self.detector_observations = 0
        self.crossings = 0
        self.track_overflow = 0
        self.current_tracks = []
        self.capture_sequence = self.previous_sequence = None

    def apply_fence(self, revision, fence):
        if revision == self.fence_revision:
            return
        self.fence_revision = revision
        if fence == self.fence and (fence or self.polygon is None) and not self.fence_suspended:
            return
        self.fence = fence
        self.polygon = fence["points"] if fence and fence["kind"] == "polygon" else None
        self.zone_resolution = tuple(fence["resolution"]) if fence else None
        self.zone = self.line = None
        self.fence_suspended = False
        self.fence_dirty = True
        self.positions.clear()
        self.logger.clear_tracking()
        if self.security and self.security.risk:
            self.security.risk.reset()
            self.security.risk_cache.clear()

    def fence_fields(self):
        if self.fence:
            return {"fence_id": self.fence["id"], "fence_name": self.fence["name"]}
        return {"fence_id": "configured-polygon", "fence_name": self.zone.name} if self.zone else {}

    def reset_tracking(self, reason):
        if self.line:
            self.line.history.clear()
        if self.security:
            self.security.reset()
        for tracker in (self.tracker, self.vehicle_tracker):
            if tracker is not None:
                tracker.reset()
        self.epoch += 1
        self.current_tracks = []
        self.previous_sequence = None
        self.logger.clear_tracking()
        self.positions.clear()
        self.last_attempt.clear()
        self.plate_cache.clear()
        self.event_sink("status", {"event_type": "TRACKING_RESET", "reason": reason,
                                   "epoch": self.epoch, "timestamp": datetime.now(timezone.utc).isoformat()})

    def _detect_track(self, frame, detector, tracker, vehicle=False):
        if detector is None:
            return []
        start = time.perf_counter()
        detections = detector.detect(frame)
        name = "vehicle_inference_ms" if vehicle else "object_inference_ms"
        self.metrics[name].add((time.perf_counter() - start) * 1000)
        if not vehicle and self.vehicle_detector is not None and len(detections):
            names = detections.data.get("class_name", ["object"] * len(detections))
            detections = detections[np.array([not is_vehicle_class(str(n)) for n in names])]
        # Bound tracker/state costs in crowded scenes by keeping top confidence detections.
        if len(detections) > self.max_tracks:
            self.track_overflow += len(detections) - self.max_tracks
            detections = detections[np.argsort(detections.confidence)[-self.max_tracks:]]
        self.detector_observations += len(detections)
        start = time.perf_counter()
        tracked = tracker.update(detections)  # Empty updates age ByteTrack tracks too.
        self.metrics["tracker_update_ms"].add((time.perf_counter() - start) * 1000)
        items = []
        if tracked.tracker_id is not None:
            for i, tid in enumerate(tracked.tracker_id):
                items.append({"track_id": self.epoch * 1_000_000 + int(tid) * 2 + int(vehicle),
                              "bbox": tuple(float(v) for v in tracked.xyxy[i]),
                              "confidence": float(tracked.confidence[i]),
                              "class_name": str(tracked.data.get("class_name", ["object"] * len(tracked))[i]),
                              "vehicle": vehicle})
        return items

    def _anpr_step(self, frame, tracks, now):
        if self.anpr is None:
            return
        result = self.anpr.poll()
        active = {t["track_id"] for t in tracks}
        if result is not None:
            self.metrics["anpr_ms"].add(result["milliseconds"])
            self.anpr_errors += int(result["error"])
            self.anpr_batches += 1
            source_tracks = {t["track_id"]: t for t in result["tracks"]}
            # Clear old readings even when a refresh finds no plate or unreadable text.
            for tid in source_tracks:
                self.plate_cache.pop(tid, None)
            for record in result["records"]:
                tid = record.track_id
                if tid not in active or now - result["observed_at"] > self.cache_ttl:
                    continue
                box = source_tracks[tid]["bbox"]
                px1, py1, px2, py2 = record.plate_bbox
                x1, y1, x2, y2 = box
                relative = ((px1 - x1) / max(1, x2 - x1), (py1 - y1) / max(1, y2 - y1),
                            (px2 - x1) / max(1, x2 - x1), (py2 - y1) / max(1, y2 - y1))
                self.plate_cache[tid] = (result["observed_at"], record, relative)
                self.plate_observations += 1
                self.ocr_readings += bool(record.plate_text)
                self.event_sink("anpr", dict(record.to_dict(), observed_at=result["observed_at"], time_base=self.time_base))
        self.plate_cache = {k: v for k, v in self.plate_cache.items()
                            if k in active and now - v[0] <= self.cache_ttl}
        self.last_attempt = {k: v for k, v in self.last_attempt.items() if k in active}
        due = [t for t in tracks if t["vehicle"] and
               now - self.last_attempt.get(t["track_id"], -float("inf")) >= self.anpr_interval]
        due.sort(key=lambda t: self.last_attempt.get(t["track_id"], -float("inf")))
        selected = due[:self.max_anpr_tracks]
        if selected and self.anpr.submit(frame, selected, self.frames, now):
            for track in selected:
                self.last_attempt[track["track_id"]] = now

    def process(self, frame, observed_at, dropped=0):
        start = time.perf_counter()
        if self.previous_time is not None and (observed_at - self.previous_time > self.max_gap
                                               or observed_at <= self.previous_time):
            self.reset_tracking("observation_gap")
        if self.shape is not None and self.shape != frame.shape:
            self.reset_tracking("resolution_changed")
            if self.polygon is not None or self.line is not None:
                self.line = None
                self.fence_suspended = True
                self.zone = None
                self.event_sink("status", {"event_type": "FENCE_SUSPENDED", "reason": "resolution_changed_reselect_zone"})
        interval = observed_at - self.previous_time if self.previous_time is not None else None
        self.previous_time = observed_at
        if self.shape != frame.shape or self.fence_dirty:
            self.fence_dirty = False
            h, w = frame.shape[:2]
            if self.zone_resolution is not None and self.zone_resolution != (w, h) and not self.fence_suspended:
                self.fence_suspended = True
                self.event_sink("status", {"event_type": "FENCE_SUSPENDED", "reason": "profile_resolution_mismatch"})
            if self.polygon is not None and not self.fence_suspended:
                pixels = [(x * (w - 1), y * (h - 1)) for x, y in self.polygon]
                if self.fence:
                    self.zone = PolygonVirtualFence([(round(x), round(y)) for x, y in pixels], name=self.fence["name"])
                else:
                    self.zone = PolygonVirtualFence(pixels)
            if self.fence and self.fence["kind"] == "line" and not self.fence_suspended:
                endpoints = [(round(x*(w-1)), round(y*(h-1))) for x, y in self.fence["points"]]
                self.line = BoundaryLine(*endpoints, name=self.fence["name"])
            self.shape = frame.shape
        self.frames += 1
        tracks = self._detect_track(frame, self.detector, self.tracker)
        tracks += self._detect_track(frame, self.vehicle_detector, self.vehicle_tracker, vehicle=True)
        previous = {t["track_id"]: t for t in self.current_tracks}
        skipped = None
        if self.capture_sequence is not None and self.previous_sequence is not None:
            skipped = max(0, self.capture_sequence - self.previous_sequence - 1)
        self.previous_sequence = self.capture_sequence
        self.current_tracks = tracks
        ids = {t["track_id"] for t in tracks}
        self.logger.retain_visible_alerts(ids)
        for track in tracks:
            tid = track["track_id"]
            point = compute_reference_point(track["bbox"])
            inside = self.zone.contains_point(point) if self.zone is not None else False
            prior = previous.get(tid) if tid in self.positions else None
            flags = []
            x1, y1, x2, y2 = track["bbox"]
            at_edge = x1 <= 0 or y1 <= 0 or x2 >= frame.shape[1]-1 or y2 >= frame.shape[0]-1
            if prior is None:
                flags.append("no_adjacent_track_observation")
            elif prior["class_name"] != track["class_name"]:
                flags.append("track_class_changed")
                self.positions.pop(tid, None)
                if self.line:
                    self.line.history.pop(tid, None)
            if (self.security and self.security.risk and prior and interval is not None
                    and interval > self.security.risk.rules.max_observation_gap):
                flags.append("observation_gap")
            if skipped:
                flags.append("decoded_frames_skipped")
            if at_edge or (prior and prior.get("quality", {}).get("box_at_frame_edge")):
                flags.append("box_at_frame_edge")
            quality = dict(detector_confidence=track["confidence"], box_at_frame_edge=bool(at_edge),
                           previous_confidence=prior["confidence"] if prior else None,
                           interval_seconds=round(interval, 4) if prior and interval is not None else None,
                           skipped_decoded_frames=skipped, flags=flags)
            track["quality"] = quality
            crossing = None
            if self.line and self.line.observe(tid, point):
                crossing = "LINE_CROSSING"
            elif self.zone is not None and tid in self.positions and self.positions[tid] != inside:
                crossing = "ZONE_ENTRY" if inside else "ZONE_EXIT"
            if self.line:
                contact_flags = prior.get("line_contact_flags", ()) if prior else ()
                if tid in self.line.history and self.line.history[tid][1] is not None:
                    track["line_contact_flags"] = tuple(dict.fromkeys((*contact_flags, *flags)))
                if crossing and contact_flags:
                    quality["contact_flags"] = list(contact_flags)
            if crossing:
                self.crossings += 1
                self.event_sink("crossing", {"event_type": crossing, **self.fence_fields(),
                    "track_id": tid, "object_class": track["class_name"], "frame_number": self.frames,
                    "quality": quality, "confirmation": "uncertain" if flags or quality.get("contact_flags") else "observed_transition",
                    "reference_point": list(point), "observed_at": observed_at, "time_base": self.time_base,
                    "timestamp": datetime.now(timezone.utc).isoformat()})
            self.positions[tid] = inside
            event = self.logger.update_track(tid, point, inside, self.frames, track["class_name"],
                                             track["confidence"], observation_time=observed_at, quality_flags=flags)
            if event:
                event.update(observed_at=observed_at, time_base=self.time_base)
                event.update(self.fence_fields(), quality=quality)
                self.event_sink("intrusion", event)
            track["inside"] = inside
            if self.zone:
                track["uncertainty"] = self.logger.entry_uncertainty[tid] if inside else flags
            if self.fence_suspended:
                track["uncertainty"] = ["fence_suspended"]
            track["confirmed"] = tid in self.logger._currently_intruding_track_ids
        if self.zone or self.line:
            for lost in previous.keys() - ids:
                self.event_sink("status", dict(event_type="TRACK_OBSERVATION_LOST", track_id=lost,
                    observed_at=observed_at, time_base=self.time_base, timestamp=datetime.now(timezone.utc).isoformat(),
                    confirmation="uncertain", reason="absent_from_processed_frame", **self.fence_fields()))
        # Only adjacent observed positions count as crossings; no invented exit on loss.
        self.positions = {k: v for k, v in self.positions.items() if k in ids}
        if self.line:
            self.line.history = {k: v for k, v in self.line.history.items() if k in ids}
        self.logger.cleanup_stale_tracks(self.frames)
        if self.security:
            self.security.step(frame, tracks, observed_at, fence_fields=self.fence_fields())
        self._anpr_step(frame, tracks, observed_at)
        output = frame.copy()
        if self.zone is not None:
            output = self.zone.draw(output, self.logger.has_confirmed_entry())
        if self.line:
            self.line.draw(output)
        for track in tracks:
            tid = track["track_id"]
            x1, y1, x2, y2 = [int(v) for v in track["bbox"]]
            intruding = track["confirmed"] and not track.get("uncertainty")
            color = (0, 0, 255) if intruding else ((255, 190, 0) if track["vehicle"] else (0, 220, 100))
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = f'{track["class_name"]} #{tid} {track["confidence"]:.2f}'
            if track["confirmed"] and not intruding:
                label += " | entry uncertain"
            cv2.putText(output, label, (max(0, x1), max(55, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            point = compute_reference_point(track["bbox"])
            cv2.circle(output, point, 3, color, -1)
            history = self.logger.get_track_history(tid)
            if len(history) > 1:
                cv2.polylines(output, [np.array([p for _, p in history], dtype=np.int32)], False, color, 1)
            if tid in self.plate_cache:
                stamp, record, rel = self.plate_cache[tid]
                a, b, c, d = rel
                # Last observed plate location projected onto the current vehicle
                # crop, explicitly marked as cached rather than a fresh detection.
                box = (int(x1 + a * (x2 - x1)), int(y1 + b * (y2 - y1)),
                       int(x1 + c * (x2 - x1)), int(y1 + d * (y2 - y1)))
                cv2.rectangle(output, box[:2], box[2:], (0, 230, 255), 1)
                text = record.plate_text or "unreadable"
                cv2.putText(output, f'{text} [last {observed_at-stamp:.1f}s]', (max(0, x1), min(output.shape[0]-5, y2+15)),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 230, 255), 1)
        elapsed = time.perf_counter() - start
        age = max(0.0, time.perf_counter() - observed_at) if self.time_base == "monotonic_decode" else 0.0
        self.metrics["pipeline_ms"].add(elapsed * 1000)
        self.metrics["frame_age_ms"].add(age * 1000)
        cv2.rectangle(output, (0, 0), (output.shape[1], 48), (20, 20, 20), -1)
        fps = 1000 / max(0.001, self.metrics["pipeline_ms"].total / self.frames)
        cv2.putText(output, f'TRINETRA | process {fps:.1f} FPS | {elapsed*1000:.0f} ms | drops {dropped}',
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        alert = ("FENCE SUSPENDED - reselect zone" if self.fence_suspended else
                 "line crossing" if self.line else "detection-only" if self.zone is None else
                 "INTRUSION" if self.logger.has_confirmed_entry() else
                 "inside / entry uncertain" if self.logger.is_active_intrusion() else "polygon")
        cv2.putText(output, f'{alert} | tracks {len(tracks)} | events {self.logger.total_events} | age {age*1000:.0f} ms',
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 120, 255) if alert == "INTRUSION" else (220,220,220), 1)
        if self.security:
            self.security.annotate(output, tracks, observed_at)
        return output

    def finish_anpr(self):
        if self.anpr is None:
            return True
        clean = self.anpr.close()
        # Drain the final completed result. A closed worker rejects any submit
        # attempt before touching the frame, so no further inference is started.
        now = time.perf_counter() if self.time_base == "monotonic_decode" else self.previous_time
        self._anpr_step(None, self.current_tracks, now if now is not None else 0.0)
        return clean

    def summary(self):
        return {"frames_processed": self.frames, "intrusion_events": self.logger.total_events,
                "security": self.security.summary() if self.security else {"faces_requested": False, "risk_requested": False},
                "monitoring_mode": "line" if self.line else "polygon" if self.polygon is not None else "detection-only",
                "fence_suspended": self.fence_suspended,
                "crossings": self.crossings, "tracking_resets": self.epoch,
                "detection_observations": self.detector_observations,
                "anpr_batches": self.anpr_batches, "anpr_errors": self.anpr_errors,
                "plate_observations": self.plate_observations, "nonempty_ocr_readings": self.ocr_readings,
                "detections_discarded_by_limit": self.track_overflow,
                "metrics": {k: v.report() for k, v in self.metrics.items()}}
