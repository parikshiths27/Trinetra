"""TRINETRA V0.5 — Vehicle Track ANPR Integration.

Connects ByteTrack vehicle tracking with the ANPR plate detector pipeline:

CCTV Frame
    ↓
YOLO vehicle detection
    ↓
ByteTrack
    ↓
Vehicle track (track_id, bbox, class_name)
    ↓
Vehicle crop
    ↓
Plate detector
    ↓
OCR
    ↓
VehicleTrackANPRRecord
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from trinetra.anpr.models import ANPRResult
from trinetra.anpr.processor import ANPRProcessor


@dataclass
class VehicleTrackANPRRecord:
    """Structured record linking an active vehicle track with detected ANPR data."""
    track_id: int
    vehicle_class: str
    plate_text: str
    plate_confidence: float
    frame_number: int
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    plate_bbox: Optional[Tuple[int, int, int, int]] = None
    ocr_confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "plate_text": self.plate_text,
            "plate_confidence": round(self.plate_confidence, 4),
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
            "plate_bbox": list(self.plate_bbox) if self.plate_bbox else None,
            "ocr_confidence": round(self.ocr_confidence, 4) if self.ocr_confidence is not None else None,
        }


class VehicleTrackANPRIntegrator:
    """Integrates ByteTrack vehicle tracks with plate detection and OCR.

    Args:
        anpr_processor: An initialized :class:`ANPRProcessor` instance.
        vehicle_classes: Set or list of vehicle class labels to process.
        min_crop_size: Minimum width and height for a vehicle crop in pixels.
    """

    DEFAULT_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}

    def __init__(
        self,
        anpr_processor: ANPRProcessor,
        vehicle_classes: Optional[List[str]] = None,
        min_crop_size: int = 24,
    ):
        self.processor = anpr_processor
        self.vehicle_classes = set(vehicle_classes) if vehicle_classes else self.DEFAULT_VEHICLE_CLASSES
        self.min_crop_size = min_crop_size

    def process_frame_tracks(
        self,
        frame: np.ndarray,
        tracks: List[Dict[str, Any]],
        frame_number: int = 0,
        source_id: str = "cctv_stream",
    ) -> List[VehicleTrackANPRRecord]:
        """Process active vehicle tracks in a single video frame.

        Args:
            frame: Full BGR frame as numpy array (H, W, C).
            tracks: List of track dicts, each with keys:
                    ``track_id`` (int), ``bbox`` ((x1, y1, x2, y2)),
                    and optionally ``class_name`` (str).
            frame_number: Current frame index.
            source_id: Stream or camera identifier.

        Returns:
            List of :class:`VehicleTrackANPRRecord` for any plates detected on the tracks.
        """
        h, w = frame.shape[:2]
        records: List[VehicleTrackANPRRecord] = []

        for trk in tracks:
            track_id = int(trk.get("track_id", 0))
            class_name = trk.get("class_name", "car")
            if class_name.lower() not in self.vehicle_classes:
                continue

            bbox = trk.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = bbox
            x1 = max(0, min(int(x1), w))
            y1 = max(0, min(int(y1), h))
            x2 = max(0, min(int(x2), w))
            y2 = max(0, min(int(y2), h))

            crop_w = x2 - x1
            crop_h = y2 - y1
            if crop_w < self.min_crop_size or crop_h < self.min_crop_size:
                continue

            vehicle_crop = frame[y1:y2, x1:x2].copy()
            if vehicle_crop.size == 0:
                continue

            # Run ANPR on vehicle crop (Mode B)
            results = self.processor.process_vehicle_crop(
                vehicle_image=vehicle_crop,
                track_id=track_id,
                source_id=source_id,
                frame_id=frame_number,
            )

            for r in results:
                # Map plate bounding box from crop coordinate space back to full frame
                px1, py1, px2, py2 = r.plate_bbox
                frame_plate_bbox = (px1 + x1, py1 + y1, px2 + x1, py2 + y1)

                record = VehicleTrackANPRRecord(
                    track_id=track_id,
                    vehicle_class=class_name,
                    plate_text=r.normalized_text or r.raw_text,
                    plate_confidence=r.plate_confidence,
                    frame_number=frame_number,
                    plate_bbox=frame_plate_bbox,
                    ocr_confidence=r.ocr_confidence,
                )
                records.append(record)

        return records
