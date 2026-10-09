"""Ultralytics YOLO-based license plate detector.

Uses a dedicated plate-detection YOLO model (separate from the existing
general-purpose YOLO11n vehicle/person detector in trinetra.perception).

Model source
------------
This implementation expects a YOLO model trained/fine-tuned for license plate
detection.  A suitable public model is available from the Ultralytics
community hub — for example the ``yolov8n`` variant fine-tuned on open
license-plate datasets.

The model weights file should be placed at::

    models/anpr/plate_detector.pt

If the file is not present, the detector will attempt to load via the
Ultralytics hub using the ``model_name`` string (e.g. ``"yolov8n.pt"``).
In that case, only COCO classes will be available and plate detection will
not work — this is a fail-safe fallback for testing only.

IMPORTANT: This detector does NOT replace the existing YOLO11n general
object detector used for person/vehicle detection in the surveillance
pipeline.
"""

import os
from typing import List, Optional

import numpy as np

from trinetra.anpr.models import PlateDetection
from trinetra.anpr.providers.detector_provider import PlateDetector


class UltralyticsPlateDetector(PlateDetector):
    """Plate detection backend powered by an Ultralytics YOLO model.

    Args:
        model_path: Path to ``.pt`` weights for the plate detector.
        confidence_threshold: Minimum detection confidence.
        device: ``"auto"``, ``"cuda"``, or ``"cpu"``.
        class_name: Label assigned to detected plates.
    """

    def __init__(
        self,
        model_path: str = "models/anpr/plate_detector.pt",
        confidence_threshold: float = 0.25,
        device: str = "auto",
        class_name: str = "license_plate",
    ):
        self.model_path = model_path
        self.confidence_threshold = float(confidence_threshold)
        self.class_name = class_name

        # Determine target device
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        self.model = self._load_model()

    def _load_model(self):
        """Load the plate detection YOLO model."""
        from ultralytics import YOLO

        if os.path.exists(self.model_path):
            print(f"[TRINETRA-ANPR] Loading plate detector from '{self.model_path}'")
            return YOLO(self.model_path)

        # Fallback: download a base YOLO model (won't detect plates without
        # fine-tuning, but allows the pipeline to run for integration testing).
        os.makedirs(os.path.dirname(os.path.abspath(self.model_path)), exist_ok=True)
        print(
            f"[TRINETRA-ANPR] Plate detector weights not found at '{self.model_path}'. "
            f"Falling back to base yolov8n.pt (plate detection will NOT work "
            f"without a dedicated plate model)."
        )
        return YOLO("yolov8n.pt")

    def detect(self, image: np.ndarray) -> List[PlateDetection]:
        """Run plate detection on an image.

        Args:
            image: BGR image as numpy array (H, W, C).

        Returns:
            List of :class:`PlateDetection` instances.
        """
        results = self.model(
            image,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[PlateDetection] = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append(
                        PlateDetection(
                            bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                            confidence=conf,
                            class_name=self.class_name,
                        )
                    )

        return detections
