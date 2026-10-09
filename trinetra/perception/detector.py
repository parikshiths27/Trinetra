import os
from typing import List, Optional
import numpy as np
import supervision as sv
from ultralytics import YOLO


DEFAULT_TARGET_CLASSES = [
    "person",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "dog",
    "cat",
    "horse",
    "cow",
    "bird",
]


class YOLODetector:
    """Object detector leveraging Ultralytics YOLO models."""

    def __init__(
        self,
        model_path: str = "models/detection/yolo11n.pt",
        confidence_threshold: float = 0.35,
        target_classes: Optional[List[str]] = None,
        device: str = "auto",
        imgsz: int = 640,
    ):
        self.model_path = model_path
        self.confidence_threshold = float(confidence_threshold)
        self.target_classes = target_classes or DEFAULT_TARGET_CLASSES
        # Inference image size — passed to YOLO at runtime; not hard-coded.
        # Higher values preserve more spatial detail for small/distant objects
        # but increase computational cost (lower FPS).
        self.imgsz = int(imgsz)

        # Determine target device
        if device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        # Load or download model
        self.model = self._load_model(self.model_path)

    def _load_model(self, model_path: str) -> YOLO:
        if not os.path.exists(model_path):
            # Attempt to download into the target path if possible
            os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
            print(f"[TRINETRA] Model file '{model_path}' not found locally. Loading standard YOLO11n...")
            model = YOLO("yolo11n.pt")
            # Save downloaded weights to expected path
            try:
                import shutil
                if os.path.exists("yolo11n.pt") and os.path.abspath("yolo11n.pt") != os.path.abspath(model_path):
                    shutil.copy("yolo11n.pt", model_path)
                    print(f"[TRINETRA] Saved model weights to '{model_path}'.")
            except Exception as e:
                print(f"[TRINETRA] Warning: could not cache weights to '{model_path}': {e}")
            return model
        return YOLO(model_path)

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run object detection on an input frame.

        Args:
            frame: BGR image as a numpy array.

        Returns:
            sv.Detections: Supervision Detections object containing bounding boxes,
                           class IDs, class names, and confidences.
        """
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections = sv.Detections.from_ultralytics(results[0])

        if len(detections) > 0 and self.target_classes is not None:
            # Filter by class names
            class_names = detections.data.get("class_name", np.array([]))
            mask = np.isin(class_names, self.target_classes)
            detections = detections[mask]

        return detections
