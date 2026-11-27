"""Offline face adapter. No downloads, demographic inference or raw-image storage."""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


def unit_vector(value, dimension: int | None = None) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError("Invalid face embedding") from None
    if (not 2 <= vector.size <= 4096 or (dimension is not None and vector.size != dimension)
            or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8):
        raise ValueError("Invalid face embedding or dimension")
    return vector / np.linalg.norm(vector)


@dataclass
class Face:
    bbox: tuple[float, float, float, float]
    embedding: np.ndarray | None = None
    quality: dict = field(default_factory=dict)
    rejection: str | None = None


class FaceBackend(Protocol):
    model_id: str
    dimension: int

    def detect(self, image: np.ndarray) -> list[Face]: ...


class OpenCVFaceBackend:
    """YuNet detection, five-landmark alignment, SFace normalized embeddings."""
    dimension = 128

    def __init__(self, model_dir="models/face", min_size=40, min_sharpness=40.0,
                 min_confidence=.9, max_dimension=960):
        root = Path(model_dir)
        detector_path = root / "face_detection_yunet_2023mar.onnx"
        recognizer_path = root / "face_recognition_sface_2021dec.onnx"
        if not all(p.is_file() for p in (detector_path, recognizer_path)):
            raise FileNotFoundError("Local YuNet/SFace models unavailable; run scripts/setup_face_models.py --download")
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("Installed OpenCV lacks YuNet/SFace APIs")
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), min_confidence, .3, 128)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self.model_id = "sface:" + hashlib.sha256(recognizer_path.read_bytes()).hexdigest()
        self.min_size, self.min_sharpness = min_size, min_sharpness
        self.max_dimension = max_dimension

    def detect(self, image: np.ndarray) -> list[Face]:
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected a BGR uint8 image")
        h, w = image.shape[:2]
        scale = min(1.0, self.max_dimension / max(h, w))
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale)))) if scale < 1 else image
        self.detector.setInputSize((resized.shape[1], resized.shape[0]))
        _, rows = self.detector.detect(resized)
        results = []
        for row in ([] if rows is None else rows[:32]):
            row = row.copy()
            row[:14] /= scale
            x, y, width, height = map(float, row[:4])
            x1, y1, x2, y2 = max(0, int(x)), max(0, int(y)), min(w, int(x + width)), min(h, int(y + height))
            face = Face((x1, y1, x2, y2))
            results.append(face)
            face.quality = {"width": x2 - x1, "height": y2 - y1, "detection_confidence": round(float(row[-1]), 4)}
            if min(x2 - x1, y2 - y1) < self.min_size:
                face.rejection = "too_small"
                continue
            gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            sharpness, brightness = float(cv2.Laplacian(gray, cv2.CV_64F).var()), float(gray.mean())
            face.quality.update(sharpness=round(sharpness, 2), brightness=round(brightness, 2))
            if sharpness < self.min_sharpness or not 20 <= brightness <= 235:
                face.rejection = "poor_quality"
                continue
            try:
                aligned = self.recognizer.alignCrop(image, row)
                face.embedding = unit_vector(self.recognizer.feature(aligned), self.dimension)
            except (cv2.error, ValueError):
                face.rejection = "embedding_unavailable"
        return results
