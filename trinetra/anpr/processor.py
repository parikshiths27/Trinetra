"""ANPR processor — orchestrates plate detection, cropping, OCR, and normalization.

Supports two operating modes:

**Mode A — Standalone ANPR**:
    Input: a vehicle image (or image containing vehicles).
    Output: list of ANPRResult with detected plates, OCR text, and confidences.

**Mode B — Vehicle-track integration**:
    Input: image + existing vehicle track information (track_id).
    Output: ANPRResult associated with the given track_id.

The processor does NOT perform vehicle detection itself — it expects
either a full image (Mode A) or a pre-cropped vehicle region (Mode B).
"""

import os
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np

from trinetra.anpr.models import ANPRResult, PlateCrop, PlateDetection
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.providers.detector_provider import PlateDetector
from trinetra.anpr.providers.ocr_provider import OCRProvider


class ANPRProcessor:
    """End-to-end ANPR pipeline: detect → crop → OCR → normalize → result.

    Args:
        detector: A :class:`PlateDetector` backend instance.
        ocr: An :class:`OCRProvider` backend instance.
        normalizer: A :class:`PlateTextNormalizer` instance (optional; uses default).
        save_crops: Whether to save cropped plate images to disk.
        crop_output_dir: Directory for saved crops.
    """

    def __init__(
        self,
        detector: PlateDetector,
        ocr: OCRProvider,
        normalizer: Optional[PlateTextNormalizer] = None,
        save_crops: bool = False,
        crop_output_dir: str = "outputs/anpr/crops",
    ):
        self.detector = detector
        self.ocr = ocr
        self.normalizer = normalizer or PlateTextNormalizer()
        self.save_crops = save_crops
        self.crop_output_dir = crop_output_dir

    # ------------------------------------------------------------------
    # Plate cropping
    # ------------------------------------------------------------------

    @staticmethod
    def clamp_bbox(
        bbox: tuple,
        image_height: int,
        image_width: int,
    ) -> Optional[tuple]:
        """Clamp bounding box coordinates to image dimensions.

        Args:
            bbox: (x1, y1, x2, y2) bounding box.
            image_height: Image height in pixels.
            image_width: Image width in pixels.

        Returns:
            Clamped (x1, y1, x2, y2) or ``None`` if the result would be empty.
        """
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(int(x1), image_width))
        y1 = max(0, min(int(y1), image_height))
        x2 = max(0, min(int(x2), image_width))
        y2 = max(0, min(int(y2), image_height))

        if x2 <= x1 or y2 <= y1:
            return None

        return (x1, y1, x2, y2)

    def crop_plate(
        self,
        image: np.ndarray,
        detection: PlateDetection,
        source_id: str = "",
        crop_index: int = 0,
    ) -> Optional[PlateCrop]:
        """Extract a cropped plate image from a detection bounding box.

        Args:
            image: Source image (H, W, C).
            detection: PlateDetection with bounding box.
            source_id: Identifier for the source image/frame.
            crop_index: Ordinal index for filename uniqueness.

        Returns:
            :class:`PlateCrop` or ``None`` if the crop is invalid/empty.
        """
        h, w = image.shape[:2]
        clamped = self.clamp_bbox(detection.bbox, h, w)
        if clamped is None:
            return None

        x1, y1, x2, y2 = clamped
        crop_img = image[y1:y2, x1:x2].copy()

        if crop_img.size == 0:
            return None

        crop_path = None
        if self.save_crops:
            crop_path = self._save_crop(crop_img, source_id, crop_index)

        return PlateCrop(
            image=crop_img,
            bbox=clamped,
            confidence=detection.confidence,
            source_id=source_id,
            crop_path=crop_path,
        )

    def _save_crop(self, crop_img: np.ndarray, source_id: str, index: int) -> str:
        """Save a cropped plate image and return its path."""
        os.makedirs(self.crop_output_dir, exist_ok=True)
        safe_id = source_id.replace("/", "_").replace("\\", "_").replace(".", "_")
        filename = f"plate_{safe_id}_{index:03d}.jpg"
        path = os.path.join(self.crop_output_dir, filename)
        cv2.imwrite(path, crop_img)
        return path

    # ------------------------------------------------------------------
    # Mode A — Standalone ANPR
    # ------------------------------------------------------------------

    def process_image(
        self,
        image: np.ndarray,
        source_id: str = "",
        frame_id: int = 0,
    ) -> List[ANPRResult]:
        """Run the full ANPR pipeline on a single image (Mode A).

        Args:
            image: BGR image as numpy array.
            source_id: Identifier for the source file/frame.
            frame_id: Frame number (0 for single images).

        Returns:
            List of :class:`ANPRResult` — one per detected plate.
        """
        detections = self.detector.detect(image)
        return self._process_detections(
            image=image,
            detections=detections,
            source_id=source_id,
            frame_id=frame_id,
            track_id=None,
        )

    # ------------------------------------------------------------------
    # Mode B — Vehicle-track integration
    # ------------------------------------------------------------------

    def process_vehicle_crop(
        self,
        vehicle_image: np.ndarray,
        track_id: int,
        source_id: str = "",
        frame_id: int = 0,
    ) -> List[ANPRResult]:
        """Run ANPR on a vehicle crop associated with a tracked vehicle (Mode B).

        Args:
            vehicle_image: Cropped vehicle region (H, W, C).
            track_id: Vehicle track ID from ByteTrack.
            source_id: Identifier for the source frame/stream.
            frame_id: Frame number.

        Returns:
            List of :class:`ANPRResult` with ``track_id`` populated.
        """
        detections = self.detector.detect(vehicle_image)
        return self._process_detections(
            image=vehicle_image,
            detections=detections,
            source_id=source_id,
            frame_id=frame_id,
            track_id=track_id,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_detections(
        self,
        image: np.ndarray,
        detections: List[PlateDetection],
        source_id: str,
        frame_id: int,
        track_id: Optional[int],
    ) -> List[ANPRResult]:
        """Process detected plates: crop → OCR → normalize → result."""
        results: List[ANPRResult] = []

        for idx, det in enumerate(detections):
            crop = self.crop_plate(image, det, source_id=source_id, crop_index=idx)
            if crop is None:
                continue

            ocr_result = self.ocr.read(crop.image)
            normalized = self.normalizer.normalize(ocr_result.raw_text)
            ocr_result.normalized_text = normalized

            result = ANPRResult(
                source_id=source_id,
                frame_id=frame_id,
                track_id=track_id,
                plate_bbox=list(crop.bbox),
                plate_confidence=round(det.confidence, 4),
                raw_text=ocr_result.raw_text,
                normalized_text=normalized,
                ocr_confidence=ocr_result.confidence,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    @staticmethod
    def visualize(
        image: np.ndarray,
        results: List[ANPRResult],
        output_path: Optional[str] = None,
    ) -> np.ndarray:
        """Draw plate bounding boxes and OCR results on a copy of the image.

        Args:
            image: Original BGR image.
            results: List of ANPRResult to annotate.
            output_path: If provided, save the annotated image to this path.

        Returns:
            Annotated image (copy — original is not modified).
        """
        annotated = image.copy()

        for r in results:
            if len(r.plate_bbox) == 4:
                x1, y1, x2, y2 = r.plate_bbox
                # Plate bounding box — green rectangle
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label: normalized text + confidences
                label_parts = []
                if r.normalized_text:
                    label_parts.append(r.normalized_text)
                label_parts.append(f"det:{r.plate_confidence:.2f}")
                if r.ocr_confidence is not None:
                    label_parts.append(f"ocr:{r.ocr_confidence:.2f}")
                label = " | ".join(label_parts)

                # Background rectangle for label
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(
                    annotated, (x1, y1 - th - 10), (x1 + tw + 4, y1), (0, 255, 0), -1
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 2, y1 - 5),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                )

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            cv2.imwrite(output_path, annotated)

        return annotated
