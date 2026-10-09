#!/usr/bin/env python3
"""TRINETRA V0.5.1 — CCTV Pipeline Integration Diagnostic Experiment.

Runs the complete end-to-end ANPR pipeline on real CCTV/surveillance video
frames and traces *where* failures originate at each stage:

    Stage 1: Vehicle Detection   (YOLO11n on full frame)
    Stage 2: Vehicle Cropping    (crop quality / resolution)
    Stage 3: Plate Detection     (plate_detector.pt on vehicle crop)
    Stage 4: OCR                 (EasyOCR on plate crop)

For every processed frame, the script records stage-by-stage diagnostic
telemetry so we can identify the dominant failure mode(s) and decide
whether retraining the plate detector is warranted.

Outputs:
    outputs/anpr/v051_diagnostic/diagnostic_report.json
    outputs/anpr/v051_diagnostic/diagnostic_report.txt
    outputs/anpr/v051_diagnostic/visualizations/   (annotated frames)
    outputs/anpr/v051_diagnostic/crops/             (vehicle + plate crops)

Usage:
    python scripts/run_v051_diagnostic.py --source data/raw/virat_test.mp4
    python scripts/run_v051_diagnostic.py --source data/raw/virat_test2.mp4 --max-frames 150
    python scripts/run_v051_diagnostic.py --source data/raw/test.mp4 --frame-skip 5
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure project root is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ---------------------------------------------------------------------------
# Diagnostic data structures
# ---------------------------------------------------------------------------

@dataclass
class VehicleCropInfo:
    """Diagnostic record for a single vehicle crop."""
    track_index: int
    vehicle_class: str
    vehicle_conf: float
    vehicle_bbox: Tuple[int, int, int, int]
    crop_width: int
    crop_height: int
    crop_area: int
    # Plate detection stage
    plates_detected: int = 0
    plate_confidences: List[float] = field(default_factory=list)
    plate_bboxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    plate_crop_sizes: List[Tuple[int, int]] = field(default_factory=list)
    # OCR stage
    ocr_texts: List[str] = field(default_factory=list)
    ocr_confidences: List[Optional[float]] = field(default_factory=list)
    normalized_texts: List[str] = field(default_factory=list)
    # Failure classification
    failure_stage: Optional[str] = None  # None = success


@dataclass
class FrameDiagnostic:
    """Diagnostic record for one video frame."""
    frame_number: int
    timestamp_sec: float
    # Stage 1: Vehicle detection
    vehicles_detected: int = 0
    vehicle_classes: List[str] = field(default_factory=list)
    vehicle_confidences: List[float] = field(default_factory=list)
    # Stage 2-4: Per-vehicle diagnostics
    vehicle_crops: List[VehicleCropInfo] = field(default_factory=list)
    # Summary flags
    any_plate_detected: bool = False
    any_ocr_success: bool = False
    dominant_failure: Optional[str] = None  # "no_vehicle", "crop_too_small", "no_plate", "ocr_empty"


# ---------------------------------------------------------------------------
# Pipeline diagnostic runner
# ---------------------------------------------------------------------------

class PipelineDiagnostic:
    """Runs end-to-end CCTV ANPR diagnostic and collects stage-level telemetry."""

    # COCO vehicle class IDs for YOLO11n
    VEHICLE_COCO_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    VEHICLE_CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    MIN_CROP_SIZE = 24  # Minimum vehicle crop dimension (px) to attempt plate detection

    def __init__(
        self,
        vehicle_model_path: str = "models/detection/yolo11n.pt",
        plate_model_path: str = "models/anpr/plate_detector.pt",
        output_dir: str = "outputs/anpr/v051_diagnostic",
        device: str = "auto",
        save_visualizations: bool = True,
        save_crops: bool = True,
        enable_ocr: bool = True,
    ):
        self.output_dir = output_dir
        self.save_visualizations = save_visualizations
        self.save_crops = save_crops
        self.enable_ocr = enable_ocr

        self.viz_dir = os.path.join(output_dir, "visualizations")
        self.crop_dir = os.path.join(output_dir, "crops")
        os.makedirs(self.viz_dir, exist_ok=True)
        os.makedirs(self.crop_dir, exist_ok=True)

        # Resolve device
        if device == "auto":
            try:
                import torch
                self.device = "0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        else:
            self.device = device

        # Load models
        from ultralytics import YOLO
        print(f"[V0.5.1] Loading vehicle detector from '{vehicle_model_path}'")
        if not os.path.exists(vehicle_model_path):
            vehicle_model_path = "yolo11n.pt"
        self.vehicle_model = YOLO(vehicle_model_path)

        print(f"[V0.5.1] Loading plate detector from '{plate_model_path}'")
        if not os.path.exists(plate_model_path):
            raise FileNotFoundError(f"Plate detector not found: {plate_model_path}")
        self.plate_model = YOLO(plate_model_path)

        # OCR provider (lazy-loaded)
        self._ocr = None
        self._normalizer = None

    @property
    def ocr(self):
        if self._ocr is None and self.enable_ocr:
            from trinetra.anpr.ocr import EasyOCRProvider
            self._ocr = EasyOCRProvider()
        return self._ocr

    @property
    def normalizer(self):
        if self._normalizer is None:
            from trinetra.anpr.normalizer import PlateTextNormalizer
            self._normalizer = PlateTextNormalizer()
        return self._normalizer

    def _detect_vehicles(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Stage 1: Detect vehicles in a full frame."""
        results = self.vehicle_model(
            frame,
            classes=self.VEHICLE_COCO_CLASSES,
            conf=0.25,
            device=self.device,
            verbose=False,
        )
        vehicles = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    vehicles.append({
                        "bbox": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        "class_id": cls_id,
                        "class_name": self.VEHICLE_CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                        "confidence": conf,
                    })
        return vehicles

    def _detect_plates(self, crop: np.ndarray) -> List[Dict[str, Any]]:
        """Stage 3: Detect plates in a vehicle crop."""
        results = self.plate_model(
            crop,
            conf=0.25,
            device=self.device,
            verbose=False,
        )
        plates = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    plates.append({
                        "bbox": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        "confidence": conf,
                    })
        return plates

    def _run_ocr(self, plate_crop: np.ndarray) -> Tuple[str, Optional[float], str]:
        """Stage 4: Run OCR + normalization on a plate crop."""
        if not self.enable_ocr or self.ocr is None:
            return ("", None, "")
        ocr_result = self.ocr.read(plate_crop)
        normalized = self.normalizer.normalize(ocr_result.raw_text)
        return (ocr_result.raw_text, ocr_result.confidence, normalized)

    def diagnose_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_sec: float,
        source_id: str = "cctv",
    ) -> FrameDiagnostic:
        """Run full diagnostic pipeline on a single frame."""
        h, w = frame.shape[:2]
        diag = FrameDiagnostic(frame_number=frame_number, timestamp_sec=round(timestamp_sec, 3))

        # ------ Stage 1: Vehicle Detection ------
        vehicles = self._detect_vehicles(frame)
        diag.vehicles_detected = len(vehicles)
        diag.vehicle_classes = [v["class_name"] for v in vehicles]
        diag.vehicle_confidences = [round(v["confidence"], 4) for v in vehicles]

        if not vehicles:
            diag.dominant_failure = "no_vehicle"
            return diag

        # ------ Stage 2-4: Per-vehicle processing ------
        for vi, v in enumerate(vehicles):
            x1, y1, x2, y2 = v["bbox"]
            # Clamp to frame
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            crop_w = x2 - x1
            crop_h = y2 - y1

            crop_info = VehicleCropInfo(
                track_index=vi,
                vehicle_class=v["class_name"],
                vehicle_conf=round(v["confidence"], 4),
                vehicle_bbox=(x1, y1, x2, y2),
                crop_width=crop_w,
                crop_height=crop_h,
                crop_area=crop_w * crop_h,
            )

            # Stage 2: Crop quality check
            if crop_w < self.MIN_CROP_SIZE or crop_h < self.MIN_CROP_SIZE:
                crop_info.failure_stage = "crop_too_small"
                diag.vehicle_crops.append(crop_info)
                continue

            vehicle_crop = frame[y1:y2, x1:x2].copy()
            if vehicle_crop.size == 0:
                crop_info.failure_stage = "crop_empty"
                diag.vehicle_crops.append(crop_info)
                continue

            # Save vehicle crop for manual inspection
            if self.save_crops:
                crop_path = os.path.join(
                    self.crop_dir, f"frame{frame_number:05d}_vehicle{vi:02d}.jpg"
                )
                cv2.imwrite(crop_path, vehicle_crop)

            # ------ Stage 3: Plate Detection on crop ------
            plates = self._detect_plates(vehicle_crop)
            crop_info.plates_detected = len(plates)

            if not plates:
                crop_info.failure_stage = "no_plate"
                diag.vehicle_crops.append(crop_info)
                continue

            diag.any_plate_detected = True

            for pi, plate in enumerate(plates):
                px1, py1, px2, py2 = plate["bbox"]
                crop_info.plate_confidences.append(round(plate["confidence"], 4))
                crop_info.plate_bboxes.append((px1, py1, px2, py2))

                # Extract plate crop
                px1c = max(0, min(px1, crop_w))
                py1c = max(0, min(py1, crop_h))
                px2c = max(0, min(px2, crop_w))
                py2c = max(0, min(py2, crop_h))
                plate_crop_w = px2c - px1c
                plate_crop_h = py2c - py1c
                crop_info.plate_crop_sizes.append((plate_crop_w, plate_crop_h))

                if plate_crop_w < 5 or plate_crop_h < 5:
                    crop_info.ocr_texts.append("")
                    crop_info.ocr_confidences.append(None)
                    crop_info.normalized_texts.append("")
                    continue

                plate_img = vehicle_crop[py1c:py2c, px1c:px2c].copy()

                # Save plate crop
                if self.save_crops:
                    plate_path = os.path.join(
                        self.crop_dir,
                        f"frame{frame_number:05d}_vehicle{vi:02d}_plate{pi:02d}.jpg",
                    )
                    cv2.imwrite(plate_path, plate_img)

                # ------ Stage 4: OCR ------
                raw_text, ocr_conf, normalized = self._run_ocr(plate_img)
                crop_info.ocr_texts.append(raw_text)
                crop_info.ocr_confidences.append(
                    round(ocr_conf, 4) if ocr_conf is not None else None
                )
                crop_info.normalized_texts.append(normalized)

                if normalized:
                    diag.any_ocr_success = True

            # Determine per-vehicle failure stage
            if crop_info.plates_detected > 0 and not any(crop_info.normalized_texts):
                crop_info.failure_stage = "ocr_failed"
            elif crop_info.plates_detected > 0 and any(crop_info.normalized_texts):
                crop_info.failure_stage = None  # Full success

            diag.vehicle_crops.append(crop_info)

        # Determine dominant frame failure
        if not diag.any_plate_detected:
            # Check if it's crop size or plate detection failure
            crop_failures = [c.failure_stage for c in diag.vehicle_crops if c.failure_stage]
            if all(f == "crop_too_small" for f in crop_failures):
                diag.dominant_failure = "crop_too_small"
            else:
                diag.dominant_failure = "no_plate"
        elif not diag.any_ocr_success:
            diag.dominant_failure = "ocr_failed"
        else:
            diag.dominant_failure = None  # Full pipeline success

        return diag

    def visualize_diagnostic(
        self,
        frame: np.ndarray,
        diag: FrameDiagnostic,
    ) -> np.ndarray:
        """Draw diagnostic annotations on a frame copy."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        for crop_info in diag.vehicle_crops:
            vx1, vy1, vx2, vy2 = crop_info.vehicle_bbox

            # Vehicle bbox color: green=plate found, yellow=no plate, red=crop too small
            if crop_info.failure_stage is None:
                vcolor = (0, 255, 0)  # Success
            elif crop_info.failure_stage == "no_plate":
                vcolor = (0, 200, 255)  # Orange - no plate
            elif crop_info.failure_stage == "ocr_failed":
                vcolor = (0, 255, 255)  # Yellow - plate found but OCR failed
            elif crop_info.failure_stage in ("crop_too_small", "crop_empty"):
                vcolor = (0, 0, 255)  # Red - crop issue
            else:
                vcolor = (128, 128, 128)

            cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), vcolor, 2)

            # Vehicle label
            label = f"{crop_info.vehicle_class} {crop_info.vehicle_conf:.2f} [{crop_info.crop_width}x{crop_info.crop_height}]"
            if crop_info.failure_stage:
                label += f" FAIL:{crop_info.failure_stage}"
            cv2.putText(annotated, label, (vx1, vy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, vcolor, 1)

            # Draw plate bboxes (mapped to full frame)
            for pi, pbbox in enumerate(crop_info.plate_bboxes):
                px1, py1, px2, py2 = pbbox
                # Map crop coords → full frame coords
                fpx1 = vx1 + px1
                fpy1 = vy1 + py1
                fpx2 = vx1 + px2
                fpy2 = vy1 + py2
                cv2.rectangle(annotated, (fpx1, fpy1), (fpx2, fpy2), (0, 255, 0), 2)

                # OCR text if available
                if pi < len(crop_info.normalized_texts) and crop_info.normalized_texts[pi]:
                    ocr_label = crop_info.normalized_texts[pi]
                    if pi < len(crop_info.ocr_confidences) and crop_info.ocr_confidences[pi]:
                        ocr_label += f" ({crop_info.ocr_confidences[pi]:.2f})"
                    cv2.putText(
                        annotated, ocr_label,
                        (fpx1, fpy2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    )

        # HUD banner
        status_text = f"Frame {diag.frame_number} | Vehicles: {diag.vehicles_detected} | "
        if diag.dominant_failure:
            status_text += f"FAILURE: {diag.dominant_failure}"
        elif diag.any_ocr_success:
            status_text += "SUCCESS: plate + OCR"
        elif diag.any_plate_detected:
            status_text += "PARTIAL: plate detected, OCR empty"
        else:
            status_text += "NO DATA"

        cv2.rectangle(annotated, (0, 0), (w, 30), (20, 20, 20), -1)
        cv2.putText(annotated, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)

        return annotated


# ---------------------------------------------------------------------------
# Aggregate analysis
# ---------------------------------------------------------------------------

def compute_aggregate_report(diagnostics: List[FrameDiagnostic]) -> Dict[str, Any]:
    """Build a structured aggregate report from per-frame diagnostics."""
    total_frames = len(diagnostics)
    if total_frames == 0:
        return {"error": "No frames processed"}

    # Stage 1: Vehicle detection
    frames_with_vehicles = sum(1 for d in diagnostics if d.vehicles_detected > 0)
    total_vehicles = sum(d.vehicles_detected for d in diagnostics)
    vehicle_class_counts = defaultdict(int)
    all_vehicle_confs = []
    for d in diagnostics:
        for cls in d.vehicle_classes:
            vehicle_class_counts[cls] += 1
        all_vehicle_confs.extend(d.vehicle_confidences)

    # Stage 2: Crop quality
    all_crops = [c for d in diagnostics for c in d.vehicle_crops]
    total_crops = len(all_crops)
    crop_too_small = sum(1 for c in all_crops if c.failure_stage in ("crop_too_small", "crop_empty"))
    crop_widths = [c.crop_width for c in all_crops]
    crop_heights = [c.crop_height for c in all_crops]
    crop_areas = [c.crop_area for c in all_crops]

    # Stage 3: Plate detection
    crops_with_plates = sum(1 for c in all_crops if c.plates_detected > 0)
    total_plates = sum(c.plates_detected for c in all_crops)
    all_plate_confs = [conf for c in all_crops for conf in c.plate_confidences]
    plate_crop_widths = [s[0] for c in all_crops for s in c.plate_crop_sizes]
    plate_crop_heights = [s[1] for c in all_crops for s in c.plate_crop_sizes]

    # Stage 4: OCR
    all_ocr_texts = [t for c in all_crops for t in c.ocr_texts if t]
    all_ocr_confs = [conf for c in all_crops for conf in c.ocr_confidences if conf is not None]
    all_normalized = [t for c in all_crops for t in c.normalized_texts if t]

    # Failure distribution
    failure_counts = defaultdict(int)
    for d in diagnostics:
        if d.dominant_failure:
            failure_counts[d.dominant_failure] += 1
        else:
            failure_counts["success"] += 1

    # Per-vehicle failure distribution
    vehicle_failure_counts = defaultdict(int)
    for c in all_crops:
        stage = c.failure_stage or "success"
        vehicle_failure_counts[stage] += 1

    def safe_stats(arr):
        if not arr:
            return {"min": 0, "max": 0, "mean": 0, "median": 0, "count": 0}
        arr = sorted(arr)
        return {
            "min": round(float(arr[0]), 4),
            "max": round(float(arr[-1]), 4),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "count": len(arr),
        }

    report = {
        "summary": {
            "total_frames_analyzed": total_frames,
            "frames_with_vehicles": frames_with_vehicles,
            "frames_without_vehicles": total_frames - frames_with_vehicles,
            "frames_with_plate_detected": sum(1 for d in diagnostics if d.any_plate_detected),
            "frames_with_ocr_success": sum(1 for d in diagnostics if d.any_ocr_success),
            "overall_success_rate_pct": round(
                100.0 * sum(1 for d in diagnostics if d.any_ocr_success) / total_frames, 2
            ),
        },
        "stage_1_vehicle_detection": {
            "total_vehicles_detected": total_vehicles,
            "detection_rate_pct": round(100.0 * frames_with_vehicles / total_frames, 2),
            "class_distribution": dict(vehicle_class_counts),
            "confidence_stats": safe_stats(all_vehicle_confs),
        },
        "stage_2_vehicle_crop_quality": {
            "total_crops_produced": total_crops,
            "crops_too_small": crop_too_small,
            "crop_too_small_pct": round(100.0 * crop_too_small / max(1, total_crops), 2),
            "crop_width_stats": safe_stats(crop_widths),
            "crop_height_stats": safe_stats(crop_heights),
            "crop_area_stats": safe_stats(crop_areas),
        },
        "stage_3_plate_detection": {
            "crops_with_plates": crops_with_plates,
            "plate_detection_rate_pct": round(
                100.0 * crops_with_plates / max(1, total_crops - crop_too_small), 2
            ),
            "total_plates_detected": total_plates,
            "plate_confidence_stats": safe_stats(all_plate_confs),
            "plate_crop_width_stats": safe_stats(plate_crop_widths),
            "plate_crop_height_stats": safe_stats(plate_crop_heights),
        },
        "stage_4_ocr": {
            "ocr_attempted": total_plates,
            "ocr_non_empty_texts": len(all_ocr_texts),
            "ocr_normalized_non_empty": len(all_normalized),
            "ocr_success_rate_pct": round(
                100.0 * len(all_normalized) / max(1, total_plates), 2
            ),
            "ocr_confidence_stats": safe_stats(all_ocr_confs),
            "sample_recognized_texts": all_normalized[:20],
        },
        "failure_analysis": {
            "per_frame_failure_distribution": dict(failure_counts),
            "per_vehicle_failure_distribution": dict(vehicle_failure_counts),
            "dominant_bottleneck": _identify_bottleneck(failure_counts, total_frames),
        },
    }

    return report


def _identify_bottleneck(
    failure_counts: Dict[str, int],
    total_frames: int,
) -> Dict[str, Any]:
    """Identify the single largest failure bottleneck."""
    if not failure_counts:
        return {"stage": "unknown", "recommendation": "No data"}

    # Exclude 'success' from failure ranking
    failures_only = {k: v for k, v in failure_counts.items() if k != "success"}
    if not failures_only:
        return {
            "stage": "none",
            "recommendation": "Pipeline is fully operational — no dominant failure mode.",
        }

    dominant = max(failures_only, key=failures_only.get)
    pct = round(100.0 * failures_only[dominant] / total_frames, 2)

    recommendations = {
        "no_vehicle": (
            "Vehicle detection is the bottleneck. Most frames have no detectable vehicles. "
            "This is expected for VIRAT-style surveillance — vehicles may be too distant, "
            "partially occluded, or simply absent. Consider testing on traffic-camera footage "
            "with closer vehicle views."
        ),
        "crop_too_small": (
            "Vehicle crops are too small for plate detection. Vehicles are far from the camera. "
            "Consider: (1) increasing YOLO imgsz for the vehicle detector, (2) super-resolution "
            "on vehicle crops, or (3) using a closer camera placement."
        ),
        "no_plate": (
            "Plate detection fails on vehicle crops. Possible causes: (1) non-Indian plates in "
            "VIRAT dataset, (2) low-resolution crops, (3) motion blur, (4) rear-facing vehicles. "
            "Retraining the plate detector may help if the domain gap is confirmed."
        ),
        "ocr_failed": (
            "Plates are detected but OCR produces no readable text. Possible causes: "
            "(1) plate crop too small for EasyOCR, (2) image quality/blur, (3) non-standard "
            "plate formats. Consider preprocessing (contrast enhancement, upscaling) before OCR."
        ),
    }

    return {
        "stage": dominant,
        "failure_pct": pct,
        "recommendation": recommendations.get(dominant, f"Unknown failure mode: {dominant}"),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_diagnostic(
    source: str,
    output_dir: str = "outputs/anpr/v051_diagnostic",
    max_frames: Optional[int] = None,
    frame_skip: int = 1,
    vehicle_model: str = "models/detection/yolo11n.pt",
    plate_model: str = "models/anpr/plate_detector.pt",
    device: str = "auto",
    enable_ocr: bool = True,
    save_visualizations: bool = True,
    save_crops: bool = True,
) -> Dict[str, Any]:
    """Run the V0.5.1 diagnostic experiment on a video source."""

    print("=" * 80)
    print("TRINETRA V0.5.1 — CCTV PIPELINE INTEGRATION DIAGNOSTIC")
    print("=" * 80)
    print(f"Source:        {source}")
    print(f"Output:        {output_dir}")
    print(f"Frame skip:    {frame_skip}")
    print(f"Max frames:    {max_frames or 'all'}")
    print(f"OCR enabled:   {enable_ocr}")
    print(f"Device:        {device}")
    print("=" * 80)

    if not os.path.exists(source):
        print(f"[ERROR] Source not found: {source}")
        return {"error": f"Source not found: {source}"}

    # Initialize diagnostic runner
    runner = PipelineDiagnostic(
        vehicle_model_path=vehicle_model,
        plate_model_path=plate_model,
        output_dir=output_dir,
        device=device,
        save_visualizations=save_visualizations,
        save_crops=save_crops,
        enable_ocr=enable_ocr,
    )

    # Open video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {source}")
        return {"error": f"Cannot open video: {source}"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[V0.5.1] Video: {total_video_frames} frames @ {fps:.1f} FPS")

    diagnostics: List[FrameDiagnostic] = []
    frame_idx = 0
    processed_count = 0
    t_start = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1

        # Frame skip
        if frame_idx % frame_skip != 0:
            continue

        if max_frames is not None and processed_count >= max_frames:
            break

        timestamp_sec = frame_idx / fps
        processed_count += 1

        # Run diagnostic
        diag = runner.diagnose_frame(frame, frame_idx, timestamp_sec)
        diagnostics.append(diag)

        # Progress indicator
        status = diag.dominant_failure or "OK"
        vehs = diag.vehicles_detected
        plates = sum(c.plates_detected for c in diag.vehicle_crops)
        ocr_ok = "YES" if diag.any_ocr_success else "NO"

        if processed_count % 10 == 0 or processed_count <= 5:
            print(
                f"  Frame {frame_idx:5d}/{total_video_frames} | "
                f"Vehicles: {vehs:2d} | Plates: {plates:2d} | "
                f"OCR: {ocr_ok:3s} | Status: {status}"
            )

        # Save visualization
        if save_visualizations and (processed_count <= 20 or processed_count % 25 == 0):
            viz = runner.visualize_diagnostic(frame, diag)
            viz_path = os.path.join(runner.viz_dir, f"diag_frame{frame_idx:05d}.jpg")
            cv2.imwrite(viz_path, viz)

    cap.release()
    elapsed = time.time() - t_start

    print(f"\n[V0.5.1] Processed {processed_count} frames in {elapsed:.1f}s")

    # Compute aggregate report
    report = compute_aggregate_report(diagnostics)
    report["experiment_metadata"] = {
        "source": source,
        "total_video_frames": total_video_frames,
        "frames_analyzed": processed_count,
        "frame_skip": frame_skip,
        "processing_time_sec": round(elapsed, 2),
        "fps_throughput": round(processed_count / max(0.001, elapsed), 2),
        "vehicle_model": vehicle_model,
        "plate_model": plate_model,
        "ocr_enabled": enable_ocr,
    }

    # Save JSON report
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "diagnostic_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[V0.5.1] JSON report saved: {json_path}")

    # Save human-readable text report
    txt_path = os.path.join(output_dir, "diagnostic_report.txt")
    _write_text_report(report, txt_path)
    print(f"[V0.5.1] Text report saved: {txt_path}")

    # Print summary to console
    _print_summary(report)

    return report


def _write_text_report(report: Dict[str, Any], path: str) -> None:
    """Write a formatted human-readable diagnostic report."""
    lines = []
    lines.append("=" * 80)
    lines.append("TRINETRA V0.5.1 — CCTV PIPELINE INTEGRATION DIAGNOSTIC REPORT")
    lines.append("=" * 80)

    meta = report.get("experiment_metadata", {})
    lines.append(f"Source:              {meta.get('source', 'N/A')}")
    lines.append(f"Frames Analyzed:     {meta.get('frames_analyzed', 0)} / {meta.get('total_video_frames', 0)}")
    lines.append(f"Processing Time:     {meta.get('processing_time_sec', 0)}s")
    lines.append(f"Throughput:          {meta.get('fps_throughput', 0)} FPS")
    lines.append("")

    # Summary
    s = report.get("summary", {})
    lines.append("─── PIPELINE SUMMARY ───────────────────────────────────────────────────────────")
    lines.append(f"  Frames with vehicles:      {s.get('frames_with_vehicles', 0)} / {s.get('total_frames_analyzed', 0)}")
    lines.append(f"  Frames with plate detected: {s.get('frames_with_plate_detected', 0)}")
    lines.append(f"  Frames with OCR success:   {s.get('frames_with_ocr_success', 0)}")
    lines.append(f"  Overall success rate:      {s.get('overall_success_rate_pct', 0)}%")
    lines.append("")

    # Stage 1
    s1 = report.get("stage_1_vehicle_detection", {})
    lines.append("─── STAGE 1: VEHICLE DETECTION ─────────────────────────────────────────────────")
    lines.append(f"  Total vehicles detected:   {s1.get('total_vehicles_detected', 0)}")
    lines.append(f"  Detection rate:            {s1.get('detection_rate_pct', 0)}%")
    lines.append(f"  Class distribution:        {s1.get('class_distribution', {})}")
    cs = s1.get("confidence_stats", {})
    lines.append(f"  Confidence:                mean={cs.get('mean', 0):.4f}  min={cs.get('min', 0):.4f}  max={cs.get('max', 0):.4f}")
    lines.append("")

    # Stage 2
    s2 = report.get("stage_2_vehicle_crop_quality", {})
    lines.append("─── STAGE 2: VEHICLE CROP QUALITY ──────────────────────────────────────────────")
    lines.append(f"  Total crops:               {s2.get('total_crops_produced', 0)}")
    lines.append(f"  Crops too small (<24px):   {s2.get('crops_too_small', 0)} ({s2.get('crop_too_small_pct', 0)}%)")
    cw = s2.get("crop_width_stats", {})
    ch = s2.get("crop_height_stats", {})
    lines.append(f"  Width stats:               mean={cw.get('mean', 0):.0f}  min={cw.get('min', 0):.0f}  max={cw.get('max', 0):.0f}")
    lines.append(f"  Height stats:              mean={ch.get('mean', 0):.0f}  min={ch.get('min', 0):.0f}  max={ch.get('max', 0):.0f}")
    lines.append("")

    # Stage 3
    s3 = report.get("stage_3_plate_detection", {})
    lines.append("─── STAGE 3: PLATE DETECTION ───────────────────────────────────────────────────")
    lines.append(f"  Crops with plates:         {s3.get('crops_with_plates', 0)}")
    lines.append(f"  Plate detection rate:      {s3.get('plate_detection_rate_pct', 0)}%")
    lines.append(f"  Total plates detected:     {s3.get('total_plates_detected', 0)}")
    pc = s3.get("plate_confidence_stats", {})
    lines.append(f"  Plate confidence:          mean={pc.get('mean', 0):.4f}  min={pc.get('min', 0):.4f}  max={pc.get('max', 0):.4f}")
    pw = s3.get("plate_crop_width_stats", {})
    ph = s3.get("plate_crop_height_stats", {})
    if pw.get("count", 0) > 0:
        lines.append(f"  Plate crop width:          mean={pw.get('mean', 0):.0f}  min={pw.get('min', 0):.0f}  max={pw.get('max', 0):.0f}")
        lines.append(f"  Plate crop height:         mean={ph.get('mean', 0):.0f}  min={ph.get('min', 0):.0f}  max={ph.get('max', 0):.0f}")
    lines.append("")

    # Stage 4
    s4 = report.get("stage_4_ocr", {})
    lines.append("─── STAGE 4: OCR RECOGNITION ───────────────────────────────────────────────────")
    lines.append(f"  OCR attempted:             {s4.get('ocr_attempted', 0)}")
    lines.append(f"  Non-empty raw texts:       {s4.get('ocr_non_empty_texts', 0)}")
    lines.append(f"  Non-empty normalized:      {s4.get('ocr_normalized_non_empty', 0)}")
    lines.append(f"  OCR success rate:          {s4.get('ocr_success_rate_pct', 0)}%")
    oc = s4.get("ocr_confidence_stats", {})
    if oc.get("count", 0) > 0:
        lines.append(f"  OCR confidence:            mean={oc.get('mean', 0):.4f}  min={oc.get('min', 0):.4f}  max={oc.get('max', 0):.4f}")
    samples = s4.get("sample_recognized_texts", [])
    if samples:
        lines.append(f"  Sample texts:              {samples[:10]}")
    lines.append("")

    # Failure analysis
    fa = report.get("failure_analysis", {})
    lines.append("─── FAILURE ANALYSIS ───────────────────────────────────────────────────────────")
    lines.append(f"  Per-frame failures:        {fa.get('per_frame_failure_distribution', {})}")
    lines.append(f"  Per-vehicle failures:      {fa.get('per_vehicle_failure_distribution', {})}")
    bn = fa.get("dominant_bottleneck", {})
    lines.append(f"  Dominant bottleneck:       {bn.get('stage', 'N/A')} ({bn.get('failure_pct', 0)}%)")
    lines.append(f"  Recommendation:            {bn.get('recommendation', 'N/A')}")
    lines.append("")
    lines.append("=" * 80)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _print_summary(report: Dict[str, Any]) -> None:
    """Print a condensed console summary."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 80)
    s = report.get("summary", {})
    print(f"  Frames analyzed:           {s.get('total_frames_analyzed', 0)}")
    print(f"  Frames with vehicles:      {s.get('frames_with_vehicles', 0)}")
    print(f"  Frames with plates:        {s.get('frames_with_plate_detected', 0)}")
    print(f"  Frames with OCR success:   {s.get('frames_with_ocr_success', 0)}")
    print(f"  Overall success rate:      {s.get('overall_success_rate_pct', 0)}%")

    fa = report.get("failure_analysis", {})
    bn = fa.get("dominant_bottleneck", {})
    print(f"\n  DOMINANT BOTTLENECK: {bn.get('stage', 'N/A')}")
    print(f"  {bn.get('recommendation', 'N/A')}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.5.1 — CCTV Pipeline Integration Diagnostic",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source", "-s",
        required=True,
        help="Path to video file (MP4, AVI, etc.).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/anpr/v051_diagnostic",
        help="Output directory for diagnostic results.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (default: all).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every Nth frame (default: 1 = every frame).",
    )
    parser.add_argument(
        "--vehicle-model",
        default="models/detection/yolo11n.pt",
        help="Path to vehicle detection model.",
    )
    parser.add_argument(
        "--plate-model",
        default="models/anpr/plate_detector.pt",
        help="Path to plate detection model.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, 0 (GPU).",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip OCR stage (plate detection only).",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Skip saving visualization images.",
    )
    parser.add_argument(
        "--no-crops",
        action="store_true",
        help="Skip saving vehicle/plate crop images.",
    )
    args = parser.parse_args()

    run_diagnostic(
        source=args.source,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
        frame_skip=args.frame_skip,
        vehicle_model=args.vehicle_model,
        plate_model=args.plate_model,
        device=args.device,
        enable_ocr=not args.no_ocr,
        save_visualizations=not args.no_visualizations,
        save_crops=not args.no_crops,
    )


if __name__ == "__main__":
    main()
