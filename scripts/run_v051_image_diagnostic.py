#!/usr/bin/env python3
"""TRINETRA V0.5.1 — Still-Image Pipeline Diagnostic.

Since the available CCTV test videos (VIRAT) contain no vehicles,
this script runs the full 4-stage pipeline diagnostic on still images:

1. ANPR fixture images (vehicle_with_plate_01.jpg, vehicle_with_plate_02.jpg)
2. IURS-NPDS test set images (actual Indian plates)

This isolates stages 2–4 (crop, plate detect, OCR) independent of
the video ingestion path, providing diagnostic data for the full
vehicle-crop → plate-detection → OCR chain.

Usage:
    python scripts/run_v051_image_diagnostic.py
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def run_image_diagnostic(
    output_dir: str = "outputs/anpr/v051_image_diagnostic",
    plate_model: str = "models/anpr/plate_detector.pt",
    vehicle_model: str = "models/detection/yolo11n.pt",
    device: str = "auto",
    enable_ocr: bool = True,
    max_iurs_samples: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run stage-by-stage diagnostic on still images."""

    from ultralytics import YOLO

    # Resolve device
    if device == "auto":
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    os.makedirs(output_dir, exist_ok=True)
    viz_dir = os.path.join(output_dir, "visualizations")
    crop_dir = os.path.join(output_dir, "crops")
    os.makedirs(viz_dir, exist_ok=True)
    os.makedirs(crop_dir, exist_ok=True)

    print("=" * 80)
    print("TRINETRA V0.5.1 — STILL-IMAGE PIPELINE DIAGNOSTIC")
    print("=" * 80)

    # Load models
    print(f"[V0.5.1] Loading vehicle detector: {vehicle_model}")
    if not os.path.exists(vehicle_model):
        vehicle_model = "yolo11n.pt"
    veh_det = YOLO(vehicle_model)

    print(f"[V0.5.1] Loading plate detector: {plate_model}")
    plate_det = YOLO(plate_model)

    # OCR (lazy)
    ocr_reader = None
    normalizer = None
    if enable_ocr:
        from trinetra.anpr.ocr import EasyOCRProvider
        from trinetra.anpr.normalizer import PlateTextNormalizer
        ocr_provider = EasyOCRProvider()
        normalizer = PlateTextNormalizer()

    # COCO vehicle class IDs
    VEHICLE_CLASSES = [2, 3, 5, 7]
    VEHICLE_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    # ------------------------------------------------------------------
    # Collect test images
    # ------------------------------------------------------------------
    image_groups = {}

    # Group 1: ANPR fixtures (vehicle images with plates)
    fixture_dir = "data/anpr/fixtures"
    fixture_images = []
    if os.path.isdir(fixture_dir):
        for f in sorted(os.listdir(fixture_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and "vehicle" in f.lower():
                fixture_images.append(os.path.join(fixture_dir, f))
    image_groups["anpr_fixtures"] = fixture_images
    print(f"  ANPR fixtures:        {len(fixture_images)} images")

    # Group 2: IURS-NPDS test set
    iurs_test_dir = "data/anpr/iurs_yolo/images/test"
    iurs_images = []
    if os.path.isdir(iurs_test_dir):
        import random
        random.seed(seed)
        all_iurs = sorted([
            os.path.join(iurs_test_dir, f) for f in os.listdir(iurs_test_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        iurs_images = random.sample(all_iurs, min(max_iurs_samples, len(all_iurs)))
    image_groups["iurs_npds_test"] = iurs_images
    print(f"  IURS-NPDS test set:   {len(iurs_images)} images (sampled)")

    # Group 3: Plate crops (direct plate detection bypass)
    plate_crops_dir = "data/anpr/fixtures"
    plate_crop_images = []
    if os.path.isdir(plate_crops_dir):
        for f in sorted(os.listdir(plate_crops_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and "plate_crop" in f.lower():
                plate_crop_images.append(os.path.join(plate_crops_dir, f))
    image_groups["plate_crops"] = plate_crop_images
    print(f"  Plate crop fixtures:  {len(plate_crop_images)} images")

    print("=" * 80)

    # ------------------------------------------------------------------
    # Run diagnostics
    # ------------------------------------------------------------------
    all_results = {}

    for group_name, images in image_groups.items():
        if not images:
            continue

        print(f"\n--- Processing group: {group_name} ({len(images)} images) ---")

        group_stats = {
            "images_total": len(images),
            "vehicles_found": 0,
            "vehicle_details": [],
            "crops_produced": 0,
            "crops_too_small": 0,
            "plates_detected": 0,
            "plate_confidences": [],
            "ocr_successes": 0,
            "ocr_texts": [],
            "ocr_confidences": [],
            "failure_counts": defaultdict(int),
            "per_image": [],
        }

        for img_idx, img_path in enumerate(images):
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [WARN] Cannot read: {img_path}")
                continue

            h, w = img.shape[:2]
            img_name = Path(img_path).stem
            img_record = {
                "image": img_name,
                "size": f"{w}x{h}",
                "vehicles": 0,
                "plates": 0,
                "ocr_text": "",
                "failure": None,
            }

            # ---- Stage 1: Vehicle detection ----
            veh_results = veh_det(
                img, classes=VEHICLE_CLASSES, conf=0.25, device=device, verbose=False
            )
            veh_boxes = veh_results[0].boxes if veh_results else None
            vehicles = []
            if veh_boxes is not None and len(veh_boxes) > 0:
                for vb in veh_boxes:
                    xyxy = vb.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(vb.cls[0].cpu().numpy())
                    conf = float(vb.conf[0].cpu().numpy())
                    vehicles.append({
                        "bbox": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        "class": VEHICLE_NAMES.get(cls_id, f"cls_{cls_id}"),
                        "conf": round(conf, 4),
                    })

            img_record["vehicles"] = len(vehicles)
            group_stats["vehicles_found"] += len(vehicles)

            if not vehicles:
                # For IURS images (which are vehicle close-ups), skip vehicle detection
                # and run plate detector directly on full image
                if group_name in ("iurs_npds_test", "plate_crops"):
                    # Treat the full image as a "vehicle crop"
                    vehicles = [{"bbox": (0, 0, w, h), "class": "full_image", "conf": 1.0}]
                else:
                    img_record["failure"] = "no_vehicle"
                    group_stats["failure_counts"]["no_vehicle"] += 1
                    group_stats["per_image"].append(img_record)
                    continue

            # ---- Stage 2-4: Per vehicle ----
            any_plate = False
            any_ocr = False
            ocr_texts = []

            for vi, v in enumerate(vehicles):
                x1, y1, x2, y2 = v["bbox"]
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                cw, ch = x2 - x1, y2 - y1

                group_stats["crops_produced"] += 1
                group_stats["vehicle_details"].append({
                    "class": v["class"],
                    "conf": v["conf"],
                    "crop_size": f"{cw}x{ch}",
                })

                if cw < 24 or ch < 24:
                    group_stats["crops_too_small"] += 1
                    continue

                vehicle_crop = img[y1:y2, x1:x2].copy()
                if vehicle_crop.size == 0:
                    continue

                # ---- Stage 3: Plate detection ----
                p_results = plate_det(vehicle_crop, conf=0.25, device=device, verbose=False)
                p_boxes = p_results[0].boxes if p_results else None

                if p_boxes is None or len(p_boxes) == 0:
                    group_stats["failure_counts"]["no_plate"] += 1
                    continue

                for pb in p_boxes:
                    pxyxy = pb.xyxy[0].cpu().numpy().astype(int)
                    pconf = float(pb.conf[0].cpu().numpy())
                    group_stats["plates_detected"] += 1
                    group_stats["plate_confidences"].append(pconf)
                    any_plate = True

                    # Extract plate crop
                    px1 = max(0, min(int(pxyxy[0]), cw))
                    py1 = max(0, min(int(pxyxy[1]), ch))
                    px2 = max(0, min(int(pxyxy[2]), cw))
                    py2 = max(0, min(int(pxyxy[3]), ch))

                    if (px2 - px1) < 5 or (py2 - py1) < 5:
                        continue

                    plate_crop = vehicle_crop[py1:py2, px1:px2].copy()

                    # Save plate crop
                    crop_path = os.path.join(crop_dir, f"{group_name}_{img_name}_plate.jpg")
                    cv2.imwrite(crop_path, plate_crop)

                    # ---- Stage 4: OCR ----
                    if enable_ocr and ocr_provider:
                        ocr_result = ocr_provider.read(plate_crop)
                        normalized = normalizer.normalize(ocr_result.raw_text) if normalizer else ocr_result.raw_text

                        if normalized:
                            any_ocr = True
                            ocr_texts.append(normalized)
                            group_stats["ocr_successes"] += 1
                            group_stats["ocr_texts"].append(normalized)

                        if ocr_result.confidence is not None:
                            group_stats["ocr_confidences"].append(ocr_result.confidence)

            img_record["plates"] = 1 if any_plate else 0
            img_record["ocr_text"] = "; ".join(ocr_texts) if ocr_texts else ""

            if not any_plate:
                img_record["failure"] = "no_plate"
                group_stats["failure_counts"]["no_plate"] += 1
            elif not any_ocr:
                img_record["failure"] = "ocr_failed"
                group_stats["failure_counts"]["ocr_failed"] += 1
            else:
                img_record["failure"] = None
                group_stats["failure_counts"]["success"] += 1

            group_stats["per_image"].append(img_record)

            # Progress
            if (img_idx + 1) % 5 == 0 or img_idx == 0:
                status = img_record["failure"] or "OK"
                print(
                    f"  [{img_idx+1:3d}/{len(images)}] {img_name:30s} | "
                    f"V:{img_record['vehicles']:2d} P:{img_record['plates']:2d} "
                    f"OCR:{img_record['ocr_text'][:20]:20s} | {status}"
                )

        # Compute group summary
        group_stats["failure_counts"] = dict(group_stats["failure_counts"])
        plate_confs = group_stats["plate_confidences"]
        ocr_confs = group_stats["ocr_confidences"]
        group_stats["plate_conf_mean"] = round(float(np.mean(plate_confs)), 4) if plate_confs else 0
        group_stats["ocr_conf_mean"] = round(float(np.mean(ocr_confs)), 4) if ocr_confs else 0
        group_stats["plate_detection_rate"] = round(
            100 * group_stats["plates_detected"] / max(1, group_stats["crops_produced"] - group_stats["crops_too_small"]),
            2,
        )
        group_stats["ocr_success_rate"] = round(
            100 * group_stats["ocr_successes"] / max(1, group_stats["plates_detected"]),
            2,
        )

        all_results[group_name] = group_stats

        print(f"\n  Summary for {group_name}:")
        print(f"    Vehicles found:      {group_stats['vehicles_found']}")
        print(f"    Crops produced:      {group_stats['crops_produced']}")
        print(f"    Plates detected:     {group_stats['plates_detected']} ({group_stats['plate_detection_rate']}%)")
        print(f"    OCR successes:       {group_stats['ocr_successes']} ({group_stats['ocr_success_rate']}%)")
        print(f"    Failure distribution: {group_stats['failure_counts']}")

    # ------------------------------------------------------------------
    # Consolidated report
    # ------------------------------------------------------------------
    report = {
        "experiment": "V0.5.1 Still-Image Pipeline Diagnostic",
        "models": {"vehicle": vehicle_model, "plate": plate_model},
        "ocr_enabled": enable_ocr,
        "groups": {},
    }

    for name, stats in all_results.items():
        report["groups"][name] = {
            "images_total": stats["images_total"],
            "vehicles_found": stats["vehicles_found"],
            "crops_produced": stats["crops_produced"],
            "crops_too_small": stats["crops_too_small"],
            "plates_detected": stats["plates_detected"],
            "plate_detection_rate_pct": stats["plate_detection_rate"],
            "plate_conf_mean": stats["plate_conf_mean"],
            "ocr_successes": stats["ocr_successes"],
            "ocr_success_rate_pct": stats["ocr_success_rate"],
            "ocr_conf_mean": stats["ocr_conf_mean"],
            "sample_ocr_texts": stats["ocr_texts"][:15],
            "failure_distribution": stats["failure_counts"],
            "per_image_details": stats["per_image"],
        }

    # Identify dominant bottleneck across groups
    total_crops = sum(s["crops_produced"] for s in all_results.values())
    total_plates = sum(s["plates_detected"] for s in all_results.values())
    total_ocr = sum(s["ocr_successes"] for s in all_results.values())
    all_failures = defaultdict(int)
    for s in all_results.values():
        for k, v in s["failure_counts"].items():
            all_failures[k] += v

    report["aggregate"] = {
        "total_images": sum(s["images_total"] for s in all_results.values()),
        "total_vehicles_found": sum(s["vehicles_found"] for s in all_results.values()),
        "total_crops": total_crops,
        "total_plates": total_plates,
        "total_ocr_successes": total_ocr,
        "overall_plate_rate_pct": round(100 * total_plates / max(1, total_crops), 2),
        "overall_ocr_rate_pct": round(100 * total_ocr / max(1, total_plates), 2),
        "failure_distribution": dict(all_failures),
    }

    # Save
    json_path = os.path.join(output_dir, "image_diagnostic_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[V0.5.1] JSON report: {json_path}")

    # Console summary
    print("\n" + "=" * 80)
    print("AGGREGATE DIAGNOSTIC RESULTS")
    print("=" * 80)
    agg = report["aggregate"]
    print(f"  Total images:          {agg['total_images']}")
    print(f"  Total vehicles found:  {agg['total_vehicles_found']}")
    print(f"  Total crops → plates:  {agg['total_crops']} → {agg['total_plates']} ({agg['overall_plate_rate_pct']}%)")
    print(f"  Plates → OCR success:  {agg['total_plates']} → {agg['total_ocr_successes']} ({agg['overall_ocr_rate_pct']}%)")
    print(f"  Failure distribution:  {dict(all_failures)}")
    print("=" * 80)

    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="V0.5.1 Still-Image Diagnostic")
    parser.add_argument("--output-dir", default="outputs/anpr/v051_image_diagnostic")
    parser.add_argument("--max-iurs-samples", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()

    run_image_diagnostic(
        output_dir=args.output_dir,
        device=args.device,
        enable_ocr=not args.no_ocr,
        max_iurs_samples=args.max_iurs_samples,
    )
