#!/usr/bin/env python3
"""TRINETRA V0.5.2 — External Generalization Evaluation.

Evaluates the IURS-NPDS-trained plate detector on the DataCluster external
hold-out dataset. This is an external Indian license-plate generalization
test — NOT CCTV validation.

Phases covered:
    5. Run trained plate detector on every DataCluster image
    6. Calculate precision, recall, F1, mAP@0.50, mAP@0.50:0.95
    7. Per-image failure analysis
    8. Visual error analysis
    9. IURS vs DataCluster comparison
   10. Dataset domain analysis
   11. OCR evaluation on detected plates

Usage:
    python scripts/run_v052_external_eval.py
    python scripts/run_v052_external_eval.py --no-ocr
    python scripts/run_v052_external_eval.py --no-visualizations
"""

import argparse
import csv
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


# ---------------------------------------------------------------------------
# IoU and matching utilities
# ---------------------------------------------------------------------------

def compute_iou(box_a: Tuple[float, ...], box_b: Tuple[float, ...]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def match_predictions_to_ground_truth(
    gt_boxes: List[Tuple[float, ...]],
    pred_boxes: List[Tuple[float, ...]],
    pred_confs: List[float],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int, List[Dict[str, Any]]]:
    """Match predictions to ground-truth boxes using greedy IoU matching.

    Returns:
        (tp, fp, fn, match_details)
    """
    if not pred_boxes:
        return 0, 0, len(gt_boxes), []

    if not gt_boxes:
        return 0, len(pred_boxes), 0, []

    # Sort predictions by confidence (descending)
    sorted_indices = sorted(range(len(pred_confs)), key=lambda i: pred_confs[i], reverse=True)

    gt_matched = [False] * len(gt_boxes)
    match_details = []
    tp = 0
    fp = 0

    for pi in sorted_indices:
        pred = pred_boxes[pi]
        best_iou = 0.0
        best_gi = -1

        for gi, gt in enumerate(gt_boxes):
            if gt_matched[gi]:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi

        if best_iou >= iou_threshold and best_gi >= 0:
            tp += 1
            gt_matched[best_gi] = True
            match_details.append({
                "pred_idx": pi,
                "gt_idx": best_gi,
                "iou": round(best_iou, 4),
                "confidence": round(pred_confs[pi], 4),
                "matched": True,
            })
        else:
            fp += 1
            match_details.append({
                "pred_idx": pi,
                "gt_idx": -1,
                "iou": round(best_iou, 4),
                "confidence": round(pred_confs[pi], 4),
                "matched": False,
            })

    fn = sum(1 for m in gt_matched if not m)
    return tp, fp, fn, match_details


def compute_ap(
    gt_boxes_all: List[List[Tuple[float, ...]]],
    pred_boxes_all: List[List[Tuple[float, ...]]],
    pred_confs_all: List[List[float]],
    iou_threshold: float = 0.5,
) -> float:
    """Compute Average Precision at a single IoU threshold across all images."""
    # Collect all predictions with image index
    all_preds = []
    total_gt = 0
    for img_idx in range(len(gt_boxes_all)):
        total_gt += len(gt_boxes_all[img_idx])
        for pi in range(len(pred_boxes_all[img_idx])):
            all_preds.append({
                "img_idx": img_idx,
                "pred_idx": pi,
                "conf": pred_confs_all[img_idx][pi],
                "bbox": pred_boxes_all[img_idx][pi],
            })

    if total_gt == 0:
        return 0.0

    # Sort all predictions by confidence
    all_preds.sort(key=lambda x: x["conf"], reverse=True)

    # Track which GT boxes are matched per image
    gt_matched = {i: [False] * len(gt_boxes_all[i]) for i in range(len(gt_boxes_all))}

    tp_cumsum = []
    fp_cumsum = []
    tp_count = 0
    fp_count = 0

    for pred in all_preds:
        img_idx = pred["img_idx"]
        pred_box = pred["bbox"]
        gts = gt_boxes_all[img_idx]

        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gts):
            if gt_matched[img_idx][gi]:
                continue
            iou = compute_iou(pred_box, gt)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi

        if best_iou >= iou_threshold and best_gi >= 0:
            tp_count += 1
            gt_matched[img_idx][best_gi] = True
        else:
            fp_count += 1

        tp_cumsum.append(tp_count)
        fp_cumsum.append(fp_count)

    # Compute precision-recall curve
    precisions = []
    recalls = []
    for i in range(len(tp_cumsum)):
        prec = tp_cumsum[i] / (tp_cumsum[i] + fp_cumsum[i]) if (tp_cumsum[i] + fp_cumsum[i]) > 0 else 0
        rec = tp_cumsum[i] / total_gt if total_gt > 0 else 0
        precisions.append(prec)
        recalls.append(rec)

    # 11-point interpolation AP
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        prec_at_rec = [precisions[i] for i in range(len(recalls)) if recalls[i] >= t]
        ap += max(prec_at_rec) / 11.0 if prec_at_rec else 0.0

    return ap


def compute_map_range(
    gt_boxes_all: List[List[Tuple[float, ...]]],
    pred_boxes_all: List[List[Tuple[float, ...]]],
    pred_confs_all: List[List[float]],
    iou_start: float = 0.5,
    iou_end: float = 0.95,
    iou_step: float = 0.05,
) -> Tuple[float, Dict[str, float]]:
    """Compute mAP across a range of IoU thresholds."""
    aps = {}
    for iou_thresh in np.arange(iou_start, iou_end + iou_step / 2, iou_step):
        iou_thresh = round(iou_thresh, 2)
        ap = compute_ap(gt_boxes_all, pred_boxes_all, pred_confs_all, iou_thresh)
        aps[f"AP@{iou_thresh:.2f}"] = round(ap, 4)

    mean_ap = float(np.mean(list(aps.values()))) if aps else 0.0
    return round(mean_ap, 4), aps


# ---------------------------------------------------------------------------
# YOLO label reader
# ---------------------------------------------------------------------------

def read_yolo_labels(label_path: str, img_w: int, img_h: int) -> List[Tuple[float, ...]]:
    """Read YOLO labels and convert to (x1, y1, x2, y2) pixel coordinates."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, cx, cy, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append((x1, y1, x2, y2))
    return boxes


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_external_evaluation(
    eval_dir: str = "data/anpr/external_datacluster_eval",
    output_dir: str = "outputs/anpr/external_datacluster",
    plate_model: str = "models/anpr/plate_detector.pt",
    device: str = "auto",
    enable_ocr: bool = True,
    save_visualizations: bool = True,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Run the complete external generalization evaluation."""

    from ultralytics import YOLO

    if device == "auto":
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    os.makedirs(output_dir, exist_ok=True)
    viz_dir = os.path.join(output_dir, "visualizations")
    if save_visualizations:
        os.makedirs(viz_dir, exist_ok=True)

    print("=" * 80)
    print("TRINETRA V0.5.2 — EXTERNAL GENERALIZATION EVALUATION")
    print("=" * 80)
    print(f"  Eval dataset:    {eval_dir}")
    print(f"  Plate model:     {plate_model}")
    print(f"  Output:          {output_dir}")
    print(f"  OCR enabled:     {enable_ocr}")
    print("=" * 80)

    # Load plate detector
    print("[V0.5.2] Loading plate detector...")
    detector = YOLO(plate_model)

    # OCR (lazy)
    ocr_provider = None
    normalizer = None
    if enable_ocr:
        try:
            from trinetra.anpr.ocr import EasyOCRProvider
            from trinetra.anpr.normalizer import PlateTextNormalizer
            ocr_provider = EasyOCRProvider()
            normalizer = PlateTextNormalizer()
        except ImportError:
            print("[V0.5.2] EasyOCR not available, skipping OCR")
            enable_ocr = False

    # Load plate text ground truth if available
    texts_path = os.path.join(eval_dir, "plate_texts.json")
    plate_texts_gt = {}
    if os.path.exists(texts_path):
        with open(texts_path, "r", encoding="utf-8") as f:
            plate_texts_gt = json.load(f)

    # Collect images
    images_dir = os.path.join(eval_dir, "images")
    labels_dir = os.path.join(eval_dir, "labels")
    img_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    print(f"[V0.5.2] {len(img_files)} images to evaluate")

    # ------------------------------------------------------------------
    # Phase 5 & 6: Run detector and compute metrics
    # ------------------------------------------------------------------
    all_gt_boxes = []
    all_pred_boxes = []
    all_pred_confs = []
    per_image_results = []
    ocr_results = []

    for idx, img_name in enumerate(img_files):
        img_path = os.path.join(images_dir, img_name)
        stem = Path(img_name).stem
        label_path = os.path.join(labels_dir, f"{stem}.txt")

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        # Load ground truth
        gt_boxes = read_yolo_labels(label_path, w, h)

        # Run detector
        t0 = time.time()
        results = detector(img, conf=conf_threshold, device=device, verbose=False)
        latency_ms = (time.time() - t0) * 1000

        # Extract predictions
        pred_boxes = []
        pred_confs = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    pred_boxes.append((float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])))
                    pred_confs.append(conf)

        all_gt_boxes.append(gt_boxes)
        all_pred_boxes.append(pred_boxes)
        all_pred_confs.append(pred_confs)

        # Match at IoU=0.5 for per-image metrics
        tp, fp, fn, match_details = match_predictions_to_ground_truth(
            gt_boxes, pred_boxes, pred_confs, iou_threshold=0.5
        )
        max_iou = max([m["iou"] for m in match_details], default=0.0)
        best_conf = max([m["confidence"] for m in match_details if m["matched"]], default=0.0)

        per_image = {
            "filename": img_name,
            "gt_plates": len(gt_boxes),
            "pred_plates": len(pred_boxes),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "max_iou": round(max_iou, 4),
            "best_matched_conf": round(best_conf, 4),
            "latency_ms": round(latency_ms, 2),
        }
        per_image_results.append(per_image)

        # OCR on detected plates
        if enable_ocr and pred_boxes:
            for pi, (px1, py1, px2, py2) in enumerate(pred_boxes):
                px1i = max(0, min(int(px1), w))
                py1i = max(0, min(int(py1), h))
                px2i = max(0, min(int(px2), w))
                py2i = max(0, min(int(py2), h))

                if (px2i - px1i) < 5 or (py2i - py1i) < 5:
                    continue

                plate_crop = img[py1i:py2i, px1i:px2i].copy()
                ocr_result = ocr_provider.read(plate_crop)
                normalized = normalizer.normalize(ocr_result.raw_text) if normalizer else ocr_result.raw_text

                ocr_results.append({
                    "filename": img_name,
                    "plate_bbox": [px1i, py1i, px2i, py2i],
                    "detector_confidence": round(pred_confs[pi], 4),
                    "ocr_raw_text": ocr_result.raw_text,
                    "ocr_normalized_text": normalized,
                    "ocr_confidence": round(ocr_result.confidence, 4) if ocr_result.confidence is not None else None,
                })

        # Visualization
        if save_visualizations:
            _draw_evaluation_image(img, gt_boxes, pred_boxes, pred_confs,
                                   match_details, os.path.join(viz_dir, f"{stem}_eval.jpg"))

        # Progress
        if (idx + 1) % 10 == 0 or idx < 5:
            print(f"  [{idx+1:3d}/{len(img_files)}] {stem:15s} GT:{len(gt_boxes)} "
                  f"Pred:{len(pred_boxes)} TP:{tp} FP:{fp} FN:{fn} IoU:{max_iou:.3f}")

    # ------------------------------------------------------------------
    # Phase 6: Compute aggregate metrics
    # ------------------------------------------------------------------
    total_tp = sum(r["true_positives"] for r in per_image_results)
    total_fp = sum(r["false_positives"] for r in per_image_results)
    total_fn = sum(r["false_negatives"] for r in per_image_results)
    total_gt = sum(r["gt_plates"] for r in per_image_results)
    total_pred = sum(r["pred_plates"] for r in per_image_results)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    map50 = compute_ap(all_gt_boxes, all_pred_boxes, all_pred_confs, iou_threshold=0.5)
    map50_95, per_iou_aps = compute_map_range(all_gt_boxes, all_pred_boxes, all_pred_confs)

    metrics = {
        "dataset": "DataCluster Indian Number Plate Sample (External Hold-Out)",
        "model": plate_model,
        "evaluation_type": "External Indian plate generalization test",
        "num_images": len(img_files),
        "num_ground_truth_plates": total_gt,
        "num_predictions": total_pred,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "plate_detection_precision": round(precision, 4),
        "plate_detection_recall": round(recall, 4),
        "plate_detection_f1": round(f1, 4),
        "mAP_at_0.50": round(map50, 4),
        "mAP_at_0.50_0.95": round(map50_95, 4),
        "per_iou_APs": per_iou_aps,
        "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in per_image_results])), 2),
    }

    # Save metrics
    metrics_json_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    metrics_txt_path = os.path.join(output_dir, "metrics.txt")
    _write_metrics_txt(metrics, metrics_txt_path)

    # ------------------------------------------------------------------
    # Phase 7: Per-image CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(output_dir, "per_image_results.csv")
    _write_per_image_csv(per_image_results, csv_path)

    # ------------------------------------------------------------------
    # Phase 9: IURS vs DataCluster comparison
    # ------------------------------------------------------------------
    comparison = _build_comparison(metrics)
    comp_json_path = os.path.join(os.path.dirname(output_dir), "iurs_vs_external_comparison.json")
    with open(comp_json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    comp_txt_path = os.path.join(os.path.dirname(output_dir), "iurs_vs_external_comparison.txt")
    _write_comparison_txt(comparison, comp_txt_path)

    # ------------------------------------------------------------------
    # Phase 10: Domain statistics
    # ------------------------------------------------------------------
    domain_stats = _compute_domain_comparison(eval_dir)
    domain_path = os.path.join(output_dir, "domain_analysis.json")
    with open(domain_path, "w", encoding="utf-8") as f:
        json.dump(domain_stats, f, indent=2)

    # ------------------------------------------------------------------
    # Phase 11: OCR CSV
    # ------------------------------------------------------------------
    if ocr_results:
        ocr_csv_path = os.path.join(output_dir, "ocr_results.csv")
        _write_ocr_csv(ocr_results, ocr_csv_path)

    # ------------------------------------------------------------------
    # Phase 8: Contact sheet
    # ------------------------------------------------------------------
    if save_visualizations:
        _create_contact_sheet(per_image_results, viz_dir, output_dir)

    # Print summary
    _print_summary(metrics, comparison, ocr_results)

    return {
        "metrics": metrics,
        "comparison": comparison,
        "per_image_count": len(per_image_results),
        "ocr_results_count": len(ocr_results),
    }


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _draw_evaluation_image(
    img: np.ndarray,
    gt_boxes: List[Tuple[float, ...]],
    pred_boxes: List[Tuple[float, ...]],
    pred_confs: List[float],
    match_details: List[Dict],
    output_path: str,
) -> None:
    """Draw GT (blue) and predictions (green=TP, red=FP) on image."""
    annotated = img.copy()

    # Draw ground truth boxes (blue)
    for gt in gt_boxes:
        x1, y1, x2, y2 = [int(v) for v in gt]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 128, 0), 2)
        cv2.putText(annotated, "GT", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)

    # Draw predictions
    matched_pred_idxs = {m["pred_idx"] for m in match_details if m["matched"]}
    for pi, (pred, conf) in enumerate(zip(pred_boxes, pred_confs)):
        x1, y1, x2, y2 = [int(v) for v in pred]
        if pi in matched_pred_idxs:
            color = (0, 255, 0)  # Green = TP
            label = f"TP {conf:.2f}"
        else:
            color = (0, 0, 255)  # Red = FP
            label = f"FP {conf:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.imwrite(output_path, annotated)


def _create_contact_sheet(
    per_image_results: List[Dict],
    viz_dir: str,
    output_dir: str,
    thumb_size: int = 320,
    cols: int = 5,
) -> None:
    """Create a contact sheet of representative evaluation cases."""
    # Select representative cases
    cases = {}

    # 1. Correct detections (TP > 0, FP = 0, FN = 0)
    correct = [r for r in per_image_results if r["true_positives"] > 0 and r["false_positives"] == 0 and r["false_negatives"] == 0]
    if correct:
        cases["correct"] = correct[:3]

    # 2. Missed plates (FN > 0)
    missed = [r for r in per_image_results if r["false_negatives"] > 0]
    if missed:
        cases["missed"] = missed[:3]

    # 3. False positives
    fp_cases = [r for r in per_image_results if r["false_positives"] > 0]
    if fp_cases:
        cases["false_positive"] = fp_cases[:2]

    # 4. Low confidence
    low_conf = [r for r in per_image_results if 0 < r["best_matched_conf"] < 0.5]
    if low_conf:
        cases["low_confidence"] = low_conf[:2]

    # Collect thumbnails
    thumbs = []
    labels = []
    for case_type, items in cases.items():
        for item in items:
            stem = Path(item["filename"]).stem
            viz_path = os.path.join(viz_dir, f"{stem}_eval.jpg")
            if os.path.exists(viz_path):
                thumb = cv2.imread(viz_path)
                if thumb is not None:
                    th, tw = thumb.shape[:2]
                    scale = thumb_size / max(th, tw)
                    new_w = int(tw * scale)
                    new_h = int(th * scale)
                    thumb = cv2.resize(thumb, (new_w, new_h))
                    # Pad to square
                    canvas = np.zeros((thumb_size, thumb_size, 3), dtype=np.uint8)
                    y_off = (thumb_size - new_h) // 2
                    x_off = (thumb_size - new_w) // 2
                    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = thumb
                    # Add label
                    label = f"{case_type}: {item['filename']}"
                    cv2.putText(canvas, label[:40], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                    cv2.putText(canvas, f"TP:{item['true_positives']} FP:{item['false_positives']} FN:{item['false_negatives']}",
                                (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                    thumbs.append(canvas)

    if not thumbs:
        return

    # Arrange in grid
    rows = (len(thumbs) + cols - 1) // cols
    grid = np.zeros((rows * thumb_size, cols * thumb_size, 3), dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r = i // cols
        c = i % cols
        grid[r*thumb_size:(r+1)*thumb_size, c*thumb_size:(c+1)*thumb_size] = thumb

    sheet_path = os.path.join(output_dir, "error_analysis_contact_sheet.jpg")
    cv2.imwrite(sheet_path, grid)
    print(f"[V0.5.2] Contact sheet saved: {sheet_path}")


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def _write_metrics_txt(metrics: Dict[str, Any], path: str) -> None:
    lines = [
        "=" * 80,
        "TRINETRA V0.5.2 — EXTERNAL GENERALIZATION DETECTION METRICS",
        "=" * 80,
        f"Dataset:                      {metrics['dataset']}",
        f"Evaluation type:              {metrics['evaluation_type']}",
        f"Model:                        {metrics['model']}",
        "",
        f"Images evaluated:             {metrics['num_images']}",
        f"Ground-truth plates:          {metrics['num_ground_truth_plates']}",
        f"Predictions:                  {metrics['num_predictions']}",
        "",
        f"True positives:               {metrics['true_positives']}",
        f"False positives:              {metrics['false_positives']}",
        f"False negatives:              {metrics['false_negatives']}",
        "",
        f"Plate detection precision:    {metrics['plate_detection_precision']:.4f}",
        f"Plate detection recall:       {metrics['plate_detection_recall']:.4f}",
        f"Plate detection F1:           {metrics['plate_detection_f1']:.4f}",
        f"mAP@0.50:                     {metrics['mAP_at_0.50']:.4f}",
        f"mAP@0.50:0.95:                {metrics['mAP_at_0.50_0.95']:.4f}",
        "",
        f"Mean inference latency:       {metrics['mean_latency_ms']:.2f} ms",
        "",
        "NOTE: This is an external Indian plate generalization test.",
        "      This is NOT CCTV validation.",
        "=" * 80,
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_per_image_csv(results: List[Dict], path: str) -> None:
    fieldnames = [
        "filename", "gt_plates", "pred_plates", "true_positives",
        "false_positives", "false_negatives", "max_iou",
        "best_matched_conf", "latency_ms",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def _write_ocr_csv(results: List[Dict], path: str) -> None:
    fieldnames = [
        "filename", "plate_bbox", "detector_confidence",
        "ocr_raw_text", "ocr_normalized_text", "ocr_confidence",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = dict(r)
            row["plate_bbox"] = str(row["plate_bbox"])
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Phase 9: IURS vs DataCluster comparison
# ---------------------------------------------------------------------------

def _build_comparison(external_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Build comparison between IURS held-out test and DataCluster external."""
    iurs = {
        "precision": 0.9760,
        "recall": 0.9528,
        "f1": 0.9643,
        "mAP_at_0.50": 0.9774,
        "mAP_at_0.50_0.95": 0.6693,
    }
    external = {
        "precision": external_metrics["plate_detection_precision"],
        "recall": external_metrics["plate_detection_recall"],
        "f1": external_metrics["plate_detection_f1"],
        "mAP_at_0.50": external_metrics["mAP_at_0.50"],
        "mAP_at_0.50_0.95": external_metrics["mAP_at_0.50_0.95"],
    }

    comparison = {
        "iurs_internal_test": iurs,
        "datacluster_external": external,
        "differences": {},
        "interpretation": [],
    }

    for key in iurs:
        diff = external[key] - iurs[key]
        comparison["differences"][key] = round(diff, 4)

    # Descriptive interpretations
    if external["precision"] < iurs["precision"]:
        comparison["interpretation"].append(
            "Plate detection precision is lower on the external dataset, "
            "indicating more false-positive detections on the DataCluster images."
        )
    elif external["precision"] > iurs["precision"]:
        comparison["interpretation"].append(
            "Plate detection precision is higher on the external dataset, "
            "indicating fewer false-positive detections on the DataCluster images."
        )

    if external["recall"] < iurs["recall"]:
        comparison["interpretation"].append(
            "Plate detection recall is lower on the external dataset, "
            "indicating reduced generalization to the external image distribution."
        )
    elif external["recall"] > iurs["recall"]:
        comparison["interpretation"].append(
            "Plate detection recall is maintained or improved on the external dataset."
        )

    if external["mAP_at_0.50"] < iurs["mAP_at_0.50"]:
        comparison["interpretation"].append(
            f"mAP@0.50 decreased from {iurs['mAP_at_0.50']:.4f} (IURS) to "
            f"{external['mAP_at_0.50']:.4f} (DataCluster), indicating "
            "a measurable generalization gap at IoU=0.50."
        )
    elif external["mAP_at_0.50"] >= iurs["mAP_at_0.50"]:
        comparison["interpretation"].append(
            f"mAP@0.50 is maintained at {external['mAP_at_0.50']:.4f} on the external dataset, "
            "indicating strong generalization at IoU=0.50."
        )

    comparison["interpretation"].append(
        "This experiment does not constitute real CCTV validation. "
        "Real CCTV performance remains unvalidated until actual "
        "vehicle-containing surveillance footage is tested."
    )

    return comparison


def _write_comparison_txt(comparison: Dict, path: str) -> None:
    iurs = comparison["iurs_internal_test"]
    ext = comparison["datacluster_external"]
    diffs = comparison["differences"]

    lines = [
        "=" * 80,
        "TRINETRA V0.5.2 — IURS vs DataCluster COMPARISON",
        "=" * 80,
        "",
        f"{'Metric':<30} | {'IURS Test':>12} | {'DataCluster':>12} | {'Difference':>12}",
        "-" * 72,
        f"{'Precision':<30} | {iurs['precision']:>12.4f} | {ext['precision']:>12.4f} | {diffs['precision']:>+12.4f}",
        f"{'Recall':<30} | {iurs['recall']:>12.4f} | {ext['recall']:>12.4f} | {diffs['recall']:>+12.4f}",
        f"{'F1':<30} | {iurs['f1']:>12.4f} | {ext['f1']:>12.4f} | {diffs['f1']:>+12.4f}",
        f"{'mAP@0.50':<30} | {iurs['mAP_at_0.50']:>12.4f} | {ext['mAP_at_0.50']:>12.4f} | {diffs['mAP_at_0.50']:>+12.4f}",
        f"{'mAP@0.50:0.95':<30} | {iurs['mAP_at_0.50_0.95']:>12.4f} | {ext['mAP_at_0.50_0.95']:>12.4f} | {diffs['mAP_at_0.50_0.95']:>+12.4f}",
        "",
        "INTERPRETATION:",
    ]
    for interp in comparison["interpretation"]:
        lines.append(f"  - {interp}")

    lines.append("")
    lines.append("NOTE: This is an external Indian plate generalization test, NOT CCTV validation.")
    lines.append("=" * 80)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Phase 10: Domain statistics
# ---------------------------------------------------------------------------

def _compute_domain_comparison(eval_dir: str) -> Dict[str, Any]:
    """Compute domain statistics for the external dataset."""
    images_dir = os.path.join(eval_dir, "images")
    labels_dir = os.path.join(eval_dir, "labels")

    img_widths = []
    img_heights = []
    plate_widths = []
    plate_heights = []
    plate_rel_w = []
    plate_rel_h = []
    plate_rel_area = []

    for f in sorted(os.listdir(images_dir)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(os.path.join(images_dir, f))
        if img is None:
            continue
        h, w = img.shape[:2]
        img_widths.append(w)
        img_heights.append(h)

        stem = Path(f).stem
        label_path = os.path.join(labels_dir, f"{stem}.txt")
        gt_boxes = read_yolo_labels(label_path, w, h)
        for box in gt_boxes:
            pw = box[2] - box[0]
            ph = box[3] - box[1]
            plate_widths.append(pw)
            plate_heights.append(ph)
            plate_rel_w.append(pw / w if w > 0 else 0)
            plate_rel_h.append(ph / h if h > 0 else 0)
            plate_rel_area.append((pw * ph) / (w * h) if (w * h) > 0 else 0)

    def stats(arr):
        if not arr:
            return {}
        return {
            "min": round(float(min(arr)), 4),
            "max": round(float(max(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "median": round(float(np.median(arr)), 4),
        }

    # IURS stats from V0.5 (640x640 resized, so we use pre-resize estimates)
    return {
        "external_datacluster": {
            "image_width": stats(img_widths),
            "image_height": stats(img_heights),
            "plate_width_px": stats(plate_widths),
            "plate_height_px": stats(plate_heights),
            "plate_width_relative": stats(plate_rel_w),
            "plate_height_relative": stats(plate_rel_h),
            "plate_area_relative": stats(plate_rel_area),
        },
        "note": (
            "IURS-NPDS images are resized to 640x640 during training. "
            "DataCluster images retain original camera resolution. "
            "The different image-size distributions may affect detector behavior."
        ),
    }


def _print_summary(metrics: Dict, comparison: Dict, ocr_results: List[Dict]) -> None:
    print("\n" + "=" * 80)
    print("EXTERNAL GENERALIZATION RESULTS")
    print("=" * 80)
    print(f"  Images:                     {metrics['num_images']}")
    print(f"  Ground-truth plates:        {metrics['num_ground_truth_plates']}")
    print(f"  Predictions:                {metrics['num_predictions']}")
    print(f"  TP / FP / FN:               {metrics['true_positives']} / {metrics['false_positives']} / {metrics['false_negatives']}")
    print(f"  Plate detection precision:  {metrics['plate_detection_precision']:.4f}")
    print(f"  Plate detection recall:     {metrics['plate_detection_recall']:.4f}")
    print(f"  Plate detection F1:         {metrics['plate_detection_f1']:.4f}")
    print(f"  mAP@0.50:                   {metrics['mAP_at_0.50']:.4f}")
    print(f"  mAP@0.50:0.95:              {metrics['mAP_at_0.50_0.95']:.4f}")

    if ocr_results:
        non_empty = sum(1 for r in ocr_results if r["ocr_normalized_text"])
        print(f"\n  OCR: {non_empty}/{len(ocr_results)} plates produced non-empty text")
        confs = [r["ocr_confidence"] for r in ocr_results if r["ocr_confidence"] is not None]
        if confs:
            print(f"  OCR mean confidence:        {np.mean(confs):.4f}")

    print(f"\n  NOTE: This is an external Indian plate generalization test.")
    print(f"        This is NOT CCTV validation.")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.5.2 — External Generalization Evaluation",
    )
    parser.add_argument("--eval-dir", default="data/anpr/external_datacluster_eval")
    parser.add_argument("--output-dir", default="outputs/anpr/external_datacluster")
    parser.add_argument("--plate-model", default="models/anpr/plate_detector.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-visualizations", action="store_true")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    run_external_evaluation(
        eval_dir=args.eval_dir,
        output_dir=args.output_dir,
        plate_model=args.plate_model,
        device=args.device,
        enable_ocr=not args.no_ocr,
        save_visualizations=not args.no_visualizations,
        conf_threshold=args.conf,
    )


if __name__ == "__main__":
    main()
