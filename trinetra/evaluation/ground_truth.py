import json
import os
from typing import Any, Dict, List, Optional, Tuple


def load_ground_truth_events(gt_path: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """Load ground-truth events file if present.

    Returns:
        Optional[List[Dict[str, Any]]]: List of ground truth events or None if missing.
    """
    if not gt_path or not os.path.isfile(gt_path):
        return None

    try:
        with open(gt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return None
    except Exception:
        return None


def evaluate_events_ground_truth(
    detected_events: List[Dict[str, Any]],
    ground_truth_events: List[Dict[str, Any]],
    time_tolerance_sec: float = 1.5,
) -> Dict[str, Any]:
    """Perform event-level comparison between system detected events and human ground truth.

    Matching Criterion:
        A system detected event matches a ground truth event if:
        1. detected event 'video_time_sec' falls within [start_time_sec - tol, end_time_sec + tol]
        2. Object classes match (case-insensitive) if specified in ground truth.

    Args:
        detected_events: Events emitted by TRINETRA IntrusionEventLogger.
        ground_truth_events: Human-annotated reference events.
        time_tolerance_sec: Temporal boundary tolerance in seconds (default 1.5s).

    Returns:
        Dict[str, Any]: Evaluation metrics including TP, Missed (FN), False (FP), Precision, Recall, F1.
    """
    num_gt = len(ground_truth_events)
    num_det = len(detected_events)

    if num_gt == 0:
        return {
            "has_ground_truth": True,
            "ground_truth_events_count": 0,
            "system_detected_events_count": num_det,
            "true_positive_events": 0,
            "missed_events": 0,
            "false_events": num_det,
            "event_precision": 0.0 if num_det > 0 else 1.0,
            "event_recall": 0.0,
            "event_f1": 0.0,
            "matches": [],
        }

    matched_gt = set()
    matched_det = set()
    matches = []

    for det_idx, det in enumerate(detected_events):
        det_time = det.get("video_time_sec", 0.0)
        det_class = str(det.get("object_class", "")).lower()

        best_gt_idx = None
        best_overlap = float("inf")

        for gt_idx, gt in enumerate(ground_truth_events):
            gt_start = float(gt.get("start_time_sec", 0.0)) - time_tolerance_sec
            gt_end = float(gt.get("end_time_sec", 0.0)) + time_tolerance_sec
            gt_class = str(gt.get("object_class", "")).lower() if "object_class" in gt else None

            # Class match check
            if gt_class and gt_class != det_class:
                continue

            # Temporal window check
            if gt_start <= det_time <= gt_end:
                # Prefer closest temporal center if multiple match
                gt_center = (float(gt.get("start_time_sec", 0.0)) + float(gt.get("end_time_sec", 0.0))) / 2.0
                dist = abs(det_time - gt_center)
                if dist < best_overlap:
                    best_overlap = dist
                    best_gt_idx = gt_idx

        if best_gt_idx is not None and best_gt_idx not in matched_gt:
            matched_gt.add(best_gt_idx)
            matched_det.add(det_idx)
            matches.append({
                "detected_index": det_idx,
                "detected_time": det_time,
                "detected_class": det_class,
                "ground_truth_index": best_gt_idx,
                "gt_start": ground_truth_events[best_gt_idx].get("start_time_sec"),
                "gt_end": ground_truth_events[best_gt_idx].get("end_time_sec"),
            })

    tp = len(matched_gt)
    fn = num_gt - tp
    fp = num_det - len(matched_det)

    precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 3) if (precision + recall) > 0 else 0.0

    return {
        "has_ground_truth": True,
        "ground_truth_events_count": num_gt,
        "system_detected_events_count": num_det,
        "true_positive_events": tp,
        "missed_events": fn,
        "false_events": fp,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "matches": matches,
    }


def format_ground_truth_display(gt_results: Optional[Dict[str, Any]]) -> str:
    """Format ground-truth event comparison into standard terminal report."""
    if not gt_results or not gt_results.get("has_ground_truth"):
        return (
            "GROUND TRUTH COMPARISON\n"
            "-----------------------\n"
            "Ground Truth: NOT AVAILABLE (Accuracy/precision/recall not calculated. Telemetry only).\n"
            "Detection confidence is NOT detection accuracy."
        )

    lines = [
        "GROUND TRUTH EVENT EVALUATION",
        "-----------------------------",
        f"Ground Truth Events    : {gt_results['ground_truth_events_count']}",
        f"System Detected Events : {gt_results['system_detected_events_count']}",
        f"True Positive Events   : {gt_results['true_positive_events']}",
        f"Missed Events (FN)     : {gt_results['missed_events']}",
        f"False Events (FP)      : {gt_results['false_events']}",
        f"Event Precision        : {gt_results['event_precision']:.2f}",
        f"Event Recall           : {gt_results['event_recall']:.2f}",
        f"Event F1-Score         : {gt_results['event_f1']:.2f}",
        "",
        "[NOTE] Event-level temporal evaluation only; not object detector frame-level mAP.",
    ]
    return "\n".join(lines)
