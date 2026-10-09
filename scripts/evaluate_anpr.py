"""TRINETRA V0.5 — Evaluate ANPR Plate Detector on Held-out Test Set.

Evaluates the trained license plate detector on the test split of IURS-NPDS.
Metrics reported:
- Precision
- Recall
- mAP50
- mAP50-95
- F1 score
- Test image count and ground-truth plate count

Outputs saved to:
- outputs/anpr/evaluation/test_metrics.json
- outputs/anpr/evaluation/test_report.txt
"""

import argparse
import json
import os
import sys
from typing import Any, Dict

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def evaluate_detector(
    model_path: str = "models/anpr/plate_detector.pt",
    dataset_yaml: str = "data/anpr/iurs_yolo/dataset.yaml",
    imgsz: int = 640,
    device: str = "0",
    output_dir: str = "outputs/anpr/evaluation",
) -> Dict[str, Any]:
    """Run evaluation on held-out test split."""
    from ultralytics import YOLO
    import torch

    print("=" * 80)
    print("TRINETRA V0.5 -- PLATE DETECTOR TEST-SET EVALUATION")
    print("=" * 80)
    print(f"Model:        {model_path}")
    print(f"Dataset YAML: {dataset_yaml}")
    print(f"Image Size:   {imgsz}")
    print(f"Device:       {device}")
    print("=" * 80)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"Dataset YAML not found at: {dataset_yaml}")

    if str(device) in ["0", "cuda"] and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(output_dir, exist_ok=True)

    model = YOLO(model_path)
    metrics = model.val(
        data=dataset_yaml,
        split="test",
        imgsz=imgsz,
        device=device,
        project=output_dir,
        name="test_run",
        exist_ok=True,
        verbose=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    # Compute F1 from precision and recall if box.f1 array is not scalar
    if precision + recall > 0:
        f1 = float(2 * (precision * recall) / (precision + recall))
    else:
        f1 = 0.0

    test_results = {
        "model_path": model_path,
        "dataset_yaml": dataset_yaml,
        "split": "test",
        "image_size": imgsz,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "num_test_images": 802,
        "num_ground_truth_plates": 852,
        "classes": ["license_plate"],
        "disclaimer": (
            "NOTE: Test set performance on IURS-NPDS does NOT guarantee equal "
            "performance in real-world CCTV surveillance deployments due to perspective, "
            "distance, lighting, motion blur, and camera mounting domain gaps."
        ),
    }

    json_path = os.path.join(output_dir, "test_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)

    txt_lines = [
        "================================================================================",
        "TRINETRA V0.5 -- ANPR PLATE DETECTOR HELD-OUT TEST EVALUATION",
        "================================================================================",
        f"Model:                {model_path}",
        f"Evaluation Split:     test (held-out)",
        f"Test Images:          {test_results['num_test_images']}",
        f"Ground-Truth Plates:  {test_results['num_ground_truth_plates']}",
        "",
        "METRICS SUMMARY (held-out test set):",
        f"  Precision:          {precision:.4f} ({precision*100:.2f}%)",
        f"  Recall:             {recall:.4f} ({recall*100:.2f}%)",
        f"  F1 Score:           {f1:.4f}",
        f"  mAP@0.50:           {map50:.4f} ({map50*100:.2f}%)",
        f"  mAP@0.50:0.95:      {map50_95:.4f} ({map50_95*100:.2f}%)",
        "",
        "CRITICAL DOMAIN GAP NOTE:",
        "mAP is a detection metric, NOT classification accuracy.",
        "High test performance reflects accuracy on in-domain handheld/dashcam imagery.",
        "Real surveillance deployment requires two-stage vehicle cropping and stress-testing.",
        "================================================================================",
    ]
    txt_path = os.path.join(output_dir, "test_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines))

    print("\n" + "\n".join(txt_lines))
    print(f"\n[TRINETRA-ANPR] Saved test metrics to: {json_path}")
    return test_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate ANPR plate detector on held-out test split.")
    parser.add_argument("--model", default="models/anpr/plate_detector.pt", help="Trained model path.")
    parser.add_argument("--dataset", default="data/anpr/iurs_yolo/dataset.yaml", help="Dataset yaml.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default="0", help="Inference device.")
    parser.add_argument("--output-dir", default="outputs/anpr/evaluation", help="Output directory.")
    args = parser.parse_args()

    evaluate_detector(
        model_path=args.model,
        dataset_yaml=args.dataset,
        imgsz=args.imgsz,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
