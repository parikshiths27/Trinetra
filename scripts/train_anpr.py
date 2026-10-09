"""TRINETRA V0.5 — Train YOLO11n License Plate Detector.

Trains a YOLO11n object detector on the IURS-NPDS license plate dataset.
Outputs:
- outputs/anpr/training/{name}/weights/best.pt
- outputs/anpr/training/{name}/weights/last.pt
- models/anpr/plate_detector.pt (exported on validation pass)
- outputs/anpr/training/training_summary.json
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict

import yaml

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def train_plate_detector(
    dataset_yaml: str = "data/anpr/iurs_yolo/dataset.yaml",
    base_model: str = "models/detection/yolo11n.pt",
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    project: str = "outputs/anpr/training",
    name: str = "yolo11n_plate_detector",
    patience: int = 5,
    workers: int = 4,
    seed: int = 42,
    resume: bool = False,
    export_path: str = "models/anpr/plate_detector.pt",
) -> Dict[str, Any]:
    """Train YOLO11n plate detector and export upon validation."""
    from ultralytics import YOLO
    import torch

    start_time = time.time()
    print("=" * 80)
    print("TRINETRA V0.5 -- PLATE DETECTOR TRAINING")
    print("=" * 80)
    print(f"Base Model:    {base_model}")
    print(f"Dataset YAML:  {dataset_yaml}")
    print(f"Epochs:        {epochs}")
    print(f"Image Size:    {imgsz}")
    print(f"Batch Size:    {batch}")
    print(f"Device:        {device}")
    print(f"Seed:          {seed}")
    print(f"Patience:      {patience}")
    print(f"Export Path:   {export_path}")
    print("=" * 80)

    # Check CUDA
    if str(device) in ["0", "cuda"] and not torch.cuda.is_available():
        print("[WARNING] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"Dataset YAML not found at: {dataset_yaml}")

    if not os.path.exists(base_model):
        print(f"[TRINETRA-ANPR] Model path '{base_model}' not found, falling back to 'yolo11n.pt'")
        base_model = "yolo11n.pt"

    # Ensure absolute path for project to avoid saving in user home runs directory
    abs_project = os.path.abspath(project)
    os.makedirs(abs_project, exist_ok=True)

    # Initialize model
    model = YOLO(base_model)

    # Train model
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=abs_project,
        name=name,
        patience=patience,
        workers=workers,
        seed=seed,
        resume=resume,
        exist_ok=True,
        verbose=True,
    )

    elapsed_time = time.time() - start_time
    run_dir = str(results.save_dir) if hasattr(results, "save_dir") else os.path.join(abs_project, name)
    best_weights = os.path.join(run_dir, "weights", "best.pt")
    last_weights = os.path.join(run_dir, "weights", "last.pt")

    print(f"[TRINETRA-ANPR] Training completed in {elapsed_time:.1f}s ({elapsed_time/60:.1f} minutes).")
    print(f"[TRINETRA-ANPR] Run dir:      {run_dir}")
    print(f"[TRINETRA-ANPR] Best weights: {best_weights}")
    print(f"[TRINETRA-ANPR] Last weights: {last_weights}")

    # Validation check
    val_passed = False
    val_map50 = 0.0
    val_map50_95 = 0.0

    if os.path.exists(best_weights):
        print("[TRINETRA-ANPR] Validating best model checkpoint...")
        val_model = YOLO(best_weights)
        val_metrics = val_model.val(data=dataset_yaml, split="val", imgsz=imgsz, device=device, verbose=False)

        val_map50 = float(val_metrics.box.map50)
        val_map50_95 = float(val_metrics.box.map)
        print(f"[TRINETRA-ANPR] Validation mAP50: {val_map50:.4f}, mAP50-95: {val_map50_95:.4f}")

        # Quality criterion: mAP50 must be reasonable (> 0.50)
        if val_map50 >= 0.50:
            val_passed = True
            os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
            shutil.copy2(best_weights, export_path)
            print(f"[TRINETRA-ANPR] Validation PASSED. Exported model to '{export_path}'")
        else:
            print(f"[WARNING] Validation mAP50 ({val_map50:.4f}) below quality threshold (0.50). Model NOT exported.")
    else:
        print(f"[ERROR] Best weights file not found at '{best_weights}' after training!")

    summary = {
        "status": "SUCCESS" if val_passed else "FAILED_VALIDATION",
        "base_model": base_model,
        "dataset": dataset_yaml,
        "epochs_requested": epochs,
        "batch_size": batch,
        "image_size": imgsz,
        "device": str(device),
        "elapsed_seconds": round(elapsed_time, 2),
        "run_dir": run_dir,
        "best_weights": best_weights,
        "last_weights": last_weights,
        "exported_model": export_path if val_passed else None,
        "validation_metrics": {
            "mAP50": round(val_map50, 4),
            "mAP50_95": round(val_map50_95, 4),
        },
    }

    summary_path = os.path.join(abs_project, "training_summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[TRINETRA-ANPR] Saved training summary to: {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11n plate detector on IURS-NPDS.")
    parser.add_argument("--config", default="configs/anpr_train.yaml", help="Path to config file.")
    parser.add_argument("--dataset", default=None, help="Dataset YAML path override.")
    parser.add_argument("--model", default=None, help="Base model path override.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=None, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Input image size.")
    parser.add_argument("--device", default=None, help="Device to train on (e.g. 0, cpu).")
    parser.add_argument("--project", default=None, help="Project directory.")
    parser.add_argument("--name", default=None, help="Run name.")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume training.")
    parser.add_argument("--export-path", default=None, help="Path to export best model.")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI arguments take precedence over config file
    dataset = args.dataset or cfg.get("dataset", "data/anpr/iurs_yolo/dataset.yaml")
    model = args.model or cfg.get("model", "models/detection/yolo11n.pt")
    epochs = args.epochs if args.epochs is not None else cfg.get("epochs", 15)
    batch = args.batch if args.batch is not None else cfg.get("batch", 16)
    imgsz = args.imgsz if args.imgsz is not None else cfg.get("imgsz", 640)
    device = args.device if args.device is not None else str(cfg.get("device", "0"))
    project = args.project or cfg.get("project", "outputs/anpr/training")
    name = args.name or cfg.get("name", "yolo11n_plate_detector")
    patience = args.patience if args.patience is not None else cfg.get("patience", 5)
    workers = args.workers if args.workers is not None else cfg.get("workers", 4)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    export_path = args.export_path or cfg.get("export_path", "models/anpr/plate_detector.pt")

    train_plate_detector(
        dataset_yaml=dataset,
        base_model=model,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=patience,
        workers=workers,
        seed=seed,
        resume=args.resume,
        export_path=export_path,
    )


if __name__ == "__main__":
    main()
