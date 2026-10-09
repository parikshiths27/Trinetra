#!/usr/bin/env python3
"""TRINETRA V0.5.2 — Prepare External DataCluster Dataset for Evaluation.

Converts Pascal VOC/XML annotations to YOLO format in a SEPARATE directory
(NOT in iurs_yolo). The converted data is used solely for external
generalization evaluation.

Usage:
    python scripts/prepare_external_anpr_eval.py
"""

import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.inspect_external_anpr_dataset import parse_voc_xml, validate_bbox


def voc_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float,
    img_width: int, img_height: int,
) -> Tuple[float, float, float, float]:
    """Convert VOC bbox to YOLO normalized (cx, cy, w, h)."""
    cx = ((xmin + xmax) / 2.0) / img_width
    cy = ((ymin + ymax) / 2.0) / img_height
    w = (xmax - xmin) / img_width
    h = (ymax - ymin) / img_height
    # Clamp to [0, 1]
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))
    return (cx, cy, w, h)


def prepare_external_eval(
    source_dir: str = "data/anpr/indian-number-plates-dataset-Sample",
    eval_dir: str = "data/anpr/external_datacluster_eval",
    output_dir: str = "outputs/anpr/external_datacluster",
) -> Dict[str, Any]:
    """Convert VOC annotations to YOLO format in a separate eval directory."""

    images_src = os.path.join(source_dir, "images")
    annotations_src = os.path.join(source_dir, "Annotations")

    images_dst = os.path.join(eval_dir, "images")
    labels_dst = os.path.join(eval_dir, "labels")
    os.makedirs(images_dst, exist_ok=True)
    os.makedirs(labels_dst, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("TRINETRA V0.5.2 -- EXTERNAL DATASET VOC -> YOLO CONVERSION")
    print("=" * 80)

    # Collect matched pairs
    img_files = sorted([f for f in os.listdir(images_src) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    xml_files = sorted([f for f in os.listdir(annotations_src) if f.lower().endswith(".xml")])

    img_stems = {Path(f).stem: f for f in img_files}
    xml_stems = {Path(f).stem: f for f in xml_files}
    matched = sorted(set(img_stems.keys()) & set(xml_stems.keys()))

    total_images = 0
    total_objects = 0
    total_corrections = 0
    total_skipped = 0
    all_corrections = []
    plate_texts_map = {}  # stem -> list of plate texts

    for stem in matched:
        xml_path = os.path.join(annotations_src, xml_stems[stem])
        img_src_path = os.path.join(images_src, img_stems[stem])

        # Read actual image dimensions
        img = cv2.imread(img_src_path)
        if img is None:
            print(f"  [SKIP] Cannot read: {img_src_path}")
            total_skipped += 1
            continue

        actual_h, actual_w = img.shape[:2]
        ann = parse_voc_xml(xml_path)

        # Copy image to eval directory
        img_dst_path = os.path.join(images_dst, img_stems[stem])
        if not os.path.exists(img_dst_path):
            shutil.copy2(img_src_path, img_dst_path)

        # Convert objects to YOLO format
        label_lines = []
        texts = []
        for obj in ann.objects:
            corrected, corrs = validate_bbox(obj, actual_w, actual_h)
            if corrs:
                all_corrections.extend(corrs)
                total_corrections += len(corrs)
                # Skip if invalid ordering
                if any("INVALID" in c for c in corrs):
                    continue

            cx, cy, w, h = voc_to_yolo(
                corrected.xmin, corrected.ymin,
                corrected.xmax, corrected.ymax,
                actual_w, actual_h,
            )
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            total_objects += 1

            if obj.plate_text:
                texts.append(obj.plate_text)

        if texts:
            plate_texts_map[stem] = texts

        # Write YOLO label file
        label_path = os.path.join(labels_dst, f"{stem}.txt")
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines) + "\n" if label_lines else "")

        total_images += 1

    # Create dataset.yaml
    yaml_content = f"""# TRINETRA V0.5.2 — External DataCluster Evaluation Dataset
# This dataset is for EVALUATION ONLY — NOT for training.
# Do NOT add to IURS training pipeline.

path: {os.path.abspath(eval_dir)}
test: images

nc: 1
names:
  0: number_plate
"""
    yaml_path = os.path.join(eval_dir, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    # Save plate texts for OCR evaluation
    texts_path = os.path.join(eval_dir, "plate_texts.json")
    with open(texts_path, "w", encoding="utf-8") as f:
        json.dump(plate_texts_map, f, indent=2)

    # Validation report
    validation_report = {
        "total_images_converted": total_images,
        "total_objects_converted": total_objects,
        "total_images_skipped": total_skipped,
        "total_corrections": total_corrections,
        "corrections": all_corrections[:50],
        "eval_directory": eval_dir,
        "images_with_plate_text": len(plate_texts_map),
        "plate_texts": plate_texts_map,
    }

    val_path = os.path.join(output_dir, "validation_report.json")
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    print(f"\n  Images converted:   {total_images}")
    print(f"  Objects converted:  {total_objects}")
    print(f"  Corrections:        {total_corrections}")
    print(f"  Skipped:            {total_skipped}")
    print(f"  Images with text:   {len(plate_texts_map)}")
    print(f"  Eval directory:     {eval_dir}")
    print(f"  Validation report:  {val_path}")
    print("=" * 80)

    return validation_report


if __name__ == "__main__":
    prepare_external_eval()
