#!/usr/bin/env python3
"""TRINETRA V0.5.2 — Inspect DataCluster External ANPR Dataset.

Parses Pascal VOC/XML annotations from the DataCluster Indian Number Plate
sample and produces a comprehensive dataset inspection report.

This dataset is an EXTERNAL HOLD-OUT for generalization evaluation only.
It is NOT used for training, fine-tuning, or model selection.

Usage:
    python scripts/inspect_external_anpr_dataset.py
"""

import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ---------------------------------------------------------------------------
# VOC Parser
# ---------------------------------------------------------------------------

@dataclass
class VOCBBox:
    """A single Pascal VOC bounding box."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    class_name: str = "number_plate"
    truncated: int = 0
    occluded: int = 0
    difficult: int = 0
    rotation: float = 0.0
    plate_text: str = ""  # Ground-truth plate text if available


@dataclass
class VOCAnnotation:
    """Parsed Pascal VOC annotation file."""
    filename: str
    folder: str = ""
    width: int = 0
    height: int = 0
    depth: int = 0
    objects: List[VOCBBox] = field(default_factory=list)
    parse_errors: List[str] = field(default_factory=list)


def parse_voc_xml(xml_path: str) -> VOCAnnotation:
    """Parse a single Pascal VOC XML annotation file.

    Args:
        xml_path: Path to the XML file.

    Returns:
        VOCAnnotation with parsed data and any parse errors.
    """
    ann = VOCAnnotation(filename=os.path.basename(xml_path))

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        ann.parse_errors.append(f"XML parse error: {e}")
        return ann

    # Metadata
    folder_el = root.find("folder")
    ann.folder = folder_el.text if folder_el is not None and folder_el.text else ""

    fn_el = root.find("filename")
    if fn_el is not None and fn_el.text:
        ann.filename = fn_el.text

    # Image size
    size_el = root.find("size")
    if size_el is not None:
        w_el = size_el.find("width")
        h_el = size_el.find("height")
        d_el = size_el.find("depth")
        ann.width = int(float(w_el.text)) if w_el is not None and w_el.text else 0
        ann.height = int(float(h_el.text)) if h_el is not None and h_el.text else 0
        ann.depth = int(float(d_el.text)) if d_el is not None and d_el.text else 0

    # Objects
    for obj in root.findall("object"):
        name_el = obj.find("name")
        class_name = name_el.text.strip() if name_el is not None and name_el.text else "unknown"

        trunc_el = obj.find("truncated")
        truncated = int(trunc_el.text) if trunc_el is not None and trunc_el.text else 0

        occ_el = obj.find("occluded")
        occluded = int(occ_el.text) if occ_el is not None and occ_el.text else 0

        diff_el = obj.find("difficult")
        difficult = int(diff_el.text) if diff_el is not None and diff_el.text else 0

        bbox_el = obj.find("bndbox")
        if bbox_el is None:
            ann.parse_errors.append(f"Object '{class_name}' missing bndbox")
            continue

        try:
            xmin = float(bbox_el.find("xmin").text)
            ymin = float(bbox_el.find("ymin").text)
            xmax = float(bbox_el.find("xmax").text)
            ymax = float(bbox_el.find("ymax").text)
        except (AttributeError, ValueError, TypeError) as e:
            ann.parse_errors.append(f"Invalid bndbox for '{class_name}': {e}")
            continue

        # Parse attributes
        rotation = 0.0
        plate_text = ""
        attrs_el = obj.find("attributes")
        if attrs_el is not None:
            for attr in attrs_el.findall("attribute"):
                attr_name_el = attr.find("name")
                attr_val_el = attr.find("value")
                if attr_name_el is not None and attr_val_el is not None:
                    aname = attr_name_el.text.strip() if attr_name_el.text else ""
                    aval = attr_val_el.text.strip() if attr_val_el.text else ""
                    if aname == "rotation":
                        try:
                            rotation = float(aval)
                        except ValueError:
                            pass
                    elif aname == "number_plate_text":
                        plate_text = aval

        vbox = VOCBBox(
            xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
            class_name=class_name,
            truncated=truncated, occluded=occluded, difficult=difficult,
            rotation=rotation, plate_text=plate_text,
        )
        ann.objects.append(vbox)

    return ann


def validate_bbox(
    bbox: VOCBBox,
    img_width: int,
    img_height: int,
) -> Tuple[VOCBBox, List[str]]:
    """Validate and clamp a bounding box to image dimensions.

    Returns:
        Tuple of (corrected bbox, list of corrections applied).
    """
    corrections = []
    xmin, ymin, xmax, ymax = bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax

    # Check ordering
    if xmin >= xmax:
        corrections.append(f"xmin ({xmin}) >= xmax ({xmax}) — INVALID, skipping")
        return bbox, corrections
    if ymin >= ymax:
        corrections.append(f"ymin ({ymin}) >= ymax ({ymax}) — INVALID, skipping")
        return bbox, corrections

    # Clamp to image bounds
    if xmin < 0:
        corrections.append(f"xmin clamped: {xmin} -> 0")
        xmin = 0
    if ymin < 0:
        corrections.append(f"ymin clamped: {ymin} -> 0")
        ymin = 0
    if xmax > img_width:
        corrections.append(f"xmax clamped: {xmax} -> {img_width}")
        xmax = img_width
    if ymax > img_height:
        corrections.append(f"ymax clamped: {ymax} -> {img_height}")
        ymax = img_height

    corrected = VOCBBox(
        xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
        class_name=bbox.class_name,
        truncated=bbox.truncated, occluded=bbox.occluded,
        difficult=bbox.difficult, rotation=bbox.rotation,
        plate_text=bbox.plate_text,
    )
    return corrected, corrections


# ---------------------------------------------------------------------------
# Dataset inspection
# ---------------------------------------------------------------------------

def inspect_external_dataset(
    dataset_dir: str = "data/anpr/indian-number-plates-dataset-Sample",
    output_dir: str = "outputs/anpr/external_datacluster",
) -> Dict[str, Any]:
    """Inspect the DataCluster external ANPR dataset."""

    images_dir = os.path.join(dataset_dir, "images")
    annotations_dir = os.path.join(dataset_dir, "Annotations")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("TRINETRA V0.5.2 — EXTERNAL DATASET INSPECTION")
    print(f"Dataset: {dataset_dir}")
    print("=" * 80)

    # Collect files
    image_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]) if os.path.isdir(images_dir) else []

    xml_files = sorted([
        f for f in os.listdir(annotations_dir)
        if f.lower().endswith(".xml")
    ]) if os.path.isdir(annotations_dir) else []

    print(f"  Image files found:      {len(image_files)}")
    print(f"  Annotation files found: {len(xml_files)}")

    # Match images to annotations
    image_stems = {Path(f).stem: f for f in image_files}
    xml_stems = {Path(f).stem: f for f in xml_files}

    matched = sorted(set(image_stems.keys()) & set(xml_stems.keys()))
    images_no_ann = sorted(set(image_stems.keys()) - set(xml_stems.keys()))
    ann_no_image = sorted(set(xml_stems.keys()) - set(image_stems.keys()))

    print(f"  Matched pairs:          {len(matched)}")
    print(f"  Images without annotation: {len(images_no_ann)}")
    print(f"  Annotations without image: {len(ann_no_image)}")

    # Parse all annotations and validate
    annotations = {}
    all_classes = defaultdict(int)
    total_objects = 0
    images_with_text = 0
    all_plate_texts = []
    all_corrections = []
    all_parse_errors = []
    corrupted_images = []

    img_widths = []
    img_heights = []
    plate_widths = []
    plate_heights = []
    plate_areas = []
    plate_relative_widths = []
    plate_relative_heights = []
    plate_relative_areas = []

    for stem in matched:
        xml_path = os.path.join(annotations_dir, xml_stems[stem])
        img_path = os.path.join(images_dir, image_stems[stem])

        ann = parse_voc_xml(xml_path)
        if ann.parse_errors:
            all_parse_errors.extend([(stem, e) for e in ann.parse_errors])

        # Verify image readability and actual dimensions
        img = cv2.imread(img_path)
        if img is None:
            corrupted_images.append(stem)
            continue

        actual_h, actual_w = img.shape[:2]
        img_widths.append(actual_w)
        img_heights.append(actual_h)

        # Use actual image dimensions for validation (not XML-declared)
        has_text = False
        validated_objects = []
        for obj in ann.objects:
            all_classes[obj.class_name] += 1
            total_objects += 1

            corrected, corrs = validate_bbox(obj, actual_w, actual_h)
            if corrs:
                all_corrections.extend([(stem, c) for c in corrs])

            if obj.plate_text:
                has_text = True
                all_plate_texts.append(obj.plate_text)

            # Plate size statistics
            pw = corrected.xmax - corrected.xmin
            ph = corrected.ymax - corrected.ymin
            plate_widths.append(pw)
            plate_heights.append(ph)
            plate_areas.append(pw * ph)
            if actual_w > 0 and actual_h > 0:
                plate_relative_widths.append(pw / actual_w)
                plate_relative_heights.append(ph / actual_h)
                plate_relative_areas.append((pw * ph) / (actual_w * actual_h))

            validated_objects.append(corrected)

        if has_text:
            images_with_text += 1

        ann.objects = validated_objects
        annotations[stem] = ann

    def safe_stats(arr):
        if not arr:
            return {"min": 0, "max": 0, "mean": 0, "median": 0, "count": 0}
        return {
            "min": round(float(min(arr)), 2),
            "max": round(float(max(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "count": len(arr),
        }

    report = {
        "dataset": "DataCluster Indian Number Plate Sample",
        "purpose": "External hold-out for generalization evaluation only",
        "dataset_dir": dataset_dir,
        "file_counts": {
            "total_images": len(image_files),
            "total_annotations": len(xml_files),
            "matched_pairs": len(matched),
            "images_without_annotation": images_no_ann,
            "annotations_without_image": ann_no_image,
            "corrupted_images": corrupted_images,
        },
        "annotation_format": "Pascal VOC / XML",
        "class_names": dict(all_classes),
        "total_objects": total_objects,
        "images_with_plate_text": images_with_text,
        "sample_plate_texts": all_plate_texts[:15],
        "image_statistics": {
            "width": safe_stats(img_widths),
            "height": safe_stats(img_heights),
        },
        "plate_statistics": {
            "width_px": safe_stats(plate_widths),
            "height_px": safe_stats(plate_heights),
            "area_px": safe_stats(plate_areas),
            "relative_width": safe_stats(plate_relative_widths),
            "relative_height": safe_stats(plate_relative_heights),
            "relative_area": safe_stats(plate_relative_areas),
        },
        "validation": {
            "parse_errors": [{"image": s, "error": e} for s, e in all_parse_errors],
            "corrections": [{"image": s, "correction": c} for s, c in all_corrections],
            "total_parse_errors": len(all_parse_errors),
            "total_corrections": len(all_corrections),
        },
    }

    # Save JSON
    json_path = os.path.join(output_dir, "dataset_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save text
    txt_path = os.path.join(output_dir, "dataset_report.txt")
    lines = [
        "=" * 80,
        "TRINETRA V0.5.2 — EXTERNAL DATASET INSPECTION REPORT",
        "=" * 80,
        f"Dataset:               DataCluster Indian Number Plate Sample",
        f"Purpose:               External hold-out generalization evaluation",
        f"Path:                  {dataset_dir}",
        "",
        "─── FILE COUNTS ────────────────────────────────────────",
        f"  Images:              {len(image_files)}",
        f"  Annotations:         {len(xml_files)}",
        f"  Matched pairs:       {len(matched)}",
        f"  Corrupted images:    {len(corrupted_images)}",
        "",
        "─── ANNOTATION FORMAT ──────────────────────────────────",
        f"  Format:              Pascal VOC / XML",
        f"  Classes:             {dict(all_classes)}",
        f"  Total objects:       {total_objects}",
        f"  Images with text:    {images_with_text}",
        f"  Sample texts:        {all_plate_texts[:10]}",
        "",
        "─── IMAGE SIZE ─────────────────────────────────────────",
        f"  Width:               {safe_stats(img_widths)}",
        f"  Height:              {safe_stats(img_heights)}",
        "",
        "─── PLATE SIZE ─────────────────────────────────────────",
        f"  Width (px):          {safe_stats(plate_widths)}",
        f"  Height (px):         {safe_stats(plate_heights)}",
        f"  Relative width:      {safe_stats(plate_relative_widths)}",
        f"  Relative height:     {safe_stats(plate_relative_heights)}",
        "",
        "─── VALIDATION ─────────────────────────────────────────",
        f"  Parse errors:        {len(all_parse_errors)}",
        f"  Corrections:         {len(all_corrections)}",
        "=" * 80,
    ]
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n[V0.5.2] JSON report: {json_path}")
    print(f"[V0.5.2] Text report: {txt_path}")

    return report


if __name__ == "__main__":
    inspect_external_dataset()
