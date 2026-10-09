"""TRINETRA V0.5 — Dataset preparation and COCO -> YOLO conversion.

Converts the IURS-NPDS COCO dataset from zip archive or directory into standard
YOLO detection layout:

data/anpr/iurs_yolo/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  dataset.yaml

Also performs rigorous data quality validation (Phase 5) and produces:
  outputs/anpr/validation_report.json
"""

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


def convert_and_extract(
    dataset_zip_path: str,
    output_dir: str = "data/anpr/iurs_yolo",
    validation_report_path: str = "outputs/anpr/validation_report.json",
) -> Dict[str, Any]:
    """Extract and convert dataset to YOLO format."""
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(validation_report_path)), exist_ok=True)

    split_mapping = {
        "train": "train",
        "valid": "val",
        "test": "test",
    }

    # Prepare directories
    for yolo_split in split_mapping.values():
        os.makedirs(os.path.join(output_dir, "images", yolo_split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", yolo_split), exist_ok=True)

    print(f"[TRINETRA-ANPR] Opening dataset zip: {dataset_zip_path}")
    if not os.path.exists(dataset_zip_path):
        raise FileNotFoundError(f"Dataset zip not found at: {dataset_zip_path}")

    conversion_stats = {
        "splits": {},
        "total_images_extracted": 0,
        "total_labels_written": 0,
        "total_boxes_converted": 0,
        "total_boxes_clamped": 0,
    }

    validation_issues = []
    total_valid_boxes = 0
    total_invalid_boxes = 0

    with zipfile.ZipFile(dataset_zip_path, "r") as z:
        for coco_split, yolo_split in split_mapping.items():
            split_start = time.time()
            coco_file = f"{coco_split}/_annotations.coco.json"
            if coco_file not in z.namelist():
                print(f"[WARNING] COCO file {coco_file} not in zip.")
                continue

            print(f"[TRINETRA-ANPR] Converting split '{coco_split}' -> '{yolo_split}'...")
            coco_data = json.loads(z.read(coco_file).decode("utf-8"))
            images = coco_data.get("images", [])
            annotations = coco_data.get("annotations", [])

            # Map image_id -> image metadata
            img_map = {img["id"]: img for img in images}

            # Group annotations by image_id
            ann_by_img = {}
            for ann in annotations:
                ann_by_img.setdefault(ann["image_id"], []).append(ann)

            split_extracted = 0
            split_clamped = 0
            split_boxes = 0

            target_img_dir = os.path.join(output_dir, "images", yolo_split)
            target_lbl_dir = os.path.join(output_dir, "labels", yolo_split)

            for i, img in enumerate(images):
                img_id = img["id"]
                file_name = img["file_name"]
                zip_img_path = f"{coco_split}/{file_name}"

                dest_img_path = os.path.join(target_img_dir, file_name)
                stem = Path(file_name).stem
                dest_lbl_path = os.path.join(target_lbl_dir, f"{stem}.txt")

                # Extract image file if not already present or needs extraction
                if not os.path.exists(dest_img_path):
                    with z.open(zip_img_path) as src_f, open(dest_img_path, "wb") as dst_f:
                        dst_f.write(src_f.read())
                split_extracted += 1

                # Convert annotations for this image
                iw = float(img.get("width", 640))
                ih = float(img.get("height", 640))

                yolo_lines = []
                img_anns = ann_by_img.get(img_id, [])

                for ann in img_anns:
                    bbox = ann.get("bbox", [])
                    if len(bbox) != 4:
                        total_invalid_boxes += 1
                        validation_issues.append({
                            "type": "invalid_bbox_length",
                            "file": file_name,
                            "bbox": bbox,
                        })
                        continue

                    x, y, w, h = bbox
                    if w <= 0 or h <= 0:
                        total_invalid_boxes += 1
                        validation_issues.append({
                            "type": "zero_or_negative_dim",
                            "file": file_name,
                            "bbox": bbox,
                        })
                        continue

                    # Sub-pixel boundary overhang check
                    clamped = False
                    x1 = max(0.0, float(x))
                    y1 = max(0.0, float(y))
                    x2 = min(iw, float(x + w))
                    y2 = min(ih, float(y + h))

                    if x1 != x or y1 != y or x2 != (x + w) or y2 != (y + h):
                        clamped = True
                        split_clamped += 1

                    bw = x2 - x1
                    bh = y2 - y1

                    if bw <= 0 or bh <= 0:
                        total_invalid_boxes += 1
                        validation_issues.append({
                            "type": "clamped_to_empty",
                            "file": file_name,
                            "bbox": bbox,
                        })
                        continue

                    # Normalized YOLO coordinates: class x_center y_center width height
                    xc = (x1 + bw / 2.0) / iw
                    yc = (y1 + bh / 2.0) / ih
                    nw = bw / iw
                    nh = bh / ih

                    # Quality bounds validation (Phase 5)
                    is_valid = True
                    if not (0.0 <= xc <= 1.0):
                        is_valid = False
                    if not (0.0 <= yc <= 1.0):
                        is_valid = False
                    if not (0.0 < nw <= 1.0):
                        is_valid = False
                    if not (0.0 < nh <= 1.0):
                        is_valid = False

                    if is_valid:
                        total_valid_boxes += 1
                        # Single class: license_plate -> 0
                        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                        split_boxes += 1
                    else:
                        total_invalid_boxes += 1
                        validation_issues.append({
                            "type": "out_of_range_normalized",
                            "file": file_name,
                            "normalized": [xc, yc, nw, nh],
                        })

                # Write YOLO label file (even if empty, for background samples)
                with open(dest_lbl_path, "w", encoding="utf-8") as lf:
                    if yolo_lines:
                        lf.write("\n".join(yolo_lines) + "\n")

                if (i + 1) % 2500 == 0 or (i + 1) == len(images):
                    print(f"  [{yolo_split}] Processed {i + 1}/{len(images)} images ({time.time() - split_start:.1f}s)...")

            conversion_stats["splits"][yolo_split] = {
                "source_coco_split": coco_split,
                "images": split_extracted,
                "boxes_converted": split_boxes,
                "boxes_subpixel_clamped": split_clamped,
            }
            conversion_stats["total_images_extracted"] += split_extracted
            conversion_stats["total_labels_written"] += split_extracted
            conversion_stats["total_boxes_converted"] += split_boxes
            conversion_stats["total_boxes_clamped"] += split_clamped

    # Generate dataset.yaml
    # Use relative paths from dataset root or absolute paths
    abs_output_dir = os.path.abspath(output_dir).replace("\\", "/")
    yaml_content = f"""# TRINETRA V0.5 — IURS-NPDS YOLO Dataset Config
path: {abs_output_dir}
train: images/train
val: images/val
test: images/test

# Classes
names:
  0: license_plate
"""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)
    print(f"[TRINETRA-ANPR] Created YOLO dataset.yaml at: {yaml_path}")

    # Phase 5: Verification of generated files
    print("[TRINETRA-ANPR] Running comprehensive Phase 5 quality checks...")
    file_integrity_errors = []
    for yolo_split in ["train", "val", "test"]:
        img_dir = os.path.join(output_dir, "images", yolo_split)
        lbl_dir = os.path.join(output_dir, "labels", yolo_split)
        img_files = sorted(os.listdir(img_dir))
        for img_name in img_files:
            img_path = os.path.join(img_dir, img_name)
            if os.path.getsize(img_path) == 0:
                file_integrity_errors.append(f"Empty image: {img_path}")

            lbl_name = f"{Path(img_name).stem}.txt"
            lbl_path = os.path.join(lbl_dir, lbl_name)
            if not os.path.exists(lbl_path):
                file_integrity_errors.append(f"Missing label: {lbl_path}")
            else:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line_idx, line in enumerate(f):
                        parts = line.strip().split()
                        if not parts:
                            continue
                        if len(parts) != 5:
                            file_integrity_errors.append(f"Malformed label in {lbl_path}:{line_idx+1}: {line.strip()}")
                        else:
                            cls_id = int(parts[0])
                            xc, yc, nw, nh = map(float, parts[1:])
                            if cls_id != 0:
                                file_integrity_errors.append(f"Unexpected class_id {cls_id} in {lbl_path}")
                            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
                                file_integrity_errors.append(f"Invalid coords in {lbl_path}: {parts}")

    validation_report = {
        "status": "PASSED" if (len(validation_issues) == 0 and len(file_integrity_errors) == 0) else "FAILED",
        "total_images": conversion_stats["total_images_extracted"],
        "total_labels": conversion_stats["total_labels_written"],
        "total_valid_boxes": total_valid_boxes,
        "total_invalid_boxes": total_invalid_boxes,
        "total_subpixel_clamped_boxes": conversion_stats["total_boxes_clamped"],
        "validation_issues_count": len(validation_issues),
        "validation_issues": validation_issues,
        "file_integrity_errors_count": len(file_integrity_errors),
        "file_integrity_errors": file_integrity_errors[:20],
        "splits": conversion_stats["splits"],
        "elapsed_seconds": round(time.time() - start_time, 2),
    }

    with open(validation_report_path, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    print(f"[TRINETRA-ANPR] Validation report saved to: {validation_report_path}")
    print(f"[TRINETRA-ANPR] Validation Status: {validation_report['status']}")
    print(f"[TRINETRA-ANPR] Total converted boxes: {total_valid_boxes}, Clamped: {conversion_stats['total_boxes_clamped']}, Invalid: {total_invalid_boxes}")
    return validation_report


def main():
    parser = argparse.ArgumentParser(description="Convert IURS-NPDS COCO dataset to YOLO detection format.")
    parser.add_argument(
        "--dataset-zip",
        default=os.path.join("data", "anpr", "Indian Number Plate Dataset (IURS) - NPDS", "IURS Number Plate Dataset.zip"),
        help="Path to IURS dataset zip file.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("data", "anpr", "iurs_yolo"),
        help="Target directory for YOLO formatted dataset.",
    )
    parser.add_argument(
        "--validation-report",
        default=os.path.join("outputs", "anpr", "validation_report.json"),
        help="Path for validation report output.",
    )
    args = parser.parse_args()

    convert_and_extract(
        dataset_zip_path=args.dataset_zip,
        output_dir=args.output_dir,
        validation_report_path=args.validation_report,
    )


if __name__ == "__main__":
    main()
