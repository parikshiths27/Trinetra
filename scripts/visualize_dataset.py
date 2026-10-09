"""TRINETRA V0.5 — Visual dataset inspection utility.

Generates a representative contact sheet of dataset images with ground-truth
bounding boxes drawn, covering:
- Small plates
- Medium plates
- Large plates
- Multi-plate scenes
- Different lighting and viewpoints

Saves to: outputs/anpr/dataset_preview.jpg
"""

import argparse
import json
import os
import random
import sys
import zipfile
from typing import List, Tuple

import cv2
import numpy as np


def create_contact_sheet(
    dataset_path: str,
    output_path: str = "outputs/anpr/dataset_preview.jpg",
    seed: int = 42,
    grid_rows: int = 3,
    grid_cols: int = 4,
    cell_size: int = 320,
):
    """Generate and save a deterministic contact sheet."""
    random.seed(seed)
    np.random.seed(seed)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    # Read from zip
    with zipfile.ZipFile(dataset_path, "r") as z:
        # Load valid and test annotations for variety
        all_samples = []
        for split in ["valid", "test", "train"]:
            coco_file = f"{split}/_annotations.coco.json"
            if coco_file not in z.namelist():
                continue
            data = json.loads(z.read(coco_file).decode("utf-8"))
            img_map = {img["id"]: img for img in data["images"]}

            # Group annotations by image
            img_anns = {}
            for ann in data["annotations"]:
                img_id = ann["image_id"]
                img_anns.setdefault(img_id, []).append(ann)

            for img_id, anns in img_anns.items():
                img_info = img_map[img_id]
                total_area = sum(a["bbox"][2] * a["bbox"][3] for a in anns)
                all_samples.append({
                    "split": split,
                    "file_name": f"{split}/{img_info['file_name']}",
                    "width": img_info["width"],
                    "height": img_info["height"],
                    "annotations": anns,
                    "plate_count": len(anns),
                    "total_area": total_area,
                })

        # Categorize to select representative diversity:
        # 1. Multi-plate images (plate_count >= 2)
        multi_plates = [s for s in all_samples if s["plate_count"] >= 2]
        # 2. Small plates (area < 2500 px^2, approx < 0.6% of image)
        small_plates = [s for s in all_samples if s["plate_count"] == 1 and s["total_area"] < 3500]
        # 3. Large plates (area > 30000 px^2, approx > 7% of image)
        large_plates = [s for s in all_samples if s["plate_count"] == 1 and s["total_area"] > 30000]
        # 4. Medium / typical plates
        medium_plates = [s for s in all_samples if s["plate_count"] == 1 and 7000 <= s["total_area"] <= 20000]

        total_cells = grid_rows * grid_cols
        # Deterministically sample from each category
        selected = []
        # 3 small plates
        selected.extend(random.sample(small_plates, min(3, len(small_plates))))
        # 3 large plates
        selected.extend(random.sample(large_plates, min(3, len(large_plates))))
        # 3 multi-plate scenes
        selected.extend(random.sample(multi_plates, min(3, len(multi_plates))))
        # Remaining medium plates to fill grid
        remaining_needed = total_cells - len(selected)
        selected.extend(random.sample(medium_plates, min(remaining_needed, len(medium_plates))))

        # If still needed, fill from all_samples
        if len(selected) < total_cells:
            more = [s for s in all_samples if s not in selected]
            selected.extend(random.sample(more, total_cells - len(selected)))

        # Shuffle deterministically to mix them across the grid
        random.shuffle(selected)

        rendered_cells = []
        for item in selected[:total_cells]:
            # Read image from zip
            img_bytes = z.read(item["file_name"])
            img_np = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

            h, w = img.shape[:2]

            # Draw ground-truth boxes
            for ann in item["annotations"]:
                x, y, bw, bh = ann["bbox"]
                x1 = int(round(x))
                y1 = int(round(y))
                x2 = int(round(x + bw))
                y2 = int(round(y + bh))
                # Clamp to image boundaries
                x1, y1 = max(0, min(x1, w)), max(0, min(y1, h))
                x2, y2 = max(0, min(x2, w)), max(0, min(y2, h))

                # Green box
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Label
                label = f"{int(bw)}x{int(bh)}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                ty1 = max(0, y1 - 4)
                cv2.rectangle(img, (x1, ty1 - th - 2), (x1 + tw + 4, ty1), (0, 255, 0), -1)
                cv2.putText(img, label, (x1 + 2, ty1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

            # Add header overlay showing split and plate count
            header_text = f"{item['split']} | Plates: {item['plate_count']}"
            cv2.rectangle(img, (0, 0), (w, 24), (20, 20, 20), -1)
            cv2.putText(img, header_text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Resize cell to uniform size
            cell = cv2.resize(img, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
            rendered_cells.append(cell)

        # Assemble grid
        grid_rows_imgs = []
        for r in range(grid_rows):
            row_cells = rendered_cells[r * grid_cols:(r + 1) * grid_cols]
            row_concat = np.hstack(row_cells)
            grid_rows_imgs.append(row_concat)

        contact_sheet = np.vstack(grid_rows_imgs)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, contact_sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"[TRINETRA-ANPR] Contact sheet saved to: {output_path} ({contact_sheet.shape[1]}x{contact_sheet.shape[0]})")


def main():
    parser = argparse.ArgumentParser(description="Generate dataset visual preview contact sheet.")
    parser.add_argument(
        "--dataset-path",
        default=os.path.join("data", "anpr", "Indian Number Plate Dataset (IURS) - NPDS", "IURS Number Plate Dataset.zip"),
        help="Path to IURS dataset zip file.",
    )
    parser.add_argument(
        "--output-path",
        default=os.path.join("outputs", "anpr", "dataset_preview.jpg"),
        help="Path to save preview image.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible preview selection.",
    )
    args = parser.parse_args()

    create_contact_sheet(args.dataset_path, args.output_path, seed=args.seed)


if __name__ == "__main__":
    main()
