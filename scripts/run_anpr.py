"""TRINETRA V0.4 — ANPR CLI entrypoint.

Usage examples:

    # Process a single image (standalone mode):
    python scripts/run_anpr.py --source path/to/vehicle.jpg

    # Save cropped plates and annotated visualization:
    python scripts/run_anpr.py --source path/to/image.jpg --save-crops --save-visualization

    # Specify output directory:
    python scripts/run_anpr.py --source path/to/image.jpg --output-dir outputs/anpr

    # Process all images in a directory:
    python scripts/run_anpr.py --source path/to/images/
"""

import argparse
import json
import os
import sys
import glob
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from trinetra.anpr.processor import ANPRProcessor
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.providers.ocr_provider import OCRProvider


def _create_detector(provider: str, model_path: str):
    """Instantiate a plate detector backend."""
    if provider == "ultralytics":
        from trinetra.anpr.plate_detector import UltralyticsPlateDetector
        return UltralyticsPlateDetector(model_path=model_path)
    else:
        raise ValueError(f"Unknown detector provider: {provider}")


class DummyPassthroughOCR(OCRProvider):
    """Passthrough OCR provider when OCR is disabled or not installed."""
    def read(self, image: np.ndarray):
        from trinetra.anpr.models import OCRResult
        return OCRResult(raw_text="", confidence=None)


def _create_ocr(provider: str):
    """Instantiate an OCR backend."""
    if provider == "easyocr":
        from trinetra.anpr.ocr import EasyOCRProvider
        return EasyOCRProvider()
    elif provider in ("none", "dummy"):
        return DummyPassthroughOCR()
    else:
        raise ValueError(f"Unknown OCR provider: {provider}")


def _collect_images(source: str):
    """Resolve source path to a list of image file paths."""
    if os.path.isfile(source):
        return [source]
    elif os.path.isdir(source):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(source, ext)))
            files.extend(glob.glob(os.path.join(source, ext.upper())))
        files = sorted(set(files))
        if not files:
            print(f"[TRINETRA-ANPR] No image files found in '{source}'.")
        return files
    else:
        print(f"[TRINETRA-ANPR] Error: source '{source}' does not exist.")
        return []


def main():
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.4 — ANPR (Automatic Number Plate Recognition)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Path to an image file or directory of images.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to an image file (alias for --source).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/anpr",
        help="Base output directory (default: outputs/anpr).",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Save cropped plate images.",
    )
    parser.add_argument(
        "--save-visualization",
        action="store_true",
        help="Save annotated images with plate bounding boxes and OCR text.",
    )
    parser.add_argument(
        "--detector-provider",
        default="ultralytics",
        choices=["ultralytics"],
        help="Plate detection backend (default: ultralytics).",
    )
    parser.add_argument(
        "--detector-model",
        default="models/anpr/plate_detector.pt",
        help="Path to plate detector model weights.",
    )
    parser.add_argument(
        "--ocr-provider",
        default="easyocr",
        choices=["easyocr", "none"],
        help="OCR backend (default: easyocr, set to 'none' to skip OCR).",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR recognition (plate detection only).",
    )
    args = parser.parse_args()

    # Resolve paths
    results_dir = os.path.join(args.output_dir, "results")
    crops_dir = os.path.join(args.output_dir, "crops")
    viz_dir = os.path.join(args.output_dir, "visualizations")
    os.makedirs(results_dir, exist_ok=True)

    source = args.image or args.source
    if not source:
        print("[TRINETRA-ANPR] Error: either --image or --source must be specified.")
        parser.print_usage()
        sys.exit(1)

    # Collect input images
    image_paths = _collect_images(source)
    if not image_paths:
        sys.exit(1)

    # Create processor
    print("[TRINETRA-ANPR] Initializing ANPR pipeline...")
    detector = _create_detector(args.detector_provider, args.detector_model)
    ocr_choice = "none" if args.no_ocr else args.ocr_provider
    ocr = _create_ocr(ocr_choice)
    processor = ANPRProcessor(
        detector=detector,
        ocr=ocr,
        normalizer=PlateTextNormalizer(),
        save_crops=args.save_crops,
        crop_output_dir=crops_dir,
    )

    all_results = []

    for img_path in image_paths:
        print(f"\n[TRINETRA-ANPR] Processing: {img_path}")
        image = cv2.imread(img_path)
        if image is None:
            print(f"  [WARN] Could not read image: {img_path}")
            continue

        source_id = Path(img_path).stem
        results = processor.process_image(image, source_id=source_id)

        if results:
            for r in results:
                ocr_str = f"{r.ocr_confidence:.2f}" if r.ocr_confidence is not None else "N/A"
                print(f"  [OK] Plate: {r.normalized_text or '[unrecognized]'} "
                      f"(det={r.plate_confidence:.2f}, "
                      f"ocr={ocr_str})")
            all_results.extend(results)

            # Save visualization
            if args.save_visualization:
                os.makedirs(viz_dir, exist_ok=True)
                viz_path = os.path.join(viz_dir, f"{source_id}_annotated.jpg")
                ANPRProcessor.visualize(image, results, output_path=viz_path)
                print(f"  -> Visualization saved: {viz_path}")
        else:
            print("  [--] No plates detected.")

    # Save consolidated results JSON
    if all_results:
        from trinetra.anpr.models import ANPRResult
        results_path = os.path.join(results_dir, "anpr_results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(ANPRResult.list_to_json(all_results))
        print(f"\n[TRINETRA-ANPR] Results saved to: {results_path}")

    # Summary
    print(f"\n{'='*50}")
    print("TRINETRA ANPR Summary")
    print(f"{'='*50}")
    print(f"Images processed:  {len(image_paths)}")
    print(f"Plates detected:   {len(all_results)}")
    if all_results:
        print(f"Results saved:     {results_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
