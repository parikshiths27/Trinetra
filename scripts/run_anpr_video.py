#!/usr/bin/env python3
"""TRINETRA V0.5.4 — Generic Video ANPR Diagnostic Pipeline.

Processes arbitrary surveillance video files (MP4, AVI, MOV, etc.) using:
1. Dynamic video metadata extraction (resolution, FPS, frames, duration).
2. Configurable frame sampling based on native FPS (--sample-fps, default: 2.0).
3. General object detection for vehicles (UVH-26 fine-grained and COCO classes).
4. Cropping of detected vehicle regions.
5. Application of the IURS-NPDS-trained YOLO11n plate detector to vehicle crops.
6. OCR on detected plate crops using EasyOCR with text normalization.
7. Telemetry collection and structured JSON diagnostic report generation.
8. Optional continuous annotated output video with HUD (--save-video).

IMPORTANT:
- The plate detector model (models/anpr/plate_detector.pt) was trained on static
  IMAGE data (IURS-NPDS), NOT on video data.
- Video processing is an inference-time wrapper around the image-based models.
- Does NOT claim unique vehicle counts (reports vehicle_detections).
- Reports diagnostic conversion quantities, NOT accuracy/precision/recall.

Usage:
    python scripts/run_anpr_video.py --source data/raw/virat_vehicle1.mp4
    python scripts/run_anpr_video.py --source path/to/video.mp4 --save-video --save-visualizations --save-crops
    python scripts/run_anpr_video.py --source path/to/video.mp4 --sample-fps 1.0 --no-ocr
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from trinetra.anpr.video_diagnostic import VideoANPRDiagnostic, extract_video_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.5.4 — Generic Video ANPR Diagnostic Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--live", action="store_true",
                        help="Use RTSP_URL with the live ANPR runner; see --live --help for live options.")

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the input video file (e.g., MP4, AVI, MOV).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Base output directory (default: outputs/anpr_video/<video_stem>).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Target frame sampling rate in frames per second.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of sampled frames to process (default: all).",
    )
    parser.add_argument(
        "--vehicle-conf",
        type=float,
        default=0.35,
        help="Confidence threshold for general vehicle detection.",
    )
    parser.add_argument(
        "--plate-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for license plate detection.",
    )
    parser.add_argument(
        "--save-visualizations",
        "--save-visualization",
        action="store_true",
        dest="save_visualizations",
        help="Save annotated frames showing vehicle & plate boxes and OCR text.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Save cropped vehicle and plate images to output directory.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Generate and save an annotated continuous MP4 video (annotated_video.mp4) with detections and HUD.",
    )
    parser.add_argument(
        "--ocr-provider",
        type=str,
        default="easyocr",
        choices=["easyocr", "none"],
        help="OCR engine to use ('easyocr' or 'none').",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR stage (alias for --ocr-provider none).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device: '0', 'cpu', 'cuda:0' (default: CUDA GPU 0 if available, else CPU).",
    )
    parser.add_argument(
        "--vehicle-model",
        type=str,
        default=None,
        help="Path to YOLO weights for vehicle detection (default: UVH-26 if present, else yolo11n).",
    )
    parser.add_argument(
        "--vehicle-classes",
        nargs="+",
        default=None,
        help="Optional list of vehicle classes to filter (default: all supported COCO + UVH-26 classes).",
    )
    parser.add_argument(
        "--plate-model",
        type=str,
        default="models/anpr/plate_detector.pt",
        help="Path to IURS-trained YOLO11n plate detector weights.",
    )

    return parser.parse_args()


def main() -> int:
    if "--live" in sys.argv[1:]:
        from scripts.run_live import main as live_main
        live_args = [arg for arg in sys.argv[1:] if arg != "--live"]
        return live_main(live_args + ["--mode", "anpr"])
    args = parse_args()
    from trinetra.ingestion import is_network_stream
    if is_network_stream(args.source):
        print("For live ANPR use --live and set RTSP_URL. Run --live --help for options.", file=sys.stderr)
        return 1

    # Verify input source file exists
    if not os.path.exists(args.source):
        print(f"[TRINETRA-ANPR-VIDEO] Error: Source video '{args.source}' does not exist.", file=sys.stderr)
        return 1

    # Extract dynamic metadata to verify OpenCV can open it
    meta = extract_video_metadata(args.source)
    if meta is None or meta.width == 0 or meta.height == 0:
        print(
            f"[TRINETRA-ANPR-VIDEO] Error: Could not decode video '{args.source}'. "
            f"Please ensure it is a valid video format supported by OpenCV (e.g. MP4, AVI, MOV).",
            file=sys.stderr,
        )
        return 1

    ocr_choice = "none" if args.no_ocr else args.ocr_provider

    try:
        diagnostic = VideoANPRDiagnostic(
            source=args.source,
            output_dir=args.output_dir,
            sample_fps=args.sample_fps,
            vehicle_conf=args.vehicle_conf,
            plate_conf=args.plate_conf,
            vehicle_classes=args.vehicle_classes,
            save_visualizations=args.save_visualizations,
            save_crops=args.save_crops,
            save_video=args.save_video,
            ocr_provider_name=ocr_choice,
            max_frames=args.max_frames,
            device=args.device,
            vehicle_model_path=args.vehicle_model,
            plate_model_path=args.plate_model,
        )

        print("=" * 60)
        print("TRINETRA V0.5.4 — Generic Video ANPR Diagnostic Pipeline")
        print("=" * 60)
        print(f"Device: {diagnostic.display_device}")
        if diagnostic.gpu_name:
            print(f"GPU: {diagnostic.gpu_name}")
        print(f"Source video:       {args.source}")
        print(f"Native resolution:  {meta.width}x{meta.height}")
        print(f"Native FPS:         {meta.fps:.2f}")
        print(f"Total frames:       {meta.total_frames} ({meta.duration_seconds:.1f}s)")
        print(f"Target sample FPS:  {args.sample_fps} fps")
        print(f"Save annotated vid: {args.save_video}")
        print(f"OCR provider:       {ocr_choice}")
        print(f"Vehicle model:      {diagnostic.vehicle_model_path}")
        print(f"Plate model:        {args.plate_model}")
        print("=" * 60)

        report = diagnostic.run()

    except Exception as exc:
        print(f"[TRINETRA-ANPR-VIDEO] Execution failed: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    # Print summary
    vid = report["video"]
    proc = report["processing"]
    veh = report["vehicle_detection"]
    plate = report["plate_detection"]
    ocr = report["ocr"]
    outcomes = report["pipeline_outcomes"]
    conv = report["conversion_rates"]
    p_size = report["plate_size_analysis"]

    print("\n" + "=" * 60)
    print("TRINETRA Video ANPR Diagnostic Summary")
    print("=" * 60)
    print(f"Video file:                {vid['filename']} ({vid['resolution'][0]}x{vid['resolution'][1]})")
    print(f"Frames sampled:            {proc['frames_sampled']} frames in {proc['processing_time_seconds']}s ({proc['processing_fps']} fps)")
    print(f"Total vehicle detections:  {veh['total_vehicle_detections']}")

    # Print fine-grained breakdown if present
    if "class_breakdown" in veh and veh["class_breakdown"]:
        print("  Detected vehicle classes:")
        for cls_name, count in sorted(veh["class_breakdown"].items()):
            print(f"    • {cls_name}: {count}")
    else:
        print(f"  - Cars:                  {veh['car_detections']}")
        print(f"  - Motorcycles:           {veh['motorcycle_detections']}")
        print(f"  - Buses:                 {veh['bus_detections']}")
        print(f"  - Trucks:                {veh['truck_detections']}")
        print(f"  - Bicycles:              {veh['bicycle_detections']}")

    print(f"Plate detections:          {plate['plate_detections']} (across {plate['vehicles_with_plate']} vehicles)")
    print(f"Vehicle -> Plate rate:     {conv['vehicle_to_plate_rate'] * 100:.1f}%")
    print(f"Non-empty OCR results:     {ocr['nonempty_ocr_results']} / {plate['plate_detections']}")
    print(f"Plate -> OCR non-empty:    {conv['plate_to_ocr_rate'] * 100:.1f}%")
    print(f"Mean OCR confidence:       {ocr['mean_ocr_confidence']:.4f}")
    print("\nPipeline Outcomes:")
    print(f"  1. vehicle_only:         {outcomes.get('vehicle_only', 0)}")
    print(f"  2. vehicle_plate:        {outcomes.get('vehicle_plate', 0)}")
    print(f"  3. vehicle_plate_ocr:    {outcomes.get('vehicle_plate_ocr', 0)}")
    if plate['plate_detections'] > 0:
        pw = p_size["plate_width_px"]
        pa = p_size["plate_area_px"]
        print(f"\nPlate Dimensions (px):")
        print(f"  Width:  min={pw['min']:.1f}, mean={pw['mean']:.1f}, median={pw['median']:.1f}, max={pw['max']:.1f}")
        print(f"  Area:   min={pa['min']:.1f}, mean={pa['mean']:.1f}, median={pa['median']:.1f}, max={pa['max']:.1f}")
    out_info = report.get("output", {})
    if out_info.get("video_saved"):
        print(f"Annotated video saved to:  {out_info.get('annotated_video')}")
    print(f"\nReport saved to:           {os.path.join(diagnostic.output_dir, 'report.json')}")
    print("=" * 60)
    print("NOTE: YOLO11n plate detector trained on IURS-NPDS image data and evaluated on video frames.")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
