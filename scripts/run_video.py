#!/usr/bin/env python3
"""TRINETRA V0.3 — Computer Vision Pipeline CLI for Border Surveillance.

Usage:
  # MP4 file:
  python scripts/run_video.py --source data/raw/test.mp4

  # RTSP or HTTP camera stream:
  python scripts/run_video.py --source "rtsp://camera.example.invalid:554/stream1"
  python scripts/run_video.py --source "http://camera.example.invalid:8080/video"
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import uuid
from typing import List, Tuple
import yaml

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from trinetra.engine.pipeline import TrinetraPipeline
from trinetra.evaluation import (
    extract_video_metadata,
    format_metadata_display,
    format_telemetry_display,
    load_ground_truth_events,
    evaluate_events_ground_truth,
    format_ground_truth_display,
    generate_failure_report_template,
    run_threshold_experiment,
    format_threshold_table,
)
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.ingestion import (
    create_video_source,
    is_network_stream,
    is_webcam_specifier,
)
from trinetra.perception.detector import YOLODetector
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.zones.virtual_fence import PolygonVirtualFence
from trinetra.zones.configuration import add_monitoring_args, monitoring_mode, resolve_polygon
from trinetra.engine.security import add_security_args, validate_security_args, build_security, SecurityEventFiles


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "trinetra", "config.yaml")


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def parse_zone_arg(zone_str: str) -> List[Tuple[float, float]]:
    """Parse polygon coordinates from JSON string or file path."""
    if os.path.isfile(zone_str):
        with open(zone_str, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(zone_str)

    if not isinstance(data, list) or len(data) < 3:
        raise ValueError("Polygon zone must be a list of at least 3 [x, y] coordinates.")
    return [(float(p[0]), float(p[1])) for p in data]


def main():
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.1 — Intelligent Video Analytics for Border Surveillance",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        "-s",
        type=str,
        required=True,
        help="Input video file path (.mp4, .avi, etc.) or network stream URL (rtsp://, http://).",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Path to YOLO model weights (default from config: models/detection/yolo11n.pt).",
    )
    parser.add_argument(
        "--confidence",
        "-c",
        type=float,
        default=None,
        help="Detection confidence threshold (default: 0.35).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for annotated video (applicable for file sources; default: outputs/result.mp4).",
    )
    parser.add_argument(
        "--events-output",
        type=str,
        default=None,
        help="Output path for JSON intrusion event log (default: outputs/events.json).",
    )
    parser.add_argument(
        "--zone",
        type=str,
        default=None,
        help="Legacy JSON string/file of original-frame pixel vertices; requires --camera-fixed. Prefer --zone-config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: 'auto', 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--debounce",
        type=float,
        default=None,
        help="Temporal confirmation window in seconds (default: 1.2s).",
    )
    parser.add_argument(
        "--display",
        dest="display",
        action="store_true",
        default=None,
        help="Enable live GUI display window.",
    )
    parser.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="Disable live GUI display window (recommended for headless or background execution).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before exiting.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        default=False,
        help="Enable evaluation mode (generates metadata.json, summary.json, failure_notes.md in outputs/evaluations/<video>/).",
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default="outputs/evaluations",
        help="Root directory for evaluation outputs (default: outputs/evaluations).",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Path to ground truth event annotations JSON file.",
    )
    parser.add_argument(
        "--compare-thresholds",
        action="store_true",
        default=False,
        help="Run controlled confidence threshold comparison experiment (0.25, 0.35, 0.45, 0.50).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help=(
            "YOLO inference image size in pixels (default: 640). "
            "Higher values (960, 1280) may improve small/distant-object detection "
            "but increase computational cost (lower FPS). "
            "Examples: --imgsz 640  --imgsz 960  --imgsz 1280"
        ),
    )
    parser.add_argument(
        "--track-buffer",
        type=int,
        default=None,
        help=(
            "ByteTrack lost_track_buffer: number of frames a lost track remains "
            "alive before removal (default: 30). "
            "At ~24 FPS: 30≈1.25s, 60≈2.5s, 90≈3.75s. "
            "Larger values allow temporarily missed detections to recover their "
            "original track ID but do NOT guarantee correct identity association."
        ),
    )

    add_monitoring_args(parser)
    add_security_args(parser)
    parser.add_argument("--no-video", action="store_true", help="Disable annotated video recording")
    parser.add_argument("--module-output", help="New directory for optional face/risk reports")
    args = parser.parse_args()
    validate_security_args(args, parser)
    try:
        args.monitoring_mode = monitoring_mode(args)
    except ValueError as exc:
        parser.error(str(exc))

    # Reject webcam early with clear message
    if is_webcam_specifier(args.source):
        sys.stderr.write(
            f"\n[ERROR] Source '{args.source}' is a webcam/camera index.\n"
            "Webcam and laptop-camera inputs are intentionally not supported in TRINETRA V0.1.\n"
            "Please provide a recorded video file (.mp4) or a network stream (rtsp://, http://).\n\n"
        )
        sys.exit(1)

    # Load configuration defaults
    config = load_config(args.config)
    model_cfg = config.get("model", {})
    tracker_cfg = config.get("tracker", {})
    event_cfg = config.get("event", {})
    output_cfg = config.get("output", {})

    model_path = args.model or model_cfg.get("path", "models/detection/yolo11n.pt")
    confidence = args.confidence if args.confidence is not None else float(model_cfg.get("confidence", 0.35))
    device = args.device or model_cfg.get("device", "auto")
    target_classes = model_cfg.get("target_classes", None)
    imgsz = args.imgsz if args.imgsz is not None else int(model_cfg.get("imgsz", 640))

    track_buffer = args.track_buffer if args.track_buffer is not None else int(tracker_cfg.get("lost_track_buffer", 30))

    debounce_sec = args.debounce if args.debounce is not None else float(event_cfg.get("debounce_seconds", 1.2))
    stale_timeout = int(event_cfg.get("stale_track_timeout", 30))
    traj_len = int(event_cfg.get("trajectory_history_len", 15))

    events_out_path = args.events_output or output_cfg.get("events_path", "outputs/events.json")

    is_stream = is_network_stream(args.source)
    source_type_label = "RTSP/HTTP Stream" if is_stream else "Recorded File"

    # Reject non-existent video file early with a clear message
    if not is_stream and not os.path.isfile(args.source):
        sys.stderr.write(
            f"\n[ERROR] Video file not found: '{args.source}'.\n"
            "Please ensure surveillance video is placed in data/raw/ or verify the path.\n\n"
        )
        sys.exit(1)

    # Evaluation mode directory setup
    is_eval_mode = args.eval or args.compare_thresholds
    eval_dir = None
    video_stem = None
    video_metadata = None

    if is_eval_mode and not is_stream:
        video_stem = os.path.splitext(os.path.basename(args.source))[0]
        eval_dir = os.path.join(args.eval_dir, video_stem)
        os.makedirs(eval_dir, exist_ok=True)

        try:
            video_metadata = extract_video_metadata(args.source)
            metadata_path = os.path.join(eval_dir, "metadata.json")
            metadata_export = {
                "video": video_metadata["video"],
                "width": video_metadata["width"],
                "height": video_metadata["height"],
                "source_fps": video_metadata["source_fps"],
                "frame_count": video_metadata["frame_count"],
                "duration_seconds": video_metadata["duration_seconds"],
            }
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata_export, f, indent=2)
        except Exception as e:
            print(f"[TRINETRA] Note: Could not extract video metadata: {e}")

    # Output paths
    if is_eval_mode and eval_dir and not is_stream:
        output_video_path = args.output if args.output is not None else os.path.join(eval_dir, "result.mp4")
        events_out_path = args.events_output if args.events_output is not None else os.path.join(eval_dir, "events.json")
    else:
        # Default behavior: file mode outputs to outputs/result.mp4, streams disabled unless specified
        if is_stream:
            output_video_path = args.output
        else:
            output_video_path = args.output or output_cfg.get("video_path", "outputs/result.mp4")
        events_out_path = args.events_output or output_cfg.get("events_path", "outputs/events.json")

    # Default display behavior: True for RTSP (unless --no-display), False for MP4 (unless --display)
    if args.no_video:
        output_video_path = None
    if args.display is None:
        display_window = is_stream
    else:
        display_window = args.display

    print("=" * 60)
    print("TRINETRA V0.3 — Small-Object & Tracking Optimization Pipeline")
    print("=" * 60)
    print(f"Source Type      : {source_type_label}")
    print(f"Source Target    : {'[network source hidden]' if is_stream else args.source}")
    print(f"Evaluation Mode  : {'ENABLED' if is_eval_mode else 'DISABLED'}")
    if eval_dir:
        print(f"Evaluation Dir   : {eval_dir}")
    print(f"Detection Model  : {model_path} (Device: {device})")
    print(f"Inference Img Size: {imgsz}px")
    print(f"Confidence Level : {confidence}")
    print(f"Track Buffer     : {track_buffer} frames")
    print(f"Debounce Window  : {debounce_sec}s")
    print(f"Display Window   : {display_window}")
    if output_video_path:
        print(f"Output Video     : {output_video_path}")
    print(f"Events Log       : {events_out_path}")
    print("=" * 60)

    # 1. Initialize Ingestion
    try:
        source = create_video_source(args.source)
    except Exception as e:
        detail = "Check network, credentials and decoder support." if is_stream else str(e)
        sys.stderr.write(f"\n[ERROR] Failed to initialize video source: {detail}\n\n")
        sys.exit(1)

    fps = source.get_fps()
    width = source.get_width()
    height = source.get_height()
    total_frames = source.get_total_frames()

    print(f"[TRINETRA] Ingestion opened: {width}x{height} @ {fps:.1f} FPS "
          f"({total_frames if total_frames > 0 else 'Stream'} frames)")

    # 2. Initialize Virtual Fence
    try:
        poly_points = resolve_polygon(args, (width, height))
    except (ValueError, OSError) as exc:
        source.release()
        parser.error(str(exc))
    virtual_fence = (PolygonVirtualFence(polygon=poly_points, name="Surveillance Restricted Zone")
                     if poly_points is not None else None)
    print(f"[TRINETRA] Monitoring mode: {args.monitoring_mode}")
    if virtual_fence:
        print("[TRINETRA] Fixed view required. Stop and reselect after camera movement or scene changes.")

    # 3. Initialize Perception & Event Logging
    detector = YOLODetector(
        model_path=model_path,
        confidence_threshold=confidence,
        target_classes=target_classes,
        device=device,
        imgsz=imgsz,
    )

    tracker = ByteTrackTracker(
        track_activation_threshold=float(tracker_cfg.get("track_activation_threshold", 0.25)),
        lost_track_buffer=track_buffer,
        minimum_matching_threshold=float(tracker_cfg.get("minimum_matching_threshold", 0.8)),
        frame_rate=int(fps),
    )

    event_logger = IntrusionEventLogger(
        fps=fps,
        debounce_seconds=debounce_sec,
        stale_track_timeout=stale_timeout,
        trajectory_history_len=traj_len,
        is_live_stream=is_stream,
    )

    frames_required = event_logger.frames_required
    print(f"[TRINETRA] Zone vertices: {len(poly_points) if poly_points else 0}.")
    print(f"[TRINETRA] Temporal debounce: {debounce_sec}s -> {frames_required} frame(s) at {fps:.1f} FPS.")

    # 4. Initialize Pipeline Engine
    module_events = security = None
    if args.faces or args.risk:
        module_directory = args.module_output or str(Path("outputs/security") / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]))
        module_events = SecurityEventFiles(module_directory)
        module_config = dict(vars(args), time_base="monotonic_decode" if is_stream else "video_seconds")
        security = build_security(module_config, module_events.write)
        print(f"[TRINETRA] Optional module reports: {module_directory}")
    pipeline = TrinetraPipeline(
        video_source=source,
        detector=detector,
        tracker=tracker,
        zone=virtual_fence,
        event_logger=event_logger,
        output_video_path=output_video_path,
        display_window=display_window,
        security=security,
    )

    print("[TRINETRA] Starting pipeline execution...\n")
    try:
        stats = pipeline.run(max_frames=args.max_frames)
    finally:
        if module_events:
            module_events.close(security.summary() if security else {})

    # 5. Save events log
    event_logger.save_events(events_out_path)

    # 6. Evaluation processing (summary.json, ground-truth, failure report, threshold experiments)
    gt_results = None
    if is_eval_mode and eval_dir:
        summary_path = os.path.join(eval_dir, "summary.json")
        summary_data = {
            "security": stats["security"],
            "monitoring_mode": stats["monitoring_mode"],
            "frames_processed": stats["frames_processed"],
            "processing_time_seconds": stats["processing_time_sec"],
            "average_processing_fps": stats["average_fps"],
            "intrusion_events": stats["intrusion_events"],
            "unique_tracks": stats.get("unique_tracks", 0),
            "max_simultaneous_tracks": stats.get("max_simultaneous_tracks", 0),
            "total_detections": stats.get("total_detections", 0),
            "detections_by_class": stats.get("detections_by_class", {}),
            "track_lifetime_distribution": stats.get("track_lifetime_distribution", {}),
            "experiment_config": {
                "imgsz": imgsz,
                "track_buffer": track_buffer,
                "confidence": confidence,
                "model": model_path,
            },
        }

        # Check for ground-truth event file
        gt_file = args.ground_truth
        if not gt_file and video_stem:
            candidate_gt = os.path.join("data", "annotations", f"{video_stem}_events.json")
            if os.path.isfile(candidate_gt):
                gt_file = candidate_gt

        if gt_file and os.path.isfile(gt_file):
            gt_events = load_ground_truth_events(gt_file)
            if gt_events is not None:
                gt_results = evaluate_events_ground_truth(event_logger.events, gt_events)
                summary_data["ground_truth_comparison"] = gt_results

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2)

        # Failure report template
        failure_notes_path = os.path.join(eval_dir, "failure_notes.md")
        generate_failure_report_template(
            video_name=os.path.basename(args.source),
            output_path=failure_notes_path,
            fps=stats["average_fps"],
        )

        # Threshold experiment sweep
        if args.compare_thresholds:
            print("\n[TRINETRA] Running controlled confidence threshold experiment [0.25, 0.35, 0.45, 0.50]...")
            thresh_results = run_threshold_experiment(
                source_path=args.source,
                polygon_points=poly_points,
                model_path=model_path,
                debounce_sec=debounce_sec,
                device=device,
                max_frames=args.max_frames,
            )
            thresh_table = format_threshold_table(thresh_results)
            print("\n" + thresh_table)
            thresh_file = os.path.join(eval_dir, "threshold_comparison.md")
            with open(thresh_file, "w", encoding="utf-8") as f:
                f.write(thresh_table + "\n")

    # 7. Print System Telemetry, Metadata & Performance
    print("\n" + "=" * 60)
    if video_metadata:
        print(format_metadata_display(video_metadata, stats))
    else:
        print("TRINETRA PERFORMANCE")
        print("--------------------")
        print(f"Frames processed: {stats['frames_processed']}")
        print(f"Processing time: {stats['processing_time_sec']} sec")
        print(f"Average processing FPS: {stats['average_fps']}")
        print(f"Intrusion events: {stats['intrusion_events']}")

    print("\n" + format_telemetry_display(stats))
    print("\n" + format_ground_truth_display(gt_results))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
