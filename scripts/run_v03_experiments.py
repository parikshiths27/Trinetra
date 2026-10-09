#!/usr/bin/env python3
"""TRINETRA V0.3 — Controlled Experiment Runner.

Runs the five defined V0.3 experiments sequentially:

    Baseline   : imgsz=640,  track_buffer=30,  conf=0.35
    Buffer60   : imgsz=640,  track_buffer=60,  conf=0.35
    Buffer90   : imgsz=640,  track_buffer=90,  conf=0.35
    Img960     : imgsz=960,  track_buffer=30,  conf=0.35
    Img1280    : imgsz=1280, track_buffer=30,  conf=0.35

Each experiment writes its outputs to:
    outputs/evaluations/virat_test/v03/<experiment_name>/

A comparison table is generated at:
    outputs/evaluations/virat_test/v03/comparison.md

Usage:
    python scripts/run_v03_experiments.py \\
        --source data/raw/virat_test.mp4 \\
        --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \\
        --debounce 0.8 \\
        [--max-frames N] \\
        [--device cpu|cuda]
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from trinetra.engine.pipeline import TrinetraPipeline
from trinetra.evaluation import (
    extract_video_metadata,
    load_ground_truth_events,
    evaluate_events_ground_truth,
    generate_failure_report_template,
)
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.ingestion import create_video_source
from trinetra.perception.detector import YOLODetector
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.zones.virtual_fence import PolygonVirtualFence


# ---------------------------------------------------------------------------
# Experiment definitions (V0.3)
# ---------------------------------------------------------------------------
V03_EXPERIMENTS = [
    {
        "name": "baseline_640_buffer30",
        "label": "Baseline",
        "imgsz": 640,
        "track_buffer": 30,
        "conf": 0.35,
    },
    {
        "name": "imgsz640_buffer60",
        "label": "Buffer60",
        "imgsz": 640,
        "track_buffer": 60,
        "conf": 0.35,
    },
    {
        "name": "imgsz640_buffer90",
        "label": "Buffer90",
        "imgsz": 640,
        "track_buffer": 90,
        "conf": 0.35,
    },
    {
        "name": "imgsz960_buffer30",
        "label": "Img960",
        "imgsz": 960,
        "track_buffer": 30,
        "conf": 0.35,
    },
    {
        "name": "imgsz1280_buffer30",
        "label": "Img1280",
        "imgsz": 1280,
        "track_buffer": 30,
        "conf": 0.35,
    },
]


def parse_zone_arg(zone_str: str) -> List[Tuple[float, float]]:
    """Parse polygon coordinates from JSON string or file path."""
    if os.path.isfile(zone_str):
        with open(zone_str, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(zone_str)
    if not isinstance(data, list) or len(data) < 3:
        raise ValueError("Zone must be a list of at least 3 [x, y] coordinates.")
    return [(float(p[0]), float(p[1])) for p in data]


def run_single_experiment(
    exp: Dict[str, Any],
    source_path: str,
    poly_points: List[Tuple[float, float]],
    model_path: str,
    device: str,
    debounce_sec: float,
    max_frames: Optional[int],
    out_dir: str,
    gt_file: Optional[str],
    save_video: bool,
) -> Dict[str, Any]:
    """Execute one experiment pass and persist all outputs."""
    os.makedirs(out_dir, exist_ok=True)

    name = exp["name"]
    imgsz = exp["imgsz"]
    track_buffer = exp["track_buffer"]
    conf = exp["conf"]

    print(f"\n{'='*60}")
    print(f"[V0.3] Experiment: {name}")
    print(f"  imgsz={imgsz}  track_buffer={track_buffer}  conf={conf}")
    print(f"  Output dir: {out_dir}")
    print(f"{'='*60}")

    # Persist experiment metadata before run (useful even if run crashes)
    meta = {
        "experiment": name,
        "label": exp["label"],
        "config": {
            "imgsz": imgsz,
            "track_buffer": track_buffer,
            "conf": conf,
            "model_path": model_path,
            "device": device,
            "debounce_sec": debounce_sec,
        },
        "track_buffer_note": (
            f"lost_track_buffer={track_buffer} frames. "
            f"At ~24 FPS this is approximately {track_buffer/24:.2f} seconds. "
            "A larger buffer allows temporarily missed detections to recover their "
            "original track ID but does NOT guarantee correct identity association."
        ),
        "imgsz_note": (
            f"imgsz={imgsz}px. Higher values preserve more spatial detail for "
            "small/distant objects but increase computational cost (lower FPS)."
        ),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # --- Build pipeline components ---
    source = create_video_source(source_path)
    fps = source.get_fps()

    output_video_path = os.path.join(out_dir, "result.mp4") if save_video else None

    detector = YOLODetector(
        model_path=model_path,
        confidence_threshold=conf,
        device=device,
        imgsz=imgsz,
    )
    tracker = ByteTrackTracker(
        track_activation_threshold=0.25,
        lost_track_buffer=track_buffer,
        minimum_matching_threshold=0.8,
        frame_rate=int(fps),
    )
    zone = PolygonVirtualFence(polygon=poly_points, name="Surveillance Restricted Zone")
    event_logger = IntrusionEventLogger(
        fps=fps,
        debounce_seconds=debounce_sec,
        is_live_stream=False,
    )

    pipeline = TrinetraPipeline(
        video_source=source,
        detector=detector,
        tracker=tracker,
        zone=zone,
        event_logger=event_logger,
        output_video_path=output_video_path,
        display_window=False,
    )

    # --- Run ---
    t_start = time.perf_counter()
    stats = pipeline.run(max_frames=max_frames)
    t_elapsed = time.perf_counter() - t_start

    print(f"  Done: {stats['frames_processed']} frames in {t_elapsed:.1f}s "
          f"| avg FPS={stats['average_fps']:.1f} | intrusions={stats['intrusion_events']}")

    # --- Save events ---
    events_path = os.path.join(out_dir, "events.json")
    event_logger.save_events(events_path)

    # --- Ground truth evaluation ---
    gt_results = None
    if gt_file and os.path.isfile(gt_file):
        gt_events = load_ground_truth_events(gt_file)
        if gt_events is not None:
            gt_results = evaluate_events_ground_truth(event_logger.events, gt_events)
            print(f"  GT eval: TP={gt_results.get('true_positive_events',0)}, "
                  f"FP={gt_results.get('false_events',0)}, "
                  f"FN={gt_results.get('missed_events',0)}, "
                  f"F1={gt_results.get('event_f1', 'N/A')}")

    # --- Build summary ---
    lifetime_dist = stats.get("track_lifetime_distribution", {})
    summary = {
        "experiment": name,
        "label": exp["label"],
        "config": meta["config"],
        "results": {
            "frames_processed": stats["frames_processed"],
            "processing_time_seconds": stats["processing_time_sec"],
            "average_fps": stats["average_fps"],
            "total_detections": stats.get("total_detections", 0),
            "detections_by_class": stats.get("detections_by_class", {}),
            "unique_tracks": stats.get("unique_tracks", 0),
            "max_simultaneous_tracks": stats.get("max_simultaneous_tracks", 0),
            "intrusion_events": stats["intrusion_events"],
            "track_lifetime_distribution": lifetime_dist,
        },
        "ground_truth_evaluation": gt_results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- Failure notes template ---
    generate_failure_report_template(
        video_name=os.path.basename(source_path),
        output_path=os.path.join(out_dir, "failure_notes.md"),
        fps=stats["average_fps"],
    )

    return summary


def format_comparison_table(summaries: List[Dict[str, Any]]) -> str:
    """Build a Markdown comparison table from all experiment summaries."""
    header = (
        "| Experiment | imgsz | buffer | conf | Person Dets | "
        "Unique Tracks | Short Tracks | Intrusions | FPS | TP | FP | FN | F1 |\n"
        "|------------|-------|--------|------|-------------|"
        "--------------|--------------|------------|-----|----|----|----|----|"
    )
    rows = [header]

    for s in summaries:
        cfg = s["config"]
        res = s["results"]
        gt = s.get("ground_truth_evaluation") or {}

        person_dets = res.get("detections_by_class", {}).get("person", "—")
        unique_tracks = res.get("unique_tracks", "—")
        lifetime = res.get("track_lifetime_distribution", {})
        short_tracks = lifetime.get("short_tracks", "—")
        intrusions = res.get("intrusion_events", "—")
        fps = res.get("average_fps", "—")

        if gt.get("has_ground_truth"):
            tp = gt.get("true_positive_events", "—")
            fp = gt.get("false_events", "—")
            fn = gt.get("missed_events", "—")
            f1 = gt.get("event_f1", "—")
        else:
            tp = fp = fn = f1 = "N/A"

        rows.append(
            f"| {s['label']} | {cfg['imgsz']} | {cfg['track_buffer']} | {cfg['conf']} | "
            f"{person_dets} | {unique_tracks} | {short_tracks} | {intrusions} | "
            f"{fps} | {tp} | {fp} | {fn} | {f1} |"
        )

    notes = [
        "",
        "### Notes",
        "- **Person Dets**: Total person-class detections summed across all frames.",
        "- **Unique Tracks**: Total unique ByteTrack IDs assigned during the run.",
        f"- **Short Tracks**: Tracks lasting fewer than {TelemetryCollector_short_threshold} frames "
        "(qualitative fragmentation indicator — NOT a formal metric).",
        "- **TP/FP/FN/F1**: Event-level ground-truth comparison metrics.",
        "  These are EVENT-LEVEL metrics, NOT YOLO detection accuracy.",
        "- A larger track buffer does NOT automatically improve accuracy; measure the effect.",
        "- A larger imgsz may improve small-object detection but reduces FPS.",
        "- Do NOT conclude any setting is 'best' based only on this 19-second VIRAT clip.",
        "  The purpose is to identify promising configurations for a larger evaluation set.",
    ]
    return "\n".join(rows + notes)


TelemetryCollector_short_threshold = 10  # keep in sync with TelemetryCollector default


def main():
    parser = argparse.ArgumentParser(
        description="TRINETRA V0.3 — Run all five controlled experiments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", "-s", type=str, required=True,
                        help="Input video file (e.g. data/raw/virat_test.mp4).")
    parser.add_argument("--zone", type=str, default=None,
                        help="JSON polygon zone string or file path.")
    parser.add_argument("--model", type=str, default="models/detection/yolo11n.pt",
                        help="Path to YOLO model weights.")
    parser.add_argument("--device", type=str, default="auto",
                        help="Compute device: auto, cuda, cpu.")
    parser.add_argument("--debounce", type=float, default=0.8,
                        help="Intrusion confirmation debounce window in seconds.")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Limit frames per experiment (for quick testing).")
    parser.add_argument("--eval-dir", type=str, default="outputs/evaluations",
                        help="Root evaluation output directory.")
    parser.add_argument("--ground-truth", type=str, default=None,
                        help="Path to ground truth events JSON file.")
    parser.add_argument("--save-video", action="store_true", default=False,
                        help="Save annotated result.mp4 for each experiment.")
    parser.add_argument("--experiment", type=str, default=None,
                        help=(
                            "Run only a specific experiment by name "
                            "(baseline_640_buffer30, imgsz640_buffer60, imgsz640_buffer90, "
                            "imgsz960_buffer30, imgsz1280_buffer30)."
                        ))

    args = parser.parse_args()

    # Validate source
    if not os.path.isfile(args.source):
        sys.stderr.write(f"\n[ERROR] Video file not found: '{args.source}'\n\n")
        sys.exit(1)

    # Parse zone
    if args.zone:
        try:
            poly_points = parse_zone_arg(args.zone)
        except Exception as e:
            sys.stderr.write(f"[ERROR] Failed to parse --zone: {e}\n")
            sys.exit(1)
    else:
        # Default zone scaled from 1280x720 reference
        source_tmp = create_video_source(args.source)
        w = source_tmp.get_width()
        h = source_tmp.get_height()
        source_tmp.release()
        poly_points = [
            (float(200) * w / 1280, float(200) * h / 720),
            (float(1080) * w / 1280, float(200) * h / 720),
            (float(1080) * w / 1280, float(650) * h / 720),
            (float(200) * w / 1280, float(650) * h / 720),
        ]
        print(f"[V0.3] No --zone specified; using default scaled zone: {poly_points}")

    # Ground truth auto-discovery
    gt_file = args.ground_truth
    if not gt_file:
        stem = os.path.splitext(os.path.basename(args.source))[0]
        candidate = os.path.join("data", "annotations", f"{stem}_events.json")
        if os.path.isfile(candidate):
            gt_file = candidate
            print(f"[V0.3] Ground truth auto-discovered: {gt_file}")
        else:
            print("[V0.3] No ground truth file found. Event-level metrics will be N/A.")

    # V0.3 output base directory
    video_stem = os.path.splitext(os.path.basename(args.source))[0]
    v03_base = os.path.join(args.eval_dir, video_stem, "v03")
    os.makedirs(v03_base, exist_ok=True)

    # Filter experiments if --experiment specified
    experiments = V03_EXPERIMENTS
    if args.experiment:
        experiments = [e for e in V03_EXPERIMENTS if e["name"] == args.experiment]
        if not experiments:
            sys.stderr.write(
                f"[ERROR] Unknown experiment '{args.experiment}'. "
                f"Valid names: {[e['name'] for e in V03_EXPERIMENTS]}\n"
            )
            sys.exit(1)

    print(f"\n[V0.3] Starting {len(experiments)} experiment(s).")
    print(f"[V0.3] Output root: {v03_base}\n")

    summaries = []
    for exp in experiments:
        out_dir = os.path.join(v03_base, exp["name"])
        summary = run_single_experiment(
            exp=exp,
            source_path=args.source,
            poly_points=poly_points,
            model_path=args.model,
            device=args.device,
            debounce_sec=args.debounce,
            max_frames=args.max_frames,
            out_dir=out_dir,
            gt_file=gt_file,
            save_video=args.save_video,
        )
        summaries.append(summary)

    # Load any pre-existing summaries for experiments we didn't just run
    if args.experiment:
        for exp in V03_EXPERIMENTS:
            if exp["name"] != args.experiment:
                summary_path = os.path.join(v03_base, exp["name"], "summary.json")
                if os.path.isfile(summary_path):
                    with open(summary_path, "r", encoding="utf-8") as f:
                        summaries.append(json.load(f))
        # Sort by V03_EXPERIMENTS order
        order = {e["name"]: i for i, e in enumerate(V03_EXPERIMENTS)}
        summaries.sort(key=lambda s: order.get(s["experiment"], 99))

    # Build and save comparison table
    comparison_md = format_comparison_table(summaries)
    comparison_path = os.path.join(v03_base, "comparison.md")
    with open(comparison_path, "w", encoding="utf-8") as f:
        f.write("# TRINETRA V0.3 — Experiment Comparison\n\n")
        f.write(
            "**All experiments use the same model weights (yolo11n.pt) and confidence (0.35).**\n"
            "Only imgsz and track_buffer are varied.\n\n"
            "> [!NOTE]\n"
            "> TP/FP/FN/F1 are **event-level** metrics, not YOLO detection accuracy.\n"
            "> Conclusions based solely on this 19-second VIRAT clip are NOT definitive.\n\n"
        )
        f.write(comparison_md)
        f.write("\n")

    print(f"\n[V0.3] All experiments complete.")
    print(f"[V0.3] Comparison table saved to: {comparison_path}")
    print("\n" + comparison_md)


if __name__ == "__main__":
    main()
