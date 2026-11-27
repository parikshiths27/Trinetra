from typing import Any, Dict, List, Optional, Tuple
from trinetra.events.event_logger import IntrusionEventLogger
from trinetra.ingestion import create_video_source
from trinetra.perception.detector import YOLODetector
from trinetra.perception.tracker import ByteTrackTracker
from trinetra.zones.virtual_fence import PolygonVirtualFence


def run_threshold_experiment(
    source_path: str,
    polygon_points: Optional[List[Tuple[float, float]]],
    thresholds: Optional[List[float]] = None,
    model_path: str = "models/detection/yolo11n.pt",
    debounce_sec: float = 1.2,
    device: str = "auto",
    max_frames: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Execute controlled comparison across detection confidence thresholds.

    Observational system metrics are gathered without modifying baseline parameters.

    Args:
        source_path: Video file path.
        polygon_points: Polygon virtual fence vertices, or None for detection-only.
        thresholds: List of confidence thresholds (defaults to [0.25, 0.35, 0.45, 0.50]).
        model_path: YOLO model weights path.
        debounce_sec: Debounce window in seconds.
        device: 'auto', 'cpu', or 'cuda'.
        max_frames: Optional frame limit.

    Returns:
        List[Dict[str, Any]]: Results per threshold with detections, intrusions, FPS.
    """
    if thresholds is None:
        thresholds = [0.25, 0.35, 0.45, 0.50]

    from trinetra.engine.pipeline import TrinetraPipeline

    results = []

    for conf in thresholds:
        # Re-open video source for clean pass
        source = create_video_source(source_path)
        fps = source.get_fps()

        detector = YOLODetector(
            model_path=model_path,
            confidence_threshold=conf,
            device=device,
        )
        tracker = ByteTrackTracker(
            track_activation_threshold=0.25,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=int(fps),
        )
        zone = PolygonVirtualFence(polygon=polygon_points) if polygon_points is not None else None
        logger = IntrusionEventLogger(
            fps=fps,
            debounce_seconds=debounce_sec,
            is_live_stream=False,
        )

        pipeline = TrinetraPipeline(
            video_source=source,
            detector=detector,
            tracker=tracker,
            zone=zone,
            event_logger=logger,
            output_video_path=None,
            display_window=False,
        )

        stats = pipeline.run(max_frames=max_frames)

        results.append({
            "confidence": conf,
            "detections": stats.get("total_detections", 0),
            "intrusions": stats.get("intrusion_events", 0),
            "fps": stats.get("average_fps", 0.0),
        })

    return results


def format_threshold_table(results: List[Dict[str, Any]]) -> str:
    """Format threshold comparison results into a Markdown table."""
    lines = [
        "| Confidence | Detections | Intrusions | FPS |",
        "|------------|------------|------------|-----|",
    ]
    for row in results:
        lines.append(f"| {row['confidence']:.2f} | {row['detections']} | {row['intrusions']} | {row['fps']:.1f} |")

    lines.extend([
        "",
        "[NOTE] Observational system metrics only. A threshold cannot be designated 'best'",
        "without ground-truth annotations and task-specific risk tolerance criteria.",
    ])
    return "\n".join(lines)
