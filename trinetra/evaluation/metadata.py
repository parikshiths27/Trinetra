import os
from typing import Any, Dict, Optional
import cv2


def extract_video_metadata(source_path: str) -> Dict[str, Any]:
    """Extract standard technical metadata from a video file.

    Args:
        source_path: Path to the target video file.

    Returns:
        Dict[str, Any]: Extracted metadata including resolution, FPS, frame count, duration.

    Raises:
        FileNotFoundError: If the specified video file does not exist.
        ValueError: If OpenCV fails to open the video file.
    """
    if not os.path.isfile(source_path):
        raise FileNotFoundError(
            f"Video file not found at: '{source_path}'. "
            "Please ensure surveillance video is placed in data/raw/ or provide a valid path."
        )

    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video file: '{source_path}'.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = round(frame_count / source_fps, 2) if source_fps > 0 and frame_count > 0 else 0.0

        metadata = {
            "video": os.path.basename(source_path),
            "source_path": os.path.abspath(source_path),
            "width": width,
            "height": height,
            "source_fps": round(source_fps, 2),
            "frame_count": frame_count,
            "duration_seconds": duration_sec,
        }
        return metadata
    finally:
        cap.release()


def format_metadata_display(metadata: Dict[str, Any], perf_stats: Optional[Dict[str, Any]] = None) -> str:
    """Format video metadata and processing performance into standard terminal report."""
    lines = [
        "VIDEO METADATA",
        "--------------",
        f"File: {metadata.get('video', 'unknown')}",
        f"Resolution: {metadata.get('width', 0)}x{metadata.get('height', 0)}",
        f"Source FPS: {metadata.get('source_fps', 0)}",
        f"Frames: {metadata.get('frame_count', 0)}",
        f"Duration: {metadata.get('duration_seconds', 0)} sec",
    ]

    if perf_stats is not None:
        lines.extend([
            "",
            "TRINETRA PERFORMANCE",
            "--------------------",
            f"Processing time: {perf_stats.get('processing_time_sec', 0)} sec",
            f"Average processing FPS: {perf_stats.get('average_fps', 0)}",
            f"Intrusion events: {perf_stats.get('intrusion_events', 0)}",
        ])

    return "\n".join(lines)
