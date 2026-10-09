import os
from typing import Optional


def generate_failure_report_template(
    video_name: str,
    output_path: str,
    environment_desc: str = "Fixed surveillance camera viewpoint",
    fps: Optional[float] = None,
) -> str:
    """Generate or write the standard V0.2 failure report markdown template.

    Args:
        video_name: Basename of evaluated video.
        output_path: Path to target failure_notes.md file.
        environment_desc: High level environment description.
        fps: Measured processing or source FPS.

    Returns:
        str: Generated markdown template text.
    """
    fps_str = f"{fps:.1f}" if fps is not None else ""

    content = f"""# TRINETRA Evaluation

## Video
Name: {video_name}

## Environment
Description: {environment_desc}

## Detection observations
- 

## Tracking observations
- 

## Virtual fence observations
- 

## Intrusion observations
- 

## False alarms
- 

## Missed detections
-

## Occlusion issues
-

## Small/far object issues
-

## Low-light issues
-

## Performance
FPS: {fps_str}

## Recommended next investigation
- 
"""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # Only write template if file doesn't already exist, to preserve user-written observations
    if not os.path.exists(output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

    return content
