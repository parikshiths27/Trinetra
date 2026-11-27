"""Create a non-sensitive synthetic input without real faces, downloads or models."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def create_video(path, frames=30, fps=10, width=640, height=480):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Demo input exists; choose another output")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Demo video encoder unavailable")
    try:
        for i in range(frames):
            image = np.full((height, width, 3), 45, dtype=np.uint8)
            x = int((width-100)*i/max(1, frames-1))
            cv2.rectangle(image, (x, 120), (x+70, 320), (80, 180, 100), -1)
            cv2.putText(image, f"SYNTHETIC INPUT | frame {i+1}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (220,220,220), 1)
            writer.write(image)
    finally:
        writer.release()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/demo/synthetic.mp4")
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.frames <= 10000:
        parser.error("--frames must be 1..10000")
    print(create_video(args.output, args.frames))


if __name__ == "__main__":
    main()
