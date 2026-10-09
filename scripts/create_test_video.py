#!/usr/bin/env python3
"""Generates a realistic surveillance test video using high-quality detection targets.

Translates targets across the camera field of view, crossing into a designated
virtual fence zone to verify detection, tracking, debouncing, and intrusion alerting.
"""

import os
import cv2
import numpy as np
import ultralytics


def create_synthetic_surveillance_video(
    output_path: str = "data/raw/test.mp4",
    num_frames: int = 120,
    fps: int = 25,
    width: int = 1280,
    height: int = 720,
):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Locate sample asset from ultralytics
    assets_dir = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
    zidane_path = os.path.join(assets_dir, "zidane.jpg")

    if not os.path.exists(zidane_path):
        raise FileNotFoundError(f"Reference asset '{zidane_path}' not found.")

    base_img = cv2.imread(zidane_path)
    base_img = cv2.resize(base_img, (width, height))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Shift from -500 px (outside rightward zone) to 0 px (inside zone)
    # The main detected person in zidane.jpg is located around x=750..1150 (bottom-center at ~950).
    # When shifted by -550, bottom-center is at ~400 (outside zone [600, 50, 1250, 700]).
    # When shifted to 0, bottom-center reaches ~950 (well inside zone).
    start_shift = -550
    end_shift = 0

    for i in range(num_frames):
        alpha = i / float(num_frames - 1)
        current_shift = start_shift + alpha * (end_shift - start_shift)

        # Affine horizontal translation
        M = np.float32([[1, 0, current_shift], [0, 1, 0]])
        frame = cv2.warpAffine(base_img, M, (width, height), borderMode=cv2.BORDER_REPLICATE)

        out.write(frame)

    out.release()
    print(f"[TRINETRA] Generated test video at '{output_path}' ({num_frames} frames, {width}x{height} @ {fps}fps).")


if __name__ == "__main__":
    create_synthetic_surveillance_video()
