"""Generate synthetic license plate test fixtures.

Creates simple synthetic plate images for ANPR unit and integration testing.
These are NOT real license plates — they are programmatically generated
rectangles with text overlaid using OpenCV drawing primitives.

Usage:
    python data/anpr/fixtures/create_fixtures.py
"""

import os
import cv2
import numpy as np


def create_synthetic_plate(
    text: str = "KA01AB1234",
    width: int = 300,
    height: int = 80,
    bg_color: tuple = (255, 255, 255),
    text_color: tuple = (0, 0, 0),
) -> np.ndarray:
    """Create a synthetic license plate image.

    Args:
        text: Plate text to render.
        width: Image width in pixels.
        height: Image height in pixels.
        bg_color: Background color (BGR).
        text_color: Text color (BGR).

    Returns:
        BGR image as numpy array.
    """
    plate = np.full((height, width, 3), bg_color, dtype=np.uint8)

    # Add a dark border
    cv2.rectangle(plate, (2, 2), (width - 3, height - 3), (50, 50, 50), 2)

    # Render text centered
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = (width - tw) // 2
    y = (height + th) // 2
    cv2.putText(plate, text, (x, y), font, font_scale, text_color, thickness)

    return plate


def create_vehicle_with_plate(
    plate_text: str = "KA01AB1234",
    vehicle_width: int = 640,
    vehicle_height: int = 480,
    plate_x: int = 200,
    plate_y: int = 350,
) -> np.ndarray:
    """Create a synthetic vehicle image with an embedded plate region.

    The 'vehicle' is a simple gray rectangle; the plate is a white box
    with text overlaid in the lower portion of the vehicle image.

    Args:
        plate_text: Text to render on the plate.
        vehicle_width: Overall image width.
        vehicle_height: Overall image height.
        plate_x: X coordinate of plate top-left corner.
        plate_y: Y coordinate of plate top-left corner.

    Returns:
        BGR image as numpy array.
    """
    # Vehicle body (gray)
    vehicle = np.full((vehicle_height, vehicle_width, 3), (140, 140, 140), dtype=np.uint8)

    # Add some visual structure
    cv2.rectangle(vehicle, (50, 50), (vehicle_width - 50, vehicle_height - 50), (120, 120, 120), -1)
    cv2.rectangle(vehicle, (80, 60), (vehicle_width - 80, 200), (160, 180, 200), -1)  # Windshield

    # Embed the plate
    plate = create_synthetic_plate(plate_text, width=240, height=60)
    ph, pw = plate.shape[:2]

    # Clamp placement
    end_x = min(plate_x + pw, vehicle_width)
    end_y = min(plate_y + ph, vehicle_height)
    vehicle[plate_y:end_y, plate_x:end_x] = plate[:end_y - plate_y, :end_x - plate_x]

    return vehicle


def main():
    """Generate and save fixture images."""
    fixture_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(fixture_dir, exist_ok=True)

    # Fixture 1: isolated plate crop
    plate = create_synthetic_plate("KA01AB1234")
    cv2.imwrite(os.path.join(fixture_dir, "plate_crop_01.jpg"), plate)

    # Fixture 2: another plate format
    plate2 = create_synthetic_plate("MH12DE1433")
    cv2.imwrite(os.path.join(fixture_dir, "plate_crop_02.jpg"), plate2)

    # Fixture 3: vehicle with plate
    vehicle = create_vehicle_with_plate("KA01AB1234")
    cv2.imwrite(os.path.join(fixture_dir, "vehicle_with_plate_01.jpg"), vehicle)

    # Fixture 4: vehicle with different plate
    vehicle2 = create_vehicle_with_plate("MH12DE1433", plate_x=180, plate_y=370)
    cv2.imwrite(os.path.join(fixture_dir, "vehicle_with_plate_02.jpg"), vehicle2)

    print(f"[TRINETRA-ANPR] Fixtures generated in: {fixture_dir}")
    for f in os.listdir(fixture_dir):
        if f.endswith((".jpg", ".png")):
            print(f"  -> {f}")


if __name__ == "__main__":
    main()
