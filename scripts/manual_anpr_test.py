"""Manual ANPR test using synthetic fixture."""
import os
import sys

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
from trinetra.anpr.models import PlateDetection, OCRResult
from trinetra.anpr.processor import ANPRProcessor
from trinetra.anpr.providers.detector_provider import PlateDetector
from trinetra.anpr.providers.ocr_provider import OCRProvider


class ManualPlateDetector(PlateDetector):
    def detect(self, image):
        return [PlateDetection(bbox=(200, 350, 440, 410), confidence=0.92)]


class ManualOCRProvider(OCRProvider):
    def read(self, image):
        return OCRResult(raw_text="KA 01 AB 1234", confidence=0.89)


def main():
    image = cv2.imread("data/anpr/fixtures/vehicle_with_plate_01.jpg")
    print(f"Image loaded: {image.shape}")

    processor = ANPRProcessor(
        detector=ManualPlateDetector(),
        ocr=ManualOCRProvider(),
        save_crops=True,
        crop_output_dir="outputs/anpr/crops",
    )

    results = processor.process_image(image, source_id="vehicle_with_plate_01")

    for r in results:
        print()
        print("=== ANPR RESULT ===")
        print(r.to_json())
        print()
        print(f"Plate detected: YES")
        print(f"Plate bbox: {r.plate_bbox}")
        print(f"Detector confidence: {r.plate_confidence}")
        print(f"Raw OCR text: {r.raw_text}")
        print(f"Normalized text: {r.normalized_text}")
        print(f"OCR confidence: {r.ocr_confidence}")

    ANPRProcessor.visualize(
        image, results, output_path="outputs/anpr/visualizations/manual_test.jpg"
    )
    print("Visualization saved: outputs/anpr/visualizations/manual_test.jpg")

    import os
    crops = os.listdir("outputs/anpr/crops")
    print(f"Crops saved: {crops}")


if __name__ == "__main__":
    main()
