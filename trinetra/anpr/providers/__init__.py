"""ANPR provider abstractions and concrete implementations."""

from trinetra.anpr.providers.detector_provider import PlateDetector
from trinetra.anpr.providers.ocr_provider import OCRProvider

__all__ = ["PlateDetector", "OCRProvider"]
