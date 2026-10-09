"""TRINETRA V0.4 — Automatic Number Plate Recognition (ANPR) module.

Provides a modular pipeline for:
    Vehicle image → License plate detection → Plate crop → OCR → Normalized result

Designed as an independently testable module that can later be connected
to the existing ByteTrack vehicle tracking pipeline.
"""

from trinetra.anpr.models import (
    ANPRResult,
    OCRResult,
    PlateDetection,
    PlateCrop,
)
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.processor import ANPRProcessor

__all__ = [
    "ANPRResult",
    "ANPRProcessor",
    "OCRResult",
    "PlateDetection",
    "PlateCrop",
    "PlateTextNormalizer",
]
