"""Data models for the ANPR pipeline.

All models use standard-library dataclasses for consistency with the
existing TRINETRA codebase (no Pydantic dependency).
"""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import json


@dataclass
class PlateDetection:
    """A single detected license plate region within an image.

    Attributes:
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates.
        confidence: Detector confidence score in [0, 1].
        class_name: Detection class/category label (e.g. ``"license_plate"``).
    """

    bbox: Tuple[int, int, int, int]
    confidence: float
    class_name: str = "license_plate"


@dataclass
class PlateCrop:
    """Metadata for a cropped plate image extracted from a detection.

    Attributes:
        image: Cropped plate image as a numpy-compatible array (H, W, C).
        bbox: Original bounding box in the source image.
        confidence: Detector confidence for this plate.
        source_id: Identifier for the source image or frame.
        crop_path: Filesystem path if the crop was saved to disk.
    """

    image: Any  # np.ndarray — kept as Any to avoid importing numpy at module level
    bbox: Tuple[int, int, int, int]
    confidence: float
    source_id: str = ""
    crop_path: Optional[str] = None


@dataclass
class OCRResult:
    """Result of running OCR on a plate crop.

    Attributes:
        raw_text: Unprocessed text as returned by the OCR provider.
        normalized_text: Text after plate normalization.
        confidence: OCR-level confidence in [0, 1], if available.
        char_confidences: Per-character confidence scores, if the provider supports them.
    """

    raw_text: str
    normalized_text: str = ""
    confidence: Optional[float] = None
    char_confidences: Optional[List[float]] = None


@dataclass
class ANPRResult:
    """Structured result for one recognized plate.

    Attributes:
        source_id: Image filename or stream identifier.
        frame_id: Frame number (0 for single images).
        track_id: Vehicle track ID from ByteTrack (``None`` in standalone mode).
        plate_bbox: Plate bounding box as [x1, y1, x2, y2].
        plate_confidence: Plate detector confidence.
        raw_text: Raw OCR text.
        normalized_text: Normalized plate text.
        ocr_confidence: OCR confidence score.
        timestamp: ISO-8601 timestamp string, if applicable.
    """

    source_id: str
    frame_id: int = 0
    track_id: Optional[int] = None
    plate_bbox: List[int] = field(default_factory=list)
    plate_confidence: float = 0.0
    raw_text: str = ""
    normalized_text: str = ""
    ocr_confidence: Optional[float] = None
    timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dictionary suitable for JSON output."""
        d = asdict(self)
        # Remove None-valued optional fields for cleaner JSON
        return {k: v for k, v in d.items() if v is not None}

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def list_to_json(results: List["ANPRResult"], indent: int = 2) -> str:
        """Serialize a list of ANPRResult instances to JSON."""
        return json.dumps([r.to_dict() for r in results], indent=indent)
