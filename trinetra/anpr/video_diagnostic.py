"""Generic Video ANPR Diagnostic Pipeline.

TRINETRA V0.5.3 — Dataset-agnostic video diagnostic pipeline.
Treats video input as a sequence of frames, samples frames at a configurable rate,
detects vehicles using general object detection (YOLO), extracts vehicle crops,
applies the IURS-NPDS-trained license plate detector to vehicle crops,
runs OCR on plate crops, and generates comprehensive diagnostic telemetry.

IMPORTANT:
- The plate detector model (models/anpr/plate_detector.pt) was trained on static
  IMAGE data (IURS-NPDS), NOT on video data.
- Video processing is an inference-time wrapper around the image-based models.
- Arbitrary local videos (VIRAT, CCTV, gate cameras, phone surveillance) are supported
  without hard-coded dataset assumptions.
"""

import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from trinetra.anpr.models import PlateDetection
from trinetra.anpr.normalizer import PlateTextNormalizer
from trinetra.anpr.plate_detector import UltralyticsPlateDetector
from trinetra.anpr.providers.ocr_provider import OCRProvider


# ---------------------------------------------------------------------------
# Vehicle Class Taxonomies & Mapping Abstraction
# ---------------------------------------------------------------------------

UVH26_MODEL_PATH = "models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"
COCO_MODEL_PATH = "models/detection/yolo11n.pt"
DEFAULT_VEHICLE_MODEL = UVH26_MODEL_PATH if os.path.exists(UVH26_MODEL_PATH) else COCO_MODEL_PATH

# Standard COCO vehicle class names
COCO_VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck", "bicycle"]

# Pretrained UVH-26 vehicle class names (from UVH-26-MV-YOLOv11-S.pt)
UVH26_VEHICLE_CLASSES = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "tempo-traveller",
    "bicycle",
    "Van",
    "Others",
]

# Canonical category mapping for macro-aggregation while preserving
# the exact fine-grained model class names in telemetry and visualizations.
VEHICLE_CLASS_TO_CATEGORY: Dict[str, str] = {
    # COCO classes
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bicycle",
    # UVH-26 classes (case-insensitive keys)
    "hatchback": "car",
    "sedan": "car",
    "suv": "car",
    "muv": "car",
    "van": "car",
    "two-wheeler": "motorcycle",
    "two_wheeler": "motorcycle",
    "three-wheeler": "three-wheeler",
    "three_wheeler": "three-wheeler",
    "bus": "bus",
    "mini-bus": "bus",
    "minibus": "bus",
    "truck": "truck",
    "lcv": "truck",
    "tempo-traveller": "van",
    "tempo_traveller": "van",
    "bicycle": "bicycle",
    "others": "other_vehicle",
}

# Unified set of default vehicle classes covering both COCO and UVH-26
DEFAULT_VEHICLE_CLASSES = list(
    dict.fromkeys(
        COCO_VEHICLE_CLASSES
        + UVH26_VEHICLE_CLASSES
        + [c.lower() for c in UVH26_VEHICLE_CLASSES]
        + [c.title() for c in COCO_VEHICLE_CLASSES]
    )
)


def is_vehicle_class(name: str) -> bool:
    """Return True if class name corresponds to any known vehicle taxonomy."""
    if not name:
        return False
    return name.lower() in VEHICLE_CLASS_TO_CATEGORY


def map_vehicle_class_to_category(name: str) -> str:
    """Map a fine-grained class name (e.g. 'Sedan', 'Two-wheeler') to a canonical category.

    Preserves original name if not recognized.
    """
    if not name:
        return "vehicle"
    return VEHICLE_CLASS_TO_CATEGORY.get(name.lower(), name.lower())


def resolve_device(device: Optional[Union[str, int]] = None) -> Tuple[str, str, Optional[str]]:
    """Resolve device selection for inference.

    Args:
        device: User request ('0', 'cuda:0', 'cuda', 'cpu', or None/'auto').

    Returns:
        Tuple of (yolo_device, display_device, gpu_name)
    """
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    if device is None or str(device).lower() in ("auto", "none"):
        if cuda_available:
            yolo_dev = "0"
            display_dev = "cuda:0"
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "NVIDIA CUDA GPU"
            return yolo_dev, display_dev, gpu_name
        else:
            return "cpu", "cpu", None

    dev_str = str(device).strip()

    if dev_str.lower() == "cpu":
        return "cpu", "cpu", None

    # Specific GPU index or cuda string requested
    if cuda_available:
        if dev_str.isdigit():
            gpu_idx = int(dev_str)
            yolo_dev = dev_str
            display_dev = f"cuda:{gpu_idx}"
            try:
                gpu_name = torch.cuda.get_device_name(gpu_idx)
            except Exception:
                gpu_name = f"NVIDIA GPU {gpu_idx}"
            return yolo_dev, display_dev, gpu_name
        elif dev_str.lower().startswith("cuda"):
            yolo_dev = dev_str
            display_dev = dev_str
            try:
                if ":" in dev_str:
                    gpu_idx = int(dev_str.split(":")[1])
                else:
                    gpu_idx = 0
                gpu_name = torch.cuda.get_device_name(gpu_idx)
            except Exception:
                gpu_name = "NVIDIA CUDA GPU"
            return yolo_dev, display_dev, gpu_name
        else:
            return dev_str, dev_str, None
    else:
        print(f"[TRINETRA-ANPR-VIDEO] Warning: Device '{dev_str}' requested but CUDA is not available. Falling back to CPU.")
        return "cpu", "cpu", None




@dataclass
class VideoMetadata:
    """Metadata extracted dynamically from an arbitrary video file."""
    filename: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "resolution": [self.width, self.height],
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "duration_seconds": round(self.duration_seconds, 2),
        }


@dataclass
class PlateRecord:
    """Telemetry record for a single detected plate within a vehicle crop."""
    confidence: float
    crop_bbox: Tuple[int, int, int, int]      # (px1, py1, px2, py2) inside vehicle crop
    frame_bbox: Tuple[int, int, int, int]     # (fx1, fy1, fx2, fy2) in full frame
    width_px: int
    height_px: int
    area_px: int
    rel_width: float                          # width / frame_width
    rel_area: float                           # area / (frame_width * frame_height)
    ocr_raw_text: str = ""
    ocr_normalized_text: str = ""
    ocr_confidence: Optional[float] = None
    crop_path: Optional[str] = None


@dataclass
class VehicleRecord:
    """Telemetry record for a detected vehicle in a sampled frame."""
    vehicle_class: str
    confidence: float
    bbox: Tuple[int, int, int, int]           # (xmin, ymin, xmax, ymax) in full frame
    frame_number: int
    timestamp_seconds: float
    crop_width: int
    crop_height: int
    plates: List[PlateRecord] = field(default_factory=list)
    outcome: str = "vehicle_only"              # vehicle_only | vehicle_plate | vehicle_plate_ocr
    crop_path: Optional[str] = None


@dataclass
class FrameDiagnosticResult:
    """Telemetry for a single sampled video frame."""
    frame_number: int
    timestamp_seconds: float
    vehicles: List[VehicleRecord] = field(default_factory=list)
    visualization_path: Optional[str] = None


def extract_video_metadata(video_path: str) -> Optional[VideoMetadata]:
    """Extract metadata dynamically from any video supported by OpenCV VideoCapture.

    Args:
        video_path: Path to the video file.

    Returns:
        VideoMetadata object, or None if the video cannot be opened.
    """
    if not os.path.exists(video_path):
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Guard against invalid or corrupted properties
    if fps <= 0.0 or np.isnan(fps):
        fps = 25.0
    if total_frames < 0:
        total_frames = 0

    duration_seconds = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

    cap.release()

    return VideoMetadata(
        filename=os.path.basename(video_path),
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration_seconds,
    )


def calculate_sample_frame_indices(
    total_frames: int,
    fps: float,
    sample_fps: float,
    max_frames: Optional[int] = None,
) -> List[int]:
    """Calculate 0-indexed frame numbers to sample based on target sample_fps.

    Args:
        total_frames: Total number of frames in the video.
        fps: Native video FPS.
        sample_fps: Desired sampling rate in frames per second.
        max_frames: Optional maximum number of sampled frames to process.

    Returns:
        List of integer frame indices to process.
    """
    if total_frames <= 0:
        return []

    effective_fps = fps if (fps > 0.0 and not np.isnan(fps)) else 25.0
    target_sample_fps = max(0.001, sample_fps)

    # Frame interval step
    step = max(1, int(round(effective_fps / target_sample_fps)))
    indices = list(range(0, total_frames, step))

    if max_frames is not None and max_frames > 0:
        indices = indices[:max_frames]

    return indices


def calculate_summary_stats(values: List[float]) -> Dict[str, Optional[float]]:
    """Compute min, mean, median, max for a list of numeric values.

    Args:
        values: List of floats.

    Returns:
        Dictionary with min, mean, median, max (or None/0.0 if empty).
    """
    if not values:
        return {"min": 0.0, "mean": 0.0, "median": 0.0, "max": 0.0}

    arr = np.array(values, dtype=float)
    return {
        "min": round(float(np.min(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def clamp_bbox(
    bbox: Tuple[int, int, int, int],
    max_width: int,
    max_height: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Clamp bounding box coordinates to image boundaries.

    Args:
        bbox: (x1, y1, x2, y2)
        max_width: Maximum image width.
        max_height: Maximum image height.

    Returns:
        Clamped (x1, y1, x2, y2) or None if degenerate.
    """
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(round(x1)), max_width))
    y1 = max(0, min(int(round(y1)), max_height))
    x2 = max(0, min(int(round(x2)), max_width))
    y2 = max(0, min(int(round(y2)), max_height))

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2)


def draw_detection_annotations(
    frame: np.ndarray,
    vehicles: List[VehicleRecord],
) -> np.ndarray:
    """Draw vehicle and plate bounding boxes with OCR text on a frame copy.

    Args:
        frame: Original BGR video frame.
        vehicles: List of VehicleRecord for this frame.

    Returns:
        Annotated BGR frame image.
    """
    annotated = frame.copy()

    for v in vehicles:
        vx1, vy1, vx2, vy2 = v.bbox

        # 1. Draw vehicle box (Cyan / Amber)
        veh_color = (0, 200, 0) if v.outcome == "vehicle_only" else (0, 220, 255)
        cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), veh_color, 2)

        # Vehicle label: e.g. "Sedan 0.84"
        v_label = f"{v.vehicle_class.title()} {v.confidence:.2f}"
        (lw, lh), _ = cv2.getTextSize(v_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(vy1 - 6, lh + 2)
        cv2.rectangle(
            annotated,
            (vx1, label_y - lh - 2),
            (vx1 + lw + 4, label_y + 2),
            veh_color,
            -1,
        )
        cv2.putText(
            annotated,
            v_label,
            (vx1 + 2, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # 2. Draw plate boxes and OCR inside vehicle
        for p in v.plates:
            px1, py1, px2, py2 = p.frame_bbox
            plate_color = (0, 255, 255)  # Bright Yellow for plate box
            cv2.rectangle(annotated, (px1, py1), (px2, py2), plate_color, 2)

            if p.ocr_normalized_text:
                # Plate with OCR: e.g. "KA01AB1234 0.72"
                conf_str = f" {p.ocr_confidence:.2f}" if p.ocr_confidence is not None else ""
                p_label = f"{p.ocr_normalized_text}{conf_str}"
                (plw, plh), _ = cv2.getTextSize(p_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                p_label_y = max(py1 - 4, plh + 2)
                cv2.rectangle(
                    annotated,
                    (px1, p_label_y - plh - 2),
                    (px1 + plw + 4, p_label_y + 2),
                    plate_color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    p_label,
                    (px1 + 2, p_label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
            else:
                # Plate detected, but OCR is empty:
                # Line 1: "Plate 0.79"
                # Line 2: "OCR: <empty>"
                line1 = f"Plate {p.confidence:.2f}"
                line2 = "OCR: <empty>"
                (l1w, l1h), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                (l2w, l2h), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                max_w = max(l1w, l2w)
                total_h = l1h + l2h + 6
                top_y = py1 - total_h - 4 if (py1 - total_h - 4 >= 0) else py2 + 4
                cv2.rectangle(
                    annotated,
                    (px1, top_y),
                    (px1 + max_w + 6, top_y + total_h + 4),
                    plate_color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    line1,
                    (px1 + 3, top_y + l1h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    line2,
                    (px1 + 3, top_y + l1h + l2h + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

    return annotated


def draw_hud(
    frame: np.ndarray,
    frame_number: int,
    timestamp_seconds: float,
    num_vehicles: int,
    num_plates: int,
    num_ocr: int,
) -> np.ndarray:
    """Render a small unobtrusive telemetry HUD in the top-left corner.

    Format:
        TRINETRA
        Vehicles: X
        Plates: Y
        OCR: Z
        Frame: XXXX
        Time: XX.XX s
    """
    h, w = frame.shape[:2]
    hx1, hy1 = 12, 12
    hx2, hy2 = min(w - 5, hx1 + 160), min(h - 5, hy1 + 115)

    if hx2 > hx1 + 40 and hy2 > hy1 + 40:
        sub_img = frame[hy1:hy2, hx1:hx2]
        dark_rect = np.full_like(sub_img, 20)
        cv2.addWeighted(dark_rect, 0.75, sub_img, 0.25, 0, sub_img)
        frame[hy1:hy2, hx1:hx2] = sub_img

        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (70, 70, 70), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "TRINETRA", (hx1 + 8, hy1 + 18), font, 0.48, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Vehicles: {num_vehicles}", (hx1 + 8, hy1 + 36), font, 0.40, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Plates:   {num_plates}", (hx1 + 8, hy1 + 52), font, 0.40, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"OCR:      {num_ocr}", (hx1 + 8, hy1 + 68), font, 0.40, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Frame:    {frame_number:04d}", (hx1 + 8, hy1 + 88), font, 0.38, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Time:     {timestamp_seconds:.2f} s", (hx1 + 8, hy1 + 104), font, 0.38, (170, 170, 170), 1, cv2.LINE_AA)

    return frame


class AnnotatedVideoWriter:
    """Manages writing continuous surveillance video frames via OpenCV VideoWriter."""

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        fourcc: str = "mp4v",
    ):
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions: {width}x{height}. Both width and height must be positive.")
        if fps <= 0.0 or np.isnan(fps):
            raise ValueError(f"Invalid video FPS: {fps}. FPS must be positive.")

        self.output_path = str(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.fourcc_str = str(fourcc)
        self.frames_written = 0

        out_dir = os.path.dirname(os.path.abspath(self.output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        fourcc_code = cv2.VideoWriter_fourcc(*self.fourcc_str)
        self.writer = cv2.VideoWriter(
            self.output_path,
            fourcc_code,
            self.fps,
            (self.width, self.height),
            isColor=True,
        )

        if not self.writer.isOpened():
            for fallback in ["avc1", "XVID", "MJPG"]:
                if fallback != self.fourcc_str:
                    fb_code = cv2.VideoWriter_fourcc(*fallback)
                    self.writer = cv2.VideoWriter(
                        self.output_path,
                        fb_code,
                        self.fps,
                        (self.width, self.height),
                        isColor=True,
                    )
                    if self.writer.isOpened():
                        self.fourcc_str = fallback
                        break

        if not self.writer.isOpened():
            raise RuntimeError(
                f"Failed to initialize OpenCV VideoWriter for '{self.output_path}' "
                f"({self.width}x{self.height} @ {self.fps:.2f} fps, fourcc={self.fourcc_str})."
            )

    def write_frame(self, frame: np.ndarray) -> None:
        """Write a single BGR frame to the output video."""
        if self.writer is None or not self.writer.isOpened():
            raise RuntimeError("Cannot write frame: VideoWriter is not open.")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        self.writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        """Release the OpenCV VideoWriter."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoANPRDiagnostic:
    """Orchestrates end-to-end generic video ANPR diagnostic execution."""

    def __init__(
        self,
        source: str,
        output_dir: Optional[str] = None,
        sample_fps: float = 2.0,
        vehicle_conf: float = 0.35,
        plate_conf: float = 0.25,
        vehicle_classes: Optional[List[str]] = None,
        save_visualizations: bool = False,
        save_crops: bool = False,
        save_video: bool = False,
        ocr_provider_name: str = "easyocr",
        max_frames: Optional[int] = None,
        device: str = "auto",
        vehicle_model_path: Optional[str] = None,
        plate_model_path: str = "models/anpr/plate_detector.pt",
        # Dependency injection for testability
        vehicle_detector: Optional[Any] = None,
        plate_detector: Optional[Any] = None,
        ocr_provider: Optional[Any] = None,
    ):
        self.source = str(source)
        video_stem = Path(self.source).stem
        self.output_dir = output_dir or os.path.join("outputs", "anpr_video", video_stem)
        self.sample_fps = float(sample_fps)
        self.vehicle_conf = float(vehicle_conf)
        self.plate_conf = float(plate_conf)

        if vehicle_classes is not None:
            expanded = []
            for c in vehicle_classes:
                expanded.extend([c, c.lower(), c.title(), c.capitalize()])
            self.vehicle_classes = list(dict.fromkeys(expanded))
        else:
            self.vehicle_classes = DEFAULT_VEHICLE_CLASSES.copy()

        self.save_visualizations = bool(save_visualizations)
        self.save_crops = bool(save_crops)
        self.save_video = bool(save_video)
        self.annotated_video_path = os.path.join(self.output_dir, "annotated_video.mp4").replace("\\", "/")
        self.video_saved = False
        self.ocr_provider_name = str(ocr_provider_name).lower()
        self.max_frames = max_frames

        # Resolve inference device (defaults to CUDA 0 if available, else CPU)
        self.yolo_device, self.display_device, self.gpu_name = resolve_device(device)
        self.device = self.yolo_device

        self.vehicle_model_path = vehicle_model_path or DEFAULT_VEHICLE_MODEL
        self.plate_model_path = plate_model_path

        # Components (lazily or injected)
        self._vehicle_detector = vehicle_detector
        self._plate_detector = plate_detector
        self._ocr_provider = ocr_provider
        self.normalizer = PlateTextNormalizer()

    def _get_vehicle_detector(self) -> Any:
        if self._vehicle_detector is not None:
            return self._vehicle_detector

        from trinetra.perception.detector import YOLODetector
        self._vehicle_detector = YOLODetector(
            model_path=self.vehicle_model_path,
            confidence_threshold=self.vehicle_conf,
            target_classes=self.vehicle_classes,
            device=self.yolo_device,
        )

        # If model defines names (e.g. UVH-26), ensure all its vehicle classes are in target_classes
        if hasattr(self._vehicle_detector, "model") and hasattr(self._vehicle_detector.model, "names"):
            model_names = list(self._vehicle_detector.model.names.values())
            for mc in model_names:
                if is_vehicle_class(mc) and mc not in self._vehicle_detector.target_classes:
                    self._vehicle_detector.target_classes.append(mc)

        return self._vehicle_detector

    def _get_plate_detector(self) -> Any:
        if self._plate_detector is not None:
            return self._plate_detector

        self._plate_detector = UltralyticsPlateDetector(
            model_path=self.plate_model_path,
            confidence_threshold=self.plate_conf,
            device=self.yolo_device,
        )
        return self._plate_detector

    def _get_ocr_provider(self) -> Optional[OCRProvider]:
        if self.ocr_provider_name in ("none", "no_ocr", "disabled"):
            return None
        if self._ocr_provider is not None:
            return self._ocr_provider

        try:
            from trinetra.anpr.ocr import EasyOCRProvider
            gpu_flag = (self.yolo_device != "cpu")
            self._ocr_provider = EasyOCRProvider(gpu=gpu_flag)
        except Exception as e:
            print(f"[TRINETRA-ANPR-VIDEO] Warning: Could not initialize EasyOCR ({e}). Running without OCR.")
            self._ocr_provider = None

        return self._ocr_provider

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_seconds: float,
        vehicle_crops_dir: Optional[str] = None,
        plate_crops_dir: Optional[str] = None,
    ) -> FrameDiagnosticResult:
        """Process a single video frame through vehicle detection, plate detection, and OCR.

        Args:
            frame: BGR image numpy array.
            frame_number: 0-indexed frame number.
            timestamp_seconds: Video timestamp in seconds.
            vehicle_crops_dir: Directory to save vehicle crops (if saving).
            plate_crops_dir: Directory to save plate crops (if saving).

        Returns:
            FrameDiagnosticResult containing all vehicle and plate telemetry.
        """
        frame_h, frame_w = frame.shape[:2]
        vehicle_detector = self._get_vehicle_detector()
        plate_detector = self._get_plate_detector()
        ocr_provider = self._get_ocr_provider()

        # Stage 1: Vehicle Detection
        detections = vehicle_detector.detect(frame)
        vehicles: List[VehicleRecord] = []

        if len(detections) > 0:
            boxes = detections.xyxy
            confs = detections.confidence
            class_names = detections.data.get("class_name", ["vehicle"] * len(boxes))

            for v_idx, (box, conf, cname) in enumerate(zip(boxes, confs, class_names)):
                # Clamp vehicle box
                clamped_vbox = clamp_bbox(
                    (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                    frame_w,
                    frame_h,
                )
                if clamped_vbox is None:
                    continue

                vx1, vy1, vx2, vy2 = clamped_vbox
                vcrop = frame[vy1:vy2, vx1:vx2]
                if vcrop.size == 0:
                    continue

                vcrop_path = None
                if self.save_crops and vehicle_crops_dir:
                    vcrop_path = os.path.join(
                        vehicle_crops_dir,
                        f"veh_f{frame_number:06d}_v{v_idx:02d}_{cname}.jpg",
                    )
                    cv2.imwrite(vcrop_path, vcrop)

                # Stage 2: Plate Detection on Vehicle Crop
                plate_dets: List[PlateDetection] = plate_detector.detect(vcrop)
                plates: List[PlateRecord] = []

                crop_h, crop_w = vcrop.shape[:2]

                for p_idx, pdet in enumerate(plate_dets):
                    clamped_pbox = clamp_bbox(pdet.bbox, crop_w, crop_h)
                    if clamped_pbox is None:
                        continue

                    px1, py1, px2, py2 = clamped_pbox
                    pw = px2 - px1
                    ph = py2 - py1
                    p_area = pw * ph

                    # Full-frame coordinates
                    fx1 = vx1 + px1
                    fy1 = vy1 + py1
                    fx2 = vx1 + px2
                    fy2 = vy1 + py2
                    clamped_frame_pbox = (fx1, fy1, fx2, fy2)

                    # Extract plate crop
                    pcrop = vcrop[py1:py2, px1:px2]
                    pcrop_path = None
                    if self.save_crops and plate_crops_dir and pcrop.size > 0:
                        pcrop_path = os.path.join(
                            plate_crops_dir,
                            f"plate_f{frame_number:06d}_v{v_idx:02d}_p{p_idx:02d}.jpg",
                        )
                        cv2.imwrite(pcrop_path, pcrop)

                    # Stage 3: OCR on Plate Crop
                    raw_ocr = ""
                    normalized_ocr = ""
                    ocr_conf = None

                    if ocr_provider is not None and pcrop.size > 0:
                        ocr_res = ocr_provider.read(pcrop)
                        raw_ocr = ocr_res.raw_text
                        normalized_ocr = self.normalizer.normalize(raw_ocr)
                        ocr_conf = ocr_res.confidence

                    plates.append(
                        PlateRecord(
                            confidence=round(float(pdet.confidence), 4),
                            crop_bbox=clamped_pbox,
                            frame_bbox=clamped_frame_pbox,
                            width_px=pw,
                            height_px=ph,
                            area_px=p_area,
                            rel_width=round(pw / max(1, frame_w), 4),
                            rel_area=round(p_area / max(1, frame_w * frame_h), 6),
                            ocr_raw_text=raw_ocr,
                            ocr_normalized_text=normalized_ocr,
                            ocr_confidence=ocr_conf,
                            crop_path=pcrop_path,
                        )
                    )

                # Determine vehicle pipeline outcome
                if len(plates) == 0:
                    outcome = "vehicle_only"
                else:
                    has_nonempty_ocr = any(bool(p.ocr_normalized_text) for p in plates)
                    outcome = "vehicle_plate_ocr" if has_nonempty_ocr else "vehicle_plate"

                vehicles.append(
                    VehicleRecord(
                        vehicle_class=str(cname),
                        confidence=round(float(conf), 4),
                        bbox=clamped_vbox,
                        frame_number=frame_number,
                        timestamp_seconds=round(timestamp_seconds, 3),
                        crop_width=crop_w,
                        crop_height=crop_h,
                        plates=plates,
                        outcome=outcome,
                        crop_path=vcrop_path,
                    )
                )

        return FrameDiagnosticResult(
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
            vehicles=vehicles,
        )

    def run(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Execute the video diagnostic pipeline on the source video.

        Returns:
            The complete diagnostic report dictionary.
        """
        start_time = time.time()

        if not os.path.exists(self.source):
            raise FileNotFoundError(f"Video file '{self.source}' does not exist.")

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Could not open video file '{self.source}'.")

        # 1. Video metadata
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if self.save_video and (width <= 0 or height <= 0):
            cap.release()
            raise ValueError(f"Invalid video dimensions for '{self.source}': {width}x{height}.")

        if self.save_video and (raw_fps <= 0.0 or np.isnan(raw_fps)):
            cap.release()
            raise ValueError(f"Invalid video FPS for '{self.source}': {raw_fps}.")

        fps = raw_fps if (raw_fps > 0.0 and not np.isnan(raw_fps)) else 25.0
        if total_frames < 0:
            total_frames = 0
        duration_seconds = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

        metadata = VideoMetadata(
            filename=os.path.basename(self.source),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration_seconds,
        )

        # 2. Output directory setup
        os.makedirs(self.output_dir, exist_ok=True)
        vis_dir = os.path.join(self.output_dir, "visualizations") if self.save_visualizations else None
        vcrop_dir = os.path.join(self.output_dir, "vehicle_crops") if self.save_crops else None
        pcrop_dir = os.path.join(self.output_dir, "plate_crops") if self.save_crops else None

        if vis_dir:
            os.makedirs(vis_dir, exist_ok=True)
        if vcrop_dir:
            os.makedirs(vcrop_dir, exist_ok=True)
        if pcrop_dir:
            os.makedirs(pcrop_dir, exist_ok=True)

        video_writer: Optional[AnnotatedVideoWriter] = None
        if self.save_video:
            try:
                video_writer = AnnotatedVideoWriter(
                    output_path=self.annotated_video_path,
                    width=width,
                    height=height,
                    fps=fps,
                )
            except Exception as e:
                cap.release()
                raise RuntimeError(f"Could not initialize AnnotatedVideoWriter: {e}") from e

        # 3. Calculate sampled frames
        target_indices = set(
            calculate_sample_frame_indices(
                total_frames=total_frames,
                fps=fps,
                sample_fps=self.sample_fps,
                max_frames=self.max_frames,
            )
        )

        # 4. Processing loop
        all_frame_results: List[FrameDiagnosticResult] = []
        latest_vehicles: List[VehicleRecord] = []
        current_frame_idx = 0
        frames_sampled_count = 0

        print(
            f"[TRINETRA-ANPR-VIDEO] Video: {metadata.filename} "
            f"({metadata.width}x{metadata.height} @ {metadata.fps:.2f} fps, "
            f"{metadata.total_frames} frames, {metadata.duration_seconds:.1f}s)"
        )
        print(
            f"[TRINETRA-ANPR-VIDEO] Sampling: ~{self.sample_fps} fps "
            f"({len(target_indices)} frames targeted)"
        )

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp = current_frame_idx / fps if fps > 0 else 0.0

            if current_frame_idx in target_indices:
                frame_res = self.process_frame(
                    frame=frame,
                    frame_number=current_frame_idx,
                    timestamp_seconds=timestamp,
                    vehicle_crops_dir=vcrop_dir,
                    plate_crops_dir=pcrop_dir,
                )
                latest_vehicles = frame_res.vehicles
                all_frame_results.append(frame_res)
                frames_sampled_count += 1

                if self.save_visualizations and vis_dir:
                    vis_img = draw_detection_annotations(frame, frame_res.vehicles)
                    vis_path = os.path.join(vis_dir, f"frame_{current_frame_idx:06d}.jpg")
                    cv2.imwrite(vis_path, vis_img)
                    frame_res.visualization_path = vis_path

                if progress_callback:
                    progress_callback(frames_sampled_count, len(target_indices))

            if self.save_video and video_writer is not None:
                annotated_frame = draw_detection_annotations(frame, latest_vehicles)
                num_v = len(latest_vehicles)
                num_p = sum(len(v.plates) for v in latest_vehicles)
                num_ocr = sum(1 for v in latest_vehicles for p in v.plates if p.ocr_normalized_text)
                annotated_frame = draw_hud(
                    frame=annotated_frame,
                    frame_number=current_frame_idx,
                    timestamp_seconds=timestamp,
                    num_vehicles=num_v,
                    num_plates=num_p,
                    num_ocr=num_ocr,
                )
                video_writer.write_frame(annotated_frame)

            # Stopping condition
            if not self.save_video:
                if len(all_frame_results) >= len(target_indices):
                    break
            else:
                if self.max_frames is not None and len(all_frame_results) >= len(target_indices):
                    break

            current_frame_idx += 1

        cap.release()

        if video_writer is not None:
            video_writer.release()
            self.video_saved = (video_writer.frames_written > 0)

        elapsed_seconds = max(0.001, time.time() - start_time)
        processing_fps = frames_sampled_count / elapsed_seconds

        # 5. Compile telemetry
        report = self._compile_report(
            metadata=metadata,
            frames_sampled=frames_sampled_count,
            elapsed_seconds=elapsed_seconds,
            processing_fps=processing_fps,
            frame_results=all_frame_results,
        )

        # 6. Save report.json
        report_path = os.path.join(self.output_dir, "report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"[TRINETRA-ANPR-VIDEO] Diagnostic report saved to '{report_path}'.")
        if self.save_video and self.video_saved:
            print(f"[TRINETRA-ANPR-VIDEO] Annotated video saved to '{self.annotated_video_path}'.")
        return report

    def _compile_report(
        self,
        metadata: VideoMetadata,
        frames_sampled: int,
        elapsed_seconds: float,
        processing_fps: float,
        frame_results: List[FrameDiagnosticResult],
    ) -> Dict[str, Any]:
        """Aggregate telemetry from frame results into the structured report format."""
        # Vehicle detection counters
        class_breakdown: Dict[str, int] = {}
        category_breakdown: Dict[str, int] = {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "bicycle": 0,
        }
        total_vehicle_detections = 0

        # Plate & OCR telemetry
        total_plate_detections = 0
        vehicles_with_plate = 0
        nonempty_ocr_results = 0
        ocr_confidences: List[float] = []

        # Outcomes
        outcomes_count = {
            "vehicle_only": 0,
            "vehicle_plate": 0,
            "vehicle_plate_ocr": 0,
        }

        # Plate size metrics
        plate_widths: List[float] = []
        plate_heights: List[float] = []
        plate_areas: List[float] = []
        plate_rel_widths: List[float] = []
        plate_rel_areas: List[float] = []

        for f_res in frame_results:
            for v in f_res.vehicles:
                total_vehicle_detections += 1
                raw_cls = str(v.vehicle_class)
                class_breakdown[raw_cls] = class_breakdown.get(raw_cls, 0) + 1

                cat = map_vehicle_class_to_category(raw_cls)
                category_breakdown[cat] = category_breakdown.get(cat, 0) + 1

                outcomes_count[v.outcome] = outcomes_count.get(v.outcome, 0) + 1

                if len(v.plates) > 0:
                    vehicles_with_plate += 1

                for p in v.plates:
                    total_plate_detections += 1
                    plate_widths.append(float(p.width_px))
                    plate_heights.append(float(p.height_px))
                    plate_areas.append(float(p.area_px))
                    plate_rel_widths.append(float(p.rel_width))
                    plate_rel_areas.append(float(p.rel_area))

                    if p.ocr_normalized_text:
                        nonempty_ocr_results += 1
                        if p.ocr_confidence is not None:
                            ocr_confidences.append(float(p.ocr_confidence))

        # Rates & conversion ratios (diagnostic quantities, NOT precision/recall)
        plate_det_rate = (
            round(total_plate_detections / total_vehicle_detections, 4)
            if total_vehicle_detections > 0
            else 0.0
        )
        ocr_nonempty_rate = (
            round(nonempty_ocr_results / total_plate_detections, 4)
            if total_plate_detections > 0
            else 0.0
        )
        mean_ocr_conf = (
            round(float(np.mean(ocr_confidences)), 4)
            if ocr_confidences
            else 0.0
        )

        vehicle_to_plate_rate = (
            round(vehicles_with_plate / total_vehicle_detections, 4)
            if total_vehicle_detections > 0
            else 0.0
        )
        plate_to_ocr_rate = ocr_nonempty_rate

        report: Dict[str, Any] = {
            "video": metadata.to_dict(),
            "output": {
                "annotated_video": (
                    self.annotated_video_path
                    if (self.save_video and self.video_saved)
                    else None
                ),
                "video_saved": bool(self.save_video and self.video_saved),
            },
            "device": {
                "selected": self.display_device,
                "gpu_name": self.gpu_name,
            },
            "processing": {
                "sample_fps": self.sample_fps,
                "frames_sampled": frames_sampled,
                "processing_time_seconds": round(elapsed_seconds, 2),
                "processing_fps": round(processing_fps, 2),
                "device": self.display_device,
                "gpu_name": self.gpu_name,
            },
            "vehicle_detection": {
                "total_vehicle_detections": total_vehicle_detections,
                "car_detections": category_breakdown.get("car", 0),
                "motorcycle_detections": category_breakdown.get("motorcycle", 0),
                "bus_detections": category_breakdown.get("bus", 0),
                "truck_detections": category_breakdown.get("truck", 0),
                "bicycle_detections": category_breakdown.get("bicycle", 0),
                "class_breakdown": dict(sorted(class_breakdown.items())),
                "category_breakdown": dict(sorted(category_breakdown.items())),
            },
            "plate_detection": {
                "vehicle_crops_processed": total_vehicle_detections,
                "plate_detections": total_plate_detections,
                "vehicles_with_plate": vehicles_with_plate,
                "plate_detection_rate_per_vehicle_detection": plate_det_rate,
            },
            "ocr": {
                "nonempty_ocr_results": nonempty_ocr_results,
                "ocr_nonempty_rate": ocr_nonempty_rate,
                "mean_ocr_confidence": mean_ocr_conf,
            },
            "pipeline_outcomes": outcomes_count,
            "conversion_rates": {
                "vehicle_to_plate_rate": vehicle_to_plate_rate,
                "plate_to_ocr_rate": plate_to_ocr_rate,
            },
            "plate_size_analysis": {
                "plate_width_px": calculate_summary_stats(plate_widths),
                "plate_height_px": calculate_summary_stats(plate_heights),
                "plate_area_px": calculate_summary_stats(plate_areas),
                "plate_width_relative": calculate_summary_stats(plate_rel_widths),
                "plate_area_relative": calculate_summary_stats(plate_rel_areas),
            },
            "note": (
                "YOLO11n plate detector trained on IURS-NPDS image data and evaluated on video frames. "
                "These are diagnostic pipeline metrics (NOT precision/recall/accuracy) as generic "
                "video footage has no ground-truth annotations."
            ),
        }

        return report
