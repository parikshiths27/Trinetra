# TRINETRA — AI-Based Intelligent Video Analytics Platform for Border Surveillance


[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![YOLO11](https://img.shields.io/badge/YOLO-v11n-green.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

TRINETRA is an AI-based intelligent video analytics platform engineered for border surveillance environments operating over existing CCTV and IP camera infrastructure.

---

## 1. Overview

Border surveillance environments demand round-the-clock spatial monitoring across vast perimeters without relying on costly proprietary sensor hardware. TRINETRA transforms existing optical and IP CCTV camera streams into intelligent spatial sentinels. By combining cutting-edge deep learning object detection, multi-target tracking, and virtual perimeter fencing, TRINETRA automates the detection of unauthorized breaches while preventing false alarms.

---

## 2. V0.1 Scope & Non-Goals

### What V0.1 Implements
TRINETRA V0.1 implements the complete, robust end-to-end computer vision perception and event pipeline:
- **Video Source Decoupling**: Generic `VideoSource` abstraction.
- **Dual Stream Ingestion**: Recorded video files (`.mp4`, `.avi`, etc.) and Network IP streams (`rtsp://`, `rtsps://`, `http://`, `https://` MJPEG/phone streams).
- **YOLO Detection**: Ultralytics YOLO11n object detector filtering relevant surveillance classes (person, vehicle, and animal categories).
- **Persistent Tracking**: ByteTrack multi-object tracking assigning persistent IDs across occlusions and motion.
- **Virtual Fencing**: Configurable polygonal restricted zones using bottom-center ground-contact reference points.
- **Intrusion State Machine**: Debounced `OUTSIDE` ↔ `INSIDE` spatial state transitions with configurable temporal confirmation.
- **Forward Instrumentation**: Per-track rolling trajectory buffers for downstream kinematic analysis.
- **Event Logging**: Clean JSON event serialization to `outputs/events.json`.
- **Annotated HUD Output**: Annotated video export (`outputs/result.mp4`) and optional live GUI display window.

### What V0.1 Intentionally Excludes (Non-Goals)
To maintain an airtight, production-grade foundation, V0.1 deliberately **does not** include:
- **Webcam / Laptop-camera inputs**: *Intentionally rejected with an explicit error.*
- **ANPR (Automatic Number Plate Recognition)**
- **Face recognition & Face watchlists**
- **Advanced vehicle attribute classification**
- **Night-time infrared/thermal sensor pipelines**
- **Suspicious activity classification & Complex loitering**
- **Risk scoring & Multi-camera orchestration**
- **PostgreSQL / Redis / Celery / WebSockets / React UI**

The code is strictly modular: future modules can plug into the existing perception and event layers without redesigning the core engine.

---

## 3. Architecture

The fundamental architectural principle in TRINETRA is: **the video source is strictly decoupled from the computer vision pipeline**.

```
                   VideoSource Abstraction
                              │
               ┌──────────────┴──────────────┐
               │                             │
       Recorded File (MP4)         Network Stream (RTSP / HTTP)
               │                             │
               └──────────────┬──────────────┘
                              │
                       Frame Ingestion
                              │
                     YOLO Object Detection
                              │
                      ByteTrack Tracking
                              │
                   Virtual Fence / Polygonal Zone
                              │
                   Intrusion State Machine
               (Time-Based Temporal Debounce)
                              │
                       Intrusion Event
                              │
               ┌──────────────┴──────────────┐
               │                             │
        JSON Event Log               Annotated Output
     (outputs/events.json)    (outputs/result.mp4 / Live GUI)
```

---

## 4. Supported Video Sources

TRINETRA V0.1 supports exactly two categories of video input:

1. **Recorded Video Files**: `.mp4`, `.avi`, `.mkv`, `.mov`
2. **Network Camera Streams**:
   - RTSP streams: `rtsp://<camera-ip>:<port>/<stream>`
   - RTSPS secure streams: `rtsps://<camera-ip>:<port>/<stream>`
   - HTTP/HTTPS MJPEG streams (e.g., Android IP Camera apps): `http://<ip>:<port>/video`

> [!CAUTION]
> **Webcam input is intentionally not supported in V0.1.** Passing camera indices (`0`, `1`) or device paths (`/dev/video0`) will be explicitly rejected by the ingestion layer.

---

## 5. Installation & Environment Setup

### Prerequisites
- Python 3.11+
- CUDA-compatible GPU (recommended, but CPU is fully supported)

### Install Dependencies
```bash
git clone https://github.com/parikshiths27/Trinetra.git
cd Trinetra

# Install required Python packages
pip install -r requirements.txt
```

---

## 6. Model Setup

TRINETRA V0.1 uses **YOLO11n** (`models/detection/yolo11n.pt`).

If the model weights are not present locally at `models/detection/yolo11n.pt`, TRINETRA will automatically download the pretrained weights from Ultralytics on first run and cache them in `models/detection/yolo11n.pt`.

To manually download weights:
```bash
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -c "import shutil, os; os.makedirs('models/detection', exist_ok=True); shutil.move('yolo11n.pt', 'models/detection/yolo11n.pt')"
```

---

## 7. MP4 File Usage

To process a recorded video file:

```bash
python scripts/run_video.py --source data/raw/test.mp4
```

### Optional Arguments
```bash
python scripts/run_video.py \
    --source data/raw/test.mp4 \
    --model models/detection/yolo11n.pt \
    --confidence 0.35 \
    --debounce 1.2 \
    --output outputs/result.mp4 \
    --events-output outputs/events.json \
    --no-display
```

---

## 8. RTSP / Network Stream Usage

To monitor a live CCTV IP camera or mobile IP camera:

```bash
# RTSP Camera:
python scripts/run_video.py --source "rtsp://192.168.1.100:554/live/ch0"

# Phone IP Camera (HTTP MJPEG):
python scripts/run_video.py --source "http://192.168.1.50:8080/video"
```

In stream mode, TRINETRA displays a live annotated GUI window with real-time telemetry and intrusion warnings. Press **`q`** in the window to cleanly terminate the stream.

To run headlessly without a GUI display:
```bash
python scripts/run_video.py --source "rtsp://192.168.1.100:554/live/ch0" --no-display
```

---

## 9. Virtual Fence Configuration

Restricted zones are defined as 2D polygonal vertices. Objects are evaluated using their **bottom-center** bounding box coordinates (`((x1 + x2) / 2, y2)`), which aligns with the physical ground contact point (feet or vehicle wheels).

### Specifying via CLI
Pass a JSON coordinate string or path to a JSON file:
```bash
python scripts/run_video.py \
    --source data/raw/test.mp4 \
    --zone "[[200, 200], [1080, 200], [1080, 650], [200, 650]]"
```

### Configuring via `trinetra/config.yaml`
Edit `trinetra/config.yaml`:
```yaml
zone:
  polygon:
    - [200, 200]
    - [1080, 200]
    - [1080, 650]
    - [200, 650]
```

---

## 10. Event Logging & Debouncing

### Temporal Confirmation (Debouncing)
To prevent noise-induced flickering from triggering false intrusion alarms, TRINETRA requires an object to remain inside the zone for a continuous time window (`debounce_seconds`, default: `1.2s`). At runtime, the required frame threshold is computed as:
$$\text{frames\_required} = \max(1, \text{round}(\text{fps} \times \text{debounce\_seconds}))$$

If a target leaves the zone before reaching the threshold, its confirmation counter immediately resets to zero, preventing carryover into subsequent entries.

### Event Log (`outputs/events.json`)
Once confirmed, an intrusion produces a single event (no duplicate events while remaining inside):
```json
[
  {
    "event_type": "INTRUSION",
    "track_id": 1,
    "object_class": "person",
    "confidence": 0.828,
    "frame_number": 65,
    "timestamp": "2026-09-23T14:22:19.868651+00:00",
    "video_time_sec": 2.6
  }
]
```

---

## 11. Performance Telemetry

At the conclusion of processing a file, TRINETRA outputs performance metrics:

```
==============================
TRINETRA V0.1
-------------------------
Frames processed: 120
Processing time: 3.98 sec
Average FPS: 30.16
Intrusion events: 2
==============================
```

During live stream execution, current FPS, active track count, and intrusion counts are rendered directly onto the real-time HUD bar.

---

## 12. Project Structure

```
TRINETRA-Miniproject/
│
├── trinetra/
│   ├── __init__.py
│   ├── config.yaml               # Central configuration
│   ├── anpr/                     # ANPR pipeline & integration
│   │   ├── __init__.py
│   │   ├── models.py             # ANPRResult, PlateDetection, PlateCrop, OCRResult
│   │   ├── normalizer.py         # Indian plate text normalization & heuristics
│   │   ├── ocr.py                # EasyOCR provider implementation
│   │   ├── plate_detector.py     # Ultralytics plate detector integration
│   │   ├── processor.py          # Two-stage ANPR pipeline orchestrator
│   │   ├── track_integrator.py   # Multi-frame track & plate temporal integrator
│   │   ├── video_diagnostic.py   # Generic video diagnostic pipeline & HUD generator
│   │   └── providers/
│   │       ├── __init__.py
│   │       ├── detector_provider.py  # Abstract PlateDetector interface
│   │       └── ocr_provider.py       # Abstract OCRProvider interface
│   ├── engine/
│   │   ├── __init__.py
│   │   └── pipeline.py           # Core surveillance pipeline & HUD
│   ├── evaluation/               # Validation & telemetry suite
│   │   ├── __init__.py
│   │   ├── metadata.py           # Video metadata extraction & display
│   │   ├── telemetry.py          # Detection & tracking telemetry collector
│   │   ├── ground_truth.py       # Event-level ground-truth evaluation
│   │   ├── failure_report.py     # Failure report template generator
│   │   └── threshold_experiment.py # Confidence threshold comparison
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── detector.py           # Ultralytics YOLO object detector
│   │   └── tracker.py            # ByteTrack multi-target tracker
│   ├── ingestion/
│   │   ├── __init__.py           # VideoSource factory & webcam check
│   │   ├── base.py               # VideoSource abstract interface
│   │   ├── file_source.py        # OpenCV file video source
│   │   └── rtsp_source.py        # RTSP & HTTP stream video source
│   ├── zones/
│   │   ├── __init__.py
│   │   └── virtual_fence.py      # Polygonal zone & reference points
│   └── events/
│       ├── __init__.py
│       └── event_logger.py       # State machine, debounce & logging
│
├── configs/
│   └── anpr_train.yaml           # Plate detector training configuration
│
├── models/
│   ├── detection/                # Base object detector weights (yolo11n.pt)
│   ├── anpr/                     # Trained plate detector weights (plate_detector.pt)
│   └── vehicle/                  # Fine-grained surveillance vehicle weights
│
├── data/
│   ├── raw/                      # Surveillance video inputs (.gitkeep)
│   ├── processed/                # Preprocessed data directory (.gitkeep)
│   ├── annotations/              # Ground-truth event JSON files (.gitkeep)
│   └── anpr/                     # ANPR data directory (.gitkeep)
│       └── fixtures/
│           └── create_fixtures.py# Synthetic test plate fixture generator
│
├── outputs/                      # Runtime event logs, videos, diagnostic reports
│
├── scripts/
│   ├── run_video.py              # Main surveillance & virtual fence CLI
│   ├── run_anpr.py               # Image-level ANPR CLI entrypoint
│   ├── run_anpr_video.py         # Video ANPR diagnostic & annotated export CLI
│   ├── evaluate_anpr.py          # ANPR detection & OCR evaluation
│   ├── train_anpr.py             # YOLO11n plate detector training script
│   ├── prepare_anpr_dataset.py   # Dataset preparation (IURS COCO to YOLO format)
│   ├── prepare_external_anpr_eval.py # External eval dataset preparation (VOC to YOLO)
│   ├── run_v051_diagnostic.py    # CCTV degradation & diagnostic experiments
│   ├── run_v052_external_eval.py # External cross-dataset generalization evaluation
│   └── create_test_video.py      # Synthetic test video generator
│
├── tests/
│   ├── test_virtual_fence.py     # Geometry and reference point tests
│   ├── test_event_logger.py      # State machine & debouncing tests
│   ├── test_ingestion.py         # Video source & webcam rejection tests
│   ├── test_evaluation.py        # Ground-truth evaluation tests
│   ├── test_v03_experiments.py   # Small-object & tracking experiment tests
│   ├── test_anpr_detector.py     # Plate detection & bbox clamping tests
│   ├── test_anpr_ocr.py          # OCR result model & provider tests
│   ├── test_anpr_normalizer.py   # Plate text normalization tests
│   ├── test_anpr_processor.py    # ANPR processor integration tests
│   ├── test_v05_anpr.py          # V0.5 Real plate detector tests
│   ├── test_v051_diagnostic.py   # V0.5.1 CCTV degradation diagnostic tests
│   ├── test_v052_external_anpr.py# V0.5.2 External generalization tests
│   ├── test_v053_anpr_video.py   # V0.5.3 Generic video diagnostic tests
│   └── test_v054_annotated_video.py # V0.5.4 VideoWriter & annotated export tests
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 13. V0.2 Real-World Surveillance Validation

### Purpose
TRINETRA V0.2 is an **evaluation and validation phase** designed to test the existing V0.1 pipeline on real-world surveillance video footage. V0.2 does not implement new AI modules or fine-tune models. Instead, it measures real-world performance, quantifies system behavior through telemetry, and surfaces genuine failure modes (e.g., small distant objects, perspective shifts, occlusion, lighting changes) before deciding whether domain-specific fine-tuning is required.

> [!IMPORTANT]
> **Data Methodology & No Border-Footage Claims**:
> TRINETRA is evaluated on public surveillance footage (such as the VIRAT dataset) and controlled campus/perimeter environments. Public surveillance footage is **not** actual operational border CCTV footage. TRINETRA utilizes a general-domain pretrained object detector (YOLO11n); it was not trained on operational border CCTV data.

### Supported Inputs
- Real surveillance video recordings (`.mp4`, `.avi`, `.mkv`, `.mov`) placed in `data/raw/`.
- Network camera streams (`rtsp://`, `http://`).

### How to Add a Test Video
To evaluate a new video, place it in `data/raw/`:
```bash
data/raw/
├── test.mp4
├── virat_test.mp4
└── custom_perimeter.mp4
```
Do not commit large video files to Git (covered by `.gitignore`). If a specified video is missing, the system will halt with a clear error message.

### How to Run Evaluation
Run the pipeline with the `--eval` flag:
```bash
# Basic evaluation run (headless)
python scripts/run_video.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --debounce 0.8 \
    --no-display \
    --eval

# Evaluation with confidence threshold comparison experiment
python scripts/run_video.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --debounce 0.8 \
    --no-display \
    --eval \
    --compare-thresholds
```

> [!NOTE]
> **Zone Resolution Dependency**:
> Polygon zone coordinates are pixel-resolution dependent. A zone defined for `1280x720` will not cover the intended physical area in `1920x1080` without adjusting coordinates. For every test video, provide an explicit `--zone` tailored to the video's resolution and surveillance boundary.

### Dedicated Output Structure
For every evaluated video, TRINETRA creates a dedicated directory under `outputs/evaluations/<video_name>/`:
```
outputs/evaluations/virat_test/
├── result.mp4               # Annotated video with HUD overlay
├── events.json              # Full intrusion events log with trajectories
├── metadata.json            # Resolution, FPS, frame count, duration
├── summary.json             # Execution stats, telemetry, and ground-truth comparison
├── failure_notes.md         # Qualitative failure report template and notes
└── threshold_comparison.md  # Confidence sweep comparison table (if requested)
```

#### `metadata.json` Example:
```json
{
  "video": "virat_test.mp4",
  "width": 1280,
  "height": 720,
  "source_fps": 23.97,
  "frame_count": 462,
  "duration_seconds": 19.27
}
```

#### `summary.json` Example:
```json
{
  "frames_processed": 462,
  "processing_time_seconds": 20.39,
  "average_processing_fps": 22.65,
  "intrusion_events": 2,
  "unique_tracks": 33,
  "max_simultaneous_tracks": 5,
  "total_detections": 433,
  "detections_by_class": {
    "person": 433
  }
}
```

### Telemetry Explanation & Critical Rule: Confidence != Accuracy
TRINETRA reports runtime detection, tracking, and event telemetry:
- **Total detections**: Total raw bounding boxes emitted by YOLO.
- **Detections by class**: Breakdown of detections by object category.
- **Unique tracks**: Cumulative count of unique tracker IDs generated by ByteTrack.
- **Maximum simultaneous tracks**: Peak number of active targets tracked in any single frame.
- **Intrusions**: Total confirmed spatial intrusion events.

> [!CAUTION]
> **Detection Confidence is NOT Accuracy**:
> A detector output of `confidence = 0.82` means the model assigns an 82% internal probability to the proposal. It does **not** mean detection accuracy is 82%. Accuracy, precision, recall, and F1-score are **never** calculated or claimed unless ground-truth annotations are provided.

### Ground-Truth Event Comparison
TRINETRA supports optional event-level validation against human ground truth. Place human annotations in `data/annotations/<video_stem>_events.json` or pass via `--ground-truth`:
```json
[
  {
    "event_type": "INTRUSION",
    "start_time_sec": 12.0,
    "end_time_sec": 14.5,
    "object_class": "person"
  }
]
```
When ground truth is present, the pipeline evaluates:
- **True Positive Events (TP)**: Ground-truth intrusions correctly detected within tolerance window.
- **Missed Events (FN)**: Ground-truth intrusions missed by the pipeline.
- **False Events (FP)**: System detected intrusions not matching any ground truth.
- **Event Precision, Recall, and F1-Score**: Labeled strictly as event-level temporal metrics (not frame-level mAP).

If no ground truth is provided, the report explicitly states:
`Ground Truth: NOT AVAILABLE (Accuracy/precision/recall not calculated. Telemetry only)`.

### Controlled Confidence Threshold Experiments
Testing thresholds (0.25, 0.35, 0.45, 0.50) reveals fundamental surveillance trade-offs:
| Confidence | Detections | Intrusions | FPS |
|------------|------------|------------|-----|
| 0.25 | 904 | 3 | 18.5 |
| 0.35 | 433 | 2 | 19.1 |
| 0.45 | 245 | 1 | 23.9 |
| 0.50 | 170 | 1 | 30.5 |

*Higher confidence speeds up inference and reduces false alarms, but drops distant, small-scale targets. Lower confidence increases target recall at the expense of false positives.*

### How to Record Future Custom Footage
When recording custom footage for evaluation:
- Record in permitted, non-border environments (campus perimeters, gate entrances, pathways, boundary fences).
- **Location A**: Fixed elevated surveillance camera showing normal movements, approaching targets, intrusions, exits, multiple people, vehicles, occlusions, and varied distances.
- **Location B**: Different background and angle as an independent evaluation set.
- Optional: Dusk / evening footage to evaluate low-light degradation.
- This footage serves as an end-to-end evaluation benchmark and failure analysis tool, not an automatic training dataset.

### How to Interpret Failure Reports
Each evaluation directory includes `failure_notes.md`. After reviewing the annotated `result.mp4`, the evaluator records qualitative observations regarding:
- Detection drops on small/far objects (< 30px height).
- ByteTrack track fragmentation across temporary occlusions.
- Reference point alignment on non-standard targets.
- Lighting/shadow effects and environmental clutter.

---

## 14. Testing

TRINETRA includes an automated unit test suite. Run tests using `pytest`:

```bash
python -m pytest tests/ -v
```

All **95 unit tests** cover:
- Point strictly inside, outside, and on boundary of polygon zones.
- Reference point computation (bottom-center of bounding boxes).
- Time-based debounce frame computation and confirmation.
- Debounce counter reset upon premature exit and clean re-entry handling.
- Prevention of duplicate intrusion events while remaining inside.
- Per-track trajectory rolling buffers and stale track purging.
- Multi-track independent state isolation.
- Structured JSON event logging.
- VideoSource routing (RTSP, HTTP streams) and strict webcam rejection.
- Video metadata extraction and missing file error handling.
- Telemetry collector accumulation and formatting.
- Event-level ground truth matching (TP, Missed/FN, False/FP, Precision, Recall, F1).
- Missing ground-truth handling and telemetry labeling.
- Failure report template generation.
- Intrusion event trajectory history and reference point preservation.
- **V0.3**: `imgsz` parameter acceptance and coercion in `YOLODetector`.
- **V0.3**: `track_buffer` configurability, `track_buffer` property, `effective_buffer_seconds`.
- **V0.3**: Track lifetime distribution (short/long track counting).
- **V0.3**: Experiment metadata structure and JSON serializability.
- **V0.3**: Comparison output directory and experiment subdirectory existence.
- **V0.4**: Bbox clamping (valid, negative, zero-width/height, inverted, out-of-bounds, boundary).
- **V0.4**: Plate crop extraction (valid, clamped, invalid, source_id preservation, immutability).
- **V0.4**: Multiple plate detection processing.
- **V0.4**: OCR result model construction and defaults.
- **V0.4**: OCR provider abstract interface enforcement.
- **V0.4**: Plate text normalization (Indian plates, case, special chars, unicode, tabs, empty).
- **V0.4**: No aggressive O→0 / I→1 substitution verification.
- **V0.4**: ANPR processor Mode A (standalone) and Mode B (track integration).
- **V0.4**: Track ID propagation.
- **V0.4**: Empty OCR and invalid bbox graceful handling.
- **V0.4**: ANPRResult JSON serialization, round-trip, and list serialization.
- **V0.4**: Visualization annotation and file save.

---

## 15. Current Limitations

1. **Optical-Only Perception**: Does not yet integrate thermal or night-vision radiometric feeds.
2. **Fixed Perspective Homography**: Polygonal zones are defined in image-space coordinates rather than world-space metric planes.
3. **Single Camera Pipeline**: Multi-camera handoff and global tracking are deferred to future releases.
4. **Small/Distant Object Detection**: V0.3 experiments with imgsz scaling; SAHI tiling and model upgrades deferred.
5. **Track Fragmentation**: V0.3 experiments with track-buffer tuning; formal tracking metrics (IDF1, MOTA) require tracking ground truth.

---

## 16. Future Roadmap

- **V0.3** *(completed)*: imgsz scaling + track-buffer tuning for small-object detection and fragmentation reduction.
- **V0.4** *(current)*: ANPR prototype — license plate detection, OCR, and vehicle-track integration interface.
- **V0.5**: SAHI tiling for small-object detection; face recognition prototype.
- **V0.6**: Multi-camera perimeter orchestration and cross-camera track association.
- **V0.7**: Edge-to-cloud telemetry dashboard and remote alert dispatching.

---

## 17. V0.3 — Small-Object & Tracking Optimization

### Why V0.3 Exists

V0.2 real-world validation on a 19-second VIRAT outdoor surveillance clip identified two primary weaknesses:

1. **Small/Distant Object Detection**: Standard 640px inference reduces useful spatial detail. Distant pedestrians may be missed or detected with marginal confidence.
2. **Track Fragmentation**: Temporary missed detections cause ByteTrack IDs to disappear. Reappearing pedestrians may receive new track IDs. V0.2 showed approximately 33 unique tracks for ~4–5 physical persons — a qualitative fragmentation indicator.

V0.3 determines whether these failures can be reduced **without changing model weights**, through inference and tracker configuration alone.

---

### imgsz Experiment

The YOLO inference image size is now fully configurable via `--imgsz`:

```bash
python scripts/run_video.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --debounce 0.8 \
    --imgsz 1280
```

| imgsz | Notes |
|-------|-------|
| 640   | V0.2 baseline. Standard YOLO inference resolution. |
| 960   | Intermediate. Preserves more spatial detail at moderate cost. |
| 1280  | Maximum tested. Best spatial detail; highest computational cost. |

**Key limitations:**
- Larger `imgsz` may preserve more spatial detail but **always increases computational cost** (lower FPS).
- Conclusions based on a 19-second clip are **not definitive**.

---

### Track Buffer Experiment

ByteTrack's `lost_track_buffer` is configurable via `--track-buffer`:

```bash
python scripts/run_video.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --debounce 0.8 \
    --track-buffer 60
```

| track_buffer | At 24 FPS | Notes |
|-------------|-----------|-------|
| 30 frames   | ≈ 1.25 s  | V0.2 baseline |
| 60 frames   | ≈ 2.50 s  | Double the baseline |
| 90 frames   | ≈ 3.75 s  | Triple the baseline |

**`lost_track_buffer` definition:** Number of frames a lost track remains alive in ByteTrack's buffer before permanent removal.

**Key limitations:**
- A larger buffer allows temporarily missed detections to recover their track ID but does **NOT** guarantee correct identity association.
- Track fragmentation (short-lived track ratio) is a **qualitative indicator only**, not a formal MOTA/IDF1 metric.

---

### Confidence Threshold — Held Constant

All V0.3 experiments use `conf=0.35`. V0.2 showed this is the threshold at which the legitimate intrusion (0.478 confidence person) is detected. Confidence threshold investigation requires a larger annotated evaluation set.

---

### Running V0.3 Experiments

```bash
# All 5 experiments:
python scripts/run_v03_experiments.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --debounce 0.8 \
    --save-video

# Single experiment:
python scripts/run_v03_experiments.py \
    --source data/raw/virat_test.mp4 \
    --zone "[[600,50],[1250,50],[1250,715],[600,715]]" \
    --experiment imgsz1280_buffer30
```

Outputs: `outputs/evaluations/virat_test/v03/<experiment>/`

---

### No SAHI, No Model Change, No Fine-tuning

V0.3 is a controlled experiment. Model weights (`yolo11n.pt`), SAHI tiling, model upgrades, and any form of fine-tuning are explicitly excluded. Only after V0.3 results are validated on a larger evaluation set should further changes be considered.

---

## 18. V0.4 — ANPR Prototype (Automatic Number Plate Recognition)

### Purpose

V0.4 implements a modular, independently testable ANPR pipeline capable of:

```
Vehicle image → License plate detection → Plate crop → OCR → Normalized plate text → Structured result
```

Custom CCTV footage is **not yet available**. V0.4 is therefore developed and tested using public/test imagery and modular interfaces. End-to-end validation on deployment-style CCTV footage is planned for a later evaluation phase.

---

### Architecture

```
                  Input Image / Vehicle Crop
                            │
                   ┌────────┴────────┐
                   │                 │
             Mode A: Full      Mode B: Vehicle
             Image (standalone)  Crop (track ID)
                   │                 │
                   └────────┬────────┘
                            │
                  PlateDetector.detect(image)
                    (Ultralytics YOLO backend)
                            │
                  List[PlateDetection]
                    (bbox, confidence)
                            │
                  ANPRProcessor.crop_plate()
                    (clamp bbox, extract crop)
                            │
                    PlateCrop
                            │
                  OCRProvider.read(crop)
                    (EasyOCR backend)
                            │
                    OCRResult
                    (raw_text, confidence)
                            │
                  PlateTextNormalizer.normalize()
                    (uppercase, strip non-alnum)
                            │
                  ANPRResult
                    (source_id, track_id, plate_bbox,
                     raw_text, normalized_text,
                     plate_confidence, ocr_confidence)
```

**Key design decisions:**
- The plate detector is a **separate** YOLO model from the existing YOLO11n general object detector. Vehicle detection and plate detection are distinct components.
- Both the detector and OCR backends are behind abstract interfaces (`PlateDetector`, `OCRProvider`) and can be swapped without modifying the processor.
- The ANPR module is fully independent from the live surveillance pipeline and can be tested in isolation.

---

### Detector

**Backend:** Ultralytics YOLO (`UltralyticsPlateDetector`)

**Model weights:** `models/anpr/plate_detector.pt`

A dedicated YOLO model fine-tuned for license plate detection should be placed at the above path. If the weights file is absent, the detector falls back to `yolov8n.pt` (which will not detect plates without fine-tuning).

**Note:** No model training or fine-tuning is performed in V0.4. A suitable pre-trained plate detection model can be obtained from the Ultralytics community hub or Roboflow.

---

### OCR Provider

**Backend:** EasyOCR (`EasyOCRProvider`)

**Why EasyOCR:**
- Pure Python, pip-installable (`pip install easyocr`)
- Supports English and many Indic scripts
- No system-level dependencies (unlike Tesseract or PaddleOCR system packages)
- Reasonable accuracy for printed alphanumeric text

The OCR provider is behind the `OCRProvider` abstract interface. To swap to PaddleOCR, Tesseract, or a custom model, implement a new provider class.

---

### Installation

```bash
# Install V0.4 dependencies (adds easyocr)
pip install -r requirements.txt

# Generate synthetic test fixtures
python data/anpr/fixtures/create_fixtures.py
```

---

### CLI Usage

```bash
# Process a single image:
python scripts/run_anpr.py --source path/to/vehicle.jpg

# Process a directory of images:
python scripts/run_anpr.py --source path/to/images/

# Save cropped plates and annotated visualization:
python scripts/run_anpr.py \
    --source path/to/image.jpg \
    --save-crops \
    --save-visualization

# Specify output directory:
python scripts/run_anpr.py \
    --source path/to/image.jpg \
    --output-dir outputs/anpr

# Use a custom plate detector model:
python scripts/run_anpr.py \
    --source path/to/image.jpg \
    --detector-model models/anpr/custom_plate.pt
```

**CLI Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | *(required)* | Path to image file or directory |
| `--output-dir` | `outputs/anpr` | Base output directory |
| `--save-crops` | `false` | Save cropped plate images |
| `--save-visualization` | `false` | Save annotated images |
| `--detector-provider` | `ultralytics` | Plate detection backend |
| `--detector-model` | `models/anpr/plate_detector.pt` | Path to detector weights |
| `--ocr-provider` | `easyocr` | OCR backend |

---

### Example Result

```json
{
  "source_id": "test_vehicle_01",
  "frame_id": 0,
  "track_id": 17,
  "plate_bbox": [420, 280, 570, 330],
  "plate_confidence": 0.91,
  "raw_text": "KA 01 AB 1234",
  "normalized_text": "KA01AB1234",
  "ocr_confidence": 0.88
}
```

---

### Vehicle Track Integration (Mode B)

The ANPR module provides a clean interface for associating plate results with existing vehicle tracks from ByteTrack:

```python
from trinetra.anpr.processor import ANPRProcessor

# Process a vehicle crop with its track ID
results = processor.process_vehicle_crop(
    vehicle_image=vehicle_crop,
    track_id=17,
    source_id="stream_01",
    frame_id=500,
)
# result.track_id == 17
```

This does **not** rewrite ByteTrack. It provides a thin integration layer that future versions can extend with multi-frame OCR voting and temporal plate stabilization.

---

### Current Limitations

1. **No dedicated plate model included:** A YOLO model fine-tuned for license plates must be obtained separately and placed at `models/anpr/plate_detector.pt`.
2. **Small plates:** Very small plates (< 20px height) may not be detected or may produce poor OCR results.
3. **Oblique/angled plates:** Plates viewed at steep angles degrade both detection and OCR accuracy.
4. **Motion blur:** Moving vehicles produce blurred plate regions that reduce OCR confidence.
5. **Low light / night:** Dark or poorly lit plates significantly impact readability.
6. **Occlusion:** Partially occluded plates (dirt, other vehicles, stickers) cause OCR failures.
7. **OCR ambiguity:** Characters like O/0, I/1, B/8 are inherently ambiguous without contextual correction rules.
8. **Multiple vehicles:** Dense scenes with overlapping vehicles may miss some plates or associate plates incorrectly.
9. **No multi-frame aggregation:** V0.4 processes each frame independently. Temporal OCR voting (reading the same plate across multiple frames to improve accuracy) is deferred to V0.5+.
10. **No whitelist/blacklist:** Plate matching against known databases is not implemented.
11. **Conservative normalization:** Only uppercase conversion and non-alphanumeric removal. No locale-specific correction rules (e.g., Indian plate format validation).

---

## 19. TRINETRA V0.5 — Real ANPR Plate Detector

### 11.1 Objective
TRINETRA V0.5 transitions the ANPR capability from the V0.4 prototype/placeholder detector to a **real, fully trained YOLO11n license plate detector** fine-tuned on authentic Indian vehicle number plates. The detector is integrated directly into the existing provider architecture (`models/anpr/plate_detector.pt`) and evaluated across held-out benchmark splits and controlled CCTV degradation stress tests.

---

### 11.2 Dataset: IURS-NPDS
The **Indian Number Plate Dataset (IURS) - NPDS** is an open-source dataset curated specifically for Indian road surveillance and automotive computer vision.

- **Storage Location:** `data/anpr/Indian Number Plate Dataset (IURS) - NPDS/IURS Number Plate Dataset.zip`
- **Native Format:** COCO Object Detection (`_annotations.coco.json`)
- **Total Images:** 19,309 images (640x640 resolution)
- **Total Plate Annotations:** 20,597 bounding boxes
- **Classes:** 1 class (`Number-Plate`, mapped to class 0 in YOLO format)
- **Official Splits:**
  - **Train:** 16,896 images | 17,998 annotations
  - **Validation:** 1,611 images | 1,747 annotations
  - **Test (Held-Out):** 802 images | 852 annotations
- **Plates Per Image:**
  - 1 plate: 18,323 images (94.9%)
  - 2 plates: 764 images (4.0%)
  - 3-7 plates: 220 images (1.1%)
  - Background (0 plates): 2 images (<0.01%)

---

### 11.3 Annotation Conversion & Data Quality Validation
The raw dataset is extracted and converted using `scripts/prepare_anpr_dataset.py` into standard YOLO format:

```
data/anpr/iurs_yolo/
  images/ [train, val, test]
  labels/ [train, val, test]
  dataset.yaml
```

**Quality Validation (`outputs/anpr/validation_report.json`):**
- **Validation Status:** `PASSED`
- **Total Valid Boxes:** 20,597 / 20,597 (100%)
- **Invalid / Degenerate Boxes:** 0
- **Subpixel Clamping:** 145 annotations (~0.7%) exhibited minor sub-pixel bounding-box overshoots (<0.5px due to polygon segmentation rounding); these were clamped unambiguously to the `[0, 640]` boundary without discarding objects.

---

### 11.4 CCTV Domain Gap Analysis
An empirical analysis (`scripts/analyze_cctv_domain_gap.py`) quantifies the structural differences between IURS-NPDS training imagery and true perimeter CCTV feeds:

| Dimension | IURS-NPDS Training Data | Uncropped Perimeter CCTV (1080p/4K) | TRINETRA Vehicle Crop |
|---|---|---|---|
| **Capture Type** | Handheld / close-up vehicle photos | Overhead wide-angle surveillance | Zoomed crop of vehicle track |
| **Mean Plate Width** | 125.6 px (19.6% of frame width) | 20–55 px (1.0–3.0% of frame width) | 120–220 px (20–35% of crop width) |
| **Plate Area Share** | Mean 3.56%, Median 1.75% | 0.05% – 0.50% | 2.5% – 6.0% |
| **Plates > 64px Wide**| 73.7% of all dataset plates | Rare without optical zoom | Typical |

> [!IMPORTANT]
> **Architectural Conclusion:** Direct full-frame plate detection on wide-angle CCTV cameras without vehicle cropping causes high miss rates on distant vehicles. TRINETRA's design of **Vehicle Detector → Vehicle Crop → Plate Detector** bridges this scale gap by normalizing plate resolution prior to detection.

---

### 11.5 Training Configuration & Execution
Training is reproducible via `configs/anpr_train.yaml` and executed with `scripts/train_anpr.py`:

```yaml
dataset: data/anpr/iurs_yolo/dataset.yaml
model: models/detection/yolo11n.pt
imgsz: 640
epochs: 10
batch: 16
device: 0  # NVIDIA GeForce RTX 4050 Laptop GPU (CUDA)
seed: 42
patience: 3
workers: 4
```

- **Training Time:** 23.6 minutes (10 epochs on 16,896 train images)
- **Validation Metrics (Val Set):**
  - **mAP@0.50:** 0.9815 (98.15%)
  - **mAP@0.50:0.95:** 0.6903 (69.03%)
  - **Precision:** 0.963
  - **Recall:** 0.963
- **Checkpoint Export:** Best weights automatically exported to `models/anpr/plate_detector.pt`.

---

### 11.6 Held-Out Test Set Performance
Evaluated using `scripts/evaluate_anpr.py` on the **unseen, held-out test split** (802 images, 852 ground-truth plates):

| Metric | Result | Description |
|---|---|---|
| **Precision** | **0.9760** (97.60%) | Low false detection rate |
| **Recall** | **0.9528** (95.28%) | Detected 95.3% of all test plates |
| **F1 Score** | **0.9643** | Harmonic mean of precision & recall |
| **mAP@0.50** | **0.9774** (97.74%) | Mean Average Precision at IoU=0.50 |
| **mAP@0.50:0.95** | **0.6693** (66.93%) | Stricter localization threshold mAP |
| **Inference Latency**| **3.4 ms / image** | Real-time capable (~290 FPS on RTX 4050) |

> [!NOTE]
> mAP@0.50 measures bounding-box detection quality, NOT character-level OCR accuracy.

---

### 11.7 CCTV-Style Robustness Stress Testing
Evaluated with `scripts/test_cctv_robustness.py` on held-out test images subjected to controlled surveillance degradations:

| Degradation Condition | Precision | Recall | F1 Score | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|---|
| **Baseline (Clean)** | 0.9554 | 0.9622 | 0.9588 | **0.9818** | 0.6896 |
| **Low Light (0.35x)** | 0.9624 | 0.9679 | 0.9652 | **0.9863** | 0.6923 |
| **JPEG Compression (Q=15)** | 0.9632 | 0.9679 | 0.9656 | **0.9848** | 0.6838 |
| **Perspective Tilt (15°)** | 0.9269 | 0.9808 | 0.9531 | **0.9849** | 0.6405 |
| **Low Contrast (Haze)** | 0.9688 | 0.9487 | 0.9587 | **0.9824** | 0.6738 |
| **Downscale (Small Plates 0.35x)** | 0.9373 | 0.8718 | 0.9034 | **0.9260** | 0.5693 |
| **Sensor Noise (High ISO)** | 0.9496 | 0.8461 | 0.8949 | **0.9033** | 0.6063 |
| **Gaussian Blur (Out of Focus)** | 0.9694 | 0.8124 | 0.8840 | **0.8685** | 0.6213 |
| **Motion Blur (Fast Vehicles)** | 0.8060 | 0.7459 | 0.7748 | **0.7589** | 0.4489 |

**Observed Failure Modes:**
1. **Motion Blur & Defocus:** The sharpest performance degradation occurred under horizontal motion blur (mAP dropped to 0.7589), where edge contrasts of plate borders become smeared.
2. **Small Scale / Downscaling:** Recall dropped from 96.2% to 87.2% when plates fell below 30 pixels in width.
3. **Resilience to Lighting & Compression:** The detector demonstrated strong invariance to low lighting and RTSP JPEG artifacts, maintaining >0.98 mAP@0.50.

---

### 11.8 Explicit Performance Distinctions
To maintain engineering rigor, TRINETRA explicitly distinguishes:
1. **Dataset Benchmark Performance (97.7% mAP50):** Reflects high detection accuracy on close-up Indian vehicle photographs under normal optics.
2. **CCTV Robustness Performance (75.9% – 98.6% mAP50):** Characterizes sensitivity under synthetic stress degradations (blur, scale, noise).
3. **Real-World CCTV Validation:** Pending deployment on operational CCTV surveillance camera poles; requires two-stage vehicle tracking pipeline.

---

### 11.9 How to Run

#### Run Standalone ANPR with Real Plate Detector:
```bash
# Process single image with plate detection and OCR:
python scripts/run_anpr.py --image path/to/vehicle.jpg --save-crops --save-visualization

# Run detection only (skip OCR):
python scripts/run_anpr.py --image path/to/vehicle.jpg --no-ocr

# Process directory of images:
python scripts/run_anpr.py --source path/to/images/ --output-dir outputs/anpr
```

#### Train Plate Detector from Scratch:
```bash
# Inspect dataset:
python scripts/inspect_anpr_dataset.py

# Convert annotations:
python scripts/prepare_anpr_dataset.py

# Train YOLO11n model:
python scripts/train_anpr.py --config configs/anpr_train.yaml

# Evaluate on test set:
python scripts/evaluate_anpr.py

# Run CCTV stress tests:
python scripts/test_cctv_robustness.py
```

---

### 11.10 Testing Status
```
pytest -q
114 passed in 14.11s (100% passing)
```
- Existing V0.1–V0.4 tests: **95 passed**
- New V0.5 ANPR & Dataset tests: **19 passed**
- Total passing tests: **114 passed (0 failures)**

---

## 20. TRINETRA V0.5.1 — CCTV Diagnostic Evaluation

### 12.1 Purpose
V0.5.1 conducted an empirical diagnostic across the video surveillance pipeline to measure where performance bottlenecks arise:
- Vehicle Detection & Tracking
- Vehicle Cropping & Re-scaling
- Plate Detection
- OCR Recognition

### 12.2 Findings
- Confirmed that real-world CCTV cameras require vehicle track cropping prior to plate detection due to plate size being < 2% of uncropped full-frame images.
- OCR character confusion between visually similar glyphs (e.g. 0/O, 1/I, 8/B) is the primary OCR error source, whereas plate detector localization remains solid.
- Test suite expanded to 134 passing tests.

---

## 21. TRINETRA V0.5.2 — External Generalization Evaluation

### 13.1 External Dataset
**DataCluster Indian Number Plate Sample**
- Location: `data/anpr/indian-number-plates-dataset-Sample/`
- 47 images, 47 Pascal VOC XML annotation files, 52 total ground-truth plate boxes.
- 0 corrupted images, 0 invalid annotations. 20 of 47 files include ground-truth plate text.

### 13.2 Purpose
External generalization evaluation only.
Evaluates how well the IURS-NPDS-trained YOLO11n plate detector (`models/anpr/plate_detector.pt`) generalizes to a small, independently sourced Indian number-plate dataset without domain adaptation.

### 13.3 Training
**NOT USED.**
- The DataCluster 47-image sample was held out strictly for external testing.
- It was NOT used for training, fine-tuning, validation, data augmentation, or model selection.
- The plate detector model was NOT retrained or modified.

### 13.4 External Detection Results
Evaluated on all 47 external images (52 ground-truth plates) using `models/anpr/plate_detector.pt`:

| Metric | Result |
|---|---|
| **Images Evaluated** | 47 |
| **Ground-Truth Plates** | 52 |
| **Total Predictions** | 43 |
| **True Positives** | 37 |
| **False Positives** | 6 |
| **False Negatives** | 15 |
| **Plate Detection Precision** | **0.8605** (86.05%) |
| **Plate Detection Recall** | **0.7115** (71.15%) |
| **Plate Detection F1** | **0.7789** |
| **mAP@0.50** | **0.7165** (71.65%) |
| **mAP@0.50:0.95** | **0.4508** (45.08%) |
| **Mean Inference Latency** | 153.9 ms |

### 13.5 IURS Held-Out Test vs DataCluster External Test Comparison

| Metric | IURS Held-Out Test | DataCluster External | Difference |
|---|---|---|---|
| **Precision** | 0.9760 | 0.8605 | -0.1155 |
| **Recall** | 0.9528 | 0.7115 | -0.2413 |
| **F1 Score** | 0.9643 | 0.7789 | -0.1854 |
| **mAP@0.50** | 0.9774 | 0.7165 | -0.2609 |
| **mAP@0.50:0.95** | 0.6693 | 0.4508 | -0.2185 |

*Descriptive Interpretation:*
- Precision remains high at 86.05%, showing reliable predictions when plates are identified.
- Recall decreased from 95.28% to 71.15%, indicating reduced generalization to external image distributions (e.g. dense parked vehicles, severe shadows, and extreme camera angles). 33% of misses were concentrated in a single multi-vehicle photo (`image_0028`).

### 13.6 OCR Findings
- Evaluated on all 43 detected plate crops using `EasyOCRProvider`.
- Non-empty output rate: **43 / 43 (100.0%)**, mean OCR confidence 0.618.
- Ground truth text was present in 20 of 47 annotations. Observed character confusions: 0/O, 1/I, 3/B, and reading of HSRP "IND" watermark / security features.
- In accordance with evaluation guidelines, registration regex matching is not treated as an accuracy metric.

### 13.7 CCTV Claim Boundary
> [!CAUTION]
> **This experiment does not constitute real CCTV validation.**
> The DataCluster images are handheld, street-level vehicle photographs taken with consumer cameras. Real CCTV performance remains unvalidated until operational surveillance camera feeds containing vehicle tracks are evaluated.

### 13.8 Test Suite Status
```
pytest -q
170 passed in 5.99s (100% passing)
```
- V0.1–V0.5.1 existing tests: **134 passed**
- V0.5.2 external ANPR tests: **36 passed**
- Total passing tests: **170 passed (0 failures)**

---

## 22. TRINETRA V0.5.3 & V0.5.4 — Generic Video ANPR Diagnostic Pipeline & Annotated Video Output

### 14.1 Overview & Objective
TRINETRA V0.5.3 introduces a **dataset-agnostic video diagnostic pipeline** capable of processing arbitrary video streams (VIRAT, CCTV recordings, gate cameras, parking lot recordings, phone surveillance, MP4/AVI/MOV files) without hard-coded assumptions about camera angle, frame rate, resolution, or dataset source.

> [!IMPORTANT]
> **Model / Dataset Distinction:**
> - The YOLO11n plate detector (`models/anpr/plate_detector.pt`) was **trained strictly on static IMAGE data** (IURS-NPDS). It was **NOT trained on video data**.
> - Video processing is an **inference-time wrapper** that samples frames dynamically, extracts vehicle crops via general object detection, and feeds those crops to the image-trained plate detector and OCR engine.
> - Diagnostic metrics report conversion rates (`vehicle -> plate`, `plate -> OCR`), **NOT** precision, recall, or accuracy, as arbitrary surveillance footage lacks ground-truth annotations.

---

### 14.2 Pipeline Architecture

```
Generic Video (MP4 / AVI / MOV)
           │
           ▼
  OpenCV VideoCapture
  (Dynamic metadata: W, H, FPS, frames, duration)
           │
           ▼
    Frame Sampling
  (--sample-fps, default: 2.0 fps)
           │
           ▼
  Vehicle Detection
  (YOLO11n COCO: car, motorcycle, bus, truck, bicycle)
           │
           ▼
    Vehicle Crops
  (Clamped bounding box sub-images)
           │
           ▼
  Plate Detection
  (IURS-trained models/anpr/plate_detector.pt)
           │
           ▼
     Plate Crops
  (Cropped plate regions)
           │
           ▼
     OCR Engine
  (EasyOCR + PlateTextNormalizer)
           │
           ▼
Diagnostic Report & Visualizations
  (outputs/anpr_video/<video_stem>/report.json)
```

---

### 14.3 Usage & CLI Options

The video pipeline is invoked via `scripts/run_anpr_video.py` while preserving `scripts/run_anpr.py` for image-only processing:

```bash
# Basic run on any video file:
python scripts/run_anpr_video.py --source path/to/video.mp4

# Run with visualizations and cropped images saved:
python scripts/run_anpr_video.py \
    --source data/raw/virat_vehicle1.mp4 \
    --output-dir outputs/anpr_video/virat_vehicle1 \
    --save-visualizations \
    --save-crops

# Run with continuous annotated video output and HUD:
python scripts/run_anpr_video.py \
    --source data/raw/virat_vehicle1.mp4 \
    --save-video \
    --save-visualizations \
    --save-crops \
    --device 0

# Run with explicit CPU device:
python scripts/run_anpr_video.py \
    --source data/raw/virat_vehicle1.mp4 \
    --device cpu

# Custom frame sampling rate and limit:
python scripts/run_anpr_video.py \
    --source path/to/cctv_recording.mp4 \
    --sample-fps 1.0 \
    --max-frames 100 \
    --no-ocr
```

**Key Arguments:**
| Argument | Default | Description |
|---|---|---|
| `--source` | *(required)* | Path to arbitrary input video file |
| `--save-video` | `False` | Generate and save continuous annotated MP4 video (`annotated_video.mp4`) with detections and HUD |
| `--device` | `auto` | Inference device: `0`, `cpu`, `cuda:0` (auto-detects CUDA GPU 0 if available, else CPU) |
| `--vehicle-model` | UVH-26 / YOLO11 | Weights path for vehicle detector (defaults to `models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt`) |
| `--vehicle-classes` | *(all)* | Optional list of vehicle classes to filter (supports UVH-26 and COCO taxonomies) |
| `--output-dir` | `outputs/anpr_video/<video_stem>` | Base output directory |
| `--sample-fps` | `2.0` | Target frame sampling rate in frames/sec |
| `--max-frames` | `None` (all) | Maximum number of sampled frames to process |
| `--vehicle-conf`| `0.35` | Vehicle detector confidence threshold |
| `--plate-conf` | `0.25` | Plate detector confidence threshold |
| `--save-visualizations` | `False` | Save annotated frames with vehicle & plate boxes |
| `--save-crops` | `False` | Save cropped vehicle and plate images |
| `--ocr-provider`| `easyocr` | OCR engine (`easyocr` or `none`) |
| `--no-ocr` | `False` | Skip OCR stage entirely |

---

### 14.4 Structured Telemetry (`report.json`)
The script automatically produces `<output_dir>/report.json` detailing:
1. **Output Artifacts:** `annotated_video` path and `video_saved` boolean status.
2. **Device:** Selected device (`cuda:0` or `cpu`) and active GPU model name.
3. **Video Metadata:** Resolution, FPS, total frames, duration.
4. **Processing Stats:** Frames sampled, elapsed time, processing FPS, device information.
5. **Vehicle Detection:** Total vehicle detections, breakdown by class (UVH-26 fine-grained and macro categories).
6. **Plate Detection:** Vehicle crops processed, plate detections, vehicles with at least one plate.
7. **OCR:** Non-empty results count, non-empty rate, mean confidence.
8. **Pipeline Outcomes:**
   - `vehicle_only`: Vehicle detected, no plate detected.
   - `vehicle_plate`: Vehicle detected, plate detected, OCR empty.
   - `vehicle_plate_ocr`: Vehicle detected, plate detected, OCR non-empty.
9. **Plate Size Analysis:** Distribution statistics (min, mean, median, max) for pixel dimensions and relative area against the original frame.

---

### 14.5 Test Suite Status
```
python -m pytest -q
215 passed in 53.03s (100% passing)
```
- Pre-existing tests (V0.1–V0.5.2): **170 passed**
- V0.5.3 video ANPR tests (`tests/test_v053_anpr_video.py`): **30 passed**
- V0.5.4 annotated video tests (`tests/test_v054_annotated_video.py`): **15 passed** (covering VideoWriter lifecycle, error handling, intervening frame detection reuse, HUD rendering, visual hierarchy, and output telemetry)
- Total passing tests: **215 passed (0 failures)**

