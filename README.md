# TRINETRA — AI-Based Video Analytics Platform for Border Surveillance

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![YOLO11](https://img.shields.io/badge/YOLO-v11n-green.svg)](https://github.com/ultralytics/ultralytics)
[![Tests](https://img.shields.io/badge/tests-409%20passed-brightgreen.svg)](#test-suite--verification)

**TRINETRA** is an AI-based intelligent video analytics platform engineered for border surveillance and perimeter security operating over existing CCTV and IP camera infrastructure. It combines deep learning object detection, persistent multi-target tracking, virtual perimeter fencing with temporal debouncing, and an Indian Automatic Number Plate Recognition (ANPR) pipeline to deliver automated spatial sentry capabilities and actionable intrusion alerting.

## Current implementation — November 2026

The implementation now includes bounded RTSP startup/retries and diagnostics,
offline **consented volunteer** face recognition with YuNet/SFace, and explainable
event-driven risk scores. Recognition is optional and unknown identity never raises
risk. In the validated Windows CPU environment, `--device auto` selects CPU.
See the demo guide to check CUDA support in a different environment.

For the same-machine before/after replay, measured stage timings and limits of the local labels, see the [detection and fence audit](docs/DETECTION_AUDIT.md).

For a live browser view of your phone camera, see the [local operator dashboard](docs/DASHBOARD.md).
Start with the [Windows demo guide](docs/DEMO_GUIDE.md) for verified commands,
[architecture](docs/ARCHITECTURE.md), [face enrollment/privacy](docs/FACE_RECOGNITION.md),
[risk rules](docs/RISK_ANALYSIS.md), and [test/benchmark results and feature matrix](docs/SPRINT_STATUS.md).

```powershell
Set-Location D:\Projects\TRINETRA-Miniproject
$py = '.\.venv-demo\Scripts\python.exe'
& $py scripts/check_environment.py
& $py scripts/run_system.py --source 'C:\ConsentedVideos\demo.mp4' --mode unified --device cpu --risk --faces --face-consent --save-video --no-ocr
& $py -m pytest tests -q
```

`run_system.py` unifies recorded video with the live processing engine, including
vehicles/ANPR. `run_video.py` retains its original recorded workflow and accepts
`--faces --face-consent --risk` too. Live input uses `run_live.py` and `RTSP_URL`.
Face/risk outputs are run-local JSONL; enrollment embeddings stay in ignored
`data/faces/`. No real camera or volunteer accuracy results are claimed for this sprint.

---

## Problem Statement & Overview

Border perimeters and secure facilities span vast geographical boundaries that require 24/7 spatial monitoring. Deploying specialized proprietary sensor grids or continuous human patrols across every sector is cost-prohibitive. While optical CCTV and IP cameras are widely deployed, standard surveillance streams lack automated spatial intelligence:
- **High False Alarm Rates**: Environmental motion, shifting shadows, swaying foliage, and animals trigger frequent false alarms in standard motion detectors.
- **Occlusions & Identity Loss**: Intermittent obstacles cause traditional trackers to lose persistent targets, resulting in missed breaches or repeated fragmented alerts.
- **Perspective Distortion**: Simple bounding-box collision detection triggers false alarms when a target's head or torso intersects a fence boundary while their physical ground contact remains outside.
- **Vehicle Intelligence Gaps**: In transit corridors and border gates, security teams require vehicle identification and license plate recognition that functions despite steep camera angles and challenging Indian plate formatting.

**TRINETRA** addresses these operational requirements by converting existing RTSP and recorded video streams into autonomous spatial sentinels.

---

## System Architecture

The video source abstraction is decoupled from perception, tracking, and spatial logic:

```
                           VideoSource Ingestion
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
            Recorded Video Files            Network IP Streams
            (.mp4, .avi, .mkv, .mov)       (rtsp://, rtsps://, http://)
                     │                               │
                     └───────────────┬───────────────┘
                                     ▼
                          Normalized Video Stream
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
          Surveillance Detector               Vehicle Detector
         (Ultralytics YOLO11n)             (UVH-26 / YOLO11 COCO)
                     │                               │
                     ▼                               ▼
             ByteTrack Tracker                 Vehicle Crops
          (Persistent Track IDs)                     │
                     │                               ▼
                     ▼                     YOLO11 Plate Detector
          Polygonal Virtual Fence          (IURS-NPDS fine-tuned)
         (Ground Contact Points)                     │
                     │                               ▼
                     ▼                          EasyOCR Engine
             Intrusion Debounce             (PlateTextNormalizer)
               State Machine                         │
                     │                               ▼
                     ▼                    Track Plate Integrator
             Confirmed Intrusion           (Temporal Aggregation)
                     │                               │
                     └───────────────┬───────────────┘
                                     ▼
                        Output & Telemetry Dispatch
               ┌─────────────────────┼─────────────────────┐
               ▼                     ▼                     ▼
          JSON Events         Annotated Video        Real-Time HUD
      (outputs/events.json) (outputs/result.mp4)   (Live Diagnostic)
```

---

## Core Features & Capabilities

- **Polygonal Virtual Fencing**: Define arbitrary 2D polygon boundaries. Spatial collision evaluates the **bottom-center ground-contact reference point** (`((x1 + x2)/2, y2)`), avoiding false alerts from upper-body camera perspective tilt.
- **Temporal Debounce State Machine**: Confirms breaches only after a target continuously remains inside the restricted zone for a configurable duration (`debounce_seconds`), filtering momentary tracking flickers.
- **Persistent Multi-Target Tracking**: ByteTrack assigns stable IDs across occlusions, maintaining trajectory history buffers for downstream analysis.
- **Two-Stage Indian ANPR Pipeline**:
  - *Vehicle Detection*: Localizes vehicle bounding boxes using fine-grained surveillance models (UVH-26) or COCO categories.
  - *Plate Detection*: YOLO11n fine-tuned on authentic Indian license plates (IURS-NPDS).
  - *Character Recognition*: EasyOCR engine paired with a domain-specific `PlateTextNormalizer` handling Indian plate formats and alphanumeric disambiguation.
  - *Temporal Track Integration*: Aggregates plate readings across consecutive video frames to associate plates with tracked vehicles.
- **Decoupled Stream Ingestion**: Uniform `VideoSource` interface supporting local video files, RTSP/RTSPS cameras, and HTTP MJPEG streams. *(Standard laptop/desktop webcams are rejected by design to prevent non-surveillance usage).*
- **HUD & Continuous Video Export**: Renders a diagnostic Heads-Up Display showing active track counts, FPS, and zone breaches, exporting annotated MP4 video (`outputs/result.mp4`, `outputs/anpr_video/annotated_video.mp4`).
- **Optional Consented Faces**: Offline YuNet/SFace, quality rejection, multi-image volunteer enrollment, deletion, threshold/ambiguity rejection, and track-safe recognition caching.
- **Explainable Risk**: Configurable confirmed-entry, dwell and repeated-entry rules, evidence, cooldown, decay and bounded track lifecycle. Scores are not probabilities.

---

## Version Milestone Summary

| Version | Milestone | Key Capabilities Delivered |
|---|---|---|
| **V0.1** | Foundation Pipeline | Video source abstraction, YOLO11n detection, ByteTrack tracking, virtual fence geometry, debounce state machine, and JSON event logging. |
| **V0.2** | Surveillance Validation | Validation framework, ground-truth evaluation metrics, failure report generation, and telemetry collectors. |
| **V0.3** | Tracking Optimization | Small-object inference scaling (`imgsz=640/960/1280`) and configurable tracking retention buffers (`lost_track_buffer=30/60/90`). |
| **V0.4** | ANPR Prototype | Provider-decoupled ANPR architecture, vehicle cropping, plate detector interface, EasyOCR integration, and Indian text normalizer. |
| **V0.5** | Trained Plate Detector | YOLO11n trained on authentic Indian plates (IURS-NPDS), training pipeline, dataset preparation, and synthetic fixture generation. |
| **V0.5.1** | CCTV Diagnostic | Empirical CCTV degradation diagnostic measuring performance across blur, noise, downsampling, and perspective changes. |
| **V0.5.2** | External Generalization | Cross-dataset generalization evaluation against external Indian plate benchmarks (DataCluster). |
| **V0.5.3** | Generic Video ANPR | Dataset-agnostic video diagnostic pipeline (`run_anpr_video.py`), UVH-26 fine-grained vehicle detector, and multi-frame track integrator. |
| **V0.5.4** | Annotated Video Export | Continuous annotated MP4 video export with real-time HUD telemetry overlay and VideoWriter lifecycle management. |

---

## Technology Stack

- **Language**: Python 3.11+
- **Computer Vision**: OpenCV (`opencv-python`), Supervision (`supervision`)
- **Deep Learning Framework**: Ultralytics YOLO (`ultralytics`), PyTorch (`torch`)
- **Multi-Object Tracking**: ByteTrack (via Supervision / Ultralytics)
- **Optical Character Recognition**: EasyOCR (`easyocr`)
- **Configuration & Testing**: PyYAML (`pyyaml`), PyTest (`pytest`)

---

## Project Structure

```
TRINETRA-Miniproject/
├── trinetra/                 # Core Python package
│   ├── config.yaml           # Central system configuration
│   ├── ingestion/            # VideoSource abstractions (File, RTSP, HTTP)
│   ├── perception/           # YOLO detector & ByteTrack tracker
│   ├── zones/                # Polygonal virtual fences & ground reference geometry
│   ├── events/               # Intrusion state machine & JSON event logging
│   ├── engine/               # Surveillance pipeline orchestrator & HUD renderer
│   ├── anpr/                 # Two-stage ANPR pipeline
│   │   ├── plate_detector.py # Ultralytics plate detector integration
│   │   ├── ocr.py            # EasyOCR provider implementation
│   │   ├── normalizer.py     # Indian plate text normalizer & regex heuristics
│   │   ├── track_integrator.py # Multi-frame vehicle track & plate temporal integrator
│   │   └── video_diagnostic.py # Video ANPR diagnostic & annotated export pipeline
│   └── evaluation/           # Ground-truth evaluation, metadata, & telemetry
├── configs/                  # Training configurations (anpr_train.yaml)
├── models/                   # Model weight directories (.gitkeep placeholders)
│   ├── detection/            # General object detector (yolo11n.pt)
│   ├── anpr/                 # Plate detector (plate_detector.pt)
│   └── vehicle/              # Fine-grained vehicle weights
├── data/                     # Surveillance inputs & dataset directories (.gitkeep)
│   ├── raw/                  # Video inputs
│   ├── annotations/          # Event ground-truth files
│   └── anpr/fixtures/        # Synthetic test fixtures generator
├── outputs/                  # Runtime event logs, videos, and diagnostic reports
├── scripts/                  # CLI utilities for surveillance, ANPR, and evaluation
│   ├── run_video.py          # Main surveillance & virtual fence entrypoint
│   ├── run_anpr_video.py     # Video ANPR diagnostic & annotated video CLI
│   ├── run_anpr.py           # Single-image / directory ANPR CLI
│   ├── evaluate_anpr.py      # Plate detection & OCR evaluation script
│   ├── train_anpr.py         # Plate detector fine-tuning script
│   ├── prepare_anpr_dataset.py # IURS COCO-to-YOLO conversion script
│   └── create_test_video.py  # Synthetic surveillance test video generator
└── tests/                    # Automated test suite (215 tests, 100% passing)
```

---

## Installation & Environment Setup

### Prerequisites
- Python 3.11 or higher
- NVIDIA CUDA-compatible GPU (recommended for real-time video; CPU execution is fully supported)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/parikshiths27/Trinetra.git
cd Trinetra

pip install -r requirements.txt
```

### 2. Model Setup
- **Surveillance Detector**: On first execution, YOLO11n weights automatically download from Ultralytics to `models/detection/yolo11n.pt`.
- **ANPR Plate Detector**: Place trained plate detection weights at `models/anpr/plate_detector.pt`.
- **Vehicle Detector (Optional)**: Fine-grained vehicle weights can be placed at `models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt`.

---

## Usage Guide

For the bounded RTSP surveillance, vehicle/ANPR, and unified live workflows, see
[Live surveillance integration](docs/LIVE_SURVEILLANCE.md). The live runner uses
the selected Python environment for inference. Set `--preview-python` to a
working interpreter with GUI-enabled OpenCV if you use preview.
Optional `--save-video` records timestamp-paced annotated MP4 output in each unique
live run folder; recording is disabled by default and independent of `--preview`.

**Virtual fencing is now opt-in.** With no zone, recorded, live and experiment
runners use detection-only (tracking, annotated output and telemetry continue).
Use the [visual zone-selection workflow](docs/VIRTUAL_FENCING.md) to save a polygon
for a particular video or fixed camera. Polygon commands require `--camera-fixed`.
Physical-camera AI validation and live performance measurements are pending.

### 1. Perimeter Surveillance & Virtual Fencing

Run intrusion detection on a recorded video:
```bash
python scripts/run_video.py --source data/raw/surveillance_sample.mp4
```

Monitor a live IP CCTV camera (RTSP stream):
```bash
python scripts/run_video.py --source "rtsp://camera.example.invalid:554/live/ch0"
```

Custom polygon boundary and execution flags:
```bash
python scripts/run_video.py \
    --source data/raw/surveillance_sample.mp4 \
    --zone "[[100, 200], [1100, 200], [1100, 700], [100, 700]]" \
    --camera-fixed \
    --debounce 1.5 \
    --confidence 0.35 \
    --output outputs/result.mp4 \
    --events-output outputs/events.json \
    --no-display
```

### 2. Video ANPR & License Plate Recognition

Run the ANPR diagnostic pipeline on surveillance video with continuous annotated MP4 export:
```bash
python scripts/run_anpr_video.py \
    --source data/raw/traffic_gate.mp4 \
    --save-video \
    --save-visualizations \
    --sample-fps 2.0
```

Run ANPR on static images:
```bash
python scripts/run_anpr.py --source data/anpr/sample_vehicle.jpg --output-dir outputs/anpr
```

Evaluate plate detector against benchmark annotations:
```bash
python scripts/evaluate_anpr.py --dataset-dir data/anpr/iurs_yolo --weights models/anpr/plate_detector.pt
```

---

## Configuration Reference

Default settings are configured via [`trinetra/config.yaml`](trinetra/config.yaml):

```yaml
model:
  path: "models/detection/yolo11n.pt"
  confidence: 0.35
  device: "auto"              # "auto", "cuda", or "cpu"
  imgsz: 640                  # Inference resolution (640, 960, 1280)
  target_classes: ["person", "car", "motorcycle", "bus", "truck"]

tracker:
  track_activation_threshold: 0.25
  lost_track_buffer: 30       # Frames lost track remains active (30 ≈ 1.25s at 24 FPS)
  minimum_matching_threshold: 0.8

# No default zone. Use --zone-config or --zone plus --camera-fixed.

event:
  debounce_seconds: 1.2       # Required duration inside zone before alert trigger
  stale_track_timeout: 30     # Frame timeout before unobserved tracks are purged
  trajectory_history_len: 15  # Rolling trajectory coordinate buffer

output:
  video_path: "outputs/result.mp4"
  events_path: "outputs/events.json"
```

---

## Structured Event Telemetry

Confirmed perimeter intrusions produce clean, structured event records in `outputs/events.json`:

```json
[
  {
    "event_type": "INTRUSION",
    "track_id": 7,
    "object_class": "person",
    "confidence": 0.882,
    "frame_number": 142,
    "timestamp": "2026-10-09T14:22:19.868651+00:00",
    "video_time_sec": 5.68
  }
]
```

---

## Evaluation Results & Qualifications

### Static Benchmark Evaluation
- **Dataset**: IURS-NPDS (Indian Number Plate Dataset, 19,309 images).
- **Plate Detection**: Fine-tuned YOLO11n evaluated on 802 held-out test images achieved high plate recall across standard vehicle classes.
- **External Generalization**: Evaluated on the DataCluster Indian Number Plate test split to quantify cross-dataset domain shifts.

### Video Diagnostic Conversion Rates
Surveillance footage in the wild (e.g., CCTV gate recordings) lacks ground-truth plate annotations. The video diagnostic pipeline (`scripts/run_anpr_video.py`) measures empirical **conversion rates** across pipeline stages:
$$\text{Vehicle Detection} \xrightarrow{\text{plate conversion}} \text{Plate Detection} \xrightarrow{\text{OCR conversion}} \text{Recognized Text}$$
Diagnostic logs report conversion efficiency and plate pixel area distribution rather than ground-truth precision/recall.

> [!NOTE]
> **Operational Qualification**: TRINETRA is an applied computer vision research prototype evaluated on recorded benchmark datasets and laboratory CCTV feeds. It has not been certified or field-deployed in active military or international border operational sectors.

---

## Known Limitations

1. **Camera Angles & Distance**: Extreme steep overhead CCTV angles and small plate resolutions (< 30 pixels height) significantly degrade OCR character legibility.
2. **Environmental Conditions**: Heavy rain, fog, lens glare, and low-light night scenes require illumination or infrared/thermal imagery.
3. **Plate Variations**: Non-standard typography, regional script plates, stacked numbers, and damaged plates can lead to partial OCR misreads.
4. **Single-Camera Scope**: Current tracking is single-camera; multi-camera cross-network re-identification (ReID) is not yet supported.

---

## Privacy, Security & Ethical Considerations

- **Opt-in Consented Recognition**: Face recognition is disabled by default and restricted to explicitly enrolled volunteers in controlled tests. No scraped database, public watchlist, demographic inference or unknown-identity risk penalty is implemented. See the [privacy and retention guide](docs/FACE_RECOGNITION.md).
- **Webcam Exclusion Policy**: Ingestion explicitly rejects desktop and laptop webcams (`0`, `1`, `/dev/video0`) to prevent unauthorized personal camera access and ensure operation only on designated CCTV/IP video sources.
- **Data Governance**: Surveillance recordings, vehicle crops, and event logs should be protected under organizational data protection standards and applicable surveillance regulations.
- **Credential Hygiene**: RTSP camera stream URLs with embedded authentication credentials must never be committed to source control; use environment variables or local configurations.

---

## Test Suite & Verification

The Windows CPU validation on 20 November 2026 passed **409 tests**. See
[the previous implementation sprint](docs/SPRINT_STATUS.md) for earlier
measurements and reliability checks.

```bash
python -m pytest tests -q
```

```
409 passed
```

The test suite validates:
- Polygonal geometry, Ray-Casting containment, and ground-contact reference points (`test_virtual_fence.py`).
- Intrusion state machine, temporal debouncing, and event logging (`test_event_logger.py`).
- Video source ingestion abstraction and explicit webcam rejection (`test_ingestion.py`).
- Ground-truth evaluation matching and telemetry collection (`test_evaluation.py`).
- Small-object resolution experiments and tracker buffers (`test_v03_experiments.py`).
- Plate detection clamping, normalizer regex rules, OCR providers, and processor (`test_anpr_*.py`).
- Video ANPR pipeline, multi-frame track integration, and annotated video export (`test_v053_anpr_video.py`, `test_v054_annotated_video.py`).
- Slow RTSP startup, first-frame/read deadlines, retries, worker crashes and cleanup (`test_capture_reliability.py`).
- Consent, gallery persistence/deletion, rejection, association and identity lifecycle (`test_faces.py`).
- Deterministic risk and recorded/live module integration (`test_risk.py`, `test_security_integration.py`).

---

## Future Roadmap

- [ ] **Multi-Camera Hand-off**: Cross-camera target association and global re-identification (ReID).
- [ ] **Sensor Fusion**: Thermal (FLIR) and infrared spectrum integration for zero-light perimeter monitoring.
- [ ] **Edge Hardware Acceleration**: Exporting optimized engines for TensorRT, ONNX Runtime, and OpenVINO for deployment on NVIDIA Jetson and edge gateway appliances.
- [ ] **Temporal OCR Voting**: Multi-frame consensus voting across track histories to resolve character ambiguities on moving vehicles.

---

## Licensing & Third-Party Notices

This checkout contains no project `LICENSE` file; the previous MIT link was unresolved.
The intended project license should be confirmed before redistribution.

Third-party dependencies and models are subject to their respective upstream licenses:
- **Ultralytics YOLO**: Licensed under AGPL-3.0 (commercial licensing available from Ultralytics).
- **EasyOCR**: Licensed under Apache-2.0.
- **OpenCV**: Licensed under Apache-2.0.
- **YuNet / SFace**: MIT / Apache-2.0 respectively; exact model sizes, checksums and upstream links are documented in the [face guide](docs/FACE_RECOGNITION.md).
- **UVH-26, plate checkpoints and datasets**: Retain their original provenance and terms. Their dataset/model licenses were not reverified in this sprint; code licenses do not establish model/data rights.
