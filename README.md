# TRINETRA — AI Video Analytics Platform for Border & Perimeter Surveillance

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![YOLO11](https://img.shields.io/badge/YOLO-v11n-green.svg)](https://github.com/ultralytics/ultralytics)
[![Tests](https://img.shields.io/badge/tests-215%20passed-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**TRINETRA** is an AI-powered intelligent video analytics platform engineered for border security and perimeter surveillance over existing CCTV and IP camera infrastructure. It combines deep learning object detection, persistent multi-target tracking, virtual perimeter fencing, and an Indian Automatic Number Plate Recognition (ANPR) pipeline to deliver real-time spatial awareness and automated intrusion alerting.

---

## Key Features

- **Virtual Perimeter Fencing**: Define arbitrary polygonal restricted zones. Spatial evaluation utilizes ground-contact reference points (`((x1 + x2)/2, y2)`) to avoid false triggers caused by upper-body perspective tilt.
- **Temporal Intrusion State Machine**: Debounces entry/exit events using configurable time windows (`debounce_seconds`), eliminating alarm flickering from momentary occlusions or detection noise.
- **Deep Learning Detection & Tracking**: Ultralytics YOLO11 object detection integrated with ByteTrack multi-object tracking to assign and maintain persistent IDs across occlusions.
- **Two-Stage Indian ANPR Pipeline**:
  - **Stage 1**: Vehicle detection and localized cropping.
  - **Stage 2**: YOLO11 license plate detector fine-tuned on authentic Indian vehicle plates (IURS-NPDS).
  - **Stage 3**: EasyOCR text recognition paired with Indian plate text normalizer and multi-frame track-level temporal integration.
- **Decoupled Stream Ingestion**: Uniform abstraction supporting recorded video files (`.mp4`, `.avi`, `.mkv`), RTSP/RTSPS camera streams, and HTTP/HTTPS MJPEG feeds. *Laptop webcams are explicitly rejected to enforce surveillance standards.*
- **Telemetry & Video Export**: Structured JSON event logs (`outputs/events.json`), diagnostic reports, and continuous annotated video exports with real-time HUD overlays.

---

## Architecture

```
                       Video Source Abstraction
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
         Recorded Files (MP4/AVI)      Network Streams (RTSP/HTTP)
                  │                               │
                  └───────────────┬───────────────┘
                                  ▼
                         Frame Ingestion
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
       General Object Detector         Surveillance Vehicle Detector
             (YOLO11n)                          (UVH-26 / YOLO)
                  │                               │
                  ▼                               ▼
          ByteTrack Tracker                 Vehicle Crops
                  │                               │
                  ▼                               ▼
        Polygonal Virtual Fence          YOLO11 Plate Detector
                  │                               │
                  ▼                               ▼
       Temporal Debounce Machine          EasyOCR + Indian Normalizer
                  │                               │
                  ▼                               ▼
       Intrusion Event Logger            Track Plate Integrator
                  │                               │
                  └───────────────┬───────────────┘
                                  ▼
                    Telemetry & Output Dispatch
            (outputs/events.json · outputs/result.mp4 · HUD)
```

---

## Project Structure

```
TRINETRA-Miniproject/
├── trinetra/                 # Core platform package
│   ├── config.yaml           # Central runtime configuration
│   ├── ingestion/            # VideoSource abstractions (File, RTSP, HTTP)
│   ├── perception/           # YOLO detector & ByteTrack tracker
│   ├── zones/                # Polygonal virtual fences & ground reference points
│   ├── events/               # Intrusion state machine & JSON event logger
│   ├── engine/               # Core surveillance pipeline & HUD renderer
│   ├── anpr/                 # Two-stage ANPR pipeline
│   │   ├── plate_detector.py # YOLO11 plate detector
│   │   ├── ocr.py            # EasyOCR provider
│   │   ├── normalizer.py     # Indian plate format normalizer
│   │   ├── track_integrator.py # Multi-frame plate temporal integrator
│   │   └── video_diagnostic.py # Video ANPR diagnostic pipeline
│   └── evaluation/           # Ground-truth evaluation & telemetry tools
├── configs/                  # Training configurations (anpr_train.yaml)
├── models/                   # Detection and ANPR model weights (.gitkeep)
├── data/                     # Video inputs, datasets, fixtures (.gitkeep)
├── outputs/                  # Event logs, evaluation reports, annotated videos
├── scripts/                  # CLI utilities for surveillance, ANPR, and training
│   ├── run_video.py          # Main surveillance & virtual fence CLI
│   ├── run_anpr_video.py     # Video ANPR diagnostic & annotated video CLI
│   ├── run_anpr.py           # Image ANPR CLI
│   ├── evaluate_anpr.py      # ANPR benchmark & evaluation script
│   └── train_anpr.py         # Plate detector training script
└── tests/                    # 215-test automated unit and integration suite
```

---

## Installation & Setup

### Prerequisites
- **Python 3.11+**
- **CUDA-enabled GPU** (recommended; CPU is fully supported)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/parikshiths27/Trinetra.git
cd Trinetra

pip install -r requirements.txt
```

### 2. Model Weights Setup
- **Surveillance Detector**: YOLO11n weights will automatically download to `models/detection/yolo11n.pt` on first execution.
- **Plate Detector**: Place trained plate detection weights at `models/anpr/plate_detector.pt`.

---

## Usage Guide

### 1. Perimeter Surveillance & Virtual Fencing

Run intrusion detection on a recorded video:
```bash
python scripts/run_video.py --source data/raw/sample.mp4
```

Monitor a live IP camera / RTSP stream:
```bash
python scripts/run_video.py --source "rtsp://192.168.1.100:554/live/ch0"
```

Custom polygon boundary and options:
```bash
python scripts/run_video.py \
    --source data/raw/sample.mp4 \
    --zone "[[100, 200], [1100, 200], [1100, 700], [100, 700]]" \
    --debounce 1.5 \
    --confidence 0.35 \
    --output outputs/result.mp4 \
    --events-output outputs/events.json \
    --no-display
```

### 2. Video ANPR & License Plate Recognition

Run the complete ANPR pipeline on surveillance video with continuous annotated video output:
```bash
python scripts/run_anpr_video.py \
    --source data/raw/traffic.mp4 \
    --save-video \
    --save-visualizations \
    --sample-fps 2.0
```

Run ANPR on static images:
```bash
python scripts/run_anpr.py --source data/anpr/test_car.jpg --output-dir outputs/anpr
```

Evaluate ANPR detector against benchmark annotations:
```bash
python scripts/evaluate_anpr.py --dataset-dir data/anpr/iurs_yolo --weights models/anpr/plate_detector.pt
```

---

## Configuration

All default parameters can be customized via [`trinetra/config.yaml`](trinetra/config.yaml):

```yaml
model:
  path: "models/detection/yolo11n.pt"
  confidence: 0.35
  device: "auto"              # "auto", "cuda", or "cpu"
  imgsz: 640
  target_classes: ["person", "car", "motorcycle", "bus", "truck"]

tracker:
  track_activation_threshold: 0.25
  lost_track_buffer: 30       # Frame tolerance for occluded tracks
  minimum_matching_threshold: 0.8

zone:
  polygon:                    # Default restricted perimeter zone
    - [200, 200]
    - [1080, 200]
    - [1080, 650]
    - [200, 650]

event:
  debounce_seconds: 1.2       # Time target must remain in zone
  stale_track_timeout: 30
  trajectory_history_len: 15

output:
  video_path: "outputs/result.mp4"
  events_path: "outputs/events.json"
```

---

## Event Output Example

Confirmed perimeter intrusions produce structured telemetry saved to `outputs/events.json`:

```json
[
  {
    "event_type": "INTRUSION",
    "track_id": 4,
    "object_class": "person",
    "confidence": 0.874,
    "frame_number": 84,
    "timestamp": "2026-10-09T10:14:22.124810+00:00",
    "video_time_sec": 3.36
  }
]
```

---

## Testing

The platform includes a comprehensive test suite covering geometry, state transitions, ingestion validation, ANPR detection, OCR normalization, and video pipeline lifecycle:

```bash
python -m pytest -q
```

```
215 passed in 53.0s (100% passing)
```

---

## License

This project is licensed under the [MIT License](LICENSE).
