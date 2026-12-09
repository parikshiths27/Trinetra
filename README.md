# TRINETRA — AI-Based Video Analytics for Border Surveillance

## Project Overview

TRINETRA is a Python video-analytics prototype for border and perimeter surveillance using existing CCTV/IP camera streams and recorded video. It detects and tracks objects, evaluates their movement against a camera-specific virtual boundary, records evidence and presents events to a local operator. The project addresses the difficulty of continuously monitoring long perimeters and reviewing relevant footage.

The repository implements a bounded live pipeline, a recorded-video pipeline, optional automatic number plate recognition (ANPR) and consent-based face recognition, and a local multi-camera dashboard. These are development and demonstration capabilities; real-world surveillance accuracy and operational readiness have not been established.

## Key Features

| Area | Implemented capability |
|---|---|
| Ingestion | Recorded video and RTSP/RTSPS sources; bounded live capture, timeouts, retries, health reporting and recovery. |
| Perception | YOLO detection, ByteTrack IDs, configurable confidence and inference size; optional vehicle, plate and OCR processing. |
| Perimeters | Fixed-view polygon zones and dashboard-drawn finite lines; ground-contact points, crossing observations, dwell and evidence-aware event classification. |
| Operations | Four independent dashboard camera slots, annotated MJPEG views, optional recordings, per-camera fence management and local review. |
| Evidence | JSON/JSONL event streams, run summaries, classified-event history, operator acknowledgement, notes and resolution. |
| Optional analysis | Consented offline face enrollment/matching and explainable rule-based risk scoring. |
| Evaluation | Tests, synthetic replay, annotated-event evaluation, ANPR experiments and timing utilities. |

## System Architecture

```mermaid
flowchart LR
    A[Existing CCTV / RTSP sources] --> B[Bounded stream ingestion]
    F[Recorded video] --> B
    B --> C[YOLO object detection]
    C --> D[ByteTrack multi-object tracking]
    D --> E[Perimeter geometry and temporal rules]
    E --> G[JSONL evidence and events]
    G --> H[SQLite history and review]
    H --> I[Local operator dashboard]
    D -. optional .-> J[Vehicle / plate detection and OCR]
    D -. optional .-> K[Consented face matching and risk rules]
    J --> G
    K --> G
    B --> L[Capture health and recovery]
    L --> E
    D --> I
```

The dashboard runs a separate bounded surveillance session for each camera slot. Its browser stream carries annotated JPEG frames. The shared live engine also powers `run_live.py` and `run_system.py`; `run_video.py` retains a separate legacy polygon/event workflow.

## Processing Pipeline

1. A file or network source is opened and decoded. Live capture uses isolated workers, deadlines, bounded retries and frame freshness controls.
2. YOLO returns class-labelled boxes and confidence scores; ByteTrack associates detections over time. Track IDs are local to a camera and tracking epoch.
3. For an active fixed-view fence, the bottom centre of each box is evaluated against polygon or finite-line geometry. Transitions and proximity observations feed the temporal classifier; legacy polygon occupancy also uses a debounce window.
4. Optional modules process vehicle crops for plates/OCR, match consented face embeddings, or score configured risk rules. These modules are separate from the contextual perimeter classifier.
5. Events, evidence and health/status information are written to run-local files. Dashboard perimeter history is indexed in SQLite; an operator can inspect and review it while viewing annotated frames.
6. Gaps, camera interruptions, fence edits and tracking resets can end continuity; the classifier records incomplete evidence rather than assuming what occurred.

## Models and Algorithms

| Model / Algorithm | Type | Purpose | Framework / Implementation | Status |
|---|---|---|---|---|
| YOLO11n | Deep-learning detector | Frame to object boxes, classes and confidence | Ultralytics YOLO / PyTorch; `models/detection/yolo11n.pt` | Implemented; standard pretrained checkpoint, configurable path |
| UVH-26-MV-YOLOv11-S | Deep-learning detector | Frame to fine-grained vehicle boxes/classes | Ultralytics / PyTorch; `models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | Optional pretrained vehicle checkpoint for ANPR |
| YOLO11n plate detector | Deep-learning detector | Vehicle crop to plate boxes/confidence | Ultralytics / PyTorch; `models/anpr/plate_detector.pt` | Optional; training script fine-tunes YOLO11n on prepared IURS-NPDS data; checkpoint provenance must be verified separately |
| EasyOCR | Deep-learning OCR | Plate crop to text and confidence | EasyOCR / PyTorch; cached EasyOCR weights or `--ocr-model-dir` | Optional; live downloads disabled |
| YuNet | Deep-learning face detector | Image/person crop to face boxes and landmarks | OpenCV `FaceDetectorYN`; `models/face/face_detection_yunet_2023mar.onnx` | Optional pretrained ONNX model |
| SFace | Deep-learning face recognition | Aligned face to embedding; compare with enrolled embeddings | OpenCV `FaceRecognizerSF`; `models/face/face_recognition_sface_2021dec.onnx` | Optional pretrained ONNX model; explicit consent required |
| ByteTrack | Multi-object tracking | Detection boxes to associated track IDs | `supervision.ByteTrack` | Implemented |
| Polygon and finite-line geometry | Conventional computer vision | Ground-point containment, distance and side/segment transitions | OpenCV and geometric calculations | Implemented; fixed camera required |
| Temporal perimeter classifier | Rule-based state machine | Track observations to crossing, retreat, loitering and incomplete-evidence events | `trinetra/events/perimeter.py` | Implemented in shared live engine |
| Occupancy debounce and risk rules | Rule-based | Confirm sustained polygon occupancy; produce explainable priority scores | Event logger and configurable risk engine | Implemented; risk is optional and not a probability |
| Plate normalization and track integration | Rule-based | Normalize candidate Indian plate text and associate readings with tracks | Regex/character heuristics and temporal aggregation | Optional ANPR processing |

Model files present in a local checkout may be ignored by Git and are not guaranteed to accompany a clone. The standalone plate detector can fall back to generic `yolov8n.pt` when plate weights are missing; that fallback is not a trained plate detector. Live and unified runners instead check for their required local checkpoints. Face ONNX files run through OpenCV, not ONNX Runtime; the environment checker can report ONNX Runtime if separately installed. Training, synthetic benchmarks and evaluation scripts are utilities, not additional live models. No separate action-recognition, re-identification or learned event-classification model is implemented.

## Perimeter Event Intelligence

The shared live engine classifies observations for one active fence per camera. Distances are measured in decoded-frame pixels. A polygon transition uses exterior/interior; a finite line uses its ordered sides, not geographic direction.

| Classification | Generation condition |
|---|---|
| `CONFIRMED_CROSSING` | A valid line or polygon transition reaches the opposite strict side for the configured number of consecutive observations without disqualifying quality flags. |
| `APPROACH_AND_RETREAT` | Distance decreases by at least one fifth of the proximity radius, then the track leaves the band on its entry side without a transition. |
| `LOITERING_NEAR_PERIMETER` | A continuous proximity visit reaches the dwell threshold; emitted once per visit. |
| `POSSIBLE_CROSSING_UNCERTAIN` | A transition has quality flags, reverses before confirmation, or ends incomplete; a very close approach that loses continuity may also qualify. |
| `TRACK_LOST_NEAR_PERIMETER` | A track disappears during a proximity visit and the loss is not classified as a possible crossing. |
| `CAMERA_UNAVAILABLE_DURING_EVENT` | Capture interruption affects an active proximity visit or pending transition; affected tracks can be combined into one incident. |

Track loss concerns one object's missing observations; camera unavailability concerns the source and can affect multiple tracks. Skipped frames, observation gaps or an incomplete transition can make a crossing uncertain without proving either an outage or occlusion. Records include timelines, continuity and missing-evidence explanations. A track first seen inside a polygon may trigger legacy debounced occupancy but does not establish an observed crossing. See [perimeter intelligence](docs/PERIMETER_INTELLIGENCE.md) for details.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python; JavaScript, HTML and CSS for the dashboard |
| ML and computer vision | Ultralytics, PyTorch, OpenCV, Supervision, NumPy, EasyOCR |
| Backend | Python standard-library HTTP server and worker processes |
| Frontend | Browser JavaScript, HTML and CSS |
| Persistence | JSON, JSONL and SQLite |
| Video streaming | OpenCV video capture, RTSP/RTSPS and browser MJPEG |
| Testing and tooling | pytest, PyYAML, dataset preparation, training, replay and benchmark scripts |

## Repository Structure

```text
trinetra/
  config.yaml             Detection, tracker and legacy event defaults
  ingestion/              File and live video sources, capture and recording
  perception/             YOLO detector and ByteTrack wrapper
  zones/                  Fence geometry and source-bound profiles
  events/                 Legacy logging and contextual perimeter events
  engine/                 Recorded/live orchestration and optional security modules
  anpr/                   Plate detection, OCR and integration
  faces/                  Face backend, enrollment gallery and matching
  risk/                   Rule-based risk scoring
  dashboard/              Local HTTP server, review, fences and browser assets
  evaluation/             Metrics, telemetry and perimeter replay
scripts/                  Runners, setup, training and evaluation tools
configs/                  Zone profiles, risk rules and ANPR training settings
models/                   Local checkpoint locations
data/                    Input and dataset locations
outputs/                  Generated results
tests/                   Automated tests
docs/                    Existing detailed guides
requirements.txt          General dependencies
requirements-demo.txt     Pinned demonstration environment dependencies
```

## Installation and Setup

The examples use PowerShell from the repository root. Python 3.11 is used by the project's demo environment; install Git and a Python environment capable of running the dependencies. A reachable RTSP/RTSPS source is needed for live camera use. CPU is supported; accelerator support depends on the installed PyTorch build.

```powershell
git clone https://github.com/parikshiths27/Trinetra.git
Set-Location Trinetra
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

Place the checkpoints needed by the selected mode at the paths in the model table. In particular, dashboard surveillance requires `models/detection/yolo11n.pt`; unified/ANPR live mode additionally requires the vehicle and plate checkpoints. The ordinary detector can attempt an Ultralytics download when missing, but the bounded live runners require local files and disable automatic downloads. For optional faces, download the two OpenCV models with:

```powershell
.\.venv\Scripts\python.exe scripts/setup_face_models.py --download
```

EasyOCR may require its own cached weights; use `--ocr-model-dir` for an existing model directory or `--no-ocr`. `requirements-demo.txt` describes a separate pinned demo setup; consult the [demo guide](docs/DEMO_GUIDE.md) before installing it.

## Running the Application

Start the loopback-only dashboard and open **http://127.0.0.1:8765/**:

```powershell
.\.venv\Scripts\python.exe scripts/run_dashboard.py
```

Enter a camera's RTSP/RTSPS address in its dashboard slot and connect. Camera 1 can instead inherit `RTSP_URL` from the server environment. Slots 2–4 accept their own addresses. Each session defaults to a maximum of 300 seconds and uses CPU; use `--seconds 30`, `--port 8765` or `--no-risk` as needed. Connect a fixed camera before drawing and activating a line or polygon. Stop the server with Ctrl+C. See the [dashboard guide](docs/DASHBOARD.md).

For a bounded live run or a recorded file using the shared engine:

```powershell
$env:RTSP_URL = 'rtsp://camera-host:554/stream'
.\.venv\Scripts\python.exe scripts/run_live.py --mode surveillance --device cpu --seconds 30
.\.venv\Scripts\python.exe scripts/run_system.py --source 'C:\Videos\sample.mp4' --mode surveillance --device cpu
```

Replace example paths and addresses with real sources. Use `--help` on each runner for its options. RTSP credentials should be handled as sensitive data.

## Configuration

| Setting | Default / use |
|---|---|
| `trinetra/config.yaml` | Defaults for the legacy recorded runner: model path, confidence `0.35`, image size `640`, target classes, tracker and output settings. |
| `--zone`, `--zone-config`, `--camera-id`, `--camera-fixed` | Live/shared polygon configuration. `--zone` uses normalized coordinates; profiles bind a polygon to a video or camera. No zone means detection-only. Dashboard supports saved lines and polygons. |
| `--confidence`, `--vehicle-conf`, `--plate-conf` | Live detection thresholds: `0.35`, `0.35`, `0.25`. |
| `--track-buffer`, `--debounce`, `--max-gap` | Live tracker retention (30 frames), legacy occupancy confirmation (1.2 s), and observation-gap reset (1 s). |
| Fence `perimeter.proximity_px` | Default 24 pixels; allowed 1–512. |
| Fence `perimeter.loiter_seconds` | Default 10 seconds; allowed 0.1–3600. |
| Fence `perimeter.confirmation_observations` | Default 2; allowed 1–30 whole observations. |
| Fence `perimeter.loss_timeout_seconds` | Default 1 second; allowed 0.1–60. |
| `--open-timeout-ms`, `--read-timeout-ms`, `--first-frame-timeout-ms` | Live defaults: 20000, 5000 and 15000 ms. `--capture-retries` defaults to 1; retry delay defaults to 1 second. |
| `configs/risk_rules.json` | Risk rules and thresholds; scores are explainable rule outputs. |

The perimeter settings are saved with fence definitions and are distinct from polygon occupancy debounce. A fixed view must be recalibrated after camera movement; resolution changes suspend monitoring. See [virtual fencing](docs/VIRTUAL_FENCING.md) and [live surveillance](docs/LIVE_SURVEILLANCE.md).

## API Reference

The local dashboard server binds to `127.0.0.1`; control POSTs require same-origin JSON. Unprefixed routes address camera 1. Prefix the API path with `/camera/2`, `/camera/3` or `/camera/4` for other slots.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Dashboard page; CSS and JavaScript assets are also served locally. |
| GET | `/api/status` | Session state, health, activity and perimeter status. |
| GET | `/api/stream?<session>` | Annotated multipart MJPEG for the current live session. |
| GET | `/api/perimeter?hours=24&class=CONFIRMED_CROSSING&offset=0` | Filtered event history and counts; hours can be 1, 24 or 168. |
| GET | `/api/perimeter?id=<event_id>` | Event evidence and review details. |
| POST | `/api/connect` | Connect a camera session. |
| POST | `/api/disconnect` | Disconnect the selected session. |
| POST | `/api/fences` | Save, activate, deactivate or delete a fence. |
| POST | `/api/perimeter/review` | Acknowledge, add a note or resolve an event using its revision. |

Review changes do not alter original classifications. A stale review revision is rejected. Fence definitions and reviews are stored in `outputs/dashboard/fences.sqlite3` and `outputs/dashboard/perimeter-review.sqlite3`; run-local `perimeter.jsonl` is re-indexed on dashboard startup where available.

## Testing and Evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m trinetra.evaluation.perimeter --output outputs/perimeter-results.json
.\.venv\Scripts\python.exe scripts/benchmark_system.py --device cpu --output outputs/benchmark.json
```

The perimeter replay uses controlled tracked-point fixtures to exercise classification and reporting; it does not measure detector/tracker accuracy or operational false-alarm rates. The synthetic benchmark reports timing, not accuracy. The repository also contains ANPR dataset preparation, `scripts/train_anpr.py`, `scripts/evaluate_anpr.py`, video diagnostics and ground-truth evaluation utilities; use their `--help` and supply appropriate data and checkpoints. Tests verify software behavior and are not field-performance measurements. Existing historical results in [perimeter intelligence](docs/PERIMETER_INTELLIGENCE.md) are specific to their described fixtures and environment.

## Limitations

- The dashboard and live runner are bounded demonstrations, not continuous unattended deployment systems. Camera recovery is bounded and source availability depends on the network and decoder.
- Detection, tracking, face matching and OCR can fail under occlusion, poor lighting, small targets, camera motion or domain shift. Track IDs are not persistent identities.
- Perimeter geometry is image-space and camera-specific; no geographic calibration or automatic detection of camera movement at unchanged resolution is provided. No keyframe image archive is created for contextual events.
- Missing observations cannot establish a crossing or prove occlusion. Risk scores and evidence labels are not probabilities.
- Local checkpoints, OCR assets, labeled data and suitable cameras must be supplied. Generic fallback weights are unsuitable for plate detection.
- Real-world detection accuracy, long-duration false-alarm rates, multi-camera throughput and deployment performance require independent field validation. Face use requires consent and appropriate data handling.

## Future Scope

Potential work includes longer field trials with annotated footage, improved camera-motion detection and calibration, operational deployment and continuous monitoring, expanded review/evidence workflows, and independently validated model improvements. These are plans, not claims of current capability.

## Project Citation

```text
[Author names]. TRINETRA: AI-Based Video Analytics for Border Surveillance.
[Institution], [Year]. https://github.com/parikshiths27/Trinetra
```
