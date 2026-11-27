# Current processing architecture

```mermaid
flowchart TD
    A[Recorded video or RTSP] --> B[One decoded frame stream]
    B --> C[YOLO11n objects and people]
    B --> D[UVH vehicles in unified mode]
    C --> E[ByteTrack person/object tracks]
    D --> F[ByteTrack vehicle tracks]
    E --> G[Bottom-center polygon and intrusion debounce]
    F --> G
    B --> H[Optional YuNet/SFace worker]
    E --> H
    F --> I[Bounded plate/OCR worker]
    G --> J[Explainable risk rules]
    H --> K[Separate face observations]
    J --> L[Priority evidence in JSONL and dashboard]
    G --> M[Intrusion and crossing reports]
    I --> N[ANPR observations]
    L --> O[Annotated video and run summary]
    K --> O
    M --> O
    N --> O
```

Face observations support review via matching track IDs. They are deliberately
not score inputs. Detection-only mode has no implicit restricted zone.

| Entry point | Purpose |
| --- | --- |
| `scripts/run_live.py` | Bounded RTSP session, private capture subprocess, optional preview/recording |
| `scripts/run_system.py` | Unified recorded-video path using the same `LiveEngine` and model builder |
| `scripts/run_video.py` | Existing recorded-video/evaluation workflow with optional face/risk modules |
| `scripts/run_anpr_video.py` | Existing ANPR diagnostic workflow, including live dispatch |
| `scripts/enroll_face.py` | Consent acknowledgement, reference quality checks, gallery/list/delete |
| `scripts/recognize_image.py` | Offline image observations, optional explicitly saved visualization |

`LiveEngine` owns detection/tracking, fence/debounce, existing bounded ANPR
scheduling and annotations. `SecurityModules` adds a rate-limited `FaceService`
and a synchronous inexpensive `RiskEngine`. Each module consumes already-decoded
frames and existing track IDs. No additional camera connection is opened.

Live track IDs retain the existing epoch/person/vehicle namespace. Recorded
`run_system.py` uses the same namespace; legacy `run_video.py` retains its original
tracker IDs. Compare IDs only within a run. Tracking resets clear module state;
late face batches must match the current generation token and compatible geometry.

| Time field | Meaning |
| --- | --- |
| `timestamp` | UTC report/observation writing time, not media exposure time |
| `observed_at`, `time_base=video_seconds` | Recorded frame's media timestamp from frame index / FPS |
| `observed_at`, `time_base=monotonic_decode` | Local monotonic decode timestamp in live capture |
| Legacy `video_time_sec` | Existing intrusion field retained for compatibility; use `observed_at` for fusion |

Live monitoring and recording start at the first received frame after model
warmup. Opening, first-frame and established-read deadlines are separate. Model
startup, capture and writer shutdown are bounded by the session supervisor.
Retries are sequential; the previous capture is released before another is opened.
A native hard read hang ends the session at its supervisor deadline.

Memory is bounded by replaceable frame/result slots, at most one face and one
ANPR batch in flight, track caps, rolling histories and metric samples. Event
files stream to disk. The live intrinsic history remains bounded at 256 events;
JSONL retains all emitted events. Legacy evaluation telemetry retains historical
track statistics and is intended for bounded recorded clips, not unlimited uptime.

Optional face inference runs in one daemon worker by default. `--face-sync` is an
explicit offline evaluation option. Expensive models can contend for CPU/GPU
resources; queues prevent backlog but do not guarantee a target frame rate.

Missing face models/gallery incompatibility disables recognition with a status
event. Face/OCR inference exceptions become module failures or rejected batches;
core detection continues. Missing cached OCR weights disable OCR with a warning
and degraded summary. Requested primary detection/vehicle/plate checkpoints must
exist locally. No automatic model/package downloads occur during unified runs.

Scores/labels are local prototype observations requiring human review. Run reports
may include plates, pseudonymous face labels and face annotations; apply access
control and agreed retention. Embeddings and raw RTSP credentials are excluded
from general reports/logs. There is no web UI or external alert transport.
