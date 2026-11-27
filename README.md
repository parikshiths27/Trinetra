# TRINETRA

TRINETRA is a single-camera video analytics prototype for reviewing perimeter events. It processes recorded video or a live RTSP stream with YOLO object detection and ByteTrack tracking. The local browser dashboard monitors one live session at a time. Track IDs belong to that session and can change after a loss or reset.

## From a detection to a fence event

1. **Choose a fixed view and activate a fence.** Detection and tracking run by default. With a fence active, the system tests the bottom-center of each tracked box against a finite line or polygon. A line crossing or polygon transition produces an observation record.
2. **Review the entry evidence.** A polygon can produce an `INTRUSION` record after the track remains inside through debounce. Confirmed entry requires an observed outside-to-inside transition with sufficient continuity. A track first seen inside, or one with interrupted entry evidence, can remain reviewable as an uncertain candidate.
3. **Read the optional event priority.** The default policy awards 35 points for confirmed entry, 25 for at least 10 seconds of continuous observed dwell, and 20 for repeat entry within 60 seconds. A line crossing adds zero. Priority decays after an observed exit. The maximum under these weights is 80 (HIGH), below the CRITICAL threshold of 85. The score expresses rule-based review priority. [Scoring rules and alert policy](docs/RISK_ANALYSIS.md)

The recorded and live command-line runners also support vehicle and plate detection, optional EasyOCR text recognition associated with a vehicle track, and annotated video output. Offline face recognition is opt-in for enrolled, consenting volunteers. Face identity, vehicle class and plate text do not contribute to the priority score. [Architecture](docs/ARCHITECTURE.md) · [Face enrollment and privacy](docs/FACE_RECOGNITION.md)

## Evidence-aware timeline

Select a fence event in **Recent events** or **Activity** to open a snapshot with two rows aligned by source time.

| Row | What it shows |
|---|---|
| **Observed evidence** | Recorded crossings, debounced presence, exits, track loss, and explicit gap or skipped-frame flags. The loss time is when a processed frame showed the track absent. Its exact disappearance time is unknown. |
| **Event priority** | Recorded backend assessments with their reasons, contributing points and alert flags. Uncertain candidates show **Priority unavailable**. Missing or invalid policy or rule evidence also withholds the numeric score. |

The dashboard retains the **latest 80 session events** across all event types and marks truncation when earlier records roll off. Silence between markers establishes neither an observation gap nor a score. Priority between assessments is unknown. Records can be aligned only within the same session, track, fence ID and revision, tracking epoch, and source clock. Missing correlation metadata can leave an event without a linked assessment. Live monotonic seconds and video media seconds stay separate from each other and from UTC record creation time. [Detection and fence audit](docs/DETECTION_AUDIT.md)

## Run the local dashboard

From the repository root in Windows PowerShell, create the Python 3.11 CPU environment and install the demo dependencies. Supply the YOLO11n checkpoint at `models/detection/yolo11n.pt` before connecting a camera. The repository contains model directory placeholders. Optional ANPR and face recognition require additional local models. [Windows setup and model guide](docs/DEMO_GUIDE.md)

```powershell
py -3.11 -m venv .venv-demo
$py = '.\.venv-demo\Scripts\python.exe'
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-demo.txt
& $py scripts/run_dashboard.py --risk
```

Open `http://127.0.0.1:8765/`, enter the RTSP or RTSPS address, and select **Connect camera**. For entry scoring, draw a polygon, confirm the camera view is fixed, then select **Save and activate**. For recorded video, use `scripts/run_system.py` with a source-bound polygon profile. [Dashboard guide](docs/DASHBOARD.md) · [Fence calibration](docs/VIRTUAL_FENCING.md) · [Live runner](docs/LIVE_SURVEILLANCE.md)

## Test event review without inference

Run the risk, event logger, and timeline tests from the repository root. Browser checks use a locally installed Chrome or Chromium. The keyboard regression also requires the Python Playwright package. Pytest reports skips when those prerequisites are missing.

```powershell
& $py -m pip install playwright
& $py -m pytest -q -ra tests/test_risk.py tests/test_event_logger.py tests/test_event_timeline.py
```

## Future Roadmap

- [ ] **Multi-Camera Hand-off** — associate tracks across cameras.
- [ ] **Sensor Fusion** — combine observations from multiple sensor types.
- [ ] **Edge Hardware Acceleration** — optimize inference for dedicated edge runtimes.
- [ ] **Temporal OCR Voting** — form a consensus from successive plate readings.

## Licensing

This checkout has no project license file. Third-party software, datasets and model checkpoints have their own license terms.
