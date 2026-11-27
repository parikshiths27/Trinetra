# Detection and fence audit · 25 November 2026

## Baseline

The browser dashboard runs surveillance mode on CPU. The unified recorded runner shares its frame engine. The older recorded evaluation CLI has a separate pipeline and frame-count debounce.

| Setting | Effective value |
|---|---|
| Detector | YOLO11n, local `models/detection/yolo11n.pt`, SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| Input | `imgsz=640`, rectangular letterboxing enabled. A predictor probe on 1280×720 input produced a 1×3×384×640 tensor. Output boxes use decoded-frame coordinates. |
| Filtering | Confidence 0.35. Prediction-time NMS IoU 0.70 inherited from the installed library and verified on the predictor. YAML selects person, car, motorcycle, bus, truck, bicycle, dog, cat, horse, cow and bird. Live retains up to 128 highest-confidence detections per detector. |
| Tracking | Supervision ByteTrack, activation 0.25, matching cost threshold 0.8, lost buffer setting 30. The installed library uses `int(frame_rate / 30 * lost_track_buffer)`, giving 20 update steps with the dashboard's nominal 20 FPS. Retention in wall-clock seconds varies with delivery. |
| Cadence | Live takes the latest eligible frame up to 20 FPS, dropping frames older than 0.5 s at selection time. Files normally use every decoded frame and media timestamps. The labeled VIRAT clip is 23.97 FPS. |
| Installed runtime | Python 3.11.9, torch 2.5.1+cpu, Ultralytics 8.4.160, Supervision 0.30.5, opencv-python 4.13.0.92. Auto also resolved to CPU. |

ByteTrack predicts positions, associates detections by overlap and confidence, then matches tracks back to detector boxes. Empty updates age tracks. At baseline the detector's 0.35 floor removes boxes eligible for the tracker's low-confidence second association pass below 0.25. An unmatched track can expire or reacquire an ID. Overlapping paths can switch associations. Live IDs distinguish separate trackers and reset epochs. A plausible same-class switch can go undetected.

A small or distant person occupies fewer input pixels. A detection below the floor never reaches the tracker. Occlusion can break a match. At a frame boundary the visible box can end at the crop instead of the feet. The pipeline has no distance estimate or calibrated track-match confidence.

## Evidence available before edits

- **Archived VIRAT experiment.** One 19.27 s daylight clip, 462 frames and two labeled person intrusion intervals. The evaluator matches class and time with a 1.5 s tolerance around each interval. At 640/buffer 30 the archive reports 433 detections, 33 IDs, 25 with fewer than 10 observations, 2 TP, 0 FP and 0 FN. Buffers 60 and 90 gave the same counts. At 960 and 1280 it reports 2 TP, 4 FP, 0 FN and 2 TP, 9 FP, 0 FN respectively. More detections did not establish higher person recall.
- **Confidence sweep.** At thresholds 0.25, 0.35, 0.45 and 0.50 the archived runs recorded 904, 433, 245 and 170 detections and 3, 2, 1 and 1 intrusion records. No detector-level NMS sweep with box labels was found.
- **Qualitative observations.** The local failure notes describe lower scores on people under 30 pixels tall near the image edge, flickering distant tracks, and brief losses around obstructions. Those observations and the short-track counts support investigating fragmentation. There are no reference trajectories to count ID switches, or condition labels to quantify occlusion, low-light, truncation or distance effects.
- **Saved dashboard RTSP runs.** Six summaries include two open timeouts, one interrupted run with no processed frames and three interrupted runs at 3.579, 3.585 and 7.125 FPS. In the 7.125 FPS run, 1,172 frames arrived, 756 were overwritten, 139 were skipped by the scheduler, zero were discarded as stale and 276 were processed. A frame may remain unconsumed at shutdown. Inference averaged 124.171 ms of a 125.989 ms measured pipeline interval. Another run received 7,660 frames and overwrote 6,739. This demonstrates irregular sampling. It does not establish a suitable cadence for crossing recall.
- **Historical synthetic timing.** The November 9 CPU benchmark recorded 51.426 ms mean detector time over ten warm blank-frame iterations. These inputs provide timing evidence only.

Local sources include `outputs/evaluations/virat_test/{metadata.json,summary.json,failure_notes.md,threshold_comparison.md,v03/comparison.md}`, `outputs/dashboard/*/summary.json`, and `docs/SPRINT_STATUS.md`. The current replay below is a separate measurement. The historical records do not pin enough of the runtime and checkpoint provenance to attribute differences to a single cause.

## Current local replay

The pre-edit replay used the baseline legacy pipeline and logger, both clean at inspection, and the same local model and runtime as the final replay. Both used the historical pixel polygon and 0.8 s file debounce (19 observations). The dashboard default is 1.2 s.

| Run | Records | TP | FP | FN | Event precision | Event recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-edit recorded pipeline | 3 | 2 | 1 | 0 | 0.667 | 1.000 | 0.800 |
| Interim strict reset on every missing frame | 0 | 0 | 0 | 2 | Undefined¹ | 0 | 0 |
| Final, including uncertain presence records | 3 | 2 | 1 | 0 | 0.667 | 1.000 | 0.800 |
| Final, confirmed-entry alerts only | 0 | 0 | 0 | 2 | Undefined¹ | 0 | 0 |

¹ The repository evaluator reports zero when there are no predictions.

The pre-edit and final runs both had 437 person detections, 30 IDs and 21 short tracks. Both recorded candidates at frames 118, 307 and 414. All three final records lacked continuous evidence of the entry. Both labeled episodes remain available for review, alongside the false candidate. Confirmed alerts alone would miss both labeled events. The interval labels cannot establish whether a specific track stayed continuous.

The interim replay motivated keeping interrupted file-mode sample-count candidates with an uncertainty flag. Suppressing those candidates entirely lost both labeled episodes. Live elapsed-time debounce restarts on track reacquisition. Detector weights, confidence, IoU, resolution, cadence and tracker parameters were preserved.

## Fence and priority

Both geometry types use the rounded bottom-center of actual tracked detections. Opposite-side movement across a finite segment emits once and a return crossing emits again. A polygon includes its edge. `ZONE_ENTRY` and `ZONE_EXIT` describe observed changes. `INTRUSION` records debounced presence. An object first seen inside lacks evidence for an entry score.

A miss removes crossing continuity. Reconnects, large time gaps, geometry changes and resized decoded frames reset or suspend history. The dashboard uses the inverse SVG screen transform, rejects clicks in letterbox bars and maps normalized points against decoded width/height minus one. Camera movement at unchanged resolution still requires re-selection. The browser geometry tests cover landscape, portrait and letterboxed layouts.

Crossing and presence records carry timestamp, track, fence ID/name, event type and available quality evidence. Saved fences use their library IDs. A configured CLI polygon uses the run-scoped ID `configured-polygon`. The browser now receives uncertainty flags and detector confidence. Quality survives a multi-frame line contact or interrupted debounce. A missing observation, changed class, clipped box or known skipped decoded frames can withhold confirmation. A same-class ID switch can remain unflagged.

Each numeric priority in the dashboard now has backend rule contributions, effective thresholds and lifecycle evidence. Uncertain or unexplained priority displays as unavailable. The video overlay identifies uncertain entry without a standalone numeric score. [Current and previous scoring rules](RISK_ANALYSIS.md)

## Event timeline verification

The dashboard timeline can be verified without media or a model. The review tests compare the rendered source-time columns, scores, reasons and alert decisions to backend records. They exercise missing history, explicit quality flags, track loss and the boundaries between runs, clocks, fence revisions and tracking epochs. See [event priority](RISK_ANALYSIS.md#reviewing-a-fence-event) for the operator-facing interpretation. These checks measure fidelity to the available records. Operator comprehension, review time and field performance require separate evaluation.

A JSONL-only replay of saved dashboard session `bf65efeefeda442c9be468e5414f760b` checked all six selections in the browser. The two intrusion records retained their observation times and lacked confirmation metadata. The two assessments and two expiry records retained their alert flags. All four lacked the effective policy and confirmation needed to display a numeric priority. The archive also lacks per-event fence revisions and tracking epochs, so the review displayed each record individually. The replay used the session's `events.jsonl` and `risk_events.jsonl` files from the local output archive.

## Stage profile

The loopback RTSP test used real H.264 decoding, YOLO, ByteTrack, JPEG encoding and an HTTP reader with a bundled public image paced at 10 FPS. One instrumented run processed 16 frames at 10.004 FPS.

| Stage | Mean ms |
|---|---:|
| Capture read, including wait for source | 87.970 |
| Object inference | 36.936 |
| Tracking update | 0.724 |
| JPEG encoding | 0.698 |
| Worker packet preparation and pipe write | 0.231 |
| HTTP frame write to local reader | 0.193 |

Capture overlaps processing. Inference was the largest processing cost in this fixture and occupied most of the measured pipeline interval in the archived 7.125 FPS session. Capture samples cover packets retrieved from the latest-frame slot. HTTP timing counts completed writes per viewer and appears in `/api/status` as `httpWriteMs`. Worker timings go to the run summary. Browser paint, camera exposure latency and sustained physical-camera performance were outside the measurement.

## Held-out validation

The local event labels cover only two intervals on a reused clip. The private face-task media was excluded. No held-out person set with exhaustive frame boxes, anonymous reference tracks and condition labels was found. Person precision, recall, FP/FN counts and tracking continuity by distance, lighting or occlusion are unavailable. There is no evidence here to select new detector or NMS settings.

For a valid future comparison, separate recordings by clip/camera before tuning. Annotate all people and empty frames, ignored areas, anonymous within-clip IDs and available condition labels. Use a fixed one-to-one box-IoU matching criterion and report counts and denominators. Attribute false positives to labeled frames or regions, since unmatched predictions lack a reference person's distance or occlusion. Compare ID changes and gaps only for annotated trajectories. Select candidate settings on development recordings, then compare the frozen candidate and original baseline on untouched clips at identical timestamps. The entire local `data/private_validation/` tree is Git-ignored, including labels and still images.

## Verification commands

Run from the repository root in PowerShell.

```powershell
$py = '.\.venv-demo\Scripts\python.exe'
& $py -m pytest tests/test_risk.py tests/test_security_integration.py tests/test_dashboard.py tests/test_dashboard_fences.py tests/test_live_integration.py tests/test_event_logger.py -q
& $py -m pytest tests/test_dashboard_fences.py::test_browser_mapping_for_letterboxed_and_portrait_images -q
& $py -m pytest tests -q -s --ignore=tests/test_dashboard_fences.py > outputs/audit-suite.txt
& $py -m pytest tests -q
git check-ignore data/private_validation/detection/frames/01.jpg data/private_validation/detection/labels.json
```

The pre-edit focused suite had 80 passes and two failures. Chrome's GPU subprocess failed inside the sandbox and the same browser test passed with subprocess access. An existing disappearance test expected no status event although the implementation emitted `TRACK_OBSERVATION_LOST`. The regression now checks uncertain loss without an invented exit. The intermediate stage-profile suite passed 415 tests. The final full suite passed **432 tests in 40.86 s**. It also exercises rendered score explanations, real detector tracks on a translated bundled image, return crossings, uncertain contacts, expiry and decay.

Set TRINETRA_AUDIT_POLYGON to the locally calibrated pixel polygon before replaying this comparison. Use a fresh module output directory for another run because the JSONL writer reserves new files.

```powershell
$argsReplay = @('--source','data/raw/virat_test.mp4','--device','cpu','--imgsz','640','--confidence','0.35','--track-buffer','30','--zone',$env:TRINETRA_AUDIT_POLYGON,'--camera-fixed','--debounce','0.8','--no-display','--no-video','--eval','--ground-truth','data/annotations/virat_test_events.json')
& $py scripts/run_video.py @argsReplay --eval-dir outputs/audit_verified_20261125 --risk --module-output outputs/audit_verified_20261125/priority
```
