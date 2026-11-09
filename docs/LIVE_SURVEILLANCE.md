# TRINETRA V0.5.4 live integration

The existing recorded-video commands remain available. The new bounded live
runner reuses the surveillance and ANPR components and defaults to a 30-second
run. Physical-camera AI validation and live performance measurements are pending.
The earlier phone RTSP decoding and GUI preview checkpoints do not validate AI.

## Architecture and reuse

```text
RTSP_URL -> one private capture worker -> latest decoded BGR frame (one slot)
                                          |
                         CUDA inference process (existing Python)
                         |                                 |
                 YOLO11n + ByteTrack               UVH-26 + ByteTrack
                         |                                 |
                         +---- fence / dwell / events -----+
                                                           |
                                       bounded, scheduled vehicle crops
                                       existing plate detector + EasyOCR
                                       existing normalizer / track integrator
                                                           |
                             unified annotations + metrics + event logs
                                          |
                           private pipe, latest annotated frame
                                          |
                         .venv-rtsp OpenCV Windows GUI viewer
```

The GUI environment needs only OpenCV and NumPy. Inference stays in the existing
CUDA/PyTorch environment; no package migration is required. The viewer opens no
camera and no server socket. Frame pipes carry raw BGR pixels without JPEG loss.
Video recording is disabled by default; `--save-video` sends the existing annotated
output to a separate MP4 writer process. Crop persistence remains disabled.

Reused components: `create_video_source` / `RTSPVideoSource`, `YOLODetector`,
`ByteTrackTracker`, `PolygonVirtualFence`, `compute_reference_point`,
`IntrusionEventLogger`, `UltralyticsPlateDetector`, `ANPRProcessor`,
`EasyOCRProvider`, `PlateTextNormalizer`, and `VehicleTrackANPRIntegrator`.
The existing file-oriented `TrinetraPipeline.run` and `VideoANPRDiagnostic.run`
remain file-compatible; the new `LiveEngine` coordinates their reusable parts
with live timing and termination rules.

## Controlled stages

1. **Surveillance** (`--mode surveillance`): existing YOLO11n supported classes,
   ByteTrack IDs, fence, trajectories, crossings, and debounced intrusion alerts.
2. **Vehicle/ANPR** (`--mode anpr`, or `run_anpr_video.py --live`): UVH-26 vehicles,
   vehicle tracking, plate crops, EasyOCR and normalization.
3. **Unified** (`--mode unified`, default): both models and one annotated output.
4. **Performance**: compare the timestamped reports for the above modes on the
   same permitted scene, without changing weights. No real-time claim is made
   from the offline model preflight or mocked tests.

YOLO11n runs on every processed frame. In unified mode its vehicle detections are
excluded from tracking/output, because UVH-26 owns the vehicle path. UVH detections
are reused for tracking and ANPR; ANPR performs no second vehicle inference.
Distinct model backbones still incur two detector forwards per processed frame.

The source is drained continuously. A single latest-frame slot replaces obsolete
frames. `--max-fps` (default 20) limits processing without applying ANPR sampling
to person tracking. It is a ceiling, not a promised throughput. High overload can
still impair tracking; measure drops, frame age and ID continuity on the scene.
Detections per model are capped at `--max-tracks` (default 128).

ANPR runs asynchronously with one in-flight batch, no waiting work queue, up to
`--anpr-tracks` vehicle crops per batch (default 2), and a per-track
`--anpr-interval` (default 1 second). GPU contention may still slow surveillance.
Recent plate locations are projected onto the current vehicle box and explicitly
marked **last Ns**. They expire after 3 seconds, disappear with the track, and are
cleared on a no-plate refresh or tracking reset. Empty OCR stays unreadable; no
text is invented. OCR predictions are not verified vehicle identities.

## Fence and identity semantics

No zone means **detection-only**; no default rectangle is applied. Use
`--monitoring-mode polygon --camera-fixed` with a source-specific zone.
`--zone` retains normalized 0..1 coordinates, e.g.
`--zone '[[0.2,0.3],[0.8,0.3],[0.8,0.9],[0.2,0.9]]' --camera-fixed`.
Alternatively supply `--zone-config configs/zones/gate.json --camera-id gate-view1
--camera-fixed`, using a camera-bound profile from the
[visual selector](VIRTUAL_FENCING.md). Video-bound profiles cannot be used for RTSP.
Fencing is separate from `--mode surveillance|anpr|unified`.

The existing bottom-center point and state machine remain in use. File callers
retain frame-count debounce; the live runner supplies monotonic decode timestamps
for elapsed-time debounce. Missing observations break an unconfirmed dwell period.
An observed exit clears the intrusion state; a track continuously inside generates
one INTRUSION until it exits. Entry/exit observations are separate ZONE_ENTRY and
ZONE_EXIT records and do not replace the existing intrusion event semantics.
An object first observed inside can become an intrusion after dwelling; its initial
appearance is not falsely logged as a crossing. Disappearance is not an exit.

Empty detection updates advance ByteTrack. An observation gap exceeding
`--max-gap` (default 1 second) or a resolution change resets trackers, dwell state,
and cached plates. New epoch IDs prevent accidentally associating late OCR with
new tracks. A resolution change also suspends fencing for the rest of the session,
as does a mismatch with a profile's reference resolution. Detection, annotations,
recording and ANPR continue; the HUD and status log report `FENCE_SUSPENDED`.
Restart with a newly selected zone after verifying the view. Camera movement at
unchanged resolution is not automatically detected: stop fencing after pan, tilt,
zoom, shake or a scene change. RTSP read failure/disconnection ends the session; automatic reconnect
is intentionally not enabled. Restarting creates a fresh run and identity state.
IDs are anonymous and local to a run; no biometrics or cross-camera identity exists.

## Run a bounded live test (only after approval)

Use the inference interpreter, not the GUI environment, to launch the runner.
The launcher automatically uses `.venv-rtsp` for its separate viewer.

```powershell
Set-Location 'C:\Projects\TRINETRA-Miniproject'
$python = 'C:\Users\Parikshith S\AppData\Local\Microsoft\WindowsApps\python3.11.exe'
$env:RTSP_URL = [System.Net.NetworkCredential]::new(
    '', (Read-Host 'Paste the Zektopic RTSP URL' -AsSecureString)
).Password
try {
    & $python -B .\scripts\run_live.py --mode surveillance --preview --seconds 30
}
finally {
    Remove-Item Env:RTSP_URL -ErrorAction SilentlyContinue
}
```

After reviewing stage B, change only the invocation inside the same secure block:

```powershell
# Stage C: existing ANPR components with live ingestion
& $python -B .\scripts\run_anpr_video.py --live --preview --seconds 30

# Stage D: unified surveillance + vehicles + ANPR
& $python -B .\scripts\run_live.py --mode unified --preview --seconds 30
```

Use permitted footage and consenting participants. Focus the preview and press
**q**, **Q**, or **Esc**, or close its window. Ctrl+C requests normal cleanup and
waits up to 25 seconds for MP4 finalization before stopping a stuck process tree.
A hard interruption may leave flushed JSONL logs and an incomplete MP4.
Without `--preview`, processing is headless. `--no-ocr` is an explicit diagnostic
option for isolating OCR cost. `--help` and `run_anpr_video.py --live --help` do not
open a camera. Live options differ from the recorded-video ANPR options;
`--save-crops` and `--source` are not accepted by the live runner.

## Optional annotated MP4 recording

Add `--save-video` to either live mode. Recording and preview are independent:

```powershell
# Use inside the secure RTSP_URL block above; no preview is required.
& $python -B .\scripts\run_live.py --mode surveillance --seconds 30 --save-video
& $python -B .\scripts\run_live.py --mode unified --preview --seconds 30 --save-video
```

The writer uses the existing fully annotated BGR frame after inference. It opens
no camera and runs no AI. The separate writer process has a single pending frame;
both the sender and encoder keep bounded latest-frame slots. Slow disks may discard
annotation updates, but cannot indefinitely block inference. Queue overwrite counts
are recorded separately. The entire clip is never accumulated in RAM.

`--video-fps` sets the encoded constant rate, default **20**, maximum 60. This is
neither camera FPS nor processing FPS. Session-relative monotonic timestamps pace
the clip: each encoded tick holds the last available annotated observation. Fast
updates may be skipped; slow updates repeat that image, including its existing
overlays. The first annotation fills the initial interval, and the last fills the
tail to session termination. No interpolated detections or OCR are generated.
Playback duration matches elapsed session time to within one encoded frame period;
an immediate stop after one annotation still produces one decodable frame.
The timeline begins at the first received frame and excludes camera opening/model
warmup. Holds during a stream stall visibly freeze the last observation.

The codec is Windows-tested **mp4v** (MPEG-4 Part 2), encoded in the existing shared
OpenCV environment. First-frame dimensions determine the clip size. Odd dimensions
are padded to even sizes; later resolution changes are resized to the initial size.
`annotated_live.mp4` is saved only in the new unique run directory. Nothing is
overwritten. A zero-frame run creates no MP4.

On normal end, window close, requested Ctrl+C, or a handled runtime error, the
writer holds the final observation to the end time, releases the MP4, reopens it,
and decodes every frame to verify dimensions/count/FPS. Finalization/validation
has a 10-second wait limit. A stalled worker is terminated and its recording is
marked incomplete. Forced process termination, crashes or power loss cannot
guarantee MP4 finalization. Writer failures are reported as degraded while the
surveillance loop continues.

`summary.json` retains its `recording` boolean and adds a `video` object with
enabled status, output path, codec, resolution, encoded/verified FPS, decoded
written-frame count, write attempts, duration, size, held-frame writes, sender/worker
queue overwrites, finalization status, and sanitized errors. Counts/duration remain
unknown after a writer shutdown timeout. Frame holds are not new AI observations.
Recording adds CPU encoding, frame-copy/pipe overhead and disk I/O; its live
performance impact has not yet been measured.

Other tunables: `--confidence`, `--vehicle-conf`, `--plate-conf`, `--imgsz`,
`--track-buffer`, `--debounce`, `--max-frame-age`, `--open-timeout-ms` (5000),
`--read-timeout-ms` (2000), and `--preview-python`.

## Reports and bounds

Each run creates a new `outputs/live/<UTC timestamp>_<random suffix>/` directory:

- `events.jsonl`: flushed intrusion records; finalized as `events.json` on clean shutdown.
- `crossings.jsonl`: observed entry/exit crossings, independent of debounce alerts.
- `anpr.jsonl`: plate/OCR observations associated with anonymous track IDs.
- `status.jsonl`: tracking resets and their causes.
- `summary.json`: frame counts, rates, dropped/stale frames, stage latency, settings,
  memory/GPU samples, recording metadata and stop reason. `degraded` flags ANPR or writer errors.
- `annotated_live.mp4`: optional timestamp-paced annotated recording (`--save-video`).
- `interruption.json`: supervisor deadline/interruption, when applicable.

No URL, credentials, raw configuration, or raw exception text is persisted. Native
capture logs are discarded in the isolated process. Reports contain plate text
when recognized, so treat them as local surveillance data. Old reports are never
overwritten. In-memory event history, trajectories, caches and metric samples are
bounded. Frames above 3840x2160 BGR are rejected by the private transport.

The 30-second measurement interval begins with the first received frame, after
model warmup. Open/read deadlines and shutdown can add time. The supervisor allows
up to 180 seconds for model initialization, then duration + open timeout + 25
seconds for the session and cleanup, with 10 additional seconds when recording.
A stuck inference/capture process tree is
terminated. The live demonstration duration is capped at 300 seconds.

Processing FPS and per-stage latency are measured wall times. Local frame age is
decode-to-annotation; it excludes camera exposure/network buffering and GUI paint.
GPU utilization/memory from `nvidia-smi` are device-wide and can include other apps.
RSS is for the inference process; queues and child processes have additional memory.
PyTorch peak allocated memory is also reported. Percentiles retain the latest 120
samples; averages/maxima cover the run. Missing resource counters remain null.

The loader requires existing checkpoints and cached OCR models; downloads and
automatic dependency installation are disabled. CUDA is required by default;
`--device cpu` must be explicit. No optimization or training is performed.

## Validation status

The complete offline suite passed **256 tests**: 215 original tests, 16 RTSP probe
tests, and 25 live-integration tests. The unified local-model preflight loaded
YOLO11n, UVH-26, the plate detector and cached EasyOCR on CUDA, and processed a
generated frame. Cached EasyOCR also completed inference on an existing local
plate fixture. The separate GUI process displayed a generated annotated frame
and exited cleanly. RSS and GPU resource counters produced samples offline.

Offline tests cover temporal event semantics, real ByteTrack movement/empty-frame
aging, source timeout routing, bounded queues, lossless frame transport, native URL
log suppression, ANPR crop reuse/normalization, cache invalidation, disconnect
reporting, and unchanged recorded-video CLI parsing. Local model and GUI preflights
verify loading/execution, not physical-camera behavior or recognition accuracy.

Pending live evidence: person/object detection quality, stable tracking IDs,
configured-fence entry/exit and debounce behavior, vehicle classifications, legible
plates/OCR, actual processing FPS and delay, GPU load and memory behavior under the
same 30-second scene. Optimize scheduling only after these reports are reviewed.
