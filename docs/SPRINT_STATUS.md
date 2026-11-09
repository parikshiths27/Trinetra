# Implementation sprint (9 November 2026)

Workspace: `E:\Projects\TRINETRA-Miniproject`; branch:
`sprint/demo-readiness-20261109`. Existing uncommitted fencing, calibration,
recording and documentation work is preserved and included in the first verified
milestone because the live reliability fixes build on it.

## Audit and baseline

- Existing YOLO11n, ByteTrack, polygon/debounce, UVH vehicles, ANPR and bounded
  live workers reused. No pre-existing face recognition or risk engine found.
- Recorded entry: `scripts/run_video.py`; unified live: `scripts/run_live.py`.
- Existing Store Python and `.venv-rtsp` launchers were broken after drive migration.
  An ignored `.runtime/python` Python 3.11.9 launcher reuses existing packages.
- Imported versions: OpenCV 4.13.0, NumPy 2.3.2, torch 2.5.1+cu121,
  supervision 0.30.5, ultralytics 8.4.160. No package upgrades performed.
- RTX 5050 Laptop (sm_120), driver 610.88, 8151 MiB; installed torch supports
  SASS through sm_90 and cannot run this GPU. Automatic device selection now
  falls back to CPU; explicit CUDA fails before model execution. A separate
  compatible GPU environment remains an operator choice.
- First restored suite: 312 passed, 11 failed (323 total). Three CUDA failures,
  eight capture test compatibility failures. Earlier attempts were blocked by
  missing Python and then an embedded-runtime import path error.
- The E: drive disconnected during the first session and was subsequently restored.
- `RTSP_URL` is absent: physical camera tests have not run.

## Checklist

- [x] Verify capture lifecycle and complete regression suite; commit phase 1.
- [ ] Offline face adapter, quality rejection, consented gallery, enrollment CLI,
      matching, spatial association and track-safe cache; commit phase 2.
- [ ] Configurable deterministic risk rules and lifecycle tests; commit phase 3.
- [ ] Recorded/live optional integration, bounded asynchronous recognition,
      event reports, overlays and graceful degradation; commit integration.
- [ ] Smoke tests, benchmark, setup/demonstration commands and final feature matrix.

## Capture changes

Verification after recovery: **335 passed, 1 warning in 126.20s**, including
real plate-detector CPU inference. All 11 previously failing tests now pass.
The remaining warning correctly identifies the unsupported installed CUDA build.

The historical failed run used 5s open and 2s read timeouts. The reported successful
probe needed 10.11s opening plus 3.55s until its first frame. This mismatch is a
plausible cause; it cannot establish the exact historical exception because the
old worker reported only `capture_failed`.

New defaults: `--open-timeout-ms 20000 --first-frame-timeout-ms 15000
--read-timeout-ms 5000 --capture-retries 1`. Retries are sequential with release
before reconnect, limited to 0..3. Hard native hangs are bounded by the supervisor;
these terminate the session rather than retrying indefinitely. Separate startup,
first-frame and established-read deadlines prevent startup from consuming the
requested monitoring/recording duration. Read timing begins after frame delivery.
Summaries contain sanitized worker stage/timing/exit diagnostics, without URL or
exception messages. Native capture logs remain suppressed.

After configuring a current camera URL in `RTSP_URL`, verify sequentially:

```powershell
$py = '.\.runtime\python\python.exe'
& $py test_rtsp.py --headless --seconds 15 --max-frames 120 --open-timeout-ms 20000 --read-timeout-ms 15000
& $py scripts/run_live.py --mode surveillance --device cpu --seconds 30 --save-video
```

Do not run probe and pipeline concurrently against the camera. Never put camera
credentials into source, public logs, commits or shared screenshots.
