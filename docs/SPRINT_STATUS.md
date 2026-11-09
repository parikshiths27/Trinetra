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
- [x] Offline face adapter, quality rejection, consented gallery, enrollment CLI,
      matching, spatial association and track-safe cache; commit phase 2.
- [x] Configurable deterministic risk rules and lifecycle tests; commit phase 3.
- [x] Recorded/live optional integration, bounded asynchronous recognition,
      event reports, overlays and graceful degradation; commit integration.
- [x] Smoke tests, benchmark, setup/demonstration commands and final feature matrix.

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

## Verified milestones

Final regression: **405 passed, 1 warning in 12.00s** using `python -m pytest -q`.
The warning is the existing incompatible CUDA build; CPU execution passes. Local
face model SHA-256 checks and Python compilation checks also passed. No tests
were skipped in this workspace. Optional model smoke tests skip only when their
local weights are absent, rather than downloading assets during tests.

| Commit | Milestone | Actual validation |
| --- | --- | --- |
| `8274443` | Capture reliability, preserved fencing/recording baseline, safe device selection | 335 full-suite tests; 63 focused device/capture/recording tests |
| `dbce723` | Offline consented face subsystem and CLIs | 26 face tests, including local-model loading and synthetic embedding |
| `b5a6227` | Explainable risk engine | 17 deterministic rule/lifecycle tests |
| `609eb11` | Recorded/live integration and unified recorded entry | 394 full-suite tests; 12-frame real-model synthetic recording verified |
| `1f110dd` | Final reliability, gallery validation and benchmark tools | 405 full-suite tests; checksums and compilation passed |

Later reliability/benchmark/documentation commits are listed in Git history.
No CUDA, NumPy, torch or OpenCV package upgrades were performed.

## Synthetic hardware smoke and benchmark results

Measured on this machine on 9 November 2026, using CPU. Warm synthetic inputs
only; these are not surveillance accuracy or sustained camera performance.

| Measurement | Observed result |
| --- | --- |
| YOLO11n inference, 640x480 blank frame | 51.426 ms mean, 10 measured iterations after warmup |
| YuNet detection, 640x480 blank frame | 20.670 ms mean, 10 iterations after warmup |
| SFace embedding, synthetic aligned 112x112 pixels | 26.933 ms mean, 10 iterations after warmup |
| Risk observe, one synthetic track | 0.002262 ms mean, 1000 updates |
| Unified recorded smoke (YOLO11n + UVH + plate warmup, faces/risk enabled, OCR disabled) | 12 frames in 1.846s, 6.500 processed FPS |
| Unified smoke MP4 | All 12 written frames decoded, finalized, no degradation |
| Unified smoke inference RSS | One sample: 887.598 MiB (not a whole-system peak) |
| Legacy recorded smoke with face/risk enabled | 8 frames, 3.97 processed FPS including cold inference/cleanup |
| Local EasyOCR initialization + unified recorded smoke | 4 frames, 5.155 processed FPS; no startup warnings or degradation |

Artifacts retained locally, excluded from Git:

- `outputs/benchmark.json`
- `outputs/system/20261109T150937Z_e0506ae7/summary.json` and `annotated.mp4`
- `outputs/system/20261109T151250Z_5861c915/summary.json` and `annotated.mp4`
- `outputs/demo/legacy_smoke.mp4`
- `outputs/security/20261109T150945Z_f69843cb/security_summary.json`

The generated shape video contains no real people, faces or vehicles. Face/ANPR
models loaded, but no face/vehicle crop observations occurred in those end-to-end
smokes. Separate model/API and synthetic association/event tests cover the logic;
real volunteer/plate accuracy remains unmeasured. GPU kernels could not run with
the existing build. Device-wide GPU counters were zero during CPU smoke testing;
they do not establish GPU memory requirements. RTSP FPS, live drop rate, stability,
and live preview/recording behavior require the actual camera.

## Feature matrix

| Feature | Status | Evidence / remaining limit |
| --- | --- | --- |
| YOLO objects, UVH vehicles, ByteTrack, polygon/debounce | Implemented and tested | Regression and real-model CPU smoke; real scene quality unmeasured |
| RTSP stages, bounded startup/read deadlines, retry, crash/cancel cleanup | Implemented and tested | Synthetic and real child-process tests; camera retest pending |
| Current camera network/codec stability and live GUI | Implemented but not hardware-tested | No current RTSP URL available |
| Optional recorded/live annotated output and reports | Implemented and tested | Recording decode verification and mocked live sink tests; live hardware recording pending |
| YuNet/SFace detection/alignment/embeddings | Implemented and tested | Installed-model smoke and quality-gate fixtures; real face quality/latency not evaluated |
| Volunteer enrollment/list/delete, gallery compatibility/expiry | Implemented and tested | Synthetic vectors/images and persistence tests; real consenting volunteers needed |
| Matching/Unknown/ambiguity, association/cache/lifecycle | Implemented and tested | Controlled fixtures, late-result and conflicting-identity tests |
| Real volunteer recognition accuracy / tuned camera threshold | Partially implemented | Evaluation CLI exists; no labeled participant data or evaluated deployment threshold |
| Rule-based risk, evidence, escalation/decay/cooldown/expiry | Implemented and tested | Deterministic synthetic timestamps and integration |
| Unified recorded and live module integration | Implemented and tested | Shared engine/controller, graceful degradation; physical RTSP fusion pending |
| OCR and existing plate normalization | Implemented and tested | Historical regression and current local OCR initialization; new real plate quality not measured |
| GPU execution on current RTX 5050 | Partially implemented | Safe compatibility check/CPU fallback; separate compatible GPU environment still needed |
| Liveness/anti-spoofing, demographic/expression scoring | Not implemented | No identity/appearance risk scoring is used |
| Operating-hours rules, external email/SMS alerts, dashboard | Not implemented | JSONL alert decisions and overlays are the demo delivery path |
| Cross-camera identity, learned risk model | Not implemented | Outside this academic single-camera prototype |

## Changed code/documentation map

Capture/device: `scripts/live_io.py`, `scripts/run_live.py`,
`trinetra/ingestion/{live_transport,rtsp_source}.py`, `trinetra/perception/device.py`,
and the detector adapters. Existing calibration/recording changes were preserved
in the first commit.

Faces: `trinetra/faces/{backend,gallery,service}.py`; enrollment, image recognition,
model setup and pair-threshold evaluation scripts. Risk: `trinetra/risk/engine.py`
and `configs/risk_rules.json`. Fusion: `trinetra/engine/security.py`, both pipeline
implementations, `live_runtime.py`, `run_video.py`, `run_system.py`, OCR adapter.

Validation/tools: capture/device/face/risk/integration/demo tests, `pytest.ini`,
`create_demo_video.py`, `check_environment.py`, `benchmark_system.py` and the
optional new-environment `requirements-demo.txt`. Documentation: README, this
status, architecture, Windows demo, face, risk and live troubleshooting guides.

Use `git show --stat <commit>` or `git diff --stat f5bddaa..HEAD` for the complete
file inventory. Model weights, videos, enrollment galleries, credentials and
generated run outputs are not committed.
