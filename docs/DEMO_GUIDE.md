# Windows setup and demonstration

Run from the actual repository root. This workspace is on **E:**; substitute the
root if moved. Do not run the copied Store Python or broken `.venv-rtsp` launcher.
The recovered launcher below uses existing package directories on E: and therefore
depends on that drive remaining connected. It has not upgraded or copied the
existing torch/CUDA/NumPy/OpenCV packages.

```powershell
Set-Location E:\Projects\TRINETRA-Miniproject
$py = '.\.runtime\python\python.exe'
& $py scripts/check_environment.py
nvidia-smi
```

Actual GPU: RTX 5050 Laptop (sm_120). Installed torch 2.5.1+cu121 supports SASS
through sm_90, so `auto` selects CPU and explicit CUDA fails early. A functioning
driver and `torch.cuda.is_available()` alone do not establish kernel support.
No GPU dependency migration was attempted. `check_environment.py` reports actual
versions and ONNX providers; the selected face adapter uses OpenCV DNN CPU and
does not require ONNX Runtime.

## Optional clean CPU environment

No dependency installation is necessary for the recovered workspace. For a new
machine, install official Python 3.11 first and create a **new** environment.
These setup commands are provided for reproducibility; this new environment was
not installed during the sprint. Never apply them to an existing GPU environment.

```powershell
py -3.11 -m venv .venv-demo
$py = '.\.venv-demo\Scripts\python.exe'
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-demo.txt
& $py scripts/check_environment.py
```

Optional OCR only, in the new environment:

```powershell
& $py -m pip install --no-deps easyocr==1.7.2
& $py -m pip install scikit-image scipy python-bidi pyclipper ninja
```

This avoids letting EasyOCR install a competing headless OpenCV over GUI OpenCV.
Keep existing model checkpoints in `models/detection`, `models/vehicle` and
`models/anpr` at their documented paths. Unified runs require these local files;
use `--mode surveillance` when only the person/object model is available.
OCR downloads remain disabled: use `--no-ocr` or supply a local model directory.

## Face setup, enrollment and photo test

The two official model files total about 39 MB. They are already downloaded and
checksum-verified in this workspace; setup checks disk/size/hash and does not
alter Python packages. Runtime recognition stays offline.

```powershell
& $py scripts/setup_face_models.py                     # verify, no network
# On a fresh setup only:
& $py scripts/setup_face_models.py --download

& $py scripts/enroll_face.py --person-id volunteer_a --images 'C:\ConsentedImages\volunteer_a' --consent --retention-days 30
& $py scripts/enroll_face.py --list
& $py scripts/recognize_image.py --image 'C:\ConsentedImages\held_out.png' --consent --threshold 0.5
& $py scripts/enroll_face.py --delete volunteer_a
```

Use multiple distinct, suitable reference photos from the same consenting
participant. An empty gallery always returns `Unknown`. The default threshold
is not an accuracy claim; evaluate held-out pairs as described in
[FACE_RECOGNITION.md](FACE_RECOGNITION.md). Stop recognition before deleting or
changing gallery records and restart it afterward. Galleries/recordings are
sensitive local data and are excluded from Git.

## Recorded video: recognition and risk

Existing workflow, person/object detector, no GUI:

```powershell
& $py scripts/run_video.py --source 'C:\ConsentedVideos\demo.mp4' --device cpu --no-display --faces --face-consent --risk --output outputs/demo_faces.mp4
# Add --no-video to disable recording; optional module reports still persist.
```

Unified recorded mode also includes the existing UVH vehicle/plate path:

```powershell
& $py scripts/run_system.py --source 'C:\ConsentedVideos\demo.mp4' --mode unified --device cpu --faces --face-consent --risk --save-video --no-ocr
```

`--face-sync` is available for deterministic offline evaluation. The default
background worker allows one batch at a time and cannot accumulate a backlog.
`run_system.py` processes every decoded frame; its timestamps are media seconds.
Live-only timing/preview options inherited in its help do not control recorded
duration: use `--max-frames`. Recording uses the source FPS, not `--video-fps`.

Risk needs an explicitly configured fixed-view restricted zone to rise above
baseline. Select a polygon on representative footage:

```powershell
& $py scripts/select_zone.py --source 'C:\ConsentedVideos\demo.mp4' --output configs/zones/demo_local.json --camera-fixed
& $py scripts/run_video.py --source 'C:\ConsentedVideos\demo.mp4' --device cpu --no-display --zone-config configs/zones/demo_local.json --camera-fixed --risk --risk-config configs/risk_rules.json
& $py scripts/run_system.py --source 'C:\ConsentedVideos\demo.mp4' --mode unified --device cpu --zone-config configs/zones/demo_local.json --camera-fixed --risk --faces --face-consent --save-video --no-ocr
```

The selector uses OpenCV GUI. Its profile is bound to that video digest unless
`--camera-id` explicitly binds it to a fixed camera. Never reuse calibration after
camera movement or a scene/resolution change. `run_video.py --zone` uses original
pixel coordinates; `run_system.py` and `run_live.py --zone` use normalized 0..1.

## Full live RTSP

Read the current camera URL securely instead of putting it in source/history.
Run the probe first, then the pipeline; do not open both connections concurrently.

```powershell
$env:RTSP_URL = [System.Net.NetworkCredential]::new(
    '', (Read-Host 'Current camera RTSP URL' -AsSecureString)
).Password
try {
    & $py test_rtsp.py --headless --seconds 15 --max-frames 120 --open-timeout-ms 20000 --read-timeout-ms 15000
    & $py scripts/run_live.py --mode unified --device cpu --seconds 30 --risk --faces --face-consent --save-video --preview --preview-python $py --no-ocr --zone-config configs/zones/nord2t-presentation-v3.json --camera-id nord2t-presentation --camera-fixed
}
finally {
    Remove-Item Env:RTSP_URL -ErrorAction SilentlyContinue
}
```

Use the saved `nord2t-presentation` profile only for that exact fixed view at
640x480. Otherwise select/calibrate the correct view or omit the zone arguments
for detection-only monitoring. Omit `--preview --preview-python $py` for headless
operation. `--save-video` is independent of preview and optional.

To enable OCR, remove `--no-ocr` and supply
`--ocr-model-dir 'C:\LocalModels\EasyOCR'` containing cached detection/English
weights. The actual old-drive directory was successfully tested on CPU in this
session. Missing OCR weights produce an explicit degraded status and detection
continues. Stop with Ctrl+C, or q/Q/Esc in the preview. See
[live diagnostics](LIVE_SURVEILLANCE.md) for capture stop reasons and deadlines.

No physical camera URL was available during this sprint; these commands were
checked against actual CLI help, not tested against the current camera.

## Synthetic smoke, benchmark and tests

No real people, private video or internet is required after weights are installed:

```powershell
& $py scripts/create_demo_video.py --output outputs/demo/my_synthetic.mp4 --frames 30
& $py scripts/run_system.py --source outputs/demo/my_synthetic.mp4 --mode unified --device cpu --max-frames 12 --risk --faces --face-consent --face-sync --save-video --no-ocr
& $py scripts/benchmark_system.py --device cpu --faces --iterations 10
& $py -m pytest tests -q
```

Synthetic shapes exercise decoding/inference/reporting/recording. They do not
establish real person/face/vehicle accuracy or guarantee an intrusion. Synthetic
track/event fixtures exercise alert transitions in
`tests/test_security_integration.py` and `tests/test_risk.py`.

## Find and inspect outputs

```powershell
$run = Get-ChildItem outputs/system -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $run.FullName 'summary.json')
Get-Content (Join-Path $run.FullName 'risk_events.jsonl') | ForEach-Object { $_ | ConvertFrom-Json } | Format-List track_id,level,score,reasons,evidence
Get-ChildItem $run.FullName
# Live runs: outputs/live/<run>/annotated_live.mp4 and summary.json
# Unified recorded: outputs/system/<run>/annotated.mp4 and summary.json
# Legacy optional modules: outputs/security/<run>/security_summary.json
```

Other files: `events.json`, `events.jsonl`, `crossings.jsonl`, `anpr.jsonl`,
`face_observations.jsonl`, `risk_events.jsonl`, `status.jsonl`. Empty module files
are expected when no relevant observations occur. Benchmarks are written to
`outputs/benchmark.json`. Saved MP4s and reports contain local surveillance data;
remove them according to participant/operator retention agreements.
