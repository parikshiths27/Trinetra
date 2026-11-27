# Configurable virtual fencing

No zone is enabled by default. `run_video.py`, `run_live.py` and
`run_v03_experiments.py` default to **detection-only**: object detection, ByteTrack
tracking, labels, annotated output and telemetry still work. Intrusion events
remain empty. Live ANPR selection is independent of fence mode.

```powershell
python scripts/run_video.py --source data/raw/test.mp4 --monitoring-mode detection-only --eval --no-display
```

For interactive live line or polygon editing, see the [dashboard fence editor](DASHBOARD.md#draw-and-use-a-fence).

## Select and save a polygon

Use a representative decoded frame of a fixed-view video. The selector needs an
existing GUI-enabled OpenCV interpreter, but no YOLO, tracker or ANPR models.
For this project's separate GUI environment, replace `python` in the selector
command with `.\.venv-rtsp\Scripts\python.exe`; inference stays in its current environment.

```powershell
python scripts/select_zone.py --source data/raw/test.mp4 --frame 30 --output configs/zones/test.json --camera-fixed
python scripts/run_video.py --source data/raw/test.mp4 --monitoring-mode polygon --zone-config configs/zones/test.json --camera-fixed --eval --no-display
```

`--frame` is zero-based (default 0). Click vertices in perimeter order around the
restricted **ground area**. Right-click or U undoes the last vertex; R resets;
S validates and saves; Q, Escape or closing the window cancels without saving.
At least 3 and at most 64 vertices are allowed. Duplicate vertices, intersecting
edges, zero area and out-of-frame/nonfinite coordinates are rejected. Do not
repeat the first vertex to close the polygon. Existing profiles are never overwritten;
choose a new output filename when replacing a zone.

The preview fits within 1280x720. Clicks map back to the original frame, regardless
of preview size. Profiles store normalized coordinates with explicit original
`[width, height]`; mapping uses `x * (width - 1), y * (height - 1)`. YOLO `--imgsz`
does not change the fence coordinate system. Detection boxes, bottom-center
reference points and fences all refer to the decoded frame.

By default a profile binds to a SHA-256 digest of the entire video, not its name.
Moving or renaming an identical file works; replacing it with unrelated footage
does not. Loading a video profile reads the file to verify this digest.

## Reuse for a named camera/view

For recordings from the same unchanged camera view, create a camera-bound profile
with an explicit ID. Use a different ID for each lens/view/PTZ preset.

```powershell
python scripts/select_zone.py --source data/raw/gate_reference.mp4 --camera-id gate-east-view1 --output configs/zones/gate-east.json --camera-fixed
python scripts/run_video.py --source data/raw/gate_recording.mp4 --zone-config configs/zones/gate-east.json --camera-id gate-east-view1 --camera-fixed
python scripts/run_live.py --mode surveillance --zone-config configs/zones/gate-east.json --camera-id gate-east-view1 --camera-fixed --save-video
```

An exact matching `--camera-id` is required on every use. It is an operator
assertion about the view, not camera authentication or automatic scene matching.
Profiles are loaded only when explicitly requested; nothing searches for or reuses
a zone based on a video basename. Camera URLs and credentials are not saved in profiles.

Version 1 JSON contains `mode: "polygon"`, `coordinates: "normalized"`,
`resolution: [width, height]`, `polygon`, `reference_frame`, `fixed_camera: true`,
and `source`, either `{"kind":"video","sha256":"..."}` or
`{"kind":"camera","id":"gate-east-view1"}`.

## Modes, migration and limitations

- `--monitoring-mode detection-only` explicitly disables fencing. Combining it
  with any zone is an error, so a stale polygon cannot silently win.
- `--monitoring-mode polygon` requires `--zone` or `--zone-config`. An explicit
  zone also selects polygon mode when the mode flag is omitted.
- All polygon CLI runs now require **`--camera-fixed`**. This acknowledges that
  the camera and scene remain fixed throughout the monitored interval. Saved
  profile acknowledgement alone does not replace this per-run check.
- Legacy `run_video.py` and experiment `--zone` JSON arrays/files still use
  **original-frame pixels**, without scaling. Live `--zone` still uses normalized
  **0..1** coordinates. Add `--camera-fixed` to old commands. Legacy arrays have
  no source binding; prefer the selector's `--zone-config` profiles for reuse.
- The shared YAML `zone.polygon` fallback was removed. Old YAML zone entries are
  ignored. Migrate them by selecting a zone on the actual source; do not transfer
  the former 1280x720 rectangle to unrelated videos. Other YAML settings remain.
- Reference resolution must match exactly, including same-aspect-ratio resizes.
  Reselect for any new resolution, crop, rotation or lens/view change. Recorded
  runs reject mismatched profiles before model construction and stop on any
  decoded-frame size change. Live runs suspend the fence, clear tracking/dwell on
  size changes and keep detection running, reporting suspension in the HUD,
  status log and summary. Returning to the old size does not re-enable fencing.
- **Camera motion at unchanged resolution is not automatically detected.** Use
  detection-only for moving cameras, shake, pan/tilt/zoom or edited footage. Stop
  polygon monitoring and reselect after movement or scene changes. No image
  registration, automatic physical-fence detection or calibration is performed.
- The line editor uses a finite segment. A return crossing generates another
  event. An initial observation inside a polygon establishes presence. An entry
  score requires an observed outside-to-inside transition and debounce confirmation.
  Records include observation-quality evidence when entry is uncertain.

Evaluation `summary.json` and live summaries report `monitoring_mode`; the HUD
identifies detection-only, polygon or suspended fencing. Use event ground truth
only when it corresponds to the selected polygon and monitoring mode.

## Offline verification

```powershell
python -B -m pytest -q
```

`tests/test_zone_configuration.py` covers mode conflicts, malformed polygons,
source bindings, resolution rejection, original-frame click mapping, selector
save/cancel, detection-only output and telemetry, and preserved polygon debounce.
It uses synthetic footage, mocked GUI calls and fake detectors; it opens no
camera and downloads no models. Existing geometry, event, tracking, ingestion,
ANPR and live-recording regression tests also remain in the suite.
