"""Bounded TRINETRA live surveillance. RTSP_URL is the only camera URL input."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_rtsp import SafeParser, positive_float, positive_int, parse_args as parse_url
from trinetra.zones.configuration import add_monitoring_args, monitoring_mode, load_profile, validate_polygon
from trinetra.engine.security import add_security_args, validate_security_args


def parse_args(argv=None, recorded_source=None):
    p = SafeParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", choices=("surveillance", "anpr", "unified"), default="unified")
    p.add_argument("--seconds", type=positive_float, default=30)
    p.add_argument("--device", choices=("auto", "cuda", "cuda:0", "0", "cpu"), default="auto")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--save-video", action="store_true", help="Record annotated output in the unique run folder")
    p.add_argument("--video-fps", type=positive_float, default=20,
                   help="Encoded CFR rate (default 20); timestamp pacing holds/drops annotations")
    p.add_argument("--preview-python", default=str(ROOT / ".venv-rtsp/Scripts/python.exe"))
    p.add_argument("--confidence", type=positive_float, default=.35)
    p.add_argument("--vehicle-conf", type=positive_float, default=.35)
    p.add_argument("--plate-conf", type=positive_float, default=.25)
    p.add_argument("--imgsz", type=positive_int, default=640)
    p.add_argument("--max-fps", type=positive_float, default=20)
    p.add_argument("--track-buffer", type=positive_int, default=30)
    p.add_argument("--debounce", type=positive_float, default=1.2)
    p.add_argument("--max-gap", type=positive_float, default=1.0,
                   help="Reset tracking/dwell after this gap between observed frames (seconds)")
    p.add_argument("--max-frame-age", type=positive_float, default=.5)
    p.add_argument("--anpr-interval", type=positive_float, default=1.0)
    p.add_argument("--anpr-tracks", type=positive_int, default=2)
    p.add_argument("--max-tracks", type=positive_int, default=128)
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--ocr-model-dir", help="Existing EasyOCR model directory; downloads remain disabled")
    p.add_argument("--open-timeout-ms", type=positive_int, default=20000)
    p.add_argument("--read-timeout-ms", type=positive_int, default=5000)
    p.add_argument("--first-frame-timeout-ms", type=positive_int, default=15000)
    p.add_argument("--capture-retries", type=int, choices=range(4), default=1)
    p.add_argument("--retry-delay-seconds", type=positive_float, default=1.0)
    p.add_argument("--zone", help="JSON polygon using normalized x,y coordinates from 0 to 1")
    add_monitoring_args(p)
    add_security_args(p)
    args = p.parse_args(argv)
    validate_security_args(args, p)
    try:
        args.monitoring_mode = monitoring_mode(args)
        args.zone_profile = load_profile(args.zone_config, source=recorded_source, camera_id=args.camera_id) if args.zone_config else None
    except (ValueError, OSError):
        p.error("Invalid monitoring configuration: polygon requires a zone, --camera-fixed and matching profile camera ID")
    if args.seconds > 300 or args.max_fps > 120 or args.max_tracks > 512 or args.anpr_tracks > 8:
        p.error("Live demonstration bounds exceeded")
    if max(args.confidence, args.vehicle_conf, args.plate_conf) > 1:
        p.error("Confidence must be in (0, 1]")
    if args.video_fps > 60:
        p.error("Encoded video FPS must not exceed 60")
    if max(args.open_timeout_ms, args.read_timeout_ms, args.first_frame_timeout_ms) > 120000 or args.retry_delay_seconds > 10:
        p.error("Capture timeout bounds exceeded")
    if args.zone:
        try:
            zone = json.loads(args.zone)
            args.zone = validate_polygon(zone)
        except (TypeError, ValueError):
            p.error("Invalid zone")
    return args


def terminate_session(process):
    if os.name == "nt":
        # Kill only the exact child PID and descendants, including stalled I/O workers.
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    else:
        import signal
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def main(argv=None):
    args = parse_args(argv)
    url = parse_url([]).url
    required = []
    if args.mode != "anpr":
        required.append("models/detection/yolo11n.pt")
    if args.mode != "surveillance":
        required += ["models/anpr/plate_detector.pt",
                     "models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"]
    if any(not (ROOT / name).is_file() for name in required):
        print("Required local checkpoint missing. No download or camera connection attempted.")
        return 1
    if args.preview and not Path(args.preview_python).is_file():
        print("Preview interpreter missing. Use the existing .venv-rtsp interpreter.")
        return 1
    directory = ROOT / "outputs/live" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    config = vars(args)
    config.update(url=url, output_dir=str(directory))
    env = os.environ.copy()
    env.pop("RTSP_URL", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    print(f"TRINETRA {args.mode}: initializing local models; source URL hidden.")
    print(f"Reports: {directory}")
    process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--session"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=env, cwd=ROOT, start_new_session=os.name != "nt",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
    ready = threading.Event()
    def drain():
        for line in iter(process.stdout.readline, b""):
            if line.strip() == b"TRINETRA_READY":
                ready.set()
    threading.Thread(target=drain, daemon=True).start()
    reason = None
    try:
        process.stdin.write(json.dumps(config).encode("utf-8"))
        process.stdin.close()
        config.pop("url", None)
        start = time.perf_counter()
        live_start = None
        while process.poll() is None:
            now = time.perf_counter()
            if ready.is_set() and live_start is None:
                live_start = now
                print(f"Models ready; bounded {args.seconds:g}-second live run starting.")
            if live_start is None and now - start > 180:
                reason = "model_startup_deadline"
                break
            if live_start is not None and now-live_start > (
                    args.seconds + (args.capture_retries + 1) * (
                        (args.open_timeout_ms + args.first_frame_timeout_ms)/1000 + args.retry_delay_seconds)
                    + 25 + (10 if args.save_video else 0)):
                reason = "session_deadline"
                break
            time.sleep(.1)
    except KeyboardInterrupt:
        reason = "interrupted"
        # Let normal session cleanup finalize optional MP4 output before using
        # the existing hard process-tree termination fallback.
        (directory / "stop.request").touch(exist_ok=False)
        try:
            process.wait(timeout=25)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass
    finally:
        if process.poll() is None:
            terminate_session(process)
        process.stdout.close()
    report = directory / "summary.json"
    if reason:
        with (directory / "interruption.json").open("x", encoding="utf-8") as f:
            json.dump({"ok": False, "stop_reason": reason, "reports_may_be_partial": not report.is_file()}, f)
        print(f"Stopped: {reason}. Final report available: {report.is_file()}.")
        return 130 if reason == "interrupted" else 124
    if report.is_file():
        summary = json.loads(report.read_text(encoding="utf-8"))
        for key in ("ok", "degraded", "stop_reason", "frames_processed", "throughput_fps", "intrusion_events", "anpr_errors", "nonempty_ocr_readings"):
            print(f"{key}: {summary.get(key)}")
        print(f"Summary: {report}")
    else:
        print("Session failed before final report. Inspect dependency/checkpoint readiness offline.")
    return process.returncode or (0 if report.is_file() else 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--session"]:
        from trinetra.engine.live_runtime import run_session
        raise SystemExit(run_session(json.load(sys.stdin)))
    raise SystemExit(main())
