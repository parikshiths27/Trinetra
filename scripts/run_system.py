"""Unified recorded-video demo: shared live engine, vehicles/ANPR, optional faces/risk.

Uses one decoder. Source timing is media seconds, independent of processing FPS.
Additional options match scripts/run_live.py (including normalized --zone).
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_rtsp import SafeParser, positive_int
from scripts.run_live import parse_args as live_args
from trinetra.engine.live_runtime import EventFiles, ResourceMonitor, build_engine
from trinetra.ingestion.file_source import FileVideoSource


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = SafeParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--source", required=True, help="Local recorded video only")
    parser.add_argument("--max-frames", type=positive_int)
    parser.add_argument("--output-root", default="outputs/system")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        live_args(["--help"])
    recorded, remaining = parser.parse_known_args(argv)
    if not Path(recorded.source).is_file():
        parser.error("A local recorded video is required")
    args = live_args(remaining, recorded_source=recorded.source)
    if args.preview:
        parser.error("Recorded system demo is headless; inspect saved MP4 or use run_video.py --display")
    args.source, args.max_frames, args.output_root = recorded.source, recorded.max_frames, recorded.output_root
    return args


def run_recorded(config):
    import cv2
    directory = Path(config["output_dir"])
    source = engine = writer = monitor = events = None
    frames = written = 0
    started = None
    summary = dict(ok=False, source_type="recorded_video", time_base="video_seconds", mode=config["mode"],
                   stop_reason="initialization_failed", timestamp=datetime.now(timezone.utc).isoformat())
    video_path = directory / "annotated.mp4"
    try:
        events = EventFiles(directory)
        source = FileVideoSource(config["source"])
        fps = source.get_fps()
        width, height = source.get_width(), source.get_height()
        if not 0 < fps <= 240:
            raise ValueError("Unsupported source FPS")
        profile = config.get("zone_profile")
        if profile and profile["resolution"] != [width, height]:
            raise ValueError("Zone profile resolution differs from video")
        config.update(time_base="video_seconds", max_fps=fps)
        engine = build_engine(config, events.write)
        if config.get("save_video"):
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Video writer failed")
        monitor = ResourceMonitor()
        started = time.perf_counter()
        summary["stop_reason"] = "end_of_video"
        while source.is_opened():
            if config.get("max_frames") and frames >= config["max_frames"]:
                summary["stop_reason"] = "frame_limit"
                break
            if (directory / "stop.request").exists():
                summary["stop_reason"] = "interrupted"
                break
            ok, frame = source.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError("Video resolution changed")
            annotated = engine.process(frame, frames/fps)
            frames += 1
            if writer:
                writer.write(annotated)
                written += 1
        summary["ok"] = frames > 0 and summary["stop_reason"] in ("frame_limit", "end_of_video")
        summary.update(source_fps=fps, media_seconds=round(frames/fps, 3))
    except KeyboardInterrupt:
        summary["stop_reason"] = "interrupted"
    except Exception as exc:
        summary.update(stop_reason="processing_failed", error_type=type(exc).__name__)
    finally:
        if started is not None:
            elapsed = time.perf_counter()-started
            summary.update(processing_seconds=round(elapsed, 3), throughput_fps=round(frames/max(.001, elapsed), 3))
        if source:
            source.release()
        if writer:
            writer.release()
        if engine:
            if engine.security:
                engine.security.close(engine.previous_time)
            if engine.anpr:
                summary["anpr_shutdown_clean"] = engine.finish_anpr()
            summary.update(engine.summary())
            summary["degraded"] = bool(engine.anpr_errors or (engine.security and engine.security.degraded)
                or not summary.get("anpr_shutdown_clean", True) or config.get("startup_warnings") or engine.fence_suspended)
        summary.update(resolved_device=config.get("resolved_device"), startup_warnings=config.get("startup_warnings", []))
        summary["video"] = dict(enabled=bool(config.get("save_video")), written_frames=written, decoded_frames=0)
        if written:
            check = cv2.VideoCapture(str(video_path))
            try:
                while True:
                    ok, _ = check.read()
                    if not ok:
                        break
                    summary["video"]["decoded_frames"] += 1
            finally:
                check.release()
            summary["video"]["finalized"] = summary["video"]["decoded_frames"] == written
            if not summary["video"]["finalized"]:
                summary["degraded"] = True
        if summary.get("degraded"):
            summary["ok"] = False
        if monitor:
            summary["resources"] = monitor.close()
        if events:
            events.close()
            summary["event_persistence_errors"] = dict(events.errors)
            if events.errors:
                summary.update(ok=False, degraded=True)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if summary["ok"] else 1


def main(argv=None):
    args = parse_args(argv)
    required = ["models/detection/yolo11n.pt"] if args.mode != "anpr" else []
    if args.mode != "surveillance":
        required += ["models/anpr/plate_detector.pt", "models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"]
    if any(not (ROOT / name).is_file() for name in required):
        print("Required local checkpoint missing; no downloads attempted.")
        return 1
    directory = Path(args.output_root) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Unified recorded-video reports: {directory}")
    return run_recorded(dict(vars(args), output_dir=str(directory)))


if __name__ == "__main__":
    raise SystemExit(main())
