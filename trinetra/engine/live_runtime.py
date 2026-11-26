"""Model setup, bounded live session and incremental reporting."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

from trinetra.engine.live import LiveEngine, RunningMetric
from trinetra.events.jsonl import JsonlEventFiles
from trinetra.ingestion.live_transport import LiveCapture, LivePreview
from trinetra.ingestion.live_recording import LiveRecorder, recording_metadata


class EventFiles(JsonlEventFiles):
    """Flush recoverable JSONL; finalize conventional events.json without retaining history."""
    def __init__(self, directory):
        super().__init__(directory, (
            ("intrusion", "events.jsonl"), ("crossing", "crossings.jsonl"),
            ("anpr", "anpr.jsonl"), ("status", "status.jsonl"),
            ("face", "face_observations.jsonl"), ("risk", "risk_events.jsonl")))

    def close(self):
        super().close()
        if "intrusion" not in self.files:
            return
        try:
            with ((self.directory / "events.jsonl").open(encoding="utf-8") as source,
                  (self.directory / "events.json").open("x", encoding="utf-8") as output):
                output.write("[\n")
                first = True
                for line in source:
                    try:
                        json.loads(line)
                    except json.JSONDecodeError:
                        self.errors["incomplete:intrusion"] += 1
                        continue
                    if not first:
                        output.write(",\n")
                    output.write(line.strip())
                    first = False
                output.write("\n]\n")
        except (OSError, UnicodeError):
            self.errors["finalize:intrusion"] += 1


class ResourceMonitor:
    """Constant-memory 1 Hz process RSS and device-wide nvidia-smi samples."""
    def __init__(self):
        self.metrics = {k: RunningMetric() for k in ("rss_mib", "gpu_utilization_percent", "gpu_memory_mib")}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            import psutil
            process = psutil.Process()
        except ImportError:
            process = None
        while not self.stop.is_set():
            if process:
                self.metrics["rss_mib"].add(process.memory_info().rss / 1048576)
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits", "--id=0"], capture_output=True, text=True,
                    timeout=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode == 0:
                    util, memory = [float(v.strip()) for v in result.stdout.strip().split(",")]
                    self.metrics["gpu_utilization_percent"].add(util)
                    self.metrics["gpu_memory_mib"].add(memory)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(1)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        return {k: v.report() for k, v in self.metrics.items()}


def build_engine(config, event_sink):
    import torch
    import yaml
    from trinetra.perception.detector import YOLODetector
    from trinetra.perception.tracker import ByteTrackTracker
    from trinetra.anpr.live import LiveANPR
    from trinetra.anpr.plate_detector import UltralyticsPlateDetector
    from trinetra.anpr.ocr import EasyOCRProvider
    from trinetra.anpr.processor import ANPRProcessor
    from trinetra.anpr.track_integrator import VehicleTrackANPRIntegrator
    from trinetra.anpr.video_diagnostic import DEFAULT_VEHICLE_CLASSES, is_vehicle_class
    from trinetra.anpr.models import OCRResult

    with open("trinetra/config.yaml", encoding="utf-8") as f:
        defaults = yaml.safe_load(f)
    from trinetra.perception.device import resolve_device
    device = resolve_device(config["device"])
    config["resolved_device"] = device
    mode = config["mode"]
    model = None
    vehicles = None
    anpr = None
    tracker_cfg = defaults["tracker"]
    def tracker():
        return ByteTrackTracker(track_activation_threshold=tracker_cfg["track_activation_threshold"],
            lost_track_buffer=config["track_buffer"], minimum_matching_threshold=tracker_cfg["minimum_matching_threshold"],
            frame_rate=max(1, round(config["max_fps"])))
    if mode != "anpr":
        classes = defaults["model"]["target_classes"]
        if mode == "unified":
            classes = [c for c in classes if not is_vehicle_class(c)]
        model = YOLODetector(model_path="models/detection/yolo11n.pt", target_classes=classes,
                             confidence_threshold=config["confidence"], device=device, imgsz=config["imgsz"])
    if mode != "surveillance":
        vehicles = YOLODetector(model_path="models/vehicle/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
                                target_classes=DEFAULT_VEHICLE_CLASSES, confidence_threshold=config["vehicle_conf"],
                                device=device, imgsz=config["imgsz"])
        vehicles.target_classes = [n for n in vehicles.model.names.values() if is_vehicle_class(n)]
        plate = UltralyticsPlateDetector(confidence_threshold=config["plate_conf"], device=device)
        class NoOCR:
            def read(self, image): return OCRResult(raw_text="", confidence=0.0)
        if config["no_ocr"]:
            ocr = NoOCR()
        else:
            try:
                ocr = EasyOCRProvider(gpu=device != "cpu", download_enabled=False,
                                     model_directory=config.get("ocr_model_dir"))
                _ = ocr.reader
            except Exception:
                ocr = NoOCR()
                config.setdefault("startup_warnings", []).append("ocr_unavailable")
                event_sink("status", {"event_type": "OCR_UNAVAILABLE", "reason": "check_local_ocr_models"})
        processor = ANPRProcessor(plate, ocr, save_crops=False)
        integrator = VehicleTrackANPRIntegrator(processor,
            vehicle_classes=[n.lower() for n in vehicles.target_classes])
        anpr = LiveANPR(integrator)
    # Preload and warm inference before beginning the capture/measurement interval.
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    if model is not None:
        model.detect(blank)
    if vehicles is not None:
        vehicles.detect(blank)
        plate.detect(blank)
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    profile = config.get("zone_profile")
    polygon = profile["polygon"] if profile else config.get("zone")
    from trinetra.engine.security import build_security
    security = build_security(config, event_sink)
    return LiveEngine(model, tracker() if model else None, polygon,
                      vehicle_detector=vehicles, vehicle_tracker=tracker() if vehicles else None,
                      anpr=anpr, debounce=config["debounce"], max_gap=config["max_gap"],
                      anpr_interval=config["anpr_interval"], max_anpr_tracks=config["anpr_tracks"],
                      max_tracks=config["max_tracks"], event_sink=event_sink,
                      zone_resolution=profile["resolution"] if profile else None,
                      security=security, time_base=config.get("time_base", "monotonic_decode"))


def run_session(config, *, on_frame=None, on_event=None, before_frame=None):
    capture = preview = recorder = monitor = engine = events = None
    started = first_frame = None
    stop_reason = "initialization_failed"
    stage = "models"
    stale_frames = 0
    scheduled_drops = 0
    capture_read = RunningMetric()
    summary = {"mode": config["mode"], "device": config["device"], "source_type": "rtsp",
               "recording": config.get("save_video", False), "timestamp": datetime.now(timezone.utc).isoformat()}
    summary["monitoring_mode"] = config.get("monitoring_mode", "polygon" if config.get("zone") else "detection-only")
    summary["video"] = recording_metadata(summary["recording"],
        Path(config["output_dir"]) / "annotated_live.mp4" if summary["recording"] else None,
        config.get("video_fps", 20) if summary["recording"] else None)
    summary["settings"] = {key: config[key] for key in (
        "seconds", "confidence", "vehicle_conf", "plate_conf", "imgsz", "max_fps", "track_buffer",
        "debounce", "max_gap", "max_frame_age", "anpr_interval", "anpr_tracks", "max_tracks", "no_ocr", "zone")}
    try:
        events = EventFiles(config["output_dir"])
        def emit(kind, event):
            events.write(kind, event)
            if on_event is not None:
                on_event(kind, event)
        engine = build_engine(config, emit)
        if config["preview"]:
            stage = "preview"
            preview = LivePreview(config["preview_python"])
            if not preview.ready.wait(10):
                raise RuntimeError("GUI startup failed")
        if summary["recording"]:
            try:
                recorder = LiveRecorder(config["output_dir"], config.get("video_fps", 20))
            except Exception:
                summary["video"].update(status="failed", errors=["writer_startup_failed"])
        stage = "capture"
        print("TRINETRA_READY", flush=True)
        monitor = ResourceMonitor()
        capture = LiveCapture(config["url"], config["open_timeout_ms"], config["read_timeout_ms"],
            config.get("first_frame_timeout_ms", 15000), config.get("capture_retries", 1),
            config.get("retry_delay_seconds", 1.0))
        # Discard the caller's copy; capture already received its private configuration.
        config.pop("url", None)
        started = time.perf_counter()
        next_process = started
        last_received = started
        stop_reason = "duration_limit"
        startup_limit = 10 + (config.get("capture_retries", 1) + 1) * (
            (config["open_timeout_ms"] + config.get("first_frame_timeout_ms", 15000))/1000
            + config.get("retry_delay_seconds", 1.0))
        previous_attempt = None
        while True:
            now = time.perf_counter()
            if (Path(config["output_dir"]) / "stop.request").exists():
                stop_reason = "interrupted"
                break
            if first_frame is not None and now - first_frame >= config["seconds"]:
                break
            if first_frame is None and now - started > startup_limit:
                stop_reason = "open_deadline"
                break
            phase_age = now - getattr(capture, "status_at", now)
            if getattr(capture, "status", "starting") == "opened" and phase_age > config.get("first_frame_timeout_ms", 15000)/1000 + 2:
                stop_reason = "first_frame_deadline"
                break
            if getattr(capture, "status", "starting") == "opening" and phase_age > config["open_timeout_ms"]/1000 + 2:
                stop_reason = "open_deadline"
                break
            if preview and preview.process.poll() is not None:
                stop_reason = "preview_closed" if preview.process.returncode == 0 else "preview_failed"
                break
            item = capture.frames.get(timeout=0.05)
            if item is None:
                if capture.frames.closed:
                    stop_reason = capture.status
                    break
                # Worker startup and RTSP opening use the first-frame/open
                # deadline above. Only time an established frame stream here.
                if first_frame is not None and getattr(capture, "status", "streaming") not in ("opening", "opened", "retry_wait") and now - last_received > config["read_timeout_ms"]/1000 + 2:
                    stop_reason = "read_deadline"
                    break
                continue
            meta, frame = item
            if "capture_read_ms" in meta:
                capture_read.add(meta["capture_read_ms"])
            now = time.perf_counter()
            last_received = now
            if first_frame is None:
                first_frame = now
            if now - meta["captured_at"] > config["max_frame_age"]:
                stale_frames += 1
                continue
            if now < next_process:
                scheduled_drops += 1
                continue
            next_process = now + 1/config["max_fps"]
            stage = "inference"
            if previous_attempt is not None and previous_attempt != meta.get("attempt"):
                engine.reset_tracking("capture_reconnected")
            previous_attempt = meta.get("attempt")
            if before_frame is not None:
                before_frame(engine)
            engine.capture_sequence = meta.get("sequence")
            annotated = engine.process(frame, meta["captured_at"], capture.frames.dropped + scheduled_drops + stale_frames)
            if on_frame is not None:
                on_frame(annotated, engine, capture.frames.dropped + scheduled_drops + stale_frames)
            if recorder:
                recorder.submit(annotated, time.perf_counter() - first_frame)
            if preview:
                preview.show(annotated)
            stage = "capture"
        summary["ok"] = engine.frames > 0 and stop_reason in ("duration_limit", "preview_closed")
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        summary["ok"] = False
    except Exception as exc:
        # Never serialize exception text or configuration: it may contain a URL.
        stop_reason = stage + "_failed"
        summary.update(ok=False, error_type=type(exc).__name__)
    finally:
        measurement_end = time.perf_counter()
        summary["stop_reason"] = stop_reason
        summary["capture_read_ms"] = capture_read.report()
        summary["resolved_device"] = config.get("resolved_device", config["device"])
        summary["startup_warnings"] = config.get("startup_warnings", [])
        if recorder:
            summary["video"] = recorder.close(
                max(0.0, measurement_end - first_frame) if first_frame is not None else 0.0)
        if capture:
            capture.close()
            summary["capture"] = {"status": getattr(capture, "status", "unknown"),
                "diagnostics": list(getattr(capture, "diagnostics", [])),
                "worker_exit_code": getattr(getattr(capture, "process", None), "returncode", None),
                "open_timeout_ms": config["open_timeout_ms"], "read_timeout_ms": config["read_timeout_ms"],
                "first_frame_timeout_ms": config.get("first_frame_timeout_ms", 15000),
                "capture_retries": config.get("capture_retries", 1)}
            summary.update(frames_received=capture.frames.received, overwritten_frames=capture.frames.dropped,
                           scheduled_drops=scheduled_drops, stale_frames_discarded=stale_frames)
        if preview:
            summary["preview_frames_overwritten"] = preview.frames.dropped
            preview.close()
        if engine:
            if getattr(engine, "security", None):
                engine.security.close(getattr(engine, "previous_time", None))
            if engine.anpr:
                summary["anpr_shutdown_clean"] = engine.finish_anpr()
            summary.update(engine.summary())
            summary["degraded"] = (engine.anpr_errors > 0 or not summary.get("anpr_shutdown_clean", True)
                                   or bool(summary["video"]["errors"]) or summary.get("fence_suspended", False)
                                   or bool(getattr(engine, "security", None) and engine.security.degraded)
                                   or bool(config.get("startup_warnings")))
            if summary["degraded"]:
                summary["ok"] = False
        if first_frame is not None:
            duration = measurement_end - first_frame
            summary.update(elapsed_seconds=round(duration, 3),
                           throughput_fps=round(engine.frames / max(.001, duration), 3))
            if capture:
                summary["receiving_fps"] = round(capture.frames.received / max(.001, duration), 3)
        if monitor:
            summary["resources"] = monitor.close()
        try:
            import torch
            if torch.cuda.is_available():
                summary["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/1048576, 2)
        except Exception:
            pass
        if events:
            events.close()
            summary["event_persistence_errors"] = dict(events.errors)
            if events.errors:
                summary.update(ok=False, degraded=True)
        summary["measurement_notes"] = (
            "Frame age starts at local decode, not camera exposure. Preview paint/network latency excluded. "
            "GPU utilization/memory are device-wide; RSS is inference process only. "
            "Latency percentiles cover the latest 120 samples. OCR readings are unverified predictions.")
        summary["video"]["pacing"] = (
            "Constant encoded FPS; timestamp sample-and-hold of annotated frames. Repeated frames "
            "are held observations, not new inference. Timeline starts at first received frame.")
        with (Path(config["output_dir"]) / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return 0 if summary.get("ok") else 1
