"""Model setup, bounded live session and incremental reporting."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

from trinetra.engine.live import LiveEngine, RunningMetric
from trinetra.ingestion.live_transport import LiveCapture, LivePreview


class EventFiles:
    """Flush recoverable JSONL; finalize conventional events.json without retaining history."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.files = {k: (self.directory / name).open("x", encoding="utf-8") for k, name in (
            ("intrusion", "events.jsonl"), ("crossing", "crossings.jsonl"),
            ("anpr", "anpr.jsonl"), ("status", "status.jsonl"))}

    def write(self, kind, event):
        stream = self.files[kind]
        stream.write(json.dumps(event) + "\n")
        stream.flush()

    def close(self):
        for stream in self.files.values():
            stream.close()
        with (self.directory / "events.json").open("x", encoding="utf-8") as output:
            output.write("[\n")
            with (self.directory / "events.jsonl").open(encoding="utf-8") as source:
                first = True
                for line in source:
                    if not first:
                        output.write(",\n")
                    output.write(line.strip())
                    first = False
            output.write("\n]\n")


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
    device = config["device"]
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicit --device cpu required for CPU execution")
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
        if config["no_ocr"]:
            class NoOCR:
                def read(self, image): return OCRResult(raw_text="", confidence=0.0)
            ocr = NoOCR()
        else:
            ocr = EasyOCRProvider(gpu=device != "cpu", download_enabled=False)
            _ = ocr.reader  # Fail offline and before opening a camera if OCR weights are missing.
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
    polygon = config["zone"] or [(p[0]/1280, p[1]/720) for p in defaults["zone"]["polygon"]]
    return LiveEngine(model, tracker() if model else None, polygon,
                      vehicle_detector=vehicles, vehicle_tracker=tracker() if vehicles else None,
                      anpr=anpr, debounce=config["debounce"], max_gap=config["max_gap"],
                      anpr_interval=config["anpr_interval"], max_anpr_tracks=config["anpr_tracks"],
                      max_tracks=config["max_tracks"], event_sink=event_sink)


def run_session(config):
    capture = preview = monitor = engine = events = None
    started = first_frame = None
    stop_reason = "initialization_failed"
    stage = "models"
    stale_frames = 0
    scheduled_drops = 0
    summary = {"mode": config["mode"], "device": config["device"], "source_type": "rtsp",
               "recording": False, "timestamp": datetime.now(timezone.utc).isoformat()}
    summary["settings"] = {key: config[key] for key in (
        "seconds", "confidence", "vehicle_conf", "plate_conf", "imgsz", "max_fps", "track_buffer",
        "debounce", "max_gap", "max_frame_age", "anpr_interval", "anpr_tracks", "max_tracks", "no_ocr", "zone")}
    try:
        events = EventFiles(config["output_dir"])
        engine = build_engine(config, events.write)
        if config["preview"]:
            stage = "preview"
            preview = LivePreview(config["preview_python"])
            if not preview.ready.wait(10):
                raise RuntimeError("GUI startup failed")
        stage = "capture"
        print("TRINETRA_READY", flush=True)
        monitor = ResourceMonitor()
        capture = LiveCapture(config["url"], config["open_timeout_ms"], config["read_timeout_ms"])
        # Discard the caller's copy; capture already received its private configuration.
        config.pop("url", None)
        started = time.perf_counter()
        next_process = started
        last_received = started
        stop_reason = "duration_limit"
        while True:
            now = time.perf_counter()
            if first_frame is not None and now - first_frame >= config["seconds"]:
                break
            if first_frame is None and now - started > config["open_timeout_ms"]/1000 + 10:
                stop_reason = "open_deadline"
                break
            if preview and preview.process.poll() is not None:
                stop_reason = "preview_closed" if preview.process.returncode == 0 else "preview_failed"
                break
            if capture.frames.closed:
                stop_reason = capture.status
                break
            item = capture.frames.get(timeout=0.05)
            if item is None:
                if now - last_received > config["read_timeout_ms"]/1000 + 2:
                    stop_reason = "read_deadline"
                    break
                continue
            meta, frame = item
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
            annotated = engine.process(frame, meta["captured_at"], capture.frames.dropped + scheduled_drops + stale_frames)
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
        if capture:
            capture.close()
            summary.update(frames_received=capture.frames.received, overwritten_frames=capture.frames.dropped,
                           scheduled_drops=scheduled_drops, stale_frames_discarded=stale_frames)
        if preview:
            summary["preview_frames_overwritten"] = preview.frames.dropped
            preview.close()
        if engine:
            if engine.anpr:
                summary["anpr_shutdown_clean"] = engine.finish_anpr()
            summary.update(engine.summary())
            summary["degraded"] = engine.anpr_errors > 0 or not summary.get("anpr_shutdown_clean", True)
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
        summary["measurement_notes"] = (
            "Frame age starts at local decode, not camera exposure. Preview paint/network latency excluded. "
            "GPU utilization/memory are device-wide; RSS is inference process only. "
            "Latency percentiles cover the latest 120 samples. OCR readings are unverified predictions.")
        with (Path(config["output_dir"]) / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return 0 if summary.get("ok") else 1
