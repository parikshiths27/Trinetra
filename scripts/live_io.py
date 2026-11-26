"""Internal capture/viewer workers. No command-line camera credentials."""
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinetra.ingestion.live_transport import LatestFrame, receive_packet, send_packet


def capture_stream(config, channel, stopped, source_factory=None, clock=time.perf_counter):
    """One sequential connection at a time; bounded attempts and sanitized diagnostics."""
    if source_factory is None:
        from trinetra.ingestion import create_video_source
        source_factory = create_video_source
    sequence = 0
    for attempt in range(config.get("capture_retries", 1) + 1):
        source = None
        stage = "open"
        started = clock()
        def status(value, **fields):
            send_packet(channel, dict(kind="status", status=value, attempt=attempt + 1,
                                     elapsed_seconds=round(clock() - started, 3), **fields))
        if stopped.is_set():
            status("cancelled")
            return
        try:
            status("opening")
            # OpenCV's read timeout is fixed at open. The supervisor enforces the
            # shorter established-stream deadline after the first frame.
            source = source_factory(config["url"], open_timeout_ms=config["open_timeout_ms"],
                read_timeout_ms=max(config["read_timeout_ms"], config.get("first_frame_timeout_ms", 15000)),
                probe_resolution=False)
            status("opened", open_seconds=round(clock() - started, 3))
            stage = "first_frame"
            opened = clock()
            while not stopped.is_set():
                read_started = clock()
                ok, frame = source.read()
                captured_at = clock()
                if not ok or frame is None or frame.size == 0:
                    read_seconds = captured_at-read_started
                    limit = config.get("first_frame_timeout_ms", 15000) if stage == "first_frame" else config["read_timeout_ms"]
                    failure = "first_frame_failed" if stage == "first_frame" else "read_failed"
                    if read_seconds >= limit/1000:
                        failure = "first_frame_timeout" if stage == "first_frame" else "read_stall"
                    status(failure, read_seconds=round(read_seconds, 3))
                    break
                if frame.nbytes > 3840 * 2160 * 3:
                    status("frame_too_large")
                    return
                if stage == "first_frame":
                    status("streaming", first_frame_seconds=round(captured_at - opened, 3))
                stage = "read"
                sequence += 1
                send_packet(channel, {"kind": "frame", "width": frame.shape[1], "height": frame.shape[0],
                    "sequence": sequence, "attempt": attempt + 1, "captured_at": captured_at,
                    "capture_read_ms": (captured_at - read_started) * 1000}, frame.tobytes())
            if stopped.is_set():
                status("cancelled")
                return
        except (BrokenPipeError, OSError) as exc:
            # OSError may come from the decoder or from the private transport.
            if isinstance(exc, BrokenPipeError):
                return
            failure = "open_timeout" if stage == "open" and clock()-started >= config["open_timeout_ms"]/1000 else stage + "_failed"
            status(failure, error_type=type(exc).__name__)
        except Exception as exc:
            failure = "open_timeout" if stage == "open" and clock()-started >= config["open_timeout_ms"]/1000 else stage + "_failed"
            status(failure, error_type=type(exc).__name__)
        finally:
            if source is not None:
                try:
                    source.release()
                except Exception:
                    pass
        if attempt < config.get("capture_retries", 1):
            status("retry_wait")
            if stopped.wait(config.get("retry_delay_seconds", 1.0)):
                status("cancelled")
                return


def capture():
    # Capture's stdout is a binary protocol, never a log channel.
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    stopped = threading.Event()
    try:
        config = json.loads(sys.stdin.buffer.readline())
        # Wait for the parent to close the control pipe without locking Python's
        # buffered stdin during interpreter shutdown after a terminal read error.
        threading.Thread(target=lambda: (os.read(sys.stdin.fileno(), 1), stopped.set()), daemon=True).start()
        capture_stream(config, channel, stopped)
    except Exception:
        try:
            send_packet(channel, {"kind": "status", "status": "capture_failed"})
        except OSError:
            pass
    finally:
        channel.close()


def preview():
    import cv2
    frames = LatestFrame()

    def read_frames():
        try:
            while True:
                _, frame = receive_packet(sys.stdin.buffer)
                if frame is not None:
                    frames.put(frame)
        except Exception:
            frames.close()

    try:
        cv2.namedWindow("TRINETRA LIVE - q to close", cv2.WINDOW_NORMAL)
        threading.Thread(target=read_frames, daemon=True).start()
        print("READY", flush=True)
        while not frames.closed:
            frame = frames.get(0.02)
            if frame is not None:
                cv2.imshow("TRINETRA LIVE - q to close", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(
                    "TRINETRA LIVE - q to close", cv2.WND_PROP_VISIBLE) < 1:
                return 0
        return 0
    except Exception:
        return 1
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    if sys.argv[1:] == ["capture"]:
        capture()
    elif sys.argv[1:] == ["preview"]:
        raise SystemExit(preview())
