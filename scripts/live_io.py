"""Internal capture/viewer workers. No command-line camera credentials."""
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinetra.ingestion.live_transport import LatestFrame, receive_packet, send_packet


def capture():
    # Capture's stdout is a binary protocol, never a log channel.
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    source = None
    stopped = threading.Event()
    try:
        config = json.loads(sys.stdin.buffer.readline())
        threading.Thread(target=lambda: (sys.stdin.buffer.read(), stopped.set()), daemon=True).start()
        from trinetra.ingestion import create_video_source
        source = create_video_source(config["url"], open_timeout_ms=config["open_timeout_ms"],
                                     read_timeout_ms=config["read_timeout_ms"])
        send_packet(channel, {"kind": "status", "status": "opened"})
        sequence = 0
        while not stopped.is_set():
            ok, frame = source.read()
            captured_at = time.perf_counter()
            if not ok:
                send_packet(channel, {"kind": "status", "status": "read_failed"})
                break
            if frame.nbytes > 3840 * 2160 * 3:
                send_packet(channel, {"kind": "status", "status": "frame_too_large"})
                break
            sequence += 1
            send_packet(channel, {"kind": "frame", "width": frame.shape[1], "height": frame.shape[0],
                                  "sequence": sequence, "captured_at": captured_at}, frame.tobytes())
    except Exception:
        try:
            send_packet(channel, {"kind": "status", "status": "capture_failed"})
        except OSError:
            pass
    finally:
        if source is not None:
            source.release()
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
