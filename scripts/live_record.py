"""Private annotated MP4 worker; receives pixels and times, never a camera URL."""
import json
import os
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from trinetra.ingestion.live_recording import PacedMP4Writer
    from trinetra.ingestion.live_transport import LatestFrame, receive_packet
    config = json.loads(sys.stdin.buffer.readline())
    writer = PacedMP4Writer(config["path"], config["fps"])
    frames = LatestFrame()
    ending = {"seconds": 0.0, "clean": False}

    def drain():
        try:
            while True:
                meta, frame = receive_packet(sys.stdin.buffer)
                if frame is not None:
                    frames.put((frame, meta["seconds"]))
                elif meta.get("kind") == "finish":
                    ending.update(seconds=meta["seconds"], clean=True)
                    break
        except Exception:
            pass
        finally:
            frames.close()

    threading.Thread(target=drain, daemon=True).start()
    while True:
        item = frames.get()
        if item is not None:
            writer.accept(*item)
        elif frames.closed:
            break
    if not ending["clean"]:
        writer.error("recording_pipe_closed_without_finish")
    info = writer.finish(max(ending["seconds"], writer.last_timestamp))
    info["worker_frames_overwritten"] = frames.dropped
    channel.write(json.dumps(info))
    channel.flush()
    channel.close()


if __name__ == "__main__":
    main()
