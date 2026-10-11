"""Bounded ANPR scheduling over existing tracked vehicle crops."""
import threading
import time

from trinetra.ingestion.live_transport import LatestFrame


class LiveANPR:
    """One in-flight crop batch, no waiting work queue; one completed result slot."""
    def __init__(self, integrator):
        self.integrator = integrator
        self.results = LatestFrame()
        self.lock = threading.Lock()
        self.busy = False
        self.closed = False
        self.thread = None
        self.rejected = 0

    def submit(self, frame, tracks, frame_number, observed_at):
        with self.lock:
            if self.closed or self.busy:
                self.rejected += 1
                return False
            self.busy = True
        copied = frame.copy()

        def work():
            start = time.perf_counter()
            try:
                records = self.integrator.process_frame_tracks(
                    copied, tracks, frame_number=frame_number, source_id="live_camera")
                result = {"records": records, "error": False}
            except Exception:
                result = {"records": [], "error": True}
            result.update(observed_at=observed_at, tracks=tracks,
                          milliseconds=(time.perf_counter() - start) * 1000)
            self.results.put(result)
            with self.lock:
                self.busy = False

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return True

    def poll(self):
        return self.results.get(timeout=0)

    def close(self):
        with self.lock:
            self.closed = True
        if self.thread:
            self.thread.join(timeout=2)
        self.results.close()
        return self.thread is None or not self.thread.is_alive()
