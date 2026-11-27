"""Conservative person association and bounded asynchronous face observations."""
import threading
import time
import math

from trinetra.faces.gallery import Matcher
from trinetra.ingestion.live_transport import LatestFrame


def overlap(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    return intersection / max(1e-9, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def associate_faces(faces, tracks) -> dict:
    """Require a single containing upper-body box and a single face per person."""
    groups = {}
    for face in faces:
        fx1, fy1, fx2, fy2 = face.bbox
        candidates = []
        for track in tracks:
            if track.get("class_name", "").lower() != "person":
                continue
            x1, y1, x2, y2 = track["bbox"]
            if x1 <= fx1 < fx2 <= x2 and y1 <= fy1 < fy2 <= y1 + .65 * (y2-y1):
                candidates.append(track["track_id"])
        if len(candidates) == 1:
            groups.setdefault(candidates[0], []).append(face)
    return {tid: values[0] for tid, values in groups.items() if len(values) == 1}


class FaceService:
    """One in-flight frame, one result slot. No backlogged inference or embeddings in logs."""
    def __init__(self, backend, matcher: Matcher, interval=1.0, ttl=3.0,
                 max_tracks=2, background=True, event_sink=None):
        if not all(math.isfinite(v) and v > 0 for v in (interval, ttl)) or type(max_tracks) is not int or not 1 <= max_tracks <= 128:
            raise ValueError("Invalid face scheduling bounds")
        self.backend, self.matcher = backend, matcher
        self.interval, self.ttl, self.max_tracks = interval, ttl, max_tracks
        self.background, self.event_sink = background, event_sink or (lambda k, e: None)
        self.states, self.cache, self.generation = {}, {}, 0
        self.results, self.lock, self.thread = LatestFrame(), threading.Lock(), None
        self.busy = self.closed = False
        self.gallery_unavailable = False
        self.batches = self.errors = self.observations = 0
        self.total_ms = self.max_ms = 0.0

    def reset(self):
        self.states.clear()
        self.cache.clear()
        self.generation += 1

    def _refresh_gallery(self, now):
        if self.gallery_unavailable:
            return
        try:
            changed = self.matcher.gallery.reload_if_changed()
        except (OSError, ValueError):
            self.matcher.gallery.people = {}
            self.gallery_unavailable = True
            self.errors += 1
            self.reset()
            self.event_sink("status", dict(event_type="FACE_GALLERY_UNAVAILABLE", observed_at=now))
        else:
            if changed:
                self.reset()

    def _apply(self, result, now):
        self.batches += 1
        self.errors += int(result["error"])
        self.total_ms += result["milliseconds"]
        self.max_ms = max(self.max_ms, result["milliseconds"])
        if result["error"]:
            self.event_sink("status", dict(event_type="FACE_INFERENCE_FAILED", observed_at=result["observed_at"]))
        for tid, token, box in result["selected"]:
            state = self.states.get(tid)
            if (state is None or state["token"] != token or now-result["observed_at"] > self.ttl
                    or overlap(box, state["bbox"]) < .2):
                continue
            self.cache.pop(tid, None)
            quality, match = result["matches"].get(tid, ({}, None))
            if match is None:
                match = dict(label="Unknown", similarity=None, status="rejected", reason="no_suitable_associated_face")
            if match["status"] == "possible_match":
                previous = state.get("identity")
                if previous is not None and previous != match["label"]:
                    state["conflicted"] = True
                if state.get("conflicted"):
                    match = dict(match, label="Unknown", status="rejected", reason="track_identity_conflict")
                else:
                    state["identity"] = match["label"]
            observation = dict(event_type="FACE_OBSERVATION", track_id=tid, observed_at=result["observed_at"],
                quality=quality, **match)
            self.cache[tid] = observation
            self.observations += 1
            self.event_sink("face", observation)

    def step(self, frame, tracks, now):
        self._refresh_gallery(now)
        if self.gallery_unavailable:
            return self.cache
        people = {t["track_id"]: t for t in tracks if t["class_name"].lower() == "person"}
        for tid in list(self.states):
            if tid not in people or overlap(self.states[tid]["bbox"], people[tid]["bbox"]) < .2:
                self.states.pop(tid)
                self.cache.pop(tid, None)
        for tid, track in people.items():
            if tid not in self.states:
                self.generation += 1
                self.states[tid] = dict(token=self.generation, last_attempt=-float("inf"), bbox=track["bbox"])
            self.states[tid]["bbox"] = track["bbox"]
        self.cache = {tid: result for tid, result in self.cache.items()
                      if tid in self.states and now-result["observed_at"] <= self.ttl}
        result = self.results.get(0)
        if result is not None:
            self._apply(result, now)
        if self.closed:
            return self.cache
        due = sorted((tid for tid in people if now-self.states[tid]["last_attempt"] >= self.interval),
                     key=lambda tid: (self.states[tid]["last_attempt"], tid))[:self.max_tracks]
        with self.lock:
            if self.busy or not due:
                return self.cache
            self.busy = True
        selected = [(tid, self.states[tid]["token"], self.states[tid]["bbox"]) for tid in due]
        for tid in due:
            self.states[tid]["last_attempt"] = now
        copied = frame.copy()
        snapshot = [dict(track) for track in people.values()]
        def work():
            started = time.perf_counter()
            matches, error = {}, False
            try:
                associations = associate_faces(self.backend.detect(copied), snapshot)
                for tid in due:
                    face = associations.get(tid)
                    if face is not None:
                        match = self.matcher.match(face.embedding) if not face.rejection else dict(
                            label="Unknown", similarity=None, status="rejected", reason=face.rejection)
                        matches[tid] = face.quality, match
            except Exception:
                error = True
            result = dict(selected=selected, observed_at=now, matches=matches, error=error,
                          milliseconds=(time.perf_counter()-started)*1000)
            self.results.put(result)
            with self.lock:
                self.busy = False
        if self.background:
            self.thread = threading.Thread(target=work, daemon=True, name="trinetra-faces")
            self.thread.start()
        else:
            work()
            self._apply(self.results.get(0), now)
        return self.cache

    def close(self, now=None):
        with self.lock:
            self.closed = True
        if self.thread:
            self.thread.join(timeout=2)
        result = self.results.get(0)
        if now is None and result is not None:
            now = result["observed_at"]
        try:
            self._refresh_gallery(now)
            if result is not None:
                self._apply(result, now)
        finally:
            self.results.close()
            self.reset()
        return self.thread is None or not self.thread.is_alive()

    def summary(self):
        return dict(batches=self.batches, errors=self.errors, observations=self.observations,
                    mean_ms=round(self.total_ms/max(1, self.batches), 3), max_ms=round(self.max_ms, 3),
                    threshold=self.matcher.threshold, ambiguity_margin=self.matcher.margin,
                    interval_seconds=self.interval, ttl_seconds=self.ttl, max_tracks=self.max_tracks,
                    background=self.background, active_gallery_identities=len(self.matcher.gallery.active()),
                    embedding_model_id=getattr(self.backend, "model_id", None) if isinstance(getattr(self.backend, "model_id", None), str) else "custom")
