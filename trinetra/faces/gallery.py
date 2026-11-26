"""Small local volunteer gallery: validated JSON, atomic persistence, no pickle."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from trinetra.faces.backend import unit_vector


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Gallery:
    def __init__(self, path="data/faces/gallery.json", model_id=None, dimension=None):
        self.path = Path(path)
        self.model_id, self.dimension, self.people = model_id, dimension, {}
        self._file_signature = self._stat_signature()
        if self._file_signature is not None:
            if self._file_signature[-1] > 32 * 1024 * 1024:
                raise ValueError("Gallery exceeds supported size")
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or type(data.get("version")) is not int or
                    data["version"] != 1 or not isinstance(data.get("people"), dict)):
                raise ValueError("Unsupported gallery format")
            if model_id is not None and model_id != data.get("model_id"):
                raise ValueError("Gallery embedding model differs; reenroll with the configured model")
            if dimension is not None and dimension != data.get("dimension"):
                raise ValueError("Gallery embedding dimension differs")
            self.model_id, self.dimension = data.get("model_id"), data.get("dimension")
            if (not isinstance(self.model_id, str) or not self.model_id or type(self.dimension) is not int
                    or not 2 <= self.dimension <= 4096 or len(data["people"]) > 128):
                raise ValueError("Invalid gallery metadata")
            for identity, record in data["people"].items():
                self.validate_id(identity)
                if (not isinstance(record, dict) or record.get("consented") is not True or
                        not isinstance(record.get("embeddings"), list) or not 2 <= len(record["embeddings"]) <= 32):
                    raise ValueError("Gallery needs consent and multiple references per identity")
                for key in ("enrolled_at", "expires_at"):
                    if not isinstance(record.get(key), str):
                        raise ValueError("Gallery timestamps must be ISO strings")
                    stamp = datetime.fromisoformat(record[key])
                    if stamp.tzinfo is None:
                        raise ValueError("Gallery timestamps must include timezone")
                record["embeddings"] = [unit_vector(v, self.dimension) for v in record["embeddings"]]
                self.people[identity] = record

    def _stat_signature(self):
        try:
            stamp = self.path.stat()
        except FileNotFoundError:
            return None
        return stamp.st_ino, stamp.st_mtime_ns, stamp.st_size

    def reload_if_changed(self) -> bool:
        if self._stat_signature() == self._file_signature:
            return False
        updated = Gallery(self.path, self.model_id, self.dimension)
        self.people = updated.people
        self._file_signature = updated._file_signature
        return True

    @staticmethod
    def validate_id(identity: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", identity):
            raise ValueError("Use a pseudonymous ID containing letters, numbers, underscore or dash")

    def active(self, now=None) -> dict:
        now = now or utc_now()
        return {key: value for key, value in self.people.items()
                if datetime.fromisoformat(value["expires_at"]) > now}

    def enroll(self, identity: str, embeddings, *, consent: bool, retention_days=30) -> None:
        self.validate_id(identity)
        if consent is not True:
            raise ValueError("Explicit participant consent is required")
        if not self.model_id or self.dimension is None:
            raise ValueError("An embedding model is required for enrollment")
        if identity in self.people:
            raise ValueError("Identity already enrolled; delete it before reenrollment")
        if len(self.people) >= 128 or not 1 <= retention_days <= 365:
            raise ValueError("Gallery or retention bound exceeded")
        vectors = [unit_vector(v, self.dimension) for v in embeddings]
        unique = []
        for vector in vectors:
            if not any(np.allclose(vector, other, atol=1e-6) for other in unique):
                unique.append(vector)
        if not 2 <= len(unique) <= 32:
            raise ValueError("Provide 2 to 32 distinct suitable reference images")
        similarities = np.asarray(unique) @ np.asarray(unique).T
        if np.min(similarities) < .2:
            raise ValueError("Inconsistent reference embeddings; check participant images")
        for record in self.active().values():
            if np.max(np.asarray(unique) @ np.asarray(record["embeddings"]).T) > .98:
                raise ValueError("References duplicate another enrolled identity")
        now = utc_now()
        self.people[identity] = dict(consented=True, enrolled_at=now.isoformat(),
            expires_at=(now + timedelta(days=retention_days)).isoformat(), embeddings=unique)

    def delete(self, identity: str) -> bool:
        return self.people.pop(identity, None) is not None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(version=1, model_id=self.model_id, dimension=self.dimension,
                    people={key: dict(value, embeddings=[v.tolist() for v in value["embeddings"]])
                            for key, value in self.people.items()})
        fd, name = tempfile.mkstemp(prefix=".gallery-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


class Matcher:
    def __init__(self, gallery: Gallery, threshold=.5, ambiguity_margin=.05):
        if not np.isfinite([threshold, ambiguity_margin]).all() or not -1 <= threshold <= 1 or not 0 <= ambiguity_margin <= 2:
            raise ValueError("Invalid cosine threshold or ambiguity margin")
        self.gallery, self.threshold, self.margin = gallery, threshold, ambiguity_margin

    def match(self, embedding) -> dict:
        unknown = dict(label="Unknown", similarity=None, status="rejected", reason="missing_embedding")
        if embedding is None:
            return unknown
        try:
            vector = unit_vector(embedding, self.gallery.dimension)
        except ValueError:
            return dict(unknown, reason="invalid_embedding")
        scores = sorted(((float(np.clip(np.max(np.asarray(r["embeddings"]) @ vector), -1, 1)), key)
                         for key, r in self.gallery.active().items()), reverse=True)
        if not scores:
            return dict(unknown, reason="empty_gallery")
        score, label = scores[0]
        result = dict(unknown, similarity=round(score, 6))
        if score < self.threshold:
            return dict(result, reason="below_threshold")
        if len(scores) > 1 and score - scores[1][0] <= self.margin:
            return dict(result, reason="ambiguous")
        return dict(result, label=label, status="possible_match", reason="threshold_met")
