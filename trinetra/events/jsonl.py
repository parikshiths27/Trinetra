"""Independent, incrementally flushed event streams for one run."""
from collections import Counter
import json
from pathlib import Path


class JsonlEventFiles:
    def __init__(self, directory, filenames):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = {}
        self.errors = Counter()
        self.unavailable = set()
        for kind, name in filenames:
            try:
                self.files[kind] = (self.directory / name).open("x", encoding="utf-8")
            except OSError:
                self.errors[f"open:{kind}"] += 1
                self.unavailable.add(kind)

    def write(self, kind, event):
        if kind not in self.unavailable:
            try:
                line = json.dumps(event, allow_nan=False) + "\n"
            except (TypeError, ValueError):
                self.errors[f"serialize:{kind}"] += 1
                return
            try:
                self.files[kind].write(line)
                self.files[kind].flush()
                return
            except (OSError, ValueError):
                # A failed write may have left a partial line. Preserve the prefix.
                self.unavailable.add(kind)
        self.errors[f"write:{kind}"] += 1

    def close(self):
        for kind, stream in self.files.items():
            try:
                stream.close()
            except OSError:
                self.errors[f"close:{kind}"] += 1
