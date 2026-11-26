"""Private, source-bound fence library and transactional per-session selections."""
import hashlib
import json
import math
from contextlib import closing
import sqlite3
from urllib.parse import urlsplit
import uuid

from trinetra.zones.configuration import validate_polygon, validate_resolution


def source_key(url, camera_id=None):
    parts = urlsplit(url)
    binding = ["camera", camera_id] if camera_id else [
        parts.scheme, parts.hostname, parts.port, parts.path, parts.query]
    return hashlib.sha256(json.dumps(binding).encode()).hexdigest()


def geometry(data, resolution):
    validate_resolution(resolution)
    name = data.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 48 or not name.isprintable():
        raise ValueError("Give the fence a printable name of 1 to 48 characters.")
    points = data.get("points")
    kind = data.get("kind")
    if kind == "polygon":
        points = validate_polygon(points)
    elif kind == "line":
        if not isinstance(points, list) or len(points) != 2:
            raise ValueError("A line needs exactly two endpoints.")
        for point in points:
            if (not isinstance(point, (list, tuple)) or len(point) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in point)):
                raise ValueError("Line endpoints must be inside the image.")
    else:
        raise ValueError("Select a line or polygon.")
    width, height = resolution
    pixels = [(round(x * (width-1)), round(y * (height-1))) for x, y in points]
    if kind == "polygon":
        validate_polygon(pixels, width-1, height-1)
    elif pixels[0] == pixels[1]:
        raise ValueError("Line endpoints must occupy distinct pixels.")
    return dict(name=name.strip(), kind=kind, points=points, resolution=list(resolution))


class FenceLibrary:
    def __init__(self, path, camera, session):
        self.path, self.camera, self.session = path, camera, session

    def initialize(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS libraries (camera TEXT PRIMARY KEY, revision INTEGER, items TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS selections (session TEXT PRIMARY KEY, revision INTEGER, fence TEXT)")
            db.execute("INSERT OR IGNORE INTO libraries VALUES (?,0,'[]')", (self.camera,))

    def _state(self, db):
        rev, items = db.execute("SELECT revision, items FROM libraries WHERE camera=?", (self.camera,)).fetchone()
        selection = db.execute("SELECT revision, fence FROM selections WHERE session=?", (self.session,)).fetchone()
        return dict(revision=rev, items=json.loads(items), selectionRevision=selection[0] if selection else 0,
                    active=json.loads(selection[1]) if selection else None)

    def state(self):
        with closing(sqlite3.connect(self.path)) as db:
            return self._state(db)

    def update(self, body, resolution):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            state = self._state(db)
            if type(body.get("revision")) is not int or body["revision"] != state["revision"]:
                raise RuntimeError("The fence library changed. Refresh your selection and retry.")
            items = state["items"]
            key, action = body.get("id"), body.get("action")
            saved = next((item for item in items if item["id"] == key), None)
            active = state["active"]
            if action in ("save", "activate"):
                if body.get("fixed") is not True:
                    raise ValueError("Confirm that the camera view is fixed.")
                if body.get("resolution") != resolution:
                    raise RuntimeError("The camera resolution changed. Redraw on the current frame.")
            if action == "save":
                if key is not None and saved is None:
                    raise ValueError("Unknown fence.")
                if saved is None and len(items) >= 32:
                    raise ValueError("This camera already has 32 saved fences.")
                active = dict(geometry(body, resolution), id=key or uuid.uuid4().hex)
                items = [item for item in items if item["id"] != key] + [active]
            elif action == "activate" and saved:
                if resolution != saved["resolution"]:
                    raise ValueError("Saved resolution differs. Redraw the fence on this view.")
                active = saved
            elif action == "delete" and saved:
                items.remove(saved)
                if active and active["id"] == key:
                    active = None
            elif action == "clear":
                active = None
            else:
                raise ValueError("Unknown fence or action.")
            revision = state["revision"] + 1
            db.execute("UPDATE libraries SET revision=?, items=? WHERE camera=?",
                       (revision, json.dumps(items), self.camera))
            if action != "delete" or active != state["active"]:
                db.execute("INSERT OR REPLACE INTO selections VALUES (?,?,?)",
                           (self.session, revision, json.dumps(active)))
