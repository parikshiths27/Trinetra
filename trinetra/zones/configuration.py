"""Explicit, source-bound fences. Coordinates always refer to decoded frames."""
import hashlib
import json
import math
from pathlib import Path


def validate_polygon(points, width=1, height=1):
    """Reject malformed, degenerate or self-intersecting polygons."""
    if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= 64:
        raise ValueError("Polygon needs 3 to 64 vertices")
    result = []
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
            raise ValueError("Vertices must contain two finite numbers")
        x, y = point
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError("Polygon vertices are outside the frame coordinate bounds")
        result.append((float(x), float(y)))
    if len(set(result)) != len(result):
        raise ValueError("Duplicate vertices; do not repeat the closing vertex")
    area = sum(x * result[(i+1) % len(result)][1] - y * result[(i+1) % len(result)][0]
               for i, (x, y) in enumerate(result))
    if abs(area) < 1e-8:
        raise ValueError("Polygon has zero area")

    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    def intersects(a, b, c, d):
        if (max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]) or
                max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1])):
            return False
        return cross(a, b, c) * cross(a, b, d) <= 0 and cross(c, d, a) * cross(c, d, b) <= 0

    n = len(result)
    for i in range(n):
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if intersects(result[i], result[(i+1) % n], result[j], result[(j+1) % n]):
                raise ValueError("Polygon edges intersect")
    return result


def video_digest(source):
    digest = hashlib.sha256()
    with open(source, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_profile(source, resolution, points, camera_id=None, frame_index=0):
    width, height = resolution
    validate_resolution(resolution)
    pixels = validate_polygon(points, width-1, height-1)
    binding = {"kind": "camera", "id": camera_id} if camera_id else {
        "kind": "video", "sha256": video_digest(source)}
    return {"version": 1, "mode": "polygon", "coordinates": "normalized",
            "resolution": [width, height], "source": binding,
            "reference_frame": frame_index, "fixed_camera": True,
            "polygon": [[x/(width-1), y/(height-1)] for x, y in pixels]}


def validate_resolution(resolution):
    if (not isinstance(resolution, (list, tuple)) or len(resolution) != 2 or
            any(type(v) is not int or v < 2 for v in resolution)):
        raise ValueError("Resolution must be [width, height], each at least 2 pixels")


def load_profile(path, source=None, camera_id=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1 or
            data.get("mode") != "polygon" or data.get("coordinates") != "normalized" or
            data.get("fixed_camera") is not True):
        raise ValueError("Expected version 1 normalized polygon profile for a fixed camera")
    validate_resolution(data.get("resolution"))
    validate_polygon(data.get("polygon"))
    binding = data.get("source")
    if not isinstance(binding, dict):
        raise ValueError("Profile needs a video or camera binding")
    if binding.get("kind") == "camera":
        if not camera_id or camera_id != binding.get("id"):
            raise ValueError("Profile camera does not match --camera-id")
    elif binding.get("kind") == "video":
        if not source or not Path(source).is_file() or video_digest(source) != binding.get("sha256"):
            raise ValueError("Profile belongs to a different video; select a zone for this source")
    else:
        raise ValueError("Unknown profile source binding")
    return data


def add_monitoring_args(parser):
    parser.add_argument("--monitoring-mode", choices=("detection-only", "polygon"),
                        help="Default: detection-only unless an explicit zone is supplied")
    parser.add_argument("--zone-config", help="Saved source-bound polygon JSON profile")
    parser.add_argument("--camera-id", help="Explicit fixed camera/view identity for camera profiles")
    parser.add_argument("--camera-fixed", action="store_true",
                        help="Confirm no pan, tilt, zoom, shake, crop or scene cut during polygon monitoring")


def monitoring_mode(args):
    if args.zone == "" or args.zone_config == "":
        raise ValueError("Zone arguments must not be empty")
    if args.zone is not None and args.zone_config is not None:
        raise ValueError("Use only one of --zone and --zone-config")
    has_zone = args.zone is not None or args.zone_config is not None
    mode = args.monitoring_mode or ("polygon" if has_zone else "detection-only")
    if mode == "detection-only" and has_zone:
        raise ValueError("detection-only cannot be combined with a zone")
    if mode == "polygon" and not has_zone:
        raise ValueError("polygon mode requires --zone or --zone-config")
    if mode == "polygon" and not args.camera_fixed:
        raise ValueError("Polygon monitoring requires --camera-fixed; use detection-only for moving cameras")
    return mode


def resolve_polygon(args, resolution):
    """Recorded-video CLI: legacy pixels stay pixels; profiles use (w-1, h-1)."""
    mode = monitoring_mode(args)
    if mode == "detection-only":
        return None
    validate_resolution(resolution)
    width, height = resolution
    if args.zone_config:
        data = load_profile(args.zone_config, args.source, args.camera_id)
        if list(resolution) != data["resolution"]:
            raise ValueError("Profile resolution differs from decoded video; reselect the zone")
        return [(x*(width-1), y*(height-1)) for x, y in data["polygon"]]
    text = Path(args.zone).read_text(encoding="utf-8") if Path(args.zone).is_file() else args.zone
    return validate_polygon(json.loads(text), width-1, height-1)
