"""Bounded, standalone RTSP reception probe; no models or recordings.

Prefer RTSP_URL over --url to keep credentials out of shell history/process
arguments. Headless is the default. --preview requires a GUI-enabled OpenCV.
The parent captures/discards native logs, which can otherwise expose URLs.
Exit codes: 0 decoded frames and normal stop, 1 reception/runtime failure,
2 invalid arguments, 124 hard deadline, 130 interrupted.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from urllib.parse import urlsplit


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error may echo a credential-bearing argument.
        self.exit(2, "Invalid arguments. Run --help for usage; URLs are not echoed.\n")


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a finite positive number")
    return number


def positive_int(value):
    number = int(value)
    if number <= 0 or number > 2_147_483_647:
        raise ValueError("Expected a positive 32-bit integer")
    return number


def parse_args(argv=None):
    parser = SafeParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--url", help="RTSP/RTSPS URL; preferably set RTSP_URL instead")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Decode without windows (default)")
    mode.add_argument("--preview", action="store_true", help="Show frames; Q/Esc stops early")
    parser.add_argument("--seconds", type=positive_float, default=15.0,
                        help="Maximum receiving duration after open (default: 15)")
    parser.add_argument("--max-frames", type=positive_int, default=300)
    parser.add_argument("--open-timeout-ms", type=positive_int, default=5000)
    parser.add_argument("--read-timeout-ms", type=positive_int, default=5000)
    args = parser.parse_args(argv)
    url = args.url if args.url is not None else os.environ.get("RTSP_URL", "")
    try:
        url = url.strip()
        parsed = urlsplit(url)
        valid = (parsed.scheme.lower() in ("rtsp", "rtsps") and parsed.hostname
                 and not any(ch.isspace() or ord(ch) < 32 for ch in url))
        if parsed.port is not None and parsed.port == 0:
            valid = False
    except ValueError:
        valid = False
    if not valid:
        parser.error("Provide a valid RTSP URL")
    args.url = url
    return args


def receive(config, cv2):
    """Runs only in the isolated worker; returns sanitized numeric diagnostics."""
    cap = None
    reading_start = None
    stage = "setup"
    result = {"ok": False, "opened": False, "frames": 0, "resolutions": [],
              "elapsed_seconds": 0.0, "receiving_fps": 0.0,
              "timeouts_requested": False, "stop": "setup_failed"}
    try:
        if hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(0)
        if config["preview"]:
            gui = next((line.split(":", 1)[1].strip()
                        for line in cv2.getBuildInformation().splitlines()
                        if line.strip().startswith("GUI:")), "NONE")
            if gui.upper() in ("NONE", "NO", ""):
                result["stop"] = "gui_unavailable_use_headless"
                return result
            # Fail before connecting if the GUI backend cannot create a window.
            stage = "preview"
            cv2.namedWindow("TRINETRA RTSP preview", cv2.WINDOW_NORMAL)

        stage = "open"
        cap = cv2.VideoCapture()
        params = []
        for name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", config["open_timeout_ms"]),
                            ("CAP_PROP_READ_TIMEOUT_MSEC", config["read_timeout_ms"])):
            if hasattr(cv2, name):
                params.extend([getattr(cv2, name), value])
        result["timeouts_requested"] = len(params) == 4
        started = time.perf_counter()
        # Open-time parameters apply to the FFmpeg backend. Never retry with an
        # unbounded default backend if this backend rejects them.
        opened = cap.open(config["url"], cv2.CAP_FFMPEG, params)
        result["open_seconds"] = round(time.perf_counter() - started, 3)
        if not opened or not cap.isOpened():
            result["stop"] = "open_failed_check_server_network_auth_codec_or_timeout_support"
            return result
        result["opened"] = True
        stage = "read"
        reading_start = time.perf_counter()
        result["stop"] = "duration_limit"
        while time.perf_counter() - reading_start < config["seconds"]:
            success, frame = cap.read()
            if not success or frame is None or frame.size == 0:
                result["stop"] = "read_failed_or_timed_out"
                break
            result["frames"] += 1
            if result["frames"] == 1:
                result["first_frame_seconds"] = round(time.perf_counter() - reading_start, 3)
            resolution = [int(frame.shape[1]), int(frame.shape[0])]
            if resolution not in result["resolutions"]:
                result["resolutions"].append(resolution)
            if config["preview"]:
                stage = "preview"
                cv2.imshow("TRINETRA RTSP preview", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(
                        "TRINETRA RTSP preview", cv2.WND_PROP_VISIBLE) < 1:
                    result["stop"] = "preview_closed"
                    break
                stage = "read"
            if result["frames"] >= config["max_frames"]:
                result["stop"] = "frame_limit"
                break
        result["ok"] = result["frames"] > 0 and result["stop"] in (
            "duration_limit", "frame_limit", "preview_closed")
    except Exception:
        # OpenCV exception text can contain the original authenticated URL.
        result["stop"] = stage + "_failed"
        result["ok"] = False
    finally:
        if reading_start is not None:
            elapsed = time.perf_counter() - reading_start
            result["elapsed_seconds"] = round(elapsed, 3)
            result["receiving_fps"] = round(result["frames"] / elapsed, 2) if elapsed else 0.0
        if cap is not None:
            try:
                cap.release()
            except Exception:
                result["ok"] = False
                result["stop"] = "release_failed"
        if config["preview"]:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return result


def worker_main():
    # Preserve a private result channel; silence Python and native stdout/stderr.
    # Parent also redirects OS-level stderr to DEVNULL before importing OpenCV.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as channel:
        with open(os.devnull, "w") as quiet:
            os.dup2(quiet.fileno(), sys.stdout.fileno())
            os.dup2(quiet.fileno(), sys.stderr.fileno())
            try:
                config = json.load(sys.stdin)
                import cv2
                result = receive(config, cv2)
            except Exception:
                result = {"ok": False, "stop": "worker_setup_failed_check_opencv_installation"}
            channel.write(json.dumps(result) + "\n")
            channel.flush()


def run_probe(config):
    # URL travels through stdin, never the worker's command line or result.
    env = os.environ.copy()
    env.pop("RTSP_URL", None)
    env.update(OPENCV_LOG_LEVEL="SILENT", OPENCV_FFMPEG_DEBUG="0",
               OPENCV_FFMPEG_LOGLEVEL="-8", PYTHONDONTWRITEBYTECODE="1")
    limit = (config["seconds"] + config["open_timeout_ms"] / 1000
             + config["read_timeout_ms"] / 1000 + 12)
    process = None
    try:
        process = subprocess.Popen(
            [sys.executable, "-B", os.path.abspath(__file__), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        output, _ = process.communicate(json.dumps(config), timeout=limit)
        result = json.loads(output)
        # Allow only predefined fields and values into public output. Raw child
        # output/errors are never echoed, including after a native crash.
        allowed_stops = {
            "setup_failed", "open_failed", "read_failed", "preview_failed",
            "release_failed", "duration_limit", "frame_limit", "preview_closed",
            "gui_unavailable_use_headless", "read_failed_or_timed_out",
            "open_failed_check_server_network_auth_codec_or_timeout_support",
            "worker_setup_failed_check_opencv_installation",
        }
        if not isinstance(result, dict) or result.get("stop") not in allowed_stops:
            raise ValueError("Invalid worker response")
        public = {"stop": result["stop"]}
        for key in ("ok", "opened", "frames", "elapsed_seconds", "receiving_fps",
                    "open_seconds", "first_frame_seconds", "timeouts_requested"):
            value = result.get(key)
            if isinstance(value, (bool, int, float)) and math.isfinite(value):
                public[key] = value
        sizes = result.get("resolutions", [])
        public["resolutions"] = [s for s in sizes if isinstance(s, list) and len(s) == 2
                                 and all(type(n) is int and n > 0 for n in s)]
        return public, 0 if public.get("ok") and process.returncode == 0 else 1
    except subprocess.TimeoutExpired:
        return {"ok": False, "stop": "hard_deadline_worker_stalled",
                "wall_limit_seconds": limit}, 124
    except KeyboardInterrupt:
        return {"ok": False, "stop": "interrupted"}, 130
    except Exception:
        return {"ok": False, "stop": "worker_failed_no_sensitive_details_logged"}, 1
    finally:
        if process is not None:
            if process.poll() is None:
                # A stuck native call cannot run finally; terminating the isolated
                # worker lets the OS reclaim its sockets and any preview window.
                process.kill()
            process.communicate()


def main(argv=None):
    args = parse_args(argv)
    print("RTSP probe: URL hidden; no recording. FPS measures decoding/receiving, not ANPR.")
    result, code = run_probe(vars(args))
    print(json.dumps(result, indent=2))
    return code


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker_main()
    else:
        raise SystemExit(main())
