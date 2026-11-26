"""Local TRINETRA operator dashboard. Run from the repository root."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from run_live import parse_args as live_args
    from trinetra.dashboard.server import DashboardServer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seconds", type=int, choices=range(1, 301), metavar="1..300", default=300)
    parser.add_argument("--zone-config")
    parser.add_argument("--camera-id")
    parser.add_argument("--camera-fixed", action="store_true")
    parser.add_argument("--risk", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    options = ["--mode", "surveillance", "--device", "cpu", "--seconds", str(args.seconds)]
    for key in ("zone_config", "camera_id"):
        if getattr(args, key):
            options.extend(["--" + key.replace("_", "-"), getattr(args, key)])
    if args.camera_fixed:
        options.append("--camera-fixed")
    if args.risk:
        options.append("--risk")
    os.chdir(ROOT)
    config = vars(live_args(options))
    with DashboardServer(args.port, config) as server:
        print(f"TRINETRA dashboard: http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        # Isolate native library output from the private binary frame pipe.
        with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as channel:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            from trinetra.dashboard.session import run_worker
            sys.exit(run_worker(json.load(sys.stdin), channel))
    main()
