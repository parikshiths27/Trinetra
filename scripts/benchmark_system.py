"""Small reproducible synthetic CPU/model benchmark; no accuracy claims."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def measure(operation, count):
    values = []
    for _ in range(count):
        start = time.perf_counter()
        operation()
        values.append((time.perf_counter()-start)*1000)
    return dict(iterations=count, mean_ms=sum(values)/count, max_ms=max(values))


def main():
    import numpy as np
    from trinetra.risk.engine import RiskEngine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--faces", action="store_true")
    parser.add_argument("--output", default="outputs/benchmark.json")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 1000:
        parser.error("iterations must be 1..1000")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    risk = RiskEngine()
    stamp = [0.0]
    def risk_step():
        stamp[0] += .01
        risk.observe(1, "person", stamp[0], restricted=True, confirmed=True)
    report = dict(input="synthetic 640x480, no real faces", risk=measure(risk_step, args.iterations*100))
    from trinetra.perception.detector import YOLODetector
    model = YOLODetector(device=args.device)
    model.detect(frame)
    report.update(device=model.device, object_detection=measure(lambda: model.detect(frame), args.iterations))
    if args.faces:
        from trinetra.faces.backend import OpenCVFaceBackend
        faces = OpenCVFaceBackend()
        faces.detect(frame)
        report["face_detection"] = measure(lambda: faces.detect(frame), args.iterations)
        # Aligned synthetic noise measures embedding runtime, not match accuracy.
        synthetic = np.random.default_rng(1).integers(0, 256, (112, 112, 3), dtype=np.uint8)
        faces.recognizer.feature(synthetic)
        report["face_embedding"] = measure(lambda: faces.recognizer.feature(synthetic), args.iterations)
    report["notes"] = "Warm synthetic inputs; timing is hardware-specific. No ground-truth accuracy or RTSP measurement."
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
