"""Report actual inference versions/providers and a safe CUDA compatibility check."""
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from trinetra.perception.device import cuda_status
    import cv2
    report = dict(python=sys.version, executable=sys.executable, imported_opencv=cv2.__version__)
    report["packages"] = {}
    for name in ("torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless", "supervision", "ultralytics", "easyocr", "insightface", "onnxruntime"):
        try:
            report["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report["packages"][name] = None
    available, reason = cuda_status()
    report.update(cuda_usable=available, cuda_check=reason)
    if importlib.util.find_spec("onnxruntime"):
        import onnxruntime
        report["onnx_providers"] = onnxruntime.get_available_providers()
    else:
        report["onnx_providers"] = []
    report["face_runtime"] = "OpenCV DNN CPU (ONNX Runtime not required)"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
