"""Explicit, bounded downloads of checksum-pinned OpenCV Zoo face models."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

MODELS = {
    "face_detection_yunet_2023mar.onnx": ("face_detection_yunet", 232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": ("face_recognition_sface", 38696353,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download about 39 MB; academic controlled use")
    parser.add_argument("--model-dir", default="models/face")
    args = parser.parse_args(argv)
    directory = Path(args.model_dir)
    if not args.download:
        for name, (_, size, digest) in MODELS.items():
            path = directory / name
            valid = path.is_file() and path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == digest
            print(f"{name}: {'verified' if valid else 'missing or checksum mismatch'} ({size} bytes)")
        return 0 if all((directory / name).is_file() and hashlib.sha256((directory / name).read_bytes()).hexdigest() == value[2]
                        for name, value in MODELS.items()) else 1
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free < 2 * sum(value[1] for value in MODELS.values()):
        parser.error("Insufficient disk space for bounded model download")
    for name, (folder, size, digest) in MODELS.items():
        target = directory / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        if target.exists():
            parser.error("Existing model has a different checksum; move it aside explicitly")
        temporary = target.with_suffix(".download")
        started, received, hasher = time.monotonic(), 0, hashlib.sha256()
        try:
            url = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{folder}/{name}"
            with urllib.request.urlopen(url, timeout=30) as response, temporary.open("xb") as output:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > size or time.monotonic()-started > 180:
                        raise ValueError("Download exceeded expected size or deadline")
                    hasher.update(chunk)
                    output.write(chunk)
            if received != size or hasher.hexdigest() != digest:
                raise ValueError("Face model checksum verification failed")
            temporary.replace(target)
            license_url = f"https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/{folder}/LICENSE"
            with urllib.request.urlopen(license_url, timeout=30) as response:
                (directory / (folder + "_LICENSE.txt")).write_bytes(response.read(65536))
        finally:
            if temporary.exists():
                temporary.unlink()
    (directory / "manifest.json").write_text(json.dumps(MODELS, indent=2), encoding="utf-8")
    print("Local face models verified. YuNet MIT; SFace Apache 2.0. No Python packages changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
