"""Offline face test for a controlled, consented image; similarity is not probability."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinetra.faces.backend import OpenCVFaceBackend
from trinetra.faces.gallery import Gallery, Matcher


def main(argv=None):
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--consent", action="store_true", required=True, help="Controlled test with consent from visible participants")
    parser.add_argument("--gallery", default="data/faces/gallery.json")
    parser.add_argument("--model-dir", default="models/face")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--ambiguity-margin", type=float, default=.05)
    parser.add_argument("--visualize", help="Explicit output image path; contains sensitive face data")
    args = parser.parse_args(argv)
    try:
        backend = OpenCVFaceBackend(args.model_dir)
        matcher = Matcher(Gallery(args.gallery, backend.model_id, backend.dimension), args.threshold, args.ambiguity_margin)
        image = cv2.imread(args.image)
        if image is None:
            parser.error("Image unavailable")
        results = []
        for face in backend.detect(image):
            match = matcher.match(face.embedding) if not face.rejection else dict(
                label="Unknown", similarity=None, status="rejected", reason=face.rejection)
            results.append(dict(bbox=list(face.bbox), quality=face.quality, **match))
        if args.visualize:
            for result in results:
                x1, y1, x2, y2 = map(int, result["bbox"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 100), 2)
                cv2.putText(image, f'{result["label"]} | cosine {result["similarity"]}',
                            (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 100), 1)
            Path(args.visualize).parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(args.visualize, image):
                raise OSError("Visualization failed")
        print(json.dumps(dict(faces=results, similarity_type="cosine", calibrated_probability=False), indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Face test failed ({type(exc).__name__}); check local models and gallery.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
