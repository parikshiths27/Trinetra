"""Enroll only explicitly consenting volunteers; manage local pseudonymous identities."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinetra.faces.backend import OpenCVFaceBackend
from trinetra.faces.gallery import Gallery


def collect_embeddings(paths, backend):
    import cv2
    embeddings, rejected = [], {}
    for path in paths:
        image = cv2.imread(str(path))
        faces = backend.detect(image) if image is not None else []
        reason = "unreadable_or_no_face" if not faces else "multiple_faces" if len(faces) != 1 else faces[0].rejection
        if reason is None and faces[0].embedding is None:
            reason = "missing_embedding"
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            embeddings.append(faces[0].embedding)
    return embeddings, rejected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--person-id")
    action.add_argument("--list", action="store_true")
    action.add_argument("--delete", metavar="PERSON_ID")
    parser.add_argument("--images", type=Path, help="Folder of participant-provided images; never saved by enrollment")
    parser.add_argument("--consent", action="store_true", help="Confirm this participant explicitly consented")
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--gallery", default="data/faces/gallery.json")
    parser.add_argument("--model-dir", default="models/face")
    args = parser.parse_args(argv)
    try:
        if args.list or args.delete:
            gallery = Gallery(args.gallery)
            if args.list:
                print(json.dumps([dict(person_id=key, samples=len(record["embeddings"]), expires_at=record["expires_at"])
                                  for key, record in gallery.people.items()], indent=2))
            else:
                removed = gallery.delete(args.delete)
                if removed:
                    gallery.save()
                print(json.dumps(dict(deleted=removed)))
            return 0
        if not args.consent or args.images is None or not args.images.is_dir():
            parser.error("Enrollment needs --consent and an existing --images folder")
        Gallery.validate_id(args.person_id)
        backend = OpenCVFaceBackend(args.model_dir)
        paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        if not 2 <= len(paths) <= 128:
            parser.error("Supply 2 to 128 input images; at most 32 distinct suitable examples are retained")
        embeddings, rejected = collect_embeddings(paths, backend)
        gallery = Gallery(args.gallery, backend.model_id, backend.dimension)
        gallery.enroll(args.person_id, embeddings, consent=args.consent, retention_days=args.retention_days)
        gallery.save()
        print(json.dumps(dict(enrolled=True, accepted=len(embeddings), rejected=rejected, raw_images_saved=False)))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        # No image paths, embeddings or raw exception text in general logs.
        print(f"Enrollment failed ({type(exc).__name__}). Check consent, model files, face quality and gallery compatibility.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
