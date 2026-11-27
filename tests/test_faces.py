from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
from unittest.mock import Mock, patch

import numpy as np
import pytest

from scripts.enroll_face import collect_embeddings, main as enroll_main
from scripts.evaluate_face_threshold import evaluate
from trinetra.faces.backend import Face, OpenCVFaceBackend, unit_vector
from trinetra.faces.gallery import Gallery, Matcher
from trinetra.faces.service import FaceService, associate_faces

FRAME = np.zeros((200, 200, 3), dtype=np.uint8)
TRACK = dict(track_id=12, class_name="person", bbox=(0, 0, 100, 200))
FACE = Face((20, 20, 60, 60), unit_vector([1, 0, 0]), {"sharpness": 100})


@pytest.fixture
def gallery(tmp_path):
    result = Gallery(tmp_path / "gallery.json", "test-model", 3)
    result.enroll("volunteer_a", [[1, 0, 0], [1, .1, 0]], consent=True)
    return result


def test_empty_gallery_and_missing_embedding(tmp_path):
    matcher = Matcher(Gallery(tmp_path / "empty.json", "test", 3))
    assert matcher.match([1, 0, 0])["reason"] == "empty_gallery"
    assert matcher.match(None)["reason"] == "missing_embedding"


def test_same_identity_and_unknown_rejection(gallery):
    matcher = Matcher(gallery)
    assert matcher.match([1, 0, 0])["label"] == "volunteer_a"
    result = matcher.match([0, 0, 1])
    assert result["label"] == "Unknown" and result["reason"] == "below_threshold"


def test_threshold_is_inclusive_and_cosine_not_probability(gallery):
    assert Matcher(gallery, threshold=1).match([1, 0, 0])["status"] == "possible_match"
    assert Matcher(gallery).match([-1, 0, 0])["similarity"] < 0


def test_ambiguous_near_tie_rejected(gallery):
    gallery.enroll("volunteer_b", [[0, 1, 0], [.1, 1, 0]], consent=True)
    assert Matcher(gallery).match([1, 1, 0])["reason"] == "ambiguous"


@pytest.mark.parametrize("value", [[0, 0, 0], [1, 2], [float("nan"), 1, 2], [float("inf"), 0, 0]])
def test_invalid_embeddings_rejected(gallery, value):
    assert Matcher(gallery).match(value)["reason"] == "invalid_embedding"


def test_gallery_persistence_deletion_and_model_binding(gallery):
    gallery.save()
    loaded = Gallery(gallery.path, "test-model", 3)
    assert Matcher(loaded).match([1, 0, 0])["label"] == "volunteer_a"
    with pytest.raises(ValueError, match="model differs"):
        Gallery(gallery.path, "different-model", 3)
    with pytest.raises(ValueError, match="dimension differs"):
        Gallery(gallery.path, "test-model", 4)
    assert loaded.delete("volunteer_a")
    loaded.save()
    assert not Gallery(gallery.path).people
    assert "embedding" not in json.dumps(loaded.people)


def test_consent_duplicate_and_inconsistent_enrollment(gallery):
    with pytest.raises(ValueError, match="consent"):
        gallery.enroll("b", [[0, 1, 0], [.1, 1, 0]], consent=False)
    with pytest.raises(ValueError, match="already"):
        gallery.enroll("volunteer_a", [[1, 0, 0], [1, .1, 0]], consent=True)
    with pytest.raises(ValueError, match="duplicate another"):
        gallery.enroll("b", [[1, 0, 0], [1, .2, 0]], consent=True)
    with pytest.raises(ValueError, match="Inconsistent"):
        gallery.enroll("b", [[1, 0, 0], [-1, 0, 0]], consent=True)
    with pytest.raises(ValueError, match="distinct"):
        gallery.enroll("b", [[1, 0, 0], [1, 0, 0]], consent=True)


def test_expired_consent_not_matched(gallery):
    gallery.people["volunteer_a"]["expires_at"] = (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
    assert Matcher(gallery).match([1, 0, 0])["reason"] == "empty_gallery"


@pytest.mark.parametrize("faces", [[], [FACE, FACE], [Face(FACE.bbox, rejection="poor_quality")]])
def test_enrollment_zero_multiple_and_poor_quality_rejected(faces):
    backend = Mock()
    backend.detect.return_value = faces
    with patch("cv2.imread", return_value=FRAME):
        embeddings, reasons = collect_embeddings([Path("participant.png")], backend)
    assert embeddings == [] and sum(reasons.values()) == 1


def test_enrollment_requires_consent_before_loading_models(tmp_path):
    with patch("scripts.enroll_face.OpenCVFaceBackend") as backend, pytest.raises(SystemExit):
        enroll_main(["--person-id", "a", "--images", str(tmp_path)])
    backend.assert_not_called()


def test_list_and_delete_require_no_models(gallery, capsys):
    gallery.save()
    assert enroll_main(["--list", "--gallery", str(gallery.path)]) == 0
    assert "volunteer_a" in capsys.readouterr().out
    assert enroll_main(["--delete", "volunteer_a", "--gallery", str(gallery.path)]) == 0
    assert not Gallery(gallery.path).people


def test_face_person_association_rejects_overlap_and_multiple_faces():
    assert associate_faces([FACE], [TRACK]) == {12: FACE}
    assert not associate_faces([FACE], [TRACK, dict(TRACK, track_id=13)])
    assert not associate_faces([FACE, FACE], [TRACK])
    assert not associate_faces([Face((20, 150, 60, 190))], [TRACK])
    assert not associate_faces([FACE], [dict(TRACK, class_name="car")])


def service(gallery, **options):
    backend = Mock()
    backend.detect.return_value = [FACE]
    return FaceService(backend, Matcher(gallery), **options)


def test_per_track_cache_rate_limit_expiry_and_disappearance(gallery):
    worker = service(gallery, interval=10, ttl=1, background=False)
    assert worker.step(FRAME, [TRACK], 0)[12]["label"] == "volunteer_a"
    worker.step(FRAME, [TRACK], .5)
    assert worker.backend.detect.call_count == 1
    assert worker.step(FRAME, [TRACK], 2) == {}
    worker.step(FRAME, [], 2.1)
    assert not worker.states and not worker.cache
    assert worker.close()


def test_cli_deletion_invalidates_active_gallery_and_cached_track(gallery):
    gallery.save()
    worker = service(Gallery(gallery.path, "test-model", 3), interval=10, background=False)
    assert worker.step(FRAME, [TRACK], 0)[12]["status"] == "possible_match"

    assert enroll_main(["--delete", "volunteer_a", "--gallery", str(gallery.path)]) == 0
    assert json.loads(gallery.path.read_text())["people"] == {}
    assert worker.step(FRAME, [TRACK], .1)[12]["reason"] == "empty_gallery"
    assert worker.matcher.gallery.people == {}
    assert "identity" not in worker.states[12]
    assert worker.close()
    assert not worker.cache and not worker.states


def test_gallery_change_rejects_completed_batch_from_previous_generation(gallery):
    gallery.save()
    worker = service(Gallery(gallery.path, "test-model", 3), background=True)
    worker.step(FRAME, [TRACK], 0)
    worker.thread.join(2)
    assert not worker.thread.is_alive()

    assert enroll_main(["--delete", "volunteer_a", "--gallery", str(gallery.path)]) == 0
    assert worker.step(FRAME, [TRACK], .1) == {}
    worker.thread.join(2)
    assert worker.step(FRAME, [TRACK], .2)[12]["reason"] == "empty_gallery"
    assert worker.close()


def test_invalid_gallery_replacement_clears_matches(gallery):
    gallery.save()
    events = []
    worker = service(Gallery(gallery.path, "test-model", 3), background=False,
                     event_sink=lambda kind, event: events.append((kind, event)))
    assert worker.step(FRAME, [TRACK], 0)[12]["status"] == "possible_match"

    gallery.path.write_text("not a gallery", encoding="utf-8")
    assert worker.step(FRAME, [TRACK], .1) == worker.step(FRAME, [TRACK], .2) == {}
    assert worker.matcher.gallery.people == {}
    assert [event["event_type"] for kind, event in events if kind == "status"] == ["FACE_GALLERY_UNAVAILABLE"]
    assert worker.close()


def test_identity_reassignment_and_large_jump_clear_cache(gallery):
    worker = service(gallery, background=False)
    worker.step(FRAME, [TRACK], 0)
    token = worker.states[12]["token"]
    worker.backend.detect.return_value = []
    result = worker.step(FRAME, [dict(TRACK, bbox=(110, 0, 190, 200))], .1)
    assert worker.states[12]["token"] != token
    assert result[12]["label"] == "Unknown"


def test_late_result_does_not_attach_to_reused_track(gallery):
    blocked = threading.Event()
    worker = service(gallery, background=True)
    worker.backend.detect.side_effect = lambda image: (blocked.wait(2), [FACE])[1]
    worker.step(FRAME, [TRACK], 0)
    worker.step(FRAME, [], .1)
    worker.step(FRAME, [TRACK], .2)
    blocked.set()
    worker.thread.join(2)
    worker.closed = True
    assert worker.step(FRAME, [TRACK], .3) == {}
    assert worker.close()


def test_backend_error_degrades_without_raw_details(gallery):
    events = []
    worker = service(gallery, background=False, event_sink=lambda k, e: events.append((k, e)))
    worker.backend.detect.side_effect = RuntimeError("private biometric details")
    assert worker.step(FRAME, [TRACK], 0)[12]["label"] == "Unknown"
    assert worker.errors == 1
    assert "private" not in json.dumps(events)
    assert "embedding" not in json.dumps(events)


def test_conflicting_identity_invalidates_track_until_reset(gallery):
    gallery.enroll("volunteer_b", [[0, 1, 0], [.1, 1, 0]], consent=True)
    worker = service(gallery, background=False)
    assert worker.step(FRAME, [TRACK], 0)[12]["label"] == "volunteer_a"
    worker.backend.detect.return_value = [Face(FACE.bbox, unit_vector([0, 1, 0]))]
    assert worker.step(FRAME, [TRACK], 1)[12]["reason"] == "track_identity_conflict"
    assert worker.step(FRAME, [TRACK], 2)[12]["label"] == "Unknown"
    worker.reset()
    assert worker.step(FRAME, [TRACK], 3)[12]["label"] == "volunteer_b"


def test_missing_models_fail_offline(tmp_path):
    with pytest.raises(FileNotFoundError, match="Local"):
        OpenCVFaceBackend(tmp_path)


@pytest.mark.parametrize("contents", [[], {"version": True, "people": {}}, {"version": 1, "people": {}},
    {"version": 1, "people": {}, "model_id": "test", "dimension": "128"}])
def test_corrupted_gallery_fails_as_validation_error(tmp_path, contents):
    path = tmp_path / "corrupted.json"
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError):
        Gallery(path)


def test_non_numeric_embedding_is_a_rejection_not_an_exception(gallery):
    assert Matcher(gallery).match({"not": "an embedding"})["reason"] == "invalid_embedding"


def test_quality_checks_reject_small_blurry_and_missing_embedding(tmp_path):
    # Exercise real adapter gates with stub model objects; no model or camera.
    (tmp_path / "face_detection_yunet_2023mar.onnx").write_bytes(b"test")
    (tmp_path / "face_recognition_sface_2021dec.onnx").write_bytes(b"test")
    detector, recognizer = Mock(), Mock()
    rows = np.array([[5, 5, 10, 10, *([8]*10), .99], [20, 20, 60, 60, *([40]*10), .99]], dtype=np.float32)
    detector.detect.return_value = None, rows
    with patch("cv2.FaceDetectorYN.create", return_value=detector), patch("cv2.FaceRecognizerSF.create", return_value=recognizer):
        backend = OpenCVFaceBackend(tmp_path)
    faces = backend.detect(np.full(FRAME.shape, 128, dtype=np.uint8))
    assert [f.rejection for f in faces] == ["too_small", "poor_quality"]
    recognizer.feature.assert_not_called()


def test_labeled_pair_threshold_evaluation():
    rows = evaluate([dict(similarity=.7, same_identity=True), dict(similarity=.4, same_identity=False)], [.5, .8])
    assert rows[0]["false_accept_rate"] == rows[0]["false_reject_rate"] == 0
    assert rows[1]["false_reject_rate"] == 1
    with pytest.raises(ValueError):
        evaluate([dict(similarity=.7, same_identity=True)], [.5])


@pytest.mark.skipif(not Path("models/face/face_recognition_sface_2021dec.onnx").is_file(), reason="Optional local face models unavailable")
def test_real_opencv_models_load_and_synthetic_feature_is_finite():
    backend = OpenCVFaceBackend()
    assert backend.detect(FRAME) == []
    # Synthetic pixels exercise the pretrained embedding API, not recognition accuracy.
    random_image = np.random.default_rng(7).integers(0, 256, (112, 112, 3), dtype=np.uint8)
    feature = unit_vector(backend.recognizer.feature(random_image), backend.dimension)
    assert feature.shape == (128,) and np.linalg.norm(feature) == pytest.approx(1)
