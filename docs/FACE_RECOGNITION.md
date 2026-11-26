# Consented volunteer face recognition

This optional academic prototype recognizes only local, explicitly enrolled
volunteers in controlled tests. It never searches an external identity database.
Use pseudonymous IDs, obtain consent from everyone visible in test material, and
stop recognition when consent is withdrawn. Unknown faces do not affect risk.

## Backend and models

The adapter uses OpenCV YuNet detection (five landmarks), SFace alignment and
128-dimensional embeddings. It uses the installed OpenCV CPU runtime, so it adds
no InsightFace/ONNX Runtime dependencies or changes to torch, CUDA or NumPy.
InsightFace and ONNX Runtime were not installed in this workspace; their actual
installed API could therefore not be verified. The preferred InsightFace route
was evaluated and deferred to avoid adding a new dependency stack.

Primary sources checked on 9 November 2026:

- [OpenCV recognition API and alignment](https://docs.opencv.org/4.13.0/d0/dd4/tutorial_dnn_face.html).
- [YuNet MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE).
- [SFace Apache 2.0 license](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE).
- [InsightFace code/model license distinction](https://github.com/deepinsight/insightface#license):
  code MIT; provided pretrained models restricted to noncommercial research.

The setup script downloads approximately 39 MB from official OpenCV Zoo, checks
free disk space, bounds size/time, verifies pinned SHA-256 values, and stores
license files alongside ignored weights. It never upgrades dependencies.
Normal recognition never downloads models. Missing models disable the optional
module in surveillance; standalone enrollment/image commands fail clearly.

```powershell
$py = '.\.runtime\python\python.exe' # or your working Python 3.11 environment
& $py scripts/setup_face_models.py --download
& $py scripts/setup_face_models.py # verify existing weights, no network
```

## Enrollment and removal

Provide 2–32 distinct good reference images per volunteer. Input folders may
contain at most 128 images. Use one visible face per image. Images with zero or
multiple faces, small faces, low sharpness, extreme brightness or unavailable
embeddings are rejected. Enrollment requires at least two remaining distinct
embeddings; duplicate IDs, inconsistent samples and cross-identity duplicate
references are rejected. No raw images or aligned crops are saved.

```powershell
& $py scripts/enroll_face.py --person-id volunteer_a --images 'C:\ConsentedImages\volunteer_a' --consent --retention-days 30
& $py scripts/enroll_face.py --list
& $py scripts/enroll_face.py --delete volunteer_a
& $py scripts/recognize_image.py --image 'C:\ConsentedImages\held_out.png' --consent --threshold 0.5
```

Default gallery: `data/faces/gallery.json`, ignored by Git. Records include the
embedding-model checksum, dimension, consent acknowledgement and expiry. JSON
validation rejects incompatible models and nonfinite vectors. Atomic replacement
prevents partial writes. Use a single enrollment writer; concurrent gallery
editing is not supported. Restrict folder access to the operator using Windows
permissions. The gallery is biometric data and is **not encrypted**.

Expiry (30 days by default, maximum 365) prevents new matches after expiry. Delete
expired enrollment records with `--delete`. Running recognition reloads a changed
gallery before processing the next observed frame, clears its track labels, and
discards results from the previous gallery. An unreadable or invalid replacement
clears the gallery in memory and disables recognition for the rest of the run.
Deleting a gallery identity cannot erase previously saved videos, pseudonym
observations or backups: remove those run folders according to the participants'
agreed retention policy. Raw input images remain under the participant/operator's
control. Do not upload galleries, participant photos or annotated recordings.

## Matching, track safety and limitations

Cosine similarity is in [-1, 1], **not a probability**. A score >= the configurable
threshold (default 0.5) produces a `possible_match` only if the next identity's
score is farther away than the ambiguity margin (default 0.05). Rejected faces
remain `Unknown`; no rejected candidate identity is exposed.

The default threshold is an engineering starting point, not validated accuracy.
Collect held-out same-person and different-person pairs from consenting volunteers,
including the actual camera distance, lighting and occlusions. Never evaluate on
enrollment images. Export labeled pair scores to a JSON array:

```json
[{"similarity": 0.72, "same_identity": true}, {"similarity": 0.22, "same_identity": false}]
```

These values illustrate the format only. Evaluate actual observations:

```powershell
& $py scripts/evaluate_face_threshold.py --pairs data/faces/held_out_pairs.json --thresholds 0.4 0.5 0.6 0.7
```

This reports false accept/reject fractions for the supplied pairs. It does not
calibrate surveillance accuracy, multi-person identification or spoof resistance.

Person association requires exactly one containing upper-body person box and one
face for that track. Overlapping boxes/multiple faces are rejected. Results are
rate-limited, expire after three seconds, and are cleared on absence, large box
jumps and tracking resets. Generation tokens reject late asynchronous results
after track-ID reuse. Conflicting matched identities invalidate the track's face
label until its lifecycle resets. ByteTrack may still switch IDs during crossings:
this association is conservative geometry, not a guarantee of real-world identity.

There is no liveness/anti-spoofing model, explicit occlusion detector, or measured
recognition accuracy. Blur/size/brightness gates cannot detect every unsuitable
face. Human review is required; do not use recognition as proof of identity or
authorization. Models were smoke-tested on synthetic input; no real volunteer
images were available for enrollment/accuracy validation.
