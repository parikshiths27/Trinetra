"""TRINETRA V0.5.2 — Unit tests for External Generalization Evaluation.

Covers:
- VOC XML parser
- VOC bounding box validation and clamping
- VOC -> YOLO coordinate conversion
- IoU computation
- Prediction-to-ground-truth matching
- Average Precision (AP) calculation
- mAP@0.50:0.95 range calculation
- Per-image CSV generation
- OCR result serialization
- Comparison report generation
- YOLO label reader
"""

import csv
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.inspect_external_anpr_dataset import (
    VOCAnnotation,
    VOCBBox,
    parse_voc_xml,
    validate_bbox,
)
from scripts.prepare_external_anpr_eval import voc_to_yolo
from scripts.run_v052_external_eval import (
    compute_iou,
    match_predictions_to_ground_truth,
    compute_ap,
    compute_map_range,
    read_yolo_labels,
    _build_comparison,
    _write_per_image_csv,
    _write_ocr_csv,
)


# ---------------------------------------------------------------------------
# VOC Parser tests
# ---------------------------------------------------------------------------

class TestVOCParser:
    """Tests for Pascal VOC XML annotation parser."""

    def _create_voc_xml(self, tmpdir, filename="test.xml", objects=None, width=640, height=480):
        """Helper: create a minimal VOC XML file."""
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "test"
        ET.SubElement(root, "filename").text = filename.replace(".xml", ".jpg")

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = "3"

        ET.SubElement(root, "segmented").text = "0"

        if objects is None:
            objects = [{"name": "number_plate", "bbox": (100, 200, 300, 250)}]

        for obj in objects:
            obj_el = ET.SubElement(root, "object")
            ET.SubElement(obj_el, "name").text = obj["name"]
            ET.SubElement(obj_el, "truncated").text = "0"
            ET.SubElement(obj_el, "occluded").text = "0"
            ET.SubElement(obj_el, "difficult").text = "0"

            bbox = ET.SubElement(obj_el, "bndbox")
            ET.SubElement(bbox, "xmin").text = str(obj["bbox"][0])
            ET.SubElement(bbox, "ymin").text = str(obj["bbox"][1])
            ET.SubElement(bbox, "xmax").text = str(obj["bbox"][2])
            ET.SubElement(bbox, "ymax").text = str(obj["bbox"][3])

            if "plate_text" in obj:
                attrs = ET.SubElement(obj_el, "attributes")
                attr = ET.SubElement(attrs, "attribute")
                ET.SubElement(attr, "name").text = "number_plate_text"
                ET.SubElement(attr, "value").text = obj["plate_text"]

        path = os.path.join(tmpdir, filename)
        tree = ET.ElementTree(root)
        tree.write(path, encoding="unicode")
        return path

    def test_parse_single_object(self, tmp_path):
        path = self._create_voc_xml(str(tmp_path))
        ann = parse_voc_xml(path)
        assert len(ann.objects) == 1
        assert ann.objects[0].class_name == "number_plate"
        assert ann.objects[0].xmin == 100
        assert ann.objects[0].ymax == 250
        assert ann.width == 640
        assert ann.height == 480

    def test_parse_multiple_objects(self, tmp_path):
        objects = [
            {"name": "number_plate", "bbox": (10, 20, 100, 50)},
            {"name": "number_plate", "bbox": (200, 300, 400, 350)},
        ]
        path = self._create_voc_xml(str(tmp_path), objects=objects)
        ann = parse_voc_xml(path)
        assert len(ann.objects) == 2

    def test_parse_with_plate_text(self, tmp_path):
        objects = [
            {"name": "number_plate", "bbox": (10, 20, 100, 50), "plate_text": "KA01AB1234"},
        ]
        path = self._create_voc_xml(str(tmp_path), objects=objects)
        ann = parse_voc_xml(path)
        assert ann.objects[0].plate_text == "KA01AB1234"

    def test_parse_subpixel_coordinates(self, tmp_path):
        objects = [
            {"name": "number_plate", "bbox": (100.5, 200.75, 300.25, 250.1)},
        ]
        path = self._create_voc_xml(str(tmp_path), objects=objects)
        ann = parse_voc_xml(path)
        assert ann.objects[0].xmin == 100.5
        assert ann.objects[0].ymin == 200.75

    def test_parse_invalid_xml(self, tmp_path):
        path = os.path.join(str(tmp_path), "bad.xml")
        with open(path, "w") as f:
            f.write("not valid xml")
        ann = parse_voc_xml(path)
        assert len(ann.parse_errors) > 0


# ---------------------------------------------------------------------------
# BBox validation tests
# ---------------------------------------------------------------------------

class TestBBoxValidation:
    """Tests for bounding box validation and clamping."""

    def test_valid_bbox(self):
        bbox = VOCBBox(xmin=10, ymin=20, xmax=100, ymax=50, class_name="number_plate")
        corrected, corrections = validate_bbox(bbox, 480, 640)
        assert len(corrections) == 0
        assert corrected.xmin == 10

    def test_clamp_negative(self):
        bbox = VOCBBox(xmin=-5, ymin=-10, xmax=100, ymax=50, class_name="number_plate")
        corrected, corrections = validate_bbox(bbox, 480, 640)
        assert corrected.xmin == 0
        assert corrected.ymin == 0
        assert len(corrections) == 2

    def test_clamp_exceeds_image(self):
        bbox = VOCBBox(xmin=10, ymin=20, xmax=700, ymax=500, class_name="number_plate")
        corrected, corrections = validate_bbox(bbox, 640, 480)
        assert corrected.xmax == 640
        assert corrected.ymax == 480
        assert len(corrections) == 2

    def test_invalid_ordering(self):
        bbox = VOCBBox(xmin=300, ymin=20, xmax=100, ymax=50, class_name="number_plate")
        _, corrections = validate_bbox(bbox, 480, 640)
        assert any("INVALID" in c for c in corrections)

    def test_preserves_plate_text(self):
        bbox = VOCBBox(xmin=10, ymin=20, xmax=100, ymax=50, class_name="number_plate", plate_text="AB12CD")
        corrected, _ = validate_bbox(bbox, 480, 640)
        assert corrected.plate_text == "AB12CD"


# ---------------------------------------------------------------------------
# VOC -> YOLO conversion tests
# ---------------------------------------------------------------------------

class TestVOCToYOLO:
    """Tests for VOC -> YOLO coordinate conversion."""

    def test_center_bbox(self):
        cx, cy, w, h = voc_to_yolo(0, 0, 640, 480, 640, 480)
        assert abs(cx - 0.5) < 1e-6
        assert abs(cy - 0.5) < 1e-6
        assert abs(w - 1.0) < 1e-6
        assert abs(h - 1.0) < 1e-6

    def test_quarter_bbox(self):
        cx, cy, w, h = voc_to_yolo(0, 0, 320, 240, 640, 480)
        assert abs(cx - 0.25) < 1e-6
        assert abs(cy - 0.25) < 1e-6
        assert abs(w - 0.5) < 1e-6
        assert abs(h - 0.5) < 1e-6

    def test_clamp_to_unit(self):
        cx, cy, w, h = voc_to_yolo(-10, -10, 700, 500, 640, 480)
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0
        assert 0.0 <= w <= 1.0
        assert 0.0 <= h <= 1.0


# ---------------------------------------------------------------------------
# IoU tests
# ---------------------------------------------------------------------------

class TestIoU:
    """Tests for IoU computation."""

    def test_perfect_overlap(self):
        iou = compute_iou((0, 0, 100, 100), (0, 0, 100, 100))
        assert abs(iou - 1.0) < 1e-6

    def test_no_overlap(self):
        iou = compute_iou((0, 0, 50, 50), (100, 100, 200, 200))
        assert abs(iou) < 1e-6

    def test_partial_overlap(self):
        iou = compute_iou((0, 0, 100, 100), (50, 50, 150, 150))
        # Intersection: 50x50 = 2500; Union: 10000 + 10000 - 2500 = 17500
        expected = 2500.0 / 17500.0
        assert abs(iou - expected) < 1e-4

    def test_contained(self):
        iou = compute_iou((0, 0, 100, 100), (25, 25, 75, 75))
        # Intersection: 50x50 = 2500; Union: 10000 + 2500 - 2500 = 10000
        expected = 2500.0 / 10000.0
        assert abs(iou - expected) < 1e-4

    def test_zero_area_box(self):
        iou = compute_iou((0, 0, 0, 0), (0, 0, 100, 100))
        assert iou == 0.0


# ---------------------------------------------------------------------------
# Prediction matching tests
# ---------------------------------------------------------------------------

class TestMatching:
    """Tests for prediction-to-ground-truth matching."""

    def test_perfect_match(self):
        gt = [(0, 0, 100, 100)]
        pred = [(0, 0, 100, 100)]
        confs = [0.9]
        tp, fp, fn, _ = match_predictions_to_ground_truth(gt, pred, confs)
        assert tp == 1 and fp == 0 and fn == 0

    def test_no_predictions(self):
        gt = [(0, 0, 100, 100)]
        tp, fp, fn, _ = match_predictions_to_ground_truth(gt, [], [])
        assert tp == 0 and fp == 0 and fn == 1

    def test_no_ground_truth(self):
        pred = [(0, 0, 100, 100)]
        confs = [0.9]
        tp, fp, fn, _ = match_predictions_to_ground_truth([], pred, confs)
        assert tp == 0 and fp == 1 and fn == 0

    def test_one_tp_one_fp(self):
        gt = [(0, 0, 100, 100)]
        pred = [(0, 0, 100, 100), (500, 500, 600, 600)]
        confs = [0.9, 0.5]
        tp, fp, fn, _ = match_predictions_to_ground_truth(gt, pred, confs)
        assert tp == 1 and fp == 1 and fn == 0

    def test_greedy_matching_by_confidence(self):
        gt = [(0, 0, 100, 100)]
        pred = [(0, 0, 100, 100), (5, 5, 95, 95)]  # Both overlap with GT
        confs = [0.5, 0.9]  # Higher conf should match first
        tp, fp, fn, details = match_predictions_to_ground_truth(gt, pred, confs)
        assert tp == 1 and fp == 1 and fn == 0

    def test_below_iou_threshold(self):
        gt = [(0, 0, 100, 100)]
        pred = [(80, 80, 120, 120)]  # Small overlap
        confs = [0.9]
        tp, fp, fn, _ = match_predictions_to_ground_truth(gt, pred, confs, iou_threshold=0.5)
        assert tp == 0 and fp == 1 and fn == 1


# ---------------------------------------------------------------------------
# AP / mAP tests
# ---------------------------------------------------------------------------

class TestAPCalculation:
    """Tests for Average Precision calculation."""

    def test_perfect_ap(self):
        gt = [[(0, 0, 100, 100)]]
        pred = [[(0, 0, 100, 100)]]
        confs = [[0.9]]
        ap = compute_ap(gt, pred, confs, iou_threshold=0.5)
        assert ap > 0.9

    def test_zero_ap_no_predictions(self):
        gt = [[(0, 0, 100, 100)]]
        pred = [[]]
        confs = [[]]
        ap = compute_ap(gt, pred, confs)
        assert ap == 0.0

    def test_map_range(self):
        gt = [[(0, 0, 100, 100)]]
        pred = [[(0, 0, 100, 100)]]
        confs = [[0.9]]
        mean_ap, per_iou = compute_map_range(gt, pred, confs)
        assert mean_ap > 0.0
        assert "AP@0.50" in per_iou
        assert "AP@0.75" in per_iou

    def test_no_gt_boxes(self):
        ap = compute_ap([[]], [[(0, 0, 50, 50)]], [[0.9]])
        assert ap == 0.0


# ---------------------------------------------------------------------------
# YOLO label reader tests
# ---------------------------------------------------------------------------

class TestYOLOLabelReader:
    """Tests for YOLO label file reading."""

    def test_read_single_label(self, tmp_path):
        label_file = tmp_path / "test.txt"
        label_file.write_text("0 0.5 0.5 0.5 0.5\n")
        boxes = read_yolo_labels(str(label_file), 640, 480)
        assert len(boxes) == 1
        x1, y1, x2, y2 = boxes[0]
        assert abs(x1 - 160) < 1
        assert abs(y1 - 120) < 1
        assert abs(x2 - 480) < 1
        assert abs(y2 - 360) < 1

    def test_read_missing_file(self):
        boxes = read_yolo_labels("nonexistent.txt", 640, 480)
        assert len(boxes) == 0

    def test_read_empty_file(self, tmp_path):
        label_file = tmp_path / "empty.txt"
        label_file.write_text("")
        boxes = read_yolo_labels(str(label_file), 640, 480)
        assert len(boxes) == 0


# ---------------------------------------------------------------------------
# Comparison report tests
# ---------------------------------------------------------------------------

class TestComparisonReport:
    """Tests for IURS vs DataCluster comparison generation."""

    def test_comparison_structure(self):
        metrics = {
            "plate_detection_precision": 0.85,
            "plate_detection_recall": 0.80,
            "plate_detection_f1": 0.8235,
            "mAP_at_0.50": 0.82,
            "mAP_at_0.50_0.95": 0.55,
        }
        comp = _build_comparison(metrics)
        assert "iurs_internal_test" in comp
        assert "datacluster_external" in comp
        assert "differences" in comp
        assert "interpretation" in comp

    def test_differences_are_numeric(self):
        metrics = {
            "plate_detection_precision": 0.90,
            "plate_detection_recall": 0.88,
            "plate_detection_f1": 0.89,
            "mAP_at_0.50": 0.92,
            "mAP_at_0.50_0.95": 0.60,
        }
        comp = _build_comparison(metrics)
        for key, val in comp["differences"].items():
            assert isinstance(val, float)

    def test_cctv_disclaimer_present(self):
        metrics = {
            "plate_detection_precision": 0.90,
            "plate_detection_recall": 0.88,
            "plate_detection_f1": 0.89,
            "mAP_at_0.50": 0.92,
            "mAP_at_0.50_0.95": 0.60,
        }
        comp = _build_comparison(metrics)
        has_cctv_disclaimer = any("CCTV" in interp for interp in comp["interpretation"])
        assert has_cctv_disclaimer


# ---------------------------------------------------------------------------
# CSV serialization tests
# ---------------------------------------------------------------------------

class TestCSVWriters:
    """Tests for CSV output writers."""

    def test_per_image_csv(self, tmp_path):
        results = [
            {"filename": "test.jpg", "gt_plates": 1, "pred_plates": 1,
             "true_positives": 1, "false_positives": 0, "false_negatives": 0,
             "max_iou": 0.85, "best_matched_conf": 0.92, "latency_ms": 15.5},
        ]
        csv_path = str(tmp_path / "results.csv")
        _write_per_image_csv(results, csv_path)
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["filename"] == "test.jpg"
        assert rows[0]["true_positives"] == "1"

    def test_ocr_csv(self, tmp_path):
        results = [
            {"filename": "test.jpg", "plate_bbox": [10, 20, 100, 50],
             "detector_confidence": 0.9, "ocr_raw_text": "KA01AB1234",
             "ocr_normalized_text": "KA01AB1234", "ocr_confidence": 0.85},
        ]
        csv_path = str(tmp_path / "ocr.csv")
        _write_ocr_csv(results, csv_path)
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["ocr_raw_text"] == "KA01AB1234"
