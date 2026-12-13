"""Unit and end-to-end tests for Task 2 classical object finder."""

from pathlib import Path

import cv2
import numpy as np

from scripts.generate_sample_scene import generate_scene
from src.descriptors import ClassicalDescriptorExtractor, descriptor_similarity
from src.main import find_objects, load_config
from src.matcher import DetectedObject, non_max_suppression
from src.proposals import ClassicalProposalSearcher


def test_descriptor_brightness_invariance_and_class_separation():
    ext = ClassicalDescriptorExtractor()
    red = np.full((100, 100, 3), (180, 190, 200), dtype=np.uint8)
    cv2.circle(red, (50, 50), 36, (38, 38, 185), -1)
    red_bright = np.clip(red.astype(np.float32) * 1.22, 0, 255).astype(np.uint8)
    orange = np.full((100, 100, 3), (180, 190, 200), dtype=np.uint8)
    cv2.circle(orange, (50, 50), 36, (30, 132, 238), -1)

    d_red = ext.extract(red, (14, 14, 86, 86))
    d_red_b = ext.extract(red_bright, (14, 14, 86, 86))
    d_orange = ext.extract(orange, (14, 14, 86, 86))

    same_sim = descriptor_similarity(d_red, d_red_b)
    diff_sim = descriptor_similarity(d_red, d_orange)
    assert same_sim > 0.85
    assert same_sim > diff_sim + 0.20


def test_nms_removes_overlapping_boxes():
    d1 = DetectedObject((10, 10, 60, 60), "Apple", 0.92, 2500.0, (35.0, 35.0))
    d2 = DetectedObject((14, 12, 64, 62), "Apple", 0.81, 2500.0, (39.0, 37.0))
    d3 = DetectedObject((120, 120, 170, 170), "Orange", 0.88, 2500.0, (145.0, 145.0))
    kept = non_max_suppression([d1, d2, d3], iou_threshold=0.35)
    assert len(kept) == 2
    assert kept[0].score == 0.92


def test_watershed_splits_touching_circles():
    bg = np.full((240, 360, 3), (180, 190, 200), dtype=np.uint8)
    cv2.circle(bg, (120, 120), 48, (40, 40, 185), -1)
    cv2.circle(bg, (214, 120), 48, (30, 135, 240), -1)

    searcher = ClassicalProposalSearcher(watershed_min_peak_dist_px=24, solidity_split_threshold=0.90)
    props, _ = searcher.search(bg)
    assert len(props) >= 2


def test_bottles_and_cartons_do_not_oversplit():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config/config.yaml")
    img = np.full((600, 900, 3), (205, 205, 200), dtype=np.uint8)

    # 4 elongated bottles (body + cap neck) and 4 rectangular cartons
    for x in (90, 270, 450, 630):
        cv2.rectangle(img, (x, 90), (x + 56, 240), (190, 130, 40), -1)   # Bottle body
        cv2.rectangle(img, (x + 16, 60), (x + 40, 92), (60, 60, 210), -1)  # Bottle cap
    for x in (80, 280, 480, 680):
        cv2.rectangle(img, (x, 350), (x + 120, 460), (75, 135, 175), -1)  # Carton

    dets, _, _ = find_objects(img, cfg, mode="auto", num_classes=2, class_names=["Bottle", "Carton"])
    assert len(dets) == 8
    counts = sorted([sum(1 for d in dets if d.label == lbl) for lbl in {d.label for d in dets}])
    assert counts == [4, 4]


def test_end_to_end_one_shot_and_unsupervised_on_sample_scene(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config/config.yaml")
    img_path, _, _ = generate_scene(tmp_path)
    img = cv2.imread(str(img_path))

    # 1. One-shot reference mode (using refs/apple.jpg and refs/orange.jpg)
    dets_ref, _, stats_ref = find_objects(img, cfg, refs_dir=tmp_path / "refs", mode="refs")
    apples = [d for d in dets_ref if d.label == "Apple"]
    oranges = [d for d in dets_ref if d.label == "Orange"]
    assert len(apples) == 5
    assert len(oranges) == 5
    assert stats_ref["total_latency_ms"] < 500.0

    # 2. Zero-label unsupervised mode (no refs at all)
    dets_auto, _, _ = find_objects(img, cfg, refs_dir=None, mode="auto", num_classes=2)
    labels = sorted({d.label for d in dets_auto})
    assert len(dets_auto) == 10
    assert len(labels) == 2
    counts = [sum(1 for d in dets_auto if d.label == lbl) for lbl in labels]
    assert sorted(counts) == [5, 5]
