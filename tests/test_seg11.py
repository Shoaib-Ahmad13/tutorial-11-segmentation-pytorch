"""Fast unit tests (no downloads):  pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from seg11.data import _instances_from_id_map, train_test_split_files
from seg11.metrics import confusion, instance_scores, mask_iou, semantic_scores
from seg11.models import VOC_CLASSES, VOC_COLORS, decode_segmentation
from seg11.train import instances_to_semantic


def test_decode_segmentation_uses_voc_palette():
    m = np.array([[0, 15], [2, 0]])
    rgb = decode_segmentation(m)
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8
    assert rgb[0, 1].tolist() == VOC_COLORS[15].tolist() == [192, 128, 128]  # person
    assert len(VOC_CLASSES) == 21 and VOC_CLASSES[15] == "person"


def test_confusion_and_iou():
    gt = np.array([[0, 0, 1, 1]]); pred = np.array([[0, 1, 1, 1]])
    s = semantic_scores(confusion(pred, gt, 2), ["bg", "fg"])
    assert s["per_class"]["fg"]["IoU"] == pytest.approx(2 / 3)
    assert s["per_class"]["bg"]["IoU"] == pytest.approx(1 / 2)
    assert s["pixel_accuracy"] == pytest.approx(3 / 4)
    assert s["per_class"]["fg"]["Dice"] == pytest.approx(0.8)


def test_instances_from_id_map():
    ids = np.array([[0, 1], [2, 2]])
    masks, vals = _instances_from_id_map(ids)
    assert vals == [1, 2] and masks.shape == (2, 2, 2) and masks[1].sum() == 2


def test_mask_iou_and_ap():
    a = np.zeros((1, 4, 4), bool); a[0, :2, :2] = True
    b = np.zeros((2, 4, 4), bool); b[0, :2, :2] = True; b[1, :2, :3] = True
    assert mask_iou(a, b).tolist() == [[1.0, pytest.approx(4 / 6)]]
    gts = [{"masks": a, "labels": np.array([1])}]
    perfect = [{"masks": a, "scores": np.array([0.9]), "labels": np.array([1])}]
    r = instance_scores(perfect, gts, [1])
    assert r["mask_AP50"] == 1.0 and r["mask_AP50_95"] == 1.0
    partial = [{"masks": b[1:], "scores": np.array([0.9]), "labels": np.array([1])}]
    r = instance_scores(partial, gts, [1])
    assert r["mask_AP50"] == 1.0 and r["mask_AP75"] == 0.0  # IoU 0.67


def test_instances_to_semantic_highest_score_wins():
    m = np.zeros((2, 1, 2), bool); m[0, 0, :] = True; m[1, 0, 1] = True
    sem = instances_to_semantic({"masks": m, "labels": np.array([1, 2]), "scores": np.array([0.9, 0.6])}, (1, 2))
    assert sem.tolist() == [[1, 1]]


def test_split_matches_tutorial8():
    files = [f"f{i:03d}" for i in range(150)]
    tr, te = train_test_split_files(files)
    assert len(tr) == 120 and len(te) == 30 and not set(tr) & set(te)
