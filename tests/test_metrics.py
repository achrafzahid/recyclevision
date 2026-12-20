import numpy as np
import pytest
from recyclevision.evaluation.metrics import dice, evaluate_mask, iou
from recyclevision.evaluation.matching import match_instances


def test_iou_dice_known_overlap():
    a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    a[0:2, 0:2] = True
    b[1:3, 0:2] = True
    assert iou(a, b) == pytest.approx(2/6)
    assert dice(a, b) == pytest.approx(4/8)
    assert evaluate_mask(a, b)["gt_area_px"] == 4


def test_empty_masks_and_invalid_shape():
    a = np.zeros((3, 3), bool)
    assert iou(a, a) == 1.0 and dice(a, a) == 1.0
    a[0, 0] = True
    assert iou(a, ~a) == 0.0
    with pytest.raises(ValueError):
        iou(a, np.zeros((2, 2)))


def test_instance_matching_false_positives():
    gt = [np.zeros((10, 10), bool) for _ in range(2)]
    gt[0][1:3, 1:3] = True
    gt[1][6:8, 6:8] = True
    pred = [gt[0].copy(), gt[0].copy()]
    r = match_instances(pred, gt, .5)
    assert r.tp == 1 and r.fp == 1 and r.fn == 1
    assert r.precision == .5 and r.recall == .5


def test_empty_list_matching():
    r = match_instances([], [], .5)
    assert (r.tp, r.fp, r.fn) == (0, 0, 0)
    assert r.precision == 1 and r.recall == 1
