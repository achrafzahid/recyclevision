import random
import numpy as np
import pytest
from recyclevision.geometry import (coco_to_xyxy, clip_box, perturb_box,
                                    resize_image, resize_mask, scale_box)


def test_coco_conversion_and_scaling():
    assert coco_to_xyxy([10, 20, 30, 40]) == (10, 20, 40, 60)
    assert scale_box((10, 20, 40, 60), .5, .25) == (5, 5, 20, 15)
    with pytest.raises(ValueError):
        coco_to_xyxy([1, 2, -5, 3])


def test_resize_mask_remains_binary():
    img = np.zeros((600, 1200, 3), np.uint8)
    img2, sx, sy = resize_image(img, 300)
    assert img2.shape == (150, 300, 3)
    assert sx == sy == .25
    mask = np.zeros((10, 10), bool)
    mask[3:7, 4:6] = 1
    result = resize_mask(mask, (15, 15))
    assert result.dtype == bool and result.shape == (15, 15)


def test_perturb_deterministic_and_bounds():
    box = (20, 20, 80, 90)
    assert perturb_box(box, 0, "expand", 100, 100) == box
    grown = perturb_box(box, .1, "expand", 100, 100)
    assert grown[0] < box[0] and grown[2] > box[2]
    a = perturb_box(box, .2, "shift", 100, 100, random.Random(5))
    b = perturb_box(box, .2, "shift", 100, 100, random.Random(5))
    assert a == b
    with pytest.raises(ValueError):
        clip_box((1, 1, 1, 1), 100, 100)
