import cv2
import numpy as np
from recyclevision.segmentation.classical import BoxOtsuSegmenter, GrabCutSegmenter


def test_classical_binary_shapes():
    image = np.full((100, 140, 3), (55, 67, 79), np.uint8)
    cv2.ellipse(image, (65, 55), (20, 23), 0, 0, 360, (240, 195, 75), -1)
    box = (32, 25, 95, 87)
    for engine in (BoxOtsuSegmenter(), GrabCutSegmenter(iterations=2)):
        result = engine.segment(image, box)
        assert result.shape == image.shape[:2]
        assert result.dtype == bool
        assert result.sum() > 0
