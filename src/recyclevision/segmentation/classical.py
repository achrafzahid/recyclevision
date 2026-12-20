"""Classical segmentation baselines. All consume RGB images and the same XYXY box."""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from recyclevision.geometry import clip_box


def _roi(box, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = clip_box(box, w, h)
    left, top = int(np.floor(x1)), int(np.floor(y1))
    right, bottom = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
    return left, top, right, bottom


@dataclass
class GrabCutSegmenter:
    iterations: int = 5
    name: str = "grabcut"

    def segment(self, image: np.ndarray, box) -> np.ndarray:
        h, w = image.shape[:2]
        l, t, r, b = _roi(box, image.shape)
        if r - l < 3 or b - t < 3:
            raise ValueError("GrabCut box too small")
        # When box reaches an image boundary, pad so the outside is still known background.
        # Ensure rectangle does not consume the entire padded image.
        padding = 3
        bgr = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)
        padded = cv2.copyMakeBorder(bgr, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        mask = np.zeros(padded.shape[:2], np.uint8)
        bg_model, fg_model = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        rect = (l + padding, t + padding, r - l, b - t)
        cv2.grabCut(padded, mask, rect, bg_model, fg_model, self.iterations, cv2.GC_INIT_WITH_RECT)
        foreground = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
        return foreground[padding:padding+h, padding:padding+w].copy()


@dataclass
class BoxOtsuSegmenter:
    """Simple *box-guided* Otsu baseline, not full unsupervised discovery.

    Polarity is chosen using the border of the ROI, then keep the foreground component
    with the strongest intersection with the central 50% of the ROI.
    """
    name: str = "box_otsu"

    def segment(self, image: np.ndarray, box) -> np.ndarray:
        h, w = image.shape[:2]
        l, t, r, b = _roi(box, image.shape)
        roi = image[t:b, l:r]
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            raise ValueError("Otsu ROI too small")
        _, candidate = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidate = candidate > 0
        # Choose polarity for which center is foreground more than the border.
        border = np.zeros_like(candidate, dtype=bool)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        cy0, cy1 = gray.shape[0] // 4, max(gray.shape[0] // 4 + 1, 3 * gray.shape[0] // 4)
        cx0, cx1 = gray.shape[1] // 4, max(gray.shape[1] // 4 + 1, 3 * gray.shape[1] // 4)
        inner = np.zeros_like(candidate, dtype=bool)
        inner[cy0:cy1, cx0:cx1] = True
        def score(m):
            return float(np.mean(m[inner])) - float(np.mean(m[border]))
        if score(~candidate) > score(candidate):
            candidate = ~candidate
        # Remove tiny components, retain central dominant component.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
        selected = np.zeros_like(candidate, dtype=bool)
        if n > 1:
            scores = [int(np.sum((labels == idx) & inner)) for idx in range(1, n)]
            best = 1 + int(np.argmax(scores))
            if stats[best, cv2.CC_STAT_AREA] >= 2:
                selected = labels == best
        full = np.zeros((h, w), dtype=bool)
        full[t:b, l:r] = selected
        return full
