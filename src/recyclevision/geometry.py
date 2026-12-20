"""Validated XYXY boxes and lossless mask resizing."""
from __future__ import annotations
import random
import cv2
import numpy as np


def coco_to_xyxy(bbox) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError("COCO bounding box must be [x, y, width, height]")
    x, y, w, h = map(float, bbox)
    if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
        raise ValueError(f"Invalid COCO bbox: {bbox}")
    return (x, y, x + w, y + h)


def clip_box(box, width: int, height: int) -> tuple[float, float, float, float]:
    if len(box) != 4 or not np.isfinite(box).all():
        raise ValueError(f"Invalid box: {box}")
    x1, y1, x2, y2 = map(float, box)
    x1, x2 = max(0.0, min(x1, float(width - 1))), max(0.0, min(x2, float(width)))
    y1, y2 = max(0.0, min(y1, float(height - 1))), max(0.0, min(y2, float(height)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"Box is too small after clipping: {(x1,y1,x2,y2)}")
    return x1, y1, x2, y2


def resize_image(image: np.ndarray, max_side: int = 1024) -> tuple[np.ndarray, float, float]:
    """Return RGB image and exact x/y scaling factors; max_side=0 preserves original."""
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected HxWx3 RGB image")
    h, w = image.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return np.ascontiguousarray(image), 1.0, 1.0
    s = max_side / max(h, w)
    nw, nh = max(2, round(w * s)), max(2, round(h * s))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized), nw / w, nh / h


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize boolean masks only by nearest-neighbor, preserving binary labels."""
    h, w = shape
    if tuple(mask.shape) == (h, w):
        return np.asarray(mask, dtype=bool)
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def scale_box(box, sx: float, sy: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def perturb_box(box, fraction: float, mode: str, width: int, height: int,
                rng: random.Random | None = None) -> tuple[float, float, float, float]:
    """Prompt error as a fraction of bbox width and height; deterministic if rng is seeded."""
    if not 0 <= fraction < 0.5:
        raise ValueError("fraction must lie in [0, 0.5)")
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * fraction, (y2 - y1) * fraction
    if mode == "expand":
        altered = (x1 - dx, y1 - dy, x2 + dx, y2 + dy)
    elif mode == "shrink":
        altered = (x1 + dx, y1 + dy, x2 - dx, y2 - dy)
    elif mode == "shift":
        rand = rng or random.Random(0)
        tx, ty = rand.uniform(-dx, dx), rand.uniform(-dy, dy)
        altered = (x1 + tx, y1 + ty, x2 + tx, y2 + ty)
    else:
        raise ValueError("mode must be 'expand', 'shrink', or 'shift'")
    return clip_box(altered, width, height)
