"""Binary segmentation metrics with explicit empty-mask behavior."""
from __future__ import annotations
import numpy as np


def _validate(predicted: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p, t = np.asarray(predicted, dtype=bool), np.asarray(truth, dtype=bool)
    if p.ndim != 2 or p.shape != t.shape:
        raise ValueError(f"Expected matching 2D masks, got {p.shape} vs {t.shape}")
    return p, t


def iou(predicted: np.ndarray, truth: np.ndarray) -> float:
    p, t = _validate(predicted, truth)
    union = np.count_nonzero(p | t)
    return float(np.count_nonzero(p & t) / union) if union else 1.0


def dice(predicted: np.ndarray, truth: np.ndarray) -> float:
    p, t = _validate(predicted, truth)
    denominator = np.count_nonzero(p) + np.count_nonzero(t)
    return float(2 * np.count_nonzero(p & t) / denominator) if denominator else 1.0


def evaluate_mask(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float | int]:
    p, t = _validate(predicted, truth)
    return {
        "iou": iou(p, t), "dice": dice(p, t),
        "pred_area_px": int(p.sum()), "gt_area_px": int(t.sum()),
    }
