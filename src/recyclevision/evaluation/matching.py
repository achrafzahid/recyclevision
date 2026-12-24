"""One-to-one, class-agnostic matching for automatic instance discovery."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from recyclevision.evaluation.metrics import iou


@dataclass(frozen=True)
class MatchMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_matched_iou: float


def match_instances(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray], threshold: float = 0.5) -> MatchMetrics:
    if not 0 <= threshold <= 1:
        raise ValueError("IoU threshold must be in [0, 1]")
    npred, ngt = len(pred_masks), len(gt_masks)
    if npred and ngt:
        overlaps = np.array([[iou(p, g) for g in gt_masks] for p in pred_masks])
        # Zero out sub-threshold matches *before* assignment so they do not occupy valid slots.
        usable = np.where(overlaps >= threshold, overlaps, 0)
        rows, cols = linear_sum_assignment(-usable)
        chosen = [float(overlaps[r, c]) for r, c in zip(rows, cols) if usable[r, c] > 0]
    else:
        chosen = []
    tp = len(chosen)
    fp, fn = npred - tp, ngt - tp
    precision = tp / (tp + fp) if tp + fp else (1.0 if ngt == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return MatchMetrics(tp, fp, fn, precision, recall, f1,
                        float(np.mean(chosen)) if chosen else 0.0)
