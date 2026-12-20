"""RGBA-style overlays and side-by-side benchmark figures."""
from __future__ import annotations
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(0, 200, 125), alpha=0.42) -> np.ndarray:
    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions differ")
    result = image.copy()
    if mask.any():
        result[mask.astype(bool)] = (image[mask.astype(bool)].astype(np.float32) * (1 - alpha)
                                     + np.asarray(color, np.float32) * alpha).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, tuple(map(int, color)), 2)
    return result


def draw_box(image: np.ndarray, box, color=(240, 160, 30)) -> np.ndarray:
    result = image.copy()
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
    return result


def save_comparison(image: np.ndarray, truth: np.ndarray, predictions: dict[str, np.ndarray],
                    scores: dict[str, float], box, path: str | Path) -> None:
    names = ["Input + prompt", "Reference mask"] + list(predictions)
    images = [draw_box(image, box), overlay_mask(image, truth, (0, 185, 112))]
    images += [overlay_mask(image, predictions[n], (230, 94, 47)) for n in predictions]
    ncols = min(3, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2*ncols, 4.2*nrows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(images):
            ax.imshow(images[idx])
            label = names[idx]
            if label in scores:
                label += f" — IoU {scores[label]:.3f}"
            ax.set_title(label, fontsize=11)
    fig.suptitle("RecycleVision | guided, class-agnostic segmentation", fontsize=14)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
