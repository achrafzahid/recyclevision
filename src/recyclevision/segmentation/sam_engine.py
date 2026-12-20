"""SAM 1 adapters. Lazy imports prevent checkpoint/GPU requirements for classical baselines.

SAM 1 does not classify waste materials. It returns class-agnostic binary masks.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
import numpy as np


def _load_model(checkpoint: str, model_type: str, device: str):
    try:
        import torch
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise RuntimeError(
            "SAM requires torch and official segment-anything. Follow README SAM setup instructions."
        ) from exc
    path = Path(checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SAM checkpoint is missing: {path}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_type not in ("vit_b", "vit_l", "vit_h"):
        raise ValueError("model_type must be vit_b, vit_l or vit_h")
    model = sam_model_registry[model_type](checkpoint=str(path))
    model.to(device=device).eval()
    return model, device


@dataclass
class SamBoxSegmenter:
    checkpoint: str
    model_type: str = "vit_b"
    device: str = "auto"
    name: str = "sam"
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _predictor: object = field(default=None, init=False, repr=False)
    _image_ref: object = field(default=None, init=False, repr=False)
    last_encode_ms: float = field(default=0.0, init=False)

    def _ensure_model(self):
        if self._predictor is None:
            from segment_anything import SamPredictor
            model, self.device = _load_model(self.checkpoint, self.model_type, self.device)
            self._predictor = SamPredictor(model)

    def prepare_image(self, image: np.ndarray) -> float:
        """Encode image once per identity. Do not mutate input image in place."""
        with self._lock:
            self._ensure_model()
            if image is self._image_ref:
                self.last_encode_ms = 0.0
                return 0.0
            tic = time.perf_counter()
            self._predictor.set_image(np.ascontiguousarray(image))
            self._image_ref = image
            self.last_encode_ms = (time.perf_counter() - tic) * 1000
            return self.last_encode_ms

    def segment(self, image: np.ndarray, box) -> np.ndarray:
        with self._lock:
            self.prepare_image(image)
            masks, scores, _ = self._predictor.predict(
                box=np.asarray(box, dtype=np.float32),
                multimask_output=False,
            )
            return np.asarray(masks[0], dtype=bool)


@dataclass
class SamAutoSegmenter:
    checkpoint: str
    model_type: str = "vit_b"
    device: str = "auto"
    points_per_side: int = 16
    min_mask_region_area: int = 0
    name: str = "sam_auto"
    _generator: object = field(default=None, init=False, repr=False)

    def generate(self, image: np.ndarray) -> list[np.ndarray]:
        if self._generator is None:
            from segment_anything import SamAutomaticMaskGenerator
            model, self.device = _load_model(self.checkpoint, self.model_type, self.device)
            self._generator = SamAutomaticMaskGenerator(
                model, points_per_side=self.points_per_side,
                min_mask_region_area=self.min_mask_region_area,
            )
        masks = self._generator.generate(np.ascontiguousarray(image))
        return [np.asarray(m["segmentation"], dtype=bool) for m in masks]


@dataclass
class AutoOtsuSegmenter:
    """Unprompted classical threshold+connected-components object proposal baseline."""
    min_area: int = 100
    name: str = "auto_otsu"

    def generate(self, image: np.ndarray) -> list[np.ndarray]:
        import cv2
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
        # Assume border mostly background; infer the correct binary polarity.
        border = np.r_[binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]]
        if np.mean(border) > 127:
            binary = 255 - binary
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        indices = [idx for idx in range(1, n) if int(stats[idx, cv2.CC_STAT_AREA]) >= self.min_area]
        return [labels == idx for idx in indices]
