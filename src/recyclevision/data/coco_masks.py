"""COCO binary mask encoding/decoding.

Uses official pycocotools when available (recommended for real experiments). A
self-contained NumPy/OpenCV fallback supports standard compressed/uncompressed
COCO RLE; polygon fallback rasterization may differ by boundary pixels from
pycocotools. No external model/dataset assets are included.
"""
from __future__ import annotations
import cv2
import numpy as np

try:
    from pycocotools import mask as _coco
except ImportError:
    _coco = None


def _uncompress_counts(data: str | bytes) -> list[int]:
    """Decode COCO's 5-bit signed differential RLE (maskApi.c specification)."""
    if isinstance(data, bytes):
        data = data.decode("ascii")
    result = []
    pos = 0
    while pos < len(data):
        x = 0
        shift = 0
        while True:
            c = ord(data[pos]) - 48
            pos += 1
            if not 0 <= c <= 63:
                raise ValueError("Invalid COCO compressed RLE character")
            x |= (c & 0x1F) << (5 * shift)
            shift += 1
            if not (c & 0x20):
                if c & 0x10:
                    x |= -1 << (5 * shift)
                break
            if pos >= len(data):
                raise ValueError("Truncated COCO RLE string")
        if len(result) > 2:
            x += result[-2]
        if x < 0:
            raise ValueError("Negative RLE run length")
        result.append(int(x))
    return result


def _compress_counts(counts: list[int]) -> str:
    """Encode COCO compressed RLE without requiring compiled extensions."""
    parts = []
    for i, raw in enumerate(counts):
        x = int(raw) - (int(counts[i-2]) if i > 2 else 0)
        while True:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if (c & 0x10) else x != 0
            if more:
                c |= 0x20
            parts.append(chr(c + 48))
            if not more:
                break
    return "".join(parts)


def encode_rle(mask: np.ndarray, compressed=True) -> dict:
    m = np.asarray(mask, dtype=np.uint8)
    if m.ndim != 2:
        raise ValueError("COCO mask must have two dimensions")
    if _coco is not None and compressed:
        rle = _coco.encode(np.asfortranarray(m))
        return {"size": list(m.shape), "counts": rle["counts"].decode("ascii")}
    pixels = m.ravel(order="F")
    transitions = np.flatnonzero(np.diff(pixels) != 0) + 1
    runs = np.diff(np.r_[0, transitions, pixels.size]).astype(int).tolist()
    if pixels.size and pixels[0]:
        runs.insert(0, 0)
    return {"size": list(m.shape), "counts": _compress_counts(runs) if compressed else runs}


def decode_mask(segmentation, height: int, width: int) -> np.ndarray:
    if _coco is not None:
        if isinstance(segmentation, list):
            if not segmentation:
                return np.zeros((height, width), dtype=bool)
            rle = _coco.merge(_coco.frPyObjects(segmentation, height, width))
        elif isinstance(segmentation, dict):
            counts = segmentation.get("counts")
            if isinstance(counts, list):
                rle = _coco.frPyObjects(segmentation, height, width)
            else:
                rle = {"size": [height, width], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
        else:
            raise TypeError("Expected COCO polygon or RLE")
        result = _coco.decode(rle)
        return (np.any(result, axis=2) if result.ndim == 3 else result).astype(bool)
    if isinstance(segmentation, list):
        result = np.zeros((height, width), np.uint8)
        # Fallback polygon fill. Prefer pycocotools for scientific polygon boundaries.
        for polygon in segmentation:
            points = np.asarray(polygon, dtype=float).reshape(-1, 2)
            if len(points) >= 3:
                cv2.fillPoly(result, [np.round(points).astype(np.int32)], 1)
        return result.astype(bool)
    if not isinstance(segmentation, dict):
        raise TypeError("Expected COCO polygon or RLE")
    size = list(segmentation.get("size", [height, width]))
    if size != [height, width]:
        raise ValueError(f"COCO mask metadata {size} != image size {[height, width]}")
    counts = segmentation["counts"]
    if not isinstance(counts, list):
        counts = _uncompress_counts(counts)
    if any(c < 0 for c in counts) or sum(counts) != height*width:
        raise ValueError(f"Invalid COCO RLE total: {sum(counts)} vs {height*width}")
    values = np.repeat(np.arange(len(counts), dtype=np.uint8) % 2,
                       np.asarray(counts, dtype=np.intp))
    return values.reshape((height, width), order="F").astype(bool)
