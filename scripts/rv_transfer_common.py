"""Shared COCO utilities for RecycleVision supervised extension.

Run scripts from the RecycleVision root; install pycocotools, torch, etc.
Keep a single source of truth for image paths, object selection and metrics.
"""
from __future__ import annotations
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def image_path(root: Path, split: str, info: dict) -> Path:
    p = Path(info['file_name'])
    candidates = [root / split / p, root / p, root / split / p.name, root / p.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image {p} unavailable; attempted {candidates}")


def read_image(path: Path, max_side: int = 1024):
    with Image.open(path) as f:
        original = np.asarray(f.convert('RGB'))
    h, w = original.shape[:2]
    scale = min(1., max_side / max(h, w))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(original, (nw, nh), interpolation=cv2.INTER_AREA) if (nw, nh) != (w, h) else original
    return resized, nw / w, nh / h


def box_xyxy(ann: dict, sx: float, sy: float, w: int, h: int) -> np.ndarray:
    x, y, bw, bh = map(float, ann['bbox'])
    box = np.array([x*sx, y*sy, (x+bw)*sx, (y+bh)*sy], np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, w-1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, h-1)
    return box


def load_reference_ids(path: Path | None) -> set[tuple[int, int]] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        if not {'image_id', 'annotation_id'}.issubset(reader.fieldnames or ()):
            raise ValueError('reference CSV requires image_id and annotation_id columns')
        return {(int(r['image_id']), int(r['annotation_id'])) for r in reader}


def selected_ids(coco, seed=42, max_images=0, reference_ids=None):
    groups = defaultdict(list)
    for ann in coco.dataset.get('annotations', []):
        if ann.get('segmentation') is not None and ann.get('bbox') is not None and not ann.get('iscrowd'):
            if reference_ids is None or (int(ann['image_id']), int(ann['id'])) in reference_ids:
                groups[int(ann['image_id'])].append(ann)
    ids = [int(i) for i in coco.getImgIds() if groups.get(int(i))]
    random.Random(seed).shuffle(ids)
    if max_images:
        ids = ids[:max_images]
    return ids, groups


def selected_objects(coco, anns, image, sx, sy, min_area=64., max_objects=3, seed=42, image_id=0, reference_ids=None):
    h, w = image.shape[:2]
    valid = []
    for ann in anns:
        box = box_xyxy(ann, sx, sy, w, h)
        area = max(0., float(box[2]-box[0])) * max(0., float(box[3]-box[1]))
        if area >= min_area and (box[2]-box[0]) >= 3 and (box[3]-box[1]) >= 3:
            valid.append((ann, box))
    random.Random(seed + image_id).shuffle(valid)
    if max_objects and reference_ids is None:
        valid = valid[:max_objects]
    return valid


def decode_mask(coco, ann, image):
    h, w = image.shape[:2]
    gt = coco.annToMask(ann).astype(np.uint8)
    if gt.shape != (h, w):
        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
    return gt.astype(bool)


def iou_dice(pred, gt):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f'Mask shapes differ: {p.shape}, {g.shape}')
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    den = p.sum() + g.sum()
    return float(inter/union) if union else 1., float(2*inter/den) if den else 1.


def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def dump_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('No results to save')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
