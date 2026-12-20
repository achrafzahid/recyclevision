#!/usr/bin/env python3
"""One-image PackWISE smoke test: COCO ground truth vs GrabCut vs SAM ViT-B.

Run from the RecycleVision repository root with:
python scripts/first_packwise_run.py --data-root data/packwise --split val \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools.coco import COCO


def image_path_for(info: dict, root: Path, split: str) -> Path:
    name = Path(info["file_name"])
    candidates = [
        root / split / name,
        root / name,
        root.parent / name,
        root / split / name.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate image {info['file_name']!r}. Checked: "
        + ", ".join(str(p) for p in candidates)
    )


def get_example(coco: COCO, root: Path, split: str, max_side: int):
    # The largest annotated item gives an informative first test even if some
    # 4096px images contain objects too small to survive downsampling.
    all_annotations = sorted(
        (a for a in coco.dataset.get("annotations", [])
         if a.get("segmentation") is not None and a.get("bbox") is not None
         and not a.get("iscrowd", 0)),
        key=lambda a: float(a.get("area", a["bbox"][2] * a["bbox"][3])),
        reverse=True,
    )
    if not all_annotations:
        raise RuntimeError("No segmentation annotations found in this split")
    ann = None
    for candidate in all_annotations:
        info = coco.imgs.get(candidate["image_id"])
        if info is None:
            continue
        try:
            path = image_path_for(info, root, split)
        except FileNotFoundError:
            continue
        ann = candidate
        break
    if ann is None:
        raise FileNotFoundError("Found annotations but could not locate their image files")

    with Image.open(path) as im:
        image = np.asarray(im.convert("RGB"))
    gt = coco.annToMask(ann).astype(np.uint8)
    h, w = image.shape[:2]
    if gt.shape != (h, w):
        raise ValueError(f"Ground truth shape {gt.shape} != image shape {(h, w)}")

    ratio = min(1.0, max_side / max(h, w))
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    x, y, bw, bh = map(float, ann["bbox"])  # COCO xywh at ORIGINAL resolution
    sx, sy = new_w / w, new_h / h
    box = np.array([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy], dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, new_w - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, new_h - 1)
    print(f"Image: {path} | source {w}x{h} -> inference {new_w}x{new_h}")
    print(f"Image ID: {ann['image_id']}  |  Annotation ID: {ann['id']}  |  COCO box: {ann['bbox']}")
    return image, gt.astype(bool), box, ann


def iou_and_dice(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), ref.astype(bool)
    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return float(intersection / union) if union else 1.0, (
        float(2 * intersection / (p.sum() + g.sum())) if p.sum() + g.sum() else 1.0
    )


def run_grabcut(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box.astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w - 1, x1), min(h - 1, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        raise ValueError(f"Target box too small for GrabCut after resizing: {box.tolist()}")
    mask = np.zeros((h, w), dtype=np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image.copy(), mask, (x0, y0, x1-x0, y1-y0), bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD])


def run_sam(image: np.ndarray, box: np.ndarray, checkpoint: Path, device: str) -> np.ndarray:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing SAM checkpoint: {checkpoint}")
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).to(device)
    model.eval()
    predictor = SamPredictor(model)
    with torch.inference_mode():
        predictor.set_image(image)
        masks, _, _ = predictor.predict(box=box, multimask_output=False)
    return masks[0].astype(bool)


def overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]):
    canvas = image.copy()
    canvas[mask] = (0.55 * image[mask] + 0.45 * np.array(color)).astype(np.uint8)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/packwise"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-side", type=int, default=1024, help="Working image size, to control RAM usage")
    parser.add_argument("--output", type=Path, default=Path("results/packwise_first"))
    parser.add_argument("--skip-sam", action="store_true", help="Check dataset + GrabCut without a model checkpoint")
    args = parser.parse_args()
    if args.max_side < 64:
        parser.error("--max-side must be >= 64")
    ann_file = args.data_root / f"{args.split}.json"
    if not ann_file.is_file():
        parser.error(f"Missing annotation JSON: {ann_file}")
    coco = COCO(str(ann_file))
    image, gt, box, ann = get_example(coco, args.data_root, args.split, args.max_side)
    args.output.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    gc_mask = run_grabcut(image, box)
    gc_time = time.perf_counter() - start
    gc_iou, gc_dice = iou_and_dice(gc_mask, gt)
    print(f"GrabCut: IoU={gc_iou:.4f}, Dice={gc_dice:.4f}, elapsed={gc_time:.3f}s")
    Image.fromarray((gc_mask.astype(np.uint8) * 255)).save(args.output / "grabcut_mask.png")

    sam_mask = None
    if not args.skip_sam:
        start = time.perf_counter()
        sam_mask = run_sam(image, box, args.checkpoint, args.device)
        sam_time = time.perf_counter() - start
        sam_iou, sam_dice = iou_and_dice(sam_mask, gt)
        print(f"SAM ViT-B: IoU={sam_iou:.4f}, Dice={sam_dice:.4f}, elapsed={sam_time:.3f}s")
        Image.fromarray((sam_mask.astype(np.uint8) * 255)).save(args.output / "sam_mask.png")

    Image.fromarray(gt.astype(np.uint8) * 255).save(args.output / "ground_truth_mask.png")
    panels = [
        (image, "Original PackWISE image"),
        (overlay(image, gt, (40, 220, 100)), "Reference COCO mask"),
        (overlay(image, gc_mask, (235, 100, 40)), f"GrabCut — IoU {gc_iou:.3f}"),
    ]
    if sam_mask is not None:
        panels.append((overlay(image, sam_mask, (60, 145, 255)), f"SAM ViT-B — IoU {sam_iou:.3f}"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    for ax, (panel, title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    output_file = args.output / "comparison.png"
    fig.savefig(output_file, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison: {output_file}")
    print("NOTE: This is reference-box-guided segmentation, not automatic object discovery.")
    print("NOTE: Times are single-run startup-inclusive timings, not a comparable throughput benchmark.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
