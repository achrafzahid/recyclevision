#!/usr/bin/env python3
"""Rerun and visualize the worst SAM bounding-box perturbation cases from PackWISE.

Copy into recyclevision/scripts/ next to first_packwise_run.py,
batch_packwise_val.py, and robustness_packwise.py.

Example:
python scripts/inspect_robustness_failures.py \
    --data-root data/packwise \
    --results results/packwise_robustness_full/robustness_results.csv \
    --checkpoint checkpoints/sam_vit_b_01ec64.pth \
    --mode shrink --percent 20 --top 6 --device cuda \
    --output results/packwise_failure_gallery/shrink20

The selected cases are ranked by largest (most negative) IoU change relative to
reference-box SAM for the same object. Each selected image is reprocessed using
exactly the same seed, perturbation function and preprocessing as the original
robustness benchmark. No model training is performed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from first_packwise_run import image_path_for, iou_and_dice
from batch_packwise_val import resize_image, converted_box
from robustness_packwise import make_perturbed_box, save_preview


def choose_cases(results_csv: Path, mode: str, percent: int, top: int) -> list[dict]:
    if not results_csv.is_file():
        raise FileNotFoundError(f"Missing robustness results: {results_csv}")
    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["mode"] == mode and int(r["percent"]) == percent]
    if not rows:
        raise ValueError(f"No rows for mode={mode!r}, percent={percent}")
    rows.sort(key=lambda r: float(r["delta_iou_vs_reference"]))
    return rows[:top]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path("data/packwise"))
    p.add_argument("--results", type=Path, default=Path("results/packwise_robustness_full/robustness_results.csv"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--mode", choices=("expand", "shrink", "shift"), default="shrink")
    p.add_argument("--percent", type=int, choices=(5, 10, 20), default=20)
    p.add_argument("--top", type=int, default=6)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("results/packwise_failure_gallery"))
    a = p.parse_args()
    if a.top < 1 or a.max_side < 64:
        p.error("--top must be positive and --max-side must be >= 64")
    if not a.checkpoint.is_file():
        p.error(f"Missing checkpoint: {a.checkpoint}")
    cases = choose_cases(a.results, a.mode, a.percent, a.top)
    split_set = {r["split"] for r in cases}
    if len(split_set) != 1:
        p.error(f"Results span multiple splits: {split_set}")
    split = next(iter(split_set))
    ann_file = a.data_root / f"{split}.json"
    if not ann_file.is_file():
        p.error(f"Missing annotations: {ann_file}")

    import torch
    from segment_anything import sam_model_registry, SamPredictor
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable: install a CUDA-enabled PyTorch build or select --device cpu")
    model = sam_model_registry["vit_b"](checkpoint=str(a.checkpoint)).to(device)
    model.eval()
    predictor = SamPredictor(model)
    coco = COCO(str(ann_file))
    anns = {int(an["id"]): an for an in coco.dataset["annotations"]}
    a.output.mkdir(parents=True, exist_ok=True)
    report = []
    last_image_id = None
    image = None
    sx = sy = 1.0
    for i, r in enumerate(cases, start=1):
        image_id = int(r["image_id"])
        ann_id = int(r["annotation_id"])
        ann = anns.get(ann_id)
        if ann is None or int(ann["image_id"]) != image_id:
            warnings.warn(f"No matching annotation for image {image_id}, ann {ann_id}; skipping")
            continue
        info = coco.imgs[image_id]
        if last_image_id != image_id:
            path = image_path_for(info, a.data_root, split)
            with Image.open(path) as im:
                image, sx, sy = resize_image(np.asarray(im.convert("RGB")), a.max_side)
            with torch.inference_mode():
                predictor.set_image(image)
            last_image_id = image_id
        assert image is not None
        h, w = image.shape[:2]
        reference_box = converted_box(ann, sx, sy, w, h)
        perturbed_box = make_perturbed_box(reference_box, a.mode, a.percent,
                                           w, h, ann_id, a.seed)
        if perturbed_box is None:
            warnings.warn(f"Invalid perturbation for image {image_id}, ann {ann_id}")
            continue
        gt = coco.annToMask(ann).astype(np.uint8)
        if gt.shape != (h, w):
            gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        gt = gt.astype(bool)
        with torch.inference_mode():
            ref_masks, _, _ = predictor.predict(box=reference_box, multimask_output=False)
            altered_masks, _, _ = predictor.predict(box=perturbed_box, multimask_output=False)
        reference_mask = ref_masks[0].astype(bool)
        altered_mask = altered_masks[0].astype(bool)
        reference_iou, _ = iou_and_dice(reference_mask, gt)
        altered_iou, _ = iou_and_dice(altered_mask, gt)
        outfile = a.output / f"{i:02d}_{a.mode}{a.percent}_image_{image_id}_ann_{ann_id}.png"
        save_preview(image, gt, reference_mask, altered_mask, reference_iou,
                     altered_iou, reference_box, perturbed_box, outfile)
        stored_reference = float(r["reference_iou"])
        stored_altered = float(r["iou"])
        if abs(stored_reference - reference_iou) > 0.015 or abs(stored_altered - altered_iou) > 0.015:
            warnings.warn(f"Recomputed IoU differs from saved result for annotation {ann_id}. "
                          f"Check --seed, --max-side, model checkpoint and dataset version.")
        report.append({
            "image_id": image_id, "annotation_id": ann_id, "category": r["category"],
            "mode": a.mode, "percent": a.percent,
            "stored_reference_iou": stored_reference,
            "stored_perturbed_iou": stored_altered,
            "recomputed_reference_iou": round(reference_iou, 6),
            "recomputed_perturbed_iou": round(altered_iou, 6),
            "figure": outfile.name,
        })
        print(f"[{i}/{len(cases)}] image {image_id}, ann {ann_id}: "
              f"reference={reference_iou:.3f}, {a.mode}{a.percent}={altered_iou:.3f} -> {outfile}")
    if report:
        with (a.output / "inspected_cases.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0].keys()))
            writer.writeheader()
            writer.writerows(report)
    else:
        raise RuntimeError("No cases could be rendered")


if __name__ == "__main__":
    main()
