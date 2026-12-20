#!/usr/bin/env python3
"""Run a reproducible, box-guided PackWISE validation benchmark.

Place beside first_packwise_run.py in scripts/ and run from the project root.
This is oracle-box-guided segmentation, not autonomous object detection.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import random
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from first_packwise_run import image_path_for, iou_and_dice, overlay, run_grabcut


def sync_if_cuda(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def resize_image(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    if new_w == w and new_h == h:
        return image, 1.0, 1.0
    output = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return output, new_w / w, new_h / h


def converted_box(ann: dict, sx: float, sy: float, w: int, h: int) -> np.ndarray:
    x, y, bw, bh = map(float, ann["bbox"])
    box = np.array([x*sx, y*sy, (x+bw)*sx, (y+bh)*sy], dtype=np.float32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, w-1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, h-1)
    return box


def preview(image, ground_truth, preds, metrics, destination: Path, image_id: int, ann_id: int):
    panels = [(image, "Original"),
              (overlay(image, ground_truth, (40, 220, 100)), "Reference")]
    for method, mask in preds.items():
        panels.append((overlay(image, mask, (60, 145, 255) if method == "SAM" else (235, 100, 40)),
                       f"{method} | IoU {metrics[method][0]:.3f}"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5*len(panels), 5))
    for ax, (panel, name) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / f"image_{image_id}_ann_{ann_id}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/packwise"))
    parser.add_argument("--split", choices=["val", "test", "train"], default="val")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-images", type=int, default=4, help="0 uses all images")
    parser.add_argument("--max-objects", type=int, default=2, help="Max objects per image; 0 uses all valid objects")
    parser.add_argument("--min-area", type=float, default=64.0, help="Minimum bbox pixel area AFTER resizing")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--previews", type=int, default=4, help="Max comparison images saved")
    parser.add_argument("--skip-sam", action="store_true", help="Validate just the classical baseline")
    parser.add_argument("--output", type=Path, default=Path("results/packwise_validation"))
    args = parser.parse_args()
    if args.max_side < 64 or args.max_images < 0 or args.max_objects < 0 or args.previews < 0 or args.min_area < 0:
        parser.error("Invalid max-side, count, or min-area")
    ann_file = args.data_root / f"{args.split}.json"
    if not ann_file.is_file():
        parser.error(f"Missing annotation JSON: {ann_file}")
    coco = COCO(str(ann_file))
    by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco.dataset.get("annotations", []):
        if not annotation.get("iscrowd", 0) and annotation.get("segmentation") is not None and annotation.get("bbox") is not None:
            by_image[int(annotation["image_id"])].append(annotation)
    image_ids = [int(i) for i in coco.getImgIds() if by_image.get(int(i))]
    random.Random(args.seed).shuffle(image_ids)
    if args.max_images:
        image_ids = image_ids[:args.max_images]
    print(f"Selected {len(image_ids)} {args.split} images, seed {args.seed}")

    predictor = None
    actual_device = "none"
    if not args.skip_sam:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        actual_device = args.device
        if actual_device == "auto":
            actual_device = "cuda" if torch.cuda.is_available() else "cpu"
        if actual_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but PyTorch CUDA is unavailable")
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"SAM checkpoint missing: {args.checkpoint}")
        model = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint)).to(actual_device)
        model.eval()
        predictor = SamPredictor(model)
        print(f"Loaded SAM ViT-B once on {actual_device}")

    rows = []
    examples_saved = 0
    skipped = 0
    for index, image_id in enumerate(image_ids, 1):
        info = coco.loadImgs([image_id])[0]
        try:
            path = image_path_for(info, args.data_root, args.split)
            with Image.open(path) as img:
                image_original = np.asarray(img.convert("RGB"))
            image, sx, sy = resize_image(image_original, args.max_side)
            h, w = image.shape[:2]
            del image_original
        except Exception as exc:
            print(f"SKIP image {image_id}: {exc}")
            skipped += 1
            continue

        valid = []
        for ann in by_image[image_id]:
            box = converted_box(ann, sx, sy, w, h)
            area = max(0.0, float(box[2]-box[0])) * max(0.0, float(box[3]-box[1]))
            if area >= args.min_area and box[2]-box[0] >= 3 and box[3]-box[1] >= 3:
                valid.append((ann, box, area))
        random.Random(args.seed + image_id).shuffle(valid)
        if args.max_objects:
            valid = valid[:args.max_objects]
        if not valid:
            print(f"SKIP image {image_id}: no boxes above minimum area")
            skipped += 1
            continue
        encode_ms = None
        if predictor is not None:
            import torch
            sync_if_cuda(actual_device)
            tic = time.perf_counter()
            with torch.inference_mode():
                predictor.set_image(image)
            sync_if_cuda(actual_device)
            encode_ms = 1000*(time.perf_counter()-tic)

        print(f"Image {index}/{len(image_ids)}: id={image_id} ({w}x{h}), objects={len(valid)}")
        for ann, box, area in valid:
            try:
                # Decode only one object's full-resolution mask at a time.
                ground_truth = coco.annToMask(ann).astype(np.uint8)
                if ground_truth.shape != tuple(info[k] for k in ["height", "width"]):
                    raise ValueError("Ground-truth size differs from COCO metadata")
                if ground_truth.shape != (h, w):
                    ground_truth = cv2.resize(ground_truth, (w, h), interpolation=cv2.INTER_NEAREST)
                gt = ground_truth.astype(bool)
                del ground_truth
                if not gt.any():
                    skipped += 1
                    continue
            except Exception as exc:
                print(f"  SKIP annotation {ann.get('id')}: mask decoding failed: {exc}")
                skipped += 1
                continue

            predictions = {}
            measurements = {}
            for method in (["GrabCut", "SAM"] if predictor is not None else ["GrabCut"]):
                try:
                    sync_if_cuda(actual_device)
                    tic = time.perf_counter()
                    if method == "GrabCut":
                        pred = run_grabcut(image, box)
                    else:
                        import torch
                        with torch.inference_mode():
                            masks, _, _ = predictor.predict(box=box, multimask_output=False)
                            pred = masks[0].astype(bool)
                    sync_if_cuda(actual_device)
                    time_ms = 1000 * (time.perf_counter() - tic)
                    iou, dice = iou_and_dice(pred, gt)
                    predictions[method] = pred
                    measurements[method] = (iou, dice)
                    category = coco.cats.get(ann["category_id"], {}).get("name", str(ann["category_id"]))
                    rows.append({
                        "split": args.split,
                        "image_id": image_id,
                        "annotation_id": ann["id"],
                        "category": category,
                        "method": method,
                        "iou": round(iou, 6),
                        "dice": round(dice, 6),
                        "segmentation_ms": round(time_ms, 3),
                        "sam_image_encode_ms": round(encode_ms, 3) if method == "SAM" else "",
                        "box_area_resized_px": round(area, 1),
                        "input_width": w,
                        "input_height": h,
                        "box_prompt": "reference_annotation_oracle",
                        "seed": args.seed,
                    })
                    print(f"  ann={ann['id']} {method}: IoU={iou:.3f} Dice={dice:.3f} {time_ms:.0f}ms")
                except Exception as exc:
                    print(f"  ERROR ann={ann.get('id')} {method}: {type(exc).__name__}: {exc}")
                    skipped += 1
            if examples_saved < args.previews and predictions:
                preview(image, gt, predictions, measurements, args.output / "previews", image_id, ann["id"])
                examples_saved += 1

    if not rows:
        raise SystemExit("No predictions completed. Inspect dataset paths and parameters.")
    args.output.mkdir(parents=True, exist_ok=True)
    output_csv = args.output / "results.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in sorted({r["method"] for r in rows}):
        matching = [r for r in rows if r["method"] == method]
        summary[method] = {
            "count": len(matching),
            "mean_iou": round(float(np.mean([r["iou"] for r in matching])), 5),
            "median_iou": round(float(np.median([r["iou"] for r in matching])), 5),
            "mean_dice": round(float(np.mean([r["dice"] for r in matching])), 5),
            "median_segmentation_ms": round(float(np.median([r["segmentation_ms"] for r in matching])), 1),
        }
    report = {"configuration": vars(args) | {"data_root": str(args.data_root), "checkpoint": str(args.checkpoint), "output": str(args.output)},
              "processed_images": len(image_ids), "skipped": skipped,
              "important_note": "Oracle/ground-truth boxes guide SAM and GrabCut. Not autonomous detection. SAM image encoding is timed separately.",
              "summary": summary}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    names = list(summary)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, [summary[n]["mean_iou"] for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean IoU")
    ax.set_title(f"PackWISE {args.split} | Reference box-guided segmentation")
    for idx, name in enumerate(names):
        ax.text(idx, summary[name]["mean_iou"]+0.02, f"{summary[name]['mean_iou']:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(args.output / "mean_iou.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved results: {output_csv}\nSummary: {args.output/'summary.json'}")
    for name, scores in summary.items():
        print(f"{name}: n={scores['count']}, mean IoU={scores['mean_iou']:.3f}, mean Dice={scores['mean_dice']:.3f}")
    print("NOTE: Both methods receive ground-truth bounding boxes; these results do not evaluate object detection.")
    print("NOTE: SAM per-box latency excludes image encoding, which is separately reported.")


if __name__ == "__main__":
    main()
