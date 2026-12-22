#!/usr/bin/env python3
"""SAM box-prompt robustness experiment for PackWISE COCO annotations.

Place this script next to first_packwise_run.py and batch_packwise_val.py in
recyclevision/scripts/ and run from the repository root.

No model training takes place. The oracle COCO bounding box is the baseline.
Box expansion/shrinking changes *each side* by p% of the original side length;
translation offsets x and y by p% of the box width/height, with deterministic
per-object direction. Each image is encoded once by SAM.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from first_packwise_run import image_path_for, iou_and_dice, overlay
from batch_packwise_val import resize_image, converted_box


def synchronize(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def make_perturbed_box(box: np.ndarray, mode: str, percent: int,
                       image_width: int, image_height: int,
                       annotation_id: int, seed: int) -> np.ndarray | None:
    """Return clipped valid XYXY box, or None if no valid box remains."""
    x0, y0, x1, y1 = map(float, box)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return None
    p = percent / 100.0
    if mode == "reference":
        out = np.array([x0, y0, x1, y1], dtype=np.float32)
    elif mode == "expand":
        out = np.array([x0-p*bw, y0-p*bh, x1+p*bw, y1+p*bh], dtype=np.float32)
    elif mode == "shrink":
        out = np.array([x0+p*bw, y0+p*bh, x1-p*bw, y1-p*bh], dtype=np.float32)
    elif mode == "shift":
        rng = random.Random(seed * 1000003 + int(annotation_id))
        sx = rng.choice((-1, 1))
        sy = rng.choice((-1, 1))
        out = np.array([x0+sx*p*bw, y0+sy*p*bh,
                        x1+sx*p*bw, y1+sy*p*bh], dtype=np.float32)
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    out[[0, 2]] = np.clip(out[[0, 2]], 0, image_width - 1)
    out[[1, 3]] = np.clip(out[[1, 3]], 0, image_height - 1)
    if out[2] - out[0] < 3 or out[3] - out[1] < 3:
        return None
    return out


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["mode"], row["percent"])].append(row)
    result = []
    for (mode, percent), group in sorted(grouped.items(), key=lambda kv: (kv[0][0] != "reference", kv[0][0], kv[0][1])):
        ious = np.array([r["iou"] for r in group], dtype=float)
        deltas = np.array([r["delta_iou_vs_reference"] for r in group], dtype=float)
        result.append({
            "mode": mode, "percent": percent, "n": len(group),
            "mean_iou": round(float(ious.mean()), 5),
            "median_iou": round(float(np.median(ious)), 5),
            "mean_delta_vs_reference": round(float(deltas.mean()), 5),
            "median_delta_vs_reference": round(float(np.median(deltas)), 5),
        })
    return result


def plot_robustness(summary: list[dict], destination: Path) -> None:
    baseline = next((r["mean_iou"] for r in summary if r["mode"] == "reference"), None)
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in ("expand", "shrink", "shift"):
        subset = sorted([r for r in summary if r["mode"] == mode], key=lambda r: r["percent"])
        if not subset:
            continue
        xs = ([0] if baseline is not None else []) + [r["percent"] for r in subset]
        ys = ([baseline] if baseline is not None else []) + [r["mean_iou"] for r in subset]
        ax.plot(xs, ys, marker="o", label=mode.capitalize())
    ax.set(xlabel="Bounding-box perturbation (% of original box size)",
           ylabel="Mean SAM mask IoU", title="SAM ViT-B | Oracle-box prompt robustness")
    ax.set_ylim(0, 1)
    ax.set_xticks([0] + sorted(set(r["percent"] for r in summary if r["percent"] != 0)))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_preview(image: np.ndarray, gt: np.ndarray, reference: np.ndarray,
                 perturbation: np.ndarray, ref_iou: float, pert_iou: float,
                 original_box: np.ndarray, perturbed_box: np.ndarray,
                 destination: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(image)
    for box, color in ((original_box, "lime"), (perturbed_box, "red")):
        x0, y0, x1, y1 = box
        axes[0].add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0,
                                         fill=False, edgecolor=color, linewidth=1.8))
    axes[0].set_title("Input + reference/perturbed boxes")
    for ax, mask, label, color in (
        (axes[1], gt, "Ground truth", (40, 220, 100)),
        (axes[2], reference, f"Reference box | IoU {ref_iou:.3f}", (60, 145, 255)),
        (axes[3], perturbation, f"Perturbed box | IoU {pert_iou:.3f}", (235, 100, 40)),
    ):
        ax.imshow(overlay(image, mask, color))
        ax.set_title(label)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/packwise"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--max-images", type=int, default=20, help="0 = all selected images")
    parser.add_argument("--max-objects", type=int, default=3, help="0 = all valid annotated objects")
    parser.add_argument("--min-area", type=float, default=64.0)
    parser.add_argument("--percentages", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--previews", type=int, default=4, help="Maximum shifted-box preview figures")
    parser.add_argument("--output", type=Path, default=Path("results/packwise_robustness_20"))
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing SAM weights: {args.checkpoint}")
    if args.max_side < 64 or args.max_images < 0 or args.max_objects < 0 or args.min_area < 0 or args.previews < 0:
        parser.error("Invalid sizes/counts")
    if not args.percentages or any(p <= 0 or p >= 50 for p in args.percentages):
        parser.error("--percentages must be between 1 and 49")
    percentages = sorted(set(args.percentages))
    ann_path = args.data_root / f"{args.split}.json"
    if not ann_path.is_file():
        parser.error(f"Missing COCO file: {ann_path}")

    import torch
    from segment_anything import sam_model_registry, SamPredictor
    actual_device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if actual_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA unavailable; use --device cpu or install CUDA-enabled PyTorch")
    model = sam_model_registry["vit_b"](checkpoint=str(args.checkpoint)).to(actual_device)
    model.eval()
    predictor = SamPredictor(model)

    coco = COCO(str(ann_path))
    by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.dataset["annotations"]:
        if not ann.get("iscrowd", 0) and ann.get("segmentation") is not None and ann.get("bbox") is not None:
            by_image[int(ann["image_id"])].append(ann)
    image_ids = [int(i) for i in coco.getImgIds() if by_image.get(int(i))]
    random.Random(args.seed).shuffle(image_ids)
    if args.max_images:
        image_ids = image_ids[:args.max_images]
    args.output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    previews_saved = 0
    image_encode_times = []
    processed_images = 0
    skipped_images = []
    for index, image_id in enumerate(image_ids, 1):
        info = coco.loadImgs([image_id])[0]
        try:
            path = image_path_for(info, args.data_root, args.split)
            with Image.open(path) as img:
                original = np.asarray(img.convert("RGB"))
            image, sx, sy = resize_image(original, args.max_side)
            del original
            h, w = image.shape[:2]
            valid = []
            for ann in by_image[image_id]:
                box = converted_box(ann, sx, sy, w, h)
                box_area = float(max(0., box[2]-box[0]) * max(0., box[3]-box[1]))
                if box_area >= args.min_area and box[2]-box[0] >= 3 and box[3]-box[1] >= 3:
                    valid.append((ann, box, box_area))
            random.Random(args.seed + image_id).shuffle(valid)
            if args.max_objects:
                valid = valid[:args.max_objects]
            if not valid:
                skipped_images.append((image_id, "No eligible object boxes"))
                continue
            synchronize(actual_device)
            start = time.perf_counter()
            with torch.inference_mode():
                predictor.set_image(image)
            synchronize(actual_device)
            encode_ms = (time.perf_counter() - start) * 1000
            image_encode_times.append(encode_ms)
            processed_images += 1
            print(f"Image {index}/{len(image_ids)} id={image_id}; {len(valid)} objects; encoder={encode_ms:.1f}ms")
            for ann, original_box, area in valid:
                try:
                    gt = coco.annToMask(ann).astype(np.uint8)
                    if gt.shape != (info["height"], info["width"]):
                        raise ValueError("COCO mask and image metadata dimensions disagree")
                    if gt.shape != (h, w):
                        gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
                    gt = gt.astype(bool)
                    if not gt.any():
                        continue
                except Exception as exc:
                    print(f"  SKIP ann {ann.get('id')}: {exc}")
                    continue
                category = coco.cats.get(ann["category_id"], {}).get("name", str(ann["category_id"]))
                modes = [("reference", 0)] + [(mode, p) for mode in ("expand", "shrink", "shift") for p in percentages]
                reference_iou = None
                reference_mask = None
                for mode, percent in modes:
                    box = make_perturbed_box(original_box, mode, percent, w, h, ann["id"], args.seed)
                    if box is None:
                        continue
                    try:
                        synchronize(actual_device)
                        t0 = time.perf_counter()
                        with torch.inference_mode():
                            masks, _, _ = predictor.predict(box=box, multimask_output=False)
                        synchronize(actual_device)
                        decode_ms = 1000 * (time.perf_counter() - t0)
                        pred = masks[0].astype(bool)
                        iou, dice = iou_and_dice(pred, gt)
                    except Exception as exc:
                        print(f"  ERROR ann={ann['id']} {mode} {percent}%: {exc}")
                        continue
                    if mode == "reference":
                        reference_iou = iou
                        reference_mask = pred
                    if reference_iou is None:
                        raise RuntimeError("Expected reference prediction before perturbations")
                    rows.append({
                        "split": args.split,
                        "image_id": image_id, "annotation_id": ann["id"], "category": category,
                        "mode": mode, "percent": percent,
                        "iou": round(iou, 6), "dice": round(dice, 6),
                        "reference_iou": round(reference_iou, 6),
                        "delta_iou_vs_reference": round(iou - reference_iou, 6),
                        "box_area_resized_px": round(area, 1),
                        "sam_decode_ms": round(decode_ms, 3),
                        "sam_image_encode_ms": round(encode_ms, 3),
                        "input_width": w, "input_height": h,
                    })
                    if (mode == "shift" and percent == max(percentages)
                            and previews_saved < args.previews and reference_mask is not None):
                        save_preview(image, gt, reference_mask, pred, reference_iou, iou,
                                     original_box, box,
                                     args.output / "previews" / f"image_{image_id}_ann_{ann['id']}.png")
                        previews_saved += 1
        except Exception as exc:
            skipped_images.append((image_id, f"Image-level failure: {exc}"))
            print(f"SKIP image {image_id}: {exc}")

    if not rows:
        raise RuntimeError("No predictions completed; review dataset, model checkpoint and logs")
    keys = list(rows[0].keys())
    with (args.output / "robustness_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    with (args.output / "robustness_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    plot_robustness(summary, args.output / "robustness_curve.png")
    meta = {
        "note": "Zero-shot SAM ViT-B; identical object selection to batch_packwise_val.py when CLI settings match; ground-truth boxes guide object selection, not autonomous detection.",
        "perturbation_definition": "expand/shrink each side by p% of original box width/height; shift both axes p% with reproducible per-annotation signs; boxes clipped to image bounds",
        "config": {"split": args.split, "max_images": args.max_images, "max_objects": args.max_objects,
                   "min_area": args.min_area, "max_side": args.max_side, "seed": args.seed,
                   "percentages": percentages, "device": actual_device, "model": "sam_vit_b"},
        "processed_images": processed_images,
        "eligible_reference_objects": sum(r["mode"] == "reference" for r in rows),
        "total_inferences": len(rows),
        "median_sam_encode_ms_per_image": round(float(np.median(image_encode_times)), 2) if image_encode_times else None,
        "skipped_images": skipped_images,
        "summary": summary,
    }
    (args.output / "robustness_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {len(rows)} predictions from {meta['eligible_reference_objects']} paired objects")
    for stat in summary:
        print(f"{stat['mode']:10s} {stat['percent']:2d}% n={stat['n']:3d} mean IoU={stat['mean_iou']:.3f} change={stat['mean_delta_vs_reference']:+.3f}")
    print(f"Files: {args.output}/robustness_results.csv, robustness_summary.json, robustness_curve.png, previews/")


if __name__ == "__main__":
    main()
