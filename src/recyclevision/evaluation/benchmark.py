"""Reproducible oracle-box benchmark: same box prompt for SAM and classical baselines.

This is *guided segmentation*, not autonomous detection or material classification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import platform
import random
import time
import cv2
import numpy as np
import pandas as pd
from recyclevision import __version__
from recyclevision.data.coco_loader import CocoDataset
from recyclevision.geometry import clip_box, perturb_box, resize_image, resize_mask, scale_box
from recyclevision.evaluation.metrics import evaluate_mask
from recyclevision.segmentation.classical import BoxOtsuSegmenter, GrabCutSegmenter
from recyclevision.visualization import save_comparison

LOG = logging.getLogger("recyclevision.benchmark")


@dataclass(frozen=True)
class BenchmarkConfig:
    annotations: str
    images: str | None = None
    output: str = "results/guided"
    methods: tuple[str, ...] = ("grabcut", "box_otsu")
    checkpoint: str | None = None
    model_type: str = "vit_b"
    device: str = "auto"
    max_side: int = 1024
    limit_images: int = 0
    max_objects_per_image: int = 0
    min_area: int = 0
    seed: int = 42
    box_jitter: float = 0.0
    jitter_mode: str = "expand"
    save_previews: int = 8


def build_methods(cfg: BenchmarkConfig):
    engines = {}
    for name in cfg.methods:
        if name == "grabcut":
            engines[name] = GrabCutSegmenter()
        elif name == "box_otsu":
            engines[name] = BoxOtsuSegmenter()
        elif name == "sam":
            if not cfg.checkpoint:
                raise ValueError("--checkpoint is required for --methods sam")
            from recyclevision.segmentation.sam_engine import SamBoxSegmenter
            engines[name] = SamBoxSegmenter(cfg.checkpoint, cfg.model_type, cfg.device)
        else:
            raise ValueError(f"Unknown method '{name}'; choose sam grabcut box_otsu")
    return engines


def _stable_rng(seed: int, image_id: int, annotation_id: int) -> random.Random:
    blob = f"{seed}-{image_id}-{annotation_id}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(blob).digest()[:8], "big"))


def run_benchmark(cfg: BenchmarkConfig, engines_override: dict | None = None) -> pd.DataFrame:
    if not cfg.methods:
        raise ValueError("At least one method is required")
    dest = Path(cfg.output)
    dest.mkdir(parents=True, exist_ok=True)
    dataset = CocoDataset(cfg.annotations, cfg.images)
    engines = engines_override if engines_override is not None else build_methods(cfg)
    ids = dataset.image_ids()
    if cfg.limit_images > 0:
        ids = ids[:cfg.limit_images]
    all_rows = []
    image_timings = []
    previews = 0
    for index, image_id in enumerate(ids, 1):
        try:
            original = dataset.load_image(image_id)
            image, sx, sy = resize_image(original, cfg.max_side)
            h, w = image.shape[:2]
            target_annotations = [a for a in dataset.by_image.get(image_id, [])
                                  if not a.get("iscrowd", 0) and float(a.get("area", 0)) >= cfg.min_area]
            if cfg.max_objects_per_image > 0:
                target_annotations = target_annotations[:cfg.max_objects_per_image]
            # Decode one 4096x4096 mask at a time; avoid preloading many 16 MB masks.
            LOG.info("Image %s/%s id=%s shape=%s candidate objects=%s", index, len(ids), image_id,
                     (h, w), len(target_annotations))
            # Encode image just once. This time must not be added to every prompt's latency.
            encode_ms = 0.0
            if "sam" in engines and target_annotations:
                encode_ms = engines["sam"].prepare_image(image)
            image_timings.append({"image_id": image_id, "sam_encode_ms": round(encode_ms, 3)})
            for ann in target_annotations:
                target = dataset.get_target(image_id, int(ann["id"]))
                gt = resize_mask(target.mask, (h, w))
                unperturbed = clip_box(scale_box(target.box, sx, sy), w, h)
                prompt_box = perturb_box(
                    unperturbed, cfg.box_jitter, cfg.jitter_mode, w, h,
                    rng=_stable_rng(cfg.seed, image_id, target.annotation_id),
                )
                masks, scores = {}, {}
                for method, engine in engines.items():
                    tic = time.perf_counter()
                    base = {
                        "image_id": image_id, "annotation_id": target.annotation_id,
                        "category_id": target.category_id, "category": target.category_name,
                        "method": method, "source_width": original.shape[1],
                        "source_height": original.shape[0], "eval_width": w, "eval_height": h,
                        "box_jitter": cfg.box_jitter, "jitter_mode": cfg.jitter_mode,
                        "prompt_mode": "oracle_box", "gt_area_px": int(gt.sum()),
                    }
                    try:
                        prediction = engine.segment(image, prompt_box)
                        elapsed = (time.perf_counter() - tic) * 1000
                        metrics = evaluate_mask(prediction, gt)
                        row = {**base, **metrics, "predict_ms": round(elapsed, 3), "status": "ok", "error": ""}
                        masks[method], scores[method] = prediction, metrics["iou"]
                    except Exception as exc:
                        LOG.exception("Segmentation failed image=%s ann=%s method=%s", image_id, target.annotation_id, method)
                        row = {**base, "iou": np.nan, "dice": np.nan, "pred_area_px": np.nan,
                               "predict_ms": round((time.perf_counter()-tic)*1000, 3),
                               "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                    all_rows.append(row)
                if previews < cfg.save_previews and masks:
                    save_comparison(image, gt, masks, scores, prompt_box,
                                    dest / "previews" / f"image_{image_id}_ann_{target.annotation_id}.png")
                    previews += 1
        except Exception as exc:
            LOG.exception("Could not process image id=%s: %s", image_id, exc)
            all_rows.append({"image_id": image_id, "annotation_id": -1,
                             "method": "image_load", "status": "error", "error": str(exc)[:300]})
    df = pd.DataFrame(all_rows)
    df.to_csv(dest / "metrics.csv", index=False)
    successful = df[df["status"] == "ok"] if len(df) else pd.DataFrame()
    by_method = []
    if len(successful):
        for name, group in successful.groupby("method"):
            by_method.append({"method": name, "n": len(group),
                              "mean_iou": float(group["iou"].mean()),
                              "median_iou": float(group["iou"].median()),
                              "mean_dice": float(group["dice"].mean()),
                              "mean_predict_ms": float(group["predict_ms"].mean())})
    summary = {
        "experiment": "oracle_box_guided_segmentation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recyclevision_version": __version__,
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "annotation_sha256": hashlib.sha256(Path(cfg.annotations).read_bytes()).hexdigest(),
        "config": asdict(cfg), "successful_predictions": len(successful),
        "failed_rows": int((df["status"] == "error").sum()) if len(df) else 0,
        "methods": by_method,
        "methodology": "Annotated reference boxes guide ALL methods; no model is retrained. SAM image encoding counted once per image, predict_ms per prompted mask.",
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(image_timings).to_csv(dest / "image_timings.csv", index=False)
    LOG.info("Saved %s rows and %s previews to %s", len(df), previews, dest)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="Path to COCO annotation JSON")
    parser.add_argument("--images", help="Root folder containing dataset images (searched recursively)")
    parser.add_argument("--output", default="results/guided")
    parser.add_argument("--methods", nargs="+", default=["grabcut", "box_otsu"],
                        choices=["sam", "grabcut", "box_otsu"])
    parser.add_argument("--checkpoint", help="Path to official SAM .pth checkpoint")
    parser.add_argument("--model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-side", type=int, default=1024, help="Downscale image; 0 retains original")
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--max-objects-per-image", type=int, default=0)
    parser.add_argument("--min-area", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--box-jitter", type=float, default=0.0)
    parser.add_argument("--jitter-mode", choices=["expand", "shift", "shrink"], default="expand")
    parser.add_argument("--save-previews", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = BenchmarkConfig(
        annotations=args.annotations, images=args.images, output=args.output,
        methods=tuple(args.methods), checkpoint=args.checkpoint, model_type=args.model_type,
        device=args.device, max_side=args.max_side, limit_images=args.limit_images,
        max_objects_per_image=args.max_objects_per_image, min_area=args.min_area,
        seed=args.seed, box_jitter=args.box_jitter, jitter_mode=args.jitter_mode,
        save_previews=args.save_previews,
    )
    df = run_benchmark(cfg)
    if len(df):
        print(f"Finished: {(df['status']=='ok').sum()} successful / {len(df)} rows. Results: {args.output}")
    else:
        print("No annotated images processed. Check paths and split.")


if __name__ == "__main__":
    main()
