"""Optional unprompted discovery benchmark with one-to-one IoU-based instance matching."""
from __future__ import annotations
import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
import pandas as pd
import time
from recyclevision.data.coco_loader import CocoDataset
from recyclevision.evaluation.matching import match_instances
from recyclevision.geometry import resize_image, resize_mask
from recyclevision.segmentation.sam_engine import AutoOtsuSegmenter, SamAutoSegmenter

LOG = logging.getLogger("recyclevision.automatic")


def run_auto(annotations: str, images: str | None, checkpoint: str | None,
             output: str, methods: list[str], max_side=768, limit_images=10,
             min_area=100, threshold=0.5, points_per_side=16) -> pd.DataFrame:
    data = CocoDataset(annotations, images)
    engines = {}
    if "auto_otsu" in methods:
        engines["auto_otsu"] = AutoOtsuSegmenter(min_area=min_area)
    if "sam_auto" in methods:
        if not checkpoint:
            raise ValueError("SAM automatic mode requires --checkpoint")
        engines["sam_auto"] = SamAutoSegmenter(checkpoint, points_per_side=points_per_side)
    if not engines:
        raise ValueError("Select auto_otsu and/or sam_auto")
    rows = []
    ids = data.image_ids()
    for image_id in (ids[:limit_images] if limit_images else ids):
        try:
            original = data.load_image(image_id)
            image, _, _ = resize_image(original, max_side)
            gt = [resize_mask(t.mask, image.shape[:2]) for t in data.iter_targets(image_id, min_area=min_area)]
            for name, engine in engines.items():
                tic = time.perf_counter()
                try:
                    predictions = engine.generate(image)
                    elapsed = (time.perf_counter()-tic)*1000
                    result = match_instances(predictions, gt, threshold)
                    rows.append({"image_id": image_id, "method": name, **asdict(result),
                                 "pred_count": len(predictions), "gt_count": len(gt),
                                 "total_inference_ms": round(elapsed, 2), "status": "ok", "error": ""})
                except Exception as exc:
                    LOG.exception("Auto inference error image=%s method=%s", image_id, name)
                    rows.append({"image_id": image_id, "method": name, "status": "error", "error": str(exc)})
        except Exception as exc:
            LOG.exception("Dataset error image=%s", image_id)
            rows.append({"image_id": image_id, "method": "image_load", "status": "error", "error": str(exc)})
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(dest / "automatic_metrics.csv", index=False)
    (dest / "methodology.json").write_text(json.dumps({
        "task": "class-agnostic automatic mask discovery", "iou_threshold": threshold,
        "min_gt_area_px": min_area, "max_side": max_side, "points_per_side": points_per_side,
        "note": "A class-agnostic candidate mask matching exercise, NOT material classification; no reference boxes given. Matching maximizes thresholded IoU, one-to-one."
    }, indent=2), encoding="utf-8")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True)
    p.add_argument("--images")
    p.add_argument("--checkpoint")
    p.add_argument("--output", default="results/automatic")
    p.add_argument("--methods", nargs="+", choices=["sam_auto", "auto_otsu"], default=["auto_otsu"])
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--limit-images", type=int, default=10)
    p.add_argument("--min-area", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--points-per-side", type=int, default=16)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    df = run_auto(a.annotations, a.images, a.checkpoint, a.output, a.methods, a.max_side,
                  a.limit_images, a.min_area, a.threshold, a.points_per_side)
    print(f"Saved {len(df)} automatic discovery rows to {a.output}")


if __name__ == "__main__":
    main()
