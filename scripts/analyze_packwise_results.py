#!/usr/bin/env python3
"""Analyze paired SAM/GrabCut COCO box-guided benchmark results.

Example:
    python scripts/analyze_packwise_results.py \
      --input results/packwise_validation_full/results.csv \
      --output results/packwise_validation_full/analysis

Requires numpy and matplotlib (already installed with RecycleVision).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def paired_rows(rows: list[dict]) -> tuple[list[dict], dict[str, int]]:
    groups: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        method = row.get("method", "")
        counts[method] += 1
        if method not in ("SAM", "GrabCut"):
            continue
        key = (row.get("split", ""), row["image_id"], row["annotation_id"])
        if method in groups[key]:
            raise ValueError(f"Duplicate {method} prediction for {key}")
        groups[key][method] = row

    output = []
    for key, group in groups.items():
        if not {"SAM", "GrabCut"}.issubset(group):
            continue
        sam, gc = group["SAM"], group["GrabCut"]
        try:
            v_sam, v_gc = float(sam["iou"]), float(gc["iou"])
            area = float(sam["box_area_resized_px"])
        except (ValueError, KeyError) as e:
            raise ValueError(f"Invalid benchmark row {key}: {e}") from e
        output.append({
            "split": key[0], "image_id": key[1], "annotation_id": key[2],
            "category": sam.get("category", "unknown"),
            "input_width": sam.get("input_width", ""),
            "input_height": sam.get("input_height", ""),
            "box_area_resized_px": round(area, 2),
            "sam_iou": v_sam, "grabcut_iou": v_gc,
            "delta_iou": round(v_sam-v_gc, 6),
            "sam_dice": float(sam["dice"]),
            "grabcut_dice": float(gc["dice"]),
            "sam_decode_ms": float(sam["segmentation_ms"]),
            "grabcut_ms": float(gc["segmentation_ms"]),
            "sam_encode_ms": float(sam["sam_image_encode_ms"]) if sam.get("sam_image_encode_ms") else None,
        })
    return output, dict(counts)


def cluster_bootstrap_ci(records: list[dict], reps: int = 1200, seed: int = 42) -> list[float]:
    # Resample *images*, not individual annotations, because objects in the same
    # photograph are correlated. This is a descriptive uncertainty interval.
    groups: dict[str, list[float]] = defaultdict(list)
    for row in records:
        groups[str(row["image_id"])].append(float(row["delta_iou"]))
    ids = list(groups)
    if len(ids) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(reps):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        vals = [value for ident in sampled for value in groups[ident]]
        stats.append(float(np.mean(vals)))
    return [round(float(v), 5) for v in np.quantile(stats, [0.025, 0.975])]


def make_plots(records: list[dict], directory: Path) -> None:
    sam = [r["sam_iou"] for r in records]
    gc = [r["grabcut_iou"] for r in records]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gc, sam, s=17, alpha=0.58)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="GrabCut IoU", ylabel="SAM IoU",
           title="Same reference box, same target object")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(directory / "paired_iou_scatter.png", dpi=160)
    plt.close(fig)

    by_cat = defaultdict(list)
    for row in records:
        by_cat[row["category"]].append(row)
    # Only plot categories with at least 3 paired objects.
    cats = sorted((c for c in by_cat if len(by_cat[c]) >= 3),
                  key=lambda c: len(by_cat[c]), reverse=True)[:15]
    if cats:
        sam_c = [np.mean([x["sam_iou"] for x in by_cat[c]]) for c in cats]
        gc_c = [np.mean([x["grabcut_iou"] for x in by_cat[c]]) for c in cats]
        loc = np.arange(len(cats))
        fig, ax = plt.subplots(figsize=(max(8, len(cats)*0.75), 5))
        ax.bar(loc-.2, gc_c, width=.4, label="GrabCut")
        ax.bar(loc+.2, sam_c, width=.4, label="SAM")
        ax.set_xticks(loc, [f"{c}\n(n={len(by_cat[c])})" for c in cats], rotation=45, ha="right")
        ax.set(ylabel="Mean IoU", ylim=(0, 1), title="Class-agnostic mask IoU by dataset category")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "mean_iou_by_category.png", dpi=160)
        plt.close(fig)

    areas = np.array([r["box_area_resized_px"] for r in records], dtype=float)
    # Quantile bins keep the plot usable even if areas are very uneven.
    thresholds = np.quantile(areas, [0, 1/3, 2/3, 1])
    if len(np.unique(thresholds)) >= 3:
        labels, gc_scores, sam_scores, totals = [], [], [], []
        for i in range(3):
            group = [r for r in records if
                     (thresholds[i] <= r["box_area_resized_px"] < thresholds[i+1]
                      if i < 2 else thresholds[i] <= r["box_area_resized_px"] <= thresholds[i+1])]
            if not group:
                continue
            labels.append(["Smaller", "Medium", "Larger"][i])
            totals.append(len(group))
            gc_scores.append(np.mean([r["grabcut_iou"] for r in group]))
            sam_scores.append(np.mean([r["sam_iou"] for r in group]))
        loc = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(loc-.2, gc_scores, width=.4, label="GrabCut")
        ax.bar(loc+.2, sam_scores, width=.4, label="SAM")
        ax.set_xticks(loc, [f"{name}\n(n={n})" for name, n in zip(labels, totals)])
        ax.set(ylabel="Mean IoU", ylim=(0, 1),
               title="IoU versus resized bounding-box area (size terciles)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "mean_iou_by_box_size.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = read_csv(args.input)
    paired, counts = paired_rows(raw)
    if not paired:
        raise SystemExit("No matched SAM/GrabCut annotations. Check that the benchmark used both methods.")
    write_csv(args.output / "paired_results.csv", paired)
    write_csv(args.output / "worst_sam_cases.csv", sorted(paired, key=lambda r: r["sam_iou"])[:30])
    write_csv(args.output / "largest_sam_gains.csv", sorted(paired, key=lambda r: -r["delta_iou"])[:30])
    write_csv(args.output / "largest_grabcut_gains.csv", sorted(paired, key=lambda r: r["delta_iou"])[:30])
    by_cat = defaultdict(list)
    for r in paired:
        by_cat[r["category"]].append(r)
    category_summary = [
        {"category": c, "pairs": len(items),
         "sam_mean_iou": round(float(np.mean([r["sam_iou"] for r in items])), 4),
         "grabcut_mean_iou": round(float(np.mean([r["grabcut_iou"] for r in items])), 4)}
        for c, items in sorted(by_cat.items(), key=lambda x: -len(x[1]))
    ]
    write_csv(args.output / "category_summary.csv", category_summary)
    deltas = [r["delta_iou"] for r in paired]
    summary = {
        "dataset_split": sorted(set(r["split"] for r in paired)),
        "raw_method_counts": counts,
        "paired_objects": len(paired),
        "paired_images": len(set(r["image_id"] for r in paired)),
        "sam_mean_iou": round(float(np.mean([r["sam_iou"] for r in paired])), 5),
        "grabcut_mean_iou": round(float(np.mean([r["grabcut_iou"] for r in paired])), 5),
        "mean_paired_iou_delta_sam_minus_grabcut": round(float(np.mean(deltas)), 5),
        "mean_delta_image_cluster_bootstrap_95pct_ci": cluster_bootstrap_ci(paired),
        "sam_better_objects": sum(d > 0 for d in deltas),
        "grabcut_better_objects": sum(d < 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas),
        "median_sam_decode_ms_per_box": round(float(np.median([r["sam_decode_ms"] for r in paired])), 2),
        "median_grabcut_ms_per_box": round(float(np.median([r["grabcut_ms"] for r in paired])), 2),
        "interpretation": "Oracle/reference bounding boxes guide both methods; no autonomous detection. "
                          "SAM image encoding is separate from per-object decoding. "
                          "Object sizes use resized images; filtered-out annotations are not represented. "
                          "Uncertainty interval uses cluster resampling by image."
    }
    (args.output / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(paired, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Saved analysis to {args.output}")


if __name__ == "__main__":
    main()
