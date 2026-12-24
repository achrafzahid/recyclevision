#!/usr/bin/env python3
"""Create a safe cross-model *automatic* test summary with explicit source labels.

Does not compare automatic F1 to oracle/reference-box SAM mean IoU.
Refuses to silently use validation or mismatched evaluation configurations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELD_MAP = {
    "precision_at_mask_iou_threshold": "precision_iou50",
    "recall_at_mask_iou_threshold": "recall_iou50",
    "f1_at_mask_iou_threshold": "f1_iou50",
    "mean_gt_best_iou_including_misses": "mean_gt_best_iou_image_macro",
    "median_inference_ms_per_image": "median_inference_ms_per_image",
}


def read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("config", {}).get("split") != "test":
        raise ValueError(f"{path} is not a test-set result")
    return data


def compare(coco: dict, trained: dict) -> list[dict]:
    config_fields = ("imgsz", "max_side", "conf", "iou_threshold", "max_images")
    for f in config_fields:
        if coco["config"].get(f) != trained["config"].get(f):
            raise ValueError(f"mismatched {f}: {coco['config'].get(f)} vs {trained['config'].get(f)}")
    expected = [
        ("YOLO_COCO_pretrained", coco["summary"]["YOLO_trained"]),
        ("YOLO_PackWISE_trained", trained["summary"]["YOLO_trained"]),
        ("YOLO_boxes_SAM_original", trained["summary"]["YOLO_boxes_SAM_original"]),
    ]
    result = []
    for name, data in expected:
        row = {"method": name, "split": "test", "images": data["images"]}
        for orig, new in FIELD_MAP.items():
            row[new] = data[orig]
        row.update({k: data[k] for k in ("tp", "fp", "fn")})
        result.append(row)
    if len({r["images"] for r in result}) != 1:
        raise ValueError("inconsistent image counts")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = compare(read(a.coco), read(a.trained))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {a.out}: {len(rows)} automatic-segmentation methods")
    for row in rows:
        print(row["method"], "F1=", round(row["f1_iou50"], 4), "median ms=", round(row["median_inference_ms_per_image"], 2))


if __name__ == "__main__":
    main()
