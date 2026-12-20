"""Make a SMALL SYNTHETIC COCO dataset for installation smoke tests, not research claims.

Usage: python scripts/make_synthetic_demo.py --output data/demo
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from recyclevision.data.coco_masks import encode_rle


def make_demo(output: str | Path, count: int = 8, seed: int = 7):
    out = Path(output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    categories = [
        {"id": 1, "name": "simulated_can"},
        {"id": 2, "name": "simulated_carton"},
        {"id": 3, "name": "simulated_container"},
    ]
    images, annotations = [], []
    ann_id = 1
    h, w = 360, 560
    for i in range(count):
        # Textured conveyor-like background, not a photo or real-world dataset.
        base = np.full((h, w, 3), (63, 69, 72), np.uint8)
        noise = rng.normal(0, 9, (h, w, 1))
        base = np.clip(base.astype(float) + noise, 0, 255).astype(np.uint8)
        for y in range(15, h, 44):
            cv2.line(base, (0, y), (w, y), (80, 84, 82), 1)
        objects = []
        for j in range(4):
            cx = 75 + 130 * j + int(rng.integers(-20, 20))
            cy = int(rng.integers(95, 265))
            obj_mask = np.zeros((h, w), np.uint8)
            if j % 3 == 1:
                rect = ((cx, cy), (int(rng.integers(66, 105)), int(rng.integers(50, 83))), float(rng.integers(-35, 35)))
                polygon = cv2.boxPoints(rect).astype(np.int32)
                cv2.fillPoly(obj_mask, [polygon], 1)
                color, category = (199, 145, 74), 2
            else:
                axes = (int(rng.integers(24, 42)), int(rng.integers(35, 52)))
                cv2.ellipse(obj_mask, (cx, cy), axes, int(rng.integers(-45, 45)), 0, 360, 1, -1)
                color, category = ((71, 172, 213) if j % 3 == 0 else (125, 183, 112)), (1 if j % 3 == 0 else 3)
            # Compose the appearance and update previously drawn visible object masks.
            occlusion = obj_mask.astype(bool)
            for prev in objects:
                prev["mask"][occlusion] = 0
            base[occlusion] = np.asarray(color)
            rim = cv2.Canny(obj_mask*255, 60, 120)>0
            base[rim] = (225, 225, 225)
            objects.append({"mask": occlusion.astype(np.uint8), "category": category})
        name = f"synthetic_{i:03d}.png"
        cv2.imwrite(str(out / "images" / name), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
        images.append({"id": i+1, "file_name": f"images/{name}", "height": h, "width": w})
        for obj in objects:
            mask = obj["mask"]
            ys, xs = np.where(mask > 0)
            if not len(xs):
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max()+1, ys.max()+1
            rle = encode_rle(mask)
            annotations.append({
                "id": ann_id, "image_id": i+1, "category_id": obj["category"],
                "bbox": [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                "area": int(mask.sum()), "iscrowd": 0,
                "segmentation": rle,
            })
            ann_id += 1
    doc = {"info": {"description": "SYNTHETIC smoke-test images. NOT real industrial imagery."},
           "images": images, "annotations": annotations, "categories": categories}
    (out / "annotations.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Created {count} synthetic images, {len(annotations)} masks: {out.resolve()}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data/demo")
    p.add_argument("--count", type=int, default=8)
    args = p.parse_args()
    make_demo(args.output, args.count)
