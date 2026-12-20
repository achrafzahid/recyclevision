"""COCO instance segmentation loader. Handles polygons, compressed and uncompressed RLE.

Images can be anywhere below --images. Root-level and nested file_name values are supported.
Do not redistribute images or checkpoints when publishing the repository.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from recyclevision.geometry import coco_to_xyxy
from recyclevision.data.coco_masks import decode_mask as decode_coco_mask



@dataclass(frozen=True)
class Target:
    image_id: int
    annotation_id: int
    category_id: int
    category_name: str
    box: tuple[float, float, float, float]
    mask: np.ndarray


class CocoDataset:
    def __init__(self, annotations: str | Path, image_root: str | Path | None = None):
        self.annotation_file = Path(annotations).expanduser().resolve()
        if not self.annotation_file.is_file():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        with self.annotation_file.open(encoding="utf-8") as handle:
            self.raw = json.load(handle)
        for field in ("images", "annotations"):
            if field not in self.raw:
                raise ValueError(f"{self.annotation_file} lacks COCO '{field}' key")
        self.root = (Path(image_root).expanduser() if image_root else self.annotation_file.parent).resolve()
        self.images = {int(record["id"]): record for record in self.raw["images"]}
        self.categories = {int(c["id"]): c["name"] for c in self.raw.get("categories", [])}
        self.by_image: dict[int, list[dict]] = defaultdict(list)
        for ann in self.raw["annotations"]:
            self.by_image[int(ann["image_id"])].append(ann)
        self._files_by_name: dict[str, Path] | None = None

    def image_ids(self, annotated_only=True) -> list[int]:
        ids = self.by_image.keys() if annotated_only else self.images.keys()
        return sorted(i for i in ids if i in self.images)

    def find_image(self, image_id: int) -> Path:
        name = Path(self.images[image_id]["file_name"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Unsafe COCO file_name: {name}")
        for base in (self.root, self.annotation_file.parent, self.annotation_file.parent.parent):
            candidate = (base / name).resolve()
            if candidate.is_file() and candidate.is_relative_to(base.resolve()):
                return candidate
        # PackWISE layout can vary after extraction. Only index recursively if direct lookup failed.
        if self._files_by_name is None:
            self._files_by_name = {}
            for path in sorted(self.root.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
                    self._files_by_name.setdefault(path.name, path)
        if name.name in self._files_by_name:
            return self._files_by_name[name.name]
        raise FileNotFoundError(f"Image {name} not found under {self.root}; set --images to the extracted dataset root")

    def load_image(self, image_id: int) -> np.ndarray:
        path = self.find_image(image_id)
        # cv2.imread is faster than PIL for large conveyor photographs.
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Could not read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def decode_mask(self, ann: dict) -> np.ndarray:
        info = self.images[int(ann["image_id"])]
        h, w = int(info["height"]), int(info["width"])
        segmentation = ann.get("segmentation")
        if segmentation is None:
            raise ValueError(f"Annotation {ann['id']} has no segmentation mask")
        mask = decode_coco_mask(segmentation, h, w)
        if mask.shape != (h, w):
            raise ValueError(f"Mask shape {mask.shape} differs from image {(h,w)}")
        return mask

    def iter_targets(self, image_id: int, min_area: int = 0, include_crowd: bool = False):
        """Yield decoded masks ONE AT A TIME (important for PackWISE 4096x4096 images)."""
        for ann in self.by_image.get(image_id, []):
            if not include_crowd and ann.get("iscrowd", 0):
                continue
            if float(ann.get("area", 0)) < min_area:
                continue
            mask = self.decode_mask(ann)
            if not mask.any():
                continue
            yield Target(
                image_id=int(image_id), annotation_id=int(ann["id"]),
                category_id=int(ann.get("category_id", -1)),
                category_name=self.categories.get(int(ann.get("category_id", -1)), "unlabeled"),
                box=coco_to_xyxy(ann["bbox"]), mask=mask,
            )

    def targets(self, image_id: int, min_area: int = 0, include_crowd: bool = False) -> list[Target]:
        """Convenience for small data. For 4096 px images, prefer iter_targets()."""
        return list(self.iter_targets(image_id, min_area, include_crowd))

    def get_target(self, image_id: int, annotation_id: int) -> Target:
        """Decode exactly one selected instance for the interactive application."""
        ann = next((a for a in self.by_image.get(image_id, []) if int(a["id"]) == annotation_id), None)
        if ann is None:
            raise KeyError(f"Annotation id {annotation_id} not found in image id {image_id}")
        if int(ann.get("iscrowd", 0)):
            raise ValueError("Crowd instance excluded from the guided experiment")
        mask = self.decode_mask(ann)
        return Target(image_id=int(image_id), annotation_id=annotation_id,
                      category_id=int(ann.get("category_id", -1)),
                      category_name=self.categories.get(int(ann.get("category_id", -1)), "unlabeled"),
                      box=coco_to_xyxy(ann["bbox"]), mask=mask)


def find_coco_files(root: str | Path) -> list[Path]:
    """Locate plausible annotation JSONs without assuming a dataset folder layout."""
    result = []
    for path in Path(root).expanduser().rglob("*.json"):
        try:
            with path.open(encoding="utf-8") as handle:
                obj = json.load(handle)
            if isinstance(obj, dict) and "images" in obj and "annotations" in obj:
                result.append(path)
        except (OSError, ValueError, UnicodeError):
            continue
    return sorted(result)
