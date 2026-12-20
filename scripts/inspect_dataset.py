"""Find COCO annotation JSON files in unpacked PackWISE, test image resolution and mask decoding."""
import argparse
import sys
from pathlib import Path
from recyclevision.data.coco_loader import CocoDataset, find_coco_files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="Unpacked dataset root")
    p.add_argument("--annotations", help="Optional specific annotation JSON")
    a = p.parse_args()
    paths = [Path(a.annotations)] if a.annotations else find_coco_files(a.root)
    if not paths:
        sys.exit(f"No COCO JSON files found under {a.root}. Unzip the dataset first.")
    for path in paths:
        print(f"\nCOCO: {path}")
        try:
            dataset = CocoDataset(path, a.root)
            ids = dataset.image_ids()
            print(f"  Images: {len(dataset.images)} | annotated: {len(ids)} | annotations: {len(dataset.raw['annotations'])} | classes: {len(dataset.categories)}")
            if ids:
                img = dataset.load_image(ids[0]); targets = dataset.targets(ids[0])
                print(f"  First image: {dataset.images[ids[0]]['file_name']} {img.shape}")
                print(f"  First image annotations decoded: {len(targets)}")
        except Exception as exc:
            print(f"  ERROR: {exc}")


if __name__ == "__main__":
    main()
