# Dataset setup

1. Manually download PackWISE_dataset_v2.zip from https://fordatis.fraunhofer.de/handle/fordatis/463.2?locale=en
2. Extract under `data/packwise/` or another folder. The ZIP is not included.
3. Run `python scripts/inspect_dataset.py --root data/packwise`.
4. Copy one real annotation JSON path from the inspection output into `--annotations`; pass the entire extracted root as `--images`.
5. Check one image/mask visually before running a full experiment.

The loader assumes **standard COCO**: `images: [{id,file_name,width,height}]`, `annotations: [{id,image_id,bbox,segmentation,...}]`, optional `categories`. Segmentation can be COCO polygons, uncompressed RLE, or compressed RLE; decoding uses pycocotools. Do not point at a JSON that stores only bounding boxes.

Use the official validation split for classical baseline tuning, and keep test split untouched for final numbers. Files named train/val/test vary across dataset releases; no fixed split filenames are hardcoded. Do not combine splits inadvertently.

The synthetic dataset generator (`scripts/make_synthetic_demo.py`) is for installation smoke testing. Its visual patterns do **not** represent industrial performance, and results must never be reported as PackWISE results.
