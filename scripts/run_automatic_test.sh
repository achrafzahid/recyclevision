#!/usr/bin/env bash
# RecycleVision: post-hoc automatic-segmentation evaluation on PackWISE test.
# Run from the existing recyclevision repo root after merging scripts.
set -euo pipefail

if [[ ! -f scripts/evaluate_automatic.py ]]; then
  echo 'ERROR: run from the RecycleVision project root.' >&2
  exit 1
fi

YOLO_TUNED='runs/segment/results/yolo_training/packwise_nano/weights/best.pt'
YOLO_COCO='yolo11n-seg.pt'
SAM='checkpoints/sam_vit_b_01ec64.pth'

for path in "$YOLO_TUNED" "$YOLO_COCO" "$SAM" 'data/packwise/test.json'; do
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing $path" >&2
    exit 1
  fi
done

COMMON=(--data-root data/packwise --split test --max-images 0 \
  --device 0 --imgsz 640 --max-side 1024 --conf 0.25 --iou-threshold 0.5)

echo '[1/2] Original COCO-pretrained YOLO (automatic; label must be renamed in summaries)'
python scripts/evaluate_automatic.py "${COMMON[@]}" \
  --yolo-weights "$YOLO_COCO" --output results/automatic_test_yolo_coco

echo '[2/2] PackWISE-trained YOLO and YOLO→SAM (shared detection proposals)'
python scripts/evaluate_automatic.py "${COMMON[@]}" \
  --yolo-weights "$YOLO_TUNED" \
  --sam-checkpoint "$SAM" --sam-device cuda \
  --output results/automatic_test_trained_and_hybrid

python scripts/summarize_automatic_test.py \
  --coco results/automatic_test_yolo_coco/summary.json \
  --trained results/automatic_test_trained_and_hybrid/summary.json \
  --out results/automatic_test_comparison.csv

echo 'Done. Treat these as post-hoc test results: the PackWISE test domain was inspected earlier.'
