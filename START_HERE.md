# RecycleVision 2.0 — Fine-Tuning + Automatic Segmentation

## What this is
An **add-on** to your existing RecycleVision repository, not a replacement. It builds three additional experiments:

1. **Zero-shot SAM ViT-B vs PackWISE mask-decoder-adapted SAM** using the **same COCO reference boxes** and paired object IDs. This is the clean, controlled fine-tuning comparison.
2. **Pretrained YOLO instance segmentation vs PackWISE-fine-tuned YOLO**, both **without manual boxes**. The detector and segmenter are a single lightweight model.
3. **YOLO masks vs YOLO predicted boxes → SAM masks**, using **exactly the same detected boxes**. This measures whether SAM can improve segmentation *inside a real automatic pipeline*.

**Professor requirement:** The original no-training SAM vs GrabCut experiment remains the primary deliverable. Experiments 1–3 are additions, not a redefinition of 'zero-shot'.

## Installation and file placement
Extract this archive **inside** the existing `recyclevision/` repository so the `scripts/`, `app/`, `docs/`, `tests/`, `notebooks/` folders merge. It does not overwrite the original benchmark scripts or `app/main.py`.

```bash
cd /home/ash/Desktop/RecycleVision/recyclevision
source .venv/bin/activate
pip install ultralytics scipy pandas pyyaml  # PyTorch, SAM, pycocotools already installed
python -m pytest -q tests/test_extension_math.py tests/test_automatic_matching.py tests/test_decoder_training.py
```

Check: `data/packwise/train.json`, `data/packwise/val.json`, `data/packwise/test.json`, and `checkpoints/sam_vit_b_01ec64.pth`.

## A — Fine-tune SAM decoder: run quick smoke test first

```bash
python scripts/train_sam_decoder.py \
  --data-root data/packwise \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --device cuda --epochs 1 \
  --max-train-images 8 --max-val-images 5 \
  --max-train-objects 2 --max-val-objects 2 \
  --output results/sam_finetune_smoke
```

This trains only the **mask decoder**, with frozen image and prompt encoders. It stores best and last decoder-only weights; no SAM encoder weights are duplicated.

Then run a proper experiment on all eligible training and validation images. Keep the original 1024px preprocessing and the same validation settings as your baseline. Try 3 epochs before increasing to 5.

```bash
python scripts/train_sam_decoder.py \
  --data-root data/packwise \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --device cuda --epochs 3 --lr 1e-5 \
  --max-train-images 0 --max-val-images 0 \
  --max-train-objects 3 --max-val-objects 3 \
  --max-side 1024 --min-area 64 --seed 42 \
  --output results/sam_finetune
```

**Do not select your best checkpoint on the test set.** Use `results/sam_finetune/best_decoder.pth` chosen by validation IoU.

### Compare exact validation objects

```bash
python scripts/evaluate_sam_decoder.py \
  --data-root data/packwise --split val \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --decoder results/sam_finetune/best_decoder.pth \
  --reference-csv results/packwise_validation_full/results.csv \
  --max-side 1024 --max-objects 3 --seed 42 \
  --output results/sam_finetune/evaluation_val

python scripts/compare_guided_models.py \
  --baseline-csv results/packwise_validation_full/results.csv \
  --finetuned-csv results/sam_finetune/evaluation_val/results.csv \
  --output results/sam_finetune/comparison

cat results/sam_finetune/comparison/summary.json
```

**Check `coverage.json`:** it should ideally show **241/241** reference objects. Do not claim paired improvement if object IDs differ; investigate missing rows first. If adapted SAM underperforms, report it—fine-tuning is not guaranteed to help.

## B — Train a fully automatic instance segmenter (YOLO)

**Smoke-test conversion** (do not reuse this limited output for actual training):

```bash
python scripts/export_packwise_yolo.py \
  --data-root data/packwise --output data/packwise_yolo_smoke --max-images 3
```

**Full dataset conversion** (one general-purpose `waste` class; symlinked JPEGs):

```bash
python scripts/export_packwise_yolo.py \
  --data-root data/packwise --output data/packwise_yolo --max-images 0
```

Look at `data/packwise_yolo/conversion_summary.json`. Inspect generated polygons; conversion keeps the largest external contour, so some complex objects lose holes or disconnected components.

Fine-tune a compact pretrained model. YOLO11n-seg is a stable option; recent Ultralytics docs also support newer YOLO26n-seg checkpoints.

```bash
python scripts/train_yolo_seg.py \
  --data data/packwise_yolo/dataset.yaml \
  --weights yolo11n-seg.pt \
  --device 0 --epochs 40 --batch 4 --imgsz 640 --patience 10
```

Use the `best.pt` path printed by Ultralytics, normally something like:

`results/yolo_training/packwise_nano/weights/best.pt`

If CUDA out-of-memory: set `--batch 2`, or reduce `--imgsz` to 512. Never compare models' timing without recording the resolution and device.

## C — Evaluate automatic YOLO and YOLO → SAM hybrid

First get a quick validation result (5 images):

```bash
python scripts/evaluate_automatic.py \
  --data-root data/packwise --split val --max-images 5 \
  --yolo-weights results/yolo_training/packwise_nano/weights/best.pt \
  --device 0 --max-side 1024 --imgsz 640 \
  --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --sam-device cuda \
  --output results/automatic_smoke
```

Then validate all images:

```bash
python scripts/evaluate_automatic.py \
  --data-root data/packwise --split val --max-images 0 \
  --yolo-weights results/yolo_training/packwise_nano/weights/best.pt \
  --device 0 --max-side 1024 --imgsz 640 \
  --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth --sam-device cuda \
  --output results/automatic_comparison
```

To test the adapted SAM decoder within the same automatic detector pipeline, add `--sam-decoder results/sam_finetune/best_decoder.pth` and **choose another output directory**.

To see the impact of YOLO training itself, run `evaluate_automatic.py` with `--yolo-weights yolo11n-seg.pt` and **without** `--sam-checkpoint`; record it as **COCO-pretrained YOLO, unadapted**. It sees generic COCO classes rather than the PackWISE `waste` class; our matching metric ignores class labels explicitly.

**Important**: `evaluate_automatic.py` reports IoU-matched instance TP/FP/FN, precision, recall, F1@0.5 and missed-object-inclusive best IoU, **not COCO segmentation mAP**. Ultralytics's `model.val(data='data/packwise_yolo/dataset.yaml', split='val')` can additionally report class-aware mAP on the converted single-class labels.

## Visual dashboard

```bash
streamlit run app/recyclevision_transfer_dashboard.py
```

This is read-only and reads your local CSV/JSON outputs. It does not retrain models when you refresh the app.

## Suggested minimum scope if classes are busy

- **Session 1:** smoke-train SAM decoder and verify best checkpoint is produced.
- **Session 2:** full 3-epoch SAM fine-tune; run paired 241-object validation; document result, even if weaker.
- **Session 3:** convert PackWISE masks to YOLO, inspect labels, start YOLO nano training.
- **Session 4:** run automatic validation and hybrid comparisons, analyze false negatives and latency.
- **Session 5:** integrate plots, complete report and demo.

You already have very strong original validation and test results. Prioritize having a reproducible tuned-SAM comparison over adding features that cannot be completed reliably.

## Limitations and research integrity

- The dataset's **test split has already been viewed** during the original project. New post-hoc test comparisons are *not* a fresh blind holdout. Use train and val for new development. A new external annotated dataset would offer a truly independent domain test.
- Decoder-only tuning is a legitimate fine-tuning method, **not** equivalent to full SAM encoder training.
- Oracle-box original/tuned SAM and fully automatic YOLO measure **different settings**. Keep them in separate tables and figures.
- Training YOLO on converted polygons loses mask holes/disconnected regions; disclose the approximation.
- Ultralytics is distributed under **AGPL-3.0** with commercial enterprise licensing options. For a business deployment, review licensing first.
- The original SAM project uses a permissive license but model weights and datasets have their own terms; verify before redistribution.
- This extension's core utility tests were run, but real SAM fine-tuning and YOLO training require your RTX 4060 and PackWISE files; they have **not** been executed inside this environment.
