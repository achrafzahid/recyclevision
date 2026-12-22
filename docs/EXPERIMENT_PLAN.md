# RecycleVision 2.0 — Scientific protocol

## What is proven already
- Zero-shot SAM ViT-B guided segmentation vs GrabCut using oracle boxes.
- Validation: 241 paired objects / 84 images; SAM mean IoU 0.9091 vs GrabCut 0.74657.
- Test: 247 paired objects / 84 images; SAM mean IoU 0.90564 vs GrabCut 0.74575.
- SAM prompt robustness on validation: baseline 0.9091; 20% expanded boxes 0.84941, 20% translated boxes 0.55792, 20% shrunken boxes 0.34074.

## New experiment 1: Domain-adapted SAM
1. Initialize original SAM ViT-B weights; freeze image and prompt encoders.
2. Train ONLY mask decoder on PackWISE TRAIN annotations; labels are masks, prompts from TRAIN COCO reference boxes.
3. Choose epoch by VAL IoU, never by TEST IoU.
4. Compare pretrained vs adapted SAM on **exactly the same** VAL object IDs, same boxes, preprocessing, metric and checkpoint family. Original GrabCut included as a reference.
5. Report paired IoU delta, number of improvements, worse objects, and category/size breakdowns; inspect false improvements.
6. Training only mask decoder does not mean full SAM fine-tuning. Say **mask-decoder fine-tuning**.

## New experiment 2: Automatic, supervised object segmentation
1. Convert PackWISE train/val/test into YOLO instance segmentation, using a one-class ontology `waste`.
2. Train YOLO11n-seg initialized with generic pretrained weights on TRAIN. Epochs/hyperparameters selected with VAL.
3. Evaluate full automatic detection+segmentation on VAL, reporting class-agnostic mask TP, FP, FN at IoU threshold 0.5, precision, recall, F1 and per-image latency; optionally also built-in Ultralytics segmentation mAP.
4. For a fair mask-decoder comparison at automatic operation, use the **same YOLO predicted boxes** to generate SAM masks; compare native YOLO masks with YOLO->SAM masks.
5. Beware SAM oracle-box mean IoU vs automatic YOLO F1 are **different experimental conditions**. Never place them on a single chart labeled 'fair model ranking'.
6. YOLO polygon conversion approximates COCO masks and takes largest external contour, losing holes/disconnected components. Document this as a possible training-data limitation.

## Robustness/deployment questions
- Fine-tuned SAM may improve PackWISE but hurt on an unseen second domain (catastrophic specialization). An external dataset (e.g. TACO with compatible instance masks) is stronger than reusing PackWISE test for generalization.
- Examine cross-image latency incl. image encoder (~408ms median SAM in earlier validation robustness) vs SAM per-box decoder (~4.5ms). For YOLO->SAM include BOTH.
- Verify use case: an RTX 4060 + preprocessing at 1024 pixels is NOT automatically realtime conveyor deployment.
- Feature extension: test 1024 vs 640 image resolution and recall of small objects, not only mean IoU of retained objects.

## Important test-set note
The previous project already inspected the held-out test results before the new experiments were designed. Therefore a new test evaluation after tuning is **not strictly blind**. Precommit to architecture and hyperparameters using train/validation only, do not revisit them after test. Call this a follow-on evaluation on the same test split; for a fresh unbiased holdout use a new collected dataset or a new externally curated domain.

## Academic requirement remains intact
Professor's original objective is universal **zero-shot** segmentation WITHOUT retraining. The original SAM vs GrabCut and prompt robustness studies are the formal assignment. Supervised models and decoder fine-tuning are clearly labeled **additional experiments**, not substitutes for the original zero-shot claim.
