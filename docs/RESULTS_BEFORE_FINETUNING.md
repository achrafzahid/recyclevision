# Original results retained before fine-tuning

## Box-guided zero-shot SAM vs GrabCut

| Split | Images | Paired objects | SAM mean IoU | GrabCut mean IoU | SAM mean Dice | GrabCut mean Dice |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 84 | 241 | 0.90910 | 0.74657 | ~0.943 | ~0.814 |
| Test | 84 | 247 | 0.90564 | 0.74575 | 0.94418 | 0.81354 |

Validation paired IoU advantage: +0.16253, image-cluster bootstrap 95% interval [0.12777, 0.19697]. SAM better on 217 of 241 validation objects.

Test mean IoU advantage: +0.15989. SAM better on 217 of 247 objects.

Benchmark settings: SAM ViT-B, no retraining, same reference boxes for SAM and GrabCut, resize max side to 1024px, min resized box area 64 px², up to 3 objects/image, seed 42. GPU RTX 4060. SAM decode timing excludes image encoding; do not compare this decoder timing directly against full GrabCut time.

## Prompt robustness (validation, 241 objects)

| Perturbation | Mean IoU |
|---|---:|
| Reference boxes | 0.90910 |
| Expand 20% of width/height on each side | 0.84941 |
| Translate box 20% in x and y | 0.55792 |
| Shrink each side by 20% of width/height | 0.34074 |

This shows zero-shot performance depends strongly on bounding-box quality. A 20% shrink on each side leaves just 36% of original box area.

## Fine-tuning questions to investigate

1. Does adapted SAM exceed 0.9091 mean IoU *on the same 241 validation objects*? If not, why?
2. Does adaptation help hard examples or only already-easy examples?
3. Does the training make SAM more or less tolerant of poor boxes? (Optional follow-on, not in default extension.)
4. Does autonomous YOLO segmentation reach acceptable object recall and latency?
5. Does YOLO detection + SAM refinement improve mask IoU or just increase cost?

**Never invent measured tuned-model results.** Existing figures above are the original zero-shot baseline only.
