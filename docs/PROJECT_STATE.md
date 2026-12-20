# RecycleVision — verified research state

This document records the measured results bundled with the repository. It is **not** a model card promising performance outside PackWISE.

| Research phase | Setting and sample | Result |
|:---|:---|:---|
| Zero-shot vs classical, validation | 84 PackWISE images; 241 selected objects, reference boxes | SAM IoU 0.90910; GrabCut IoU 0.74657 |
| Zero-shot vs classical, test | 84 PackWISE images; 247 selected objects, reference boxes | SAM IoU 0.90564; GrabCut IoU 0.74575 |
| Robustness | 241 objects; same reference boxes with perturbations | Mean IoU: baseline 0.90910; expand20 0.84941; shift20 0.55792; shrink20 0.34074 |
| SAM mask-decoder adaptation | 390 eligible train images; 1,120 guided masks/epoch; val 241 objects | Fine-tuned IoU 0.88429, original SAM IoU 0.90910; 39 improved, 202 declined |
| Automatic YOLO unadapted, validation | 88 images; 990 GT instances | Mask-matched F1 0.10606 |
| Trained YOLO, validation | Same 88 images/990 instances | Mask-matched F1 0.77313 |
| YOLO boxes + SAM, validation | Same YOLO proposals | Mask-matched F1 0.77829 |
| YOLO unadapted, post-hoc test | 88 images; 1,054 instances | F1 0.10385, 8.709 ms/image median |
| Trained YOLO, post-hoc test | Same test images | F1 0.78210, 9.402 ms/image median |
| YOLO+SAM, post-hoc test | Same test images | F1 0.78891, 508.265 ms/image median |

### Methodology notes

**Do not compare** reference-box SAM IoU (per-target accuracy) with automatic YOLO mask F1 (instance discovery + segmentation). YOLO and YOLO→SAM share detection proposals; SAM only refines masks. The hybrid does not recover objects YOLO failed to detect.

At 20% box *shrink*, the prompt box retains 60% of its original width and height (36% area); severe IoU degradation therefore reflects a substantial loss of target information.

In guided tests, SAM's per-box decode latency excludes the one-time **image encoding** step; automatic pipeline latency includes the relevant processing.

A previous PackWISE **test** split was inspected during the guided studies, so subsequent automatic test results are described as **post-hoc**, not untouched for the overall research effort.

### Reproduction

See [`README.md`](../README.md), experiment scripts in [`scripts/`](../scripts/), saved raw metrics in [`docs/evidence/`](evidence/), and the complete LaTeX manuscript under [`report/latex/`](../report/latex/).

### Team

Achraf ZAHID · Yahya SAHNOUN · Khalid ABOUELFARAJ · Mohamed Amine EL ARBANI  
Supervisor: Pr. ABOUTABIT
