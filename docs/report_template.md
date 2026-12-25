# RecycleVision — Academic report template

## Abstract
State the evaluation question, dataset, SAM version, traditional baselines, and measured outcomes. **Replace all placeholders with computed numbers; never invent results.**

## 1. Introduction
Explain industrial waste imagery, class-agnostic instance segmentation, SAM and zero-shot evaluation.

## 2. Dataset
PackWISE v2 version, DOI, splits, number of images and objects, categories, image size, handling of COCO RLE and crowd objects. Add 1–2 annotated examples.

## 3. Methods
3.1 SAM ViT-B pretrained and frozen. 3.2 GrabCut, box-guided Otsu. 3.3 Exact same oracle box prompts. 3.4 Image resizing and mask handling. 3.5 Compute settings and latency protocol.

## 4. Evaluation
Metrics formulas: IoU = |P∩G|/|P∪G|; Dice=2|P∩G|/(|P|+|G|). Describe image selection, fixed random seed, sample size, and train/val/test protocol.

## 5. Results (fill after running)
Include side-by-side input/GT/SAM/GrabCut/Otsu panels. Table of mean and median IoU, Dice and runtime (add dispersion). Include `iou_vs_area` and prompt robustness charts.

## 6. Failure analysis
Select representative small, overlapping, reflective and transparent-object cases. Discuss whether error is due to resolution, prompts, ambiguous ground truth, or segmentation method.

## 7. Limitations
Oracle-box evaluation != object detection. SAM does not classify recycling materials. Runtime differences must include device and one-time encoding. Generalizability restricted to datasets and splits examined. No real-time robotics validation.

## 8. Conclusions
Interpret observed results and trade-offs. Propose future work: robust automatic discovery, multisensor material recognition and a validated online pipeline.

## References
- Kirillov et al. (2023), Segment Anything, ICCV.
- Fraunhofer, PackWISE dataset v2, doi:10.24406/fordatis/420.2.
