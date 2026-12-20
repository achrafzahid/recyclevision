# Methodology and fairness protocol

## Scientific question
Can pretrained SAM 1 segment waste objects (class-agnostically) more accurately than classical OpenCV methods in annotated industrial images, without retraining? What are its weaknesses and computation costs?

## Primary experiment: guided oracle-box instance segmentation
- Data: PackWISE v2, using the provided train/validation/test splits.
- Training/fine-tuning: **none**. SAM is frozen. Classical hyperparameters are chosen on validation, not test.
- Ground truth: individual COCO instance masks, including compressed or uncompressed RLE.
- Prompt: use the exact annotated box (XYWH converted to XYXY), rescaled to the evaluation image resolution, identically for GrabCut, box-Otsu, SAM.
- Prediction: one class-agnostic mask per reference target.
- Metrics: mean/median IoU, mean Dice, runtime, object-area stratification, failure gallery.
- Empty mask convention: both empty -> IoU/Dice 1; one empty -> 0.
- Only evaluate annotations after validation of mask dimensions, excluding crowd annotations.
- Ground truth resized with nearest neighbor, not bilinear interpolation.
- Images limited to longest side 1024 by default to bound compute; this can hurt very small objects. A fair resolution sensitivity study can repeat with longer sides (e.g. 512/1024/1536).
- Save actual dataset JSON SHA-256, methods, sizes, seed, and run settings for reproducibility.

**Important confounder:** oracle-box prompting uses reference annotations and is NOT autonomous detection. Otsu is box-restricted and heuristically chooses a foreground component. Comparing automatic object discovery requires a distinct experimental protocol.

## Secondary experiment: box perturbation
- Expand/shrink/shift a box by a fraction of its width/height. Use 0/5/10/20% predetermined fractions.
- Keep images and targets identical across levels, using fixed per-instance pseudorandom seeds for shift.
- Plot IoU versus perturbation, report per-method and per-size differences.
- Do not select good perturbations after looking at test outcomes.

## Optional tertiary experiment: automatic instance proposals
- No oracle boxes supplied at inference.
- SAM automatic mask generator or Otsu+connected components produce lists of binary masks.
- Match to reference instances with one-to-one thresholded IoU assignment (default threshold 0.5).
- Report TP/FP/FN, precision/recall/F1 and matched IoU, as well as inference cost.
- Unlike COCO AP, this is a simplified class-agnostic proposal metric. It is NOT a strict replacement for standard COCO AP evaluation and does not assign object/material categories.

## Runtime protocol
- Record one SAM image-encoding time per image in `image_timings.csv` and per-prompt prediction latency in `metrics.csv`.
- Model loading, UI overhead, file I/O, and image decoding are not included in the per-prompt runtime; dashboard's first-call time may differ.
- Compare hardware, device, input resolution and number of objects. Add mean and p95 latency if resources permit.

## Limitations to investigate
Small masks, crushed/deformed objects, occlusion, transparent containers, reflections, crowded boundaries, open containers, contamination, variable illumination, downsampling artefacts and model-specific prompt sensitivity.

## References
- A. Kirillov et al., *Segment Anything*, ICCV 2023, https://arxiv.org/abs/2304.02643.
- Fraunhofer PackWISE v2, https://doi.org/10.24406/fordatis/420.2.
- COCO API, https://github.com/cocodataset/cocoapi.
