# RecycleVision ♻️

**Zero-shot vs task-adapted instance segmentation for industrial packaging waste.**

> An end-to-end computer vision research prototype benchmarking Meta's Segment Anything Model (SAM), classical GrabCut, and a compact YOLO11n-seg pipeline on real annotated recycling-conveyor images.

**Project status:** Research prototype with validated benchmark outputs. Real-time industrial sorting, material classification, robotic manipulation and generalization to new facilities have **not** been demonstrated.

![Sample PackWISE ground-truth/prediction comparison](figures/sample_gt_vs_yolo.png)

## Why this project?

Industrial object segmentation must balance three constraints: **mask quality**, **automatic discovery**, and **compute time**. Prompt-guided foundation models can draw accurate boundaries with minimal task-specific data, while specialized lightweight models can process images without an operator selecting each object. RecycleVision evaluates that trade-off quantitatively instead of assuming that one model is best in every setting.

## Highlights — measured results

| Research question | Finding |
| --- | --- |
| Does zero-shot SAM beat classical segmentation? | Yes on selected PackWISE test objects: **0.9056** mean IoU vs **0.7458** for GrabCut, using the same ground-truth box prompts (247 pairs). |
| How robust are SAM box prompts? | At **20% box expansion**, IoU falls 0.9091 → 0.8494; at **20% box shrinking**, it falls 0.9091 → 0.3407. |
| Does decoder-only SAM adaptation help? | Not in this experiment: guided validation IoU **0.8843** vs original SAM **0.9091** (241 paired objects). |
| Does training YOLO improve automatic segmentation? | Mask-matched F1@IoU0.5 on validation rises from **0.1061** for unadapted COCO-pretrained YOLO to **0.7731** after PackWISE adaptation. |
| Is YOLO→SAM hybrid worthwhile? | It improves validation F1 **0.7731 → 0.7783**, but median measured time rises **9.03 → 481.35 ms/image** in this implementation. |

**Read these metrics carefully:** Guided SAM mask IoU uses oracle/GT boxes; automatic YOLO F1 measures one-to-one mask matching with predicted boxes. They quantify **different tasks** and should not be ranked together.

![SAM box-prompt robustness](figures/prompt_robustness.png)

## System architecture

```mermaid
flowchart TD
    A[PackWISE COCO data] --> B[COCO loader and masks]
    B --> C[Guided evaluation]
    B --> D[Automatic evaluation]
    C --> E[GrabCut baseline]
    C --> F[SAM ViT-B zero-shot]
    C --> G[SAM tuned decoder]
    D --> H[YOLO11n-seg]
    H --> I[YOLO masks]
    H --> J[Predicted boxes to SAM]
    E --> K[Metrics and results export]
    F --> K
    G --> K
    I --> K
    J --> K
    K --> L[Streamlit dashboard]
```

## Datasets and labels

- **Primary dataset:** [PackWISE v2](https://fordatis.fraunhofer.de/handle/fordatis/463.2?locale=en), **586 images**, 23 original waste categories, COCO instance masks. Original splits: train 410, validation 88, test 88.
- Guided protocol: up to three eligible instances per image, resized to max side 1024 px, min area 64 pixels²; paired instance IoU/Dice.
- Automatic protocol: class-agnostic `waste` model, all annotated objects, mask matching at IoU 0.5. In validation, 88 images contain 990 annotations.
- **Caveat:** A YOLO label conversion currently keeps only the largest external contour of an instance mask; holes or disjoint regions may be lost. Audit the converted masks if you extend training.

PackWISE is licensed **CC BY 4.0**. Attribute the dataset authors and its repository in any redistributed example images. Avoid checking raw datasets and model weights into the repository.

## Installation

```bash
# Python 3.12 environment used for experiments; use an appropriate CUDA-supported PyTorch build
python -m venv .venv
source .venv/bin/activate
pip install -e ".[app,dev,notebooks,coco]"
pip install ultralytics scipy pandas pyyaml
pip install git+https://github.com/facebookresearch/segment-anything.git
pytest -q
```

Download the official SAM ViT-B checkpoint from [Meta's SAM repository](https://github.com/facebookresearch/segment-anything), place it at `checkpoints/sam_vit_b_01ec64.pth`, and extract PackWISE so files such as `data/packwise/val.json` and `data/packwise/val/*.jpg` exist. Use the downloaded dataset's actual JPEG names.

**Important:** The trained YOLO checkpoint is typically located under `runs/segment/results/yolo_training/packwise_nano/weights/best.pt` in the provided training script, not under `results/yolo_training/...`.

## Reproduce the experiments

**Guided SAM vs GrabCut, validation or test:**

```bash
python scripts/batch_packwise_val.py \
  --data-root data/packwise --split val \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --device cuda --max-images 0 --max-objects 3 \
  --min-area 64 --max-side 1024 --seed 42 \
  --output results/packwise_validation_full
```

**Prompt-robustness test:**

```bash
python scripts/robustness_packwise.py \
  --data-root data/packwise --split val \
  --checkpoint checkpoints/sam_vit_b_01ec64.pth \
  --device cuda --max-images 0 --max-objects 3 \
  --max-side 1024 --seed 42 --percentages 5 10 20 \
  --output results/packwise_robustness_full
```

**Automatic segmentation:** Run the existing `scripts/evaluate_automatic.py` with the trained YOLO checkpoint, with or without `--sam-checkpoint`. Use `scripts/run_automatic_test.sh` from the finalization kit for a controlled post-hoc comparison on the test split.

## Launch the app

```bash
streamlit run app/main.py
# If you installed the results dashboard add-on:
streamlit run app/recyclevision_results_dashboard.py
# If you installed the training extension:
streamlit run app/recyclevision_transfer_dashboard.py
```

Show a sample image under **Explore**, one benchmark chart under **Results**, and a challenging failure in the **Failures** panel. If the desktop app and remote demo differ, describe what works in each rather than claiming unsupported live inference.

## Reproducibility

- Fixed seed **42** for supported experiments.
- Original SAM **ViT-B** checkpoint unchanged in zero-shot experiments.
- NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB class, for CUDA experiments.
- Keep original COCO masks intact for ground-truth comparisons.
- Archive config JSONs, raw CSVs, selected examples, training histories and SHA-256 checksums of checkpoints.
- **Test-set disclosure:** The PackWISE test split was already inspected in the guided experiment; future automatic model results on the same split are post-hoc analyses, not independent unseen-domain validation.

## Limitations

The study uses one industrial dataset with potentially correlated conveyor frames; small objects are filtered in the guided experiment; reference boxes make the guided task easier than automatic detection; YOLO is trained for a generic `waste` class rather than for 23 material categories; and the hybrid is slower, especially due to SAM image encoding. A second independently labeled dataset and a camera deployment benchmark are future work.

## Technical artifacts

- `docs/RAPPORT_ACADEMIQUE_FR.md` — academic report in French.
- `docs/FINALIZATION_ROADMAP.md` — release priorities and acceptance criteria.
- `results/` — CSV/JSON metrics and benchmark figures (keep source data and checkpoints out of Git where required).
- `tests/` — unit tests and regression checks.
- `notebooks/` — experiment notebooks / analysis.
- `app/` — Streamlit frontend(s).

## References

- [Segment Anything (Kirillov et al., ICCV 2023)](https://arxiv.org/abs/2304.02643)
- [GrabCut (Rother et al., SIGGRAPH 2004)](https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/)
- [Fraunhofer PackWISE v2](https://fordatis.fraunhofer.de/handle/fordatis/463.2?locale=en)
- [Ultralytics instance segmentation documentation](https://docs.ultralytics.com/tasks/segment/)

## Demo and authors

- **Demo video:** [add link after recording]
- **Report:** [add generated PDF or manuscript link after finalization]
- **Authors:** [add contributors]
- **License:** [verify code license and third-party dependency/checkpoint conditions before public release]
