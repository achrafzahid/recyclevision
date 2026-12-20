# ♻️ RecycleVision

**Industrial waste instance segmentation — from zero-shot foundation models to automatic perception.**

**Authors:** Achraf ZAHID · Yahya SAHNOUN · Khalid ABOUELFARAJ · Mohamed Amine EL ARBANI  
**Supervisor:** Pr. ABOUTABIT · ENSA Khouribga · Sultan Moulay Slimane University

RecycleVision is a reproducible computer-vision research project using the **PackWISE v2** recycling-conveyor dataset. It evaluates conventional OpenCV segmentation, zero-shot **Segment Anything Model (SAM ViT-B)**, decoder-only SAM fine-tuning, YOLO11n-seg trained for waste-object discovery, and a hybrid YOLO→SAM segmentation pipeline.

> **Two different tasks are reported separately.** Guided segmentation receives **ground-truth object boxes**; automatic segmentation detects objects itself. Mean mask IoU in the first task is **not** directly comparable to automatic instance F1 or mAP in the second.

## Results at a glance

### Reference-box guided segmentation
| Model | Validation mean IoU | Test mean IoU |
|:--|--:|--:|
| GrabCut | 0.7466 | 0.7458 |
| SAM ViT-B, zero-shot | **0.9091** | **0.9056** |
| SAM, decoder fine-tuned | 0.8843 | Not evaluated in the original paired comparison |

Validation: 241 selected reference-box-guided objects in 84 images. Test: 247 selected objects in 84 images. Decoder-only adaptation was **not** beneficial on average under this protocol.

### Automatic class-agnostic instance segmentation
| Model / pipeline | Validation F1 @ mask IoU 0.5 | Post-hoc test F1 | Median test image latency |
|:--|--:|--:|--:|
| COCO-pretrained YOLO11n-seg (unadapted) | 0.1061 | 0.1038 | 8.71 ms |
| PackWISE-trained YOLO11n-seg | 0.7731 | 0.7821 | 9.40 ms |
| PackWISE-trained YOLO boxes → zero-shot SAM masks | **0.7783** | **0.7889** | 508.27 ms |

The automatic test runs are marked *post-hoc*: this dataset had already been examined for guided experiments. The hybrid makes a modest accuracy gain but its observed latency is much higher on the RTX 4060 Laptop GPU.

### Robustness of SAM to imperfect box prompts
At 20% perturbation of each side relative to the original box dimensions, the mean validation IoU was **0.8494** (expanded), **0.5579** (shifted), and **0.3407** (shrunken), against a **0.9091** reference-box baseline.

## Visual evidence

![Validation IoU by model](figures/guided_models_validation.png)

![YOLO validation prediction montage](figures/yolo_validation_predictions.png)

More figures and machine-readable tables are stored under [`figures/`](figures/) and [`docs/evidence/`](docs/evidence/). See the [French academic report](report/RecycleVision_Report.pdf) (full LaTeX source in [`report/latex/`](report/latex/)).

## Repository map

```text
app/                 Streamlit demos
src/recyclevision/   COCO data, SAM/OpenCV engines, benchmarking and visualization
scripts/             Guided, robustness, adaptation and automatic experiments
notebooks/           Dataset exploration, inference and transfer-learning notebooks
tests/               Unit and integration tests
configs/             Example benchmark configuration
figures/             Curated result figures
docs/evidence/       Small reproducible experimental CSV/JSON summaries
report/latex/        Eight-chapter editable LaTeX research manuscript
report/RecycleVision_Report.pdf
```

## Setup

Python 3.10–3.12 and CUDA-capable NVIDIA GPU recommended for SAM training/inference.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[app,dev,coco,notebooks]"
pip install -r requirements-extra.txt

# Install a compatible PyTorch build and official SAM separately:
# https://pytorch.org/get-started/locally/
pip install git+https://github.com/facebookresearch/segment-anything.git
pytest -q
```

Download [PackWISE v2](https://fordatis.fraunhofer.de/handle/fordatis/463.2) yourself, and place its `train/`, `val/`, `test/`, and `*.json` splits under `data/packwise/`. Do **not** redistribute the dataset or model weights via this repository. Download the official SAM ViT-B checkpoint to `checkpoints/sam_vit_b_01ec64.pth`.

```bash
# CPU / synthetic fixture:
python scripts/make_synthetic_demo.py
python scripts/inspect_dataset.py --root data/demo

# Interactive application
streamlit run app/main.py

# Experiments: inspect each --help for flags and correct local paths
python scripts/batch_packwise_val.py --help
python scripts/train_sam_decoder.py --help
python scripts/train_yolo_seg.py --help
python scripts/evaluate_automatic.py --help
```

A measured research-state summary is in [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md). Publication steps are in [`docs/PUBLISHING_GUIDE.md`](docs/PUBLISHING_GUIDE.md). The report LaTeX build lives in `report/latex/build.sh`.

## Research principles and limitations

- **Zero-shot** means that the original SAM ViT-B checkpoint is used without PackWISE-specific retraining in the primary experiment.
- GrabCut and SAM receive identical *reference* boxes in the guided experiment. This protocol measures segmentation, **not detection**.
- YOLO is a class-agnostic **waste-object** detector and mask predictor; it does **not** classify recycling material type.
- Automatic instance evaluation uses one-to-one mask matching at IoU 0.5, with misses included in the reported mean GT-best-mask IoU; this is not mAP.
- Images from conveyor acquisition sessions can be correlated across dataset splits. A separate facility/domain would test transfer more rigorously.
- Times are measurements of the implemented pipelines on the reported hardware, not guaranteed real-time industrial throughput.

## Documentation

- [Full French research report](report/RecycleVision_Report.pdf)
- [Methodology](docs/methodology.md)
- [System and experimental state](docs/PROJECT_STATE.md)
- [Experimental metrics](docs/evidence/)
- [Tests](tests/)

## Credits

PackWISE dataset authors and maintainers, Meta's Segment Anything project, and Ultralytics. See the academic manuscript for research citations. Attribution and license obligations for third-party software, models and datasets must be respected.
