# Publish RecycleVision in reviewable milestones

This directory was built from the uploaded `to_push.zip` plus the latest verified RecycleVision LaTeX manuscript. It is a **clean GitHub publication copy**, not a replacement for your local research directory.

## What we deliberately kept out of Git

- `checkpoints/`, `*.pth`, `*.pt` (model weights, including SAM ViT-B and trained YOLO)
- `data/packwise` symbolic link and source dataset photographs
- generated `data/packwise_yolo` image/label training exports
- complete `results/` image previews, caches, temporary logs, `runs/` directories

**What is included:** source code, tests, notebooks, synthetic small demo, configurations, Streamlit apps, curated experimental figures, key machine-readable benchmark CSV/JSON files, and the full editable French LaTeX report plus compiled PDF.

To reproduce research, the reader must download the original PackWISE dataset and appropriate pretrained checkpoints. See `README.md` for setup.

## Create a GitHub repository

1. Visit https://github.com/new
2. Name it `RecycleVision` (or another name).
3. Leave it **empty**. Do not create a README, license, or `.gitignore` on GitHub.
4. Extract the `RecycleVision_GitHub_Ready.zip` archive somewhere **outside** the existing project folder.

## Publish one milestone at a time

```bash
cd ~/Desktop/RecycleVision_GitHub_Ready
git config --global user.name "YOUR REAL NAME"
git config --global user.email "YOUR REAL GITHUB EMAIL"

bash publish_recyclevision_staged.sh init "https://github.com/YOUR_USERNAME/RecycleVision.git"

# These are separate real commits, each pushed immediately.
bash publish_recyclevision_staged.sh next
bash publish_recyclevision_staged.sh next

# Review:
bash publish_recyclevision_staged.sh status

# You can run the next step another day or after review.
bash publish_recyclevision_staged.sh next
```

For a single sitting with individual commits/pushes:

```bash
bash publish_recyclevision_staged.sh all
```

To preview the order:

```bash
bash publish_recyclevision_staged.sh plan
```

The script records progress under `.git/` and does not invent old dates, sleep between commits, or rewrite history. **Do not use `GIT_AUTHOR_DATE`/`GIT_COMMITTER_DATE` to manufacture project age.**

## Stage breakdown

1. Foundation — packaging, READMEs, project methods.
2. COCO preprocessing and OpenCV baselines.
3. Original SAM guided segmentation, benchmark scripts.
4. Prompt robustness and error analysis.
5. SAM decoder adaptation, paired comparison.
6. YOLO training, dataset conversion.
7. Automatic YOLO and YOLO→SAM evaluation.
8. Streamlit interface and tests.
9. Curated plots and machine-readable experimental measurements.
10. French manuscript, figures, and study documentation.

## Checks before publishing

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,coco,app]"
pytest -q tests/test_metrics.py tests/test_geometry.py tests/test_coco_masks.py tests/test_classical.py

# After publishing:
git log --oneline -10
git remote -v
git status
git ls-files | grep -E '\.(pth|pt|ckpt)$' && echo "ERROR: checkpoint tracked"
```

Do not upload proprietary or sensitive imagery. Original PackWISE dataset licensing and third-party model licenses apply separately to the repository's MIT source-code license.

## Multi-author project

Git author information reflects **who actually makes each commit**. The README credits the full project team:
- Achraf ZAHID
- Yahya SAHNOUN
- Khalid ABOUELFARAJ
- Mohamed Amine EL ARBANI

Do not use `Co-authored-by` trailers unless the named teammate actually contributed to that particular commit.
