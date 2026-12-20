# Time-budgeted development plan (after first download)

**Milestone 0: establish your environment (one session).** `pip install -e ".[app,dev,notebooks,coco]"`, `pytest -q`, synthetic dashboard. Confirm at least one preview. This is the integration smoke test.

**Milestone 1: real industrial data (one session).** Unzip PackWISE v2, run `inspect_dataset.py`, open notebook 01 on the validation split, verify COCO RLE mask overlays and bounding boxes.

**Milestone 2: zero-shot test (one session).** Install official SAM and ViT-B checkpoint, run 1 image × 2 objects with `sam grabcut box_otsu`, inspect mask shape, overlay and timings.

**Milestone 3: controlled evaluation (two sessions).** Choose baseline hyperparameters on validation only, run a fixed validation subset, generate figures, freeze protocol, then run the official held-out test split. Keep result JSON/CSV and commit code/config/plots, not raw images/checkpoints unless the license permits.

**Milestone 4: research extension (one or two sessions).** Run expand/shift/shrink prompt experiments with fixed seeds and plot IoU versus box perturbation. Review at least five genuine failures by visual inspection.

**Milestone 5: presentation (one session).** Complete `docs/report_template.md` with measured values, screenshots, hardware, model versions and limitations. Record a 60–90 second Streamlit demo. Link repository and explain why oracle prompts aren't autonomous recognition.

## Priority when deadlines are tight

1. Real dataset image + mask verification.
2. SAM vs GrabCut guided comparison on real data.
3. Actual IoU and illustrative failures.
4. Streamlit and reproducibility/tests.
5. Prompt sensitivity.
6. Automatic detection experiment.

Stop at a complete submission rather than an unfinished stretch feature.
