# RecycleVision — Finalization roadmap

**Status:** Core zero-shot experiment, robustness study, SAM-decoder training, YOLO training and automatic validation completed. The next phase is validation of deliverables, not another broad research expansion.

## Priority 0 — Freeze the research record (30–45 min)

- Create a Git tag `research-v2.0-validation` after committing source/config files.
- Preserve `results/packwise_validation_full`, `results/packwise_test_final`, `results/packwise_robustness_full`, `results/sam_finetune`, and `results/automatic_comparison` in offline backup/artifact storage. Do **not** put large model `.pt`/`.pth` files into Git.
- Record SHA-256 of `best.pt`, `best_decoder.pth`, and `sam_vit_b_01ec64.pth`; log your Python/PyTorch/Ultralytics versions and GPU.
- Run `python scripts/release_audit.py --root .` after copying in the audit script. Fix missing files or mark them as intentionally omitted.
- **Done when:** baseline metrics can be reconstructed without reading terminal history; the report uses measured numbers only.

## Priority 1 — Close automatic evaluation (1–2 hours of operator work; runtime varies)

Use `scripts/run_automatic_test.sh` from the repository root. It evaluates three already-selected systems on `test`: unadapted COCO-pretrained YOLO, PackWISE-trained YOLO, and PackWISE-trained YOLO with original SAM as mask refiner. The latter two run from one shared detector pass in `evaluate_automatic.py`.

**Important:** The PackWISE test split was used for an earlier guided benchmark. Disclose the new experiments as *post-hoc test analyses*, not an entirely untouched confirmation of the overall project. Do not choose confidence thresholds or checkpoints using these results.

**Done when:** each output has `summary.json`, `per_image.csv`, and `config.split == 'test'`, and comparisons preserve automatic F1 vs guided IoU as distinct metrics.

## Priority 2 — Curate an evidence-backed failure gallery (2–3 hours)

Choose 6–8 total examples, each showing **original image / ground-truth mask / model A / model B**, preferably a zoomed crop and small IoU label. Use matched IDs to avoid presenting different objects as a pair.

Suggested examples from prior analysis (verify visually):

- Fine-tuning SAM helps: image 3 / annotation 42; image 152 / annotation 1760.
- Fine-tuning SAM hurts: image 219 / annotation 2721; image 345 / annotation 4225.
- Hybrid helps: images 317 or 53; hybrid hurts: images 316 or 345.
- Prompt robustness: image 210 / annotation 2592 (shift 20%).

**Do not assign a physical reason for a failure from IoU alone.** Note what the displayed mask actually does (omits object, merges neighbors, fragments, includes background). Use a neutral caption for each image.

**Done when:** the gallery is legible at slide size and includes object/image IDs, a reference mask, methods, and objective score where applicable.

## Priority 3 — Polish a single local Streamlit demo (2–4 hours)

Build or consolidate these views using existing modules; do not start a new backend:

1. **Explore (guided):** uploaded/PackWISE image, reference box or manually drawn box, SAM/GrabCut/fine-tuned SAM, mask overlay.
2. **Auto segmentation:** trained YOLO (default), optional YOLO→SAM refinement, confidence threshold, execution time.
3. **Results:** measured validation/test tables + robustness curve + error gallery; methodology note *oracle box vs automatic*.
4. **About:** reproducibility, hardware, limitations, licenses and academic scope.

Caching: load each checkpoint once per session; cache read-only benchmark results; avoid running SAM on every page rerender. If SAM is unavailable, show precomputed outputs and clear fallback text.

**Done when:** another student can launch the app from the README and run a prepared example without editing Python source.

## Priority 4 — Reproducible portfolio release (1–2 hours)

- Provide `README.md` with an overview GIF/screenshot, figures, installation, data download link, exact CLI, reported results, license terms, failure notes and scope.
- Run unit tests (`pytest -q`), Ruff (`ruff check .`, fixing or excluding legacy notebook artifacts as appropriate) and app startup.
- Check no datasets, model weights, virtual environments, API keys or temporary caches are committed.
- Create GitHub release `v1.0.0` and a 60–90 second screencast **after local verification**.

**Done when:** clone → environment → dataset placement → reproducible inference and report instructions are self-contained.

## Priority 5 — Professor report and presentation (2–3 hours)

- Edit `docs/RAPPORT_ACADEMIQUE_FR.md` and the `.docx` draft. Add your names, institution, course and screenshot captions.
- Ensure the core project satisfies the original assignment **without relying on fine-tuning**.
- Show one visual classical-vs-SAM example, quantitative comparisons, prompt-robustness curve, and limits.
- Present YOLO training/fine-tuning as a separately identified extension, not the primary zero-shot protocol.
- Explain why original SAM performed better than the decoder-only fine-tuned version on validation without assuming a single causal mechanism.
- If time allows, evaluate 15–30 annotated images from a second domain (e.g. TACO) with unchanged SAM weights, and report it separately; the professor's universality requirement is stronger with cross-domain data.

**Done when:** the report can be understood independently of the code and can reproduce every numerical claim from saved records.

## Suggested realistic sequence

| Session | Work | Output |
| --- | --- | --- |
| 1 | Freeze artifacts + release audit | Research manifest |
| 2 | Run automatic test comparisons | Three test summaries |
| 3 | Failure gallery + app verification | 6–8 comparison panels |
| 4 | Documentation + screencast | Portfolio release candidate |
| 5 | Finish French report and oral slides | Academic submission |

Estimated **8–14 hours of focused work** excluding waiting for compute, environment issues and academic feedback. If a deadline is near, skip selective hybrid, retraining, cloud deployment, and external domain; do **not** skip the core zero-shot comparison or the limitations discussion.
