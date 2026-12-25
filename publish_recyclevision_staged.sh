#!/usr/bin/env bash
# RecycleVision — faithful staged GitHub publication.
# Publishes an existing project in meaningful reviewable commits.
# Does NOT backdate commits, manufacture contribution dates, or force-push.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

usage() {
  cat <<'HELP'
RecycleVision staged Git publisher

FIRST: Create an EMPTY GitHub repository (without README/license/.gitignore).
Then in the extracted GitHub-ready project folder:

  bash publish_recyclevision_staged.sh init "git@github.com:achrafzahid/recyclevision.git"
  bash publish_recyclevision_staged.sh status
  bash publish_recyclevision_staged.sh next      # commits & pushes ONE stage
  bash publish_recyclevision_staged.sh next      # another milestone, whenever ready

Or publish all stages now, each with its own real commit and push:
  bash publish_recyclevision_staged.sh all

Other:
  bash publish_recyclevision_staged.sh plan
  bash publish_recyclevision_staged.sh status

Every commit uses your genuine Git author identity and current timestamp.
The script never changes timestamps and never force-pushes.
HELP
}

STAGE_NAMES=(
  "foundation: configure package, environment and research scope"
  "data: integrate COCO annotations and classical image segmentation"
  "sam: add zero-shot guided inference and baseline evaluation"
  "research: benchmark prompt robustness and analyze failures"
  "transfer: adapt SAM decoder and compare guided checkpoints"
  "training: prepare PackWISE labels and train YOLO instance segmentation"
  "hybrid: evaluate automatic YOLO and YOLO-to-SAM pipelines"
  "app: expose interactive demos and CPU validation tests"
  "evidence: publish reproducible metrics and curated result figures"
  "report: publish French LaTeX manuscript and academic documentation"
)
COUNT="${#STAGE_NAMES[@]}"

# Stage only intentional, public-safe paths. Never "git add ." or "git add -A" from root.
add_path() {
  local path
  for path in "$@"; do
    if [[ -e "$path" || -L "$path" ]]; then
      git add -A -- "$path"
    fi
  done
}
stage_paths() {
  local index="$1"
  case "$index" in
    0) add_path .gitignore README.md LICENSE Makefile Dockerfile \
         pyproject.toml requirements-extra.txt START_HERE.md \
         configs/benchmark.example.yaml docs/roadmap.md \
         docs/data.md docs/troubleshooting.md docs/PROJECT_STATE.md ;;
    1) add_path src/recyclevision/__init__.py \
         src/recyclevision/data src/recyclevision/geometry.py \
         src/recyclevision/segmentation/__init__.py \
         src/recyclevision/segmentation/classical.py \
         src/recyclevision/visualization.py \
         scripts/inspect_dataset.py scripts/make_synthetic_demo.py \
         data/.gitkeep data/demo tests/test_classical.py \
         tests/test_coco_masks.py tests/test_geometry.py \
         notebooks/01_dataset_exploration.ipynb docs/methodology.md ;;
    2) add_path src/recyclevision/segmentation/sam_engine.py \
         src/recyclevision/evaluation/__init__.py \
         src/recyclevision/evaluation/metrics.py \
         src/recyclevision/evaluation/benchmark.py \
         scripts/first_packwise_run.py scripts/batch_packwise_val.py \
         scripts/plot_results.py scripts/analyze_packwise_results.py \
         notebooks/02_guided_segmentation.ipynb \
         tests/test_metrics.py tests/test_sam_adapter_mock.py \
         docs/RESULTS_BEFORE_FINETUNING.md ;;
    3) add_path scripts/robustness_packwise.py scripts/run_robustness.py \
         scripts/inspect_robustness_failures.py \
         notebooks/03_results_analysis.ipynb \
         docs/EXPERIMENT_PLAN.md ;;
    4) add_path scripts/rv_transfer_common.py scripts/train_sam_decoder.py \
         scripts/evaluate_sam_decoder.py scripts/compare_guided_models.py \
         notebooks/Transfer_Learning_Research.ipynb \
         tests/test_decoder_training.py tests/test_extension_math.py ;;
    5) add_path scripts/export_packwise_yolo.py scripts/train_yolo_seg.py ;;
    6) add_path src/recyclevision/evaluation/automatic.py \
         src/recyclevision/evaluation/matching.py \
         scripts/evaluate_automatic.py scripts/run_automatic_test.sh \
         scripts/summarize_automatic_test.py \
         notebooks/04_colab_starter.ipynb \
         tests/test_automatic_matching.py ;;
    7) add_path app/ docs/deployment.md tests/test_integration.py \
         scripts/release_audit.py tests/test_release_scripts.py \
         .github/workflows/tests.yml ;;
    8) add_path figures/ docs/evidence/ ;;
    9) add_path report/ docs/PORTFOLIO_README_EN.md \
         docs/RAPPORT_ACADEMIQUE_FR.md docs/PROFESSOR_PRESENTATION_OUTLINE.md \
         docs/FINALIZATION_ROADMAP.md docs/report_template.md \
         publish_recyclevision_staged.sh docs/PUBLISHING_GUIDE.md ;;
    *) echo "Unknown stage: $index" >&2; return 2 ;;
  esac
}
require_git() {
  git rev-parse --is-inside-work-tree >/dev/null 2>&1 ||
    { echo "Run init before publishing." >&2; exit 2; }
}
current_stage() {
  local idx
  idx="$(git config --local --get recyclevision.publishstage 2>/dev/null || true)"
  [[ "$idx" =~ ^[0-9]+$ ]] || idx=0
  echo "$idx"
}
check_safety() {
  local staged filesize
  # Check only filenames, not the content of tracked source code.
  while IFS= read -r -d '' staged; do
    case "$staged" in
      data/demo/*|data/.gitkeep|docs/evidence/*|*) : ;;
    esac
    if [[ "$staged" =~ (^|/)(\.env|id_rsa|id_ed25519|\.venv)(/|$)|\.(pt|pth|onnx|engine|ckpt|pem|key)$ ]] ||
        [[ "$staged" == checkpoints/* ]] ||
        [[ "$staged" == runs/* ]] ||
        [[ "$staged" == results/* ]] ||
        [[ "$staged" == data/packwise* ]]; then
      echo "BLOCKED: unexpected dataset, checkpoint, run or secret: $staged" >&2
      return 1
    fi
    if [[ -f "$staged" ]]; then
      filesize="$(wc -c < "$staged")"
      if (( filesize > 25000000 )); then
        echo "BLOCKED: file larger than 25 MB: $staged" >&2
        return 1
      fi
    fi
  done < <(git diff --cached --name-only -z)
}
push_main() {
  echo "+ git push -u origin main"
  git push -u origin main
}
do_next() {
  require_git
  local i
  i="$(current_stage)"
  if (( i >= COUNT )); then
    echo "All ${COUNT} milestones are complete."
    return 0
  fi
  if [[ -n "$(git diff --cached --name-only)" ]]; then
    echo "Your Git index has staged changes. Commit or unstage them first." >&2
    return 3
  fi
  # If an earlier push failed, retry it before creating a new commit.
  if git rev-parse --verify HEAD >/dev/null 2>&1; then
    push_main
  fi
  echo
  echo "[$((i+1))/${COUNT}] ${STAGE_NAMES[i]}"
  stage_paths "$i"
  check_safety
  if git diff --cached --quiet; then
    echo "No new files for this milestone; skipping empty commit."
  else
    echo "Files staged:"
    git diff --cached --stat
    git commit -m "${STAGE_NAMES[i]}"
    push_main
  fi
  git config --local recyclevision.publishstage "$((i+1))"
  echo "Milestone completed: $((i+1))/${COUNT}"
  echo "Run 'bash publish_recyclevision_staged.sh next' for the next milestone."
}
do_init() {
  command -v git >/dev/null || { echo "git not found"; exit 2; }
  local url="${1:-}"
  if [[ -z "$url" || "$url" == *YOUR_USERNAME* || "$url" == *"<"* ]]; then
    echo 'Replace the placeholder with your actual empty GitHub repository URL.' >&2
    echo 'Example: bash publish_recyclevision_staged.sh init "https://github.com/your-account/RecycleVision.git"' >&2
    exit 2
  fi
  git config --global --get user.name >/dev/null 2>&1 ||
    { echo 'Set your real identity: git config --global user.name "Your Name"' >&2; exit 2; }
  git config --global --get user.email >/dev/null 2>&1 ||
    { echo 'Set your email: git config --global user.email "you@example.com"' >&2; exit 2; }
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    if git rev-parse --verify HEAD >/dev/null 2>&1; then
      echo "Existing commit history detected. Use a NEW clean checkout for staged publication." >&2
      exit 3
    fi
  else
    git init -b main
  fi
  git branch -M main
  if git remote get-url origin >/dev/null 2>&1; then
    local current
    current="$(git remote get-url origin)"
    if [[ "$current" != "$url" ]]; then
      echo "Existing remote origin points to: $current. Refusing to replace it." >&2
      exit 3
    fi
  else
    git remote add origin "$url"
  fi
  git config --local recyclevision.publishstage 0
  echo "Initialized for truthful staged publishing, 10 milestones."
  echo "Remote origin: $url"
  echo "Next: bash publish_recyclevision_staged.sh next"
}
do_status() {
  require_git
  local i
  i="$(current_stage)"
  echo "Published stages (local record): $i / $COUNT"
  git remote -v
  echo
  git log --oneline --max-count=12 2>/dev/null || true
  echo
  git status --short
}
command="${1:-help}"
case "$command" in
  help|-h|--help) usage ;;
  init) do_init "${2:-}" ;;
  plan) for i in "${!STAGE_NAMES[@]}"; do
           printf '%2d. %s\n' "$((i+1))" "${STAGE_NAMES[i]}"
         done ;;
  next) do_next ;;
  all) require_git
       while (( $(current_stage) < COUNT )); do do_next; done ;;
  status) do_status ;;
  *) usage; exit 2 ;;
esac
