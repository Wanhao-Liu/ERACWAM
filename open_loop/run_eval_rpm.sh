#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  ERCP Open-Loop Evaluation — RPM action semantics
# ============================================================

# --- Checkpoint ---
CHECKPOINT="runs/ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm/2026-05-19_09-35-51/checkpoints/weights/step_002000_lora.pt"
STATS=""

# --- Task config (hydra override) ---
TASK="ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm"

# --- Episodes to evaluate ---
EPISODE_IDS=(2)

# --- Inference settings ---
EXECUTION_HORIZON=8
NUM_INFERENCE_STEPS=10
MAX_STEPS=""

# --- Device ---
DEVICE="cuda:0"
RAND_DEVICE="cpu"

# --- Other ---
SEED=42
TILED=""
USE_ATC="--use-atc"
OUTPUT_DIR=""

# ============================================================
#  Launch logic
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

CMD=(
    python -B open_loop/eval_ercp_open_loop_rpm.py
    --checkpoint "$CHECKPOINT"
    --episode-ids "${EPISODE_IDS[@]}"
    --execution-horizon "$EXECUTION_HORIZON"
    --num-inference-steps "$NUM_INFERENCE_STEPS"
    --device "$DEVICE"
    --rand-device "$RAND_DEVICE"
    --seed "$SEED"
    "task=${TASK}"
)

[[ -n "$STATS" ]]      && CMD+=(--stats "$STATS")
[[ -n "$MAX_STEPS" ]]   && CMD+=(--max-steps "$MAX_STEPS")
[[ -n "$TILED" ]]       && CMD+=($TILED)
[[ -n "$USE_ATC" ]]     && CMD+=($USE_ATC)
[[ -n "$OUTPUT_DIR" ]]  && CMD+=(--output-dir "$OUTPUT_DIR")

echo ">>> ${CMD[*]}"
exec "${CMD[@]}"
