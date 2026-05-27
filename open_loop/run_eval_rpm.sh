#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  ERCP Open-Loop Evaluation — RPM action semantics
# ============================================================

# --- Checkpoint ---
CHECKPOINT="/mnt/afs/250010147/wanhao/FastWAM/runs/ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm/2026-05-27_04-51-35/checkpoints/weights/step_002000_lora.pt"
STATS=""
# --- Task config (hydra override) ---
TASK="ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm"

# --- Episodes to evaluate ---
EPISODE_IDS=(0) 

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
USE_ATC=""
OUTPUT_DIR=""
# "true" for SO(2) checkpoints, "false" for baseline checkpoints, empty to use config default.
ROTATION_ALIGNMENT="false"
QUALITY_STEERING="true"
# Set to "--teacher-forcing" to use GT video (skip Stage 1, isolate Action DiT)
TEACHER_FORCING="--teacher-forcing"
# Oracle anchor alpha: 0.0=baseline(pure noise), 0.3=AGRF validation, 1.0=upper bound
ORACLE_ALPHA="0.0"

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
[[ -n "$ROTATION_ALIGNMENT" ]] && CMD+=("model.rotation_alignment.enabled=${ROTATION_ALIGNMENT}")
[[ -n "$QUALITY_STEERING" ]] && CMD+=("data.train.metadata_conditioning=${QUALITY_STEERING}" "data.val.metadata_conditioning=${QUALITY_STEERING}")
[[ -n "$TEACHER_FORCING" ]] && CMD+=($TEACHER_FORCING)
[[ -n "$ORACLE_ALPHA" ]]    && CMD+=(--oracle-alpha "$ORACLE_ALPHA")

echo ">>> ${CMD[*]}"
exec "${CMD[@]}"
