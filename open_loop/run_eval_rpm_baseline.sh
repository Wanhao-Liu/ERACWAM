#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  Baseline Open-Loop Evaluation — for ablation comparison
# ============================================================

CHECKPOINT="/mnt/afs/250010147/wanhao/FastWAM/runs/ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline/2026-05-26_05-06-39/checkpoints/weights/step_020000_lora.pt"
STATS=""
TASK="ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline"

EPISODE_IDS=(0 14)

EXECUTION_HORIZON=32
NUM_INFERENCE_STEPS=10
MAX_STEPS=""

DEVICE="cuda:0"
RAND_DEVICE="cpu"

SEED=42
TILED=""
USE_ATC=""
OUTPUT_DIR=""
ROTATION_ALIGNMENT="false"
QUALITY_STEERING=""
# Normal eval (no teacher-forcing)
TEACHER_FORCING=""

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

echo ">>> ${CMD[*]}"
exec "${CMD[@]}"
