#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  Ours Teacher-Forcing Eval — isolate Action DiT with metadata
# ============================================================

CHECKPOINT="/mnt/afs/250010147/wanhao/FastWAM/runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/2026-05-25_15-51-42/checkpoints/weights/step_020000_lora.pt"
TASK="ercp_idm_2cam224_1e-4_lora_qq_rpm"
EPISODE_IDS=(0 14)
EXECUTION_HORIZON=32
NUM_INFERENCE_STEPS=10
DEVICE="cuda:0"
RAND_DEVICE="cpu"
SEED=42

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
    --teacher-forcing
    "task=${TASK}"
    "model.rotation_alignment.enabled=false"
    "data.train.metadata_conditioning=true"
    "data.val.metadata_conditioning=true"
)

echo ">>> ${CMD[*]}"
exec "${CMD[@]}"
