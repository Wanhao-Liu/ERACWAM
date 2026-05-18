#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  ERCP Open-Loop Evaluation — Edit this section only
# ============================================================

# --- Checkpoint ---
CHECKPOINT="runs/ercp_idm_2cam224_1e-4_lora_qq_overfit/2026-05-18_14-43-28/checkpoints/weights/step_001000_lora.pt"
# STATS 留空则自动推断（checkpoint 同级 run 目录下的 dataset_stats.json）
STATS=""

# --- Task config (hydra override) ---
TASK="ercp_idm_2cam224_1e-4_lora_qq_overfit"  # 任务名，通常与 checkpoint 路径中的 run 目录同名

# --- Episodes to evaluate ---
# 支持多种写法:
#   EPISODE_IDS=(0 1 2 5 10)       # 指定具体 episode
#   EPISODE_IDS=($(seq 0 29))      # 连续范围 0~29
#   EPISODE_IDS=($(seq 0 2 20))    # 步长为2: 0,2,4,...,20
#   Val：[14, 22, 36, 41, 97, 113, 136, 139, 141, 163, 175, 194, 237, 275, 288]
EPISODE_IDS=(14)

# --- Inference settings ---
EXECUTION_HORIZON=10    # open-loop 每次预测执行多少步
NUM_INFERENCE_STEPS=10  # diffusion 去噪步数
MAX_STEPS=""            # 留空=整集, 填数字=只跑前N步 (调试时设小值如 64)

# --- Device ---
DEVICE="cuda:0"
RAND_DEVICE="cpu"

# --- Other ---
SEED=42
TILED=""                # 设为 "--tiled" 启用 tiled VAE（显存不够时用）
OUTPUT_DIR=""           # 留空=自动生成路径

# ============================================================
#  Below: launch logic — normally no need to edit
#  单进程内循环：import + model 只加载一次，循环 eval 多个 episode
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

CMD=(
    python -B open_loop/eval_ercp_open_loop.py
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
[[ -n "$OUTPUT_DIR" ]]  && CMD+=(--output-dir "$OUTPUT_DIR")

echo ">>> ${CMD[*]}"
exec "${CMD[@]}"
