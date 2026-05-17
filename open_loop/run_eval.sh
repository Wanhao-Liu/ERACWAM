#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  ERCP Open-Loop Evaluation — Edit this section only
# ============================================================

# --- Checkpoint ---
CHECKPOINT="runs/ercp_idm_2cam224_1e-4/2026-05-16_17-34-51/checkpoints/weights/step_008000.pt"
# STATS 留空则自动推断（checkpoint 同级 run 目录下的 dataset_stats.json）
STATS=""

# --- Task config (hydra override) ---
TASK="ercp_idm_2cam224_1e-4"

# --- Episodes to evaluate ---
# 支持多种写法:
#   EPISODE_IDS=(0 1 2 5 10)       # 指定具体 episode
#   EPISODE_IDS=($(seq 0 29))      # 连续范围 0~29
#   EPISODE_IDS=($(seq 0 2 20))    # 步长为2: 0,2,4,...,20
#   Val：[14, 22, 36, 41, 97, 113, 136, 139, 141, 163, 175, 194, 237, 275, 288]
EPISODE_IDS=(14 22)

# --- Inference settings ---
EXECUTION_HORIZON=4    # open-loop 每次预测执行多少步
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
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

TOTAL=${#EPISODE_IDS[@]}
echo "=== Batch eval: ${TOTAL} episodes ==="

FAIL_COUNT=0
FAIL_LIST=()

for i in "${!EPISODE_IDS[@]}"; do
    EP=${EPISODE_IDS[$i]}
    IDX=$((i + 1))
    echo ""
    echo "=========================================="
    echo "  Episode ${EP}  (${IDX}/${TOTAL})"
    echo "=========================================="

    CMD=(
        python open_loop/eval_ercp_open_loop.py
        --checkpoint "$CHECKPOINT"
        --episode-id "$EP"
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
    if "${CMD[@]}"; then
        echo "--- Episode ${EP} done ---"
    else
        echo "*** Episode ${EP} FAILED (exit code $?) ***"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAIL_LIST+=("$EP")
    fi
done

echo ""
echo "=========================================="
echo "  Batch complete: ${TOTAL} episodes"
if [[ $FAIL_COUNT -eq 0 ]]; then
    echo "  All passed"
else
    echo "  Failed: ${FAIL_COUNT}  (episodes: ${FAIL_LIST[*]})"
fi
echo "=========================================="
