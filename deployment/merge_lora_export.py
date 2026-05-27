#!/usr/bin/env python3
"""Merge LoRA weights into base model and export a single checkpoint.

This avoids inject+merge overhead at every startup.

Usage:
    cd /mnt/afs/250010147/wanhao/FastWAM && source .venv-fastwam/bin/activate
    python deployment/merge_lora_export.py \
        --checkpoint runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/2026-05-25_15-51-42/checkpoints/weights/step_025000_lora.pt \
        --task ercp_idm_2cam224_1e-4_lora_qq_rpm \
        --output deployment/merged_model.pt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
OPEN_LOOP = REPO_ROOT / "open_loop"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(OPEN_LOOP) not in sys.path:
    sys.path.insert(0, str(OPEN_LOOP))


def infer_factored_action_from_task(task: str) -> bool:
    return not str(task).endswith("_baseline")


def infer_step_from_checkpoint_path(checkpoint_path: str | Path) -> int | None:
    match = re.search(r"step[_-](\d+)", Path(checkpoint_path).stem)
    if match is None:
        return None
    return int(match.group(1))


def build_export_payload(
    *,
    model,
    stats: dict,
    checkpoint_path: str | Path,
    task: str,
    step: int | None,
) -> dict:
    payload = {
        "mot": model.mot.state_dict(),
        "dataset_stats": stats,
        "metadata": {
            "task": str(task),
            "source_checkpoint": str(checkpoint_path),
            "factored_action": infer_factored_action_from_task(task),
            "step": step,
        },
    }
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None:
        payload["proprio_encoder"] = proprio_encoder.state_dict()
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", default="ercp_idm_2cam224_1e-4_lora_qq_rpm")
    parser.add_argument("--output", default="deployment/merged_model.pt")
    parser.add_argument("--device", default="cpu", help="Device for merge (cpu is fine)")
    args = parser.parse_args()

    from eval_ercp_open_loop_rpm import build_model
    from hydra import compose, initialize_config_dir

    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={args.task}"])

    # build_model already calls merge_lora internally
    print("Building and merging model...")
    model = build_model(cfg, Path(args.checkpoint), args.device)

    run_dir = Path(args.checkpoint).parents[2]  # up from weights/ -> checkpoints/ -> run_dir/
    stats_path = run_dir / "dataset_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"dataset_stats.json not found next to checkpoint run: {stats_path}")
    stats = json.loads(stats_path.read_text())
    print(f"Including dataset_stats from {stats_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = build_export_payload(
        model=model,
        stats=stats,
        checkpoint_path=Path(args.checkpoint),
        task=args.task,
        step=infer_step_from_checkpoint_path(args.checkpoint),
    )

    print(f"Saving merged model to {output_path} ...")
    torch.save(payload, str(output_path))
    size_gb = output_path.stat().st_size / 1e9
    print(f"Done. Size: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
