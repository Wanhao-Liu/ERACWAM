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

    # Save merged MoT state dict
    mot_sd = model.mot.state_dict()

    # Also save dataset stats alongside
    run_dir = Path(args.checkpoint).parents[2]  # up from weights/ -> checkpoints/ -> run_dir/
    stats_path = run_dir / "dataset_stats.json"
    stats = None
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        print(f"Including dataset_stats from {stats_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"mot": mot_sd}
    if stats is not None:
        payload["dataset_stats"] = stats

    print(f"Saving merged model to {output_path} ...")
    torch.save(payload, str(output_path))
    size_gb = output_path.stat().st_size / 1e9
    print(f"Done. Size: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
