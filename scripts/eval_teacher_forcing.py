#!/usr/bin/env python3
"""Teacher-forcing eval: skip Stage 1 (video denoising), use GT video latents
as conditioning for Stage 2 (action denoising).

This isolates whether the bottleneck is:
  A) Stage 1 video quality (predicted video doesn't contain enough action info)
  B) Stage 2 action decoding (action model can't extract actions even from perfect video)

Usage:
    cd /mnt/afs/250010147/wanhao/FastWAM && source .venv-fastwam/bin/activate
    # Full episode (stride=32, non-overlapping):
    python -B scripts/eval_teacher_forcing.py --episode_id 14 --stride 32
    # Sparse sampling (old behavior):
    python -B scripts/eval_teacher_forcing.py --episode_id 14 --steps 0 200 400 600
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
OPEN_LOOP = REPO_ROOT / "open_loop"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(OPEN_LOOP) not in sys.path:
    sys.path.insert(0, str(OPEN_LOOP))

# ---- Defaults ----
DEFAULT_CHECKPOINT = str(REPO_ROOT / "runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/2026-05-25_15-51-42/checkpoints/weights/step_020000_lora.pt")
DEFAULT_TASK = "ercp_idm_2cam224_1e-4_lora_qq_rpm"
DEFAULT_DEVICE = "cuda:0"
DEFAULT_NUM_INFERENCE_STEPS = 10
DEFAULT_SEED = 42


def load_cfg(task):
    from hydra import compose, initialize_config_dir
    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        return compose(config_name="train", overrides=[f"task={task}"])


@torch.no_grad()
def infer_action_teacher_forced(model, gt_video_frames, sample, num_inference_steps, seed):
    """Run only Stage 2: encode GT video → action denoising.

    Args:
        model: FastWAMIDM model
        gt_video_frames: [C, T, H, W] normalized GT video tensor
        sample: dict with context, context_mask, proprio, action
        num_inference_steps: diffusion steps for action
        seed: random seed
    """
    model.eval()
    device = model.device
    dtype = model.torch_dtype

    # 1. Encode GT video frames into latents using VAE
    # gt_video_frames: [C, T, H, W] -> need [1, C, T, H, W] for VAE
    video_for_vae = gt_video_frames.unsqueeze(0).to(device=device, dtype=dtype)
    # VAE expects video as list of [C, T, H, W] tensors
    gt_latents = model._encode_video_latents(video_for_vae)  # [1, Z, Lt, Lh, Lw]

    # 2. Prepare context
    context = sample.get("context")
    context_mask = sample.get("context_mask")
    if context is not None:
        if context.ndim == 2:
            context = context.unsqueeze(0)
        context = context.to(device=device, dtype=dtype)
    if context_mask is not None:
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        context_mask = context_mask.to(device=device, dtype=torch.bool)

    proprio = sample.get("proprio")
    if proprio is not None:
        if proprio.ndim == 2:
            proprio_val = proprio[0:1].to(device=device, dtype=dtype)
        elif proprio.ndim == 1:
            proprio_val = proprio.unsqueeze(0).to(device=device, dtype=dtype)
        else:
            proprio_val = proprio.to(device=device, dtype=dtype)
        if hasattr(model, '_append_proprio_to_context') and model.proprio_dim is not None:
            context, context_mask = model._append_proprio_to_context(
                context=context, context_mask=context_mask, proprio=proprio_val
            )

    # 3. Get action horizon
    action_horizon = sample["action"].shape[0]

    # 4. Initialize random action latents
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents_action = torch.randn(
        (1, action_horizon, model.action_expert.action_dim),
        generator=generator, device="cpu", dtype=torch.float32,
    ).to(device=device, dtype=dtype)

    # 5. Run Stage 2: video_pre_cond from GT latents (timestep=0 means clean)
    timestep_video_cond = torch.zeros((1,), dtype=dtype, device=device)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))

    video_pre_cond = model.video_expert.pre_dit(
        x=gt_latents,
        timestep=timestep_video_cond,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )

    video_seq_len = int(video_pre_cond["tokens"].shape[1])
    if hasattr(model.action_expert, 'factored_action') and model.action_expert.factored_action:
        action_seq_len_for_mask = action_horizon * model.action_expert.num_actuators
    else:
        action_seq_len_for_mask = action_horizon

    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=action_seq_len_for_mask,
        video_tokens_per_frame=int(video_pre_cond["meta"]["tokens_per_frame"]),
        device=video_pre_cond["tokens"].device,
    )

    video_kv_cache = model.mot.prefill_video_cache(
        video_tokens=video_pre_cond["tokens"],
        video_freqs=video_pre_cond["freqs"],
        video_t_mod=video_pre_cond["t_mod"],
        video_context_payload={
            "context": video_pre_cond["context"],
            "mask": video_pre_cond["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )

    # SO(2) rotation
    _infer_theta_sin, _infer_theta_cos = None, None
    if model.rotation_adapter is not None:
        _infer_theta_sin, _infer_theta_cos = model.rotation_adapter.predict_angle(
            video_pre_cond["tokens"]
        )

    # 6. Action denoising loop (Stage 2)
    infer_timesteps, infer_deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=num_inference_steps,
        device=device,
        dtype=latents_action.dtype,
    )
    for step_t, step_delta in zip(infer_timesteps, infer_deltas):
        timestep_action = step_t.unsqueeze(0).to(dtype=latents_action.dtype, device=device)
        pred_action = model._predict_action_noise_with_cache(
            latents_action=latents_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        latents_action = model.infer_action_scheduler.step(pred_action, step_delta, latents_action)

    # SO(2) inverse rotation
    if model.rotation_adapter is not None:
        latents_action = model.rotation_adapter.rotate_action(
            latents_action, _infer_theta_sin, _infer_theta_cos, inverse=True
        )

    return latents_action[0].detach().cpu().float()


def main():
    import json
    from eval_ercp_open_loop_rpm import (
        build_model, data_config_node, infer_stats_path,
        DirectEpisodeReader, infer_action_chunk, read_episode_dataframe,
        read_tasks,
    )

    parser = argparse.ArgumentParser(description="Teacher-forcing vs Normal eval")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--episode_id", type=int, default=14)
    parser.add_argument("--stride", type=int, default=32,
                        help="Stride between eval windows (32=non-overlapping)")
    parser.add_argument("--steps", type=int, nargs="*", default=None,
                        help="Explicit steps to eval (overrides --stride)")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--num_inference_steps", type=int, default=DEFAULT_NUM_INFERENCE_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    cfg = load_cfg(args.task)
    checkpoint_path = Path(args.checkpoint)

    print("Building model...")
    model = build_model(cfg, checkpoint_path, args.device)

    data_cfg = data_config_node(cfg)
    stats_path = infer_stats_path(checkpoint_path, explicit_stats=None)
    dataset_dir = Path(data_cfg.dataset_dirs[0])
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    tasks = read_tasks(dataset_dir)
    df = read_episode_dataframe(dataset_dir, info, args.episode_id)

    reader = DirectEpisodeReader(
        data_cfg=data_cfg, stats_path=stats_path,
        dataset_dir=dataset_dir, info=info, df=df, tasks=tasks, episode_id=args.episode_id,
    )

    # Determine test steps
    num_frames = len(df)
    if args.steps is not None:
        test_steps = [s for s in args.steps if s < num_frames - 32]
    else:
        test_steps = list(range(0, num_frames - 32, args.stride))

    print(f"Episode {args.episode_id}: {num_frames} frames, {len(test_steps)} windows (stride={args.stride})")

    # Accumulators
    all_mae_tf = []
    all_mae_normal = []
    all_ratio_tf = []
    all_ratio_normal = []
    all_per_act_mae_tf = []  # each entry: [3]
    all_per_act_mae_normal = []
    burst_mae_tf = []
    burst_mae_normal = []
    burst_ratio_tf = []
    burst_ratio_normal = []
    idle_mae_tf = []
    idle_mae_normal = []
    idle_ratio_tf = []
    idle_ratio_normal = []

    print(f"\n{'='*70}")
    print("TEACHER-FORCING vs NORMAL EVAL — full episode")
    print(f"{'='*70}")

    t_total = time.perf_counter()
    for i, step in enumerate(test_steps):
        sample = reader.get(step)
        gt_video = sample["video"]
        gt_action = sample["action"]
        T_action = gt_action.shape[0]
        gt_mag = gt_action.abs().sum(dim=-1)
        action_std = gt_mag.std().item()
        is_burst = action_std > 0.05

        # Teacher-forced inference
        pred_tf = infer_action_teacher_forced(
            model=model,
            gt_video_frames=gt_video,
            sample=sample,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
        )

        # Normal inference
        pred_normal, _ = infer_action_chunk(
            model=model,
            sample=sample,
            action_horizon=T_action,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            rand_device="cpu",
            tiled=False,
        )

        # Metrics
        mae_tf = (pred_tf - gt_action).abs().mean().item()
        mae_normal = (pred_normal - gt_action).abs().mean().item()
        pred_tf_mag = pred_tf.abs().sum(dim=-1).sum().item()
        pred_normal_mag = pred_normal.abs().sum(dim=-1).sum().item()
        gt_motion = gt_mag.sum().item()
        ratio_tf = pred_tf_mag / max(gt_motion, 1e-6)
        ratio_normal = pred_normal_mag / max(gt_motion, 1e-6)

        # Per-actuator MAE [3]
        per_act_mae_tf = (pred_tf - gt_action).abs().mean(dim=0).numpy()  # [3]
        per_act_mae_normal = (pred_normal - gt_action).abs().mean(dim=0).numpy()

        # Accumulate
        all_mae_tf.append(mae_tf)
        all_mae_normal.append(mae_normal)
        all_ratio_tf.append(ratio_tf)
        all_ratio_normal.append(ratio_normal)
        all_per_act_mae_tf.append(per_act_mae_tf)
        all_per_act_mae_normal.append(per_act_mae_normal)

        if is_burst:
            burst_mae_tf.append(mae_tf)
            burst_mae_normal.append(mae_normal)
            burst_ratio_tf.append(ratio_tf)
            burst_ratio_normal.append(ratio_normal)
        else:
            idle_mae_tf.append(mae_tf)
            idle_mae_normal.append(mae_normal)
            idle_ratio_tf.append(ratio_tf)
            idle_ratio_normal.append(ratio_normal)

        # Progress (every 10 windows)
        if (i + 1) % 10 == 0 or i == len(test_steps) - 1:
            elapsed = time.perf_counter() - t_total
            eta = elapsed / (i + 1) * (len(test_steps) - i - 1)
            tag = "BURST" if is_burst else "IDLE"
            print(f"  [{i+1}/{len(test_steps)}] step={step} [{tag}] "
                  f"MAE: TF={mae_tf:.4f} N={mae_normal:.4f} "
                  f"ratio: TF={ratio_tf:.3f} N={ratio_normal:.3f} "
                  f"(ETA {eta:.0f}s)")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"Total windows: {len(test_steps)} (burst={len(burst_mae_tf)}, idle={len(idle_mae_tf)})")
    print(f"\n--- Overall ---")
    print(f"  MAE:   TF={np.mean(all_mae_tf):.4f}  Normal={np.mean(all_mae_normal):.4f}  "
          f"Improvement={( 1 - np.mean(all_mae_tf)/np.mean(all_mae_normal))*100:.1f}%")
    print(f"  Ratio: TF={np.mean(all_ratio_tf):.3f}  Normal={np.mean(all_ratio_normal):.3f}")

    if burst_mae_tf:
        print(f"\n--- Burst windows ({len(burst_mae_tf)}) ---")
        print(f"  MAE:   TF={np.mean(burst_mae_tf):.4f}  Normal={np.mean(burst_mae_normal):.4f}  "
              f"Improvement={( 1 - np.mean(burst_mae_tf)/np.mean(burst_mae_normal))*100:.1f}%")
        print(f"  Ratio: TF={np.mean(burst_ratio_tf):.3f}  Normal={np.mean(burst_ratio_normal):.3f}")

    if idle_mae_tf:
        print(f"\n--- Idle windows ({len(idle_mae_tf)}) ---")
        print(f"  MAE:   TF={np.mean(idle_mae_tf):.4f}  Normal={np.mean(idle_mae_normal):.4f}  "
              f"Improvement={( 1 - np.mean(idle_mae_tf)/np.mean(idle_mae_normal))*100:.1f}%")
        print(f"  Ratio: TF={np.mean(idle_ratio_tf):.3f}  Normal={np.mean(idle_ratio_normal):.3f}")

    # Per-actuator
    per_act_tf = np.mean(all_per_act_mae_tf, axis=0)
    per_act_normal = np.mean(all_per_act_mae_normal, axis=0)
    print(f"\n--- Per-actuator MAE ---")
    for j, name in enumerate(["m2(roller)", "m3(artic)", "m4(artic)"]):
        print(f"  {name}: TF={per_act_tf[j]:.4f}  Normal={per_act_normal[j]:.4f}  "
              f"Improvement={( 1 - per_act_tf[j]/per_act_normal[j])*100:.1f}%")

    total_time = time.perf_counter() - t_total
    print(f"\nTotal time: {total_time:.1f}s ({total_time/len(test_steps):.2f}s/window)")

    print(f"\n{'='*70}")
    print("INTERPRETATION:")
    print("- Large TF improvement → bottleneck is Stage 1 video quality")
    print("- Small TF improvement → bottleneck is Stage 2 action decoding")
    print("- Ratio < 1.0 → model under-predicts motion amplitude")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
