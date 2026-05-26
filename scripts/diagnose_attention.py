#!/usr/bin/env python3
"""Diagnose action→video attention patterns in the IDM Stage 2 (action denoising with video cache).

Hooks flash_attention to capture attention weights during inference,
then reports whether burst-timestep action tokens attend to temporally
corresponding video tokens.

Usage:
    cd /mnt/afs/250010147/wanhao/FastWAM && source .venv-fastwam/bin/activate
    python -B scripts/diagnose_attention.py
"""
import math
import sys
from pathlib import Path

import torch
import numpy as np
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
OPEN_LOOP = REPO_ROOT / "open_loop"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(OPEN_LOOP) not in sys.path:
    sys.path.insert(0, str(OPEN_LOOP))

# ---- Config ----
CHECKPOINT = str(REPO_ROOT / "runs/ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm/2026-05-25_08-03-44/checkpoints/weights/step_002000_lora.pt")
TASK = "ercp_idm_2cam224_1e-4_lora_qq_overfit_rpm"
EPISODE_ID = 0
DEVICE = "cuda:0"
NUM_INFERENCE_STEPS = 10
CAPTURE_LAYERS = [0, 14, 29]  # first, middle, last
CAPTURE_STEPS = [0, 4, 9]  # first, middle, last denoising step


def load_cfg():
    from hydra import compose, initialize_config_dir

    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        return compose(config_name="train", overrides=[f"task={TASK}"])


def dataset_cfg_for_checkpoint(cfg):
    from eval_ercp_open_loop_rpm import data_config_node, infer_stats_path

    ds_cfg = data_config_node(cfg)
    ds_cfg.pretrained_norm_stats = str(infer_stats_path(Path(CHECKPOINT), explicit_stats=None))
    return ds_cfg


def main():
    from hydra.utils import instantiate
    from eval_ercp_open_loop_rpm import build_model

    cfg = load_cfg()

    # Build model and restore checkpoint using the same path as open-loop eval.
    print("Building model...")
    model = build_model(cfg, Path(CHECKPOINT), DEVICE)

    # Load dataset and get one sample
    print(f"Loading episode {EPISODE_ID}...")
    ds_cfg = dataset_cfg_for_checkpoint(cfg)
    dataset = instantiate(ds_cfg)
    sample = dataset[EPISODE_ID]

    # Get GT actions for burst identification
    actions_gt = sample["action"]  # [T, action_dim]
    T_action = actions_gt.shape[0]
    K = 3  # num_actuators
    print(f"  GT actions: {actions_gt.shape}")

    # Identify burst vs idle timesteps
    action_mag = actions_gt.abs().sum(dim=-1)  # [T]
    threshold = action_mag.max() * 0.2
    burst_mask = action_mag > threshold
    burst_ts = burst_mask.nonzero(as_tuple=True)[0].tolist()
    idle_ts = (~burst_mask).nonzero(as_tuple=True)[0].tolist()
    print(f"  Burst timesteps ({len(burst_ts)}): {burst_ts[:20]}")
    print(f"  Idle timesteps ({len(idle_ts)}): {len(idle_ts)} total")
    print(f"  Action magnitudes (first 16): {action_mag[:16].tolist()}")

    # Hook flash_attention
    from fastwam.models.wan22 import mot as mot_module
    from fastwam.models.wan22 import wan_video_dit
    original_flash_attn = wan_video_dit.flash_attention
    original_mot_flash_attn = mot_module.flash_attention

    attention_store = []  # list of (layer_idx, step, weights)
    call_counter = [0]
    current_step = [0]
    in_stage2 = [False]

    def hooked_flash_attention(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
        layer_idx = call_counter[0] % 30  # 30 layers
        step = current_step[0]

        if in_stage2[0] and layer_idx in CAPTURE_LAYERS and step in CAPTURE_STEPS:
            # Compute attention weights manually
            q_r = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
            k_r = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
            scale = math.sqrt(q_r.shape[-1])
            # Only compute for first head to save memory
            scores = torch.matmul(q_r[:, :4], k_r[:, :4].transpose(-2, -1)) / scale
            if ctx_mask is not None:
                mask_expanded = ctx_mask
                if mask_expanded.ndim == 2:
                    mask_expanded = mask_expanded.unsqueeze(0).unsqueeze(0)
                scores = scores.masked_fill(~mask_expanded, float('-inf'))
            weights = torch.softmax(scores, dim=-1)
            # Average over sampled heads
            avg_weights = weights.mean(dim=1)[0].detach().cpu()  # [Sq, Sk]
            attention_store.append((layer_idx, step, avg_weights))

        call_counter[0] += 1
        return original_flash_attn(q, k, v, num_heads, ctx_mask, compatibility_mode)

    wan_video_dit.flash_attention = hooked_flash_attention
    mot_module.flash_attention = hooked_flash_attention

    # Monkey-patch the model to track denoising steps
    original_infer_joint = model.infer_joint.__wrapped__ if hasattr(model.infer_joint, '__wrapped__') else None

    # We'll patch at a lower level - the action denoising loop
    # Instead, let's just run infer_action and track via the hook
    print("\nRunning inference...")
    video = sample["video"].unsqueeze(0).to(DEVICE)  # [1, C, T, H, W] or [1, T, C, H, W]
    if video.ndim == 5 and video.shape[1] == 3:
        # [1, C, T, H, W] - correct
        pass
    elif video.ndim == 5 and video.shape[2] == 3:
        # [1, T, C, H, W] -> [1, C, T, H, W]
        video = video.permute(0, 2, 1, 3, 4)

    input_image = video[:, :, 0]  # [1, 3, H, W]

    # We need to intercept the stage2 loop to track steps
    # Patch _predict_action_noise_with_cache
    original_predict = model._predict_action_noise_with_cache

    def patched_predict(*args, **kwargs):
        in_stage2[0] = True
        call_counter[0] = 0
        result = original_predict(*args, **kwargs)
        current_step[0] += 1
        return result

    model._predict_action_noise_with_cache = patched_predict

    with torch.inference_mode():
        context = sample.get("context")
        context_mask = sample.get("context_mask")
        if context is not None:
            context = context.unsqueeze(0).to(DEVICE) if context.ndim == 2 else context.to(DEVICE)
        if context_mask is not None:
            context_mask = context_mask.unsqueeze(0).to(DEVICE) if context_mask.ndim == 1 else context_mask.to(DEVICE)

        out = model.infer_action(
            prompt=None,
            input_image=input_image[0],
            action_horizon=T_action,
            num_video_frames=video.shape[2],
            context=context[0] if context is not None else None,
            context_mask=context_mask[0] if context_mask is not None else None,
            num_inference_steps=NUM_INFERENCE_STEPS,
            seed=42,
            rand_device="cpu",
            tiled=False,
        )

    # Restore
    wan_video_dit.flash_attention = original_flash_attn
    mot_module.flash_attention = original_mot_flash_attn
    model._predict_action_noise_with_cache = original_predict

    pred_actions = out["action"]  # [T, action_dim]
    print(f"\nPredicted actions: {pred_actions.shape}")
    print(f"Pred magnitudes (first 16): {pred_actions.abs().sum(dim=-1)[:16].tolist()}")

    # Analyze attention
    print(f"\n{'='*70}")
    print(f"ATTENTION ANALYSIS: {len(attention_store)} maps captured")
    print(f"{'='*70}")

    if not attention_store:
        print("No attention maps captured! Check if Stage 2 uses flash_attention.")
        return

    for layer_idx, step, weights in attention_store:
        # weights shape: [Sq, Sk] where Sq = action_seq (T*K), Sk = video_seq + action_seq
        Sq = weights.shape[0]
        Sk = weights.shape[1]
        action_seq_len = T_action * K
        video_seq_len = Sk - action_seq_len

        if Sq != action_seq_len:
            # In cache mode, q is only action tokens
            video_seq_len = Sk - Sq
            action_seq_len = Sq

        print(f"\n--- Layer {layer_idx}, Denoising Step {step} ---")
        print(f"    Q (action): {Sq}, K (video+action): {Sk}, video_seq: {video_seq_len}")

        # action→video portion
        attn_to_video = weights[:, :video_seq_len]  # [action_seq, video_seq]
        attn_to_action = weights[:, video_seq_len:]  # [action_seq, action_seq]

        total_attn_to_video = attn_to_video.sum(dim=-1).mean().item()
        total_attn_to_action = attn_to_action.sum(dim=-1).mean().item()
        print(f"    Avg attention mass → video: {total_attn_to_video:.4f}")
        print(f"    Avg attention mass → other action: {total_attn_to_action:.4f}")

        # Per-timestep: does burst action attend differently than idle action?
        tokens_per_frame_video = video_seq_len // max(1, (video.shape[2] - 1) // 4 + 1)  # approximate
        print(f"    (approx video tokens/frame: {tokens_per_frame_video})")

        burst_attn_to_video_vals = []
        idle_attn_to_video_vals = []

        for t_idx in range(min(T_action, 16)):
            t_start = t_idx * K
            t_end = (t_idx + 1) * K
            if t_end > Sq:
                break
            t_attn = attn_to_video[t_start:t_end].mean(dim=0)  # [video_seq]
            attn_sum = t_attn.sum().item()

            if t_idx in burst_ts:
                burst_attn_to_video_vals.append(attn_sum)
            else:
                idle_attn_to_video_vals.append(attn_sum)

        if burst_attn_to_video_vals:
            print(f"    BURST timesteps avg attn→video: {np.mean(burst_attn_to_video_vals):.4f}")
        if idle_attn_to_video_vals:
            print(f"    IDLE  timesteps avg attn→video: {np.mean(idle_attn_to_video_vals):.4f}")

        # Entropy analysis: is attention concentrated or diffuse?
        attn_entropy = -(attn_to_video * (attn_to_video + 1e-10).log()).sum(dim=-1)
        max_entropy = math.log(video_seq_len)
        print(f"    Attention entropy (action→video): mean={attn_entropy.mean():.2f}, "
              f"max_possible={max_entropy:.2f}, ratio={attn_entropy.mean()/max_entropy:.3f}")

    print(f"\n{'='*70}")
    print("INTERPRETATION:")
    print("- If attn→video mass is very low: action tokens ignore video (bad)")
    print("- If burst/idle have same attn pattern: model can't distinguish (bad)")
    print("- If entropy ratio > 0.8: attention is diffuse/uniform (bad)")
    print("- If entropy ratio < 0.5: attention is concentrated (good)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
