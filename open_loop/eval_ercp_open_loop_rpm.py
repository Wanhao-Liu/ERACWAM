#!/usr/bin/env python3
"""Open-loop evaluation for ERCP models with target_rpm action semantics.

Differences from eval_ercp_open_loop.py:
- No state cumsum rollout (rpm is velocity, not position increment).
- Metrics: action L1/L2, direction accuracy, still false-positive rate, motion amplitude ratio.
- Plots: action comparison only (no state rollout plots).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    print("[bootstrap] Importing dependencies. On this environment this can take a few minutes...", flush=True)

import hydra
import numpy as np
import pandas as pd
import torch
import torchvision
import torchvision.transforms.functional as transforms_F
from hydra.utils import instantiate
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.runtime import _mixed_precision_to_model_dtype  # noqa: E402
from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving  # noqa: E402
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT, METADATA_PROMPT  # noqa: E402
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from fastwam.utils import misc  # noqa: E402
from fastwam.utils.logging_config import setup_logging  # noqa: E402
from fastwam.models.wan22.fastwam import (  # noqa: E402
    factored_action_state_dict_keys,
    validate_factored_action_state_dict,
)
from checkpoint_utils import restore_optional_root_modules  # noqa: E402
from ercp_open_loop_rpm_atc import (  # noqa: E402
    aggregate_executed_predictions,
    build_metrics_payload,
    build_prediction_payload,
    default_output_dir,
    motion_amplitude_ratio,
    safe_name,
    still_false_positive_rate,
    direction_accuracy,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run chunk open-loop action evaluation for FastWAM ERCP checkpoints (RPM action semantics)."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoints/weights/step_XXXXXX.pt.")
    parser.add_argument("--stats", default=None, help="Path to dataset_stats.json.")
    parser.add_argument("--episode-id", type=int, default=None, help="Single episode index (legacy).")
    parser.add_argument("--episode-ids", type=int, nargs="+", default=None, help="Multiple episode indices.")
    parser.add_argument("--execution-horizon", type=int, default=32, help="Open-loop steps per prediction.")
    parser.add_argument("--num-inference-steps", type=int, default=10, help="Diffusion inference steps.")
    parser.add_argument("--max-steps", type=int, default=None, help="Max episode steps to evaluate.")
    parser.add_argument("--device", default="cuda:0", help="Torch device.")
    parser.add_argument("--rand-device", default="cpu", help="Device for random latent generation.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--tiled", action="store_true", help="Use tiled VAE.")
    parser.add_argument("--teacher-forcing", action="store_true",
                        help="Use GT video latents (skip Stage 1) to isolate Action DiT performance.")
    parser.add_argument("--oracle-alpha", type=float, default=0.0,
                        help="Oracle anchor mixing ratio: action_init = alpha*GT + (1-alpha)*noise. "
                             "Requires --teacher-forcing. Use 0.0 for baseline, 0.3 for AGRF validation.")
    parser.add_argument("--use-atc", action="store_true", help="Enable causal mean action chunk aggregation.")
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    args, hydra_overrides = parser.parse_known_args()
    return args, hydra_overrides


# ---------------------------------------------------------------------------
# Utilities (same as original)
# ---------------------------------------------------------------------------

def resolve_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def infer_stats_path(checkpoint: Path, explicit_stats: str | None) -> Path:
    if explicit_stats:
        stats = resolve_path(explicit_stats)
    else:
        stats = checkpoint.parents[2] / "dataset_stats.json" if len(checkpoint.parents) >= 3 else Path()
    if not stats.is_file():
        raise FileNotFoundError(f"dataset stats file not found. Pass `--stats` explicitly. Looked for: {stats}")
    return stats
def configure_cache_dirs(output_dir: Path) -> None:
    cache_base = Path(os.environ.get("FASTWAM_OPEN_LOOP_CACHE", "/tmp/fastwam_open_loop_cache"))
    cache_root = cache_base / safe_name(str(output_dir.resolve()))
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "huggingface" / "datasets"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
def load_cfg(hydra_overrides: list[str]):
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        cfg = hydra.compose(config_name="train", overrides=hydra_overrides)
    if cfg.get("model") is None or cfg.get("data") is None:
        raise ValueError("Both cfg.model and cfg.data must be set. Pass a task override.")
    return cfg


def data_config_node(cfg: Any):
    data_node = cfg.data.val if cfg.data.get("val") is not None else cfg.data.train
    data_cfg = OmegaConf.create(OmegaConf.to_container(data_node, resolve=True))
    OmegaConf.set_struct(data_cfg, False)
    return data_cfg


def build_model(cfg: Any, checkpoint_path: Path, device: str):
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    print(f"Loading checkpoint ({checkpoint_path.stat().st_size / 1e9:.1f} GB) ...", flush=True)
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    print("Checkpoint loaded, applying weights ...", flush=True)

    is_lora = "lora" in payload

    if is_lora:
        cfg.model.skip_dit_load_from_pretrain = False
        model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        from fastwam.models.wan22.lora import inject_lora_into_dit_blocks, load_lora_state_dict, merge_lora
        lora_config = payload["lora_config"]
        for expert_name, expert_cfg in lora_config.get("experts", {}).items():
            if not expert_cfg.get("enabled", False):
                continue
            expert = model.mot.mixtures[expert_name]
            inject_lora_into_dit_blocks(expert, expert_name, expert_cfg)
        load_lora_state_dict(model.mot, payload["lora"])
        if "non_backbone" in payload:
            nb = payload["non_backbone"]
            mot_sd = model.mot.state_dict()
            for key, value in nb.items():
                if key in mot_sd:
                    mot_sd[key] = value.to(device=mot_sd[key].device, dtype=mot_sd[key].dtype)
                else:
                    print(f"WARNING: non_backbone key '{key}' not found in MoT state dict, skipping.")
            model.mot.load_state_dict(mot_sd, strict=False)
            print(f"Restored {len(nb)} non-backbone params from checkpoint.")
            nb_keys_loaded = set(nb.keys())
            factored_missing = [k for k in factored_action_state_dict_keys(mot_sd) if k not in nb_keys_loaded]
            validate_factored_action_state_dict(
                model.action_expert, factored_missing, source_desc=f"LoRA non_backbone in {checkpoint_path}"
            )
        else:
            factored_missing = factored_action_state_dict_keys(model.mot.state_dict())
            validate_factored_action_state_dict(
                model.action_expert, factored_missing, source_desc=f"LoRA non_backbone in {checkpoint_path}"
            )
            print("WARNING: LoRA checkpoint missing 'non_backbone' key — "
                  "ActionDiT action_encoder/head will be random (likely incorrect).")
        merge_lora(model.mot)
    else:
        cfg.model.skip_dit_load_from_pretrain = True
        model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        if "mot" in payload:
            missing, _ = model.mot.load_state_dict(payload["mot"], strict=False)
            validate_factored_action_state_dict(model.action_expert, missing, source_desc=str(checkpoint_path))
        elif "dit" in payload:
            model.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {checkpoint_path}")

    restore_optional_root_modules(model, payload, checkpoint_path=str(checkpoint_path))
    del payload
    torch.cuda.empty_cache()
    model.eval()
    return model


def configured_dataset_root(data_cfg: Any) -> Path:
    dataset_dirs = list(data_cfg.dataset_dirs)
    if len(dataset_dirs) != 1:
        raise ValueError(f"Expected exactly one dataset_dir, got {dataset_dirs}")
    return resolve_path(dataset_dirs[0])


def read_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "meta" / "info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_episode_dataframe(dataset_dir: Path, info: dict[str, Any], episode_id: int) -> pd.DataFrame:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_id = episode_id // chunks_size
    pq_path = dataset_dir / "data" / f"chunk-{chunk_id:03d}" / f"episode_{episode_id:06d}.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(f"Episode parquet not found: {pq_path}")
    return pd.read_parquet(pq_path)


def read_tasks(dataset_dir: Path) -> dict[int, str]:
    tasks_path = dataset_dir / "meta" / "tasks.jsonl"
    tasks: dict[int, str] = {}
    with open(tasks_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            tasks[int(item["task_index"])] = str(item["task"])
    return tasks


def build_processor(data_cfg: Any, stats_path: Path):
    processor = instantiate(data_cfg.processor)
    processor.eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
    return processor


def load_text_context(cache_dir: Path, context_len: int, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing text embedding cache: {cache_path}.")
    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"]
    context_mask = payload["mask"].bool()
    context = context.clone()
    context[~context_mask] = 0.0
    context_mask = torch.ones_like(context_mask)
    return context, context_mask


def video_file_path(dataset_dir: Path, info: dict[str, Any], episode_id: int, video_key: str) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_id = episode_id // chunks_size
    rel = str(info["video_path"]).format(
        episode_chunk=chunk_id,
        episode_index=episode_id,
        video_key=video_key,
    )
    path = dataset_dir / rel
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    return path


# ---------------------------------------------------------------------------
# Episode reader (same as original)
# ---------------------------------------------------------------------------

class DirectEpisodeReader:
    def __init__(
        self,
        data_cfg: Any,
        stats_path: Path,
        dataset_dir: Path,
        info: dict[str, Any],
        df: pd.DataFrame,
        tasks: dict[int, str],
        episode_id: int,
    ):
        self.data_cfg = data_cfg
        self.dataset_dir = dataset_dir
        self.info = info
        self.df = df
        self.tasks = tasks
        self.episode_id = int(episode_id)
        self.processor = build_processor(data_cfg, stats_path)
        self.num_frames = int(data_cfg.num_frames)
        self.action_horizon = self.num_frames - 1
        self.action_video_freq_ratio = int(data_cfg.action_video_freq_ratio)
        self.video_sample_indices = list(range(0, self.num_frames, self.action_video_freq_ratio))
        self.fps = float(info["fps"])
        self.context_len = int(data_cfg.context_len)
        self.text_embedding_cache_dir = resolve_path(str(data_cfg.text_embedding_cache_dir))
        self.quality_steering = bool(getattr(data_cfg, "metadata_conditioning", False))
        self.video_size = list(data_cfg.video_size)
        self.concat_multi_camera = str(data_cfg.concat_multi_camera)
        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(args={"img_w": self.video_size[1], "img_h": self.video_size[0]})
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})
        self.image_meta = OmegaConf.to_container(data_cfg.shape_meta.images, resolve=True)
        self.state_meta = OmegaConf.to_container(data_cfg.shape_meta.state, resolve=True)
        self.action_meta = OmegaConf.to_container(data_cfg.shape_meta.action, resolve=True)
        self.video_cache = self._load_episode_videos()

    def _load_episode_videos(self) -> dict[str, torch.Tensor]:
        cache = {}
        for meta in self.image_meta:
            camera_key = meta["key"]
            video_key = f"observation.images.{camera_key}" if camera_key != "default" else "observation.images"
            video_path = video_file_path(self.dataset_dir, self.info, self.episode_id, video_key)
            frames, _, _ = torchvision.io.read_video(str(video_path), pts_unit="sec")
            if frames.ndim != 4:
                raise ValueError(f"Expected video frames [T,H,W,C] from {video_path}, got {tuple(frames.shape)}")
            cache[camera_key] = frames
        return cache

    def _window_indices(self, start: int, length: int) -> np.ndarray:
        end = len(self.df) - 1
        return np.minimum(np.arange(start, start + length), end).astype(np.int64)

    def _task_prompt(self, step: int) -> str:
        task_index = int(self.df.iloc[min(step, len(self.df) - 1)]["task_index"])
        task = self.tasks[task_index]
        if self.quality_steering:
            return METADATA_PROMPT.format(
                phase=task, task=task,
                outcome="success", stability=2, efficiency=2,
            )
        return DEFAULT_PROMPT.format(task=task)

    def _decode_camera_window(self, camera_key: str, frame_indices: np.ndarray) -> torch.Tensor:
        frames_thwc = self.video_cache[camera_key]
        safe_indices = np.minimum(frame_indices, int(frames_thwc.shape[0]) - 1)
        frames = frames_thwc[torch.as_tensor(safe_indices, dtype=torch.long)]
        frames = frames.permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
        return transforms_F.resize(frames, size=[224, 224], antialias=True)

    def _video(self, step: int) -> torch.Tensor:
        frame_indices = self._window_indices(step, self.num_frames)[self.video_sample_indices]
        cameras = [self._decode_camera_window(meta["key"], frame_indices) for meta in self.image_meta]
        if len(cameras) > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat(cameras, dim=-1)
            elif self.concat_multi_camera == "vertical":
                video = torch.cat(cameras, dim=-2)
            else:
                raise ValueError(f"Unsupported concat_multi_camera: {self.concat_multi_camera}")
        else:
            video = cameras[0]
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        return video.permute(1, 0, 2, 3).contiguous()

    def _normalized_action_state(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        state_indices = self._window_indices(step, self.num_frames)
        action_indices = self._window_indices(step, self.action_horizon)
        raw_state = torch.from_numpy(np.stack(self.df.iloc[state_indices]["observation.state"].to_numpy()).astype(np.float32))
        raw_action = torch.from_numpy(np.stack(self.df.iloc[action_indices]["action"].to_numpy()).astype(np.float32))
        batch = {
            "state": {self.state_meta[0]["key"]: raw_state},
            "action": {self.action_meta[0]["key"]: raw_action},
        }
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        batch = self.processor.action_state_merger.forward(batch)
        return batch["action"], batch["state"][:-1]

    def get(self, step: int) -> dict[str, Any]:
        prompt = self._task_prompt(step)
        context, context_mask = load_text_context(self.text_embedding_cache_dir, self.context_len, prompt)
        action, proprio = self._normalized_action_state(step)
        return {
            "video": self._video(step),
            "action": action,
            "proprio": proprio,
            "prompt": prompt,
            "context": context,
            "context_mask": context_mask,
        }


# ---------------------------------------------------------------------------
# Inference & denormalize
# ---------------------------------------------------------------------------

def feature_names(info: dict[str, Any], key: str, dim: int) -> list[str]:
    names = info.get("features", {}).get(key, {}).get("names")
    if isinstance(names, list) and names and isinstance(names[0], list):
        flat = names[0]
    elif isinstance(names, list):
        flat = names
    else:
        flat = []
    if len(flat) != dim:
        flat = [f"{key}_{i}" for i in range(dim)]
    return [str(x) for x in flat]


def denormalize_action(processor: Any, action: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
    if action.ndim == 2:
        action_btd = action.unsqueeze(0)
    elif action.ndim == 3 and action.shape[0] == 1:
        action_btd = action
    else:
        raise ValueError(f"Expected action shape [T,D] or [1,T,D], got {tuple(action.shape)}")

    if proprio.ndim == 2:
        state_btd = proprio.unsqueeze(0)
    elif proprio.ndim == 3 and proprio.shape[0] == 1:
        state_btd = proprio
    else:
        raise ValueError(f"Expected proprio shape [T,D] or [1,T,D], got {tuple(proprio.shape)}")

    batch = {
        "action": action_btd.detach().cpu().float(),
        "state": state_btd.detach().cpu().float(),
    }
    batch = processor.action_state_merger.backward(batch)
    batch = processor.normalizer.backward(batch)
    action_meta = processor.shape_meta["action"]
    return torch.cat([batch["action"][meta["key"]] for meta in action_meta], dim=-1).squeeze(0)


def infer_action_chunk(
    model: Any,
    sample: dict[str, Any],
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    rand_device: str,
    tiled: bool,
) -> tuple[torch.Tensor, float]:
    video = sample["video"]
    if video.ndim != 4:
        raise ValueError(f"Expected sample['video'] shape [C,T,H,W], got {tuple(video.shape)}")
    input_image = video[:, 0]
    proprio = sample["proprio"][0]

    kwargs = {
        "prompt": None,
        "input_image": input_image,
        "action_horizon": int(action_horizon),
        "proprio": proprio,
        "context": sample["context"],
        "context_mask": sample["context_mask"],
        "num_inference_steps": int(num_inference_steps),
        "seed": int(seed),
        "rand_device": rand_device,
        "tiled": tiled,
    }
    if "num_video_frames" in inspect.signature(model.infer_action).parameters:
        kwargs["num_video_frames"] = int(video.shape[1])

    if torch.cuda.is_available() and str(model.device).startswith("cuda"):
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.infer_action(**kwargs)
    if torch.cuda.is_available() and str(model.device).startswith("cuda"):
        torch.cuda.synchronize(model.device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return out["action"].detach().cpu().float(), elapsed_ms


@torch.no_grad()
def infer_action_oracle_anchor(
    model: Any,
    sample: dict[str, Any],
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
    oracle_alpha: float = 0.3,
) -> tuple[torch.Tensor, float]:
    """Oracle anchor inference: use α*GT_action + (1-α)*noise as flow starting point.

    Same as teacher-forced (GT video conditioning), but action latents are initialized
    from a mixture of GT action and noise instead of pure noise. This validates whether
    a structured source distribution (AGRF direction) can improve amplitude recovery.
    """
    device = model.device
    dtype = model.torch_dtype

    video = sample["video"]
    video_for_vae = video.unsqueeze(0).to(device=device, dtype=dtype)
    gt_latents = model._encode_video_latents(video_for_vae)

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

    # Oracle anchor: α*GT + (1-α)*noise
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        (1, action_horizon, model.action_expert.action_dim),
        generator=generator, device="cpu", dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    gt_action_norm = sample["action"].unsqueeze(0).to(device=device, dtype=dtype)
    # Truncate or pad GT action to match action_horizon
    if gt_action_norm.shape[1] > action_horizon:
        gt_action_norm = gt_action_norm[:, :action_horizon]
    elif gt_action_norm.shape[1] < action_horizon:
        pad = torch.zeros(1, action_horizon - gt_action_norm.shape[1], gt_action_norm.shape[2],
                          device=device, dtype=dtype)
        gt_action_norm = torch.cat([gt_action_norm, pad], dim=1)
    latents_action = oracle_alpha * gt_action_norm + (1 - oracle_alpha) * noise

    # Stage 2: video_pre_cond from GT latents (timestep=0 → clean)
    timestep_video_cond = torch.zeros((1,), dtype=dtype, device=device)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()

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

    # Action denoising loop (Stage 2 only)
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

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return latents_action[0].detach().cpu().float(), elapsed_ms


def infer_action_teacher_forced(
    model: Any,
    sample: dict[str, Any],
    action_horizon: int,
    num_inference_steps: int,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Teacher-forced inference: encode GT video → run only Stage 2 action denoising.

    Bypasses Stage 1 video generation entirely, using ground-truth video latents
    as conditioning. This isolates the Action DiT's performance.
    """
    device = model.device
    dtype = model.torch_dtype

    video = sample["video"]  # [C, T, H, W]
    video_for_vae = video.unsqueeze(0).to(device=device, dtype=dtype)
    gt_latents = model._encode_video_latents(video_for_vae)

    # Context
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

    # Random action latents
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents_action = torch.randn(
        (1, action_horizon, model.action_expert.action_dim),
        generator=generator, device="cpu", dtype=torch.float32,
    ).to(device=device, dtype=dtype)

    # Stage 2: video_pre_cond from GT latents (timestep=0 → clean)
    timestep_video_cond = torch.zeros((1,), dtype=dtype, device=device)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()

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

    # Action denoising loop (Stage 2 only)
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

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return latents_action[0].detach().cpu().float(), elapsed_ms


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_actions(
    gt: np.ndarray,
    pred: np.ndarray,
    labels: list[str],
    chunk_starts: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    dim = gt.shape[1]
    fig, axes = plt.subplots(dim, 1, figsize=(14, max(3 * dim, 4)), sharex=True)
    if dim == 1:
        axes = [axes]
    x = np.arange(gt.shape[0])
    valid_chunk_starts = chunk_starts[chunk_starts < gt.shape[0]]
    for i, ax in enumerate(axes):
        ax.plot(x, gt[:, i], label="GT", linewidth=1.8)
        ax.plot(x, pred[:, i], label="Pred", linewidth=1.6)
        if len(valid_chunk_starts) > 0:
            ax.plot(valid_chunk_starts, pred[valid_chunk_starts, i], "ro", markersize=3, label="Chunk start")
        ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_ylabel(f"{labels[i]} (rpm)")
        ax.grid(True, alpha=0.35)
        if i == 0:
            ax.legend()
    axes[-1].set_xlabel("Executed step")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_actions_compare(
    gt: np.ndarray,
    raw_pred: np.ndarray,
    atc_pred: np.ndarray,
    labels: list[str],
    chunk_starts: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    dim = gt.shape[1]
    fig, axes = plt.subplots(dim, 1, figsize=(14, max(3 * dim, 4)), sharex=True)
    if dim == 1:
        axes = [axes]
    x = np.arange(gt.shape[0])
    valid_chunk_starts = chunk_starts[chunk_starts < gt.shape[0]]
    for i, ax in enumerate(axes):
        ax.plot(x, gt[:, i], label="GT", linewidth=1.8)
        ax.plot(x, raw_pred[:, i], label="Raw", linewidth=1.2, alpha=0.9)
        ax.plot(x, atc_pred[:, i], label="ATC", linewidth=1.6)
        if len(valid_chunk_starts) > 0:
            ax.plot(valid_chunk_starts, atc_pred[valid_chunk_starts, i], "ro", markersize=3, label="Chunk start")
        ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_ylabel(f"{labels[i]} (rpm)")
        ax.grid(True, alpha=0.35)
        if i == 0:
            ax.legend()
    axes[-1].set_xlabel("Executed step")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-episode evaluation
# ---------------------------------------------------------------------------

def evaluate_single_episode(
    args: argparse.Namespace,
    episode_id: int,
    cfg: Any,
    data_cfg: Any,
    model: Any,
    root: Path,
    info: dict[str, Any],
    tasks: dict[int, str],
    stats_path: Path,
    checkpoint_path: Path,
) -> dict[str, Any]:
    t_ep = time.perf_counter()

    df = read_episode_dataframe(root, info, episode_id)
    raw_action = np.stack(df["action"].to_numpy()).astype(np.float32)
    episode_len = len(df)
    max_steps = episode_len - 1
    if args.max_steps is not None:
        max_steps = min(max_steps, int(args.max_steps))
    if max_steps <= 0:
        print(f"  [skip] episode {episode_id}: no evaluable transitions", flush=True)
        return {}
    print(f"  episode {episode_id}: {episode_len} frames, {max_steps} evaluable steps", flush=True)

    reader = DirectEpisodeReader(
        data_cfg=data_cfg,
        stats_path=stats_path,
        dataset_dir=root,
        info=info,
        df=df,
        tasks=tasks,
        episode_id=episode_id,
    )

    output_dir = resolve_path(args.output_dir) if args.output_dir else default_output_dir(
        checkpoint=checkpoint_path,
        episode_id=episode_id,
        execution_horizon=args.execution_horizon,
        num_inference_steps=args.num_inference_steps,
        use_atc=bool(args.use_atc),
        teacher_forcing=bool(args.teacher_forcing),
    )
    if args.oracle_alpha > 0:
        output_dir = output_dir.parent / (output_dir.name + f"_oracle{args.oracle_alpha:.2f}")
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = reader.processor
    gt_actions: list[np.ndarray] = []
    chunk_starts: list[int] = []
    infer_times_ms: list[float] = []
    chunk_predictions: list[np.ndarray] = []
    chunk_start_steps: list[int] = []
    executed_steps_per_chunk: list[int] = []
    episode_action_horizon: int | None = None

    current_step = 0
    chunk_idx = 0
    while current_step < max_steps:
        sample = reader.get(current_step)
        action_horizon = int(sample["action"].shape[0])
        if episode_action_horizon is None:
            episode_action_horizon = action_horizon
        pred_action_norm, elapsed_ms = infer_action_chunk(
            model=model,
            sample=sample,
            action_horizon=action_horizon,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed + chunk_idx,
            rand_device=args.rand_device,
            tiled=bool(args.tiled),
        ) if not args.teacher_forcing else (
            infer_action_oracle_anchor(
                model=model,
                sample=sample,
                action_horizon=action_horizon,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + chunk_idx,
                oracle_alpha=args.oracle_alpha,
            ) if args.oracle_alpha > 0 else infer_action_teacher_forced(
                model=model,
                sample=sample,
                action_horizon=action_horizon,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed + chunk_idx,
            )
        )
        pred_action_raw = denormalize_action(
            processor=processor,
            action=pred_action_norm,
            proprio=sample["proprio"],
        ).numpy()

        steps_to_take = min(
            int(args.execution_horizon),
            int(pred_action_raw.shape[0]),
            int(max_steps - current_step),
        )
        if steps_to_take <= 0:
            break

        start_out_idx = sum(executed_steps_per_chunk)
        chunk_starts.append(start_out_idx)
        chunk_predictions.append(pred_action_raw)
        chunk_start_steps.append(current_step)
        executed_steps_per_chunk.append(steps_to_take)
        gt_action_chunk = raw_action[current_step : current_step + steps_to_take]

        gt_actions.append(gt_action_chunk)
        infer_times_ms.append(float(elapsed_ms))

        print(
            f"  chunk={chunk_idx:04d} step={current_step:06d} "
            f"take={steps_to_take:03d} infer_ms={elapsed_ms:.1f}"
        )
        current_step += steps_to_take
        chunk_idx += 1

    # --- aggregate ---
    gt_action_arr = np.concatenate(gt_actions, axis=0)
    chunk_starts_arr = np.asarray(chunk_starts, dtype=np.int64)
    raw_pred_action_arr, atc_pred_action_arr, atc_support_count = aggregate_executed_predictions(
        chunk_predictions=chunk_predictions,
        chunk_start_steps=chunk_start_steps,
        executed_steps_per_chunk=executed_steps_per_chunk,
        use_atc=bool(args.use_atc),
    )
    pred_action_arr = atc_pred_action_arr if args.use_atc else raw_pred_action_arr

    # Per-dimension metrics
    action_labels = feature_names(info, "action", pred_action_arr.shape[1])
    metrics = build_metrics_payload(
        checkpoint_path=checkpoint_path,
        stats_path=stats_path,
        episode_id=episode_id,
        execution_horizon=int(args.execution_horizon),
        num_inference_steps=int(args.num_inference_steps),
        num_chunks=int(len(chunk_starts)),
        action_horizon=int(episode_action_horizon or 0),
        infer_times_ms=infer_times_ms,
        gt_action_arr=gt_action_arr,
        pred_action_arr=pred_action_arr,
        action_labels=action_labels,
        use_atc=bool(args.use_atc),
        raw_pred_action_arr=raw_pred_action_arr,
        atc_support_count=atc_support_count,
    )

    # --- plot ---
    plot_actions(
        gt=gt_action_arr,
        pred=pred_action_arr,
        labels=action_labels,
        chunk_starts=chunk_starts_arr,
        title=f"Episode {episode_id} Open-Loop RPM Actions",
        save_path=output_dir / "actions.png",
    )
    if args.use_atc:
        plot_actions_compare(
            gt=gt_action_arr,
            raw_pred=raw_pred_action_arr,
            atc_pred=atc_pred_action_arr,
            labels=action_labels,
            chunk_starts=chunk_starts_arr,
            title=f"Episode {episode_id} Open-Loop RPM Actions (Raw vs ATC)",
            save_path=output_dir / "actions_compare.png",
        )

    # --- save ---
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=True, indent=2)
    np.savez_compressed(
        output_dir / "predictions.npz",
        **build_prediction_payload(
            pred_action_arr=pred_action_arr,
            gt_action_arr=gt_action_arr,
            chunk_starts_arr=chunk_starts_arr,
            infer_times_ms=np.asarray(infer_times_ms, dtype=np.float32),
            use_atc=bool(args.use_atc),
            raw_pred_action_arr=raw_pred_action_arr,
            atc_support_count=atc_support_count,
        ),
    )
    ep_wall = time.perf_counter() - t_ep
    dir_acc = metrics["direction_accuracy"]
    still_fp = metrics["still_false_positive_rate"]
    amp_ratio = metrics["motion_amplitude_ratio"]
    print(
        f"  Episode {episode_id} done in {ep_wall:.1f}s  "
        f"action_l1={metrics['action_l1']:.2f}  dir_acc={dir_acc:.3f}  "
        f"still_fp={still_fp:.3f}  amp_ratio={amp_ratio:.3f}",
        flush=True,
    )
    if args.use_atc:
        print(
            f"    raw_action_l1={metrics['raw_action_l1']:.2f}  "
            f"raw_still_fp={metrics['raw_still_false_positive_rate']:.3f}  "
            f"mean_support={metrics['mean_atc_support_count']:.2f}",
            flush=True,
        )
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args, hydra_overrides = parse_args()
    os.chdir(REPO_ROOT)
    setup_logging()

    if args.episode_ids:
        episode_ids = args.episode_ids
    elif args.episode_id is not None:
        episode_ids = [args.episode_id]
    else:
        episode_ids = [0]

    t_main = time.perf_counter()
    checkpoint_path = resolve_path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    stats_path = infer_stats_path(checkpoint_path, args.stats)

    first_output_dir = resolve_path(args.output_dir) if args.output_dir else default_output_dir(
        checkpoint=checkpoint_path,
        episode_id=episode_ids[0],
        execution_horizon=args.execution_horizon,
        num_inference_steps=args.num_inference_steps,
        use_atc=bool(args.use_atc),
        teacher_forcing=bool(args.teacher_forcing),
    )
    first_output_dir.mkdir(parents=True, exist_ok=True)
    configure_cache_dirs(first_output_dir)
    misc.register_work_dir(first_output_dir)

    total = len(episode_ids)
    mode_str = " [TEACHER-FORCING: GT video]" if args.teacher_forcing else ""
    if args.oracle_alpha > 0:
        mode_str += f" [ORACLE-ANCHOR: alpha={args.oracle_alpha}]"
    print(f"=== Open-loop RPM eval: {total} episode(s), checkpoint={checkpoint_path.name}{mode_str} ===", flush=True)

    print("[1/3] Loading Hydra config ...", flush=True)
    t0 = time.perf_counter()
    cfg = load_cfg(hydra_overrides)
    data_cfg = data_config_node(cfg)
    print(f"      done in {time.perf_counter() - t0:.1f}s", flush=True)
    inferred_action_horizon = int(data_cfg.num_frames) - 1
    if args.use_atc and int(args.execution_horizon) >= inferred_action_horizon:
        print(
            f"WARNING: ATC enabled but execution_horizon={args.execution_horizon} "
            f">= action_horizon={inferred_action_horizon}; no overlap means ATC will be a no-op.",
            flush=True,
        )

    root = configured_dataset_root(data_cfg)
    info = read_info(root)
    tasks = read_tasks(root)

    print("[2/3] Building model ...", flush=True)
    t0 = time.perf_counter()
    model = build_model(cfg, checkpoint_path, args.device)
    print(f"      model ready in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"[3/3] Evaluating {total} episode(s) ...", flush=True)
    all_metrics: list[dict[str, Any]] = []
    fail_eps: list[int] = []

    for idx, ep in enumerate(episode_ids):
        print(f"\n--- Episode {ep} ({idx+1}/{total}) ---", flush=True)
        try:
            m = evaluate_single_episode(
                args=args,
                episode_id=ep,
                cfg=cfg,
                data_cfg=data_cfg,
                model=model,
                root=root,
                info=info,
                tasks=tasks,
                stats_path=stats_path,
                checkpoint_path=checkpoint_path,
            )
            if m:
                all_metrics.append(m)
        except Exception as exc:
            print(f"  *** Episode {ep} FAILED: {exc}", flush=True)
            fail_eps.append(ep)

    # --- summary ---
    wall = time.perf_counter() - t_main
    print(f"\n{'='*60}", flush=True)
    print(f"  Completed: {len(all_metrics)}/{total} episodes in {wall:.1f}s", flush=True)
    if fail_eps:
        print(f"  Failed: {fail_eps}", flush=True)
    if all_metrics:
        avg_l1 = np.mean([m["action_l1"] for m in all_metrics])
        avg_dir_acc = np.mean([m["direction_accuracy"] for m in all_metrics])
        avg_still_fp = np.mean([m["still_false_positive_rate"] for m in all_metrics])
        avg_amp = np.mean([m["motion_amplitude_ratio"] for m in all_metrics])
        print(f"  Mean action_l1={avg_l1:.2f}  direction_acc={avg_dir_acc:.3f}", flush=True)
        print(f"  Mean still_fp_rate={avg_still_fp:.3f}  amplitude_ratio={avg_amp:.3f}", flush=True)
        if args.use_atc:
            raw_avg_l1 = np.mean([m["raw_action_l1"] for m in all_metrics])
            raw_avg_dir_acc = np.mean([m["raw_direction_accuracy"] for m in all_metrics])
            raw_avg_still_fp = np.mean([m["raw_still_false_positive_rate"] for m in all_metrics])
            raw_avg_amp = np.mean([m["raw_motion_amplitude_ratio"] for m in all_metrics])
            print(
                f"  Raw  action_l1={raw_avg_l1:.2f}  direction_acc={raw_avg_dir_acc:.3f}",
                flush=True,
            )
            print(
                f"  Raw  still_fp_rate={raw_avg_still_fp:.3f}  amplitude_ratio={raw_avg_amp:.3f}",
                flush=True,
            )
            print(
                f"  Delta action_l1={avg_l1 - raw_avg_l1:+.2f}  "
                f"direction_acc={avg_dir_acc - raw_avg_dir_acc:+.3f}  "
                f"still_fp_rate={avg_still_fp - raw_avg_still_fp:+.3f}  "
                f"amplitude_ratio={avg_amp - raw_avg_amp:+.3f}",
                flush=True,
            )
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
