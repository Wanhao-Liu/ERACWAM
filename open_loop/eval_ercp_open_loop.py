#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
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
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from fastwam.utils import misc  # noqa: E402
from fastwam.utils.logging_config import setup_logging  # noqa: E402


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run chunk open-loop action evaluation for FastWAM ERCP checkpoints. "
            "Hydra overrides such as `task=ercp_idm_2cam224_1e-4` are accepted."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoints/weights/step_XXXXXX.pt.")
    parser.add_argument(
        "--stats",
        default=None,
        help="Path to dataset_stats.json. Defaults to the run directory next to checkpoints/.",
    )
    parser.add_argument("--episode-id", type=int, default=None, help="Single LeRobot episode index to evaluate (legacy).")
    parser.add_argument("--episode-ids", type=int, nargs="+", default=None, help="Multiple episode indices to evaluate in one process.")
    parser.add_argument("--execution-horizon", type=int, default=32, help="Open-loop steps to take per prediction.")
    parser.add_argument("--num-inference-steps", type=int, default=10, help="Diffusion inference steps.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional maximum episode steps to evaluate.")
    parser.add_argument("--device", default="cuda:0", help="Torch device for model inference.")
    parser.add_argument("--rand-device", default="cpu", help="Device for random latent generation.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed. The chunk index is added per call.")
    parser.add_argument("--tiled", action="store_true", help="Use tiled VAE encode/decode path.")
    parser.add_argument("--output-dir", default=None, help="Directory for plots, metrics, and npz output.")
    args, hydra_overrides = parser.parse_known_args()
    return args, hydra_overrides


def resolve_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def infer_stats_path(checkpoint: Path, explicit_stats: str | None) -> Path:
    if explicit_stats:
        stats = resolve_path(explicit_stats)
    else:
        # Expected layout: runs/<task>/<time>/checkpoints/weights/step_XXXXXX.pt
        stats = checkpoint.parents[2] / "dataset_stats.json" if len(checkpoint.parents) >= 3 else Path()
    if not stats.is_file():
        raise FileNotFoundError(
            "dataset stats file not found. Pass `--stats` explicitly. "
            f"Looked for: {stats}"
        )
    return stats


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "run"


def ensure_matplotlib_available() -> None:
    try:
        import matplotlib.pyplot  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to save open-loop plots. "
            "Install it in the FastWAM environment, e.g. `uv pip install matplotlib`."
        ) from exc


def configure_cache_dirs(output_dir: Path) -> None:
    cache_base = Path(os.environ.get("FASTWAM_OPEN_LOOP_CACHE", "/tmp/fastwam_open_loop_cache"))
    cache_root = cache_base / safe_name(str(output_dir.resolve()))
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "huggingface" / "datasets"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))


def default_output_dir(checkpoint: Path, episode_id: int, execution_horizon: int, num_inference_steps: int) -> Path:
    if len(checkpoint.parents) >= 4:
        run_name = f"{checkpoint.parents[3].name}_{checkpoint.parents[2].name}"
    else:
        run_name = checkpoint.stem
    return (
        REPO_ROOT
        / "open_loop"
        / "results"
        / safe_name(run_name)
        / f"episode_{episode_id:06d}_h{execution_horizon}_steps{num_inference_steps}_{checkpoint.stem}"
    )


def load_cfg(hydra_overrides: list[str]):
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        cfg = hydra.compose(config_name="train", overrides=hydra_overrides)
    if cfg.get("model") is None or cfg.get("data") is None:
        raise ValueError(
            "Both cfg.model and cfg.data must be set. "
            "Pass a task override, e.g. `task=ercp_idm_2cam224_1e-4`."
        )
    return cfg


def data_config_node(cfg: Any):
    data_node = cfg.data.val if cfg.data.get("val") is not None else cfg.data.train
    data_cfg = OmegaConf.create(OmegaConf.to_container(data_node, resolve=True))
    OmegaConf.set_struct(data_cfg, False)
    return data_cfg


def build_model(cfg: Any, checkpoint_path: Path, device: str):
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    # Peek at checkpoint to detect LoRA vs full-weight format.
    print(f"Loading checkpoint ({checkpoint_path.stat().st_size / 1e9:.1f} GB) ...", flush=True)
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    print("Checkpoint loaded, applying weights ...", flush=True)

    is_lora = "lora" in payload

    if is_lora:
        # LoRA checkpoint: base weights come from pretrained init, adapter on top.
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
        # Restore non-backbone params (e.g. ActionDiT action_encoder/head) that
        # are randomly initialised and not part of the pretrained backbone.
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
        else:
            print("WARNING: LoRA checkpoint missing 'non_backbone' key — "
                  "ActionDiT action_encoder/head will be random (likely incorrect).")
        merge_lora(model.mot)
    else:
        # Full-weight checkpoint: skip pretrained init, overwrite entirely.
        cfg.model.skip_dit_load_from_pretrain = True
        model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
        if "mot" in payload:
            model.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            model.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {checkpoint_path}")

    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    del payload
    torch.cuda.empty_cache()
    model.eval()
    return model


def configured_dataset_root(data_cfg: Any) -> Path:
    dataset_dirs = list(data_cfg.dataset_dirs)
    if len(dataset_dirs) != 1:
        raise ValueError(f"Expected exactly one dataset_dir for ERCP eval, got {dataset_dirs}")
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
        raise FileNotFoundError(
            f"Missing text embedding cache: {cache_path}. "
            "Run scripts/precompute_text_embeds.py for this task prompt."
        )
    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"]
    context_mask = payload["mask"].bool()
    context = context.clone()
    context[~context_mask] = 0.0
    # Match RobotVideoDataset behavior for Wan2.2 cached text embeddings.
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
                raise ValueError(f"Unsupported concat_multi_camera for direct episode eval: {self.concat_multi_camera}")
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


def plot_series(
    gt: np.ndarray,
    pred: np.ndarray,
    labels: list[str],
    chunk_starts: np.ndarray,
    title: str,
    ylabel_prefix: str,
    save_path: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to save open-loop plots. "
            "Install it in the FastWAM environment, e.g. `uv pip install matplotlib`."
        ) from exc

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
        ax.set_ylabel(f"{ylabel_prefix} {labels[i]}")
        ax.grid(True, alpha=0.35)
        if i == 0:
            ax.legend()
    axes[-1].set_xlabel("Executed step")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def save_metrics(path: Path, metrics: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=True, indent=2)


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
    """Run open-loop eval for one episode. Returns metrics dict."""
    t_ep = time.perf_counter()

    # --- read episode data ---
    df = read_episode_dataframe(root, info, episode_id)
    raw_state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    raw_action = np.stack(df["action"].to_numpy()).astype(np.float32)
    episode_len = min(len(df), len(raw_state), len(raw_action))
    max_steps = episode_len - 1
    if args.max_steps is not None:
        max_steps = min(max_steps, int(args.max_steps))
    if max_steps <= 0:
        print(f"  [skip] episode {episode_id}: no evaluable transitions", flush=True)
        return {}
    print(f"  episode {episode_id}: {episode_len} frames, {max_steps} evaluable steps", flush=True)

    # --- build reader ---
    reader = DirectEpisodeReader(
        data_cfg=data_cfg,
        stats_path=stats_path,
        dataset_dir=root,
        info=info,
        df=df,
        tasks=tasks,
        episode_id=episode_id,
    )

    # --- output dir ---
    output_dir = resolve_path(args.output_dir) if args.output_dir else default_output_dir(
        checkpoint=checkpoint_path,
        episode_id=episode_id,
        execution_horizon=args.execution_horizon,
        num_inference_steps=args.num_inference_steps,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- run eval loop ---
    processor = reader.processor
    pred_actions: list[np.ndarray] = []
    gt_actions: list[np.ndarray] = []
    pred_states: list[np.ndarray] = []
    gt_states: list[np.ndarray] = []
    chunk_starts: list[int] = []
    infer_times_ms: list[float] = []

    current_step = 0
    chunk_idx = 0
    while current_step < max_steps:
        sample = reader.get(current_step)
        action_horizon = int(sample["action"].shape[0])
        pred_action_norm, elapsed_ms = infer_action_chunk(
            model=model,
            sample=sample,
            action_horizon=action_horizon,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed + chunk_idx,
            rand_device=args.rand_device,
            tiled=bool(args.tiled),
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

        start_out_idx = sum(x.shape[0] for x in pred_actions)
        chunk_starts.append(start_out_idx)
        pred_chunk = pred_action_raw[:steps_to_take]
        gt_action_chunk = raw_action[current_step : current_step + steps_to_take]
        base_state = raw_state[current_step]
        pred_state_chunk = base_state[None, :] + np.cumsum(pred_chunk, axis=0)
        gt_state_chunk = raw_state[current_step + 1 : current_step + 1 + steps_to_take]

        pred_actions.append(pred_chunk)
        gt_actions.append(gt_action_chunk)
        pred_states.append(pred_state_chunk)
        gt_states.append(gt_state_chunk)
        infer_times_ms.append(float(elapsed_ms))

        print(
            f"  chunk={chunk_idx:04d} step={current_step:06d} "
            f"take={steps_to_take:03d} infer_ms={elapsed_ms:.1f}"
        )
        current_step += steps_to_take
        chunk_idx += 1

    # --- aggregate & save ---
    pred_action_arr = np.concatenate(pred_actions, axis=0)
    gt_action_arr = np.concatenate(gt_actions, axis=0)
    pred_state_arr = np.concatenate(pred_states, axis=0)
    gt_state_arr = np.concatenate(gt_states, axis=0)
    chunk_starts_arr = np.asarray(chunk_starts, dtype=np.int64)
    pred_state_cont_arr = raw_state[0][None, :] + np.cumsum(pred_action_arr, axis=0)
    gt_state_cont_arr = raw_state[1 : 1 + pred_action_arr.shape[0]]

    action_diff = pred_action_arr - gt_action_arr
    state_diff = pred_state_arr - gt_state_arr
    metrics = {
        "checkpoint": str(checkpoint_path),
        "stats": str(stats_path),
        "episode_id": int(episode_id),
        "evaluated_steps": int(pred_action_arr.shape[0]),
        "execution_horizon": int(args.execution_horizon),
        "num_inference_steps": int(args.num_inference_steps),
        "num_chunks": int(len(chunk_starts)),
        "action_l1": float(np.mean(np.abs(action_diff))),
        "action_l2": float(np.mean(np.square(action_diff))),
        "state_l1": float(np.mean(np.abs(state_diff))),
        "state_l2": float(np.mean(np.square(state_diff))),
        "mean_infer_ms": float(np.mean(infer_times_ms)),
        "median_infer_ms": float(np.median(infer_times_ms)),
    }

    action_labels = feature_names(info, "action", pred_action_arr.shape[1])
    state_labels = feature_names(info, "observation.state", pred_state_arr.shape[1])
    plot_series(
        gt=gt_action_arr,
        pred=pred_action_arr,
        labels=action_labels,
        chunk_starts=chunk_starts_arr,
        title=f"Episode {episode_id} Open-Loop Actions",
        ylabel_prefix="Action",
        save_path=output_dir / "actions.png",
    )
    plot_series(
        gt=gt_state_arr,
        pred=pred_state_arr,
        labels=state_labels,
        chunk_starts=chunk_starts_arr,
        title=f"Episode {episode_id} Open-Loop State Rollout",
        ylabel_prefix="State",
        save_path=output_dir / "states.png",
    )
    plot_series(
        gt=gt_state_cont_arr,
        pred=pred_state_cont_arr,
        labels=state_labels,
        chunk_starts=np.array([], dtype=np.int64),
        title=f"Episode {episode_id} Continuous State Rollout",
        ylabel_prefix="State",
        save_path=output_dir / "continuous_states.png",
    )
    save_metrics(output_dir / "metrics.json", metrics)
    np.savez_compressed(
        output_dir / "predictions.npz",
        pred_action=pred_action_arr,
        gt_action=gt_action_arr,
        pred_state=pred_state_arr,
        gt_state=gt_state_arr,
        pred_state_continuous=pred_state_cont_arr,
        gt_state_continuous=gt_state_cont_arr,
        chunk_starts=chunk_starts_arr,
        infer_times_ms=np.asarray(infer_times_ms, dtype=np.float32),
    )
    ep_wall = time.perf_counter() - t_ep
    print(f"  Episode {episode_id} done in {ep_wall:.1f}s  action_l1={metrics['action_l1']:.4f}", flush=True)
    return metrics


def main() -> None:
    args, hydra_overrides = parse_args()
    os.chdir(REPO_ROOT)
    setup_logging()

    # --- resolve episode list ---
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

    # --- one-time output dir for cache ---
    first_output_dir = resolve_path(args.output_dir) if args.output_dir else default_output_dir(
        checkpoint=checkpoint_path,
        episode_id=episode_ids[0],
        execution_horizon=args.execution_horizon,
        num_inference_steps=args.num_inference_steps,
    )
    first_output_dir.mkdir(parents=True, exist_ok=True)
    configure_cache_dirs(first_output_dir)
    misc.register_work_dir(first_output_dir)

    total = len(episode_ids)
    print(f"=== Open-loop eval: {total} episode(s), checkpoint={checkpoint_path.name} ===", flush=True)

    # --- one-time: config ---
    print("[1/3] Loading Hydra config ...", flush=True)
    t0 = time.perf_counter()
    cfg = load_cfg(hydra_overrides)
    data_cfg = data_config_node(cfg)
    print(f"      done in {time.perf_counter() - t0:.1f}s", flush=True)

    # --- one-time: dataset metadata ---
    root = configured_dataset_root(data_cfg)
    info = read_info(root)
    tasks = read_tasks(root)
    ensure_matplotlib_available()

    # --- one-time: model ---
    print("[2/3] Building model ...", flush=True)
    t0 = time.perf_counter()
    model = build_model(cfg, checkpoint_path, args.device)
    print(f"      model ready in {time.perf_counter() - t0:.1f}s", flush=True)

    # --- loop episodes ---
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
    print(f"\n{'='*50}", flush=True)
    print(f"  Completed: {len(all_metrics)}/{total} episodes in {wall:.1f}s", flush=True)
    if fail_eps:
        print(f"  Failed: {fail_eps}", flush=True)
    if all_metrics:
        avg_l1 = np.mean([m["action_l1"] for m in all_metrics])
        avg_l2 = np.mean([m["action_l2"] for m in all_metrics])
        print(f"  Mean action_l1={avg_l1:.4f}  action_l2={avg_l2:.4f}", flush=True)
    print(f"{'='*50}", flush=True)


if __name__ == "__main__":
    main()
