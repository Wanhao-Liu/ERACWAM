from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "run"


def direction_accuracy(pred: np.ndarray, gt: np.ndarray, threshold: float = 5.0) -> float:
    pred_sign = np.sign(pred) * (np.abs(pred) > threshold).astype(np.float32)
    gt_sign = np.sign(gt) * (np.abs(gt) > threshold).astype(np.float32)
    return float(np.mean(pred_sign == gt_sign))


def still_false_positive_rate(
    pred: np.ndarray,
    gt: np.ndarray,
    still_thresh: float = 5.0,
    pred_thresh: float = 20.0,
) -> float:
    still_mask = np.abs(gt) <= still_thresh
    if still_mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(pred[still_mask]) > pred_thresh))


def motion_amplitude_ratio(
    pred: np.ndarray,
    gt: np.ndarray,
    motion_thresh: float = 20.0,
) -> float:
    motion_mask = np.abs(gt) > motion_thresh
    if motion_mask.sum() == 0:
        return 1.0
    gt_amp = np.mean(np.abs(gt[motion_mask]))
    if gt_amp < 1e-6:
        return 1.0
    return float(np.mean(np.abs(pred[motion_mask])) / gt_amp)


class CausalMeanActionEnsembler:
    def __init__(self):
        self._cache: dict[int, list[np.ndarray]] = {}

    def add_actions(self, action_chunk: np.ndarray, start_step: int) -> None:
        if action_chunk.ndim != 2:
            raise ValueError(f"Expected action_chunk shape [T, D], got {tuple(action_chunk.shape)}")
        for offset, action in enumerate(action_chunk):
            self._cache.setdefault(start_step + offset, []).append(action)

    def get_action(self, step: int) -> np.ndarray:
        preds = self._cache.get(step)
        if not preds:
            raise ValueError(f"No actions cached for step {step}")
        return np.mean(np.stack(preds, axis=0), axis=0)

    def get_support_count(self, step: int) -> int:
        preds = self._cache.get(step)
        return 0 if preds is None else len(preds)

    def cleanup(self, before_step: int) -> None:
        stale_keys = [step for step in self._cache if step < before_step]
        for step in stale_keys:
            del self._cache[step]


def default_output_dir(
    checkpoint: Path,
    episode_id: int,
    execution_horizon: int,
    num_inference_steps: int,
    use_atc: bool,
    teacher_forcing: bool = False,
) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    if len(checkpoint.parents) >= 4:
        run_name = f"{checkpoint.parents[3].name}_{checkpoint.parents[2].name}"
    else:
        run_name = checkpoint.stem
    suffix = "_atc-mean" if use_atc else ""
    if teacher_forcing:
        suffix += "_tf"
    return (
        repo_root
        / "open_loop"
        / "results"
        / safe_name(run_name)
        / f"episode_{episode_id:06d}_h{execution_horizon}_steps{num_inference_steps}_{checkpoint.stem}{suffix}"
    )


def aggregate_executed_predictions(
    chunk_predictions: list[np.ndarray],
    chunk_start_steps: list[int],
    executed_steps_per_chunk: list[int],
    use_atc: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (len(chunk_predictions) == len(chunk_start_steps) == len(executed_steps_per_chunk)):
        raise ValueError("chunk_predictions, chunk_start_steps, and executed_steps_per_chunk must have the same length.")

    raw_chunks: list[np.ndarray] = []
    atc_chunks: list[np.ndarray] = []
    support_counts: list[np.ndarray] = []
    ensembler = CausalMeanActionEnsembler()

    for chunk_pred, start_step, steps_to_take in zip(
        chunk_predictions,
        chunk_start_steps,
        executed_steps_per_chunk,
    ):
        raw_chunk = chunk_pred[:steps_to_take]
        raw_chunks.append(raw_chunk)

        if not use_atc:
            atc_chunks.append(raw_chunk)
            support_counts.append(np.ones(steps_to_take, dtype=np.int64))
            continue

        ensembler.add_actions(chunk_pred, start_step)
        atc_chunk = []
        chunk_support = []
        for step in range(start_step, start_step + steps_to_take):
            atc_chunk.append(ensembler.get_action(step))
            chunk_support.append(ensembler.get_support_count(step))
        atc_chunks.append(np.asarray(atc_chunk, dtype=np.float32))
        support_counts.append(np.asarray(chunk_support, dtype=np.int64))
        ensembler.cleanup(start_step + steps_to_take)

    return (
        np.concatenate(raw_chunks, axis=0),
        np.concatenate(atc_chunks, axis=0),
        np.concatenate(support_counts, axis=0),
    )


def build_metrics_payload(
    checkpoint_path: Path,
    stats_path: Path,
    episode_id: int,
    execution_horizon: int,
    num_inference_steps: int,
    num_chunks: int,
    action_horizon: int,
    infer_times_ms: list[float],
    gt_action_arr: np.ndarray,
    pred_action_arr: np.ndarray,
    action_labels: list[str],
    use_atc: bool,
    raw_pred_action_arr: np.ndarray,
    atc_support_count: np.ndarray,
) -> dict:
    action_diff = pred_action_arr - gt_action_arr
    raw_action_diff = raw_pred_action_arr - gt_action_arr

    per_dim_dir_acc = {}
    per_dim_l1 = {}
    raw_per_dim_dir_acc = {}
    raw_per_dim_l1 = {}
    for dim, label in enumerate(action_labels):
        per_dim_dir_acc[label] = direction_accuracy(pred_action_arr[:, dim], gt_action_arr[:, dim])
        per_dim_l1[label] = float(np.mean(np.abs(action_diff[:, dim])))
        raw_per_dim_dir_acc[label] = direction_accuracy(raw_pred_action_arr[:, dim], gt_action_arr[:, dim])
        raw_per_dim_l1[label] = float(np.mean(np.abs(raw_action_diff[:, dim])))

    metrics = {
        "checkpoint": str(checkpoint_path),
        "stats": str(stats_path),
        "episode_id": int(episode_id),
        "evaluated_steps": int(pred_action_arr.shape[0]),
        "execution_horizon": int(execution_horizon),
        "num_inference_steps": int(num_inference_steps),
        "num_chunks": int(num_chunks),
        "action_horizon": int(action_horizon),
        "atc_enabled": bool(use_atc),
        "action_l1": float(np.mean(np.abs(action_diff))),
        "action_l2": float(np.mean(np.square(action_diff))),
        "direction_accuracy": direction_accuracy(pred_action_arr, gt_action_arr),
        "still_false_positive_rate": still_false_positive_rate(pred_action_arr, gt_action_arr),
        "motion_amplitude_ratio": motion_amplitude_ratio(pred_action_arr, gt_action_arr),
        "per_dim_direction_accuracy": per_dim_dir_acc,
        "per_dim_action_l1": per_dim_l1,
        "mean_infer_ms": float(np.mean(infer_times_ms)),
        "median_infer_ms": float(np.median(infer_times_ms)),
    }
    if use_atc:
        metrics.update(
            {
                "atc_mode": "causal_mean",
                "mean_atc_support_count": float(np.mean(atc_support_count)),
                "max_atc_support_count": int(np.max(atc_support_count)),
                "raw_action_l1": float(np.mean(np.abs(raw_action_diff))),
                "raw_action_l2": float(np.mean(np.square(raw_action_diff))),
                "raw_direction_accuracy": direction_accuracy(raw_pred_action_arr, gt_action_arr),
                "raw_still_false_positive_rate": still_false_positive_rate(raw_pred_action_arr, gt_action_arr),
                "raw_motion_amplitude_ratio": motion_amplitude_ratio(raw_pred_action_arr, gt_action_arr),
                "raw_per_dim_direction_accuracy": raw_per_dim_dir_acc,
                "raw_per_dim_action_l1": raw_per_dim_l1,
            }
        )
    return metrics


def build_prediction_payload(
    pred_action_arr: np.ndarray,
    gt_action_arr: np.ndarray,
    chunk_starts_arr: np.ndarray,
    infer_times_ms: np.ndarray,
    use_atc: bool,
    raw_pred_action_arr: np.ndarray,
    atc_support_count: np.ndarray,
) -> dict[str, np.ndarray]:
    payload = {
        "pred_action": pred_action_arr,
        "gt_action": gt_action_arr,
        "chunk_starts": chunk_starts_arr,
        "infer_times_ms": infer_times_ms,
    }
    if use_atc:
        payload.update(
            {
                "pred_action_raw": raw_pred_action_arr,
                "pred_action_atc": pred_action_arr,
                "atc_support_count": atc_support_count,
            }
        )
    return payload
