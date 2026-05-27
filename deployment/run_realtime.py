#!/usr/bin/env python3
"""FastWAM ERCP real-time inference + motor control.

Single-process, single-machine deployment:
  5090 GPU (inference) + Serial (motor) + USB cameras on the same box.

Usage:
    python deployment/run_realtime.py \
        --checkpoint runs/.../step_025000_lora.pt \
        --task ercp_idm_2cam224_1e-4_lora_qq_rpm \
        --serial_port COM4 \
        --camera_ids 0 2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from dataclasses import dataclass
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Crop boxes (from ercp_crop_config.json, original 1920x1080)
CROP_MOTHER = (667, 113, 1834, 958)  # x1, y1, x2, y2
CROP_CHILD = (256, 1, 1672, 1072)

# Safety
RPM_DEADZONE = 50.0
MAX_RPM = np.array([550, 2000, 2000], dtype=np.float32)

# Model
IMG_SIZE = 224
NUM_VIDEO_FRAMES = 33  # 1 input + 32 future
ACTION_HORIZON = 32
TASK_FACTORED = "ercp_idm_2cam224_1e-4_lora_qq_rpm"
TASK_BASELINE = "ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline"
SERIAL_WARNING_INTERVAL_S = 1.0


def _cv2():
    import cv2

    return cv2


def _stats_path_for_checkpoint(checkpoint_path: str | Path) -> Path:
    checkpoint = Path(checkpoint_path)
    if len(checkpoint.parents) < 3:
        raise FileNotFoundError(f"dataset_stats.json not found next to checkpoint run: {checkpoint}")
    stats_path = checkpoint.parents[2] / "dataset_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"dataset_stats.json not found next to checkpoint run: {stats_path}")
    return stats_path


def validate_task_matches_checkpoint(checkpoint_path: str | Path, task: str) -> None:
    checkpoint = Path(checkpoint_path)
    parts = set(checkpoint.parts)
    expected = None
    if TASK_BASELINE in parts:
        expected = TASK_BASELINE
    elif TASK_FACTORED in parts:
        expected = TASK_FACTORED
    elif checkpoint.is_file():
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        metadata = payload.get("metadata") if isinstance(payload, dict) else None
        if isinstance(metadata, dict):
            expected = metadata.get("task")
    if expected is not None and task != expected:
        raise ValueError(
            f"checkpoint/task mismatch: checkpoint appears to be for `{expected}`, "
            f"but --task is `{task}`."
        )


def validate_execute_steps(execute_steps: int) -> int:
    execute_steps = int(execute_steps)
    if execute_steps < 1 or execute_steps > ACTION_HORIZON:
        raise ValueError(f"`execute_steps` must be in [1, {ACTION_HORIZON}], got {execute_steps}")
    return execute_steps


def should_log_serial_warning(last_warning_time: float, now: float) -> bool:
    return now - last_warning_time >= SERIAL_WARNING_INTERVAL_S


@dataclass(frozen=True)
class DeploymentNormalizer:
    action_q01: np.ndarray
    action_q99: np.ndarray
    state_min: np.ndarray
    state_max: np.ndarray

    @classmethod
    def from_stats(cls, stats: dict) -> "DeploymentNormalizer":
        action_stats = stats["action"]["default"]
        state_stats = stats["state"]["default"]
        return cls(
            action_q01=np.asarray(action_stats["global_q01"], dtype=np.float32),
            action_q99=np.asarray(action_stats["global_q99"], dtype=np.float32),
            state_min=np.asarray(state_stats["global_min"], dtype=np.float32),
            state_max=np.asarray(state_stats["global_max"], dtype=np.float32),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "DeploymentNormalizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_stats(json.load(f))

    def normalize_state(self, state_raw: np.ndarray) -> np.ndarray:
        state_raw = np.asarray(state_raw, dtype=np.float32)
        return (state_raw - self.state_min) / (self.state_max - self.state_min) * 2.0 - 1.0

    def denormalize_action(self, action_norm: np.ndarray) -> np.ndarray:
        action_norm = np.asarray(action_norm, dtype=np.float32)
        raw = (action_norm + 1.0) / 2.0 * (self.action_q99 - self.action_q01) + self.action_q01
        raw[np.abs(raw) < RPM_DEADZONE] = 0.0
        raw = np.clip(raw, -MAX_RPM, MAX_RPM)
        return raw.astype(np.int32)


def load_deployment_normalizer(checkpoint_path: str | Path) -> DeploymentNormalizer:
    try:
        return DeploymentNormalizer.from_json(_stats_path_for_checkpoint(checkpoint_path))
    except FileNotFoundError:
        payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        if "dataset_stats" not in payload:
            raise FileNotFoundError(
                "dataset_stats not found next to checkpoint run and not embedded in checkpoint payload."
            )
        return DeploymentNormalizer.from_stats(payload["dataset_stats"])


def load_cached_text_context(cache_file: str | Path, device: str):
    cached = torch.load(str(cache_file), map_location=device, weights_only=True)
    context = cached["context"]
    context_mask = cached["mask"].bool()
    context[~context_mask] = 0.0
    context_mask = torch.ones_like(context_mask)
    return context, context_mask


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, task: str, device: str):
    from hydra import compose, initialize_config_dir
    from eval_ercp_open_loop_rpm import build_model

    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])

    model = build_model(cfg, Path(checkpoint_path), device)
    model.eval()
    return model


def load_text_context(checkpoint_path: str, task: str, device: str):
    """Load pre-cached text embedding for the task prompt."""
    import hashlib
    from eval_ercp_open_loop_rpm import data_config_node

    from hydra import compose, initialize_config_dir
    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])

    data_cfg = data_config_node(cfg)
    dataset_dir = Path(data_cfg.dataset_dirs[0])

    # Read tasks
    from eval_ercp_open_loop_rpm import read_tasks
    tasks_map = read_tasks(dataset_dir)

    # Use task_index=0 as default prompt
    task_text = tasks_map.get(0, "default")
    DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
    prompt = DEFAULT_PROMPT.format(task=task_text)

    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_dir = Path(data_cfg.text_embedding_cache_dir)
    cache_file = cache_dir / f"{prompt_hash}.t5_len128.wan22ti2v5b.pt"

    if not cache_file.exists():
        raise FileNotFoundError(
            f"Text embedding cache not found: {cache_file}. "
            "Run scripts/precompute_text_embeds.py for this task first."
        )

    return load_cached_text_context(cache_file, device=device)


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def crop_and_resize(frame: np.ndarray, crop_box: tuple) -> np.ndarray:
    """Crop ROI from 1920x1080 frame and resize to 224x224."""
    cv2 = _cv2()
    x1, y1, x2, y2 = crop_box
    cropped = frame[y1:y2, x1:x2]
    resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return resized


def frame_to_tensor(frame_bgr: np.ndarray, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Convert BGR uint8 [H,W,3] to normalized tensor [3,H,W] in [-1,1]."""
    cv2 = _cv2()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.to(device=device, dtype=dtype)


def prepare_dual_camera_input(
    mother_bgr: np.ndarray,
    child_bgr: np.ndarray,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    mother = frame_to_tensor(mother_bgr, device=device, dtype=dtype)
    child = frame_to_tensor(child_bgr, device=device, dtype=dtype)
    return torch.cat([mother, child], dim=-1)


# ---------------------------------------------------------------------------
# Serial communication
# ---------------------------------------------------------------------------

class SerialMotorController:
    def __init__(self, port: str, baudrate: int = 115200):
        import serial as pyserial
        self.ser = pyserial.Serial(port, baudrate, timeout=0.1)
        self.motor_speeds = [0] * 8
        self.motor_ticks = [0] * 8
        self.motor_rpms = [0] * 8
        self._running = True
        self._lock = threading.Lock()
        # Start read thread
        self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._read_thread.start()
        print(f"[Serial] Connected: {port} @ {baudrate}")

    def send_command(self, m2_rpm: int, m3_rpm: int, m4_rpm: int):
        """Send motor command (control_mode=1 mapping)."""
        with self._lock:
            self.motor_speeds[0] = m2_rpm
            self.motor_speeds[1] = -m2_rpm  # roller pair reversed
            self.motor_speeds[2] = m3_rpm
            self.motor_speeds[3] = m4_rpm
            # Group 2 stays zero
        cmd = "cmd," + ",".join(map(str, self.motor_speeds)) + "\n"
        try:
            self.ser.write(cmd.encode("ascii"))
        except Exception as e:
            print(f"[Serial][TX] error: {e}")

    def stop(self):
        """Emergency stop: all motors to zero."""
        self.send_command(0, 0, 0)

    def get_state(self) -> np.ndarray:
        """Return current state [m2_pos_deg, m3_pos_deg, m4_pos_deg, m2_rpm, m3_rpm, m4_rpm]."""
        # Convert ticks to degrees (gear_ratio=36, encoder_res=8192)
        gear = 36.0
        enc = 8192.0
        with self._lock:
            m2_deg = self.motor_ticks[0] * 360.0 / (enc * gear)
            m3_deg = self.motor_ticks[2] * 360.0 / (enc * gear)
            m4_deg = self.motor_ticks[3] * 360.0 / (enc * gear)
            m2_rpm = float(self.motor_rpms[0])
            m3_rpm = float(self.motor_rpms[2])
            m4_rpm = float(self.motor_rpms[3])
        return np.array([m2_deg, m3_deg, m4_deg, m2_rpm, m3_rpm, m4_rpm], dtype=np.float32)

    def _read_loop(self):
        pattern = re.compile(r"angle" + r",\s*(-?\d+)" * 8 + r",rpm" + r",\s*(-?\d+)" * 8)
        buf = ""
        last_warning_time = 0.0
        while self._running:
            try:
                if self.ser.in_waiting:
                    raw = self.ser.read(self.ser.in_waiting).decode("utf-8", errors="ignore")
                    buf += raw
                    # Parse complete lines
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        m = pattern.search(line)
                        if m:
                            with self._lock:
                                for i in range(8):
                                    self.motor_ticks[i] = int(m.group(i + 1))
                                    self.motor_rpms[i] = int(m.group(i + 9))
            except Exception as e:
                now = time.perf_counter()
                if should_log_serial_warning(last_warning_time, now):
                    print(f"[Serial][RX] warning: {e}")
                    last_warning_time = now
            time.sleep(0.005)

    def close(self):
        self._running = False
        self.stop()
        self.ser.close()


# ---------------------------------------------------------------------------
# Main control loop
# ---------------------------------------------------------------------------

def run_inference(model, input_image: torch.Tensor, proprio: torch.Tensor,
                  context, context_mask, device: str,
                  num_inference_steps: int = 10) -> np.ndarray:
    """Run FastWAM inference, return normalized action [32, 3]."""
    with torch.inference_mode():
        out = model.infer_action(
            prompt=None,
            input_image=input_image,
            action_horizon=ACTION_HORIZON,
            num_video_frames=NUM_VIDEO_FRAMES,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            seed=None,  # random each time for diversity
            rand_device="cpu",
            tiled=False,
        )
    return out["action"].detach().cpu().numpy()  # [32, 3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="LoRA checkpoint path")
    parser.add_argument("--task", default="ercp_idm_2cam224_1e-4_lora_qq_rpm")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--serial_port", default="COM4")
    parser.add_argument("--camera_ids", nargs=2, type=int, default=[0, 2],
                        help="Camera IDs: mother child")
    parser.add_argument("--execute_steps", type=int, default=8,
                        help="Steps to execute per inference (1-32)")
    parser.add_argument("--control_freq", type=float, default=30.0,
                        help="Control loop frequency in Hz")
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--dry_run", action="store_true",
                        help="No serial output, just print actions")
    args = parser.parse_args()
    args.execute_steps = validate_execute_steps(args.execute_steps)
    validate_task_matches_checkpoint(args.checkpoint, args.task)
    normalizer = load_deployment_normalizer(args.checkpoint)

    # 1. Load model
    print("Loading model...")
    model = load_model(args.checkpoint, args.task, args.device)
    model_dtype = next(model.parameters()).dtype

    # 2. Load text context
    print("Loading text embedding...")
    context, context_mask = load_text_context(args.checkpoint, args.task, args.device)

    # 3. Open cameras
    cv2 = _cv2()
    print(f"Opening cameras {args.camera_ids}...")
    cap_mother = cv2.VideoCapture(args.camera_ids[0])
    cap_child = cv2.VideoCapture(args.camera_ids[1])
    cap_mother.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap_mother.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap_child.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap_child.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not cap_mother.isOpened() or not cap_child.isOpened():
        print("[ERROR] Failed to open cameras")
        return

    # 4. Open serial
    motor = None
    if not args.dry_run:
        print(f"Opening serial {args.serial_port}...")
        motor = SerialMotorController(args.serial_port)
    else:
        print("[DRY RUN] No serial output")

    # 5. Control loop
    print(f"\n{'='*50}")
    print(f"FastWAM ERCP Real-time Control")
    print(f"  execute_steps: {args.execute_steps}")
    print(f"  control_freq: {args.control_freq} Hz")
    print(f"  inference_steps: {args.num_inference_steps}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*50}\n")

    action_buffer = np.zeros((0, 3), dtype=np.int32)
    buffer_idx = 0
    period = 1.0 / args.control_freq
    step_count = 0

    try:
        while True:
            loop_start = time.perf_counter()

            # Need new inference?
            if buffer_idx >= len(action_buffer):
                # Capture frames
                ret1, frame_mother = cap_mother.read()
                ret2, frame_child = cap_child.read()
                if not ret1 or not ret2:
                    print("[WARN] Camera read failed, retrying...")
                    time.sleep(0.01)
                    continue

                # Crop + resize
                img_mother = crop_and_resize(frame_mother, CROP_MOTHER)
                img_child = crop_and_resize(frame_child, CROP_CHILD)

                # Match training input: two 224x224 camera views concatenated horizontally.
                input_image = prepare_dual_camera_input(img_mother, img_child, args.device, model_dtype)

                # Get state (proprio)
                if motor is not None:
                    state_raw = motor.get_state()
                else:
                    state_raw = np.zeros(6, dtype=np.float32)
                state_norm = normalizer.normalize_state(state_raw)
                proprio = torch.from_numpy(state_norm).to(device=args.device, dtype=model_dtype)

                if motor is not None:
                    motor.stop()

                # Inference
                t0 = time.perf_counter()
                action_norm = run_inference(
                    model, input_image, proprio, context, context_mask,
                    args.device, args.num_inference_steps,
                )
                infer_ms = (time.perf_counter() - t0) * 1000

                # Denormalize
                action_rpm = np.array([normalizer.denormalize_action(a) for a in action_norm])

                # Take first execute_steps
                action_buffer = action_rpm[:args.execute_steps]
                buffer_idx = 0

                print(f"[step {step_count}] infer={infer_ms:.0f}ms, "
                      f"chunk_rpm: [{action_buffer[0]}...{action_buffer[-1]}]")

            # Execute current action
            action = action_buffer[buffer_idx]
            if motor is not None:
                motor.send_command(int(action[0]), int(action[1]), int(action[2]))
            else:
                if buffer_idx == 0:
                    print(f"  exec: m2={action[0]:+4d} m3={action[1]:+5d} m4={action[2]:+5d}")

            buffer_idx += 1
            step_count += 1

            # Maintain control frequency
            elapsed = time.perf_counter() - loop_start
            sleep_time = period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C received")
    finally:
        if motor is not None:
            motor.stop()
            motor.close()
        cap_mother.release()
        cap_child.release()
        print("Shutdown complete.")


if __name__ == "__main__":
    main()
