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
from pathlib import Path

import cv2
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

# Action denormalization (q01/q99 from dataset_stats)
ACTION_Q01 = np.array([-550.0, -2000.0, -700.0], dtype=np.float32)
ACTION_Q99 = np.array([536.0, 2000.0, 2000.0], dtype=np.float32)

# State normalization (proprio)
STATE_Q01 = np.array([-126.26, -601.63, -793.38, -572.0, -1974.0, -666.3], dtype=np.float32)
STATE_Q99 = np.array([1557.84, 601.84, 749.35, 571.33, 2031.6, 2001.44], dtype=np.float32)

# Safety
RPM_DEADZONE = 50.0
MAX_RPM = np.array([550, 2000, 2000], dtype=np.float32)

# Model
IMG_SIZE = 224
NUM_VIDEO_FRAMES = 33  # 1 input + 32 future
ACTION_HORIZON = 32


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
    from eval_ercp_open_loop_rpm import data_config_node, infer_stats_path

    from hydra import compose, initialize_config_dir
    config_path = str(REPO_ROOT / "configs")
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])

    data_cfg = data_config_node(cfg)
    stats_path = infer_stats_path(Path(checkpoint_path), explicit_stats=None)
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
        print(f"[WARN] Text embedding cache not found: {cache_file}")
        return None, None

    cached = torch.load(str(cache_file), map_location=device, weights_only=True)
    context = cached["context"]  # [seq_len, dim]
    context_mask = cached["context_mask"]  # [seq_len]
    return context, context_mask


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def crop_and_resize(frame: np.ndarray, crop_box: tuple) -> np.ndarray:
    """Crop ROI from 1920x1080 frame and resize to 224x224."""
    x1, y1, x2, y2 = crop_box
    cropped = frame[y1:y2, x1:x2]
    resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return resized


def frame_to_tensor(frame_bgr: np.ndarray, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Convert BGR uint8 [H,W,3] to normalized tensor [3,H,W] in [-1,1]."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Action denormalization
# ---------------------------------------------------------------------------

def denormalize_action(action_norm: np.ndarray) -> np.ndarray:
    """Convert normalized [-1,1] action to raw RPM.

    Formula: raw = (norm + 1) / 2 * (q99 - q01) + q01
    """
    raw = (action_norm + 1.0) / 2.0 * (ACTION_Q99 - ACTION_Q01) + ACTION_Q01
    # Deadzone
    raw[np.abs(raw) < RPM_DEADZONE] = 0.0
    # Clip
    raw = np.clip(raw, -MAX_RPM, MAX_RPM)
    return raw.astype(np.int32)


def normalize_state(state_raw: np.ndarray) -> np.ndarray:
    """Normalize raw state [6] to [-1,1] using q01/q99."""
    return (state_raw - STATE_Q01) / (STATE_Q99 - STATE_Q01) * 2.0 - 1.0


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
            except Exception:
                pass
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

    # 1. Load model
    print("Loading model...")
    model = load_model(args.checkpoint, args.task, args.device)
    model_dtype = next(model.parameters()).dtype

    # 2. Load text context
    print("Loading text embedding...")
    context, context_mask = load_text_context(args.checkpoint, args.task, args.device)

    # 3. Open cameras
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

                # To tensor — use mother as input_image (primary view)
                input_image = frame_to_tensor(img_mother, args.device, model_dtype)

                # Get state (proprio)
                if motor is not None:
                    state_raw = motor.get_state()
                else:
                    state_raw = np.zeros(6, dtype=np.float32)
                state_norm = normalize_state(state_raw)
                proprio = torch.from_numpy(state_norm).to(device=args.device, dtype=model_dtype)

                # Inference
                t0 = time.perf_counter()
                action_norm = run_inference(
                    model, input_image, proprio, context, context_mask,
                    args.device, args.num_inference_steps,
                )
                infer_ms = (time.perf_counter() - t0) * 1000

                # Denormalize
                action_rpm = np.array([denormalize_action(a) for a in action_norm])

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
