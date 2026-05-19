from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


FPS = 30
VIDEO_HEIGHT = 270
VIDEO_WIDTH = 480
CHUNK_SIZE = 1000
DEADZONE_THRESHOLD = 50.0

RAW_CSV_DIR = Path("/mnt/afs/250010147/wanhao/FastWAM/data/raw/csv_data")
CROPPED_VIDEO_ROOT = Path(
    "/mnt/afs/250010147/wanhao/FastWAM/data/ercp_300ep_fastwam_lerobot_cropped/videos/chunk-000"
)
OUTPUT_ROOT = Path("/mnt/afs/250010147/wanhao/FastWAM/data/ercp_300ep_rpm_v1")

RAW_EPISODE_IDS = list(range(1, 301))

PHASE_ORDER = [
    "target_acquisition",
    "target_stabilization",
    "distal_approach",
    "fine_alignment",
    "cannulation_attempt",
    "duct_centering",
    "centerline_navigation",
    "stone_centering",
    "stone_approach_stop",
]

PHASE_TO_TASK_TEXT = {
    "target_acquisition": "Acquire the papilla opening target.",
    "target_stabilization": "Stabilize the papilla opening target.",
    "distal_approach": "Approach the papilla opening from the distal side.",
    "fine_alignment": "Finely align the endoscope with the papilla opening.",
    "cannulation_attempt": "Attempt cannulation through the papilla opening.",
    "duct_centering": "Center the lumen in the endoscopic view.",
    "centerline_navigation": "Navigate along the lumen centerline.",
    "stone_centering": "Center the stone target in the endoscopic view.",
    "stone_approach_stop": "Approach and stop near the centered stone target.",
}
TASK_TO_INDEX = {phase: idx for idx, phase in enumerate(PHASE_ORDER)}


def build_tasks_rows() -> list[dict]:
    return [
        {"task_index": TASK_TO_INDEX[phase], "task": PHASE_TO_TASK_TEXT[phase]}
        for phase in PHASE_ORDER
    ]


def read_csv_episode(csv_path: Path) -> list[dict]:
    with csv_path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def apply_rpm_deadzone(action_raw: list[float]) -> list[float]:
    return [0.0 if abs(value) < DEADZONE_THRESHOLD else value for value in action_raw]


def build_episode_rows(
    rows: list[dict],
    episode_index: int,
    global_index_offset: int,
) -> list[dict]:
    if not rows:
        raise ValueError(f"Episode {episode_index} has no CSV rows.")

    episode_rows: list[dict] = []
    for frame_index, row in enumerate(rows):
        phase = row["phase"].strip()
        if phase not in TASK_TO_INDEX:
            raise ValueError(f"Unknown phase {phase!r} in episode {episode_index}.")

        state = [
            float(row["m2_pos_deg"]),
            float(row["m3_pos_deg"]),
            float(row["m4_pos_deg"]),
            float(row["m2_real_rpm"]),
            float(row["m3_real_rpm"]),
            float(row["m4_real_rpm"]),
        ]
        action_raw = [
            float(row["m2_target_rpm"]),
            float(row["m3_target_rpm"]),
            float(row["m4_target_rpm"]),
        ]
        action = apply_rpm_deadzone(action_raw)

        pair_id = int(row["video_pair_id"])
        episode_rows.append(
            {
                "observation.state": state,
                "action": action,
                "_action_raw": action_raw,
                "timestamp": (pair_id - 1) / FPS,
                "frame_index": frame_index,
                "episode_index": episode_index,
                "index": global_index_offset + frame_index,
                "task_index": TASK_TO_INDEX[phase],
            }
        )

    return episode_rows


def count_deadzone_zeroed_frames(episode_rows: list[dict]) -> int:
    return sum(
        1
        for row in episode_rows
        if any(
            cleaned == 0.0 and raw != 0.0
            for cleaned, raw in zip(row["action"], row["_action_raw"])
        )
    )


def compute_episode_stats(episode_rows: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    states = np.asarray([row["observation.state"] for row in episode_rows], dtype=np.float32)
    actions = np.asarray([row["action"] for row in episode_rows], dtype=np.float32)

    def _stats(array: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "min": np.min(array, axis=0),
            "max": np.max(array, axis=0),
            "mean": np.mean(array, axis=0),
            "std": np.std(array, axis=0),
            "count": np.array([len(array)], dtype=np.int64),
        }

    return {
        "observation.state": _stats(states),
        "action": _stats(actions),
    }


def build_info_json(total_episodes: int, total_frames: int) -> dict:
    video_info = {
        "video.height": VIDEO_HEIGHT,
        "video.width": VIDEO_WIDTH,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": FPS,
        "video.channels": 3,
        "has_audio": False,
    }
    return {
        "codebase_version": "v2.1",
        "robot_type": "ercp_endoscope",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": len(PHASE_ORDER),
        "total_videos": total_episodes * 2,
        "total_chunks": 1,
        "chunks_size": CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [6],
                "names": [
                    [
                        "m2_pos_deg",
                        "m3_pos_deg",
                        "m4_pos_deg",
                        "m2_real_rpm",
                        "m3_real_rpm",
                        "m4_real_rpm",
                    ]
                ],
            },
            "action": {
                "dtype": "float32",
                "shape": [3],
                "names": [["m2_target_rpm", "m3_target_rpm", "m4_target_rpm"]],
            },
            "observation.images.mother": {
                "dtype": "video",
                "shape": [3, VIDEO_HEIGHT, VIDEO_WIDTH],
                "names": ["channels", "height", "width"],
                "info": dict(video_info),
            },
            "observation.images.child": {
                "dtype": "video",
                "shape": [3, VIDEO_HEIGHT, VIDEO_WIDTH],
                "names": ["channels", "height", "width"],
                "info": dict(video_info),
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }


def _serialize_stats(stats: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, list]]:
    serialized: dict[str, dict[str, list]] = {}
    for feature_key, feature_stats in stats.items():
        serialized[feature_key] = {}
        for stat_key, values in feature_stats.items():
            serialized[feature_key][stat_key] = values.tolist()
    return serialized


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fixed_float_list(values: list[list[float]], width: int) -> pa.Array:
    return pa.array(values, type=pa.list_(pa.float32(), width))


def _build_episode_table(episode_rows: list[dict]) -> pa.Table:
    return pa.table(
        {
            "observation.state": _fixed_float_list(
                [row["observation.state"] for row in episode_rows], 6
            ),
            "action": _fixed_float_list([row["action"] for row in episode_rows], 3),
            "timestamp": pa.array(
                [row["timestamp"] for row in episode_rows], type=pa.float32()
            ),
            "frame_index": pa.array(
                [row["frame_index"] for row in episode_rows], type=pa.int64()
            ),
            "episode_index": pa.array(
                [row["episode_index"] for row in episode_rows], type=pa.int64()
            ),
            "index": pa.array(
                [row["index"] for row in episode_rows], type=pa.int64()
            ),
            "task_index": pa.array(
                [row["task_index"] for row in episode_rows], type=pa.int64()
            ),
        }
    )


def _episode_tasks(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        phase = row["phase"].strip()
        task_text = PHASE_TO_TASK_TEXT[phase]
        if task_text not in seen:
            seen.append(task_text)
    return seen


def copy_episode_videos(
    raw_episode_id: int,
    new_episode_index: int,
    output_root: Path,
) -> None:
    # raw_id is 1-indexed, cropped dataset episode index is 0-indexed
    old_episode_index = raw_episode_id - 1
    chunk_index = new_episode_index // CHUNK_SIZE

    for cam in ("mother", "child"):
        src = (
            CROPPED_VIDEO_ROOT
            / f"observation.images.{cam}"
            / f"episode_{old_episode_index:06d}.mp4"
        )
        dst = (
            output_root
            / f"videos/chunk-{chunk_index:03d}/observation.images.{cam}"
            / f"episode_{new_episode_index:06d}.mp4"
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)


def convert_dataset() -> None:
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Output directory already exists: {OUTPUT_ROOT}")

    tasks_rows = build_tasks_rows()
    episodes_rows: list[dict] = []
    episodes_stats_rows: list[dict] = []
    total_frames = 0

    for new_index, raw_id in enumerate(RAW_EPISODE_IDS):
        csv_path = RAW_CSV_DIR / f"data_{raw_id:03d}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")

        csv_rows = read_csv_episode(csv_path)
        print(f"[{new_index}] raw_id={raw_id}  rows={len(csv_rows)}")

        episode_rows = build_episode_rows(
            csv_rows,
            episode_index=new_index,
            global_index_offset=total_frames,
        )
        n_frames = len(episode_rows)
        n_zeroed = count_deadzone_zeroed_frames(episode_rows)
        print(f"  deadzone zeroed: {n_zeroed}/{n_frames} frames ({100 * n_zeroed / n_frames:.1f}%)")
        episode_stats = compute_episode_stats(episode_rows)

        chunk_index = new_index // CHUNK_SIZE
        parquet_path = (
            OUTPUT_ROOT
            / f"data/chunk-{chunk_index:03d}/episode_{new_index:06d}.parquet"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_build_episode_table(episode_rows), parquet_path)

        copy_episode_videos(raw_id, new_index, OUTPUT_ROOT)

        episodes_rows.append(
            {
                "episode_index": new_index,
                "episode_id": f"ercp_ep{raw_id:03d}",
                "length": len(csv_rows),
                "tasks": _episode_tasks(csv_rows),
            }
        )
        episodes_stats_rows.append(
            {
                "episode_index": new_index,
                "stats": _serialize_stats(episode_stats),
            }
        )
        total_frames += len(csv_rows)

    _write_json(
        OUTPUT_ROOT / "meta/info.json",
        build_info_json(len(RAW_EPISODE_IDS), total_frames),
    )
    _write_jsonl(OUTPUT_ROOT / "meta/tasks.jsonl", tasks_rows)
    _write_jsonl(OUTPUT_ROOT / "meta/episodes.jsonl", episodes_rows)
    _write_jsonl(OUTPUT_ROOT / "meta/episodes_stats.jsonl", episodes_stats_rows)

    print(f"\nDone: {len(RAW_EPISODE_IDS)} episodes, {total_frames} total frames")
    print(f"Output: {OUTPUT_ROOT}")


if __name__ == "__main__":
    convert_dataset()
