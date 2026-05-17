from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


FPS = 30
VIDEO_HEIGHT = 270
VIDEO_WIDTH = 480
CHUNK_SIZE = 1000

RAW_CSV_DIR = Path(
    "/mnt/afs/250010147/wanhao/ERCP_StarVLA_Baseline/ERCP/Data/raw/csv_data"
)
RAW_VIDEO_DIR = Path(
    "/mnt/afs/250010147/wanhao/ERCP_StarVLA_Baseline/ERCP/Data/raw/video"
)
OUTPUT_ROOT = Path(
    "/mnt/afs/250010147/wanhao/FastWAM/data/ercp_300ep_fastwam_lerobot"
)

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


def build_episode_rows(
    rows: list[dict],
    episode_index: int,
    global_index_offset: int,
) -> list[dict]:
    if not rows:
        raise ValueError(f"Episode {episode_index} has no CSV rows.")

    episode_rows: list[dict] = []
    states: list[list[float]] = []
    for row in rows:
        phase = row["phase"].strip()
        if phase not in TASK_TO_INDEX:
            raise ValueError(f"Unknown phase {phase!r} in episode {episode_index}.")
        states.append(
            [
                float(row["m2_pos_deg"]),
                float(row["m3_pos_deg"]),
                float(row["m4_pos_deg"]),
            ]
        )

    actions: list[list[float]] = []
    for idx in range(len(states) - 1):
        curr = states[idx]
        nxt = states[idx + 1]
        actions.append([nxt[0] - curr[0], nxt[1] - curr[1], nxt[2] - curr[2]])
    actions.append([0.0, 0.0, 0.0])

    for frame_index, row in enumerate(rows):
        pair_id = int(row["video_pair_id"])
        phase = row["phase"].strip()
        episode_rows.append(
            {
                "observation.state": states[frame_index],
                "action": actions[frame_index],
                "timestamp": (pair_id - 1) / FPS,
                "frame_index": frame_index,
                "episode_index": episode_index,
                "index": global_index_offset + frame_index,
                "task_index": TASK_TO_INDEX[phase],
            }
        )

    return episode_rows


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
                "shape": [3],
                "names": [["m2_pos_deg", "m3_pos_deg", "m4_pos_deg"]],
            },
            "action": {
                "dtype": "float32",
                "shape": [3],
                "names": [["delta_m2", "delta_m3", "delta_m4"]],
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


def _serialize_stats(stats: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, list[float] | list[int]]]:
    serialized: dict[str, dict[str, list[float] | list[int]]] = {}
    for feature_key, feature_stats in stats.items():
        serialized[feature_key] = {}
        for stat_key, values in feature_stats.items():
            serialized[feature_key][stat_key] = values.tolist()
    return serialized


def count_video_frames(video_path: Path) -> int:
    frame_count = 0
    with av.open(str(video_path)) as container:
        for frame_count, _ in enumerate(container.decode(video=0), start=1):
            pass
    return frame_count


def validate_frame_count_alignment(expected_frames: int, actual_frames: int) -> int:
    if actual_frames in (expected_frames, expected_frames + 1):
        return expected_frames
    raise ValueError(
        f"Video frame count mismatch: expected {expected_frames} or {expected_frames + 1}, got {actual_frames}"
    )


def validate_episode_alignment(
    csv_rows: list[dict],
    mother_video_path: Path,
    child_video_path: Path,
) -> int:
    if not mother_video_path.is_file():
        raise FileNotFoundError(f"Missing mother video: {mother_video_path}")
    if not child_video_path.is_file():
        raise FileNotFoundError(f"Missing child video: {child_video_path}")

    expected_frames = len(csv_rows)
    mother_frames = count_video_frames(mother_video_path)
    child_frames = count_video_frames(child_video_path)
    mother_output_frames = validate_frame_count_alignment(expected_frames, mother_frames)
    child_output_frames = validate_frame_count_alignment(expected_frames, child_frames)
    if mother_output_frames != child_output_frames:
        raise ValueError(
            "Aligned mother/child output frame counts differ after validation: "
            f"{mother_output_frames} vs {child_output_frames}"
        )
    return mother_output_frames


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
                [row["observation.state"] for row in episode_rows], 3
            ),
            "action": _fixed_float_list([row["action"] for row in episode_rows], 3),
            "timestamp": pa.array([row["timestamp"] for row in episode_rows], type=pa.float32()),
            "frame_index": pa.array([row["frame_index"] for row in episode_rows], type=pa.int64()),
            "episode_index": pa.array([row["episode_index"] for row in episode_rows], type=pa.int64()),
            "index": pa.array([row["index"] for row in episode_rows], type=pa.int64()),
            "task_index": pa.array([row["task_index"] for row in episode_rows], type=pa.int64()),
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
    episode_index: int,
    output_root: Path,
    num_frames: int,
) -> None:
    chunk_index = episode_index // CHUNK_SIZE
    mother_src = RAW_VIDEO_DIR / f"video_cam1_{raw_episode_id:03d}.mp4"
    child_src = RAW_VIDEO_DIR / f"video_cam2_{raw_episode_id:03d}.mp4"
    mother_dst = (
        output_root
        / f"videos/chunk-{chunk_index:03d}/observation.images.mother/episode_{episode_index:06d}.mp4"
    )
    child_dst = (
        output_root
        / f"videos/chunk-{chunk_index:03d}/observation.images.child/episode_{episode_index:06d}.mp4"
    )
    mother_dst.parent.mkdir(parents=True, exist_ok=True)
    child_dst.parent.mkdir(parents=True, exist_ok=True)
    del num_frames
    shutil.copy2(mother_src, mother_dst)
    shutil.copy2(child_src, child_dst)


def convert_dataset(
    csv_dir: Path = RAW_CSV_DIR,
    video_dir: Path = RAW_VIDEO_DIR,
    output_root: Path = OUTPUT_ROOT,
) -> None:
    if output_root.exists():
        raise FileExistsError(f"Output directory already exists: {output_root}")

    csv_paths = sorted(csv_dir.glob("data_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")

    tasks_rows = build_tasks_rows()
    episodes_rows: list[dict] = []
    episodes_stats_rows: list[dict] = []
    total_frames = 0

    for episode_index, csv_path in enumerate(csv_paths):
        raw_episode_id = int(csv_path.stem.split("_")[-1])
        mother_video_path = video_dir / f"video_cam1_{raw_episode_id:03d}.mp4"
        child_video_path = video_dir / f"video_cam2_{raw_episode_id:03d}.mp4"

        csv_rows = read_csv_episode(csv_path)
        aligned_frame_count = validate_episode_alignment(csv_rows, mother_video_path, child_video_path)
        episode_rows = build_episode_rows(
            csv_rows,
            episode_index=episode_index,
            global_index_offset=total_frames,
        )
        episode_stats = compute_episode_stats(episode_rows)

        chunk_index = episode_index // CHUNK_SIZE
        parquet_path = output_root / f"data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_build_episode_table(episode_rows), parquet_path)

        copy_episode_videos(raw_episode_id, episode_index, output_root, aligned_frame_count)

        episodes_rows.append(
            {
                "episode_index": episode_index,
                "episode_id": f"ercp_ep{raw_episode_id:03d}",
                "length": len(csv_rows),
                "tasks": _episode_tasks(csv_rows),
            }
        )
        episodes_stats_rows.append(
            {
                "episode_index": episode_index,
                "stats": _serialize_stats(episode_stats),
            }
        )
        total_frames += len(csv_rows)

    _write_json(output_root / "meta/info.json", build_info_json(len(csv_paths), total_frames))
    _write_jsonl(output_root / "meta/tasks.jsonl", tasks_rows)
    _write_jsonl(output_root / "meta/episodes.jsonl", episodes_rows)
    _write_jsonl(output_root / "meta/episodes_stats.jsonl", episodes_stats_rows)


def main() -> None:
    convert_dataset()


if __name__ == "__main__":
    main()
