import pathlib
import sys

import numpy as np


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from scripts.convert_ercp_raw_to_fastwam_lerobot import (  # noqa: E402
    FPS,
    PHASE_TO_TASK_TEXT,
    TASK_TO_INDEX,
    validate_frame_count_alignment,
    build_episode_rows,
    build_info_json,
    build_tasks_rows,
    compute_episode_stats,
)


def test_build_tasks_rows_contains_nine_phase_tasks_in_index_order():
    tasks = build_tasks_rows()

    assert len(tasks) == 9
    assert [row["task_index"] for row in tasks] == list(range(9))
    assert tasks[0]["task"] == PHASE_TO_TASK_TEXT["target_acquisition"]
    assert tasks[3]["task"] == PHASE_TO_TASK_TEXT["fine_alignment"]
    assert tasks[8]["task"] == PHASE_TO_TASK_TEXT["stone_approach_stop"]


def test_build_episode_rows_creates_minimal_fastwam_lerobot_frame_records():
    rows = [
        {
            "video_pair_id": "1",
            "m2_pos_deg": "1.0",
            "m3_pos_deg": "2.0",
            "m4_pos_deg": "3.0",
            "phase": "target_acquisition",
        },
        {
            "video_pair_id": "2",
            "m2_pos_deg": "1.5",
            "m3_pos_deg": "2.5",
            "m4_pos_deg": "3.5",
            "phase": "fine_alignment",
        },
    ]

    episode_rows = build_episode_rows(rows, episode_index=0, global_index_offset=7)

    assert len(episode_rows) == 2
    assert episode_rows[0]["observation.state"] == [1.0, 2.0, 3.0]
    assert episode_rows[0]["action"] == [0.5, 0.5, 0.5]
    assert episode_rows[1]["observation.state"] == [1.5, 2.5, 3.5]
    assert episode_rows[1]["action"] == [0.0, 0.0, 0.0]
    assert episode_rows[0]["timestamp"] == 0.0
    assert episode_rows[1]["timestamp"] == 1.0 / FPS
    assert episode_rows[0]["frame_index"] == 0
    assert episode_rows[1]["frame_index"] == 1
    assert episode_rows[0]["episode_index"] == 0
    assert episode_rows[1]["index"] == 8
    assert episode_rows[0]["task_index"] == TASK_TO_INDEX["target_acquisition"]
    assert episode_rows[1]["task_index"] == TASK_TO_INDEX["fine_alignment"]


def test_compute_episode_stats_returns_numpy_stats_for_state_and_action_only():
    episode_rows = [
        {
            "observation.state": [1.0, 2.0, 3.0],
            "action": [0.5, 0.5, 0.5],
        },
        {
            "observation.state": [2.0, 4.0, 6.0],
            "action": [0.0, 0.0, 0.0],
        },
    ]

    stats = compute_episode_stats(episode_rows)

    assert set(stats.keys()) == {"observation.state", "action"}
    np.testing.assert_allclose(stats["observation.state"]["mean"], [1.5, 3.0, 4.5], atol=1e-6)
    np.testing.assert_allclose(stats["action"]["max"], [0.5, 0.5, 0.5], atol=1e-6)
    assert stats["observation.state"]["count"].tolist() == [2]
    assert stats["action"]["count"].tolist() == [2]


def test_build_info_json_exposes_only_minimal_fastwam_features():
    info = build_info_json(total_episodes=300, total_frames=915527)

    assert info["codebase_version"] == "v2.1"
    assert info["robot_type"] == "ercp_endoscope"
    assert info["total_episodes"] == 300
    assert info["total_frames"] == 915527
    assert info["total_tasks"] == 9
    assert info["total_videos"] == 600
    assert info["fps"] == FPS
    assert info["splits"] == {"train": "0:300"}
    assert info["data_path"] == "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    assert (
        info["video_path"]
        == "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )

    expected_features = {
        "observation.state",
        "action",
        "observation.images.mother",
        "observation.images.child",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    assert set(info["features"].keys()) == expected_features
    assert info["features"]["observation.state"]["shape"] == [3]
    assert info["features"]["action"]["shape"] == [3]
    assert info["features"]["observation.images.mother"]["shape"] == [3, 270, 480]
    assert info["features"]["observation.images.child"]["shape"] == [3, 270, 480]


def test_validate_frame_count_alignment_allows_exact_match_or_single_extra_tail_frame():
    assert validate_frame_count_alignment(expected_frames=10, actual_frames=10) == 10
    assert validate_frame_count_alignment(expected_frames=10, actual_frames=11) == 10


def test_validate_frame_count_alignment_rejects_short_or_larger_mismatch():
    try:
        validate_frame_count_alignment(expected_frames=10, actual_frames=9)
    except ValueError as exc:
        assert "expected 10 or 11" in str(exc)
    else:
        raise AssertionError("Expected ValueError for short video.")

    try:
        validate_frame_count_alignment(expected_frames=10, actual_frames=12)
    except ValueError as exc:
        assert "expected 10 or 11" in str(exc)
    else:
        raise AssertionError("Expected ValueError for large frame mismatch.")
