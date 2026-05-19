import pathlib
import sys


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from scripts.convert_ercp_rpm_10ep import (  # noqa: E402
    DEADZONE_THRESHOLD,
    RAW_EPISODE_IDS,
    OUTPUT_ROOT,
    build_info_json,
    build_episode_rows,
    count_deadzone_zeroed_frames,
)


def test_build_episode_rows_zeroes_only_values_inside_50rpm_deadzone():
    rows = [
        {
            "video_pair_id": "1",
            "m2_pos_deg": "1.0",
            "m3_pos_deg": "2.0",
            "m4_pos_deg": "3.0",
            "m2_real_rpm": "10.0",
            "m3_real_rpm": "20.0",
            "m4_real_rpm": "30.0",
            "m2_target_rpm": "49.0",
            "m3_target_rpm": "-49.0",
            "m4_target_rpm": "50.0",
            "phase": "target_acquisition",
        },
        {
            "video_pair_id": "2",
            "m2_pos_deg": "1.5",
            "m3_pos_deg": "2.5",
            "m4_pos_deg": "3.5",
            "m2_real_rpm": "11.0",
            "m3_real_rpm": "21.0",
            "m4_real_rpm": "31.0",
            "m2_target_rpm": "0.0",
            "m3_target_rpm": "-50.0",
            "m4_target_rpm": "150.0",
            "phase": "fine_alignment",
        },
    ]

    episode_rows = build_episode_rows(rows, episode_index=3, global_index_offset=9)

    assert DEADZONE_THRESHOLD == 50.0
    assert episode_rows[0]["action"] == [0.0, 0.0, 50.0]
    assert episode_rows[0]["_action_raw"] == [49.0, -49.0, 50.0]
    assert episode_rows[1]["action"] == [0.0, -50.0, 150.0]
    assert episode_rows[1]["_action_raw"] == [0.0, -50.0, 150.0]


def test_count_deadzone_zeroed_frames_counts_only_frames_changed_by_cleaning():
    episode_rows = [
        {"action": [0.0, 0.0, 50.0], "_action_raw": [49.0, -49.0, 50.0]},
        {"action": [0.0, -50.0, 150.0], "_action_raw": [0.0, -50.0, 150.0]},
        {"action": [0.0, 0.0, 0.0], "_action_raw": [0.0, 0.0, 0.0]},
        {"action": [120.0, 0.0, 0.0], "_action_raw": [120.0, 10.0, 0.0]},
    ]

    assert count_deadzone_zeroed_frames(episode_rows) == 2


def test_full_dataset_defaults_cover_all_300_episodes_and_use_full_copy_output_root():
    assert len(RAW_EPISODE_IDS) == 300
    assert RAW_EPISODE_IDS[0] == 1
    assert RAW_EPISODE_IDS[-1] == 300
    assert OUTPUT_ROOT.name == "ercp_300ep_rpm_v1"


def test_build_info_json_tracks_full_dataset_split_and_chunk_metadata():
    info = build_info_json(total_episodes=300, total_frames=915527)

    assert info["total_episodes"] == 300
    assert info["total_videos"] == 600
    assert info["chunks_size"] == 1000
    assert info["total_chunks"] == 1
    assert info["splits"] == {"train": "0:300"}
