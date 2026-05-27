import pathlib
import sys
import types

import numpy as np
import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

cv2_stub = types.ModuleType("cv2")
cv2_stub.COLOR_BGR2RGB = 4
cv2_stub.INTER_LINEAR = 1
cv2_stub.cvtColor = lambda image, _: image
sys.modules.setdefault("cv2", cv2_stub)

from deployment import run_realtime


def _stats_payload():
    return {
        "action": {
            "default": {
                "global_q01": [-550.0, -2000.0, -700.0],
                "global_q99": [536.0, 2000.0, 2000.0],
            }
        },
        "state": {
            "default": {
                "global_min": [-149.33, -633.92, -795.27, -722.0, -2088.0, -2114.0],
                "global_max": [1601.77, 601.87, 749.42, 758.0, 2091.0, 2186.0],
                "global_q01": [-126.26, -601.63, -793.38, -572.0, -1974.0, -666.3],
                "global_q99": [1557.84, 601.84, 749.35, 571.33, 2031.6, 2001.44],
            }
        },
    }


def test_prepare_dual_camera_input_matches_training_concat_shape():
    mother = np.zeros((224, 224, 3), dtype=np.uint8)
    child = np.full((224, 224, 3), 255, dtype=np.uint8)

    tensor = run_realtime.prepare_dual_camera_input(mother, child, device="cpu", dtype=torch.float32)

    assert tensor.shape == (3, 224, 448)
    assert torch.allclose(tensor[:, :, :224], torch.full((3, 224, 224), -1.0))
    assert torch.allclose(tensor[:, :, 224:], torch.full((3, 224, 224), 1.0))


def test_load_cached_text_context_uses_mask_key_and_zeros_padding(tmp_path):
    cache_file = tmp_path / "prompt.pt"
    context = torch.ones((4, 3), dtype=torch.float32)
    mask = torch.tensor([True, False, True, False])
    torch.save({"context": context, "mask": mask}, cache_file)

    loaded_context, loaded_mask = run_realtime.load_cached_text_context(cache_file, device="cpu")

    assert loaded_mask.tolist() == [True, True, True, True]
    assert loaded_context.shape == (4, 3)
    assert torch.allclose(loaded_context[0], torch.ones(3))
    assert torch.allclose(loaded_context[1], torch.zeros(3))
    assert torch.allclose(loaded_context[2], torch.ones(3))
    assert torch.allclose(loaded_context[3], torch.zeros(3))


def test_deployment_normalizer_uses_state_minmax_and_action_q01_q99():
    normalizer = run_realtime.DeploymentNormalizer.from_stats(_stats_payload())

    state_midpoint = np.array(
        [(lo + hi) / 2.0 for lo, hi in zip(_stats_payload()["state"]["default"]["global_min"], _stats_payload()["state"]["default"]["global_max"])],
        dtype=np.float32,
    )
    state_norm = normalizer.normalize_state(state_midpoint)
    np.testing.assert_allclose(state_norm, np.zeros(6, dtype=np.float32), atol=1e-6)

    action_norm = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    action_raw = normalizer.denormalize_action(action_norm)
    np.testing.assert_array_equal(action_raw, np.array([-550, 0, 2000], dtype=np.int32))


def test_load_deployment_normalizer_falls_back_to_checkpoint_payload_stats(tmp_path):
    checkpoint = tmp_path / "merged_model.pt"
    torch.save({"dataset_stats": _stats_payload()}, checkpoint)

    normalizer = run_realtime.load_deployment_normalizer(checkpoint)

    state_midpoint = np.array(
        [(lo + hi) / 2.0 for lo, hi in zip(_stats_payload()["state"]["default"]["global_min"], _stats_payload()["state"]["default"]["global_max"])],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        normalizer.normalize_state(state_midpoint),
        np.zeros(6, dtype=np.float32),
        atol=1e-6,
    )


def test_validate_task_matches_checkpoint_rejects_baseline_with_factored_task():
    checkpoint = pathlib.Path(
        "runs/ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline/"
        "2026-05-26_05-06-39/checkpoints/weights/step_020000_lora.pt"
    )

    with pytest.raises(ValueError, match="checkpoint/task mismatch"):
        run_realtime.validate_task_matches_checkpoint(
            checkpoint,
            "ercp_idm_2cam224_1e-4_lora_qq_rpm",
        )

    run_realtime.validate_task_matches_checkpoint(
        checkpoint,
        "ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline",
    )


def test_validate_task_matches_checkpoint_uses_embedded_metadata(tmp_path):
    checkpoint = tmp_path / "merged_model.pt"
    torch.save(
        {"metadata": {"task": "ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline"}},
        checkpoint,
    )

    with pytest.raises(ValueError, match="checkpoint/task mismatch"):
        run_realtime.validate_task_matches_checkpoint(
            checkpoint,
            "ercp_idm_2cam224_1e-4_lora_qq_rpm",
        )

    run_realtime.validate_task_matches_checkpoint(
        checkpoint,
        "ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline",
    )


def test_execute_steps_must_be_within_action_horizon():
    assert run_realtime.validate_execute_steps(1) == 1
    assert run_realtime.validate_execute_steps(32) == 32
    with pytest.raises(ValueError, match="execute_steps"):
        run_realtime.validate_execute_steps(0)
    with pytest.raises(ValueError, match="execute_steps"):
        run_realtime.validate_execute_steps(33)


def test_serial_warning_throttle_allows_periodic_warnings_only():
    assert run_realtime.should_log_serial_warning(last_warning_time=0.0, now=1.0)
    assert not run_realtime.should_log_serial_warning(last_warning_time=1.0, now=1.5)
    assert run_realtime.should_log_serial_warning(last_warning_time=1.0, now=2.0)
