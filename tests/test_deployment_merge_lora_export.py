import pathlib
import sys

import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment import merge_lora_export


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mot = nn.Linear(2, 2)
        self.proprio_encoder = nn.Linear(3, 3)


def test_build_export_payload_includes_proprio_encoder_stats_and_metadata():
    model = _DummyModel()
    stats = {"action": {"default": {"global_q01": [-1.0], "global_q99": [1.0]}}}
    checkpoint = pathlib.Path(
        "runs/ercp_idm_2cam224_1e-4_lora_qq_rpm/"
        "2026-05-25_15-51-42/checkpoints/weights/step_020000_lora.pt"
    )

    payload = merge_lora_export.build_export_payload(
        model=model,
        stats=stats,
        checkpoint_path=checkpoint,
        task="ercp_idm_2cam224_1e-4_lora_qq_rpm",
        step=20000,
    )

    assert set(payload) == {
        "mot",
        "proprio_encoder",
        "dataset_stats",
        "metadata",
    }
    assert set(payload["mot"]) == set(model.mot.state_dict())
    assert set(payload["proprio_encoder"]) == set(model.proprio_encoder.state_dict())
    assert payload["dataset_stats"] == stats
    assert payload["metadata"] == {
        "task": "ercp_idm_2cam224_1e-4_lora_qq_rpm",
        "source_checkpoint": str(checkpoint),
        "factored_action": True,
        "step": 20000,
    }


def test_infer_factored_action_from_task():
    assert merge_lora_export.infer_factored_action_from_task(
        "ercp_idm_2cam224_1e-4_lora_qq_rpm"
    ) is True
    assert merge_lora_export.infer_factored_action_from_task(
        "ercp_idm_2cam224_1e-4_lora_qq_rpm_baseline"
    ) is False
