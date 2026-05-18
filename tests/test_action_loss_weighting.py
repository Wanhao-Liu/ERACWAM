import math

import torch

from fastwam.models.wan22.fastwam import build_action_loss_weights


def test_build_action_loss_weights_disabled_matches_valid_mask():
    action = torch.tensor([[[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]], dtype=torch.float32)
    action_is_pad = torch.tensor([[False, False, True]])
    cfg = {"enabled": False}

    weights = build_action_loss_weights(
        action=action,
        action_is_pad=action_is_pad,
        weighting_cfg=cfg,
    )

    expected = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float32)
    assert torch.allclose(weights, expected)


def test_build_action_loss_weights_motion_magnitude_uses_min_floor_and_normalizes():
    action = torch.tensor([[[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]], dtype=torch.float32)
    cfg = {
        "enabled": True,
        "mode": "motion_magnitude",
        "motion_weight_min": 0.1,
        "detach_weight": True,
        "normalize_per_sample": True,
    }

    weights = build_action_loss_weights(
        action=action,
        action_is_pad=None,
        weighting_cfg=cfg,
    )

    denom = 0.1 + 5.0 + 0.1
    expected = torch.tensor([[0.1 / denom, 5.0 / denom, 0.1 / denom]], dtype=torch.float32)
    assert torch.allclose(weights, expected)


def test_build_action_loss_weights_zeroes_padded_positions():
    action = torch.tensor([[[1.0, 0.0], [3.0, 4.0], [2.0, 0.0]]], dtype=torch.float32)
    action_is_pad = torch.tensor([[False, True, False]])
    cfg = {
        "enabled": True,
        "mode": "motion_magnitude",
        "motion_weight_min": 0.1,
        "detach_weight": True,
        "normalize_per_sample": True,
    }

    weights = build_action_loss_weights(
        action=action,
        action_is_pad=action_is_pad,
        weighting_cfg=cfg,
    )

    expected = torch.tensor([[1.0 / 3.0, 0.0, 2.0 / 3.0]], dtype=torch.float32)
    assert torch.allclose(weights, expected)


def test_build_action_loss_weights_all_zero_actions_are_finite():
    action = torch.zeros((2, 4, 3), dtype=torch.float32)
    cfg = {
        "enabled": True,
        "mode": "motion_magnitude",
        "motion_weight_min": 0.1,
        "detach_weight": True,
        "normalize_per_sample": True,
    }

    weights = build_action_loss_weights(
        action=action,
        action_is_pad=None,
        weighting_cfg=cfg,
    )

    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(2, dtype=torch.float32))
