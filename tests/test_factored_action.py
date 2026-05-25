import sys
import types

import pytest
import torch

transformers_stub = types.ModuleType("transformers")
transformers_stub.AutoTokenizer = object
sys.modules.setdefault("transformers", transformers_stub)

from fastwam.models.wan22.fastwam import (  # noqa: E402
    build_action_internal_mask,
    factored_action_state_dict_keys,
    validate_factored_action_state_dict,
)
from fastwam.models.wan22.action_dit import ActionDiT


# ---------------------------------------------------------------------------
# build_action_internal_mask
# ---------------------------------------------------------------------------

class TestBuildActionInternalMask:
    def test_shape(self):
        mask = build_action_internal_mask(4, 3, torch.device("cpu"))
        assert mask.shape == (12, 12)
        assert mask.dtype == torch.bool

    def test_same_timestep_full_bidirectional(self):
        mask = build_action_internal_mask(4, 3, torch.device("cpu"))
        for t in range(4):
            block = mask[t * 3 : (t + 1) * 3, t * 3 : (t + 1) * 3]
            assert block.all(), f"timestep {t} intra-group should be full"

    def test_future_blocked(self):
        mask = build_action_internal_mask(4, 3, torch.device("cpu"))
        assert not mask[0:3, 3:6].any(), "t0 should not see t1"
        assert not mask[0:3, 6:9].any(), "t0 should not see t2"
        assert not mask[3:6, 6:9].any(), "t1 should not see t2"

    def test_past_visible(self):
        mask = build_action_internal_mask(4, 3, torch.device("cpu"))
        assert mask[3:6, 0:3].all(), "t1 should see t0"
        assert mask[6:9, 0:3].all(), "t2 should see t0"
        assert mask[6:9, 3:6].all(), "t2 should see t1"
        assert mask[9:12, 0:3].all(), "t3 should see t0"

    def test_single_timestep(self):
        mask = build_action_internal_mask(1, 3, torch.device("cpu"))
        assert mask.shape == (3, 3)
        assert mask.all()

    def test_single_actuator(self):
        mask = build_action_internal_mask(5, 1, torch.device("cpu"))
        assert mask.shape == (5, 5)
        expected = torch.tril(torch.ones(5, 5, dtype=torch.bool))
        assert (mask == expected).all()


# ---------------------------------------------------------------------------
# ActionDiT factored tokenization
# ---------------------------------------------------------------------------

_COMMON_CFG = dict(
    hidden_dim=128, action_dim=3, ffn_dim=512, text_dim=64,
    freq_dim=32, eps=1e-6, num_heads=4, attn_head_dim=32, num_layers=2,
)


class TestActionDiTFactored:
    def test_pre_dit_shape(self):
        model = ActionDiT(**_COMMON_CFG, factored_action=True, num_actuators=3)
        B, T, K = 2, 8, 3
        pre = model.pre_dit(torch.randn(B, T, K), torch.rand(B), torch.randn(B, 4, 64))
        assert pre["tokens"].shape == (B, T * K, 128)
        assert pre["freqs"].shape == (T * K, 1, 16)
        assert pre["meta"]["factored_action"] is True
        assert pre["meta"]["action_horizon"] == T
        assert pre["meta"]["seq_len"] == T * K

    def test_post_dit_shape(self):
        model = ActionDiT(**_COMMON_CFG, factored_action=True, num_actuators=3)
        B, T, K = 2, 8, 3
        pre = model.pre_dit(torch.randn(B, T, K), torch.rand(B), torch.randn(B, 4, 64))
        out = model.post_dit(pre["tokens"], pre)
        assert out.shape == (B, T, K)

    def test_non_factored_unchanged(self):
        model = ActionDiT(**_COMMON_CFG, factored_action=False)
        B, T, D = 2, 8, 3
        pre = model.pre_dit(torch.randn(B, T, D), torch.rand(B), torch.randn(B, 4, 64))
        assert pre["tokens"].shape == (B, T, 128)
        assert pre["meta"]["factored_action"] is False
        out = model.post_dit(pre["tokens"], pre)
        assert out.shape == (B, T, D)

    def test_factored_action_dim_mismatch_raises(self):
        with pytest.raises(ValueError, match="action_dim == num_actuators"):
            ActionDiT(**{**_COMMON_CFG, "action_dim": 7}, factored_action=True, num_actuators=3)

    def test_rope_positions_shared_within_timestep(self):
        model = ActionDiT(**_COMMON_CFG, factored_action=True, num_actuators=3)
        B, T, K = 1, 4, 3
        pre = model.pre_dit(torch.randn(B, T, K), torch.rand(B), torch.randn(B, 4, 64))
        freqs = pre["freqs"]  # [T*K, 1, rope_dim]
        for t in range(T):
            block = freqs[t * K : (t + 1) * K]
            for i in range(1, K):
                assert torch.equal(block[0], block[i]), (
                    f"Actuators at timestep {t} should share RoPE position"
                )

    def test_rope_cache_moves_with_model_device(self):
        model = ActionDiT(**_COMMON_CFG, factored_action=True, num_actuators=3)
        model = model.to("meta")
        assert model.freqs.device.type == "meta"


# ---------------------------------------------------------------------------
# validate_factored_action_state_dict
# ---------------------------------------------------------------------------

class TestValidateFactoredActionStateDict:
    def _make_expert(self, factored: bool):
        return ActionDiT(**_COMMON_CFG, factored_action=factored, num_actuators=3)

    def test_passes_when_no_missing(self):
        expert = self._make_expert(factored=True)
        validate_factored_action_state_dict(expert, [], source_desc="test")

    def test_raises_when_factored_keys_missing(self):
        expert = self._make_expert(factored=True)
        missing = [
            "mixtures.action.per_dim_encoder.weight",
            "mixtures.action.dim_embedding.weight",
        ]
        with pytest.raises(RuntimeError, match="missing factored action parameters"):
            validate_factored_action_state_dict(expert, missing, source_desc="test")

    def test_no_op_when_not_factored(self):
        expert = self._make_expert(factored=False)
        missing = ["mixtures.action.per_dim_encoder.weight"]
        validate_factored_action_state_dict(expert, missing, source_desc="test")

    def test_no_op_when_missing_keys_are_unrelated(self):
        expert = self._make_expert(factored=True)
        missing = ["mixtures.action.blocks.0.self_attn.q.weight"]
        validate_factored_action_state_dict(expert, missing, source_desc="test")

    def test_detects_all_factored_keys_when_lora_non_backbone_missing(self):
        expert = self._make_expert(factored=True)
        mot_keys = [f"mixtures.action.{key}" for key in expert.state_dict()]
        missing = factored_action_state_dict_keys(mot_keys)

        assert missing
        assert all(
            any(stem in key for stem in ("per_dim_encoder.", "dim_embedding.", "per_dim_head."))
            for key in missing
        )
        with pytest.raises(RuntimeError, match="missing factored action parameters"):
            validate_factored_action_state_dict(expert, missing, source_desc="LoRA non_backbone")
