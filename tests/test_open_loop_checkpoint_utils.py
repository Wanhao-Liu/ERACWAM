import pytest
import torch
import torch.nn as nn


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proprio_encoder = nn.Linear(2, 2)
        self.rotation_adapter = nn.Linear(2, 2)


def test_restore_optional_root_modules_loads_rotation_adapter():
    from open_loop.checkpoint_utils import restore_optional_root_modules

    model = _DummyModel()
    payload = {
        "proprio_encoder": {k: torch.full_like(v, 1.5) for k, v in model.proprio_encoder.state_dict().items()},
        "rotation_adapter": {k: torch.full_like(v, 2.5) for k, v in model.rotation_adapter.state_dict().items()},
    }

    restore_optional_root_modules(model, payload, checkpoint_path="dummy_lora.pt")

    assert all(torch.allclose(v, torch.full_like(v, 1.5)) for v in model.proprio_encoder.state_dict().values())
    assert all(torch.allclose(v, torch.full_like(v, 2.5)) for v in model.rotation_adapter.state_dict().values())


def test_restore_optional_root_modules_requires_rotation_weights_when_enabled():
    from open_loop.checkpoint_utils import restore_optional_root_modules

    model = _DummyModel()

    with pytest.raises(ValueError, match="rotation_adapter"):
        restore_optional_root_modules(model, payload={}, checkpoint_path="old_lora.pt")
