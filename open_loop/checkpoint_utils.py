from __future__ import annotations

from typing import Any


def restore_optional_root_modules(model: Any, payload: dict[str, Any], checkpoint_path: str) -> None:
    """Restore root-level modules not covered by MoT LoRA/non-backbone payloads."""
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None:
        if "proprio_encoder" in payload:
            proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        else:
            print(f"WARNING: Checkpoint {checkpoint_path} has no 'proprio_encoder'; keeping current params.")
    elif "proprio_encoder" in payload:
        print("WARNING: checkpoint has 'proprio_encoder' but current model has proprio disabled; ignoring.")

    rotation_adapter = getattr(model, "rotation_adapter", None)
    if rotation_adapter is not None:
        if "rotation_adapter" not in payload:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no 'rotation_adapter' weights, "
                "but model.rotation_alignment.enabled=true. "
                "Use a rotation-alignment checkpoint or set model.rotation_alignment.enabled=false."
            )
        rotation_adapter.load_state_dict(payload["rotation_adapter"], strict=True)
    elif "rotation_adapter" in payload:
        print("WARNING: checkpoint has 'rotation_adapter' but current model has rotation disabled; ignoring.")
