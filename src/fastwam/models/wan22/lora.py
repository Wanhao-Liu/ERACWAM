"""Lightweight LoRA utilities for MoT DiTBlock injection."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with frozen base + trainable low-rank adapter."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def merge(self) -> nn.Linear:
        """Return a plain nn.Linear with LoRA weights baked into base."""
        merged = self.base
        merged.weight.data += (self.lora_B @ self.lora_A).to(dtype=merged.weight.dtype) * self.scaling
        return merged


def _resolve_submodule(module: nn.Module, path: str) -> tuple[nn.Module, str]:
    """Resolve dotted/indexed path to (parent, attr_or_index).

    Supports paths like 'self_attn.q', 'ffn.0', 'ffn.2'.
    """
    parts = path.split(".")
    parent = module
    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora_into_dit_blocks(
    expert: nn.Module,
    expert_name: str,
    config: dict[str, Any],
) -> tuple[list[str], int]:
    """Replace target nn.Linear layers in expert.blocks with LoRALinear.

    Args:
        expert: Video or Action expert module with `.blocks` (nn.ModuleList of DiTBlock).
        expert_name: For logging, e.g. "video" or "action".
        config: Dict with keys: rank, alpha, dropout, target_modules.

    Returns:
        (replaced_names, count) — list of full dotted names and total count.
    """
    rank = int(config["rank"])
    alpha = float(config["alpha"])
    dropout = float(config.get("dropout", 0.0))
    target_modules: list[str] = list(config["target_modules"])

    replaced_names: list[str] = []
    count = 0

    for block_idx, block in enumerate(expert.blocks):
        for target in target_modules:
            parent, attr = _resolve_submodule(block, target)
            if attr.isdigit():
                idx = int(attr)
                original = parent[idx]
                if not isinstance(original, nn.Linear):
                    raise TypeError(
                        f"{expert_name}.blocks[{block_idx}].{target} is {type(original).__name__}, not nn.Linear"
                    )
                parent[idx] = LoRALinear(original, rank=rank, alpha=alpha, dropout=dropout)
            else:
                original = getattr(parent, attr)
                if not isinstance(original, nn.Linear):
                    raise TypeError(
                        f"{expert_name}.blocks[{block_idx}].{target} is {type(original).__name__}, not nn.Linear"
                    )
                setattr(parent, attr, LoRALinear(original, rank=rank, alpha=alpha, dropout=dropout))
            full_name = f"blocks.{block_idx}.{target}"
            replaced_names.append(full_name)
            count += 1

    logger.info(
        "Injected %d LoRALinear into %s expert (rank=%d, alpha=%.1f, dropout=%.2f, targets=%s).",
        count, expert_name, rank, alpha, dropout, target_modules,
    )
    return replaced_names, count


def collect_lora_state_dict(mot: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only lora_A/lora_B parameters from the MoT."""
    return {
        name: param.detach().cpu()
        for name, param in mot.state_dict().items()
        if "lora_A" in name or "lora_B" in name
    }


def collect_non_backbone_state_dict(mot: nn.Module) -> dict[str, torch.Tensor]:
    """Extract parameters that are NOT loaded from pretrained backbones.

    For ActionDiT, this captures ``action_encoder`` and ``head`` which are
    randomly initialised during model construction and must be persisted in
    LoRA checkpoints so that evaluation can restore them exactly.
    """
    from .action_dit import ActionDiT

    result: dict[str, torch.Tensor] = {}
    for expert_name, expert in mot.mixtures.items():
        if isinstance(expert, ActionDiT):
            sd = expert.state_dict()
            all_keys = set(sd.keys())
            backbone_keys = ActionDiT.backbone_key_set(all_keys)
            for key in sorted(all_keys - backbone_keys):
                full_key = f"mixtures.{expert_name}.{key}"
                result[full_key] = sd[key].detach().cpu()
    return result


def load_lora_state_dict(mot: nn.Module, lora_state: dict[str, torch.Tensor], strict: bool = True) -> None:
    """Load LoRA adapter weights into an already-injected MoT."""
    current = mot.state_dict()
    lora_keys_in_model = {k for k in current if "lora_A" in k or "lora_B" in k}

    if strict:
        provided = set(lora_state.keys())
        missing = sorted(lora_keys_in_model - provided)
        unexpected = sorted(provided - lora_keys_in_model)
        if missing or unexpected:
            raise ValueError(
                f"LoRA state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

    for key, value in lora_state.items():
        if key not in current:
            if strict:
                raise ValueError(f"Unexpected LoRA key: {key}")
            continue
        target = current[key]
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(f"Shape mismatch for {key}: expected {tuple(target.shape)}, got {tuple(value.shape)}")
        current[key] = value.to(device=target.device, dtype=target.dtype)

    mot.load_state_dict(current, strict=False)
    logger.info("Loaded %d LoRA parameters into MoT.", len(lora_state))


def freeze_base_enable_lora(mot: nn.Module) -> int:
    """Freeze all parameters, then enable LoRA adapters and non-backbone params.

    Non-backbone parameters (e.g. ``action_encoder``, ``head``) are randomly
    initialised and not part of the pretrained backbone — they must remain
    trainable so the model can learn proper input/output projections.

    Returns trainable param count.
    """
    from .action_dit import ActionDiT

    # Collect names of non-backbone params that should stay trainable.
    non_backbone_names: set[str] = set()
    for expert_name, expert in mot.mixtures.items():
        if isinstance(expert, ActionDiT):
            all_keys = set(expert.state_dict().keys())
            backbone_keys = ActionDiT.backbone_key_set(all_keys)
            for key in all_keys - backbone_keys:
                non_backbone_names.add(f"mixtures.{expert_name}.{key}")

    mot.requires_grad_(False)
    trainable = 0
    for name, param in mot.named_parameters():
        if "lora_A" in name or "lora_B" in name or name in non_backbone_names:
            param.requires_grad_(True)
            trainable += param.numel()
    logger.info("LoRA freeze: %d trainable params (%.2fM) out of %d total. "
                "Non-backbone trainable: %s",
                trainable, trainable / 1e6, sum(p.numel() for p in mot.parameters()),
                sorted(non_backbone_names) if non_backbone_names else "none")
    return trainable


def merge_lora(mot: nn.Module) -> int:
    """Merge all LoRALinear back into plain nn.Linear. Returns merge count."""
    count = 0
    for expert in mot.mixtures.values():
        for block in expert.blocks:
            for name, module in list(block.named_modules()):
                if isinstance(module, LoRALinear):
                    parent, attr = _resolve_submodule(block, name)
                    if attr.isdigit():
                        parent[int(attr)] = module.merge()
                    else:
                        setattr(parent, attr, module.merge())
                    count += 1
    logger.info("Merged %d LoRALinear into base weights.", count)
    return count
