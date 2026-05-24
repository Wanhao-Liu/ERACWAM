import torch
import torch.nn as nn


class RotationAdapter(nn.Module):
    """Predicts SO(2) rotation angle θ from video tokens.

    Rotates (m3, m4) dims of action into a canonical frame,
    leaving m2 (advance) untouched.

    Args:
        video_hidden_dim: video expert hidden dim (3072)
        rotation_dims: indices of action dims affected by rotation (default [1, 2] for m3, m4)
    """

    def __init__(self, video_hidden_dim: int = 3072, rotation_dims: list[int] = [1, 2]):
        super().__init__()
        self.rotation_dims = rotation_dims
        self.pool_proj = nn.Sequential(
            nn.Linear(video_hidden_dim, 256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, 2),  # (sin_theta, cos_theta)
        )

    def predict_angle(self, video_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """video_tokens: [B, S, D] → sin_theta [B], cos_theta [B] (unit-normalized)."""
        pooled = video_tokens.mean(dim=1)  # [B, D]
        raw = self.pool_proj(pooled)  # [B, 2]
        norm = raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        normalized = raw / norm
        sin_theta = normalized[:, 0]
        cos_theta = normalized[:, 1]
        return sin_theta, cos_theta

    def rotate_action(
        self,
        action: torch.Tensor,
        sin_theta: torch.Tensor,
        cos_theta: torch.Tensor,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply SO(2) rotation to rotation_dims of action.

        action: [B, T, D], sin/cos_theta: [B]
        inverse=False: motor→canonical (training, rotate GT)
        inverse=True:  canonical→motor (inference, rotate prediction back)
        """
        d0, d1 = self.rotation_dims
        a0 = action[..., d0]  # [B, T]
        a1 = action[..., d1]  # [B, T]
        s = sin_theta[:, None]  # [B, 1]
        c = cos_theta[:, None]  # [B, 1]
        if inverse:
            s = -s
        out = action.clone()
        out[..., d0] = c * a0 - s * a1
        out[..., d1] = s * a0 + c * a1
        return out
