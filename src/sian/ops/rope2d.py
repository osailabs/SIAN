"""Continuous 2D Axial Rotary Positional Embeddings for dual-scale visual tokens."""

from __future__ import annotations

import torch
import torch.nn as nn


class Continuous2DAxialRoPE(nn.Module):
    """Continuous 2D Axial RoPE over normalized screen coordinates (u, v) in [0, 1]^2.

    Splits each attention head (dim = d_h, divisible by 4) into:
      - [0 .. d_h/2): horizontal rotation driven by u * coord_scale
      - [d_h/2 .. d_h): vertical rotation driven by v * coord_scale

    Tokens with `is_spatial == False` (e.g., global register tokens) receive exact
    identity rotation (cos=1, sin=0), acting as position-invariant global hubs.
    """

    def __init__(
        self,
        head_dim: int,
        theta: float = 100.0,
        coord_scale: float = 32.0,
    ) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4")
        self.head_dim = head_dim
        self.axis_dim = head_dim // 2
        self.coord_scale = coord_scale
        self.theta = theta

        # 1D frequency bank shared by x and y axes (length = axis_dim // 2)
        exponents = torch.arange(0, self.axis_dim, 2, dtype=torch.float32) / self.axis_dim
        inv_freq = 1.0 / (theta ** exponents)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def compute_cos_sin(
        self,
        coords: torch.Tensor,
        is_spatial: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin caches of shape [B, 1, N, head_dim // 2].

        Args:
            coords: Normalized (u, v) centers of shape [B, N, 2] in [0, 1].
            is_spatial: Optional boolean mask [B, N] where False => identity rotation.
        """
        u = coords[..., 0:1].float() * self.coord_scale  # [B, N, 1]
        v = coords[..., 1:2].float() * self.coord_scale  # [B, N, 1]

        inv_freq = self.inv_freq.to(device=coords.device, dtype=torch.float32)  # [D/4]
        angles_u = u * inv_freq  # [B, N, D/4]
        angles_v = v * inv_freq  # [B, N, D/4]
        angles = torch.cat([angles_u, angles_v], dim=-1)  # [B, N, D/2]

        cos = angles.cos()
        sin = angles.sin()

        if is_spatial is not None:
            mask = is_spatial.unsqueeze(-1)  # [B, N, 1]
            cos = torch.where(mask, cos, torch.ones_like(cos))
            sin = torch.where(mask, sin, torch.zeros_like(sin))

        return cos.unsqueeze(1), sin.unsqueeze(1)  # [B, 1, N, D/2]

    @staticmethod
    def apply_rotary(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Apply pairwise 2D rotary transform to x of shape [B, H, N, head_dim]."""
        orig_dtype = x.dtype
        x_f32 = x.float()
        x_even = x_f32[..., 0::2]
        x_odd = x_f32[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out.to(orig_dtype)
