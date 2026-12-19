"""Zero-centered RMS normalization layers (Cactus Needle 3 / Gemma style)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm parameterized as x_hat * (1 + gamma), with gamma initialized to 0.

    Keeps weight decay pulling scales toward 1.0 instead of 0.0 and preserves
    clean identity scaling in deep FFN-free attention stacks.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f32 * inv_rms * (1.0 + self.weight.float())
        return out.to(orig_dtype)


class RMSNorm2d(nn.Module):
    """Channel-wise zero-centered RMSNorm for [B, C, H, W] feature maps.

    Avoids BatchNorm running-statistics mismatch across dynamic dirty-tile batches
    and exports trivially to C++/Rust SIMD runtimes.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=1, keepdim=True) + self.eps)
        scale = (1.0 + self.weight.float()).view(1, -1, 1, 1)
        return (x_f32 * inv_rms * scale).to(orig_dtype)
