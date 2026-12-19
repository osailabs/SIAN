"""Monarch / Kronecker-structured linear & Micro-MLP layers (Needle-3 inspired)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MonarchLinear(nn.Module):
    """Structured Monarch matrix M = P^T L P R with rectangular factorization dim = b1 * b2.

    For d = 256 with b1 = b2 = 16:
      - Dense Linear(256, 256): 65,536 params
      - MonarchLinear(256, 16): 2 * 16 * 16 * 16 = 8,192 params (8x compression)
    while retaining full channel-to-channel receptive field in two small L1-resident GEMMs.
    """

    def __init__(self, dim: int, block_size: int = 16, bias: bool = False) -> None:
        super().__init__()
        if dim % block_size != 0:
            raise ValueError(f"dim ({dim}) must be divisible by block_size ({block_size})")
        self.dim = dim
        self.b1 = block_size
        self.b2 = dim // block_size

        # Right factor R: b1 blocks of (b2 x b2); Left factor L: b2 blocks of (b1 x b1)
        self.blk_r = nn.Parameter(torch.empty(self.b1, self.b2, self.b2))
        self.blk_l = nn.Parameter(torch.empty(self.b2, self.b1, self.b1))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Variance-preserving init so E[||Mx||^2] ~= E[||x||^2]
        nn.init.normal_(self.blk_r, mean=0.0, std=1.0 / math.sqrt(self.b2))
        nn.init.normal_(self.blk_l, mean=0.0, std=1.0 / math.sqrt(self.b1))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.b1, self.b2)                     # [M, b1, b2]
        # Stage 1: block-diagonal R over last dim
        y = torch.einsum("mij,ijk->mik", x_flat, self.blk_r)         # [M, b1, b2]
        # Transpose permutation P
        y_t = y.transpose(1, 2)                                      # [M, b2, b1]
        # Stage 2: block-diagonal L over last dim
        z = torch.einsum("mji,jik->mjk", y_t, self.blk_l)            # [M, b2, b1]
        # Inverse permutation P^T
        out = z.transpose(1, 2).reshape(orig_shape)
        if self.bias is not None:
            out = out + self.bias
        return out

    def to_dense_matrix(self) -> torch.Tensor:
        """Materialize the exact [dim, dim] dense matrix (for testing/analysis)."""
        eye = torch.eye(self.dim, device=self.blk_r.device, dtype=self.blk_r.dtype)
        # forward(eye) computes eye @ M^T, so transpose gives exact W where y = x @ W^T
        return self.forward(eye).T


class MonarchMicroMLP(nn.Module):
    """Tiny nonlinear channel mixer: M_up(SiLU(M_down(x))).

    For d=256, b=16: only 16,384 parameters per layer (~32x smaller than 4x SwiGLU),
    breaking attention's convex-hull bottleneck without bloating CPU memory bandwidth.
    """

    def __init__(self, dim: int, block_size: int = 16) -> None:
        super().__init__()
        self.down = MonarchLinear(dim, block_size=block_size, bias=False)
        self.up = MonarchLinear(dim, block_size=block_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(x)))
