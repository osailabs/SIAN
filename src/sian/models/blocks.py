"""Stage-B SIAN attention blocks implementing the controlled A0-A3 ablation ladder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sian.config import BlockVariant, SianConfig
from sian.ops.monarch import MonarchMicroMLP
from sian.ops.norms import ZeroCenteredRMSNorm
from sian.ops.rope2d import Continuous2DAxialRoPE


class SwiGLUFFN(nn.Module):
    """Standard 4x-style SwiGLU FFN used exclusively for the A3 ViT-Tiny control baseline."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SianAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, Continuous 2D Axial RoPE, and optional A1 gating."""

    def __init__(self, cfg: SianConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_groups = cfg.num_heads // cfg.num_kv_heads
        self.use_output_gate = cfg.variant == BlockVariant.A1_GATED_SAN
        self.gate_low_rank = cfg.gate_low_rank

        self.w_q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.w_k = nn.Linear(cfg.dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.dim, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.w_o = nn.Linear(cfg.dim, cfg.dim, bias=False)

        # QK-Norm (per head_dim) prevents attention logit explosion in deep FFN-free stacks
        self.q_norm = ZeroCenteredRMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(cfg.head_dim, eps=cfg.norm_eps)

        # A1: Multiplicative SiLU attention output gate breaks convex-hull limitation without FFN
        if self.use_output_gate:
            if cfg.gate_low_rank > 0:
                self.w_g1 = nn.Linear(cfg.dim, cfg.gate_low_rank, bias=False)
                self.w_g2 = nn.Linear(cfg.gate_low_rank, cfg.dim, bias=False)
                self.w_g = None
            else:
                self.w_g = nn.Linear(cfg.dim, cfg.dim, bias=False)
                self.w_g1 = None
                self.w_g2 = None
        else:
            self.w_g = None
            self.w_g1 = None
            self.w_g2 = None

    def forward(
        self,
        x_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x_norm.shape

        q = self.w_q(x_norm).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x_norm).reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x_norm).reshape(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = Continuous2DAxialRoPE.apply_rotary(self.q_norm(q), cos, sin)
        k = Continuous2DAxialRoPE.apply_rotary(self.k_norm(k), cos, sin)

        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, N, D)

        if self.use_output_gate:
            if self.w_g is not None:
                gate = F.silu(self.w_g(x_norm))
            else:
                assert self.w_g1 is not None and self.w_g2 is not None
                gate = F.silu(self.w_g2(self.w_g1(x_norm)))
            attn_out = attn_out * gate

        return self.w_o(attn_out)


class SianBlock(nn.Module):
    """Unified Stage-B block supporting A0 (Pure SAN), A1 (Gated), A2 (Monarch), and A3 (ViT)."""

    def __init__(self, cfg: SianConfig) -> None:
        super().__init__()
        self.variant = cfg.variant
        self.norm1 = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = SianAttention(cfg)

        # Residual write gate: sigmoid(g) * AttnOut (Cactus SAN stability in deep FFN-free stacks)
        if cfg.variant in (BlockVariant.A0_PURE_SAN, BlockVariant.A1_GATED_SAN, BlockVariant.A2_MONARCH_SAN):
            self.res_gate_attn = nn.Parameter(torch.full((cfg.dim,), cfg.gate_init_bias))
        else:
            self.res_gate_attn = None

        if cfg.variant == BlockVariant.A2_MONARCH_SAN:
            self.norm2 = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
            self.mlp = MonarchMicroMLP(cfg.dim, block_size=cfg.monarch_block_size)
            self.res_gate_mlp = nn.Parameter(torch.full((cfg.dim,), cfg.gate_init_bias))
        elif cfg.variant == BlockVariant.A3_VIT_SWIGLU:
            self.norm2 = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)
            self.mlp = SwiGLUFFN(cfg.dim, cfg.ffn_dim)
            self.res_gate_mlp = None
        else:
            self.norm2 = None
            self.mlp = None
            self.res_gate_mlp = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_delta = self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask)
        if self.res_gate_attn is not None:
            attn_delta = torch.sigmoid(self.res_gate_attn) * attn_delta
        x = x + attn_delta

        if self.mlp is not None:
            assert self.norm2 is not None
            mlp_delta = self.mlp(self.norm2(x))
            if self.res_gate_mlp is not None:
                mlp_delta = torch.sigmoid(self.res_gate_mlp) * mlp_delta
            x = x + mlp_delta
        return x
