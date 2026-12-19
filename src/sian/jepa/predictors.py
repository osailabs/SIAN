"""JEPA latent predictors: Spatial Masked Predictor (train-only) & Action Dynamics Predictor."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn

from sian.config import BlockVariant, SianConfig
from sian.models.blocks import SianBlock
from sian.ops.norms import ZeroCenteredRMSNorm
from sian.ops.rope2d import Continuous2DAxialRoPE


def _make_predictor_cfg(enc_cfg: SianConfig, depth: int) -> SianConfig:
    """Build lightweight SAN predictor config (never bloated with heavy 4x FFNs)."""
    pred_variant = (
        BlockVariant.A1_GATED_SAN
        if enc_cfg.variant == BlockVariant.A3_VIT_SWIGLU
        else enc_cfg.variant
    )
    return replace(
        enc_cfg,
        variant=pred_variant,
        depth=depth,
        num_kv_heads=min(enc_cfg.num_kv_heads, enc_cfg.num_heads),
        ladder_exits=(depth,),
    )


class SpatialJepaPredictor(nn.Module):
    """Training-only 4-layer SAN predictor mapping visible context -> masked target tile latents.

    Discarded at inference (zero deployment cost).
    """

    def __init__(self, enc_cfg: SianConfig, depth: int = 4) -> None:
        super().__init__()
        self.cfg = _make_predictor_cfg(enc_cfg, depth=depth)
        self.rope = Continuous2DAxialRoPE(
            head_dim=self.cfg.head_dim,
            theta=self.cfg.rope_theta,
            coord_scale=self.cfg.rope_coord_scale,
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, self.cfg.dim) * 0.02)
        self.blocks = nn.ModuleList([SianBlock(self.cfg) for _ in range(depth)])
        self.out_norm = ZeroCenteredRMSNorm(self.cfg.dim, eps=self.cfg.norm_eps)
        self.out_proj = nn.Linear(self.cfg.dim, self.cfg.dim, bias=False)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_coords: torch.Tensor,
        context_is_spatial: torch.Tensor,
        mask_coords: torch.Tensor,
    ) -> torch.Tensor:
        """Predict latent representations for masked spatial tiles.

        Args:
            context_tokens: [B, N_ctx, D] (registers + visible global tiles)
            context_coords: [B, N_ctx, 2]
            context_is_spatial: [B, N_ctx] bool
            mask_coords: [B, K_mask, 2] normalized (u, v) centers of masked tiles

        Returns:
            pred_masked: [B, K_mask, D]
        """
        B, K_mask, _ = mask_coords.shape
        device = context_tokens.device
        dtype = context_tokens.dtype

        mask_queries = self.mask_token.to(dtype=dtype).expand(B, K_mask, -1)
        x = torch.cat([context_tokens, mask_queries], dim=1)
        coords = torch.cat([context_coords.float(), mask_coords.float()], dim=1)
        is_spatial = torch.cat(
            [context_is_spatial, torch.ones(B, K_mask, device=device, dtype=torch.bool)],
            dim=1,
        )

        cos, sin = self.rope.compute_cos_sin(coords, is_spatial=is_spatial)
        h = x
        for block in self.blocks:
            h = block(h, cos, sin)

        pred_raw = h[:, -K_mask:]
        return self.out_proj(self.out_norm(pred_raw))


@dataclass
class DynamicsPrediction:
    """Predicted post-action screen latent state produced by ActionDynamicsPredictor."""

    pred_registers: torch.Tensor       # [B, R_reg, D]
    pred_global: torch.Tensor          # [B, N_tiles, D]
    pred_roi: torch.Tensor | None      # [B, N_roi, D] or None
    delta_global: torch.Tensor         # [B, N_tiles, D] predicted latent residual


class ActionDynamicsPredictor(nn.Module):
    """Lightweight 2-layer SAN residual dynamics predictor P_dyn(Z_t, a_t) -> Z_hat_{t+1}.

    Kept at inference for H2 latency-hidden action verification (executed during
    `post_action_settle_ms` before frame_{t+1} even arrives).

    The action conditioning token e(a_t) is stamped with continuous 2D RoPE at the
    action's exact screen location (u_a, v_a), enabling immediate spatial coupling to
    the clicked/scrolled tiles and ROI patches.
    """

    def __init__(
        self,
        enc_cfg: SianConfig,
        depth: int = 2,
        action_type_vocab: int = 12,
    ) -> None:
        super().__init__()
        self.cfg = _make_predictor_cfg(enc_cfg, depth=depth)
        self.rope = Continuous2DAxialRoPE(
            head_dim=self.cfg.head_dim,
            theta=self.cfg.rope_theta,
            coord_scale=self.cfg.rope_coord_scale,
        )
        self.action_type_embed = nn.Embedding(action_type_vocab, self.cfg.dim)
        # Continuous action vector: [u_a, v_a, dx, dy, has_text, log1p_dt_ms]
        self.action_cont_proj = nn.Linear(6, self.cfg.dim, bias=True)
        self.action_norm = ZeroCenteredRMSNorm(self.cfg.dim, eps=self.cfg.norm_eps)

        self.blocks = nn.ModuleList([SianBlock(self.cfg) for _ in range(depth)])
        self.out_norm = ZeroCenteredRMSNorm(self.cfg.dim, eps=self.cfg.norm_eps)
        # Zero-initialized residual head => starts as clean identity (delta = 0)
        self.delta_proj = nn.Linear(self.cfg.dim, self.cfg.dim, bias=False)
        nn.init.zeros_(self.delta_proj.weight)

    def encode_action_token(
        self,
        action_type: torch.Tensor,
        action_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode discrete action_type [B] + continuous action_vec [B, 6] -> (token [B,1,D], coord [B,1,2])."""
        tok = self.action_type_embed(action_type) + self.action_cont_proj(action_vec.to(self.action_cont_proj.weight.dtype))
        tok = self.action_norm(tok).unsqueeze(1)
        coord = action_vec[:, :2].float().unsqueeze(1).clamp(0.0, 1.0)  # (u_a, v_a)
        return tok, coord

    def forward(
        self,
        all_tokens: torch.Tensor,
        coords: torch.Tensor,
        is_spatial: torch.Tensor,
        n_reg: int,
        n_global: int,
        action_type: torch.Tensor,
        action_vec: torch.Tensor,
    ) -> DynamicsPrediction:
        """Predict post-action latent residual Z_hat_{t+1} = Z_t + Delta(Z_t, e(a_t))."""
        B, N_all, _ = all_tokens.shape
        device = all_tokens.device

        act_tok, act_coord = self.encode_action_token(action_type, action_vec)
        act_tok = act_tok.to(dtype=all_tokens.dtype)

        x = torch.cat([all_tokens, act_tok], dim=1)
        full_coords = torch.cat([coords.float(), act_coord], dim=1)
        full_spatial = torch.cat(
            [is_spatial, torch.ones(B, 1, device=device, dtype=torch.bool)],
            dim=1,
        )

        cos, sin = self.rope.compute_cos_sin(full_coords, is_spatial=full_spatial)
        h = x
        for block in self.blocks:
            h = block(h, cos, sin)

        # Strip action token and apply residual delta
        delta = self.delta_proj(self.out_norm(h[:, :N_all]))
        pred = all_tokens + delta

        pred_regs = pred[:, :n_reg]
        pred_glob = pred[:, n_reg : n_reg + n_global]
        delta_glob = delta[:, n_reg : n_reg + n_global]
        pred_roi = pred[:, n_reg + n_global :] if (N_all > n_reg + n_global) else None

        return DynamicsPrediction(
            pred_registers=pred_regs,
            pred_global=pred_glob,
            pred_roi=pred_roi,
            delta_global=delta_glob,
        )
