"""Unified LeJEPA + SIGReg + Matryoshka Ladder Pretrainer for SIAN."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sian.config import JepaConfig, SianConfig
from sian.jepa.masking import sample_ui_block_masks
from sian.jepa.predictors import ActionDynamicsPredictor, SpatialJepaPredictor
from sian.jepa.sigreg import SIGRegLoss, representation_diagnostics
from sian.models.sian import SianEncoder, SianOutput


@dataclass
class JepaLossOutput:
    """Structured loss breakdown and anti-collapse diagnostics for one pretraining step."""

    total_loss: torch.Tensor
    spatial_loss: torch.Tensor
    dynamics_loss: torch.Tensor
    sigreg_loss: torch.Tensor
    diagnostics: dict[str, float]


class SianJepaPretrainer(nn.Module):
    """End-to-end EMA-free, stop-grad-free LeJEPA + SIGReg pretraining wrapper for SIAN.

    Supports:
      - Axis 1: UI-edge-biased spatial masked latent prediction
      - Axis 2: Dirty-tile-weighted residual action dynamics prediction (optional if transitions given)
      - Axis 3: SIGReg Epps-Pulley isotropic Gaussian regularization at both global & tile scales
      - Matryoshka layer laddering across all exits in `enc_cfg.ladder_exits`
    """

    def __init__(self, enc_cfg: SianConfig, jepa_cfg: JepaConfig | None = None) -> None:
        super().__init__()
        self.enc_cfg = enc_cfg
        self.jepa_cfg = jepa_cfg or JepaConfig()

        self.encoder = SianEncoder(enc_cfg)
        self.spatial_predictor = SpatialJepaPredictor(
            enc_cfg, depth=self.jepa_cfg.spatial_predictor_depth
        )
        self.dynamics_predictor = ActionDynamicsPredictor(
            enc_cfg,
            depth=self.jepa_cfg.dynamics_predictor_depth,
            action_type_vocab=self.jepa_cfg.action_type_vocab,
        )
        self.sigreg_reg = SIGRegLoss(
            num_slices=self.jepa_cfg.sigreg_slices,
            num_knots=self.jepa_cfg.sigreg_knots,
            t_max=self.jepa_cfg.sigreg_t_max,
            queue_size=0,
        )
        self.sigreg_tiles = SIGRegLoss(
            num_slices=self.jepa_cfg.sigreg_slices,
            num_knots=self.jepa_cfg.sigreg_knots,
            t_max=self.jepa_cfg.sigreg_t_max,
            queue_size=0,
        )

    def _ladder_weights(self) -> dict[int, float]:
        exits = self.enc_cfg.ladder_exits
        raw = self.jepa_cfg.ladder_weights
        if len(raw) == len(exits):
            weights = list(raw)
        else:
            # Linearly increasing emphasis toward full depth
            weights = [float(i + 1) for i in range(len(exits))]
        total = sum(weights)
        return {exit_l: w / total for exit_l, w in zip(exits, weights)}

    def _sigreg_for_output(self, out: SianOutput) -> torch.Tensor:
        """Apply SIGReg to global registers (with micro-batch FIFO queue) AND spatial tiles."""
        # Pool [REG_STATE] + mean global tile so global summary starts high-rank immediately
        reg_state = 0.5 * (out.registers[:, 0] + out.global_tokens.mean(dim=1))  # [B, D]
        reg_dyn = out.registers[:, 1] if out.registers.shape[1] > 1 else reg_state
        loss_reg = 0.5 * (self.sigreg_reg(reg_state) + self.sigreg_reg(reg_dyn))

        # Randomly subsample spatial tiles to prevent tile-level dimensional collapse
        B, N_tiles, D = out.global_tokens.shape
        k_sub = min(self.jepa_cfg.sigreg_tile_subsample, N_tiles)
        idx = torch.randint(0, N_tiles, (B, k_sub), device=out.global_tokens.device)
        tiles_sub = torch.gather(
            out.global_tokens, 1, idx.unsqueeze(-1).expand(-1, -1, D)
        ).reshape(B * k_sub, D)
        loss_tiles = self.sigreg_tiles(tiles_sub)
        return 0.5 * (loss_reg + loss_tiles)

    def forward(
        self,
        frames_t: torch.Tensor,
        frames_t1: torch.Tensor | None = None,
        action_type: torch.Tensor | None = None,
        action_vec: torch.Tensor | None = None,
        dirty_mask: torch.Tensor | None = None,
        roi_crops_t: torch.Tensor | None = None,
        roi_boxes_t: torch.Tensor | None = None,
        roi_crops_t1: torch.Tensor | None = None,
        roi_boxes_t1: torch.Tensor | None = None,
        compute_diagnostics: bool = False,
    ) -> JepaLossOutput:
        B = frames_t.shape[0]
        jcfg = self.jepa_cfg
        ecfg = self.enc_cfg

        # 1. Run Stage A ONCE on frame_t and reuse tokens for both full_t and masked ctx_t!
        #    (Cuts Stage-A activation memory & conv compute by ~33% with exact equivalence.)
        stage_a_t = self.encoder.tokenizer(
            frames_t,
            roi_crops=roi_crops_t,
            roi_boxes=roi_boxes_t,
        )
        full_t = self.encoder._run_stage_b(
            global_tokens=stage_a_t.global_tokens,
            global_coords=stage_a_t.global_coords,
            roi_tokens=stage_a_t.roi_tokens,
            roi_coords=stage_a_t.roi_coords,
            return_ladder=True,
        )
        assert full_t.ladder_outputs is not None

        # 2. Sample UI-edge-biased spatial block mask and encode visible context tiles only
        mask_ratio = float(
            torch.empty(1).uniform_(jcfg.mask_ratio_min, jcfg.mask_ratio_max).item()
        )
        keep_idx, mask_idx = sample_ui_block_masks(
            frames_t,
            grid_h=ecfg.grid_h,
            grid_w=ecfg.grid_w,
            tile_size=ecfg.tile_size,
            mask_ratio=mask_ratio,
            num_blocks=jcfg.mask_num_blocks,
            edge_bias_strength=jcfg.edge_bias_strength,
        )
        ctx_t = self.encoder._run_stage_b(
            global_tokens=stage_a_t.global_tokens,
            global_coords=stage_a_t.global_coords,
            tile_keep_indices=keep_idx,
            return_ladder=True,
        )
        assert ctx_t.ladder_outputs is not None

        # Target coordinates of masked tiles
        all_global_coords = self.encoder.tokenizer.global_grid_coords.to(frames_t.device)
        mask_coords = all_global_coords[mask_idx]  # [B, K_mask, 2]

        # Optional post-action frame encoding for temporal dynamics axis
        # Uses SIAN's exact Stage-A dirty-tile cache during training too (only encodes dirty tiles of t+1)!
        full_t1: SianOutput | None = None
        if frames_t1 is not None and action_type is not None and action_vec is not None:
            stage_a_t1 = self.encoder.tokenizer(
                frames_t1,
                roi_crops=roi_crops_t1,
                roi_boxes=roi_boxes_t1,
                dirty_mask=dirty_mask if ecfg.tile_isolated_stem else None,
                cached_global_tokens=stage_a_t.global_tokens if ecfg.tile_isolated_stem else None,
            )
            full_t1 = self.encoder._run_stage_b(
                global_tokens=stage_a_t1.global_tokens,
                global_coords=stage_a_t1.global_coords,
                roi_tokens=stage_a_t1.roi_tokens,
                roi_coords=stage_a_t1.roi_coords,
                return_ladder=True,
            )

        ladder_w = self._ladder_weights()
        total_spatial = frames_t.new_zeros(())
        total_dyn = frames_t.new_zeros(())
        total_sigreg = frames_t.new_zeros(())

        idx_mask_expand = mask_idx.unsqueeze(-1).expand(-1, -1, ecfg.dim)

        # Full-depth exit runs full spatial + dirty-weighted action dynamics + SIGReg
        out_full_t = full_t.ladder_outputs[ecfg.depth]
        out_ctx_t = ctx_t.ladder_outputs[ecfg.depth]

        pred_masked = self.spatial_predictor(
            context_tokens=out_ctx_t.all_tokens,
            context_coords=out_ctx_t.coords,
            context_is_spatial=out_ctx_t.is_spatial,
            mask_coords=mask_coords,
        )
        tgt_masked = torch.gather(out_full_t.global_tokens, 1, idx_mask_expand)
        total_spatial = F.smooth_l1_loss(pred_masked, tgt_masked)

        total_sigreg = self._sigreg_for_output(out_full_t)
        if full_t1 is not None and full_t1.ladder_outputs is not None:
            out_full_t1 = full_t1.ladder_outputs[ecfg.depth]
            total_sigreg = 0.5 * (total_sigreg + self._sigreg_for_output(out_full_t1))

            if action_type is not None and action_vec is not None:
                dyn_pred = self.dynamics_predictor(
                    all_tokens=out_full_t.all_tokens,
                    coords=out_full_t.coords,
                    is_spatial=out_full_t.is_spatial,
                    n_reg=ecfg.num_registers,
                    n_global=ecfg.num_global_tiles,
                    action_type=action_type,
                    action_vec=action_vec,
                )
                reg_idx = 1 if ecfg.num_registers > 1 else 0
                l_dyn_reg = F.mse_loss(dyn_pred.pred_registers[:, reg_idx], out_full_t1.registers[:, reg_idx])

                tile_err = (dyn_pred.pred_global - out_full_t1.global_tokens).square().mean(dim=-1)
                if dirty_mask is not None:
                    tile_w = torch.where(
                        dirty_mask.bool(),
                        torch.full_like(tile_err, jcfg.dirty_tile_weight),
                        torch.ones_like(tile_err),
                    )
                    l_dyn_tile = (tile_err * tile_w).sum() / tile_w.sum().clamp_min(1.0)
                else:
                    l_dyn_tile = tile_err.mean()
                total_dyn = l_dyn_reg + l_dyn_tile

        # Intermediate Matryoshka ladder exits: align to full-depth representation + SIGReg
        # so a single shared H1/H2/H3 head family operates cleanly across all exit depths!
        for exit_l, w_l in ladder_w.items():
            if exit_l == ecfg.depth:
                continue
            out_mid_t = full_t.ladder_outputs[exit_l]
            total_spatial = total_spatial + w_l * F.smooth_l1_loss(
                out_mid_t.all_tokens, out_full_t.all_tokens.detach()
            )
            total_sigreg = total_sigreg + w_l * self._sigreg_for_output(out_mid_t)

        pred_term = total_spatial + (jcfg.dynamics_beta * total_dyn if full_t1 is not None else 0.0)
        lam = jcfg.sigreg_lambda
        total_loss = (1.0 - lam) * pred_term + lam * total_sigreg

        diag = (
            representation_diagnostics(0.5 * (full_t.registers[:, 0] + full_t.global_tokens.mean(dim=1)))
            if compute_diagnostics
            else {"batch_size": float(B)}
        )
        diag["batch_size"] = float(B)

        return JepaLossOutput(
            total_loss=total_loss,
            spatial_loss=total_spatial.detach(),
            dynamics_loss=total_dyn.detach(),
            sigreg_loss=total_sigreg.detach(),
            diagnostics=diag,
        )
