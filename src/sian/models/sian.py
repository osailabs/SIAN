"""Full SIAN Encoder: Dual-Scale Stage-A Cache + Stage-B Matryoshka Laddered SIAN Stack."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from sian.config import SianConfig
from sian.models.blocks import SianBlock
from sian.models.stem import StageATokenizer
from sian.ops.norms import ZeroCenteredRMSNorm
from sian.ops.rope2d import Continuous2DAxialRoPE


@dataclass
class TileCacheState:
    """L2-resident Stage-A clean-tile token cache (144 x 256 x 4B = 147 KB per stream)."""

    global_tokens: torch.Tensor  # [B, N_tiles, D]


@dataclass
class SianOutput:
    """Structured output of SianEncoder at the active (or all laddered) exit depths."""

    registers: torch.Tensor                        # [B, R_reg, D] ([STATE, DYN, LAYOUT, SCRATCH])
    global_tokens: torch.Tensor                    # [B, N_kept_global, D]
    roi_tokens: torch.Tensor | None                # [B, N_roi_total, D] or None
    all_tokens: torch.Tensor                       # [B, R_reg + N_kept_global + N_roi_total, D]
    coords: torch.Tensor                           # [B, N_all, 2]
    is_spatial: torch.Tensor                       # [B, N_all] bool
    exit_depth: int
    ladder_outputs: dict[int, "SianOutput"] | None = None


class SianEncoder(nn.Module):
    """Simple Image Attention Network (SIAN) Vision Encoder.

    Key properties:
      - Stage A: Shared ~92K-param conv stem + quadrant-preserving 32x32 macro-tile merge
        aligned 1-to-1 with 16x9 dirty-tile bitmasks (100% bit-exact incremental cache).
      - Stage B: Continuous 2D Axial RoPE + QK-Norm GQA + A0/A1/A2/A3 blocks over compact
        sequence (~212 tokens: 4 registers + 144 global tiles + 64 native-res ROI patches).
      - Matryoshka Layer Laddering: valid normalized runtime exits at `cfg.ladder_exits`.
    """

    def __init__(self, cfg: SianConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = StageATokenizer(cfg)
        self.rope = Continuous2DAxialRoPE(
            head_dim=cfg.head_dim,
            theta=cfg.rope_theta,
            coord_scale=cfg.rope_coord_scale,
        )

        # 4 learnable position-invariant register tokens: [STATE, DYN, LAYOUT, SCRATCH]
        self.registers = nn.Parameter(torch.randn(1, cfg.num_registers, cfg.dim) * 0.02)

        self.blocks = nn.ModuleList([SianBlock(cfg) for _ in range(cfg.depth)])

        # Dedicated final norm per Matryoshka ladder exit so every exit is cleanly calibrated
        self.ladder_norms = nn.ModuleDict(
            {str(exit_l): ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps) for exit_l in cfg.ladder_exits}
        )

    def _package_exit(
        self,
        h: torch.Tensor,
        exit_l: int,
        n_reg: int,
        n_global: int,
        n_roi: int,
        coords: torch.Tensor,
        is_spatial: torch.Tensor,
    ) -> SianOutput:
        h_norm = self.ladder_norms[str(exit_l)](h)
        regs = h_norm[:, :n_reg]
        glob = h_norm[:, n_reg : n_reg + n_global]
        roi = h_norm[:, n_reg + n_global :] if n_roi > 0 else None
        return SianOutput(
            registers=regs,
            global_tokens=glob,
            roi_tokens=roi,
            all_tokens=h_norm,
            coords=coords,
            is_spatial=is_spatial,
            exit_depth=exit_l,
        )

    def _run_stage_b(
        self,
        global_tokens: torch.Tensor,
        global_coords: torch.Tensor,
        roi_tokens: torch.Tensor | None = None,
        roi_coords: torch.Tensor | None = None,
        tile_keep_indices: torch.Tensor | None = None,
        exit_depth: int | None = None,
        return_ladder: bool = False,
    ) -> SianOutput:
        B = global_tokens.shape[0]
        device = global_tokens.device
        dtype = global_tokens.dtype

        if tile_keep_indices is not None:
            # Gather visible unmasked global tiles [B, K_vis] for fast JEPA masked pretraining
            idx_tok = tile_keep_indices.unsqueeze(-1).expand(-1, -1, self.cfg.dim)
            idx_crd = tile_keep_indices.unsqueeze(-1).expand(-1, -1, 2)
            global_tokens = torch.gather(global_tokens, 1, idx_tok)
            global_coords = torch.gather(global_coords, 1, idx_crd)

        n_reg = self.cfg.num_registers
        n_global = global_tokens.shape[1]
        n_roi = roi_tokens.shape[1] if roi_tokens is not None else 0

        regs = self.registers.to(dtype=dtype).expand(B, -1, -1)
        reg_coords = torch.zeros(B, n_reg, 2, device=device, dtype=torch.float32)

        parts = [regs, global_tokens]
        coord_parts = [reg_coords, global_coords.float()]
        spatial_parts = [
            torch.zeros(B, n_reg, device=device, dtype=torch.bool),
            torch.ones(B, n_global, device=device, dtype=torch.bool),
        ]
        if roi_tokens is not None and roi_coords is not None:
            parts.append(roi_tokens)
            coord_parts.append(roi_coords.float())
            spatial_parts.append(torch.ones(B, n_roi, device=device, dtype=torch.bool))

        x = torch.cat(parts, dim=1)
        coords = torch.cat(coord_parts, dim=1)
        is_spatial = torch.cat(spatial_parts, dim=1)

        cos, sin = self.rope.compute_cos_sin(coords, is_spatial=is_spatial)

        target_depth = self.cfg.depth if exit_depth is None else exit_depth
        if target_depth not in self.cfg.ladder_exits:
            raise ValueError(
                f"exit_depth={target_depth} must be one of cfg.ladder_exits={self.cfg.ladder_exits}"
            )

        ladder_map: dict[int, SianOutput] | None = {} if return_ladder else None
        h = x
        for layer_idx, block in enumerate(self.blocks[:target_depth], start=1):
            h = block(h, cos, sin)
            if return_ladder and layer_idx in self.cfg.ladder_exits:
                assert ladder_map is not None
                ladder_map[layer_idx] = self._package_exit(
                    h, layer_idx, n_reg, n_global, n_roi, coords, is_spatial
                )

        if return_ladder:
            assert ladder_map is not None
            final_out = ladder_map[target_depth]
            final_out.ladder_outputs = ladder_map
            return final_out

        return self._package_exit(h, target_depth, n_reg, n_global, n_roi, coords, is_spatial)

    def forward(
        self,
        global_frames: torch.Tensor,
        roi_crops: torch.Tensor | None = None,
        roi_boxes: torch.Tensor | None = None,
        tile_keep_indices: torch.Tensor | None = None,
        exit_depth: int | None = None,
        return_ladder: bool = False,
    ) -> SianOutput:
        """Full cold forward pass over Global frame (+ optional native-res ROI crops)."""
        stage_a = self.tokenizer(global_frames, roi_crops=roi_crops, roi_boxes=roi_boxes)
        return self._run_stage_b(
            global_tokens=stage_a.global_tokens,
            global_coords=stage_a.global_coords,
            roi_tokens=stage_a.roi_tokens,
            roi_coords=stage_a.roi_coords,
            tile_keep_indices=tile_keep_indices,
            exit_depth=exit_depth,
            return_ladder=return_ladder,
        )

    def forward_incremental(
        self,
        global_frames: torch.Tensor,
        dirty_mask: torch.Tensor | None = None,
        cache: TileCacheState | None = None,
        roi_crops: torch.Tensor | None = None,
        roi_boxes: torch.Tensor | None = None,
        exit_depth: int | None = None,
    ) -> tuple[SianOutput, TileCacheState]:
        """Exact incremental forward pass reusing L2-resident Stage-A clean tiles.

        On first call (`cache=None`), populates the cache via a cold Stage-A pass.
        On subsequent frames, encodes ONLY tiles where `dirty_mask` is True and runs
        exact full Stage-B global attention over the compact 212-token sequence.
        """
        cached_tokens = cache.global_tokens if cache is not None else None
        stage_a = self.tokenizer(
            global_frames,
            roi_crops=roi_crops,
            roi_boxes=roi_boxes,
            dirty_mask=dirty_mask,
            cached_global_tokens=cached_tokens,
        )
        new_cache = TileCacheState(global_tokens=stage_a.global_tokens.detach())
        out = self._run_stage_b(
            global_tokens=stage_a.global_tokens,
            global_coords=stage_a.global_coords,
            roi_tokens=stage_a.roi_tokens,
            roi_coords=stage_a.roi_coords,
            exit_depth=exit_depth,
            return_ladder=False,
        )
        return out, new_cache

    def count_parameters(self) -> dict[str, int]:
        stem_params = sum(p.numel() for p in self.tokenizer.parameters())
        block_params = sum(p.numel() for p in self.blocks.parameters())
        other_params = sum(p.numel() for p in self.ladder_norms.parameters()) + self.registers.numel()
        return {
            "stage_a_tokenizer": stem_params,
            "stage_b_blocks": block_params,
            "registers_and_norms": other_params,
            "total": stem_params + block_params + other_params,
        }
