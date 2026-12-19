"""Stage-A exact-cacheable visual front-end: Shared Tiny Conv Stem + Dual-Scale Tokenizers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sian.config import SianConfig
from sian.ops.norms import RMSNorm2d, ZeroCenteredRMSNorm


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 + Pointwise 1x1 conv with zero-centered RMSNorm2d and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = RMSNorm2d(out_ch, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.pw(self.dw(x))))


class ResidualDWBlock(nn.Module):
    """Lightweight residual depthwise-separable conv block for local icon/glyph fidelity."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm2d(channels, eps=eps)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(F.silu(self.dw(self.norm(x))))


class SharedConvStem(nn.Module):
    """Shared ~92K-param stride-16 conv stem extracting nonlinear local UI primitives.

    Processes either:
      - Global 32x32 macro-tiles: [M, 3, 32, 32] -> [M, C4, 2, 2]
      - Foveated 128x128 ROI crops: [M, 3, 128, 128] -> [M, C4, 8, 8]
    """

    def __init__(self, channels: tuple[int, int, int, int] = (48, 96, 160, 192), eps: float = 1e-6) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.out_channels = c4

        self.stem1_conv = nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem1_norm = RMSNorm2d(c1, eps=eps)

        self.stem2_down = DepthwiseSeparableConv(c1, c2, stride=2, eps=eps)
        self.stem2_res = ResidualDWBlock(c2, eps=eps)

        self.stem3_down = DepthwiseSeparableConv(c2, c3, stride=2, eps=eps)
        self.stem3_res = ResidualDWBlock(c3, eps=eps)

        self.stem4_down = DepthwiseSeparableConv(c3, c4, stride=2, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem1_norm(self.stem1_conv(x)))
        h = self.stem2_res(self.stem2_down(h))
        h = self.stem3_res(self.stem3_down(h))
        h = self.stem4_down(h)
        return h


@dataclass
class StageATokens:
    """Output of Stage A containing global tile tokens, optional ROI tokens, and normalized coords."""

    global_tokens: torch.Tensor     # [B, N_tiles, D]
    global_coords: torch.Tensor     # [B, N_tiles, 2] normalized (u, v) in [0, 1]
    roi_tokens: torch.Tensor | None # [B, R * N_roi, D] or None
    roi_coords: torch.Tensor | None # [B, R * N_roi, 2] or None


class StageATokenizer(nn.Module):
    """Exact-cacheable Stage-A tokenizer for Global macro-tiles + Foveated native ROI crops."""

    def __init__(self, cfg: SianConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = SharedConvStem(cfg.stem_channels, eps=cfg.norm_eps)
        c4 = cfg.stem_channels[-1]

        # Global quadrant-preserving merge: flatten [C4, 2, 2] -> 4*C4 -> D
        self.global_merge = nn.Linear(4 * c4, cfg.dim, bias=False)
        self.global_norm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)

        # Native-resolution ROI patch projector: C4 -> D
        self.roi_proj = nn.Linear(c4, cfg.dim, bias=False)
        self.roi_norm = ZeroCenteredRMSNorm(cfg.dim, eps=cfg.norm_eps)

        # Shared scale + stream conditioning (log w, log h) -> D
        self.scale_proj = nn.Linear(2, cfg.dim, bias=True)
        self.stream_embed = nn.Embedding(2, cfg.dim)  # 0 = global, 1 = roi

        # Precompute canonical 16x9 global tile centers & log-scale
        grid_coords, grid_log_scale = self._build_global_geometry(cfg.grid_h, cfg.grid_w)
        self.register_buffer("global_grid_coords", grid_coords, persistent=False)        # [N_tiles, 2]
        self.register_buffer("global_grid_log_scale", grid_log_scale, persistent=False)  # [1, 2]

    @staticmethod
    def _build_global_geometry(grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        ys = (torch.arange(grid_h, dtype=torch.float32) + 0.5) / grid_h
        xs = (torch.arange(grid_w, dtype=torch.float32) + 0.5) / grid_w
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)  # [grid_h * grid_w, 2]
        log_scale = torch.tensor([[math.log(1.0 / grid_w), math.log(1.0 / grid_h)]], dtype=torch.float32)
        return coords, log_scale

    def _split_macro_tiles(self, global_frames: torch.Tensor) -> torch.Tensor:
        """Split [B, 3, H, W] -> [B, grid_h * grid_w, 3, tile_size, tile_size]."""
        B, C, H, W = global_frames.shape
        ts = self.cfg.tile_size
        if H != self.cfg.global_height or W != self.cfg.global_width:
            raise ValueError(
                f"Expected global frame ({self.cfg.global_height}, {self.cfg.global_width}), got ({H}, {W})"
            )
        gh, gw = self.cfg.grid_h, self.cfg.grid_w
        tiles = global_frames.reshape(B, C, gh, ts, gw, ts)
        tiles = tiles.permute(0, 2, 4, 1, 3, 5).contiguous()
        return tiles.reshape(B, gh * gw, C, ts, ts)

    def _encode_tile_batch(self, tiles: torch.Tensor) -> torch.Tensor:
        """Encode flattened tile batch [M, 3, 32, 32] -> [M, D] with scale+stream conditioning."""
        feat = self.stem(tiles)                         # [M, C4, 2, 2]
        quad = feat.flatten(1)                          # [M, 4 * C4]
        tok = self.global_norm(self.global_merge(quad)) # [M, D]
        log_scale = self.global_grid_log_scale.to(device=tok.device, dtype=tok.dtype)
        stream_bias = self.stream_embed.weight[0].to(dtype=tok.dtype)
        return tok + self.scale_proj(log_scale) + stream_bias

    def encode_global_full(self, global_frames: torch.Tensor) -> torch.Tensor:
        """Encode all global macro-tiles [B, 3, H, W] -> [B, N_tiles, D]."""
        B = global_frames.shape[0]
        if self.cfg.tile_isolated_stem:
            tiles = self._split_macro_tiles(global_frames)          # [B, N_tiles, 3, 32, 32]
            flat_tokens = self._encode_tile_batch(tiles.reshape(-1, 3, self.cfg.tile_size, self.cfg.tile_size))
            return flat_tokens.reshape(B, self.cfg.num_global_tiles, self.cfg.dim)
        # Continuous stem ablation (requires 1-tile halo dilation for exact incremental updates)
        feat = self.stem(global_frames)                             # [B, C4, 2*gh, 2*gw]
        C4 = feat.shape[1]
        gh, gw = self.cfg.grid_h, self.cfg.grid_w
        quad = feat.reshape(B, C4, gh, 2, gw, 2).permute(0, 2, 4, 1, 3, 5).contiguous()
        quad = quad.reshape(B * gh * gw, 4 * C4)
        tok = self.global_norm(self.global_merge(quad))
        log_scale = self.global_grid_log_scale.to(device=tok.device, dtype=tok.dtype)
        stream_bias = self.stream_embed.weight[0].to(dtype=tok.dtype)
        return (tok + self.scale_proj(log_scale) + stream_bias).reshape(B, gh * gw, self.cfg.dim)

    def encode_global_incremental(
        self,
        global_frames: torch.Tensor,
        dirty_mask: torch.Tensor,
        cached_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Bit-exact incremental Stage-A update: encodes ONLY dirty_mask tiles!

        Args:
            global_frames: [B, 3, H, W]
            dirty_mask: BoolTensor [B, N_tiles] (True where macro-tile pixels changed)
            cached_tokens: Previous Stage-A output [B, N_tiles, D]
        """
        if not self.cfg.tile_isolated_stem:
            raise RuntimeError(
                "Incremental dirty-tile encoding without halo dilation requires tile_isolated_stem=True"
            )
        if dirty_mask.dtype != torch.bool:
            dirty_mask = dirty_mask.bool()
        out = cached_tokens.clone()
        if not dirty_mask.any():
            return out

        tiles = self._split_macro_tiles(global_frames)  # [B, N_tiles, 3, 32, 32]
        dirty_tiles = tiles[dirty_mask]                 # [M_dirty, 3, 32, 32]
        updated = self._encode_tile_batch(dirty_tiles)  # [M_dirty, D]
        out[dirty_mask] = updated.to(out.dtype)
        return out

    def encode_rois(
        self,
        roi_crops: torch.Tensor,
        roi_boxes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode R foveated native-resolution ROI crops per image into shared 2D coordinate space.

        Args:
            roi_crops: [B, R, 3, roi_size, roi_size]
            roi_boxes: [B, R, 4] normalized (x0, y0, x1, y1) in [0, 1] on the full frame

        Returns:
            roi_tokens: [B, R * N_roi, D]
            roi_coords: [B, R * N_roi, 2]
        """
        B, R, C, H, W = roi_crops.shape
        if H != self.cfg.roi_size or W != self.cfg.roi_size:
            raise ValueError(f"Expected ROI crop ({self.cfg.roi_size}, {self.cfg.roi_size}), got ({H}, {W})")

        flat_crops = roi_crops.reshape(B * R, C, H, W)
        feat = self.stem(flat_crops)                    # [B*R, C4, side, side]
        side = feat.shape[-1]
        tokens = feat.permute(0, 2, 3, 1).contiguous().reshape(B, R * side * side, feat.shape[1])
        tokens = self.roi_norm(self.roi_proj(tokens))   # [B, R * N_roi, D]

        # Build exact normalized (u, v) and (log w, log h) for every ROI patch
        grid_1d = (torch.arange(side, device=roi_boxes.device, dtype=torch.float32) + 0.5) / side
        gy, gx = torch.meshgrid(grid_1d, grid_1d, indexing="ij")  # [side, side]
        gx = gx.reshape(1, 1, side * side)
        gy = gy.reshape(1, 1, side * side)

        x0 = roi_boxes[..., 0:1].float()  # [B, R, 1]
        y0 = roi_boxes[..., 1:2].float()
        x1 = roi_boxes[..., 2:3].float()
        y1 = roi_boxes[..., 3:4].float()
        box_w = (x1 - x0).clamp_min(1e-4)
        box_h = (y1 - y0).clamp_min(1e-4)

        u = x0 + gx * box_w               # [B, R, side*side]
        v = y0 + gy * box_h
        roi_coords = torch.stack([u, v], dim=-1).reshape(B, R * side * side, 2)

        patch_log_w = torch.log((box_w / side).clamp_min(1e-5))  # [B, R, 1]
        patch_log_h = torch.log((box_h / side).clamp_min(1e-5))
        log_scale = torch.cat([patch_log_w, patch_log_h], dim=-1)  # [B, R, 2]
        scale_emb = self.scale_proj(log_scale.to(tokens.dtype))    # [B, R, D]
        scale_emb = scale_emb.unsqueeze(2).expand(B, R, side * side, self.cfg.dim).reshape(
            B, R * side * side, self.cfg.dim
        )
        stream_bias = self.stream_embed.weight[1].to(dtype=tokens.dtype)
        tokens = tokens + scale_emb + stream_bias
        return tokens, roi_coords

    def forward(
        self,
        global_frames: torch.Tensor,
        roi_crops: torch.Tensor | None = None,
        roi_boxes: torch.Tensor | None = None,
        dirty_mask: torch.Tensor | None = None,
        cached_global_tokens: torch.Tensor | None = None,
    ) -> StageATokens:
        B = global_frames.shape[0]
        if dirty_mask is not None and cached_global_tokens is not None:
            global_tokens = self.encode_global_incremental(global_frames, dirty_mask, cached_global_tokens)
        else:
            global_tokens = self.encode_global_full(global_frames)

        global_coords = self.global_grid_coords.to(device=global_frames.device).unsqueeze(0).expand(B, -1, -1)

        roi_tokens: torch.Tensor | None = None
        roi_coords: torch.Tensor | None = None
        if roi_crops is not None:
            if roi_boxes is None:
                raise ValueError("roi_boxes must be provided whenever roi_crops is not None")
            roi_tokens, roi_coords = self.encode_rois(roi_crops, roi_boxes)

        return StageATokens(
            global_tokens=global_tokens,
            global_coords=global_coords,
            roi_tokens=roi_tokens,
            roi_coords=roi_coords,
        )
