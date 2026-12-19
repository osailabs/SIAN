"""Configuration dataclasses and canonical ablation presets for SIAN."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class BlockVariant(str, Enum):
    """Controlled Stage-B architecture ablation variants (A0-A3)."""

    A0_PURE_SAN = "a0_pure_san"        # Pure FFN-free SAN + scalar/per-head residual write gate
    A1_GATED_SAN = "a1_gated_san"      # FFN-free SAN + multiplicative SiLU attention output gate
    A2_MONARCH_SAN = "a2_monarch_san"  # SAN + Needle-3-inspired Kronecker/Monarch micro-MLP
    A3_VIT_SWIGLU = "a3_vit_swiglu"    # Controlled ViT baseline with standard 4x SwiGLU FFN


@dataclass(frozen=True)
class SianConfig:
    """Complete configuration for the SIAN vision encoder."""

    variant: BlockVariant = BlockVariant.A1_GATED_SAN
    dim: int = 256
    depth: int = 12
    num_heads: int = 8
    num_kv_heads: int = 2
    num_registers: int = 4

    # Dual-scale input geometry
    global_width: int = 512
    global_height: int = 288
    tile_size: int = 32          # 512x288 / 32 = 16x9 = 144 macro-tiles (1:1 with eh-os dirty bitmask)
    roi_size: int = 128          # 128x128 native crop / 16 = 8x8 = 64 ROI tokens
    stem_channels: Tuple[int, int, int, int] = (48, 96, 160, 192)
    tile_isolated_stem: bool = True  # True => 100% bit-exact Stage-A clean-tile cache

    # 2D Continuous Axial RoPE
    rope_theta: float = 100.0
    rope_coord_scale: float = 32.0

    # Variant-specific params
    gate_init_bias: float = -1.7346  # sigmoid(-1.7346) ~= 0.15 for clean deep residual init
    gate_low_rank: int = 0           # 0 => full dxd gate for A1; >0 => bottleneck rank r
    monarch_block_size: int = 16     # b1 for A2 Monarch factorization (dim = b1 * b2)
    ffn_dim: int = 688               # SwiGLU hidden dim for A3 ViT control (~8/3 * 256)

    # Matryoshka layer laddering (1-indexed layer numbers that act as valid runtime exits)
    ladder_exits: Tuple[int, ...] = (4, 8, 12)
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.dim % self.num_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for 2D axial RoPE")
        if self.global_width % self.tile_size != 0 or self.global_height % self.tile_size != 0:
            raise ValueError("global_width and global_height must be multiples of tile_size")
        if self.roi_size % 16 != 0:
            raise ValueError("roi_size must be a multiple of 16 (conv stem stride)")
        if self.tile_size != 32:
            raise ValueError("tile_size must be 32 (2x2 quadrants of stride-16 conv stem)")
        for exit_l in self.ladder_exits:
            if not (1 <= exit_l <= self.depth):
                raise ValueError(f"ladder exit {exit_l} outside 1..{self.depth}")
        if self.depth not in self.ladder_exits:
            raise ValueError(f"ladder_exits {self.ladder_exits} must include full depth {self.depth}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @property
    def grid_w(self) -> int:
        return self.global_width // self.tile_size

    @property
    def grid_h(self) -> int:
        return self.global_height // self.tile_size

    @property
    def num_global_tiles(self) -> int:
        return self.grid_w * self.grid_h

    @property
    def num_roi_tokens(self) -> int:
        side = self.roi_size // 16
        return side * side

    # --- Canonical Ablation Presets ---

    @classmethod
    def a0_small(cls) -> "SianConfig":
        return cls(variant=BlockVariant.A0_PURE_SAN, dim=256, depth=12, num_heads=8, num_kv_heads=2)

    @classmethod
    def a0_deep(cls) -> "SianConfig":
        return cls(
            variant=BlockVariant.A0_PURE_SAN,
            dim=256,
            depth=24,
            num_heads=8,
            num_kv_heads=2,
            ladder_exits=(8, 16, 24),
        )

    @classmethod
    def a1_gated(cls) -> "SianConfig":
        return cls(variant=BlockVariant.A1_GATED_SAN, dim=256, depth=12, num_heads=8, num_kv_heads=2)

    @classmethod
    def a2_monarch(cls) -> "SianConfig":
        return cls(
            variant=BlockVariant.A2_MONARCH_SAN,
            dim=256,
            depth=12,
            num_heads=8,
            num_kv_heads=2,
            monarch_block_size=16,
        )

    @classmethod
    def a3_vit_5l(cls) -> "SianConfig":
        return cls(
            variant=BlockVariant.A3_VIT_SWIGLU,
            dim=256,
            depth=5,
            num_heads=8,
            num_kv_heads=8,
            ffn_dim=688,
            ladder_exits=(3, 5),
        )

    @classmethod
    def a3_vit_12l(cls) -> "SianConfig":
        return cls(
            variant=BlockVariant.A3_VIT_SWIGLU,
            dim=256,
            depth=12,
            num_heads=8,
            num_kv_heads=8,
            ffn_dim=688,
            ladder_exits=(4, 8, 12),
        )

    @classmethod
    def base_gated(cls) -> "SianConfig":
        return cls(
            variant=BlockVariant.A1_GATED_SAN,
            dim=384,
            depth=12,
            num_heads=12,
            num_kv_heads=3,
            monarch_block_size=16,
        )


@dataclass(frozen=True)
class JepaConfig:
    """LeJEPA + SIGReg + Dual-Axis Desktop Pretraining configuration."""

    spatial_predictor_depth: int = 4
    dynamics_predictor_depth: int = 2
    action_type_vocab: int = 12

    # LeJEPA loss weights
    sigreg_lambda: float = 0.04
    dynamics_beta: float = 1.0
    dirty_tile_weight: float = 4.0
    ladder_weights: Tuple[float, ...] = (0.15, 0.25, 0.60)

    # SIGReg Epps-Pulley numerical quadrature
    sigreg_slices: int = 512
    sigreg_knots: int = 17
    sigreg_t_max: float = 3.0
    sigreg_tile_subsample: int = 16

    # UI-aware spatial masking
    mask_ratio_min: float = 0.40
    mask_ratio_max: float = 0.60
    mask_num_blocks: int = 4
    edge_bias_strength: float = 2.0


@dataclass(frozen=True)
class GuiHeadConfig:
    """Configuration for H1/H2/H3 zero-decode GUI perception heads."""

    num_state_flags: int = 10
    num_app_archetypes: int = 10
    num_verify_classes: int = 5
    dom_meta_dim: int = 8
    dom_meta_proj_dim: int = 32
    h1_hidden_dim: int = 128
    h2_hidden_dim: int = 128
    h3_role_vocab: int = 24
    h3_instruction_dim: int = 256
    h3_temperature: float = 0.07
    h3_prob_threshold: float = 0.60
    h3_margin_threshold: float = 0.15
    action_type_vocab: int = 12
    flag_names: Tuple[str, ...] = field(
        default=(
            "dom_opaque",
            "loading_spinner",
            "modal_dialog",
            "dropdown_menu",
            "login_or_credential",
            "captcha_or_mfa",
            "uac_elevation",
            "error_toast",
            "video_or_game",
            "text_input_focused",
        )
    )
    app_names: Tuple[str, ...] = field(
        default=(
            "browser",
            "code_editor",
            "terminal",
            "file_manager",
            "doc_sheet",
            "chat_mail",
            "creative_canvas",
            "media_game",
            "os_settings",
            "other",
        )
    )
    verify_names: Tuple[str, ...] = field(
        default=(
            "ok_expected",
            "no_op",
            "still_loading",
            "unexpected_modal_or_blocker",
            "error_state",
        )
    )
