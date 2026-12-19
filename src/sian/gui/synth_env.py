"""Procedural Synthetic Desktop UI Transition Generator with strict unseen-app/theme splits.

Generates realistic 512x288 global desktop frames + 128x128 native-resolution ROI crops +
exact 16x9 dirty-tile bitmasks + ground-truth H1/H2/H3 labels + animated distractors
(blinking cursors, clocks, video boxes) at hundreds of samples/sec with zero external deps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from sian.gui.schema import (
    APP_ARCHETYPES,
    CANDIDATE_ROLES,
    STATE_FLAGS,
    VERIFY_CLASSES,
    ActionType,
)

# Strict visual theme separation: train palettes vs UNSEEN held-out test palettes!
TRAIN_PALETTES: tuple[dict[str, tuple[float, float, float]], ...] = (
    # Dark Slate (VS Code / modern dark)
    {
        "bg": (0.11, 0.12, 0.15),
        "chrome": (0.16, 0.17, 0.21),
        "panel": (0.14, 0.15, 0.19),
        "accent": (0.20, 0.52, 0.92),
        "text": (0.85, 0.87, 0.90),
        "muted": (0.42, 0.45, 0.52),
        "danger": (0.86, 0.24, 0.26),
        "ok": (0.22, 0.72, 0.44),
    },
    # Light Paper
    {
        "bg": (0.96, 0.96, 0.97),
        "chrome": (0.88, 0.89, 0.91),
        "panel": (0.92, 0.93, 0.95),
        "accent": (0.12, 0.45, 0.88),
        "text": (0.14, 0.16, 0.19),
        "muted": (0.55, 0.58, 0.63),
        "danger": (0.82, 0.18, 0.22),
        "ok": (0.16, 0.64, 0.36),
    },
    # Nord Blue
    {
        "bg": (0.18, 0.20, 0.25),
        "chrome": (0.23, 0.26, 0.32),
        "panel": (0.21, 0.24, 0.29),
        "accent": (0.53, 0.75, 0.82),
        "text": (0.90, 0.91, 0.94),
        "muted": (0.48, 0.53, 0.60),
        "danger": (0.75, 0.38, 0.42),
        "ok": (0.64, 0.75, 0.55),
    },
    # Solarized Dark
    {
        "bg": (0.00, 0.17, 0.21),
        "chrome": (0.03, 0.21, 0.26),
        "panel": (0.02, 0.19, 0.24),
        "accent": (0.15, 0.55, 0.82),
        "text": (0.58, 0.63, 0.63),
        "muted": (0.35, 0.43, 0.46),
        "danger": (0.86, 0.20, 0.18),
        "ok": (0.52, 0.60, 0.00),
    },
)

UNSEEN_TEST_PALETTES: tuple[dict[str, tuple[float, float, float]], ...] = (
    # High-Contrast Obsidian (never seen in train)
    {
        "bg": (0.04, 0.04, 0.06),
        "chrome": (0.12, 0.10, 0.16),
        "panel": (0.08, 0.07, 0.11),
        "accent": (0.95, 0.68, 0.14),
        "text": (0.96, 0.96, 0.98),
        "muted": (0.52, 0.48, 0.58),
        "danger": (0.95, 0.22, 0.34),
        "ok": (0.18, 0.84, 0.58),
    },
    # Warm Cream Light (never seen in train)
    {
        "bg": (0.98, 0.95, 0.89),
        "chrome": (0.91, 0.86, 0.78),
        "panel": (0.94, 0.90, 0.83),
        "accent": (0.76, 0.34, 0.16),
        "text": (0.20, 0.16, 0.12),
        "muted": (0.56, 0.50, 0.44),
        "danger": (0.78, 0.16, 0.16),
        "ok": (0.24, 0.58, 0.32),
    },
    # Rose Pine Mauve (never seen in train)
    {
        "bg": (0.10, 0.09, 0.14),
        "chrome": (0.15, 0.14, 0.21),
        "panel": (0.12, 0.11, 0.18),
        "accent": (0.92, 0.44, 0.57),
        "text": (0.88, 0.87, 0.96),
        "muted": (0.43, 0.42, 0.53),
        "danger": (0.92, 0.32, 0.45),
        "ok": (0.61, 0.81, 0.85),
    },
)

ICON_ROLES: tuple[str, ...] = (
    "icon_gear",
    "icon_trash",
    "icon_search",
    "icon_play",
    "icon_save",
    "icon_close",
    "icon_plus",
    "icon_folder",
    "icon_lock",
    "icon_refresh",
)

ROLE_TO_ID: dict[str, int] = {r: i for i, r in enumerate(CANDIDATE_ROLES)}
FLAG_TO_ID: dict[str, int] = {f: i for i, f in enumerate(STATE_FLAGS)}
VERIFY_TO_ID: dict[str, int] = {v: i for i, v in enumerate(VERIFY_CLASSES)}


def compute_dirty_mask(
    frame_t: np.ndarray,
    frame_t1: np.ndarray,
    tile_size: int = 32,
    threshold: float = 0.015,
) -> np.ndarray:
    """Compute exact 16x9 boolean dirty-tile bitmask between two [3, H, W] frames."""
    _, H, W = frame_t.shape
    gh, gw = H // tile_size, W // tile_size
    diff = np.abs(frame_t1 - frame_t)  # [3, H, W]
    diff_tiles = diff.reshape(3, gh, tile_size, gw, tile_size).mean(axis=(0, 2, 4))
    return (diff_tiles > threshold).reshape(-1)  # [144] bool


def _fill_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[float, float, float]) -> None:
    _, H, W = img.shape
    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
    if x1 > x0 and y1 > y0:
        img[0, y0:y1, x0:x1] = color[0]
        img[1, y0:y1, x0:x1] = color[1]
        img[2, y0:y1, x0:x1] = color[2]


def _draw_border(
    img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[float, float, float], thickness: int = 2
) -> None:
    _fill_rect(img, x0, y0, x1, y0 + thickness, color)
    _fill_rect(img, x0, y1 - thickness, x1, y1, color)
    _fill_rect(img, x0, y0, x0 + thickness, y1, color)
    _fill_rect(img, x1 - thickness, y0, x1, y1, color)


def _draw_icon(
    img: np.ndarray,
    cx: int,
    cy: int,
    icon_name: str,
    color: tuple[float, float, float],
    size: int = 12,
) -> None:
    """Draw distinct geometric 12x12..16x16 UI glyph primitives to probe fine icon discrimination."""
    r = size // 2
    if icon_name == "icon_gear":
        _draw_border(img, cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2, color, 2)
        _fill_rect(img, cx - 1, cy - r, cx + 2, cy - r + 3, color)
        _fill_rect(img, cx - 1, cy + r - 3, cx + 2, cy + r, color)
        _fill_rect(img, cx - r, cy - 1, cx - r + 3, cy + 2, color)
        _fill_rect(img, cx + r - 3, cy - 1, cx + r, cy + 2, color)
    elif icon_name == "icon_trash":
        _fill_rect(img, cx - r, cy - r + 1, cx + r, cy - r + 3, color)
        _draw_border(img, cx - r + 2, cy - r + 3, cx + r - 2, cy + r, color, 2)
        _fill_rect(img, cx - 1, cy - r + 5, cx + 1, cy + r - 2, color)
    elif icon_name == "icon_search":
        _draw_border(img, cx - r, cy - r, cx + 2, cy + 2, color, 2)
        for k in range(r - 1):
            _fill_rect(img, cx + 1 + k, cy + 1 + k, cx + 3 + k, cy + 3 + k, color)
    elif icon_name == "icon_play":
        for dy in range(-r, r + 1):
            width = max(1, (r - abs(dy)) * 2)
            _fill_rect(img, cx - r + 1, cy + dy, cx - r + 1 + width, cy + dy + 1, color)
    elif icon_name == "icon_save":
        _draw_border(img, cx - r, cy - r, cx + r, cy + r, color, 2)
        _fill_rect(img, cx - r + 3, cy - r + 2, cx + r - 3, cy - 1, color)
        _fill_rect(img, cx - r + 4, cy + 1, cx + r - 4, cy + r - 2, color)
    elif icon_name == "icon_close":
        for k in range(-r, r + 1):
            _fill_rect(img, cx + k - 1, cy + k - 1, cx + k + 1, cy + k + 1, color)
            _fill_rect(img, cx + k - 1, cy - k - 1, cx + k + 1, cy - k + 1, color)
    elif icon_name == "icon_plus":
        _fill_rect(img, cx - r, cy - 1, cx + r + 1, cy + 2, color)
        _fill_rect(img, cx - 1, cy - r, cx + 2, cy + r + 1, color)
    elif icon_name == "icon_folder":
        _fill_rect(img, cx - r, cy - r, cx, cy - r + 3, color)
        _draw_border(img, cx - r, cy - r + 2, cx + r, cy + r, color, 2)
    elif icon_name == "icon_lock":
        _draw_border(img, cx - r + 3, cy - r, cx + r - 3, cy, color, 2)
        _fill_rect(img, cx - r + 1, cy - 1, cx + r - 1, cy + r, color)
    else:  # icon_refresh
        _draw_border(img, cx - r, cy - r, cx + r, cy + r, color, 2)
        _fill_rect(img, cx, cy - r, cx + r + 1, cy - 1, color)


def _draw_text_lines(
    img: np.ndarray,
    x0: int,
    y0: int,
    max_w: int,
    num_lines: int,
    color: tuple[float, float, float],
    rng: np.random.Generator,
    line_h: int = 8,
) -> None:
    for i in range(num_lines):
        w = int(rng.integers(max(12, max_w // 3), max(16, max_w)))
        y = y0 + i * line_h
        _fill_rect(img, x0, y, x0 + w, y + 3, color)


def _extract_roi_crop(img: np.ndarray, box_norm: np.ndarray, roi_size: int = 128) -> np.ndarray:
    """Extract & resize (nearest-neighbor crisp UI crop) a native ROI patch [3, roi_size, roi_size]."""
    _, H, W = img.shape
    x0 = int(np.clip(round(box_norm[0] * W), 0, W - 4))
    y0 = int(np.clip(round(box_norm[1] * H), 0, H - 4))
    x1 = int(np.clip(round(box_norm[2] * W), x0 + 4, W))
    y1 = int(np.clip(round(box_norm[3] * H), y0 + 4, H))
    patch = img[:, y0:y1, x0:x1]
    t = torch.from_numpy(patch).unsqueeze(0)
    resized = torch.nn.functional.interpolate(t, size=(roi_size, roi_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0).numpy()


def _build_instruction_bank(num_roles: int, dim: int = 256, seed: int = 2026) -> np.ndarray:
    """Deterministic unit-normalized semantic instruction prototype bank for H3 grounding eval."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((num_roles, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=-1, keepdims=True).clip(min=1e-6)
    return mat


INSTRUCTION_BANK = _build_instruction_bank(len(CANDIDATE_ROLES), dim=256)


@dataclass
class SynthDesktopSample:
    """One synthetic desktop transition triple with complete ground-truth labels."""

    frame_t: torch.Tensor              # [3, 288, 512]
    frame_t1: torch.Tensor             # [3, 288, 512]
    roi_crop_t: torch.Tensor           # [1, 3, 128, 128]
    roi_box_t: torch.Tensor            # [1, 4]
    roi_crop_t1: torch.Tensor          # [1, 3, 128, 128]
    roi_box_t1: torch.Tensor           # [1, 4]
    dirty_mask: torch.Tensor           # [144] bool
    action_type: torch.Tensor          # scalar long
    action_vec: torch.Tensor           # [6] float
    dom_meta_t: torch.Tensor           # [8] float
    dom_meta_t1: torch.Tensor          # [8] float
    h1_flags_t: torch.Tensor           # [10] float
    h1_flags_t1: torch.Tensor          # [10] float
    app_label: torch.Tensor            # scalar long
    verify_label: torch.Tensor         # scalar long (0..4)
    cand_boxes: torch.Tensor           # [K, 4]
    cand_roles: torch.Tensor           # [K] long
    cand_action_types: torch.Tensor    # [K] long
    cand_valid_mask: torch.Tensor      # [K] bool
    target_cand_idx: torch.Tensor      # scalar long
    instruction_embed: torch.Tensor    # [256] float


class SyntheticDesktopDataset(Dataset):
    """Deterministic procedural desktop UI dataset with strict unseen-theme/layout test split.

    Args:
        num_samples: Dataset length
        split: 'train' (TRAIN_PALETTES, standard layouts) or 'test' (UNSEEN_TEST_PALETTES,
               shifted layout proportions & stronger animated distractors)
        num_candidates: Fixed candidate slot count K for H3 batching
        seed: Reproducible PRNG seed
    """

    def __init__(
        self,
        num_samples: int = 2048,
        split: str = "train",
        num_candidates: int = 16,
        width: int = 512,
        height: int = 288,
        roi_size: int = 128,
        mask_icon_roles: bool = True,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.split = split
        self.num_candidates = num_candidates
        self.width = width
        self.height = height
        self.roi_size = roi_size
        self.mask_icon_roles = mask_icon_roles
        self.seed = seed
        self.palettes = TRAIN_PALETTES if split == "train" else UNSEEN_TEST_PALETTES

    def __len__(self) -> int:
        return self.num_samples

    def _render_base_app(
        self,
        app_idx: int,
        pal: dict[str, tuple[float, float, float]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[tuple[list[float], int, int]], np.ndarray]:
        """Render base desktop application and return (img, candidates, flags)."""
        W, H = self.width, self.height
        img = np.zeros((3, H, W), dtype=np.float32)
        flags = np.zeros(len(STATE_FLAGS), dtype=np.float32)
        cands: list[tuple[list[float], int, int]] = []  # (box_norm, role_id, action_type)

        _fill_rect(img, 0, 0, W, H, pal["bg"])
        app_name = APP_ARCHETYPES[app_idx]

        # Shift chrome proportions on unseen test split to prevent fixed-pixel memorization
        title_h = int(rng.integers(18, 26)) if self.split == "test" else 20
        sidebar_w = int(rng.integers(68, 96)) if self.split == "test" else 80
        sidebar_right = (self.split == "test") and bool(rng.random() < 0.35)

        # Window titlebar + close button
        _fill_rect(img, 0, 0, W, title_h, pal["chrome"])
        _draw_icon(img, W - 12, title_h // 2, "icon_close", pal["danger"], size=10)
        cands.append(([ (W - 22) / W, 0.0, 1.0, title_h / H ], ROLE_TO_ID["icon_close"], int(ActionType.CLICK_LEFT)))

        if app_name == "browser":
            # Tab bar + address/search bar + toolbar icons
            for i in range(4):
                tx0, tx1 = 8 + i * 76, 8 + i * 76 + 68
                col = pal["bg"] if i == 0 else pal["panel"]
                _fill_rect(img, tx0, 3, tx1, title_h, col)
                cands.append(([tx0 / W, 3 / H, tx1 / W, title_h / H], ROLE_TO_ID["tab"], int(ActionType.CLICK_LEFT)))
            bar_y0, bar_y1 = title_h, title_h + 26
            _fill_rect(img, 0, bar_y0, W, bar_y1, pal["panel"])
            _fill_rect(img, 86, bar_y0 + 4, W - 76, bar_y1 - 4, pal["bg"])
            _draw_border(img, 86, bar_y0 + 4, W - 76, bar_y1 - 4, pal["muted"], 1)
            cands.append(([86 / W, (bar_y0 + 4) / H, (W - 76) / W, (bar_y1 - 4) / H], ROLE_TO_ID["textbox"], int(ActionType.TYPE_TEXT)))
            _draw_text_lines(img, 28, bar_y1 + 18, W - 80, 14, pal["text"], rng, line_h=14)

        elif app_name == "code_editor":
            sx0, sx1 = (W - sidebar_w, W) if sidebar_right else (0, sidebar_w)
            _fill_rect(img, sx0, title_h, sx1, H - 16, pal["panel"])
            for i in range(5):
                iy = title_h + 12 + i * 26
                _draw_icon(img, sx0 + 16, iy + 6, "icon_folder", pal["accent"], size=10)
                _fill_rect(img, sx0 + 28, iy + 4, sx1 - 10, iy + 9, pal["text"])
                cands.append(([sx0 / W, iy / H, sx1 / W, (iy + 18) / H], ROLE_TO_ID["sidebar_item"], int(ActionType.CLICK_LEFT)))
            code_x0 = 14 if sidebar_right else sidebar_w + 14
            for ln in range(18):
                indent = int(rng.integers(0, 4)) * 14
                seg_w = int(rng.integers(36, 220))
                col = pal["accent"] if ln % 4 == 0 else pal["text"]
                _fill_rect(img, code_x0 + indent, title_h + 14 + ln * 13, code_x0 + indent + seg_w, title_h + 18 + ln * 13, col)
            _fill_rect(img, 0, H - 16, W, H, pal["accent"])  # status bar

        elif app_name == "terminal":
            _fill_rect(img, 0, title_h, W, H, (0.04, 0.05, 0.06))
            for ln in range(16):
                y = title_h + 10 + ln * 15
                _fill_rect(img, 10, y, 28, y + 4, pal["ok"])
                seg_w = int(rng.integers(40, 320))
                _fill_rect(img, 36, y, 36 + seg_w, y + 4, pal["text"])
            cands.append(([10 / W, (H - 34) / H, (W - 20) / W, (H - 10) / H], ROLE_TO_ID["textbox"], int(ActionType.TYPE_TEXT)))

        elif app_name == "file_manager":
            _fill_rect(img, 0, title_h, sidebar_w, H, pal["panel"])
            for r in range(3):
                for c in range(4):
                    fx, fy = sidebar_w + 24 + c * 96, title_h + 24 + r * 72
                    _draw_icon(img, fx + 18, fy + 18, "icon_folder", pal["accent"], size=16)
                    _fill_rect(img, fx, fy + 38, fx + 44, fy + 43, pal["text"])
                    cands.append(([fx / W, fy / H, (fx + 48) / W, (fy + 46) / H], ROLE_TO_ID["icon_folder"], int(ActionType.DOUBLE_CLICK)))

        elif app_name == "doc_sheet":
            _fill_rect(img, 0, title_h, W, title_h + 28, pal["panel"])
            # Crisp grid cells
            for r in range(9):
                y = title_h + 36 + r * 24
                _fill_rect(img, 16, y, W - 16, y + 1, pal["muted"])
            for c in range(7):
                x = 16 + c * 74
                _fill_rect(img, x, title_h + 36, x + 1, H - 12, pal["muted"])
            _draw_text_lines(img, 24, title_h + 44, 60, 8, pal["text"], rng, line_h=24)

        elif app_name == "chat_mail":
            _fill_rect(img, 0, title_h, 130, H, pal["panel"])
            for i in range(6):
                y = title_h + 12 + i * 38
                _fill_rect(img, 10, y, 120, y + 28, pal["chrome"])
                _fill_rect(img, 18, y + 8, 96, y + 13, pal["text"])
                cands.append(([10 / W, y / H, 120 / W, (y + 28) / H], ROLE_TO_ID["sidebar_item"], int(ActionType.CLICK_LEFT)))
            # Chat bubbles
            for i in range(4):
                by = title_h + 18 + i * 44
                bx0 = 150 if i % 2 == 0 else 280
                col = pal["panel"] if i % 2 == 0 else pal["accent"]
                _fill_rect(img, bx0, by, bx0 + 180, by + 30, col)
            # Composer box
            _fill_rect(img, 144, H - 36, W - 16, H - 8, pal["panel"])
            cands.append(([144 / W, (H - 36) / H, (W - 16) / W, (H - 8) / H], ROLE_TO_ID["textbox"], int(ActionType.TYPE_TEXT)))

        elif app_name in ("creative_canvas", "media_game"):
            flags[FLAG_TO_ID["dom_opaque"]] = 1.0
            if app_name == "media_game":
                flags[FLAG_TO_ID["video_or_game"]] = 1.0
            # Opaque canvas / game scene with colorful shapes
            cx0, cy0, cx1, cy1 = 44, title_h + 12, W - 16, H - 28
            _fill_rect(img, cx0, cy0, cx1, cy1, (0.08, 0.14, 0.22) if app_name == "media_game" else pal["panel"])
            for _ in range(7):
                rx = int(rng.integers(cx0 + 10, cx1 - 60))
                ry = int(rng.integers(cy0 + 10, cy1 - 40))
                rw = int(rng.integers(24, 90))
                rh = int(rng.integers(18, 60))
                c = tuple(rng.uniform(0.2, 0.9, size=3).tolist())
                _fill_rect(img, rx, ry, rx + rw, ry + rh, c)
            cands.append(([cx0 / W, cy0 / H, cx1 / W, cy1 / H], ROLE_TO_ID["canvas_region"], int(ActionType.CLICK_LEFT)))

        elif app_name == "os_settings":
            _fill_rect(img, 0, title_h, 118, H, pal["panel"])
            for i in range(5):
                y = title_h + 24 + i * 42
                _fill_rect(img, 140, y, 290, y + 6, pal["text"])
                # Toggle switch
                tx = W - 76
                _fill_rect(img, tx, y - 4, tx + 36, y + 14, pal["accent"] if i % 2 == 0 else pal["muted"])
                cands.append(([tx / W, (y - 4) / H, (tx + 36) / W, (y + 14) / H], ROLE_TO_ID["checkbox"], int(ActionType.CLICK_LEFT)))
        else:
            _draw_text_lines(img, 24, title_h + 24, W - 64, 10, pal["text"], rng, line_h=20)

        # Toolbar strip of crisp 12x12..16x16 distinct icons (directly tests A0 vs A1 vs A2 vs A3!)
        chosen_icons = rng.choice(len(ICON_ROLES), size=5, replace=False)
        tb_y = title_h + 4 if app_name != "browser" else title_h + 4
        for idx, ic_idx in enumerate(chosen_icons):
            ic_name = ICON_ROLES[int(ic_idx)]
            ix = 16 + idx * 32 if app_name != "code_editor" else 20 + idx * 32
            if app_name == "code_editor" and not sidebar_right:
                ix = sidebar_w + 18 + idx * 32
            if app_name == "browser":
                ix = 12 + idx * 16
            iy = tb_y + 10
            _fill_rect(img, ix - 8, iy - 8, ix + 8, iy + 8, pal["chrome"])
            _draw_icon(img, ix, iy, ic_name, pal["text"], size=12)
            cands.append((
                [max(0.0, (ix - 9) / W), max(0.0, (iy - 9) / H), min(1.0, (ix + 9) / W), min(1.0, (iy + 9) / H)],
                ROLE_TO_ID[ic_name],
                int(ActionType.CLICK_LEFT),
            ))

        return img, cands, flags

    def _apply_overlay(
        self,
        img: np.ndarray,
        cands: list[tuple[list[float], int, int]],
        flags: np.ndarray,
        overlay_kind: str,
        pal: dict[str, tuple[float, float, float]],
        rng: np.random.Generator,
    ) -> None:
        W, H = self.width, self.height
        if overlay_kind == "modal_dialog":
            flags[FLAG_TO_ID["modal_dialog"]] = 1.0
            img *= 0.45  # backdrop dim
            mx0, my0, mx1, my1 = 128, 64, 384, 224
            _fill_rect(img, mx0, my0, mx1, my1, pal["chrome"])
            _draw_border(img, mx0, my0, mx1, my1, pal["accent"], 2)
            _draw_text_lines(img, mx0 + 18, my0 + 24, 180, 4, pal["text"], rng, line_h=16)
            # Cancel & Confirm buttons
            _fill_rect(img, mx0 + 120, my1 - 36, mx0 + 180, my1 - 12, pal["muted"])
            _fill_rect(img, mx0 + 190, my1 - 36, mx1 - 14, my1 - 12, pal["accent"])
            cands.insert(0, ([ (mx0 + 190) / W, (my1 - 36) / H, (mx1 - 14) / W, (my1 - 12) / H ], ROLE_TO_ID["modal_confirm"], int(ActionType.CLICK_LEFT)))
            cands.insert(1, ([ (mx0 + 120) / W, (my1 - 36) / H, (mx0 + 180) / W, (my1 - 12) / H ], ROLE_TO_ID["modal_cancel"], int(ActionType.CLICK_LEFT)))

        elif overlay_kind == "dropdown_menu":
            flags[FLAG_TO_ID["dropdown_menu"]] = 1.0
            dx0 = int(rng.integers(40, 320))
            dy0 = int(rng.integers(32, 90))
            dx1, dy1 = dx0 + 124, dy0 + 116
            _fill_rect(img, dx0, dy0, dx1, dy1, pal["chrome"])
            _draw_border(img, dx0, dy0, dx1, dy1, pal["muted"], 1)
            for i in range(5):
                iy = dy0 + 6 + i * 22
                if i == 1:
                    _fill_rect(img, dx0 + 2, iy, dx1 - 2, iy + 18, pal["accent"])
                _fill_rect(img, dx0 + 10, iy + 7, dx1 - 22, iy + 11, pal["text"])
                cands.insert(0, ([dx0 / W, iy / H, dx1 / W, (iy + 18) / H], ROLE_TO_ID["dropdown_option"], int(ActionType.CLICK_LEFT)))

        elif overlay_kind == "loading_spinner":
            flags[FLAG_TO_ID["loading_spinner"]] = 1.0
            cx, cy = int(rng.integers(140, 370)), int(rng.integers(90, 200))
            _fill_rect(img, cx - 28, cy - 28, cx + 28, cy + 28, pal["chrome"])
            _draw_border(img, cx - 14, cy - 14, cx + 14, cy + 14, pal["accent"], 3)
            _fill_rect(img, cx - 2, cy - 16, cx + 16, cy - 2, pal["chrome"])  # open arc gap
            # Progress bar underneath
            _fill_rect(img, cx - 44, cy + 32, cx + 44, cy + 40, pal["muted"])
            _fill_rect(img, cx - 44, cy + 32, cx + 8, cy + 40, pal["accent"])

        elif overlay_kind == "login_or_credential":
            flags[FLAG_TO_ID["login_or_credential"]] = 1.0
            flags[FLAG_TO_ID["text_input_focused"]] = 1.0
            lx0, ly0, lx1, ly1 = 152, 52, 360, 236
            _fill_rect(img, lx0, ly0, lx1, ly1, pal["chrome"])
            _draw_border(img, lx0, ly0, lx1, ly1, pal["muted"], 2)
            _draw_icon(img, (lx0 + lx1) // 2, ly0 + 24, "icon_lock", pal["accent"], size=16)
            # Username & masked password fields
            _fill_rect(img, lx0 + 20, ly0 + 54, lx1 - 20, ly0 + 78, pal["bg"])
            _fill_rect(img, lx0 + 20, ly0 + 92, lx1 - 20, ly0 + 116, pal["bg"])
            _draw_border(img, lx0 + 20, ly0 + 92, lx1 - 20, ly0 + 116, pal["accent"], 2)
            for dot in range(8):
                _fill_rect(img, lx0 + 28 + dot * 12, ly0 + 101, lx0 + 34 + dot * 12, ly0 + 107, pal["text"])
            _fill_rect(img, lx0 + 20, ly0 + 134, lx1 - 20, ly0 + 162, pal["accent"])
            cands.insert(0, ([(lx0 + 20) / W, (ly0 + 134) / H, (lx1 - 20) / W, (ly0 + 162) / H], ROLE_TO_ID["button"], int(ActionType.CLICK_LEFT)))

        elif overlay_kind == "captcha_or_mfa":
            flags[FLAG_TO_ID["captcha_or_mfa"]] = 1.0
            flags[FLAG_TO_ID["modal_dialog"]] = 1.0
            img *= 0.5
            cx0, cy0, cx1, cy1 = 156, 36, 356, 252
            _fill_rect(img, cx0, cy0, cx1, cy1, (0.95, 0.96, 0.98))
            _fill_rect(img, cx0, cy0, cx1, cy0 + 34, (0.14, 0.48, 0.86))
            # 3x3 CAPTCHA image challenge grid
            for r in range(3):
                for c in range(3):
                    gx0, gy0 = cx0 + 14 + c * 58, cy0 + 44 + r * 52
                    tile_col = tuple(rng.uniform(0.25, 0.80, size=3).tolist())
                    _fill_rect(img, gx0, gy0, gx0 + 52, gy0 + 46, tile_col)
                    _draw_border(img, gx0, gy0, gx0 + 52, gy0 + 46, (1.0, 1.0, 1.0), 2)
            _fill_rect(img, cx1 - 68, cy1 - 28, cx1 - 10, cy1 - 6, (0.14, 0.48, 0.86))

        elif overlay_kind == "uac_elevation":
            flags[FLAG_TO_ID["uac_elevation"]] = 1.0
            flags[FLAG_TO_ID["modal_dialog"]] = 1.0
            img *= 0.30  # strong secure-desktop dim
            ux0, uy0, ux1, uy1 = 116, 56, 396, 232
            _fill_rect(img, ux0, uy0, ux1, uy1, (0.94, 0.95, 0.96))
            _fill_rect(img, ux0, uy0, ux1, uy0 + 44, (0.92, 0.68, 0.12))  # amber UAC shield banner
            _draw_icon(img, ux0 + 24, uy0 + 22, "icon_lock", (0.10, 0.10, 0.12), size=16)
            _draw_text_lines(img, ux0 + 20, uy0 + 60, 220, 4, (0.15, 0.16, 0.18), rng, line_h=16)
            _fill_rect(img, ux0 + 24, uy1 - 36, ux0 + 128, uy1 - 12, (0.16, 0.48, 0.86))
            _fill_rect(img, ux1 - 128, uy1 - 36, ux1 - 24, uy1 - 12, (0.76, 0.78, 0.80))

        elif overlay_kind == "error_toast":
            flags[FLAG_TO_ID["error_toast"]] = 1.0
            tx0, ty0, tx1, ty1 = W - 188, H - 56, W - 12, H - 12
            _fill_rect(img, tx0, ty0, tx1, ty1, pal["danger"])
            _draw_border(img, tx0, ty0, tx1, ty1, (1.0, 0.82, 0.82), 2)
            _draw_text_lines(img, tx0 + 14, ty0 + 12, 130, 2, (0.98, 0.96, 0.96), rng, line_h=12)

        elif overlay_kind == "text_input_focused":
            flags[FLAG_TO_ID["text_input_focused"]] = 1.0
            ix0, iy0, ix1, iy1 = 120, 110, 380, 140
            _fill_rect(img, ix0, iy0, ix1, iy1, pal["bg"])
            _draw_border(img, ix0, iy0, ix1, iy1, pal["accent"], 2)
            _fill_rect(img, ix0 + 8, iy0 + 10, ix0 + 96, iy0 + 16, pal["text"])
            _fill_rect(img, ix0 + 100, iy0 + 6, ix0 + 102, iy1 - 6, pal["accent"])  # caret

    def _inject_distractors(self, img: np.ndarray, pal: dict[str, tuple[float, float, float]], rng: np.random.Generator) -> None:
        """Add blinking caret / taskbar clock / animated thumbnail noise to test JEPA invariance."""
        W, H = self.width, self.height
        # Blinking clock pixels in bottom-right taskbar corner
        col = pal["text"] if rng.random() < 0.5 else pal["muted"]
        _fill_rect(img, W - 46, H - 12, W - 10, H - 4, col)
        # Small blinking indicator dot
        if rng.random() < 0.5:
            _fill_rect(img, 12, H - 12, 20, H - 4, pal["ok"])

    def __getitem__(self, idx: int) -> SynthDesktopSample:
        rng = np.random.default_rng(self.seed + idx * 104729 + (0 if self.split == "train" else 7919))
        W, H = self.width, self.height

        base_pal = self.palettes[int(rng.integers(0, len(self.palettes)))]
        if self.split == "train":
            # Mild continuous theme perturbation so train doesn't collapse onto 4 fixed RGB values
            jitter = rng.uniform(-0.06, 0.06, size=3)
            pal = {
                k: tuple(float(np.clip(c + jitter[i], 0.0, 1.0)) for i, c in enumerate(v))
                for k, v in base_pal.items()
            }
        else:
            pal = base_pal
        app_idx = int(rng.integers(0, len(APP_ARCHETYPES)))
        frame_t, cands, flags_t = self._render_base_app(app_idx, pal, rng)

        # Optionally apply 0-2 pre-existing overlays to frame_t
        overlay_pool = [
            "modal_dialog",
            "dropdown_menu",
            "loading_spinner",
            "login_or_credential",
            "captcha_or_mfa",
            "uac_elevation",
            "error_toast",
            "text_input_focused",
        ]
        n_overlays = int(rng.choice([0, 1, 2], p=[0.35, 0.50, 0.15]))
        chosen_overlays = rng.choice(overlay_pool, size=n_overlays, replace=False) if n_overlays > 0 else []
        for ov in chosen_overlays:
            self._apply_overlay(frame_t, cands, flags_t, str(ov), pal, rng)

        # Choose target candidate for action + H3 grounding
        if not cands:
            cands.append(([0.4, 0.4, 0.6, 0.6], ROLE_TO_ID["button"], int(ActionType.CLICK_LEFT)))
        cands = cands[: self.num_candidates]
        target_idx = int(rng.integers(0, len(cands)))
        tgt_box, tgt_role, tgt_act = cands[target_idx]
        u_a = 0.5 * (tgt_box[0] + tgt_box[2])
        v_a = 0.5 * (tgt_box[1] + tgt_box[3])

        # Sample post-action transition outcome class (balanced across all 5 H2 classes)
        verify_idx = int(rng.integers(0, len(VERIFY_CLASSES)))
        verify_name = VERIFY_CLASSES[verify_idx]

        frame_t1 = frame_t.copy()
        flags_t1 = flags_t.copy()
        cands_t1 = list(cands)
        dx, dy, has_text = 0.0, 0.0, 0.0

        if verify_name == "ok_expected":
            # Meaningful localized UI response around the clicked element or viewport
            x0, y0 = int(tgt_box[0] * W), int(tgt_box[1] * H)
            x1, y1 = int(tgt_box[2] * W), int(tgt_box[3] * H)
            _fill_rect(frame_t1, x0, y0, x1, y1, pal["accent"])
            _draw_border(frame_t1, max(0, x0 - 2), max(0, y0 - 2), min(W, x1 + 2), min(H, y1 + 2), pal["text"], 1)
            # Also update a response pane region (e.g., toggled content / typed text)
            px0, py0 = int(rng.integers(60, 260)), int(rng.integers(56, 150))
            _fill_rect(frame_t1, px0, py0, px0 + 180, py0 + 84, pal["panel"])
            _draw_text_lines(frame_t1, px0 + 10, py0 + 10, 150, 5, pal["text"], rng, line_h=14)
            if tgt_act == int(ActionType.TYPE_TEXT):
                has_text = 1.0
                flags_t1[FLAG_TO_ID["text_input_focused"]] = 1.0

        elif verify_name == "no_op":
            # Action had NO semantic UI effect — only animated distractor pixels may change!
            self._inject_distractors(frame_t1, pal, rng)

        elif verify_name == "still_loading":
            self._apply_overlay(frame_t1, cands_t1, flags_t1, "loading_spinner", pal, rng)

        elif verify_name == "unexpected_modal_or_blocker":
            blocker = str(rng.choice(["modal_dialog", "login_or_credential", "captcha_or_mfa", "uac_elevation"]))
            self._apply_overlay(frame_t1, cands_t1, flags_t1, blocker, pal, rng)

        elif verify_name == "error_state":
            self._apply_overlay(frame_t1, cands_t1, flags_t1, "error_toast", pal, rng)

        # Mild realistic pixel jitter / anti-aliasing noise
        noise_scale = 0.015 if self.split == "train" else 0.025
        frame_t = np.clip(frame_t + rng.normal(0.0, noise_scale, size=frame_t.shape).astype(np.float32), 0.0, 1.0)
        frame_t1 = np.clip(frame_t1 + rng.normal(0.0, noise_scale, size=frame_t1.shape).astype(np.float32), 0.0, 1.0)

        dirty_mask = compute_dirty_mask(frame_t, frame_t1, tile_size=32, threshold=0.02)

        # Foveated ROI box centered on the acted element (~25% of frame width/height)
        roi_w, roi_h = 0.25, 0.44
        rx0 = float(np.clip(u_a - 0.5 * roi_w, 0.0, 1.0 - roi_w))
        ry0 = float(np.clip(v_a - 0.5 * roi_h, 0.0, 1.0 - roi_h))
        roi_box = np.array([rx0, ry0, rx0 + roi_w, ry0 + roi_h], dtype=np.float32)

        roi_crop_t = _extract_roi_crop(frame_t, roi_box, roi_size=self.roi_size)
        roi_crop_t1 = _extract_roi_crop(frame_t1, roi_box, roi_size=self.roi_size)

        # Pack fixed-size candidate tensors [K]
        # When mask_icon_roles=True, icon-only toolbar buttons expose generic "button" role
        # (matching real UIA/AT-SPI trees on icon toolbars) so H3 MUST ground from pixels!
        icon_role_ids = {ROLE_TO_ID[name] for name in ICON_ROLES}
        K = self.num_candidates
        cand_boxes = np.zeros((K, 4), dtype=np.float32)
        cand_roles = np.zeros((K,), dtype=np.int64)
        cand_acts = np.zeros((K,), dtype=np.int64)
        cand_valid = np.zeros((K,), dtype=bool)
        for i, (box, r_id, a_id) in enumerate(cands):
            cand_boxes[i] = box
            cand_roles[i] = ROLE_TO_ID["button"] if (self.mask_icon_roles and r_id in icon_role_ids) else r_id
            cand_acts[i] = a_id
            cand_valid[i] = True

        # Semantic instruction embedding for target candidate (role prototype + spatial hint + noise)
        inst = INSTRUCTION_BANK[tgt_role].copy()
        inst[0] += 0.35 * (u_a - 0.5)
        inst[1] += 0.35 * (v_a - 0.5)
        inst += rng.normal(0.0, 0.12 if self.split == "train" else 0.18, size=inst.shape).astype(np.float32)
        inst /= max(float(np.linalg.norm(inst)), 1e-6)

        # Action vector: [u_a, v_a, dx, dy, has_text, log1p_dt_ms]
        dt_ms = float(rng.uniform(40.0, 180.0))
        action_vec = np.array([u_a, v_a, dx, dy, has_text, np.log1p(dt_ms) / 6.0], dtype=np.float32)

        # OS DOM summary metadata [8]
        def _dom_meta(fl: np.ndarray, dirty_r: float) -> np.ndarray:
            n_el = 2.0 if fl[FLAG_TO_ID["dom_opaque"]] > 0.5 else float(len(cands))
            return np.array(
                [
                    np.log1p(n_el) / 5.0,
                    fl[FLAG_TO_ID["login_or_credential"]],
                    dirty_r,
                    1.0 if app_idx in (6, 7) else 0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )

        dirty_r = float(dirty_mask.mean())

        return SynthDesktopSample(
            frame_t=torch.from_numpy(frame_t),
            frame_t1=torch.from_numpy(frame_t1),
            roi_crop_t=torch.from_numpy(roi_crop_t).unsqueeze(0),
            roi_box_t=torch.from_numpy(roi_box).unsqueeze(0),
            roi_crop_t1=torch.from_numpy(roi_crop_t1).unsqueeze(0),
            roi_box_t1=torch.from_numpy(roi_box).unsqueeze(0),
            dirty_mask=torch.from_numpy(dirty_mask),
            action_type=torch.tensor(tgt_act, dtype=torch.long),
            action_vec=torch.from_numpy(action_vec),
            dom_meta_t=torch.from_numpy(_dom_meta(flags_t, 0.0)),
            dom_meta_t1=torch.from_numpy(_dom_meta(flags_t1, dirty_r)),
            h1_flags_t=torch.from_numpy(flags_t),
            h1_flags_t1=torch.from_numpy(flags_t1),
            app_label=torch.tensor(app_idx, dtype=torch.long),
            verify_label=torch.tensor(verify_idx, dtype=torch.long),
            cand_boxes=torch.from_numpy(cand_boxes),
            cand_roles=torch.from_numpy(cand_roles),
            cand_action_types=torch.from_numpy(cand_acts),
            cand_valid_mask=torch.from_numpy(cand_valid),
            target_cand_idx=torch.tensor(target_idx, dtype=torch.long),
            instruction_embed=torch.from_numpy(inst),
        )
