"""Render crisp 220-DPI PNG figures for the Hugging Face SIAN article from ablation_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "hf_article" / "assets"

# Clean modern palette readable on both light and dark Hugging Face themes
BG = "#ffffff"
PANEL = "#f8fafc"
BORDER = "#cbd5e1"
TEXT = "#0f172a"
MUTED = "#475569"

C_A0 = "#0d9488"      # teal
C_A0D = "#d97706"     # amber
C_A1 = "#2563eb"      # royal blue
C_A2 = "#7c3aed"      # violet
C_VIT5 = "#ea580c"    # orange
C_VIT12 = "#dc2626"   # red
C_COLLAPSE = "#64748b"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = TEXT,
    lw: float = 1.4,
    title_size: float = 9.5,
    sub_size: float = 7.8,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_size,
        color=MUTED,
        zorder=4,
    )


def _arrow(ax: plt.Axes, p1: tuple[float, float], p2: tuple[float, float], color: str = "#475569", style: str = "-", lw: float = 1.5) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linestyle=style,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(arr)


def render_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=220)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "SIAN — Two-Stage Exact Dirty-Tile Architecture & Zero-Decode GUI Heads",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        0.5,
        0.912,
        "Bit-exact Stage-A clean-tile cache (147 KB in L2) + compact 212-token global SIAN stack (zero stale-KV drift)",
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    # Outer stage containers
    containers = [
        (0.015, 0.08, 0.20, 0.77, "Inputs (eh-os Ring)", "#f8fafc", "#94a3b8"),
        (0.245, 0.08, 0.24, 0.77, "Stage A: Exact Tile Cache (~0.34M)", "#f0fdfa", "#0d9488"),
        (0.515, 0.08, 0.22, 0.77, "Stage B: SIAN Stack (212 tok)", "#eff6ff", "#2563eb"),
        (0.765, 0.08, 0.22, 0.77, "Zero-Decode Heads (0 tok)", "#f5f3ff", "#7c3aed"),
    ]
    for x, y, w, h, label, fc, ec in containers:
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=fc, edgecolor=ec, linewidth=1.3, linestyle="--", zorder=1
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.032, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec, zorder=2)

    # Column 1: Inputs
    _box(ax, 0.03, 0.61, 0.17, 0.17, "Global Frame", "512 x 288 RGB\n16 x 9 = 144 tiles (32x32)", "#ffffff", "#64748b")
    _box(ax, 0.03, 0.39, 0.17, 0.16, "Dirty-Tile Bitmask", "[u64; 3] = 144 bits\n(~10% dirty on desktop)", "#fef3c7", "#d97706")
    _box(ax, 0.03, 0.14, 0.17, 0.18, "Foveated ROI Crop", "128 x 128 native px\naround cursor / focus", "#ffffff", "#64748b")

    # Column 2: Stage A
    _box(ax, 0.26, 0.59, 0.21, 0.19, "Shared Conv Stem", "~92K params, stride 16\nTile-isolated DW/PW + RMSNorm2d", "#ffffff", "#0d9488")
    _box(ax, 0.26, 0.36, 0.21, 0.17, "L2 Clean-Tile Cache", "Quadrant Merge (768->256)\n[144 x 256] = 147 KB (Bit-Exact)", "#ccfbf1", "#0f766e")
    _box(ax, 0.26, 0.14, 0.21, 0.16, "ROI Patch Projector", "8 x 8 = 64 native tokens\nShared (u,v,log w,log h) RoPE", "#ffffff", "#0d9488")

    # Column 3: Stage B
    _box(ax, 0.53, 0.64, 0.19, 0.14, "4 Register Tokens", "[STATE, DYN, LAYOUT, SCRATCH]\nIdentity RoPE (no sinks)", "#dbeafe", "#1d4ed8")
    _box(ax, 0.53, 0.45, 0.19, 0.14, "Layers 1..4  (L4 Exit)", "QK-Norm GQA + 2D Axial RoPE\n5.7 ms CPU (4T watchdog)", "#ffffff", "#2563eb")
    _box(ax, 0.53, 0.28, 0.19, 0.13, "Layers 5..8  (L8 Exit)", "A0 Pure / A1 Gated / A2 Monarch\n22.3 ms CPU (4T balanced)", "#ffffff", "#2563eb")
    _box(ax, 0.53, 0.11, 0.19, 0.13, "Layers 9..12 (L12 Exit)", "Full depth + ROI fusion\n29-34 ms CPU (4T full)", "#ffffff", "#2563eb")

    # Column 4: Heads
    _box(ax, 0.78, 0.63, 0.19, 0.15, "H1: State & Blockers", "10 flags + 10 app archetypes\nCAPTCHA / Login / UAC (<0.2ms)", "#ffffff", "#7c3aed")
    _box(ax, 0.78, 0.45, 0.19, 0.14, "H2: Action Verifier", "P_dyn(Z_t, a_t) during settle\nok / no_op / loading / modal", "#ffffff", "#7c3aed")
    _box(ax, 0.78, 0.27, 0.19, 0.14, "H3: Candidate Scorer", "GUI-JEPA batched argmax\n<=64 #N/ROI boxes (<1ms)", "#ffffff", "#7c3aed")
    _box(ax, 0.78, 0.11, 0.19, 0.12, "H4: Needle SAN Tags", "[VIS app=... flags=...]\n<15 text tokens to Tier 1", "#ede9fe", "#6d28d9")

    # Arrows
    _arrow(ax, (0.20, 0.69), (0.26, 0.69), "#0d9488")
    _arrow(ax, (0.20, 0.47), (0.26, 0.63), "#d97706", style="--")
    _arrow(ax, (0.365, 0.59), (0.365, 0.53), "#0d9488")
    _arrow(ax, (0.20, 0.22), (0.26, 0.22), "#0d9488")
    _arrow(ax, (0.47, 0.44), (0.53, 0.52), "#2563eb")
    _arrow(ax, (0.47, 0.22), (0.53, 0.49), "#2563eb")
    _arrow(ax, (0.625, 0.64), (0.625, 0.59), "#2563eb")
    _arrow(ax, (0.625, 0.45), (0.625, 0.41), "#2563eb")
    _arrow(ax, (0.625, 0.28), (0.625, 0.24), "#2563eb")

    # Exit arrows to heads
    _arrow(ax, (0.72, 0.52), (0.78, 0.70), "#7c3aed", style="--")
    _arrow(ax, (0.72, 0.34), (0.78, 0.52), "#7c3aed", style="--")
    _arrow(ax, (0.72, 0.18), (0.78, 0.34), "#7c3aed")
    _arrow(ax, (0.72, 0.18), (0.78, 0.17), "#7c3aed")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=220, facecolor=BG)
    plt.close(fig)


def render_fig2_pareto(results: dict[str, Any]) -> None:
    models = results["models"]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    # Full-depth points + Matryoshka fast exits
    specs = [
        ("a0_small", "A0 Pure SIAN 12L", C_A0, (-6, 36), "center"),
        ("a1_gated", "A1 Gated SIAN 12L", C_A1, (-10, -20), "right"),
        ("a2_monarch", "A2 Monarch SIAN 12L", C_A2, (12, -16), "left"),
        ("a0_deep", "A0-Deep Pure SIAN 24L", C_A0D, (0, 18), "center"),
        ("a3_vit_5l", "A3 ViT-Tiny 5L (control)", C_VIT5, (14, -4), "left"),
        ("a3_vit_12l", "A3 ViT-Tiny 12L (control)", C_VIT12, (-18, -4), "right"),
    ]

    # Ladder trajectory lines first
    ladder_links = [
        ("a0_small", "L4", C_A0, (0, -18)),
        ("a1_gated", "L4", C_A1, (0, 14)),
        ("a0_deep", "L8", C_A0D, (8, 13)),
    ]
    for key, exit_k, col, offset in ladder_links:
        m = models[key]
        cb = m["runtime"]["cpu_bench"]
        x_fast = cb["incr10_fast_p50_ms"]
        y_fast = m["eval"]["ladder_exits"][exit_k]["h1_flag_macro_f1"] * 100.0
        x_full = cb["incr10_full_p50_ms"]
        y_full = m["eval"]["finetuned"]["h1_flag_macro_f1"] * 100.0

        ax.plot([x_fast, x_full], [y_fast, y_full], linestyle="--", linewidth=1.6, color=col, alpha=0.75, zorder=2)
        ax.scatter([x_fast], [y_fast], s=85, marker="D", color=col, edgecolor="#ffffff", linewidth=1.3, zorder=5)
        lbl = f"{key.split('_')[0].upper()}{'-Deep' if 'deep' in key else ''} {exit_k}\n({x_fast:.1f} ms · {y_fast:.1f}%)"
        ax.annotate(
            lbl,
            xy=(x_fast, y_fast),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=col,
            ha="center" if offset[0] == 0 else "left",
            va="center",
        )

    for key, name, col, offset, ha in specs:
        m = models[key]
        cb = m["runtime"]["cpu_bench"]
        x = cb["incr10_full_p50_ms"]
        y = m["eval"]["finetuned"]["h1_flag_macro_f1"] * 100.0
        mb = m["runtime"]["int8_mb"]
        ax.scatter([x], [y], s=65 + mb * 62, color=col, alpha=0.86, edgecolor=TEXT, linewidth=1.1, zorder=4)
        ax.annotate(
            f"{name}\n({mb:.2f} MB · {y:.1f}%)",
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.4,
            fontweight="bold" if "SIAN" in name else "normal",
            color=TEXT if "SIAN" in name else MUTED,
            ha=ha,
            va="center",
        )

    ax.set_xlim(0, 55)
    ax.set_ylim(14, 60)
    ax.grid(True, linestyle=":", color=BORDER, linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Native Rust sian-rt CPU p50 Latency — 4 Threads, 10% Dirty Incremental (ms, lower is faster)", fontsize=10, fontweight="bold", color=TEXT, labelpad=8)
    ax.set_ylabel("Unseen-Theme H1 State Macro-F1 (%, pure pixels)", fontsize=10, fontweight="bold", color=TEXT, labelpad=8)
    ax.set_title("SIAN A0–A3 Pareto Frontier: Accuracy vs. Native Rust CPU Latency & INT8 Size", fontsize=12, fontweight="bold", color=TEXT, pad=14)
    ax.text(
        0.015, 0.04,
        "Diamonds = Matryoshka fast exits (same .sian binary)  |  Circle area ~ INT8 weight size (2.29–9.56 MB)",
        transform=ax.transAxes, fontsize=8.3, color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor=BORDER)
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_pareto_frontier.png", dpi=220, facecolor=BG)
    plt.close(fig)


def render_fig3_safety_sigreg(results: dict[str, Any]) -> None:
    models = results["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=220, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left panel: Unseen-Theme Safety Blocker F1
    entries = [
        ("A0-Deep L8 (10.6ms)", models["a0_deep"]["eval"]["ladder_exits"]["L8"]["h1_safety_blocker_f1"] * 100, C_A0D),
        ("A0-Deep 24L (4.23MB)", models["a0_deep"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_A0D),
        ("A0 Pure 12L (2.29MB)", models["a0_small"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_A0),
        ("A1 Gated L4 (5.7ms)", models["a1_gated"]["eval"]["ladder_exits"]["L4"]["h1_safety_blocker_f1"] * 100, C_A1),
        ("A2 Monarch 12L (2.51MB)", models["a2_monarch"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_A2),
        ("A3 ViT-Tiny 5L (4.19MB)", models["a3_vit_5l"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_VIT5),
        ("A3 ViT-Tiny 12L (9.56MB)", models["a3_vit_12l"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_VIT12),
        ("A1 No-SIGReg (λ=0.0)", models["a1_no_sigreg"]["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100, C_COLLAPSE),
    ]
    entries = entries[::-1]
    ys = np.arange(len(entries))
    vals = [e[1] for e in entries]
    cols = [e[2] for e in entries]
    lbls = [e[0] for e in entries]

    ax1.set_facecolor(PANEL)
    bars = ax1.barh(ys, vals, height=0.62, color=cols, alpha=0.88, edgecolor=TEXT, linewidth=0.7)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(lbls, fontsize=8.8, color=TEXT)
    ax1.set_xlim(0, 86)
    ax1.grid(axis="x", linestyle=":", color=BORDER)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Safety-Blocker F1 — CAPTCHA / Login / UAC (%)", fontsize=9.2, fontweight="bold", color=TEXT)
    ax1.set_title("Unseen-Theme Safety-Blocker Detection (Pure Pixels)", fontsize=10.8, fontweight="bold", color=TEXT, pad=10)
    for bar, v in zip(bars, vals):
        ax1.text(v + 1.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=TEXT)

    # Right panel: SIGReg vs No-SIGReg Anti-Collapse Proof
    a1_sr = models["a1_gated"]
    a1_no = models["a1_no_sigreg"]
    metrics = ["Image\nStd (x100)", "Tile\nStd (x100)", "Frozen\nH1 F1 (%)", "Finetuned\nH1 F1 (%)", "Safety\nF1 (%)"]
    v_with = [
        a1_sr["ssl"]["ssl_std_mean"] * 100,
        a1_sr["ssl"]["ssl_tile_std_mean"] * 100,
        a1_sr["eval"]["frozen_probe"]["h1_flag_macro_f1"] * 100,
        a1_sr["eval"]["finetuned"]["h1_flag_macro_f1"] * 100,
        a1_sr["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100,
    ]
    v_without = [
        a1_no["ssl"]["ssl_std_mean"] * 100,
        a1_no["ssl"]["ssl_tile_std_mean"] * 100,
        a1_no["eval"]["frozen_probe"]["h1_flag_macro_f1"] * 100,
        a1_no["eval"]["finetuned"]["h1_flag_macro_f1"] * 100,
        a1_no["eval"]["finetuned"]["h1_safety_blocker_f1"] * 100,
    ]
    x = np.arange(len(metrics))
    w = 0.36
    ax2.set_facecolor(PANEL)
    b1 = ax2.bar(x - w / 2, v_with, width=w, label="A1 + SIGReg (λ=0.12)", color=C_A1, edgecolor=TEXT, linewidth=0.7)
    b2 = ax2.bar(x + w / 2, v_without, width=w, label="A1 No-SIGReg (λ=0.00)", color=C_VIT12, edgecolor=TEXT, linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.3, color=TEXT)
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle=":", color=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("EMA-Free JEPA Anti-Collapse Proof (SIGReg)", fontsize=10.8, fontweight="bold", color=TEXT, pad=10)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=BORDER, fontsize=8.3, loc="upper right")
    for b, v in zip(b1, v_with):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_A1)
    for b, v in zip(b2, v_without):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VIT12)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig3_safety_and_sigreg.png", dpi=220, facecolor=BG)
    plt.close(fig)


def render_fig4_grounding_and_ladder(results: dict[str, Any]) -> None:
    models = results["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor(BG)

    # Left panel: Masked-Icon Grounding (H3 Icons Top-1) & Unseen App Accuracy
    keys = ["a0_small", "a0_deep", "a1_gated", "a2_monarch", "a3_vit_5l", "a3_vit_12l"]
    names = ["A0\n12L", "A0-Deep\n24L", "A1\nGated", "A2\nMonarch", "ViT-5L\n(Ctrl)", "ViT-12L\n(Ctrl)"]
    h3_icons = [models[k]["eval"]["finetuned"]["h3_icon_only_top1"] * 100 for k in keys]
    app_acc = [models[k]["eval"]["finetuned"]["h1_app_acc"] * 100 for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    ax1.set_facecolor(PANEL)
    b1 = ax1.bar(x - w / 2, h3_icons, width=w, label="H3 Masked-Icon Top-1 (%)", color=C_A2, edgecolor=TEXT, linewidth=0.7)
    b2 = ax1.bar(x + w / 2, app_acc, width=w, label="Unseen-Theme App Acc (%)", color=C_A0, edgecolor=TEXT, linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.6, color=TEXT)
    ax1.set_ylim(0, 82)
    ax1.grid(axis="y", linestyle=":", color=BORDER)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylabel("Unseen-Theme Accuracy (%)", fontsize=9.2, fontweight="bold", color=TEXT)
    ax1.set_title("Masked-Icon Visual Grounding (H3) & App Recognition", fontsize=10.6, fontweight="bold", color=TEXT, pad=10)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=BORDER, fontsize=8.2, loc="upper right")
    for b, v in zip(b1, h3_icons):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_A2)
    for b, v in zip(b2, app_acc):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_A0)

    # Right panel: Matryoshka Depth-Ladder Latency vs Safety F1
    ax2.set_facecolor(PANEL)
    curves = [
        ("a0_small", "A0 Pure SIAN (2.29 MB)", C_A0, [("L4", "incr10_fast_p50_ms"), ("L8", "incr10_mid_p50_ms"), ("L12", "incr10_full_p50_ms")]),
        ("a1_gated", "A1 Gated SIAN (3.05 MB)", C_A1, [("L4", "incr10_fast_p50_ms"), ("L8", "incr10_mid_p50_ms"), ("L12", "incr10_full_p50_ms")]),
        ("a0_deep", "A0-Deep SIAN (4.23 MB)", C_A0D, [("L8", "incr10_fast_p50_ms"), ("L16", "incr10_mid_p50_ms"), ("L24", "incr10_full_p50_ms")]),
    ]
    for key, lbl, col, pts in curves:
        m = models[key]
        xs = [m["runtime"]["cpu_bench"][lat_k] for _, lat_k in pts]
        ys = [m["eval"]["ladder_exits"][ex_k]["h1_safety_blocker_f1"] * 100 for ex_k, _ in pts]
        ax2.plot(xs, ys, marker="o", linewidth=2.2, markersize=7, color=col, label=lbl)
        for (ex_k, _), px, py in zip(pts, xs, ys):
            if key == "a1_gated" and ex_k == "L4":
                dy = 9
            elif key == "a0_small" and ex_k == "L4":
                dy = -13
            else:
                dy = 9 if key != "a1_gated" else -13
            ax2.annotate(ex_k, (px, py), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=col)

    ax2.set_xlim(0, 48)
    ax2.set_ylim(55, 78)
    ax2.grid(True, linestyle=":", color=BORDER)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Native Rust CPU p50 Latency — 4 Threads (ms)", fontsize=9.2, fontweight="bold", color=TEXT)
    ax2.set_ylabel("Unseen-Theme Safety-Blocker F1 (%)", fontsize=9.2, fontweight="bold", color=TEXT)
    ax2.set_title("Matryoshka Runtime Depth Slicing (One .sian Checkpoint)", fontsize=10.6, fontweight="bold", color=TEXT, pad=10)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=BORDER, fontsize=8.2, loc="lower right")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig4_grounding_and_ladder.png", dpi=220, facecolor=BG)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads((ROOT / "runs" / "ablation_v1" / "ablation_results.json").read_text(encoding="utf-8"))
    render_fig1_architecture()
    render_fig2_pareto(results)
    render_fig3_safety_sigreg(results)
    render_fig4_grounding_and_ladder(results)
    print(f"Rendered 4 high-DPI PNG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
