# SIAN — Simple Image Attention Network

**SIAN (Simple Image Attention Network)** is an open-source, ultra-compact (`2.3–4.3 MB` INT8) vision architecture and zero-ML-framework native Rust CPU runtime (`sian-rt`) developed by **osailabs** for sub-15 ms local screen perception and [Event Horizon](https://github.com/osailabs/event-horizon).

Instead of burning ~2/3 of parameters on dense feed-forward networks (FFNs) or decoding actions token-by-token through heavy VLMs, SIAN pairs:
1. **Two-Stage Exact Dirty-Tile Caching:** A tile-isolated `~92K`-param nonlinear Conv Stem + quadrant-preserving $32\times 32$ macro-tile merge (`16×9 = 144` tiles matching a 144-bit dirty mask, L2-resident `147 KB` cache) feeding a compact `212`-token global attention stack (`4` registers + `144` global tiles + `64` native-res foveated ROI tokens) — **bit-for-bit exact (`< 1e-5`) with zero stale-KV drift**.
2. **Continuous 2D Axial RoPE + Scale Conditioning:** Places coarse whole-screen tiles and crisp native-resolution `128×128` ROI crops in the same normalized coordinate frame $(u, v) \in [0, 1]^2$.
3. **FFN-Free & Ultra-Compact Mixing Blocks + Matryoshka Layer Laddering:** Controlled `A0` (Pure SAN), `A0-Deep` (24L), `A1` (Multiplicative Gated SAN), and `A2` (Needle-3-inspired Kronecker/Monarch micro-MLP) variants with sliceable `L4 / L8 / L12` runtime exits from one checkpoint.
4. **EMA-Free `LeJEPA + SIGReg` Self-Supervised Pretraining & Zero-Decode GUI Heads (`sian.gui`):** Single-pass state/safety-blocker classification (`H1`), latency-hidden action verification (`H2`), GUI-JEPA batched candidate scoring (`H3`), and `< 15`-token visual tags (`H4`).

> **Whitepaper:** [paper/SIAN_Whitepaper.md](paper/SIAN_Whitepaper.md) · **LaTeX:** [paper/sian_whitepaper.tex](paper/sian_whitepaper.tex) · **Hugging Face Hub:** [huggingface.co/OSAILABS/SIAN](https://huggingface.co/OSAILABS/SIAN)

---

## Measured Ablation & Native Rust CPU Results

Evaluated on **strictly held-out unseen UI themes & shifted layouts** (`dom_meta=None` pure pixels, masked toolbar icon roles) trained on a single **NVIDIA RTX 5070** and benchmarked on **4 CPU threads** (Intel Core Ultra 7 265F) via `runtime/sian-rt`:

| Model Variant | Params | INT8 `.sian` | Unseen `H1` F1 | Safety F1 (`FNR@0.3`) | Unseen `App` Acc | `H3` Top-1 (`Icons`) | Rust CPU Incr 10% (`4T`) | Rust CPU Fast Exit (`4T`) | PyTorch↔Rust FP32 Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A0 — Pure SIAN (12L)** | `2.31M` | `2.29 MB` | `47.8%` | `67.1%` (`19.2%`) | `41.7%` | `66.9%` (`63.8%`) | `29.4 ms` | **`5.7 ms`** (`L4`) | `3.0e-6` |
| **A0-Deep — Pure SIAN (24L)** | `4.29M` | `4.23 MB` | **`52.2%`** | **`68.3%`** (`17.8%`) | **`48.7%`** | **`68.2%`** (**`67.7%`**) | `41.9 ms` | `10.6 ms` (`L8`: `72.7%` Safe F1) | `3.0e-6` |
| **A1 — Gated SIAN (12L)** | `3.10M` | `3.05 MB` | `46.9%` | `63.5%` (**`15.2%`**) | `48.2%` | `57.6%` (`67.2%`) | `30.5 ms` | **`5.7 ms`** (`L4`: `65.5%` Safe F1) | `4.0e-6` |
| **A2 — Monarch SIAN (12L)** | `2.52M` | `2.51 MB` | `49.2%` | `62.3%` (`18.6%`) | `41.7%` | `64.1%` (`61.7%`) | `34.2 ms` | `7.2 ms` (`L4`) | `4.0e-6` |
| **A3 — ViT-Tiny Control (5L)** | `4.30M` | `4.19 MB` | `35.8%` | `33.2%` (`62.7%`) | `36.5%` | `55.5%` (`61.3%`) | `28.3 ms` | `10.5 ms` (`L3`) | `4.0e-6` |
| **A3 — ViT-Tiny Control (12L)** | `9.84M` | `9.56 MB` | `22.5%` | `1.6%` (`82.7%`) | `35.4%` | `46.4%` (`47.2%`) | `48.2 ms` | `10.7 ms` (`L4`) | `2.0e-6` |
| **A1 No-SIGReg (`λ = 0.0`)** | `3.10M` | — | `0.0%` | `0.0%` (`100.0%`) | `19.3%` | `53.4%` (`52.8%`) | — | *(collapsed: `std=0.004`)* | — |

---

## Repository Layout

```text
SIAN/
├── docs/ARCHITECTURE.md            # Systems & mathematical reference
├── paper/
│   ├── SIAN_Whitepaper.md          # Complete empirical whitepaper
│   ├── sian_whitepaper.tex         # arXiv-ready LaTeX source
│   └── figures/                    # Generated SVG Pareto charts
├── src/sian/
│   ├── config.py                   # SianConfig, BlockVariant (A0-A3), presets
│   ├── ops/                        # ZeroCenteredRMSNorm, Continuous2DAxialRoPE, MonarchLinear
│   ├── models/                     # SharedConvStem, StageATokenizer (TileCache), SianBlock, SianEncoder
│   ├── jepa/                       # SIGRegLoss (Epps-Pulley), UI masking, P_spatial, P_dyn, Pretrainer
│   ├── gui/                        # H1/H2/H3/H4 heads + procedural unseen-theme desktop benchmark
│   └── export/                     # Flat mmap-friendly `.sian` binary exporter (FP32 & per-channel INT8)
├── runtime/sian-rt/                # Standalone Rust CPU runtime (zero Python/ONNX/libtorch deps)
├── scripts/
│   ├── ablate_ladder.py            # Reproducible controlled A0-A3 + No-SIGReg ablation & CPU bench
│   ├── export_and_verify.py        # Export `.sian` and check PyTorch <-> Rust parity
│   └── generate_paper_figures.py   # SVG figure & HTML dashboard builder
└── tests/                          # 35 unit, bit-exact tile-cache, SIGReg, and Rust parity tests
```

---

## Quickstart

### 1. Python Library & Tests (`uv`)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python numpy pytest pillow
uv pip install --python .venv/bin/python --no-deps -e .
pytest -v
```

### 2. Native Rust Runtime (`sian-rt`)
```bash
cd runtime/sian-rt
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### 3. Export `.sian` & Verify Cross-Language Parity
```bash
python scripts/export_and_verify.py --preset a1_gated --iters 20
```

### 4. Reproduce the Controlled A0–A3 Ablation
```bash
python scripts/ablate_ladder.py --train-samples 768 --test-samples 384 --batch-size 16 --ssl-epochs 8 --probe-epochs 8 --finetune-epochs 8 --cpu-threads 4 --step-yield-ms 25
python scripts/generate_paper_figures.py
```

### 5. Submodule Integration (Event Horizon / External Projects)
```bash
git submodule add https://github.com/osailabs/SIAN.git external/SIAN
```
Then add `sian-rt = { path = "../../external/SIAN/runtime/sian-rt" }` to your Rust `Cargo.toml`.

## License
Apache-2.0 — see [LICENSE](LICENSE).
