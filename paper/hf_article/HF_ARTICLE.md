# SIAN: Controlling Your PC at the Speed of Thought with a 3 MB FFN-Free JEPA Vision Encoder

*By **Cameron Emery** (osailabs) · December 2026*  
*Code & Native Rust Runtime: [github.com/osailabs/SIAN](https://github.com/osailabs/SIAN) · Weights: [huggingface.co/OSAILABS/SIAN](https://huggingface.co/OSAILABS/SIAN) · License: Apache-2.0*

---

> **TL;DR:** Most local computer-use agents are bottlenecked by vision—either waiting `600–800 ms` per frame for modular detector-captioners (OmniParser v2) or burning gigabytes of VRAM on autoregressive VLM token decoding. We built **SIAN (Simple Image Attention Network)**: a **`2.3–4.2 MB` INT8** FFN-free / lightweight-mixing vision backbone trained with **EMA-free `LeJEPA + SIGReg`**, featuring **bit-exact Stage-A dirty-tile caching** (zero stale-KV drift), **continuous 2D Axial RoPE dual-scale ROI fusion**, and **Matryoshka depth exits (`4L / 8L / 12L`)**.
>
> On a controlled A0–A3 ablation over strictly held-out unseen UI themes and masked toolbar icons (pure pixels), **SIAN beats standard `4×` SwiGLU `ViT-Tiny` controls by `+12–30` F1 points on UI state classification, `+30–67` F1 points on safety blockers (`CAPTCHA / Login / UAC`), and `+15–22` Top-1 points on icon grounding**, while our zero-framework Rust runtime (`sian-rt`) runs on **4 consumer CPU threads** at **`5.7 ms` (`L4` watchdog exit)** to **`29.4 ms` (`L12` 10%-dirty incremental)** with **`< 4e-6`** FP32 parity against PyTorch.

---

## Why Desktop Vision Needs a Different Architecture

At **osailabs**, we are building **Event Horizon**—a local-first computer-use runtime designed to let you drive your PC by voice and keyboard nudges on consumer hardware (`8–12 GB` VRAM GPUs or CPU-only laptops).

When a user is steering a computer live, the perception loop continuously needs fast answers to three concrete questions:
1. **State & Safety (`H1`):** Did a modal, dropdown, loading spinner, login screen, CAPTCHA/MFA challenge, or OS elevation (UAC) prompt just appear? Is the focused window an opaque canvas without an accessibility tree?
2. **Action Verification (`H2`):** Did the click/scroll we just injected actually do what we expected, silently `no_op` (even if a blinking cursor or taskbar clock moved), or trigger an unexpected dialog/error?
3. **Candidate Grounding (`H3`):** Given a short command and `<= 64` visible interactive element boxes (`#1..#K`), which target matches without waiting on a multi-second VLM decode?

Standard Vision Transformers (ViTs) are wildly over-provisioned for this loop:
- **~67% of ViT parameters live in dense `4×` feed-forward (MLP) layers**, which act primarily as associative world-knowledge memory for natural-image textures and object taxonomies. Desktop UIs are low-entropy, spatially compositional layouts where meaning comes from **spatial relationships** (a dimmed backdrop around a card, a focus ring around an input box, a toolbar icon next to a tab bar).
- **85–95% of desktop pixels stay identical** between consecutive actions—re-encoding an entire high-resolution screen from scratch every frame wastes most of the compute.
- **None of `H1`, `H2`, or `H3` require generating text tokens.**

Inspired by **Cactus Compute's Simple Attention Networks (SAN / Needle 3)**, **Balestriero & LeCun's LeJEPA + SIGReg (Nov 2025)**, and **UI-JEPA / GUI-JEPA (2024–2026)**, we designed **SIAN** from scratch for sub-15 ms CPU-native screen perception.

---

## Architecture: Exact Dirty-Tile Caching Without Stale-KV Drift

![SIAN Architecture](https://huggingface.co/OSAILABS/SIAN/resolve/main/assets/fig1_architecture.png)

### The Bidirectional Caching Trap

A tempting shortcut for desktop ViTs is to cache layerwise `K/V` tensors for unchanged screen tiles across frames. Unfortunately, in any multi-layer **bidirectional** self-attention network, that cache is only mathematically exact at **layer 1**: as soon as clean tiles attend to dirty tiles in layer 1, their layer-2 representations change, so cached `K/V` tensors in layers `2..L` accumulate stale-context drift.

**SIAN fixes this cleanly with a Two-Stage Split:**

1. **Stage A — Tile-Isolated Nonlinear Front-End (`~0.34M` params, `147 KB` L2 Cache):**
   - A `512 × 288` global frame splits into **`16 × 9 = 144` independent `32 × 32` macro-tiles**, matching a 144-bit OS perceptual-hash dirty mask (`[u64; 3]`) **1-to-1**.
   - Only dirty tiles run through a shared **`~92K`-param stride-16 depthwise-separable Conv Stem** (`3 → 48 → 96 [res] → 160 [res] → 192`, using per-pixel **Zero-Centered `RMSNorm2d`** instead of BatchNorm so dynamic dirty-tile batch sizes never drift) followed by a **Quadrant-Preserving Merge** (`4 × 192 = 768 → 256`).
   - Because there is zero cross-tile pixel bleed in Stage A, clean tiles are read **100% bit-for-bit identically (`< 1e-5` max error)** from an L2-resident `[144 × 256]` cache (`147 KB`). On typical desktop updates (~10% dirty tiles), Stage-A compute drops **10×**—and we even reuse this exact dirty-tile cache on `frame_{t+1}` during GPU pretraining!

2. **Foveated Native-Resolution ROI Stream:**
   - Around the cursor, focused element, or dirty-tile centroid, SIAN passes `0–2` native-resolution **`128 × 128` RGB crops** through the **exact same shared Conv Stem**, producing `64` crisp tokens (`8 × 8`, effective receptive field `~28 × 28` native pixels) so tiny `12–16 px` toolbar icons stay sharp without encoding a 1080p/4K monitor at native resolution.

3. **Stage B — Compact Global SIAN Stack (`N = 212` tokens, Zero Stale-KV Drift):**
   - Stage B prepends **4 position-free register tokens** (`[STATE, DYN, LAYOUT, SCRATCH]`) to the `144` global macro-tiles and `64` ROI tokens (`212` tokens total vs `576+` flat `16×16` patches — **~7.4× less quadratic attention FLOPs**).
   - Every visual token receives **Continuous 2D Axial RoPE** at its exact normalized coordinate $(u_i, v_i) \in [0, 1]^2$ plus a log-scale bias $(\log w_i, \log h_i)$, fusing global layout and native-res ROI patches in one resolution- and aspect-ratio-agnostic coordinate frame.
   - Stage B runs **fresh global self-attention** every frame with **zero stale-KV approximation error**.

---

## Testing the Convex-Hull Hypothesis: Controlled A0–A3 Block Ladder

Attention outputs $\sum_j w_{ij} v_j$ lie strictly inside the convex hull of value vectors. While ideal for spatial UI routing, pure linear value mixing could bottleneck subtle per-token discrimination (like telling a `12×12` `gear` icon apart from `trash` or `save`).

Rather than guessing, we built a controlled **A0–A3 ablation ladder**—sharing the exact same Conv Stem, 2D RoPE, registers, QK-Norm, zero-centered Pre-RMSNorm, and training schedule—and tested four Stage-B block variants:

| Variant | Stage-B Update Rule | Params (`d=256`) | INT8 `.sian` |
| :--- | :--- | ---: | ---: |
| **A0 — Pure `SIAN` (12L)** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot (A W_o)$ | `2.31M` | `2.29 MB` |
| **A0-Deep — Pure `SIAN` (24L)** | Same as A0, depth-reallocated `2×` (testing Cactus's depth theorem in vision) | `4.29M` | `4.23 MB` |
| **A1 — Gated `SIAN` (12L)** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot \big((A \odot \text{SiLU}(\tilde{X} W_g)) W_o\big)$ | `3.10M` | `3.05 MB` |
| **A2 — Monarch `SIAN` (12L)** | A0 + Needle-3-inspired Kronecker/Monarch micro-MLP ($16\times 16$ blocks, **`16.4K` params/layer — 32× smaller than SwiGLU!**) | `2.52M` | `2.51 MB` |
| **A3 — `ViT-Tiny` Control** | Standard MHA + dense `4×` SwiGLU FFN (`5L` param-matched / `12L` depth-matched) | `4.30M / 9.84M` | `4.19 / 9.56 MB` |

Every SIAN checkpoint also uses **Matryoshka Layer Laddering** (dedicated exit norms supervised at `L4 / L8 / L12`, or `L8 / L16 / L24` for `A0-Deep`) so a single deployed binary dynamically trades depth for speed at runtime.

---

## EMA-Free Self-Supervised Training (`LeJEPA + SIGReg`)

I-JEPA and V-JEPA rely on EMA momentum teachers and stop-gradient asymmetry, which can easily collapse on compact Conv-hybrid backbones. Following **Balestriero & LeCun (LeJEPA, Nov 2025)**, SIAN trains a **single shared encoder** $f_\theta$ with **no EMA teacher and no stop-grad**:

$$\mathcal{L}_{\text{pretrain}} = (1 - \lambda)\left(\mathcal{L}_{\text{spatial}} + \beta\,\mathcal{L}_{\text{dyn}}\right) + \lambda\,\mathcal{L}_{\text{SIGReg}}$$

- **UI-Edge-Biased Spatial Prediction ($\mathcal{L}_{\text{spatial}}$):** Sobel edge energy per `32×32` tile biases block masking (`40–60%`) toward buttons, chrome, and text rather than flat wallpaper. A discarded 4-layer SAN predictor reconstructs masked latents.
- **Dirty-Weighted Residual Action Dynamics ($\mathcal{L}_{\text{dyn}}$):** A 2-layer SAN predictor $P_\psi$ conditioned on action token $e(a_t)$ (with 2D RoPE at the exact click coordinate $(u_a, v_a)$) predicts the latent residual $\hat{Z}_{t+1} = Z_t + \Delta_\psi(Z_t, e(a_t))$, weighting dirty tiles **`4×`** higher than static tiles so the model cannot cheat by copying $Z_t$.
- **Dual-Scale `SIGReg` ($\mathcal{L}_{\text{SIGReg}}$):** Evaluates the 1D Epps–Pulley characteristic-function normality test over $M$ random unit directions on $\mathcal{S}^{d-1}$ across both global and spatial embeddings, forcing isotropic Gaussian $\mathcal{N}(0, I_d)$ geometry in linear time.

At inference, `P_dyn` runs **during the OS UI settle window (`50–120 ms` after clicking)** so its latency is completely hidden before `frame_{t+1}` even arrives, feeding three zero-decode heads (`H1` state/safety blockers, `H2` action verifier, `H3` GUI-JEPA batched candidate scorer) plus `< 15`-token visual tags (`H4`) for text routers like Cactus Needle.

---

## Empirical Results: Unseen UI Themes, Masked Icons & 4-Thread Rust CPU

We trained all 7 models identically on a single **NVIDIA RTX 5070 (12 GB, `bf16`)** and benchmarked native CPU inference on **4 threads** (`RAYON_NUM_THREADS=4`, Intel Core Ultra 7 265F) using our zero-dependency Rust runtime `runtime/sian-rt`.

To prevent memorization shortcuts:
- **Zero visual-theme overlap:** Train uses 4 themes with continuous jitter; test uses **3 strictly unseen themes** (`High-Contrast Obsidian`, `Warm Cream`, `Rose Pine`) with shifted chrome dimensions, flipped right-hand sidebars, and animated blinking-cursor/clock distractors during `no_op` actions.
- **Pure pixels (`dom_meta = None`):** `H1` receives zero accessibility hints.
- **Masked icon roles:** In `H3`, all 10 toolbar icon types (`gear`, `trash`, `search`, `play`, `save`, `close`, `plus`, `folder`, `lock`, `refresh`) report only generic `"button"`—forcing models to recognize `12×12` icons directly from visual embeddings.

![SIAN A0-A3 Pareto Frontier](https://huggingface.co/OSAILABS/SIAN/resolve/main/assets/fig2_pareto_frontier.png)

| Model Variant | Params | INT8 `.sian` | Frozen `H1` F1 | FT `H1` F1 | Safety F1 (`FNR@0.3`) | Unseen `App` Acc | `H2` Verify | `H3` Top-1 (`Icons`) | CPU Incr 10% (`4T`) | CPU Fast Exit (`4T`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A0 — Pure `SIAN` (12L)** | `2.31M` | `2.29 MB` | `25.6%` | `47.8%` | `67.1%` (`19.2%`) | `41.7%` | `29.4%` | `66.9%` (`63.8%`) | `29.4 ms` | **`5.7 ms`** (`L4`) |
| **A0-Deep — Pure `SIAN` (24L)** | `4.29M` | `4.23 MB` | `27.4%` | **`52.2%`** | **`68.3%`** (`17.8%`) | **`48.7%`** | `36.2%` | **`68.2%`** (**`67.7%`**) | `41.9 ms` | `10.6 ms` (`L8`: **`72.7%`** Safe) |
| **A1 — Gated `SIAN` (12L)** | `3.10M` | `3.05 MB` | **`32.4%`** | `46.9%` | `63.5%` (**`15.2%`**) | `48.2%` | `30.7%` | `57.6%` (`67.2%`) | `30.5 ms` | **`5.7 ms`** (`L4`: `65.5%` Safe) |
| **A2 — Monarch `SIAN` (12L)** | `2.52M` | `2.51 MB` | `29.2%` | `49.2%` | `62.3%` (`18.6%`) | `41.7%` | `28.9%` | `64.1%` (`61.7%`) | `34.2 ms` | `7.2 ms` (`L4`) |
| **A3 — `ViT-Tiny` (5L ctrl)** | `4.30M` | `4.19 MB` | `18.6%` | `35.8%` | `33.2%` (`62.7%`) | `36.5%` | **`47.1%`** | `55.5%` (`61.3%`) | `28.3 ms` | `10.5 ms` (`L3`) |
| **A3 — `ViT-Tiny` (12L ctrl)** | `9.84M` | `9.56 MB` | `17.3%` | `22.5%` | `1.6%` (`82.7%`) | `35.4%` | `43.8%` | `46.4%` (`47.2%`) | `48.2 ms` | `10.7 ms` (`L4`) |
| **A1 No-SIGReg (`λ = 0.0`)** | `3.10M` | — | `0.0%` | `0.0%` | `0.0%` (`100.0%`) | `19.3%` | `50.5%` | `53.4%` (`52.8%`) | — | *(collapsed)* |

### 1. Why FFN-Free SIAN Beat `ViT-Tiny` So Strongly on Unseen Themes

![Safety Blocker Detection and SIGReg Anti-Collapse Proof](https://huggingface.co/OSAILABS/SIAN/resolve/main/assets/fig3_safety_and_sigreg.png)

Every SIAN variant beat both `ViT-Tiny` controls across unseen-theme state classification (`+11–30` F1), safety blockers (`+29–67` F1; `FNR@0.3` dropped from `62.7%–82.7%` down to **`15.2%–19.2%`**), and masked-icon grounding (`+15–21` pts over `ViT-12L`).

The SSL diagnostics explain *why*: `ViT-Tiny` reached lower in-distribution pretraining loss (`sp = 0.054–0.084` vs `0.173–0.237`) with lower spatial tile effective rank (`18.4–22.5` vs **`36.8`** on `A1` and **`29.3`** on `A2`). Under limited pretraining data, dense `4×` SwiGLU FFNs memorize training palette textures, hurting transfer to unseen themes; removing FFNs acts as a strong **spatial-relational inductive bias**, forcing the encoder to rely on theme-invariant 2D RoPE geometry.

### 2. SIGReg Prevents Catastrophic EMA-Free Collapse

Setting `sigreg_lambda = 0.0` on `A1 Gated` drove $\mathcal{L}_{\text{spatial}} \to 0.000$ and $\mathcal{L}_{\text{dyn}} \to 0.000$ by collapsing every frame and tile onto a constant point (`img_std = 0.006`, `tile_std = 0.004` — an **`89–229×`** variance collapse). Even after 8 epochs of supervised fine-tuning, `H1` stayed stuck at **`0.0%` F1**. With `SIGReg` (`λ = 0.12`), tile std stayed healthy (`0.916`) and frozen-backbone probing immediately reached `32.4%` H1 F1 and `38.7%` Safety F1.

### 3. Masked-Icon Grounding & `5.7 ms` Matryoshka Runtime Exits

![Masked Icon Grounding and Matryoshka Depth Slicing](https://huggingface.co/OSAILABS/SIAN/resolve/main/assets/fig4_grounding_and_ladder.png)

- **Depth reallocation works in vision too (`A0 → A0-Deep`):** Doubling pure attention depth (`12L → 24L`, `4.23 MB` INT8) improved every single downstream metric (`H1`: `47.8% → 52.2%`, `App`: `41.7% → 48.7%`, `H2`: `29.4% → 36.2%`, `Icons`: `63.8% → 67.7%`).
- **One checkpoint, multiple speed tiers:** Slicing **`a1_gated` to `L4` (`5.71 ms` on 4 CPU threads)** or **`a0_deep` to `L8` (`10.64 ms`, `72.7%` Safety F1, `69.4%` Icon Top-1)** retains `94–100%` of full-depth accuracy at **`3.9×–5.3×` lower latency**—enabling a `~175 Hz` continuous CPU safety watchdog using `0 MB` of GPU VRAM.
- **Exact Rust Parity:** Across all exported checkpoints, `runtime/sian-rt` matches PyTorch within **`2.0–4.0 × 10⁻⁶` FP32 max error** and **`0.99993+` INT8 cosine similarity**, with `< 1e-5` bit-exact Stage-A dirty-tile caching.

---

## Honest Limitations & What's Next

1. **Synthetic vs. Wild Desktop Scale:** These controlled results validate SIAN's architecture, exact tile caching, anti-collapse properties, unseen-theme transfer, and native Rust speed on our procedural desktop benchmark. Next, we are scaling pretraining onto real multi-OS Playwright/OSWorld/ScreenSpot trajectories (strictly split by app family) and benchmarking head-to-head against OmniParser v2, ShowUI-2B, and UI-TARS on identical hardware.
2. **`H2` Action Verification Trade-Off:** Under our short 8-epoch schedule, `ViT-Tiny 5L` (`47.1%`) outperformed SIAN (`28.9%–36.2%`) on 5-class action verification (beating the oracle pixel-diff 5-class upper bound of `37.6%`). Scaling `P_dyn` capacity and dynamics pretraining epochs is a top priority in Phase 2.
3. **True Fused INT8/Q4 CPU Kernels:** `sian-rt` currently stores compact per-channel INT8 weights on disk (`2.29–4.23 MB`) and dequantizes into FP32 `matrixmultiply` SGEMMs. Adding fused AVX-VNNI / NEON INT8 dot-product kernels should cut CPU latency another **2–3×** (bringing full `L12` incremental inference under `10–15 ms` on 4 threads!).

---

## Try It Locally (PyTorch + Rust)

```bash
git clone https://github.com/osailabs/SIAN.git
cd SIAN

# 1. Python + 35 unit & cross-language parity tests
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch numpy pytest pillow
uv pip install --python .venv/bin/python --no-deps -e .

# 2. Build zero-dependency native Rust runtime
cd runtime/sian-rt
RUSTFLAGS="-C target-cpu=native" cargo build --release
cd ../..

# 3. Verify PyTorch <-> Rust parity & benchmark 4-thread CPU latency
.venv/bin/pytest -v
RAYON_NUM_THREADS=4 .venv/bin/python scripts/export_and_verify.py --preset a1_gated --iters 20
```

If you're building fast local computer-use agents, edge vision models, or JEPA world models, we'd love feedback and benchmarks on your hardware!

*Built by **Cameron Emery** & **osailabs** for [Event Horizon](https://github.com/osailabs/event-horizon).*
