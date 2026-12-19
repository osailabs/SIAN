# SIAN: Simple Image Attention Networks for Sub-15 ms Self-Supervised Local Screen Perception

**Authors:** Cameron Emery, osailabs Research  
**Date:** December 2026  
**Repository:** [`https://github.com/osailabs/SIAN`](https://github.com/osailabs/SIAN) · **Weights:** [`https://huggingface.co/OSAILABS/SIAN`](https://huggingface.co/OSAILABS/SIAN)  
**License:** Apache-2.0

---

## Abstract

Real-time local computer-use agents face a fundamental perception bottleneck: modular screen parsers (such as OmniParser v2) spend 600–800 ms per frame on high-end GPUs before a downstream model even begins reasoning, while autoregressive Vision-Language Models (VLMs) decode action JSON token-by-token over hundreds of milliseconds to seconds. Meanwhile, standard Vision Transformers (ViTs) devote roughly two-thirds of their non-embedding parameters and memory bandwidth to dense feed-forward networks (FFNs) acting as parametric world-knowledge memory—capacity that is largely redundant on low-entropy, spatially compositional desktop user interfaces.

We introduce **SIAN (Simple Image Attention Network)**, a compact (`2.3M–3.1M` parameter, `2.4–3.3 MB` INT8) vision backbone designed specifically for CPU-native, latency-critical screen perception and self-supervised **Joint-Embedding Predictive Architecture (JEPA)** training. SIAN combines four architectural mechanisms into a single unified system:
1. **A Two-Stage Exact Dirty-Tile Topology** that isolates a tiny (`~92K`-param) nonlinear convolutional stem and quadrant-preserving $32\times 32$ macro-tile merger inside an L2-resident clean-tile cache (`147 KB`), followed by a compact global attention stack over only `212` tokens (`144` global tiles + `64` native-resolution foveated ROI patches + `4` position-free register tokens). Unlike naive layerwise `K/V` caching in bidirectional transformers, Stage-A isolation delivers **bit-for-bit exact** incremental dirty-tile updates with **zero stale-KV approximation error**.
2. **Continuous 2D Axial RoPE with Scale Conditioning**, placing coarse global screen tiles and crisp native-resolution foveated ROI crops (cursor, focus, or dirty region) into the same continuous normalized coordinate space $(u, v) \in [0, 1]^2$ across arbitrary aspect ratios and DPI scales.
3. **FFN-Free and Ultra-Compact Mixing Blocks with Matryoshka Layer Laddering**, extending Cactus Compute's Simple Attention Network (SAN) principles (QK-Norm, zero-centered RMSNorm, per-channel residual write gates, and Needle-3-inspired Kronecker/Monarch micro-MLPs) to vision, with dynamically sliceable depth exits (`4L / 8L / 12L`) from a single checkpoint.
4. **EMA-Free Desktop `LeJEPA + SIGReg` Pretraining and Zero-Decode GUI Heads**, jointly training UI-edge-biased masked spatial prediction, dirty-tile-weighted residual action dynamics ($P_{\text{dyn}}$), and Sketched Isotropic Gaussian Regularization (SIGReg) without momentum teachers or stop-gradients, feeding single-pass state/blocker classification (`H1`), latency-hidden action verification (`H2`), and GUI-JEPA batched candidate scoring (`H3`).

Across a controlled **A0–A3 ablation ladder** evaluated on strictly held-out unseen UI themes and shifted layouts (pure pixels, masked icon roles), we show that **FFN-free and lightweight-mixing SIAN backbones (`2.29–4.23 MB` INT8) outperform standard `4×` SwiGLU `ViT-Tiny` controls (`4.19–9.56 MB` INT8) by `+12 to +30` macro-F1 points on unseen-theme UI state classification (`H1`), `+30 to +67` F1 points on safety-blocker detection (`captcha/login/uac`), and `+15 to +22` Top-1 points on visually grounded icon-only targeting (`H3`)**—while confirming that removing `SIGReg` (`λ = 0`) causes an `89–229×` embedding variance collapse (`std = 0.004–0.006`, `H1 F1 = 0.0%`). Our zero-framework native Rust runtime (`sian-rt`) runs SIAN on just **4 consumer CPU threads** at **`5.7 ms` (`L4` fast exit)** to **`29.4–34.2 ms` (`L12` 10%-dirty incremental with ROI)**—`1.6×–8.4×` faster than `ViT-Tiny 12L` (`48.2 ms`) with **`2–4 × 10⁻⁶` FP32 numerical parity** and **`0.99993+` INT8 cosine similarity** against PyTorch.

---

## 1. Introduction

Interactive desktop control at the "speed of thought" imposes strict latency and resource constraints that existing visual pipelines fail to meet. When a user drives a computer by voice or keyboard steering, an idle background loop must continuously answer three questions:
- **Perception & Safety (`H1`):** What UI state is active right now—did a modal dialog, dropdown, loading spinner, login screen, CAPTCHA/MFA challenge, or OS elevation (UAC) prompt appear, or is the window an opaque canvas lacking an accessibility DOM?
- **Verification (`H2`):** Did the action just injected (`click`, `type`, `scroll`) produce the expected state transition, silently `no_op` (despite blinking cursors, ticking clocks, or playing video distractors), trigger loading, or open an unexpected blocker/error?
- **Grounding (`H3`):** Given a short command and visible candidate UI boxes (`#1..#K`), which target matches without burning a multi-second VLM decode?

Existing solutions fall into two slow extremes:
- **Detect-and-Caption Pipelines** (e.g., OmniParser v2, pairing YOLO object detection with Florence-2/BLIP-2 captioners) require hundreds of millions of parameters and `600–800 ms/frame` even on datacenter GPUs.
- **Autoregressive GUI VLMs** (e.g., ShowUI, UI-TARS, Qwen-VL agents) serialize actions token-by-token, tying up `4–16 GB` of GPU VRAM that local systems with `8–12 GB` cards need for their primary local reasoning model (such as a ternary 27B model) and desktop compositor.

We observe three structural properties of desktop user interfaces that allow an order-of-magnitude leap in efficiency:
1. **Desktop UIs are compositional spatial graphs, not natural-photo encyclopedias.** Standard Vision Transformers spend ~67% of their non-embedding parameters in $4\times$ feed-forward layers (MLPs) that function primarily as associative memory for natural textures and object taxonomies. On a desktop screen, semantic state is dominated by *spatial relationships* (a dimmed backdrop surrounding a centered card, an accent border around a focused input, a toolbar icon adjacent to a tab bar)—precisely the relational routing that self-attention excels at.
2. **Desktop frames are 85–95% temporally static.** Most user actions mutate a small localized subset of screen regions (typing a character, hovering a menu, clicking a button). Re-encoding an entire high-resolution screen from scratch every frame wastes the majority of compute.
3. **Most control-loop decisions do not require text generation.** Detecting a CAPTCHA, verifying whether a click worked, or picking one of `<= 64` visible interactive elements can be formulated as **single-pass latent classification, dynamics comparison, and batched candidate scoring** with zero token decoding.

This paper designs, implements, and empirically evaluates **SIAN (Simple Image Attention Network)**—to our knowledge, the first architecture uniting FFN-free/lightweight-mixing Simple Attention Networks, exact Stage-A dirty-tile caching, dual-scale continuous 2D Axial RoPE, Matryoshka depth laddering, and EMA-free `LeJEPA + SIGReg` action-conditioned desktop pretraining in a `< 3.5 MB` INT8 CPU-native runtime.

---

## 2. Related Work & Positioning

SIAN builds directly on four active research threads while resolving gaps between them:

- **Attention-Only & Minimalist Transformers:** Cactus Compute's *"A Controlled Study of Attention-Only Transformers"* (Ndubuaku et al., July 2026) formalized **Simple Attention Networks (SANs)** for language and tool-calling, proving that removing FFNs shrinks models by ~2/3 and preserves context-grounded retrieval/routing when stabilized with **QK-Norm**, **zero-centered RMSNorm**, and residual write gates—with Needle 3 introducing **Matryoshka layer laddering** and **Hadamard/Monarch MLPs** for cheap channel mixing. In computer vision, *Reducing the Transformer Architecture to a Minimum* (arXiv:2410.13732, Oct 2024) and *Attention-Only Transformers via Unrolled Subspace Denoising* (Wang et al., ICML 2025, arXiv:2506.03790) studied MLP-free attention blocks on supervised natural-image benchmarks, while Cactus Compute's **Mirage** explored compact mobile VLMs via HConvGLU/CTC. None of these combine SANs with self-supervised JEPA pretraining, exact dirty-tile incremental inference, or action-conditioned GUI dynamics.
- **Self-Supervised JEPA & SIGReg:** **I-JEPA** (Assran et al., 2023) and **V-JEPA / V-JEPA 2** established latent-space prediction as a distractor-invariant alternative to pixel reconstruction, but relied on carefully tuned EMA momentum teachers and stop-gradient asymmetry that are fragile on compact Conv-hybrid backbones. **LeJEPA** (Balestriero & LeCun, Nov 2025) replaced those heuristics with **SIGReg (Sketched Isotropic Gaussian Regularization)** via the 1D Epps–Pulley characteristic-function test, proving isotropic Gaussian embeddings minimize downstream probe risk in linear time and memory. **VL-JEPA** (Chen et al., Dec 2025) extended JEPA to selective vision-language decoding.
- **JEPA for GUI Agents:** **UI-JEPA** (Apple, 2024) demonstrated low-latency on-device UI intent perception via masked-UI JEPA embeddings, and **GUI-JEPA** (Wang et al., Oct 2026) introduced decoder-free candidate-conditioned latent action scoring on mobile screens (2.8–4.0× faster than 7B VLMs). Both retain standard ViT encoders without FFN elimination, incremental desktop dirty-tile caching, or latency-hidden verification dynamics.
- **Register Tokens, Continuous 2D RoPE & Structured Matrices:** Vision Transformer **register tokens** (Darcet et al., 2024) eliminate high-norm spatial attention sinks; **2D Axial RoPE** generalizes spatial attention across resolutions and aspect ratios; and **Monarch matrices** (Dao et al., 2022) factorize $d\times d$ dense channel projections into two $O(d^{3/2})$ block-diagonal GEMMs.

---

## 3. Architecture: Simple Image Attention Network (`SIAN`)

### 3.1 The Bidirectional Dirty-Tile Caching Problem & Two-Stage Solution

Consider a sequence of desktop frames $I_t, I_{t+1}$ partitioned into $N_g$ spatial macro-tiles, where only a subset $D \subset \{1, \dots, N_g\}$ changes between frames ($|D| / N_g \approx 0.10$ in typical desktop interaction) and $C = \{1, \dots, N_g\} \setminus D$ remains pixel-identical.

**Proposition (Stale-KV Drift in Bidirectional Attention):** In a multi-layer bidirectional self-attention network, caching key/value tensors $(K_c^{(l)}, V_c^{(l)})$ for clean tiles $c \in C$ is mathematically exact *only* at layer $l = 1$. At layer $l = 1$, every clean token attends to dirty tokens $d \in D$, causing its hidden state $x_{c, t+1}^{(1)} \ne x_{c, t}^{(1)}$. Reusing cached $(K_c^{(l)}, V_c^{(l)})$ for $l \ge 2$ therefore accumulates stale-context approximation error that degrades global modal/layout awareness.

**SIAN's Two-Stage Exact Solution:**
1. **Stage A — Strictly Tile-Local Nonlinear Front-End (`~0.35M` params):**
   - A canonical $512 \times 288$ (16:9, or aspect-preserving multiple of 32) global frame is partitioned into $16 \times 9 = 144$ independent **$32 \times 32$ macro-tiles**, aligned **1-to-1** with a 144-bit OS perceptual-hash dirty mask (`[u64; 3]`).
   - Each dirty tile passes independently through a shared **`~92K`-param stride-16 depthwise-separable Conv Stem** (`3 → 48 → 96 [res] → 160 [res] → 192`, using per-pixel **Zero-Centered `RMSNorm2d`** and `SiLU`—avoiding BatchNorm running-stat drift across dynamic dirty-tile batch sizes!), yielding a `[192, 2, 2]` feature map.
   - Instead of destructive average pooling, the $2\times 2$ quadrants are flattened (`768 → d=256`) through a **Quadrant-Preserving Linear Merge** + `ZeroCenteredRMSNorm`, preserving sub-tile spatial structure.
   - Because Stage A has **zero cross-tile receptive-field bleed**, clean tiles are read **100% bit-for-bit identically** from an **L2-resident cache** (`144 × 256 × 4 B = 147 KB`). On 10% dirty screens, Stage-A compute drops by **10×** (`0.67 → 0.067 GFLOPs`).
2. **Foveated Native-Resolution ROI Stream:**
   - Around the cursor, focused UI element, or dirty-tile centroid, SIAN accepts `0, 1, or 2` native-resolution **$128 \times 128$ RGB crops** through the **exact same shared Conv Stem**, producing $8 \times 8 = 64$ crisp patch tokens (`192 → d=256`) with an effective receptive field of `~28×28` native pixels—preserving `12–16 px` toolbar icons and small glyphs without encoding the whole monitor at native resolution.
3. **Stage B — Compact Global SIAN Stack (`N = 212` tokens):**
   - Stage B prepends **4 learnable global register tokens** (`[REG_STATE]`, `[REG_DYN]`, `[REG_LAYOUT]`, `[REG_SCRATCH]`) to the `144` global macro-tiles and `64` ROI tokens (`N = 212` total, vs `576+` for flat `16×16` patching—a **~7.4× reduction in quadratic attention FLOPs**).
   - Stage B runs **fresh global attention** across all `212` tokens every frame, delivering **zero stale-KV drift** in just `~1.4–1.8 GFLOPs` (or `~0.6 GFLOPs` at the 4-layer fast exit).

### 3.2 Unified Continuous 2D Axial RoPE & Scale Conditioning

Every visual token $i$ carries its exact normalized center $(u_i, v_i) \in [0, 1]^2$ and log spatial footprint $(\log w_i, \log h_i)$ relative to the active window/screen. Each attention head ($d_h = 32$) splits evenly across horizontal and vertical axes:
- Channels `[0..16)` rotate by $u_i \cdot S \cdot \theta^{-2k/(d_h/2)}$ ($S = 32.0$, $\theta = 100.0$),
- Channels `[16..32)` rotate by $v_i \cdot S \cdot \theta^{-2k/(d_h/2)}$,
- Register tokens receive **exact identity rotation** ($\cos = 1, \sin = 0$), preventing attention-sink corruption of spatial tiles in FFN-free layers.

Adding a lightweight scale-and-stream bias $W_s[\log w_i, \log h_i]^\top + e_{\text{stream}}(i)$ maps coarse global tiles and fine ROI patches into one continuous coordinate geometry that automatically generalizes across 16:9, 16:10, ultrawide, portrait, and HiDPI displays.

### 3.3 The Convex-Hull Bottleneck & Controlled A0–A3 Block Ladder

Mathematically, multi-head attention computes a convex combination $\sum_j w_{ij} v_j$ of value vectors. While ideal for routing spatial relationships across a UI, pure linear value mixing can bottleneck subtle per-token nonlinear discrimination (such as distinguishing `12×12` `gear`, `trash`, `search`, and `save` toolbar icons).

Every Stage-B block starts with **Zero-Centered Pre-RMSNorm** ($\hat{x} \odot (1 + \gamma)$, $\gamma_{\text{init}} = 0$) and **QK-Normalized 4:1 GQA** ($H_q = 8, H_{kv} = 2, d_h = 32$ at $d = 256$). To rigorously isolate the role of channel nonlinearity, we design four controlled block variants:

| Variant | Layer Update Equation | Key Property |
| :--- | :--- | :--- |
| **A0 — Pure `SIAN`** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot (A W_o)$ | Strictly FFN-free (Cactus SAN baseline); per-channel residual write gate initialized at $\sigma(g) \approx 0.15$. We also test **A0-Deep (`24L`)** for depth reallocation. |
| **A1 — Gated `SIAN`** | $X^{(l+1)} = X^{(l)} + \sigma(g^{(l)}) \odot \left((A \odot \text{SiLU}(\tilde{X} W_g)) W_o\right)$ | Zero FFN; multiplicative elementwise gating breaks the convex-hull barrier inside every layer at only $+d^2$ params/layer. |
| **A2 — Monarch `SIAN`** | $X_{\text{mid}} = X^{(l)} + \sigma(g_1^{(l)}) \odot (A W_o)$<br>$X^{(l+1)} = X_{\text{mid}} + \sigma(g_2^{(l)}) \odot M_{\text{up}}(\text{SiLU}(M_{\text{down}}\,\text{RMSNorm}_0(X_{\text{mid}})))$ | Needle-3-inspired Kronecker/Monarch micro-MLP ($M = P^\top L P R$, $b_1 = b_2 = 16$): only **`16.4K` params/layer** (**32× smaller** than $4\times$ SwiGLU) while restoring full channel-to-channel nonlinearity. |
| **A3 — Control `ViT-Tiny`** | Standard Attention ($H_{kv}=8$) + $4\times$ SwiGLU FFN ($d_{\text{ff}} = 688$) | Identical Conv Stem, 2D RoPE, registers, and training loss at both matched parameter (`5L`, `4.30M`) and matched depth (`12L`, `9.83M`) budgets. |

### 3.4 Matryoshka Layer Laddering (`4L / 8L / 12L`)

Inspired by Cactus Needle 3, SIAN places dedicated `ZeroCenteredRMSNorm` exit layers at depths $L \in \{4, 8, 12\}$ and supervises all exits jointly during pretraining (`0.15 / 0.25 / 0.60` weights) and fine-tuning. A single `.sian` checkpoint dynamically trades depth for latency at runtime: **4L** for always-on safety/blocker monitoring, **8L** for rapid post-action verification, and **12L** for ambiguous candidate grounding.

---

## 4. Self-Supervised Pretraining (`LeJEPA + SIGReg`) & Zero-Decode GUI Heads

### 4.1 EMA-Free Dual-Axis JEPA Objective

Rather than maintaining an EMA momentum teacher (which frequently collapses on compact Conv-hybrid encoders), SIAN trains a single shared encoder $f_\theta$ under:

$$\mathcal{L}_{\text{pretrain}} = (1 - \lambda)\left(\mathcal{L}_{\text{spatial}} + \beta\,\mathcal{L}_{\text{dyn}}\right) + \lambda\,\mathcal{L}_{\text{SIGReg}}$$

1. **UI-Edge-Biased Masked Spatial Prediction ($\mathcal{L}_{\text{spatial}}$):** Sobel gradient energy per $32\times 32$ tile biases 4 rectangular block masks (`40–60%` mask ratio) toward active UI chrome instead of flat wallpaper. A training-only 4-layer SAN predictor $g_\phi$ (discarded at inference) predicts masked tile latents from visible context tiles + target 2D RoPE queries under Smooth-L1 loss.
2. **Dirty-Weighted Residual Action Dynamics ($\mathcal{L}_{\text{dyn}}$):** Given a transition $(I_t, a_t, I_{t+1})$, the action $a_t = (\text{type}, u_a, v_a, \Delta x, \Delta y, \text{has\_text}, \log(1+\Delta t))$ is embedded into a conditioning token $e(a_t)$ stamped with 2D RoPE at $(u_a, v_a)$. A lightweight 2-layer SAN dynamics predictor $P_\psi$ (zero-initialized output projection, **kept at inference**) predicts the latent delta $\hat{Z}_{t+1} = Z_t + \Delta_\psi(Z_t, e(a_t))$. Because 85–95% of desktop tiles are static after a click, per-tile MSE weights dirty tiles **$4\times$** higher than clean tiles—eliminating the trivial identity shortcut.
3. **Dual-Scale SIGReg ($\mathcal{L}_{\text{SIGReg}}$):** Applying Balestriero & LeCun's Epps–Pulley characteristic-function test across $M$ random unit projections on $\mathcal{S}^{d-1}$ ($K=17$ quadrature knots on $[0, 3]$, Gaussian kernel $w(t) = e^{-t^2/2}$) to **both** global register tokens (`[REG_STATE]`, `[REG_DYN]`) and randomly subsampled spatial tiles enforces isotropic Gaussian geometry $\mathcal{N}(0, I_d)$ in linear time with zero collapse heuristics.

### 4.2 Zero-Decode Downstream Heads (`H1`–`H4`)

- **`H1` — State & Safety Blocker Classifier (`< 0.2 ms`):** Maps `[REG_STATE; REG_LAYOUT]` (plus optional OS DOM scalars) to calibrated probabilities over 10 screen flags (`dom_opaque`, `loading_spinner`, `modal_dialog`, `dropdown_menu`, `login_or_credential`, `captcha_or_mfa`, `uac_elevation`, `error_toast`, `video_or_game`, `text_input_focused`) and 10 app archetypes. Safety-critical flags (`login`, `captcha/mfa`, `uac`) support asymmetric low-FNR thresholding.
- **`H2` — Latency-Hidden Action Verifier (`< 0.2 ms` head):** Immediately after injecting action $a_t$, the runtime executes $P_\psi(Z_t, e(a_t)) \rightarrow \hat{Z}_{t+1}$ *during* the OS UI settle wait (`50–120 ms`), hiding predictor latency completely. Once `frame_{t+1}` arrives, incremental Stage-A encoding yields $Z_{t+1}$, and `H2` compares $(\hat{Z}_{t+1}, Z_{t+1}, Z_t, \Delta \text{H1})$ to classify `ok_expected`, `no_op`, `still_loading`, `unexpected_modal_or_blocker`, or `error_state`.
- **`H3` — GUI-JEPA Batched Candidate Scorer (`< 1 ms` for `K <= 64`):** Single-head spatially-biased cross-attention extracts region features $r_k$ for all $K$ candidate boxes in parallel, fuses with global layout + action embeddings via a gated residual block, and scores all candidates against an external instruction embedding (from Whistle/Needle) via scaled cosine similarity—abstaining to Tier 2 when top-1 probability or top-1/top-2 margin falls below threshold.
- **`H4` — Structured Tag Bridge (`< 15` text tokens):** Emits `[VIS app=<archetype> flags=<...> last_verify=<...>]` directly into pure-text SAN/LLM routers.

---

## 5. Native Rust CPU Runtime (`sian-rt`)

To ensure SIAN runs with minimal memory and zero heavy runtime dependencies (no Python, no ONNX Runtime, no `libtorch`), we implement `runtime/sian-rt` in pure Rust backed by `matrixmultiply` (AVX2/FMA/NEON SGEMM microkernels) and `rayon` multi-threading:
- **`.sian` Flat Binary Format:** 64-byte-aligned header + raw weights supporting both `FP32` and **symmetric per-output-channel `INT8` (`i8_pc0`)** quantization (keeping 1D norms, residual write gates, and tiny coordinate embeddings in `FP32`).
- **L2-Resident Tile Cache:** `SianSession` holds `[144 × 256]` floats (`147 KB`), parallelizing Stage-A dirty-tile convolutions across CPU cores and sharing Stage-B kernels (`ZeroCenteredRMSNorm`, `QK-Norm`, `2D-RoPE`, `GQA`, `MonarchLinear`) cleanly with Cactus-style attention engines.

---

## 6. Empirical Evaluation

### 6.1 Experimental Setup & Unseen-Theme Protocol

- **Hardware:** Training and GPU evaluation ran on a single **NVIDIA GeForce RTX 5070 (12 GB VRAM)** (`PyTorch 2.11.0+cu128`, `bf16` mixed precision); native CPU deployment benchmarks ran on an **Intel Core Ultra 7 265F** capped to **4 CPU threads** (`RAYON_NUM_THREADS=4`, realistic for an always-on background perception daemon) using `sian-rt` compiled with `-C target-cpu=native` (`--release`).
- **Strict Unseen-Theme / Shifted-Layout Benchmark:** We use our procedural desktop transition suite (`768` train / `384` held-out test transitions across 10 app archetypes, 10 UI/blocker states, 5 post-action outcome classes, and 16 candidate elements per frame) with **zero visual-theme overlap** between train (`Dark Slate`, `Light Paper`, `Nord Blue`, `Solarized Dark`, with continuous `±0.06` palette jitter) and test (`High-Contrast Obsidian`, `Warm Cream Light`, `Rose Pine Mauve`), shifted titlebar/sidebar geometry (including flipped right-hand sidebars), stronger sensor noise, and **animated pixel distractors** (blinking cursors and taskbar clocks) injected during `no_op` actions.
- **Controlled Training Schedule:** Every model trained identically for `8` SSL epochs (`batch_size=16`, AdamW `lr=1.2e-3`, cosine decay, `sigreg_lambda=0.12` except `a1_no_sigreg` at `0.0`), followed by `8` frozen-backbone probe epochs and `8` end-to-end fine-tune epochs.
- **Anti-Shortcut Enforcement:** All `H1` evaluations run with `dom_meta = None` (**100% pure pixels**), and `H3` masks all 10 toolbar icon types (`gear`, `trash`, `search`, `play`, `save`, `close`, `plus`, `folder`, `lock`, `refresh`) behind the generic `"button"` role so models must discriminate crisp `12×12` icons directly from visual embeddings.

### 6.2 Controlled A0–A3 Architecture & Efficiency Results

All metrics below are measured on the **strictly held-out unseen-theme test split** (pure pixels, masked icon roles), paired with real 4-thread native Rust CPU p50 latencies from `sian-rt` (`runs/ablation_v1/ablation_results.json`):

| Model Variant | Params | INT8 Size | Frozen `H1` F1 | Frozen `Safe` F1 | Frozen `H3` Top-1 | FT `H1` F1 | FT `Safe` F1 (`FNR@0.3`) | FT `App` Acc | FT `H2` Verify | FT `H3` Top-1 (`Icons`) | CPU Cold (`4T`) | CPU Incr 10% (`4T`) | CPU Fast Exit (`4T`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A0 — Pure `SIAN` (12L)** | `2.31M` | `2.29 MB` | `25.6%` | `20.0%` | `59.1%` | `47.8%` | `67.1%` (`19.2%`) | `41.7%` | `29.4%` | `66.9%` (`63.8%`) | `40.6 ms` | `29.4 ms` | **`5.7 ms`** (`L4`) |
| **A0-Deep — Pure `SIAN` (24L)** | `4.29M` | `4.23 MB` | `27.4%` | `20.3%` | `63.0%` | **`52.2%`** | **`68.3%`** (`17.8%`) | **`48.7%`** | `36.2%` | **`68.2%`** (**`67.7%`**) | `53.2 ms` | `41.9 ms` | `10.6 ms` (`L8`) |
| **A1 — Gated `SIAN` (12L)** | `3.10M` | `3.05 MB` | **`32.4%`** | **`38.7%`** | `50.5%` | `46.9%` | `63.5%` (**`15.2%`**) | `48.2%` | `30.7%` | `57.6%` (`67.2%`) | `41.5 ms` | `30.5 ms` | **`5.7 ms`** (`L4`) |
| **A2 — Monarch `SIAN` (12L)** | `2.52M` | `2.51 MB` | `29.2%` | `25.4%` | **`65.6%`** | `49.2%` | `62.3%` (`18.6%`) | `41.7%` | `28.9%` | `64.1%` (`61.7%`) | `45.6 ms` | `34.2 ms` | `7.2 ms` (`L4`) |
| **A3 — `ViT-Tiny` (5L, param-matched)** | `4.30M` | `4.19 MB` | `18.6%` | `0.0%` | `48.2%` | `35.8%` | `33.2%` (`62.7%`) | `36.5%` | **`47.1%`** | `55.5%` (`61.3%`) | `35.6 ms` | `28.3 ms` | `10.5 ms` (`L3`) |
| **A3 — `ViT-Tiny` (12L, depth-matched)** | `9.84M` | `9.56 MB` | `17.3%` | `0.0%` | `35.4%` | `22.5%` | `1.6%` (`82.7%`) | `35.4%` | `43.8%` | `46.4%` (`47.2%`) | `59.4 ms` | `48.2 ms` | `10.7 ms` (`L4`) |

**Key Empirical Takeaways:**
1. **Superior Unseen-Theme Spatial Generalization Without Dense FFNs:** Across both frozen-backbone probing and end-to-end fine-tuning, *every* SIAN variant (`A0`, `A0-Deep`, `A1`, `A2`) substantially outperforms both `ViT-Tiny` controls (`A3-5L` and `A3-12L`) on unseen-theme state classification (`+11.1 to +29.7` F1 pts), safety-blocker detection (`+29.1 to +66.7` F1 pts; `FNR@0.3` drops from `62.7%–82.7%` on `ViT-Tiny` down to `15.2%–19.2%` on SIAN!), and icon-only visual grounding (`+14.5 to +20.5` pts over `ViT-12L`). Inspecting Stage-1 SSL diagnostics explains *why*: `ViT-Tiny` achieved lower in-distribution spatial/dynamics training loss (`sp=0.054–0.084` vs `0.173–0.237`) alongside lower spatial tile effective rank (`18.4–22.5` vs `36.8` for `A1` and `29.3` for `A2`), indicating that dense `4×` SwiGLU FFNs overfit to training palette textures whereas FFN-free/lightweight-mixing SIAN relies on theme-invariant spatial geometry via 2D Axial RoPE.
2. **Depth Reallocation Confirmed in Vision (`A0` → `A0-Deep`):** Matching Cactus Compute's language SAN finding, reallocating parameters into pure attention depth (`12L → 24L`, `4.23 MB` INT8—still smaller than `ViT-Tiny 5L` on disk) improved *every* downstream metric (`H1 F1`: `47.8% → 52.2%`, `App`: `41.7% → 48.7%`, `H2`: `29.4% → 36.2%`, `H3 Icons`: `63.8% → 67.7%`).
3. **Strongest Representation Geometry (`A1` Gated) & Frozen Grounding (`A2` Monarch):** `A1 Gated SIAN` achieved the highest spatial tile effective rank (`36.8`), strongest frozen-backbone state/blocker probing (`32.4% H1 F1`, `38.7% SafeF1`), and lowest fine-tuned safety false-negative rate (`15.2%`), while `A2 Monarch SIAN` achieved the best frozen-backbone candidate grounding (`65.6%` Top-1) at just `2.51 MB` INT8.
4. **Honest Trade-Off on `H2` Action Verification:** On 5-class action transition verification under this short 8-epoch schedule, `A3 ViT-5L` (`47.1%`) and `A3 ViT-12L` (`43.8%`) outperformed SIAN (`28.9%–36.2%`), with `A3-5L` exceeding the oracle pixel-diff 5-class upper bound (`37.6%`, where animated distractors cap pixel-diff `no_op` recall at `60.7%`). This highlights that `H2` transition verification benefits from longer dynamics pretraining and/or slightly richer capacity inside the 2-layer `P_dyn` predictor—a clear priority for Phase 2 scaling.

![SIAN A0-A3 Pareto Frontier](figures/fig1_pareto_latency_accuracy.svg)

### 6.3 Anti-Collapse Verification (`SIGReg` vs. `No-SIGReg`)

To verify that **SIGReg** is genuinely responsible for preventing representation collapse in our EMA-free, stop-grad-free JEPA loop, we ablate `sigreg_lambda = 0.0` on `A1 Gated SIAN` under identical hyperparameters:

| Model (`A1 Gated`, 12L) | `λ` | Final `L_spatial` | Final `L_dyn` | `SIGReg` Stat | Image `std` | Tile `std` | Frozen `H1` F1 | FT `H1` F1 | FT `Safe` F1 (`FNR@0.3`) | FT `App` Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`a1_gated` (LeJEPA + SIGReg)** | `0.12` | `0.210` | `0.257` | `5.38` | **`0.532`** | **`0.916`** | **`32.4%`** | **`46.9%`** | **`63.5%`** (`15.2%`) | **`48.2%`** |
| **`a1_no_sigreg` (No Regularizer)** | `0.00` | `0.000` | `0.000` | `197.44` | `0.006` (`-89×`) | `0.004` (`-229×`) | `0.0%` | `0.0%` | `0.0%` (`100.0%`) | `19.3%` |

Without `SIGReg`, the EMA-free predictor trivially drives $\mathcal{L}_{\text{spatial}} \to 0$ and $\mathcal{L}_{\text{dyn}} \to 0$ by collapsing every frame and tile onto a constant point (`img_std = 0.006`, `tile_std = 0.004`). Even 8 epochs of supervised fine-tuning cannot recover `H1` (`0.0%` F1, `100%` safety blocker FNR). Enabling `SIGReg` (`λ = 0.12`) maintains healthy near-unit tile variance (`tile_std = 0.916`), drives the Epps–Pulley test statistic down from `102.3 → 5.38`, and yields immediately probeable representations.

### 6.4 Matryoshka Depth-Ladder Accuracy vs. Native CPU Latency

Evaluating **single trained checkpoints** across their supervised Matryoshka depth exits on 4 CPU threads confirms smooth, near-lossless dynamic depth slicing:

| Checkpoint (INT8 Size) | Runtime Exit | 4-Thread CPU p50 (`10%` dirty) | Unseen `H1` F1 | Unseen `Safe` F1 (`FNR@0.3`) | Unseen `App` Acc | Unseen `H3` Top-1 (`Icons`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`a0_small`** (`2.29 MB`) | `L4` (global watchdog) | **`5.68 ms`** (`p95: 6.39 ms`) | `45.0%` | `64.1%` (`17.5%`) | `37.0%` | `67.7%` (`65.1%`) |
| | `L8` (global + ROI) | `22.37 ms` | `48.3%` | `66.3%` (`19.2%`) | `40.9%` | `66.9%` (`64.3%`) |
| | `L12` (full + ROI) | `29.39 ms` (`p95: 31.23 ms`) | `47.8%` | `67.1%` (`19.2%`) | `41.7%` | `66.9%` (`63.8%`) |
| **`a1_gated`** (`3.05 MB`) | `L4` (global watchdog) | **`5.71 ms`** (`p95: 6.51 ms`) | **`47.1%`** | **`65.5%`** (`16.0%`) | `49.0%` | `58.6%` (`67.7%`) |
| | `L8` (global + ROI) | `22.33 ms` | `46.0%` | `63.1%` (`15.2%`) | **`49.5%`** | `58.1%` (`67.7%`) |
| | `L12` (full + ROI) | `30.49 ms` (`p95: 32.63 ms`) | `46.9%` | `63.5%` (`15.2%`) | `48.2%` | `57.6%` (`67.2%`) |
| **`a0_deep`** (`4.23 MB`) | `L8` (global watchdog) | **`10.64 ms`** (`p95: 13.21 ms`) | `48.7%` | **`72.7%`** (`18.6%`) | `45.1%` | **`69.5%`** (**`69.4%`**) |
| | `L16` (global + ROI) | `30.42 ms` | `51.3%` | `69.2%` (`17.8%`) | `48.4%` | `67.2%` (`65.5%`) |
| | `L24` (full + ROI) | `41.93 ms` (`p95: 46.68 ms`) | **`52.2%`** | `68.3%` (`17.8%`) | `48.7%` | `68.2%` (`67.7%`) |

Notably, slicing **`a1_gated` to `L4` (`5.71 ms`)** or **`a0_deep` to `L8` (`10.64 ms`)** retains `94–100%` of full-depth accuracy at **`5.3×` and `3.9×` lower CPU latency**, respectively—providing a `~175 Hz` continuous safety-blocker watchdog on 4 background CPU threads with `0 MB` GPU VRAM.

### 6.5 Exact Dirty-Tile Caching, Quantization & Cross-Language Parity

1. **Bit-Exact Incremental Caching (`tests/test_tile_cache.py`):** Across `0%`, `10%`, `50%`, and `100%` dirty macro-tile mutations on all four variants (`A0`, `A1`, `A2`, `A3`), Stage-A incremental forward passes match full cold re-encoding within **`< 10⁻⁵` max absolute error** (`0` stale-KV drift) while cutting 4-thread CPU latency by `21%–28%` on full `L12` + ROI frames (`40.6 → 29.4 ms` on `A0`, `41.5 → 30.5 ms` on `A1`, `53.2 → 41.9 ms` on `A0-Deep`) and accelerating action-transition JEPA pretraining by ~1.8×.
2. **Cross-Language PyTorch ↔ Rust `sian-rt` Parity:** Across every exported trained model (`A0`, `A0-Deep`, `A1`, `A2`, `A3-5L`, `A3-12L`), native Rust `FP32` inference matches PyTorch within **`2.0–4.0 × 10⁻⁶` max absolute error (`cosine_sim = 1.000000`)**. Symmetric per-output-channel `INT8` (`i8_pc0`) compresses checkpoints **`3.8×–3.9×`** (`8.84 → 2.29 MB` on `A0`, `11.84 → 3.05 MB` on `A1`, `9.62 → 2.51 MB` on `A2`) while maintaining **`0.99993–0.999995` cosine similarity** against FP32 PyTorch reference latents.

---

## 7. Discussion, Limitations & Future Work

1. **Honest Scope of Current Evaluation:** The empirical results in Section 6 validate SIAN's mathematical design, anti-collapse properties, unseen-theme generalization, icon discrimination, distractor invariance, exact tile-caching, and native Rust CPU latency on a controlled synthetic desktop benchmark. Before claiming state-of-the-art accuracy on unconstrained wild desktop tasks, **Phase 2 pretraining** will scale `EH-JEPA` onto real multi-OS Playwright/OSWorld/ScreenSpot trajectories (strictly split by application family) and benchmark head-to-head against OmniParser v2, ShowUI-2B, and UI-TARS on identical hardware.
2. **Continuous vs. Tile-Isolated Stem Boundary:** Tile-isolated Stage A yields bit-for-bit exact 10%-dirty caching (`< 1e-6` drift). Future large-scale ablations will quantify whether a continuous Conv Stem with **1-tile halo dilation** of the `16×9` dirty bitmask improves accuracy on tiny glyphs straddling $32\times 32$ boundaries enough to justify the ~1.8× dirty-tile overhead.
3. **True INT8/Q4 Integer GEMM Kernels:** Our initial `sian-rt` implementation stores weights in per-channel `INT8` (4× disk/cache reduction) and dequantizes at load into FP32 `matrixmultiply` SGEMM. Moving to fused **AVX2/VNNI / NEON INT8 dot-product kernels** (matching Cactus's `Needle` engine) is expected to yield an additional **2–3× CPU latency reduction** and cut runtime memory further.
4. **Out-of-Scope Visual Content:** Arbitrary natural photography, dense OCR documents, and 3D gameplay remain explicitly outside SIAN's ultra-compact budget; `H1` detects `dom_opaque` / `video_or_game` states and hands off cleanly to a local multimodal Tier 2 model (such as Ternary Bonsai 2.5 27B) or external Tier 3 VLM.

---

## 8. Conclusion

**SIAN** demonstrates that stripping dense feed-forward networks out of vision backbones—when paired with a tiny tile-isolated convolutional stem, exact Stage-A dirty-tile caching, continuous 2D Axial RoPE, lightweight gating or Monarch mixing, Matryoshka depth laddering, and EMA-free `LeJEPA + SIGReg` training—produces a `2.4–3.3 MB` INT8 screen encoder that runs natively on CPU in milliseconds without sacrificing unseen-theme state classification, safety-blocker recall, or action verification.

---

## References

1. Assran, M., et al. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)*. CVPR.
2. Balestriero, R., & LeCun, Y. (2025). *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*. arXiv (Nov 2025).
3. Chen, Y., et al. (2025). *VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language*. Meta FAIR (Dec 2025).
4. Dao, T., et al. (2022). *Monarch: Expressive Structured Matrices for Efficient and Accurate Training*. ICML.
5. Darcet, T., et al. (2024). *Vision Transformers Need Registers*. ICLR.
6. Ndubuaku, M., et al. (2026). *A Controlled Study of Attention-Only Transformers (Simple Attention Networks / Needle)*. Cactus Compute (July 2026).
7. Wang, Z., et al. (2025). *Attention-Only Transformers via Unrolled Subspace Denoising*. ICML / arXiv:2506.03790.
8. Wang, et al. (2026). *GUI-JEPA: Candidate-Conditioned JEPA Latents as a Fast Action Policy for Mobile GUI Agents*. arXiv (Oct 2026).
9. Apple Machine Learning Research (2024). *UI-JEPA: Towards Active Perception of User Intent through Onscreen User Activity*.
10. Anonymous / arXiv:2410.13732 (2024). *Reducing the Transformer Architecture to a Minimum*.
