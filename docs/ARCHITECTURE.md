# SIAN Architecture Reference

**SIAN (Simple Image Attention Network)** is a standalone, compact vision architecture and native Rust CPU runtime designed for **sub-15 ms local screen and image perception** without feed-forward (MLP) bloat or autoregressive token decoding.

## Design Pillars

1. **Two-Stage Exact Dirty-Tile Topology (`Stage A` + `Stage B`)**
   - Naive layerwise `K/V` caching past layer 1 in bidirectional Vision Transformers introduces stale-context drift because clean tiles attend to dirty tiles in layer 1.
   - `SIAN` splits visual processing into:
     - **Stage A (Tile-Local Nonlinear Front-End, `~0.35M` params):** A shared `~92K`-param stride-16 depthwise-separable Conv Stem + quadrant-preserving $2\times 2$ macro-tile projection operating strictly inside each $32\times 32$ macro-tile (`16×9 = 144` tiles on `512×288`, aligned 1-to-1 with a `144`-bit dirty-tile bitmask). Clean tiles are read **bit-for-bit identically** from a **147 KB L2-resident cache** (`144 × 256 × 4 B`).
     - **Stage B (Compact Global SIAN Stack):** Runs fresh global self-attention over only `N = 212` tokens (`4` position-free global register tokens + `144` macro-tile tokens + `64` native-resolution foveated ROI patch tokens), eliminating stale-KV drift completely while cutting quadratic attention cost ~7.4× relative to flat `16×16` patching.

2. **Continuous 2D Axial RoPE + Scale Conditioning**
   - Every visual token receives its continuous normalized screen center $(u_i, v_i) \in [0, 1]^2$ and log spatial dimensions $(\log w_i, \log h_i)$.
   - Coarse global macro-tiles and crisp native-resolution ROI crops around the cursor/focus land in the **exact same 2D rotary coordinate frame**, generalizing seamlessly across aspect ratios (`16:9`, `16:10`, ultrawide, portrait) and HiDPI scales.

3. **Controlled FFN-Free / Lightweight-Mixing Block Ladder (`A0`–`A3`)**
   - **A0 — Pure `SIAN`:** Zero FFN; Zero-Centered Pre-RMSNorm + QK-Norm GQA (4:1) + per-channel residual write gate $\sigma(g^{(l)}) \odot (A W_o)$. Includes **A0-Deep (`24L`)** to test depth reallocation.
   - **A1 — Gated `SIAN`:** Zero FFN; multiplicative `SiLU(X W_g)` gate on the attention output before $W_o$, breaking attention's convex-hull linearity inside every layer.
   - **A2 — Monarch `SIAN`:** Adds a Needle-3-inspired Kronecker/Monarch micro-MLP ($b = 16$ block factors $\rightarrow$ `16.4K` params/layer, **32× smaller** than a $4\times$ SwiGLU FFN).
   - **A3 — Control `ViT-Tiny`:** Full $4\times$ SwiGLU FFN baseline at matched parameter (`5L`) and matched depth (`12L`) budgets.

4. **Matryoshka Layer Laddering (`4L / 8L / 12L`)**
   - Each exit layer in `cfg.ladder_exits` carries its own zero-centered final RMSNorm and receives auxiliary supervision during pretraining & fine-tuning.
   - One deployed `.sian` binary dynamically adapts compute at runtime (fast watchdog exit, balanced verification exit, full depth).

5. **EMA-Free `LeJEPA + SIGReg` Self-Supervised Pretraining**
   - Single shared encoder (no momentum teacher, no stop-grad heuristics).
   - Combines **UI-edge-biased spatial block masking** ($\mathcal{L}_{\text{spatial}}$), **dirty-tile-weighted residual action dynamics** ($\mathcal{L}_{\text{dyn}}$), and **SIGReg** (Epps–Pulley characteristic-function test over $M$ random unit projections enforcing $\mathcal{N}(0, I_d)$ geometry at both register and spatial-tile scales).

6. **Zero-Decode `sian.gui` Heads (`H1`–`H4`)**
   - **`H1`:** Calibrated 10-flag state/safety-blocker classifier (`captcha`, `login`, `uac`, `modal`, `opaque`, `loading`, etc.) + 10-class app archetype classifier.
   - **`H2`:** Latency-hidden post-action outcome verifier (`ok_expected`, `no_op`, `still_loading`, `unexpected_modal_or_blocker`, `error_state`) using `P_dyn(Z_t, a_t)` executed during the OS UI settle window.
   - **`H3`:** GUI-JEPA single-pass batched candidate action scorer (`<= 64` candidates) with calibrated top-1 probability and top-1/top-2 margin abstention.
   - **`H4`:** `< 15`-token structured visual tag serializer for downstream text-only SAN/LLM routers.

7. **Standalone Native Rust Runtime (`runtime/sian-rt/`)**
   - Zero Python, zero ONNX Runtime, zero libtorch dependencies.
   - Loads 64-byte-aligned `.sian` flat binaries (`FP32` or symmetric per-channel `INT8`), maintains `SianSession`'s L2-resident tile cache, and matches PyTorch FP32 outputs within `< 1e-4` max absolute error.

## Using SIAN as a Submodule

Downstream runtimes (such as **Event Horizon**'s `crates/eh-jepa`) can add `https://github.com/osailabs/SIAN.git` as a git submodule and depend directly on the Rust crate via path dependency:

```toml
[dependencies]
sian-rt = { path = "../../external/SIAN/runtime/sian-rt" }
```
