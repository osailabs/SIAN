---
license: apache-2.0
library_name: sian
tags:
  - vision
  - jepa
  - lejepa
  - sigreg
  - simple-attention-network
  - attention-only
  - computer-use
  - gui-agent
  - rust
  - edge-ai
language:
  - en
---

# SIAN — Simple Image Attention Network (`OSAILABS/SIAN`)

**Author:** Cameron Emery (osailabs)  
**Code & Rust Runtime:** [github.com/osailabs/SIAN](https://github.com/osailabs/SIAN)  
**Whitepaper:** [`paper/SIAN_Whitepaper.md`](https://github.com/osailabs/SIAN/blob/main/paper/SIAN_Whitepaper.md)

**SIAN (Simple Image Attention Network)** is a `2.3–4.2 MB` INT8 FFN-free / lightweight-mixing vision backbone trained with EMA-free **LeJEPA + SIGReg**, built for sub-15 ms CPU-native local screen perception and [Event Horizon](https://github.com/osailabs/event-horizon).

## Highlights

- **Exact Stage-A Dirty-Tile Caching:** Aligns a `16 × 9` macro-tile grid 1-to-1 with a `144`-bit OS dirty-tile mask (`147 KB` L2 cache) + compact `212`-token global Stage-B attention (**`< 1e-5` bit-exact equivalence, zero stale-KV drift**).
- **Continuous 2D Axial RoPE + Dual-Scale ROI:** Fuses `512 × 288` global tiles with native-resolution `128 × 128` cursor/focus ROI crops in one normalized $(u, v) \in [0, 1]^2$ coordinate frame.
- **Matryoshka Depth Laddering (`L4 / L8 / L12`):** Run one `.sian` binary at **`5.7 ms`** (`L4` watchdog on 4 CPU threads) or **`29–34 ms`** (`L12` full + ROI) with `0 MB` GPU VRAM.
- **Zero-Framework Rust Runtime (`sian-rt`):** Pure Rust binary loader & SIMD-friendly inference (`2–4e-6` FP32 parity, `0.99993+` INT8 cosine similarity vs PyTorch).

## Model Variants (`.sian` INT8 Binaries)

| Checkpoint | Variant | Depth | Params | INT8 Size | Unseen `H1` F1 | Safety F1 (`FNR@0.3`) | Masked-Icon `H3` | CPU Incr 10% (`4T`) | CPU Fast Exit (`4T`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `a0_small_int8.sian` | Pure SIAN | 12 | `2.31M` | `2.29 MB` | `47.8%` | `67.1%` (`19.2%`) | `63.8%` | `29.4 ms` | **`5.7 ms`** (`L4`) |
| `a0_deep_int8.sian` | Pure SIAN | 24 | `4.29M` | `4.23 MB` | **`52.2%`** | **`68.3%`** (`17.8%`) | **`67.7%`** | `41.9 ms` | `10.6 ms` (`L8`: `72.7%` Safe) |
| `a1_gated_int8.sian` | Gated SIAN | 12 | `3.10M` | `3.05 MB` | `46.9%` | `63.5%` (**`15.2%`**) | `67.2%` | `30.5 ms` | **`5.7 ms`** (`L4`: `65.5%` Safe) |
| `a2_monarch_int8.sian` | Monarch SIAN | 12 | `2.52M` | `2.51 MB` | `49.2%` | `62.3%` (`18.6%`) | `61.7%` | `34.2 ms` | `7.2 ms` (`L4`) |

> **Scope note:** Current v0.1 checkpoints are trained on our procedural unseen-theme desktop transition suite to validate the architecture, SIGReg anti-collapse dynamics, and Rust runtime. Phase 2 scaling onto real multi-OS Playwright/OSWorld/ScreenSpot trajectories is in progress.

## Quick Usage (Python)

```python
import torch
from sian import SianConfig, SianEncoder

cfg = SianConfig.a1_gated()
enc = SianEncoder(cfg).eval()

frame = torch.rand(1, 3, 288, 512)
roi = torch.rand(1, 1, 3, 128, 128)
roi_box = torch.tensor([[[0.20, 0.25, 0.45, 0.69]]])

# Cold encode + populate L2 clean-tile cache
out, cache = enc.forward_incremental(frame, roi_crops=roi, roi_boxes=roi_box)

# Fast 4-layer Matryoshka watchdog exit on 10% dirty frame
dirty_mask = torch.zeros(1, 144, dtype=torch.bool)
dirty_mask[:, :14] = True
fast_out, cache = enc.forward_incremental(frame, dirty_mask=dirty_mask, cache=cache, exit_depth=4)
```

## Citation

```bibtex
@misc{emery2026sian,
  title  = {SIAN: Simple Image Attention Networks for Sub-15 ms Self-Supervised Local Screen Perception},
  author = {Cameron Emery and osailabs Research},
  year   = {2026},
  url    = {https://github.com/osailabs/SIAN}
}
```
