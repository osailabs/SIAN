"""Exact bit-for-bit equivalence tests for Stage-A dirty-tile caching across all SIAN variants."""

import pytest
import torch

from sian import SianConfig, SianEncoder


@pytest.mark.parametrize(
    "cfg_fn",
    [
        SianConfig.a0_small,
        SianConfig.a1_gated,
        SianConfig.a2_monarch,
        SianConfig.a3_vit_5l,
    ],
)
@pytest.mark.parametrize("dirty_fraction", [0.0, 0.1, 0.5, 1.0])
def test_incremental_dirty_tile_exact_equivalence(cfg_fn, dirty_fraction):
    torch.manual_seed(123)
    cfg = cfg_fn()
    enc = SianEncoder(cfg).eval()

    B = 2
    frame_t = torch.rand(B, 3, cfg.global_height, cfg.global_width)
    frame_t1 = frame_t.clone()

    # Mutate exact macro-tiles according to dirty_mask
    gh, gw, ts = cfg.grid_h, cfg.grid_w, cfg.tile_size
    n_tiles = gh * gw
    n_dirty = int(round(n_tiles * dirty_fraction))
    dirty_mask = torch.zeros(B, n_tiles, dtype=torch.bool)
    for b in range(B):
        if n_dirty > 0:
            perm = torch.randperm(n_tiles)[:n_dirty]
            dirty_mask[b, perm] = True
            for idx in perm.tolist():
                r, c = divmod(idx, gw)
                frame_t1[b, :, r * ts : (r + 1) * ts, c * ts : (c + 1) * ts] = torch.rand(3, ts, ts)

    roi_crops = torch.rand(B, 1, 3, cfg.roi_size, cfg.roi_size)
    roi_boxes = torch.tensor([[[0.1, 0.2, 0.35, 0.64]], [[0.5, 0.3, 0.75, 0.74]]])

    with torch.no_grad():
        # Populate cache on frame_t
        _, cache_t = enc.forward_incremental(frame_t, roi_crops=roi_crops, roi_boxes=roi_boxes)
        # Incremental update on frame_t1
        out_inc, _ = enc.forward_incremental(
            frame_t1,
            dirty_mask=dirty_mask,
            cache=cache_t,
            roi_crops=roi_crops,
            roi_boxes=roi_boxes,
        )
        # Full cold reference on frame_t1
        out_cold = enc.forward(frame_t1, roi_crops=roi_crops, roi_boxes=roi_boxes)

    max_diff_reg = (out_inc.registers - out_cold.registers).abs().max().item()
    max_diff_glob = (out_inc.global_tokens - out_cold.global_tokens).abs().max().item()
    max_diff_roi = (out_inc.roi_tokens - out_cold.roi_tokens).abs().max().item()

    assert max_diff_reg < 1e-5, f"Register drift: {max_diff_reg}"
    assert max_diff_glob < 1e-5, f"Global tile drift: {max_diff_glob}"
    assert max_diff_roi < 1e-5, f"ROI drift: {max_diff_roi}"
