"""Tests for the A0-A3 ablation ladder: parameter counts, gradient flow, and Matryoshka exits."""

import pytest
import torch

from sian import SianConfig, SianEncoder


@pytest.mark.parametrize(
    "cfg_fn,expected_min,expected_max",
    [
        (SianConfig.a0_small, 2_200_000, 2_500_000),
        (SianConfig.a0_deep, 4_100_000, 4_550_000),
        (SianConfig.a1_gated, 2_950_000, 3_300_000),
        (SianConfig.a2_monarch, 2_400_000, 2_700_000),
        (SianConfig.a3_vit_5l, 4_150_000, 4_450_000),
        (SianConfig.a3_vit_12l, 9_600_000, 10_100_000),
    ],
)
def test_ablation_parameter_budgets_and_gradients(cfg_fn, expected_min, expected_max):
    cfg = cfg_fn()
    enc = SianEncoder(cfg)
    counts = enc.count_parameters()
    assert expected_min <= counts["total"] <= expected_max, f"{cfg.variant}: {counts}"

    # Verify gradient flow across all parameters via laddered forward
    x = torch.rand(2, 3, cfg.global_height, cfg.global_width)
    roi = torch.rand(2, 1, 3, cfg.roi_size, cfg.roi_size)
    boxes = torch.tensor([[[0.1, 0.1, 0.35, 0.54]], [[0.4, 0.2, 0.65, 0.64]]])
    out = enc(x, roi_crops=roi, roi_boxes=boxes, return_ladder=True)
    assert out.ladder_outputs is not None

    loss = sum(o.all_tokens.square().mean() for o in out.ladder_outputs.values())
    loss.backward()

    for name, p in enc.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


def test_matryoshka_ladder_exit_consistency():
    cfg = SianConfig.a1_gated()
    enc = SianEncoder(cfg).eval()
    x = torch.rand(2, 3, cfg.global_height, cfg.global_width)

    with torch.no_grad():
        full = enc(x, return_ladder=True)
        assert full.ladder_outputs is not None
        for exit_l in cfg.ladder_exits:
            sliced = enc(x, exit_depth=exit_l)
            assert torch.allclose(full.ladder_outputs[exit_l].all_tokens, sliced.all_tokens, atol=1e-5)
