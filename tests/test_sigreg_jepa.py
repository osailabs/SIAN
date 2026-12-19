"""Tests for SIGReg anti-collapse, UI-edge-biased masking, and LeJEPA pretraining step."""

import torch

from sian import JepaConfig, SianConfig
from sian.jepa import (
    SIGRegLoss,
    SianJepaPretrainer,
    compute_tile_edge_energy,
    representation_diagnostics,
    sample_ui_block_masks,
)


def test_sigreg_distinguishes_isotropic_from_collapsed():
    torch.manual_seed(0)
    sigreg = SIGRegLoss(num_slices=512, num_knots=17, t_max=3.0)

    z_iso = torch.randn(512, 256)
    z_collapsed = torch.ones(512, 256) * 0.5 + torch.randn(512, 256) * 1e-3
    # Rank-1 correlated collapse
    v = torch.randn(512, 1)
    u = torch.randn(1, 256)
    z_rank1 = v @ u

    loss_iso = sigreg(z_iso).item()
    loss_collapsed = sigreg(z_collapsed).item()
    loss_rank1 = sigreg(z_rank1).item()

    assert loss_collapsed > loss_iso * 20.0, f"collapsed={loss_collapsed}, iso={loss_iso}"
    assert loss_rank1 > loss_iso * 5.0, f"rank1={loss_rank1}, iso={loss_iso}"

    diag_iso = representation_diagnostics(z_iso)
    diag_rank1 = representation_diagnostics(z_rank1)
    assert diag_iso["effective_rank"] > 180.0
    assert diag_rank1["effective_rank"] < 2.0


def test_ui_edge_biased_masking_prefers_dense_ui_regions():
    torch.manual_seed(7)
    # Build frame with flat left half and crisp UI checkerboard lines on right half
    frame = torch.full((8, 3, 288, 512), 0.2)
    frame[:, :, ::4, 256:] = 0.9
    frame[:, :, :, 256::4] = 0.9

    energy = compute_tile_edge_energy(frame)
    # Right-half tile columns (cols 8..15) should carry almost all edge energy
    energy_grid = energy.reshape(8, 9, 16)
    assert energy_grid[:, :, 8:].mean() > energy_grid[:, :, :8].mean() * 10.0

    keep_idx, mask_idx = sample_ui_block_masks(frame, mask_ratio=0.5, edge_bias_strength=3.0)
    assert keep_idx.shape == (8, 72)
    assert mask_idx.shape == (8, 72)
    # Right-half columns should be masked more often than flat left-half columns
    masked_cols = mask_idx % 16
    right_frac = (masked_cols >= 8).float().mean().item()
    assert right_frac > 0.60, f"Expected edge-biased right_frac > 0.60, got {right_frac}"


def test_lejepa_pretrainer_forward_backward():
    cfg = SianConfig.a2_monarch()
    jcfg = JepaConfig(sigreg_slices=64)
    trainer = SianJepaPretrainer(cfg, jcfg)

    B = 4
    frames_t = torch.rand(B, 3, cfg.global_height, cfg.global_width)
    frames_t1 = frames_t.clone()
    frames_t1[:, :, 32:96, 64:160] = torch.rand(B, 3, 64, 96)
    dirty = torch.zeros(B, cfg.num_global_tiles, dtype=torch.bool)
    dirty[:, 18:24] = True
    action_type = torch.randint(0, 12, (B,))
    action_vec = torch.rand(B, 6)

    out = trainer(
        frames_t=frames_t,
        frames_t1=frames_t1,
        action_type=action_type,
        action_vec=action_vec,
        dirty_mask=dirty,
        compute_diagnostics=True,
    )
    assert torch.isfinite(out.total_loss)
    out.total_loss.backward()
    assert out.diagnostics["effective_rank"] > 1.0
