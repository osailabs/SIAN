"""Unit tests for core SIAN operators: ZeroCenteredRMSNorm, 2D Axial RoPE, MonarchLinear."""

import torch

from sian.ops import Continuous2DAxialRoPE, MonarchLinear, MonarchMicroMLP, RMSNorm2d, ZeroCenteredRMSNorm


def test_zero_centered_rmsnorm_init_and_scale():
    norm = ZeroCenteredRMSNorm(256)
    x = torch.randn(4, 16, 256) * 5.0
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)

    norm2d = RMSNorm2d(48)
    feat = torch.randn(2, 48, 8, 8) * 3.0
    y2 = norm2d(feat)
    rms2 = y2.pow(2).mean(dim=1).sqrt()
    assert torch.allclose(rms2, torch.ones_like(rms2), atol=1e-4)


def test_continuous_2d_rope_relative_invariance_and_registers():
    rope = Continuous2DAxialRoPE(head_dim=32, theta=100.0, coord_scale=32.0)
    q = torch.randn(1, 4, 2, 32)
    k = torch.randn(1, 4, 2, 32)

    # Shifted pair with identical relative offset (du, dv)
    c1 = torch.tensor([[[0.20, 0.30], [0.55, 0.70]]])
    c2 = torch.tensor([[[0.35, 0.40], [0.70, 0.80]]])  # shifted by (+0.15, +0.10)

    cos1, sin1 = rope.compute_cos_sin(c1)
    cos2, sin2 = rope.compute_cos_sin(c2)

    dot1 = (rope.apply_rotary(q[:, :, :1], cos1[:, :, :1], sin1[:, :, :1]) *
            rope.apply_rotary(k[:, :, 1:], cos1[:, :, 1:], sin1[:, :, 1:])).sum(dim=-1)
    dot2 = (rope.apply_rotary(q[:, :, :1], cos2[:, :, :1], sin2[:, :, :1]) *
            rope.apply_rotary(k[:, :, 1:], cos2[:, :, 1:], sin2[:, :, 1:])).sum(dim=-1)
    assert torch.allclose(dot1, dot2, atol=1e-5)

    # Non-spatial register tokens must receive exact identity rotation
    is_spatial = torch.tensor([[False, True]])
    cos_r, sin_r = rope.compute_cos_sin(c1, is_spatial=is_spatial)
    rot_q = rope.apply_rotary(q, cos_r, sin_r)
    assert torch.allclose(rot_q[:, :, 0], q[:, :, 0], atol=1e-6)


def test_monarch_linear_exactness_and_compression():
    for dim, b in [(256, 16), (384, 16)]:
        m = MonarchLinear(dim, block_size=b)
        x = torch.randn(3, 10, dim)
        y_fast = m(x)
        W_dense = m.to_dense_matrix()
        y_dense = x @ W_dense.T
        assert torch.allclose(y_fast, y_dense, atol=1e-5)

    m256 = MonarchLinear(256, block_size=16)
    assert sum(p.numel() for p in m256.parameters()) == 8192  # 8x smaller than 65,536

    mlp = MonarchMicroMLP(256, block_size=16)
    assert sum(p.numel() for p in mlp.parameters()) == 16384  # ~32x smaller than 4x SwiGLU
    out = mlp(torch.randn(2, 8, 256))
    assert out.shape == (2, 8, 256)
