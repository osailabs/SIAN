"""Sketched Isotropic Gaussian Regularization (SIGReg) via the Epps-Pulley test.

Based on Balestriero & LeCun (Nov 2025), "LeJEPA: Provable and Scalable Self-Supervised
Learning Without the Heuristics". Enforces N(0, I_d) embedding geometry in O(B * M * K)
time without momentum teachers, stop-gradients, or covariance matrix inversion.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn


def _gather_with_grad(z: torch.Tensor) -> torch.Tensor:
    """All-gather embeddings across DDP ranks while preserving local gradients."""
    if not (dist.is_available() and dist.is_initialized()):
        return z
    world_size = dist.get_world_size()
    if world_size <= 1:
        return z
    gathered = [torch.zeros_like(z) for _ in range(world_size)]
    dist.all_gather(gathered, z.detach())
    gathered[dist.get_rank()] = z
    return torch.cat(gathered, dim=0)


class SIGRegLoss(nn.Module):
    """Linear-time Epps-Pulley characteristic-function normality test over random 1D slices.

    Supports an optional FIFO embedding queue (`queue_size > 0`) so micro-batch training
    on consumer GPUs (e.g., B=16 on 8-12 GB VRAM) still evaluates the Epps-Pulley test
    with >= 256 samples across D=256 dimensions without rank-starving the statistical test.
    """

    def __init__(
        self,
        num_slices: int = 512,
        num_knots: int = 17,
        t_max: float = 3.0,
        queue_size: int = 0,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = t_max
        self.queue_size = queue_size

        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / max(num_knots - 1, 1)
        trapz = torch.full_like(t, dt)
        trapz[0] *= 0.5
        trapz[-1] *= 0.5

        phi_gauss = torch.exp(-0.5 * t * t)
        # Gaussian weighting kernel w(t) = exp(-t^2 / 2) times trapezoidal quadrature weights
        # Factor of 2 accounts for symmetric negative half-line (-t_max, 0) since integrand is even
        quad_weights = 2.0 * phi_gauss * trapz

        self.register_buffer("t_grid", t, persistent=False)
        self.register_buffer("phi_gauss", phi_gauss, persistent=False)
        self.register_buffer("quad_weights", quad_weights, persistent=False)
        self._queue: torch.Tensor | None = None

    def _with_queue(self, z_f32: torch.Tensor) -> torch.Tensor:
        if self.queue_size <= 0 or not self.training:
            return z_f32
        B, D = z_f32.shape
        if self._queue is None or self._queue.shape[1] != D or self._queue.device != z_f32.device:
            self._queue = z_f32.detach().clone()
            return z_f32
        z_combined = torch.cat([z_f32, self._queue], dim=0)
        # FIFO update (detached) capped at queue_size
        new_q = torch.cat([z_f32.detach(), self._queue], dim=0)[: self.queue_size]
        self._queue = new_q
        return z_combined

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute SIGReg loss on embeddings z of shape [B, D] (in float32 for trig precision)."""
        z_live = _gather_with_grad(z.float())
        z_f32 = self._with_queue(z_live)
        N, D = z_f32.shape
        if N < 2:
            return z_f32.new_zeros(())

        # Sample M random unit directions on S^{D-1}
        dirs = torch.randn(D, self.num_slices, device=z_f32.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)

        # 1D projections s: [N, M]
        s = z_f32 @ dirs

        t = self.t_grid.to(device=z_f32.device)                # [K]
        phi_gauss = self.phi_gauss.to(device=z_f32.device)     # [K]
        quad_w = self.quad_weights.to(device=z_f32.device)     # [K]

        # Empirical characteristic function on [N, M, K] -> mean across N
        angles = s.unsqueeze(-1) * t                           # [N, M, K]
        ecf_real = angles.cos().mean(dim=0)                    # [M, K]
        ecf_imag = angles.sin().mean(dim=0)                    # [M, K]

        diff_sq = (ecf_real - phi_gauss).square() + ecf_imag.square()
        # Epps-Pulley test statistic scaled by N for batch-size-invariant gradient scale
        stat_per_slice = (diff_sq * quad_w).sum(dim=-1) * N    # [M]
        return stat_per_slice.mean()


@torch.no_grad()
def representation_diagnostics(z: torch.Tensor) -> dict[str, float]:
    """Compute collapse & isotropy diagnostics for a batch of embeddings [B, D]."""
    z_f32 = z.detach().float()
    B, D = z_f32.shape
    z_centered = z_f32 - z_f32.mean(dim=0, keepdim=True)
    std = z_centered.std(dim=0, unbiased=False)

    # Effective rank via spectral entropy of singular values (Roy & Vetterli, 2007)
    sv = torch.linalg.svdvals(z_centered)
    sv_sq = sv.square()
    p = sv_sq / sv_sq.sum().clamp_min(1e-12)
    entropy = -(p * p.clamp_min(1e-12).log()).sum()
    eff_rank = float(entropy.exp().item())

    # Off-diagonal covariance RMS (0.0 for ideal isotropic N(0, I))
    cov = (z_centered.T @ z_centered) / max(B, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    off_diag_rms = float(off_diag.square().mean().sqrt().item())

    return {
        "effective_rank": eff_rank,
        "effective_rank_ratio": eff_rank / float(min(B, D)),
        "std_mean": float(std.mean().item()),
        "std_min": float(std.min().item()),
        "off_diag_cov_rms": off_diag_rms,
    }
