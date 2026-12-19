"""UI-edge-biased spatial block masking for desktop JEPA pretraining."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_tile_edge_energy(
    global_frames: torch.Tensor,
    grid_h: int = 9,
    grid_w: int = 16,
    tile_size: int = 32,
) -> torch.Tensor:
    """Compute per-macro-tile Sobel gradient energy [B, grid_h * grid_w] in [0, 1].

    Biases JEPA spatial masking toward dense UI chrome (buttons, text, toolbars, modals)
    rather than wasting pretraining steps predicting flat desktop wallpaper.
    """
    # Luminance conversion [B, 1, H, W]
    luma = (
        0.299 * global_frames[:, 0:1]
        + 0.587 * global_frames[:, 1:2]
        + 0.114 * global_frames[:, 2:3]
    ).float()

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=luma.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)

    gx = F.conv2d(luma, kx, padding=1)
    gy = F.conv2d(luma, ky, padding=1)
    mag = (gx.square() + gy.square() + 1e-8).sqrt()

    # Pool over each 32x32 macro-tile -> [B, 1, grid_h, grid_w]
    energy = F.avg_pool2d(mag, kernel_size=tile_size, stride=tile_size).flatten(1)
    max_e = energy.amax(dim=1, keepdim=True).clamp_min(1e-6)
    return energy / max_e


@torch.no_grad()
def sample_ui_block_masks(
    global_frames: torch.Tensor,
    grid_h: int = 9,
    grid_w: int = 16,
    tile_size: int = 32,
    mask_ratio: float = 0.50,
    num_blocks: int = 4,
    edge_bias_strength: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample fixed-size visible and masked tile index tensors across a batch.

    Returns:
        keep_indices: LongTensor [B, K_vis] sorted indices of visible context tiles
        mask_indices: LongTensor [B, K_mask] sorted indices of masked target tiles
    """
    B = global_frames.shape[0]
    device = global_frames.device
    num_tiles = grid_h * grid_w
    k_mask = max(1, min(num_tiles - 1, int(round(num_tiles * mask_ratio))))
    k_vis = num_tiles - k_mask

    energy = compute_tile_edge_energy(global_frames, grid_h=grid_h, grid_w=grid_w, tile_size=tile_size)
    # Build smooth spatial block mask scores by placing edge-biased rectangular blocks
    scores = torch.rand(B, num_tiles, device=device) * 0.25 + energy * (0.15 * edge_bias_strength)
    block_scores = torch.zeros(B, grid_h, grid_w, device=device)

    probs = (1.0 + edge_bias_strength * energy).clamp_min(1e-4)
    probs = probs / probs.sum(dim=1, keepdim=True)

    for _ in range(num_blocks):
        centers = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]
        cy = centers // grid_w
        cx = centers % grid_w
        bh = torch.randint(2, max(3, grid_h // 2 + 1), (B,), device=device)
        bw = torch.randint(2, max(3, grid_w // 2 + 1), (B,), device=device)

        ys = torch.arange(grid_h, device=device).view(1, grid_h, 1)
        xs = torch.arange(grid_w, device=device).view(1, 1, grid_w)
        y0 = (cy - bh // 2).clamp(0, grid_h - 1).view(B, 1, 1)
        y1 = (y0.squeeze(-1).squeeze(-1) + bh).clamp(1, grid_h).view(B, 1, 1)
        x0 = (cx - bw // 2).clamp(0, grid_w - 1).view(B, 1, 1)
        x1 = (x0.squeeze(-1).squeeze(-1) + bw).clamp(1, grid_w).view(B, 1, 1)

        in_block = (ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1)
        block_scores = block_scores + in_block.float()

    total_scores = scores + block_scores.flatten(1)
    order = torch.argsort(total_scores, dim=1, descending=True)
    mask_indices = torch.sort(order[:, :k_mask], dim=1).values
    keep_indices = torch.sort(order[:, k_mask:], dim=1).values
    assert keep_indices.shape[1] == k_vis
    return keep_indices, mask_indices
