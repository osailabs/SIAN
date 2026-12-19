"""Tests for H1/H2/H3/H4 GUI heads and synthetic desktop transition dataset."""

import torch

from sian import GuiHeadConfig, SianConfig, SianEncoder
from sian.gui import SianGuiSuite, SyntheticDesktopDataset, format_needle_visual_tags
from sian.gui.synth_env import ICON_ROLES, ROLE_TO_ID


def test_synthetic_dataset_splits_and_icon_role_masking():
    ds_train = SyntheticDesktopDataset(num_samples=8, split="train", mask_icon_roles=True, seed=1)
    ds_test = SyntheticDesktopDataset(num_samples=8, split="test", mask_icon_roles=True, seed=1)

    s = ds_train[0]
    assert s.frame_t.shape == (3, 288, 512)
    assert s.roi_crop_t.shape == (1, 3, 128, 128)
    assert s.dirty_mask.shape == (144,)
    assert s.cand_boxes.shape == (16, 4)
    assert s.instruction_embed.shape == (256,)

    # Ensure icon roles are hidden behind generic "button" role when mask_icon_roles=True
    icon_ids = {ROLE_TO_ID[name] for name in ICON_ROLES}
    for i in range(8):
        roles = set(ds_test[i].cand_roles.tolist())
        assert roles.isdisjoint(icon_ids), "Icon roles leaked into candidate metadata!"


def test_gui_heads_end_to_end_and_h4_tags():
    cfg = SianConfig.a1_gated()
    gui_cfg = GuiHeadConfig()
    enc = SianEncoder(cfg)
    suite = SianGuiSuite(cfg, gui_cfg)

    ds = SyntheticDesktopDataset(num_samples=2, split="train", seed=99)
    samples = [ds[0], ds[1]]

    frame_t = torch.stack([s.frame_t for s in samples])
    frame_t1 = torch.stack([s.frame_t1 for s in samples])
    roi_t = torch.stack([s.roi_crop_t for s in samples])
    box_t = torch.stack([s.roi_box_t for s in samples])
    roi_t1 = torch.stack([s.roi_crop_t1 for s in samples])
    box_t1 = torch.stack([s.roi_box_t1 for s in samples])
    dirty = torch.stack([s.dirty_mask for s in samples])
    act_type = torch.stack([s.action_type for s in samples])
    act_vec = torch.stack([s.action_vec for s in samples])
    cand_boxes = torch.stack([s.cand_boxes for s in samples])
    cand_roles = torch.stack([s.cand_roles for s in samples])
    cand_acts = torch.stack([s.cand_action_types for s in samples])
    cand_valid = torch.stack([s.cand_valid_mask for s in samples])
    inst = torch.stack([s.instruction_embed for s in samples])

    out_t = enc(frame_t, roi_crops=roi_t, roi_boxes=box_t)
    out_t1 = enc(frame_t1, roi_crops=roi_t1, roi_boxes=box_t1)

    # H1 (pure pixels: dom_meta=None)
    h1_t = suite.h1(out_t, dom_meta=None)
    h1_t1 = suite.h1(out_t1, dom_meta=None)
    assert h1_t.flag_probs.shape == (2, 10)
    assert h1_t.app_probs.shape == (2, 10)

    # Latency-hidden P_dyn + H2
    pred_dyn = suite.dynamics_predictor(
        all_tokens=out_t.all_tokens,
        coords=out_t.coords,
        is_spatial=out_t.is_spatial,
        n_reg=cfg.num_registers,
        n_global=cfg.num_global_tiles,
        action_type=act_type,
        action_vec=act_vec,
    )
    h2 = suite.h2(out_t, pred_dyn, out_t1, h1_t.flag_probs, h1_t1.flag_probs, dirty.float().mean(dim=-1))
    assert h2.probs.shape == (2, 5)

    # H3 single-pass batched candidate scorer
    h3 = suite.h3(out_t, inst, cand_boxes, cand_roles, cand_acts, cand_valid_mask=cand_valid)
    assert h3.scores.shape == (2, 16)
    assert h3.should_escalate.dtype == torch.bool

    # H4 compact visual tag bridge for Needle / SAN
    tag = format_needle_visual_tags(h1_t1, h2, gui_cfg, batch_idx=0)
    assert tag.startswith("[VIS app=") and "last_verify=" in tag and tag.endswith("]")
