"""Controlled A0-A3 SIAN + LeJEPA/SIGReg Ablation, Unseen-Theme Eval & Rust CPU Benchmark.

Runs:
  1. Stage-1 self-supervised LeJEPA + SIGReg pretraining on RTX GPU (or CPU fallback)
     across A0 (12L), A0-Deep (24L), A1 (Gated), A2 (Monarch), A3-5L (ViT), A3-12L (ViT),
     plus an A1 No-SIGReg collapse ablation (lambda = 0.0).
  2. Stage-2 pure-pixel evaluation (dom_meta=None, mask_icon_roles=True) on strictly
     held-out unseen themes & shifted UI layouts:
       - Frozen-backbone probe (measuring raw LeJEPA representation quality)
       - Fine-tuned H1 (10-flag macro-F1, safety-blocker F1/FNR, 10-app accuracy)
       - Fine-tuned H2 (5-class verification + animated-distractor no_op vs pixel-diff baseline)
       - Fine-tuned H3 (visually-grounded candidate Top-1 + icon-only subset Top-1)
       - Matryoshka depth-ladder evaluation (4L / 8L / 12L from a single checkpoint)
  3. Stage-3 `.sian` FP32 & INT8 export + native Rust `sian-rt` parity & CPU latency benchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sian import GuiHeadConfig, JepaConfig, SianConfig, SianEncoder
from sian.export import QuantMode, export_sian_binary
from sian.gui import SianGuiSuite, SyntheticDesktopDataset
from sian.gui.synth_env import FLAG_TO_ID, ROLE_TO_ID, VERIFY_TO_ID
from sian.jepa import SianJepaPretrainer, representation_diagnostics

ROOT = Path(__file__).resolve().parents[1]
RUST_BENCH_BIN = ROOT / "runtime" / "sian-rt" / "target" / "release" / "sian_bench.exe"

SAFETY_FLAG_INDICES = [
    FLAG_TO_ID["login_or_credential"],
    FLAG_TO_ID["captcha_or_mfa"],
    FLAG_TO_ID["uac_elevation"],
]


def materialize_dataset(
    num_samples: int,
    split: str,
    seed: int,
) -> TensorDataset:
    """Pre-render synthetic desktop transitions into contiguous RAM tensors for fast GPU training."""
    ds = SyntheticDesktopDataset(
        num_samples=num_samples,
        split=split,
        num_candidates=16,
        mask_icon_roles=True,
        seed=seed,
    )
    items = [ds[i] for i in range(num_samples)]

    # Track whether the target candidate is an icon-only toolbar button (grounding from pure pixels!)
    # We detect icon-only targets by checking their box size (~18x18 px => norm area < 0.004)
    is_icon_target = []
    for s in items:
        tb = s.cand_boxes[s.target_cand_idx]
        area = float((tb[2] - tb[0]) * (tb[3] - tb[1]))
        is_icon_target.append(area < 0.0045 and int(s.cand_roles[s.target_cand_idx].item()) == ROLE_TO_ID["button"])

    return TensorDataset(
        torch.stack([s.frame_t for s in items]),
        torch.stack([s.frame_t1 for s in items]),
        torch.stack([s.roi_crop_t for s in items]),
        torch.stack([s.roi_box_t for s in items]),
        torch.stack([s.roi_crop_t1 for s in items]),
        torch.stack([s.roi_box_t1 for s in items]),
        torch.stack([s.dirty_mask for s in items]),
        torch.stack([s.action_type for s in items]),
        torch.stack([s.action_vec for s in items]),
        torch.stack([s.h1_flags_t for s in items]),
        torch.stack([s.h1_flags_t1 for s in items]),
        torch.stack([s.app_label for s in items]),
        torch.stack([s.verify_label for s in items]),
        torch.stack([s.cand_boxes for s in items]),
        torch.stack([s.cand_roles for s in items]),
        torch.stack([s.cand_action_types for s in items]),
        torch.stack([s.cand_valid_mask for s in items]),
        torch.stack([s.target_cand_idx for s in items]),
        torch.stack([s.instruction_embed for s in items]),
        torch.tensor(is_icon_target, dtype=torch.bool),
    )


def compute_multilabel_f1(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[float, list[float], list[float]]:
    preds = (probs >= threshold).float()
    tp = (preds * targets).sum(dim=0)
    fp = (preds * (1.0 - targets)).sum(dim=0)
    fn = ((1.0 - preds) * targets).sum(dim=0)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1e-8)
    fnr = fn / (tp + fn).clamp_min(1e-8)
    return float(f1.mean().item()), [float(x) for x in f1.tolist()], [float(x) for x in fnr.tolist()]


def eval_pixel_diff_baseline(test_ds: TensorDataset) -> dict[str, float]:
    """Evaluate a simple pixel-diff threshold baseline on H2 no_op vs non-no_op detection."""
    frame_t = test_ds.tensors[0]
    frame_t1 = test_ds.tensors[1]
    verify_y = test_ds.tensors[12]

    mean_diff = (frame_t1 - frame_t).abs().mean(dim=(1, 2, 3))
    max_tile_diff = (
        (frame_t1 - frame_t)
        .abs()
        .reshape(len(verify_y), 3, 9, 32, 16, 32)
        .mean(dim=(1, 3, 5))
        .amax(dim=(1, 2))
    )
    is_noop = verify_y == VERIFY_TO_ID["no_op"]

    # Find oracle best single threshold on max_tile_diff (generous upper bound for pixel-diff!)
    best_acc = 0.0
    best_noop_acc = 0.0
    for thr in torch.linspace(0.01, 0.25, 49):
        pred_noop = max_tile_diff < thr
        acc = float((pred_noop == is_noop).float().mean().item())
        if acc > best_acc:
            best_acc = acc
            best_noop_acc = float((pred_noop[is_noop]).float().mean().item())

    return {
        "pixel_diff_binary_noop_vs_change_acc": best_acc,
        "pixel_diff_noop_recall": best_noop_acc,
        "pixel_diff_5class_upper_bound": 0.20 + 0.20 * best_acc,  # cannot distinguish modal/loading/error/ok
        "mean_diff_on_noop": float(mean_diff[is_noop].mean().item()),
        "mean_diff_on_ok": float(mean_diff[verify_y == VERIFY_TO_ID["ok_expected"]].mean().item()),
    }


def _set_desktop_friendly_mode(device: torch.device, cpu_threads: int, gpu_mem_frac: float) -> None:
    """Keep host desktop smooth by lowering priority, capping CPU threads & GPU VRAM fraction."""
    torch.set_num_threads(cpu_threads)
    os.environ["RAYON_NUM_THREADS"] = str(cpu_threads)
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    if sys.platform == "win32":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(gpu_mem_frac)


def run_ssl_pretrain(
    name: str,
    cfg: SianConfig,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    sigreg_lambda: float = 0.04,
    step_yield_ms: float = 12.0,
) -> tuple[SianJepaPretrainer, dict[str, Any]]:
    torch.manual_seed(2026)
    jcfg = JepaConfig(
        sigreg_lambda=sigreg_lambda,
        sigreg_slices=256,
        dynamics_beta=1.0,
        dirty_tile_weight=4.0,
    )
    model = SianJepaPretrainer(cfg, jcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.05)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, total_steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    use_amp = device.type == "cuda"

    t_start = time.perf_counter()
    compute_s = 0.0
    total_frames = 0
    last_diag: dict[str, float] = {}
    history: list[dict[str, float]] = []

    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = ep_sp = ep_dy = ep_sr = 0.0
        n_batches = 0
        for batch in train_loader:
            t_b = time.perf_counter()
            ft, ft1, rt, bt, rt1, bt1, dirty, atype, avec = [x.to(device, non_blocking=True) for x in batch[:9]]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(
                    frames_t=ft,
                    frames_t1=ft1,
                    action_type=atype,
                    action_vec=avec,
                    dirty_mask=dirty,
                    roi_crops_t=rt,
                    roi_boxes_t=bt,
                    roi_crops_t1=rt1,
                    roi_boxes_t1=bt1,
                )
            out.total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            compute_s += time.perf_counter() - t_b

            ep_loss += float(out.total_loss.item())
            ep_sp += float(out.spatial_loss.item())
            ep_dy += float(out.dynamics_loss.item())
            ep_sr += float(out.sigreg_loss.item())
            last_diag = out.diagnostics
            total_frames += ft.shape[0] * 2
            n_batches += 1
            if step_yield_ms > 0:
                time.sleep(step_yield_ms / 1000.0)

        if ep in (1, epochs // 2, epochs):
            history.append(
                {
                    "epoch": ep,
                    "loss": ep_loss / n_batches,
                    "spatial": ep_sp / n_batches,
                    "dynamics": ep_dy / n_batches,
                    "sigreg": ep_sr / n_batches,
                    "eff_rank": last_diag.get("effective_rank", 0.0),
                    "std_mean": last_diag.get("std_mean", 0.0),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start

    # Final full-batch representation diagnostics on pooled global & spatial tile embeddings
    model.eval()
    all_reps = []
    all_tiles = []
    with torch.no_grad():
        for batch in train_loader:
            ft, rt, bt = batch[0].to(device), batch[2].to(device), batch[3].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                enc = model.encoder(ft, roi_crops=rt, roi_boxes=bt)
            rep = 0.5 * (enc.registers[:, 0] + enc.global_tokens.mean(dim=1))
            all_reps.append(rep.float().cpu())
            all_tiles.append(enc.global_tokens[:, ::6].reshape(-1, cfg.dim).float().cpu())
            if sum(x.shape[0] for x in all_reps) >= 384:
                break
    final_diag = representation_diagnostics(torch.cat(all_reps, dim=0)[:384])
    tile_diag = representation_diagnostics(torch.cat(all_tiles, dim=0)[:1024])
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stats = {
        "ssl_elapsed_s": round(elapsed, 2),
        "ssl_compute_s": round(compute_s, 2),
        "ssl_frames_per_sec": round(total_frames / max(compute_s, 1e-6), 1),
        "ssl_final_spatial_loss": round(history[-1]["spatial"], 4),
        "ssl_final_dynamics_loss": round(history[-1]["dynamics"], 4),
        "ssl_final_sigreg_loss": round(history[-1]["sigreg"], 4),
        "ssl_effective_rank": round(final_diag["effective_rank"], 2),
        "ssl_effective_rank_ratio": round(final_diag["effective_rank_ratio"], 4),
        "ssl_std_mean": round(final_diag["std_mean"], 4),
        "ssl_std_min": round(final_diag["std_min"], 4),
        "ssl_off_diag_cov_rms": round(final_diag["off_diag_cov_rms"], 4),
        "ssl_tile_effective_rank": round(tile_diag["effective_rank"], 2),
        "ssl_tile_std_mean": round(tile_diag["std_mean"], 4),
        "history": history,
    }
    print(
        f"  [SSL {name:12s}] {compute_s:5.1f}s gpu ({stats['ssl_frames_per_sec']:6.0f} img/s) | "
        f"sp={stats['ssl_final_spatial_loss']:.3f} dy={stats['ssl_final_dynamics_loss']:.3f} "
        f"sr={stats['ssl_final_sigreg_loss']:.2f} | img_std={stats['ssl_std_mean']:.3f} "
        f"tile_std={stats['ssl_tile_std_mean']:.3f} tile_rank={stats['ssl_tile_effective_rank']:5.1f}"
    )
    return model, stats


def eval_gui_suite(
    encoder: SianEncoder,
    suite: SianGuiSuite,
    test_loader: DataLoader,
    device: torch.device,
    exit_depth: int | None = None,
) -> dict[str, float]:
    """Evaluate H1, H2, and H3 on strictly held-out unseen-theme test set (pure pixels!)."""
    encoder.eval()
    suite.eval()
    use_amp = device.type == "cuda"

    all_h1_probs, all_h1_tgt = [], []
    all_app_pred, all_app_tgt = [], []
    all_h2_pred, all_h2_tgt = [], []
    all_h3_correct, all_h3_icon_correct = [], []

    with torch.no_grad():
        for batch in test_loader:
            (
                ft, ft1, rt, bt, rt1, bt1, dirty, atype, avec,
                fl_t, fl_t1, app_y, ver_y,
                c_boxes, c_roles, c_acts, c_valid, tgt_c, inst, is_icon,
            ) = [x.to(device, non_blocking=True) for x in batch]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out_t = encoder(ft, roi_crops=rt, roi_boxes=bt, exit_depth=exit_depth)
                out_t1 = encoder(ft1, roi_crops=rt1, roi_boxes=bt1, exit_depth=exit_depth)

                # Pure pixels: dom_meta=None!
                h1_t = suite.h1(out_t, dom_meta=None)
                h1_t1 = suite.h1(out_t1, dom_meta=None)

                pred_dyn = suite.dynamics_predictor(
                    all_tokens=out_t.all_tokens,
                    coords=out_t.coords,
                    is_spatial=out_t.is_spatial,
                    n_reg=encoder.cfg.num_registers,
                    n_global=encoder.cfg.num_global_tiles,
                    action_type=atype,
                    action_vec=avec,
                )
                h2 = suite.h2(out_t, pred_dyn, out_t1, h1_t.flag_probs, h1_t1.flag_probs, dirty.float().mean(dim=-1))
                h3 = suite.h3(out_t, inst, c_boxes, c_roles, c_acts, cand_valid_mask=c_valid)

            all_h1_probs.append(h1_t.flag_probs.float().cpu())
            all_h1_tgt.append(fl_t.float().cpu())
            all_app_pred.append(h1_t.app_probs.argmax(dim=-1).cpu())
            all_app_tgt.append(app_y.cpu())
            all_h2_pred.append(h2.pred_class.cpu())
            all_h2_tgt.append(ver_y.cpu())

            h3_ok = (h3.best_idx == tgt_c).cpu()
            all_h3_correct.append(h3_ok)
            if is_icon.any():
                all_h3_icon_correct.append(h3_ok[is_icon.cpu()])

    h1_probs = torch.cat(all_h1_probs, dim=0)
    h1_tgt = torch.cat(all_h1_tgt, dim=0)
    app_pred = torch.cat(all_app_pred, dim=0)
    app_tgt = torch.cat(all_app_tgt, dim=0)
    h2_pred = torch.cat(all_h2_pred, dim=0)
    h2_tgt = torch.cat(all_h2_tgt, dim=0)
    h3_ok = torch.cat(all_h3_correct, dim=0)
    h3_icon_ok = torch.cat(all_h3_icon_correct, dim=0) if all_h3_icon_correct else torch.tensor([0.0])

    macro_f1, per_flag_f1, per_flag_fnr = compute_multilabel_f1(h1_probs, h1_tgt, threshold=0.5)
    _, _, per_flag_fnr_safe = compute_multilabel_f1(h1_probs, h1_tgt, threshold=0.30)

    safety_f1 = float(np.mean([per_flag_f1[i] for i in SAFETY_FLAG_INDICES]))
    safety_fnr_50 = float(np.mean([per_flag_fnr[i] for i in SAFETY_FLAG_INDICES]))
    safety_fnr_30 = float(np.mean([per_flag_fnr_safe[i] for i in SAFETY_FLAG_INDICES]))

    noop_mask = h2_tgt == VERIFY_TO_ID["no_op"]
    h2_noop_acc = float((h2_pred[noop_mask] == h2_tgt[noop_mask]).float().mean().item())

    return {
        "h1_flag_macro_f1": round(macro_f1, 4),
        "h1_safety_blocker_f1": round(safety_f1, 4),
        "h1_safety_fnr_at_050": round(safety_fnr_50, 4),
        "h1_safety_fnr_at_030": round(safety_fnr_30, 4),
        "h1_app_acc": round(float((app_pred == app_tgt).float().mean().item()), 4),
        "h2_verify_acc": round(float((h2_pred == h2_tgt).float().mean().item()), 4),
        "h2_noop_distractor_acc": round(h2_noop_acc, 4),
        "h3_cand_top1": round(float(h3_ok.float().mean().item()), 4),
        "h3_icon_only_top1": round(float(h3_icon_ok.float().mean().item()), 4),
    }


def train_and_eval_downstream(
    name: str,
    pretrainer: SianJepaPretrainer,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    probe_epochs: int,
    finetune_epochs: int,
    step_yield_ms: float = 12.0,
) -> tuple[SianGuiSuite, dict[str, Any]]:
    """Run (A) Frozen-backbone probe, (B) End-to-end fine-tune, and (C) Ladder exit eval."""
    enc = pretrainer.encoder
    gui_cfg = GuiHeadConfig()
    suite = SianGuiSuite(enc.cfg, gui_cfg, dynamics_predictor=pretrainer.dynamics_predictor).to(device)
    use_amp = device.type == "cuda"

    def _run_epochs(n_epochs: int, freeze_backbone: bool, lr_head: float, lr_enc: float) -> None:
        for p in enc.parameters():
            p.requires_grad = not freeze_backbone
        param_groups = [{"params": suite.parameters(), "lr": lr_head}]
        if not freeze_backbone:
            param_groups.append({"params": enc.parameters(), "lr": lr_enc})
        opt = torch.optim.AdamW(param_groups, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs * len(train_loader)))

        for _ in range(n_epochs):
            enc.train(not freeze_backbone)
            suite.train()
            for batch in train_loader:
                (
                    ft, ft1, rt, bt, rt1, bt1, dirty, atype, avec,
                    fl_t, fl_t1, app_y, ver_y,
                    c_boxes, c_roles, c_acts, c_valid, tgt_c, inst, _,
                ) = [x.to(device, non_blocking=True) for x in batch]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    if freeze_backbone:
                        with torch.no_grad():
                            sa_t = enc.tokenizer(ft, roi_crops=rt, roi_boxes=bt)
                            sa_t1 = enc.tokenizer(ft1, roi_crops=rt1, roi_boxes=bt1, dirty_mask=dirty, cached_global_tokens=sa_t.global_tokens)
                            out_t = enc._run_stage_b(sa_t.global_tokens, sa_t.global_coords, sa_t.roi_tokens, sa_t.roi_coords, return_ladder=True)
                            out_t1 = enc._run_stage_b(sa_t1.global_tokens, sa_t1.global_coords, sa_t1.roi_tokens, sa_t1.roi_coords, return_ladder=True)
                    else:
                        sa_t = enc.tokenizer(ft, roi_crops=rt, roi_boxes=bt)
                        sa_t1 = enc.tokenizer(ft1, roi_crops=rt1, roi_boxes=bt1, dirty_mask=dirty, cached_global_tokens=sa_t.global_tokens)
                        out_t = enc._run_stage_b(sa_t.global_tokens, sa_t.global_coords, sa_t.roi_tokens, sa_t.roi_coords, return_ladder=True)
                        out_t1 = enc._run_stage_b(sa_t1.global_tokens, sa_t1.global_coords, sa_t1.roi_tokens, sa_t1.roi_coords, return_ladder=True)

                    assert out_t.ladder_outputs is not None and out_t1.ladder_outputs is not None
                    # Full exit supervises H1 + H2 + H3; intermediate ladder exits supervise H1 + H3
                    # (keeps peak VRAM < 2 GB and avoids redundant dynamics predictor graphs!)
                    exits = enc.cfg.ladder_exits
                    total_loss = ft.new_zeros(())
                    for ex_l in exits:
                        is_full = ex_l == enc.cfg.depth
                        w_e = 1.0 if is_full else 0.30
                        ot = out_t.ladder_outputs[ex_l]
                        ot1 = out_t1.ladder_outputs[ex_l]

                        h1_t = suite.h1(ot, dom_meta=None)
                        h1_t1 = suite.h1(ot1, dom_meta=None)
                        l_h1 = (
                            F.binary_cross_entropy_with_logits(h1_t.flag_logits, fl_t)
                            + F.binary_cross_entropy_with_logits(h1_t1.flag_logits, fl_t1)
                            + 0.5 * F.cross_entropy(h1_t.app_logits, app_y)
                        )

                        h3 = suite.h3(ot, inst, c_boxes, c_roles, c_acts, cand_valid_mask=c_valid)
                        l_h3 = F.cross_entropy(h3.scores, tgt_c)

                        if is_full:
                            pred_dyn = suite.dynamics_predictor(
                                all_tokens=ot.all_tokens,
                                coords=ot.coords,
                                is_spatial=ot.is_spatial,
                                n_reg=enc.cfg.num_registers,
                                n_global=enc.cfg.num_global_tiles,
                                action_type=atype,
                                action_vec=avec,
                            )
                            h2 = suite.h2(ot, pred_dyn, ot1, h1_t.flag_probs.detach(), h1_t1.flag_probs.detach(), dirty.float().mean(dim=-1))
                            l_h2 = F.cross_entropy(h2.logits, ver_y)
                            total_loss = total_loss + w_e * (l_h1 + l_h2 + l_h3)
                        else:
                            total_loss = total_loss + w_e * (l_h1 + 0.5 * l_h3)

                total_loss.backward()
                nn.utils.clip_grad_norm_(list(suite.parameters()) + list(enc.parameters()), 1.0)
                opt.step()
                sched.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if step_yield_ms > 0:
                    time.sleep(step_yield_ms / 1000.0)

        del opt, sched
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Phase A: Frozen backbone probe (tests pure SSL representation quality!)
    _run_epochs(probe_epochs, freeze_backbone=True, lr_head=2.5e-3, lr_enc=0.0)
    frozen_metrics = eval_gui_suite(enc, suite, test_loader, device)
    print(
        f"  [Frozen {name:10s}] H1_F1={frozen_metrics['h1_flag_macro_f1']:.3f} "
        f"SafeF1={frozen_metrics['h1_safety_blocker_f1']:.3f} App={frozen_metrics['h1_app_acc']:.3f} "
        f"H2={frozen_metrics['h2_verify_acc']:.3f} H3={frozen_metrics['h3_cand_top1']:.3f} "
        f"(Icons={frozen_metrics['h3_icon_only_top1']:.3f})"
    )

    # Phase B: Joint fine-tuning
    _run_epochs(finetune_epochs, freeze_backbone=False, lr_head=1.5e-3, lr_enc=2.5e-4)
    ft_metrics = eval_gui_suite(enc, suite, test_loader, device)
    print(
        f"  [Finetune {name:8s}] H1_F1={ft_metrics['h1_flag_macro_f1']:.3f} "
        f"SafeF1={ft_metrics['h1_safety_blocker_f1']:.3f} (FNR@0.3={ft_metrics['h1_safety_fnr_at_030']:.3f}) "
        f"App={ft_metrics['h1_app_acc']:.3f} H2={ft_metrics['h2_verify_acc']:.3f} "
        f"(NoOp={ft_metrics['h2_noop_distractor_acc']:.3f}) H3={ft_metrics['h3_cand_top1']:.3f} "
        f"(Icons={ft_metrics['h3_icon_only_top1']:.3f})"
    )

    # Phase C: Matryoshka ladder exits
    ladder_metrics: dict[str, dict[str, float]] = {}
    for ex_l in enc.cfg.ladder_exits:
        ladder_metrics[f"L{ex_l}"] = eval_gui_suite(enc, suite, test_loader, device, exit_depth=ex_l)

    return suite, {
        "frozen_probe": frozen_metrics,
        "finetuned": ft_metrics,
        "ladder_exits": ladder_metrics,
    }


def export_and_bench_rust(
    name: str,
    encoder: SianEncoder,
    out_dir: Path,
    bench_iters: int = 15,
) -> dict[str, Any]:
    """Export FP32 & INT8 `.sian` binaries and benchmark native Rust `sian-rt` CPU latency + parity."""
    enc_cpu = encoder.cpu().eval()
    fp32_path = out_dir / f"{name}_fp32.sian"
    int8_path = out_dir / f"{name}_int8.sian"

    info_fp32 = export_sian_binary(enc_cpu, fp32_path, quant=QuantMode.FP32)
    info_int8 = export_sian_binary(enc_cpu, int8_path, quant=QuantMode.INT8)

    result: dict[str, Any] = {
        "fp32_mb": round(info_fp32["total_mb"], 3),
        "int8_mb": round(info_int8["total_mb"], 3),
    }

    if not RUST_BENCH_BIN.exists():
        return result

    # Verify cross-language numerical parity on a deterministic frame
    torch.manual_seed(777)
    cfg = enc_cpu.cfg
    frame = torch.rand(1, 3, cfg.global_height, cfg.global_width)
    roi = torch.rand(1, 1, 3, cfg.roi_size, cfg.roi_size)
    box = torch.tensor([[[0.20, 0.25, 0.45, 0.69]]], dtype=torch.float32)
    with torch.no_grad():
        ref = enc_cpu(frame, roi_crops=roi, roi_boxes=box).all_tokens.squeeze(0).contiguous()

    f_bin = out_dir / f"{name}_frame.f32"
    r_bin = out_dir / f"{name}_roi.f32"
    o_bin = out_dir / f"{name}_ref.f32"
    frame.squeeze(0).numpy().astype("<f4").tofile(f_bin)
    roi.squeeze(0).squeeze(0).numpy().astype("<f4").tofile(r_bin)
    ref.numpy().astype("<f4").tofile(o_bin)

    p_fp32 = subprocess.run(
        [str(RUST_BENCH_BIN), str(fp32_path), "--verify", str(f_bin), str(r_bin), str(o_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    p_int8 = subprocess.run(
        [str(RUST_BENCH_BIN), str(int8_path), "--verify", str(f_bin), str(r_bin), str(o_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    b_int8 = subprocess.run(
        [str(RUST_BENCH_BIN), str(int8_path), "--iters", str(bench_iters)],
        check=True,
        capture_output=True,
        text=True,
    )

    result["parity_fp32"] = json.loads(p_fp32.stdout.strip())
    result["parity_int8"] = json.loads(p_int8.stdout.strip())
    result["cpu_bench"] = json.loads(b_int8.stdout.strip())

    cb = result["cpu_bench"]
    print(
        f"  [Rust CPU {name:8s}] {result['int8_mb']:.2f} MB INT8 (cos={result['parity_int8']['cosine_sim']:.4f}, "
        f"fp32_err={result['parity_fp32']['max_abs_err']:.1e}) | "
        f"cold={cb['cold_full_p50_ms']:.1f}ms | incr10={cb['incr10_full_p50_ms']:.1f}ms | "
        f"L{cb['incr10_fast_exit']}={cb['incr10_fast_p50_ms']:.1f}ms"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled SIAN A0-A3 ablation & CPU benchmark")
    parser.add_argument("--train-samples", type=int, default=1024)
    parser.add_argument("--test-samples", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ssl-epochs", type=int, default=14)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--bench-iters", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--gpu-mem-frac", type=float, default=0.45)
    parser.add_argument("--step-yield-ms", type=float, default=12.0)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "ablation_v1"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _set_desktop_friendly_mode(device, cpu_threads=args.cpu_threads, gpu_mem_frac=args.gpu_mem_frac)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"=== SIAN Controlled A0-A3 Ablation (desktop-friendly: threads={args.cpu_threads}, "
        f"vram_cap={int(args.gpu_mem_frac*100)}%, yield={args.step_yield_ms}ms) on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ==="
    )

    t0 = time.perf_counter()
    print(f"Materializing synthetic desktop dataset (train={args.train_samples}, unseen-theme test={args.test_samples})...")
    train_ds = materialize_dataset(args.train_samples, split="train", seed=100)
    test_ds = materialize_dataset(args.test_samples, split="test", seed=9000)
    print(f"Dataset ready in {time.perf_counter() - t0:.1f}s.")

    pixel_diff_base = eval_pixel_diff_baseline(test_ds)
    print(f"Pixel-Diff Heuristic Baseline (on unseen test): {pixel_diff_base}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    experiments: list[tuple[str, SianConfig, float]] = [
        ("a0_small", SianConfig.a0_small(), 0.12),
        ("a0_deep", SianConfig.a0_deep(), 0.12),
        ("a1_gated", SianConfig.a1_gated(), 0.12),
        ("a2_monarch", SianConfig.a2_monarch(), 0.12),
        ("a3_vit_5l", SianConfig.a3_vit_5l(), 0.12),
        ("a3_vit_12l", SianConfig.a3_vit_12l(), 0.12),
        ("a1_no_sigreg", SianConfig.a1_gated(), 0.00),
    ]

    all_results: dict[str, Any] = {
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "cpu_threads_used": args.cpu_threads,
        },
        "args": vars(args),
        "pixel_diff_baseline": pixel_diff_base,
        "models": {},
    }

    for name, cfg, sigreg_lam in experiments:
        print(f"\n--- Running {name} (variant={cfg.variant.value}, depth={cfg.depth}, sigreg_lambda={sigreg_lam}) ---")
        pretrainer, ssl_stats = run_ssl_pretrain(
            name=name,
            cfg=cfg,
            train_loader=train_loader,
            device=device,
            epochs=args.ssl_epochs,
            sigreg_lambda=sigreg_lam,
            step_yield_ms=args.step_yield_ms,
        )
        param_counts = pretrainer.encoder.count_parameters()
        _, eval_stats = train_and_eval_downstream(
            name=name,
            pretrainer=pretrainer,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            probe_epochs=args.probe_epochs,
            finetune_epochs=args.finetune_epochs,
            step_yield_ms=args.step_yield_ms,
        )
        rust_stats = (
            export_and_bench_rust(name, pretrainer.encoder, out_dir, bench_iters=args.bench_iters)
            if sigreg_lam > 0.0
            else {}
        )

        all_results["models"][name] = {
            "config": {
                "variant": cfg.variant.value,
                "dim": cfg.dim,
                "depth": cfg.depth,
                "num_heads": cfg.num_heads,
                "num_kv_heads": cfg.num_kv_heads,
                "ladder_exits": list(cfg.ladder_exits),
                "sigreg_lambda": sigreg_lam,
            },
            "params": param_counts,
            "ssl": ssl_stats,
            "eval": eval_stats,
            "runtime": rust_stats,
        }
        # Save incremental checkpoint of results after every model & free GPU cache cleanly
        (out_dir / "ablation_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        del pretrainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nSaved full ablation report to: {out_dir / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
