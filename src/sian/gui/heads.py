"""Zero-decode downstream heads (H1-H4) built over SIAN latents."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sian.config import GuiHeadConfig, SianConfig
from sian.jepa.predictors import ActionDynamicsPredictor, DynamicsPrediction
from sian.models.sian import SianOutput
from sian.ops.norms import ZeroCenteredRMSNorm


@dataclass
class ScreenStateOutput:
    """Calibrated output of H1 Screen-State & Safety Blocker Classifier."""

    flag_logits: torch.Tensor   # [B, 10]
    flag_probs: torch.Tensor    # [B, 10] sigmoid calibrated
    app_logits: torch.Tensor    # [B, 10]
    app_probs: torch.Tensor     # [B, 10] softmax calibrated


class ScreenStateHead(nn.Module):
    """H1: Calibrated multi-label screen-state, safety-blocker & app-archetype head (<0.2 ms)."""

    def __init__(self, enc_cfg: SianConfig, gui_cfg: GuiHeadConfig | None = None) -> None:
        super().__init__()
        self.gui_cfg = gui_cfg or GuiHeadConfig()
        d = enc_cfg.dim

        self.dom_proj = nn.Linear(self.gui_cfg.dom_meta_dim, self.gui_cfg.dom_meta_proj_dim)
        # Concatenate [REG_STATE, REG_LAYOUT, mean(global_tokens), max(global_tokens)] + dom_feat
        in_dim = 4 * d + self.gui_cfg.dom_meta_proj_dim

        self.fc1 = nn.Linear(in_dim, self.gui_cfg.h1_hidden_dim)
        self.norm = ZeroCenteredRMSNorm(self.gui_cfg.h1_hidden_dim, eps=enc_cfg.norm_eps)
        self.flag_head = nn.Linear(self.gui_cfg.h1_hidden_dim, self.gui_cfg.num_state_flags)
        self.app_head = nn.Linear(self.gui_cfg.h1_hidden_dim, self.gui_cfg.num_app_archetypes)

        # Post-hoc temperature scaling parameters (default 1.0 -> log_temp = 0.0)
        self.flag_log_temp = nn.Parameter(torch.zeros(self.gui_cfg.num_state_flags))
        self.app_log_temp = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        enc_out: SianOutput,
        dom_meta: torch.Tensor | None = None,
    ) -> ScreenStateOutput:
        B = enc_out.registers.shape[0]
        reg_state = enc_out.registers[:, 0]
        reg_layout = enc_out.registers[:, 2] if enc_out.registers.shape[1] > 2 else enc_out.registers[:, -1]
        glob_mean = enc_out.global_tokens.mean(dim=1)
        glob_max = enc_out.global_tokens.amax(dim=1)

        if dom_meta is None:
            dom_meta = reg_state.new_zeros(B, self.gui_cfg.dom_meta_dim)
        dom_feat = F.silu(self.dom_proj(dom_meta.to(reg_state.dtype)))

        feat = torch.cat([reg_state, reg_layout, glob_mean, glob_max, dom_feat], dim=-1)
        h = F.silu(self.norm(self.fc1(feat)))

        flag_logits = self.flag_head(h) / self.flag_log_temp.exp().clamp(0.1, 10.0)
        app_logits = self.app_head(h) / self.app_log_temp.exp().clamp(0.1, 10.0)

        return ScreenStateOutput(
            flag_logits=flag_logits,
            flag_probs=torch.sigmoid(flag_logits),
            app_logits=app_logits,
            app_probs=F.softmax(app_logits, dim=-1),
        )


@dataclass
class ActionVerifyOutput:
    """Output of H2 Action-Outcome Verifier."""

    logits: torch.Tensor           # [B, 5]
    probs: torch.Tensor            # [B, 5]
    pred_class: torch.Tensor       # [B] LongTensor
    pred_cos_sim: torch.Tensor     # [B] cosine similarity between predicted & observed post-action latent


class TransitionVerifyHead(nn.Module):
    """H2: Latency-hidden post-action outcome verifier (<0.2 ms head).

    Compares predicted post-action latent Z_hat_{t+1} = P_dyn(Z_t, a_t) (computed during
    `post_action_settle_ms`) against observed Z_{t+1} + H1 flag deltas.
    """

    def __init__(self, enc_cfg: SianConfig, gui_cfg: GuiHeadConfig | None = None) -> None:
        super().__init__()
        self.gui_cfg = gui_cfg or GuiHeadConfig()
        d = enc_cfg.dim
        # Features:
        #   4 scalars (cos_pred_obs, l2_pred_obs, l2_obs_prev, dirty_ratio)
        #   + (z_hat_dyn - z_obs_dyn) [d]
        #   + (z_obs_dyn - z_prev_dyn) [d]
        #   + mean_tile_delta [d] + max_abs_tile_delta [d] (catches localized error toasts & spinners!)
        #   + (h1_probs_post - h1_probs_prev) [num_state_flags]
        in_dim = 4 + 4 * d + self.gui_cfg.num_state_flags
        self.fc1 = nn.Linear(in_dim, self.gui_cfg.h2_hidden_dim)
        self.norm = ZeroCenteredRMSNorm(self.gui_cfg.h2_hidden_dim, eps=enc_cfg.norm_eps)
        self.out = nn.Linear(self.gui_cfg.h2_hidden_dim, self.gui_cfg.num_verify_classes)

    def forward(
        self,
        prev_out: SianOutput,
        pred_dyn: DynamicsPrediction,
        post_out: SianOutput,
        h1_prev_probs: torch.Tensor,
        h1_post_probs: torch.Tensor,
        dirty_ratio: torch.Tensor,
    ) -> ActionVerifyOutput:
        reg_idx = 1 if prev_out.registers.shape[1] > 1 else 0
        z_prev = prev_out.registers[:, reg_idx]
        z_hat = pred_dyn.pred_registers[:, reg_idx]
        z_obs = post_out.registers[:, reg_idx]

        tile_delta = post_out.global_tokens - prev_out.global_tokens
        mean_tile_delta = tile_delta.mean(dim=1)
        max_tile_delta = tile_delta.abs().amax(dim=1)

        cos_pred_obs = F.cosine_similarity(z_hat, z_obs, dim=-1)  # [B]
        l2_pred_obs = (pred_dyn.pred_global - post_out.global_tokens).norm(dim=-1).mean(dim=-1)
        l2_obs_prev = tile_delta.norm(dim=-1).mean(dim=-1)
        dirty_r = dirty_ratio.to(dtype=z_obs.dtype).reshape(-1)

        scalars = torch.stack([cos_pred_obs, l2_pred_obs, l2_obs_prev, dirty_r], dim=-1)  # [B, 4]
        diff_pred_obs = z_hat - z_obs
        diff_obs_prev = z_obs - z_prev
        diff_h1 = (h1_post_probs - h1_prev_probs).to(dtype=z_obs.dtype)

        feat = torch.cat([scalars, diff_pred_obs, diff_obs_prev, mean_tile_delta, max_tile_delta, diff_h1], dim=-1)
        logits = self.out(F.silu(self.norm(self.fc1(feat))))
        probs = F.softmax(logits, dim=-1)
        return ActionVerifyOutput(
            logits=logits,
            probs=probs,
            pred_class=probs.argmax(dim=-1),
            pred_cos_sim=cos_pred_obs,
        )


@dataclass
class CandidateScoreOutput:
    """Output of H3 GUI-JEPA single-pass batched candidate action scorer."""

    scores: torch.Tensor           # [B, K] temperature-scaled cosine logits
    probs: torch.Tensor            # [B, K] softmax probabilities over valid candidates
    best_idx: torch.Tensor         # [B] argmax candidate index
    top1_prob: torch.Tensor        # [B] confidence of top-1 candidate
    margin: torch.Tensor           # [B] top1_prob - top2_prob
    should_escalate: torch.Tensor  # [B] bool (True when confidence or margin below threshold)


class CandidateScorerHead(nn.Module):
    """H3: GUI-JEPA decoder-free single-pass batched candidate action scorer (<1 ms for K<=64).

    Extracts region-conditioned visual features for all K candidate boxes in parallel via
    single-head coordinate cross-attention over SIAN's spatial tokens, fuses with global
    layout + action conditioning, and scores all candidates against an external instruction
    embedding (e.g., Whistle/Needle pooled representation) in one batched matmul.
    """

    def __init__(self, enc_cfg: SianConfig, gui_cfg: GuiHeadConfig | None = None) -> None:
        super().__init__()
        self.gui_cfg = gui_cfg or GuiHeadConfig()
        d = enc_cfg.dim

        # Candidate box geometry (u, v, log_w, log_h) + role + action_type -> query vector
        self.box_proj = nn.Linear(4, d)
        self.role_embed = nn.Embedding(self.gui_cfg.h3_role_vocab, d)
        self.action_embed = nn.Embedding(self.gui_cfg.action_type_vocab, d)

        # Single-head cross-attention from K candidate queries into spatial visual tokens Z_t
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.spatial_coord_proj = nn.Linear(2, d, bias=False)
        self.norm_cand = ZeroCenteredRMSNorm(d, eps=enc_cfg.norm_eps)

        # Gated fusion residual: [r_k, z_layout, q_geom] -> candidate outcome latent c_k
        self.fuse_fc1 = nn.Linear(3 * d, d)
        self.fuse_gate = nn.Linear(3 * d, d)
        self.fuse_norm = ZeroCenteredRMSNorm(d, eps=enc_cfg.norm_eps)
        self.fuse_out = nn.Linear(d, d, bias=False)

        # Instruction projection into shared candidate latent space
        self.inst_proj = nn.Linear(self.gui_cfg.h3_instruction_dim, d, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(float(torch.tensor(self.gui_cfg.h3_temperature).log())))

    def forward(
        self,
        enc_out: SianOutput,
        instruction_embed: torch.Tensor,
        cand_boxes: torch.Tensor,
        cand_roles: torch.Tensor,
        cand_action_types: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> CandidateScoreOutput:
        """Score K candidate actions in a single parallel forward pass.

        Args:
            enc_out: SianOutput from SianEncoder
            instruction_embed: [B, D_inst] pooled instruction embedding (Whistle / Needle)
            cand_boxes: [B, K, 4] normalized (x0, y0, x1, y1) in [0, 1]
            cand_roles: LongTensor [B, K] in 0..h3_role_vocab-1
            cand_action_types: LongTensor [B, K] in 0..action_type_vocab-1
            cand_valid_mask: Optional BoolTensor [B, K] (False pads invalid slots)
        """
        B, K, _ = cand_boxes.shape
        d = enc_out.all_tokens.shape[-1]
        dtype = enc_out.all_tokens.dtype

        x0, y0, x1, y1 = cand_boxes.unbind(dim=-1)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        log_w = (x1 - x0).clamp_min(1e-4).log()
        log_h = (y1 - y0).clamp_min(1e-4).log()
        geom = torch.stack([cx, cy, log_w, log_h], dim=-1).to(dtype)  # [B, K, 4]

        cand_q_base = (
            self.box_proj(geom)
            + self.role_embed(cand_roles)
            + self.action_embed(cand_action_types)
        )  # [B, K, D]

        # Attend from candidate boxes into spatial tokens (global + optional ROI)
        spatial_mask = enc_out.is_spatial  # [B, N_all]
        # Slice out register prefix (all tokens after registers are spatial)
        n_reg = int((~spatial_mask[0]).sum().item())
        vis_tok = enc_out.all_tokens[:, n_reg:]  # [B, N_vis, D]
        vis_crd = enc_out.coords[:, n_reg:].to(dtype)  # [B, N_vis, 2]

        vis_key_in = vis_tok + self.spatial_coord_proj(vis_crd)
        q = self.q_proj(self.norm_cand(cand_q_base))               # [B, K, D]
        k = self.k_proj(vis_key_in)                                # [B, N_vis, D]
        val = self.v_proj(vis_tok)                                 # [B, N_vis, D]

        # Add explicit spatial Gaussian proximity bias so candidate attends tightly to its box
        dist_sq = (
            (cx.unsqueeze(-1) - vis_crd[..., 0].unsqueeze(1)).square()
            + (cy.unsqueeze(-1) - vis_crd[..., 1].unsqueeze(1)).square()
        )  # [B, K, N_vis]
        attn_logits = (q @ k.transpose(-1, -2)) / (d ** 0.5) - 6.0 * dist_sq.to(dtype)
        attn_w = F.softmax(attn_logits, dim=-1)
        r_k = attn_w @ val                                         # [B, K, D]

        z_layout = (
            enc_out.registers[:, 2] if enc_out.registers.shape[1] > 2 else enc_out.registers[:, 0]
        ).unsqueeze(1).expand(B, K, d)

        fused_in = torch.cat([r_k, z_layout, cand_q_base], dim=-1) # [B, K, 3D]
        c_k = self.fuse_out(self.fuse_norm(F.silu(self.fuse_gate(fused_in)) * self.fuse_fc1(fused_in)))

        c_norm = F.normalize(c_k.float(), dim=-1)
        q_inst = F.normalize(self.inst_proj(instruction_embed.to(dtype)).float(), dim=-1)  # [B, D]

        temp = self.log_temp.exp().clamp(0.01, 2.0)
        scores = torch.einsum("bkd,bd->bk", c_norm, q_inst) / temp  # [B, K]

        if cand_valid_mask is not None:
            scores = scores.masked_fill(~cand_valid_mask, -1e9)

        probs = F.softmax(scores, dim=-1)
        top2 = torch.topk(probs, k=min(2, K), dim=-1)
        top1_prob = top2.values[:, 0]
        top2_prob = top2.values[:, 1] if K > 1 else torch.zeros_like(top1_prob)
        margin = top1_prob - top2_prob
        best_idx = top2.indices[:, 0]

        should_escalate = (top1_prob < self.gui_cfg.h3_prob_threshold) | (
            margin < self.gui_cfg.h3_margin_threshold
        )

        return CandidateScoreOutput(
            scores=scores,
            probs=probs,
            best_idx=best_idx,
            top1_prob=top1_prob,
            margin=margin,
            should_escalate=should_escalate,
        )


def format_needle_visual_tags(
    h1_out: ScreenStateOutput,
    h2_out: ActionVerifyOutput | None = None,
    gui_cfg: GuiHeadConfig | None = None,
    flag_threshold: float = 0.5,
    batch_idx: int = 0,
) -> str:
    """H4: Serialize H1 + H2 into < 15 text tokens for Needle / SAN prompt context."""
    cfg = gui_cfg or GuiHeadConfig()
    app_idx = int(h1_out.app_probs[batch_idx].argmax().item())
    app_name = cfg.app_names[app_idx]

    probs = h1_out.flag_probs[batch_idx].detach().cpu().tolist()
    active_flags = [name for name, p in zip(cfg.flag_names, probs) if p >= flag_threshold]
    flags_str = ",".join(active_flags) if active_flags else "none"

    parts = [f"app={app_name}", f"flags={flags_str}"]
    if h2_out is not None:
        v_idx = int(h2_out.pred_class[batch_idx].item())
        parts.append(f"last_verify={cfg.verify_names[v_idx]}")
    return f"[VIS {' '.join(parts)}]"


class SianGuiSuite(nn.Module):
    """Convenience bundle holding H1 (State), P_dyn + H2 (Verifier), and H3 (Candidate Scorer)."""

    def __init__(
        self,
        enc_cfg: SianConfig,
        gui_cfg: GuiHeadConfig | None = None,
        dynamics_predictor: ActionDynamicsPredictor | None = None,
    ) -> None:
        super().__init__()
        self.gui_cfg = gui_cfg or GuiHeadConfig()
        self.h1 = ScreenStateHead(enc_cfg, self.gui_cfg)
        self.dynamics_predictor = dynamics_predictor or ActionDynamicsPredictor(
            enc_cfg, depth=2, action_type_vocab=self.gui_cfg.action_type_vocab
        )
        self.h2 = TransitionVerifyHead(enc_cfg, self.gui_cfg)
        self.h3 = CandidateScorerHead(enc_cfg, self.gui_cfg)
