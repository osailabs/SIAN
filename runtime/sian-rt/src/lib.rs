//! Native Rust CPU runtime for SIAN (Simple Image Attention Network).
//!
//! Loads flat `.sian` binaries (FP32 or per-channel INT8) with zero external ML framework
//! dependencies, maintains an L2-resident Stage-A clean-tile cache (`144 x D`), and executes
//! bit-exact incremental dirty-tile updates + Matryoshka depth exits (`4L / 8L / 12L`).

pub mod format;
pub mod ops;

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;

use crate::format::{SianArchive, SianModelConfig};
use crate::ops::{
    compute_rope_2d, conv2d_3x3_p1, dwconv2d_3x3_p1, gqa_attention, linear_sgemm, monarch_linear,
    pwconv2d_1x1, qk_norm_and_rope_inplace, rmsnorm_2d_inplace, sigmoid, silu, zero_centered_rmsnorm,
};

struct DwSepConvWeights {
    dw: Vec<f32>,
    pw: Vec<f32>,
    norm: Vec<f32>,
    in_ch: usize,
    out_ch: usize,
    stride: usize,
}

impl DwSepConvWeights {
    fn forward(&self, x: &[f32], h: usize, w: usize, eps: f32) -> (Vec<f32>, usize, usize) {
        let (dw_out, oh, ow) = dwconv2d_3x3_p1(x, &self.dw, self.in_ch, h, w, self.stride);
        let mut pw_out = pwconv2d_1x1(&dw_out, &self.pw, self.in_ch, oh * ow, self.out_ch);
        rmsnorm_2d_inplace(&mut pw_out, &self.norm, self.out_ch, oh * ow, eps);
        for v in pw_out.iter_mut() {
            *v = silu(*v);
        }
        (pw_out, oh, ow)
    }
}

struct ResDwWeights {
    norm: Vec<f32>,
    dw: Vec<f32>,
    pw: Vec<f32>,
    ch: usize,
}

impl ResDwWeights {
    fn forward(&self, x: &[f32], h: usize, w: usize, eps: f32) -> Vec<f32> {
        let hw = h * w;
        let mut normed = x.to_vec();
        rmsnorm_2d_inplace(&mut normed, &self.norm, self.ch, hw, eps);
        let (mut dw_out, _, _) = dwconv2d_3x3_p1(&normed, &self.dw, self.ch, h, w, 1);
        for v in dw_out.iter_mut() {
            *v = silu(*v);
        }
        let mut pw_out = pwconv2d_1x1(&dw_out, &self.pw, self.ch, hw, self.ch);
        for i in 0..pw_out.len() {
            pw_out[i] += x[i];
        }
        pw_out
    }
}

struct StemWeights {
    c1: usize,
    stem1_conv: Vec<f32>,
    stem1_norm: Vec<f32>,
    stem2_down: DwSepConvWeights,
    stem2_res: ResDwWeights,
    stem3_down: DwSepConvWeights,
    stem3_res: ResDwWeights,
    stem4_down: DwSepConvWeights,
}

impl StemWeights {
    fn forward(&self, x: &[f32], h: usize, w: usize, eps: f32) -> (Vec<f32>, usize, usize) {
        let (mut h1, oh1, ow1) = conv2d_3x3_p1(x, &self.stem1_conv, 3, h, w, self.c1, 2);
        rmsnorm_2d_inplace(&mut h1, &self.stem1_norm, self.c1, oh1 * ow1, eps);
        for v in h1.iter_mut() {
            *v = silu(*v);
        }
        let (h2, oh2, ow2) = self.stem2_down.forward(&h1, oh1, ow1, eps);
        let h2 = self.stem2_res.forward(&h2, oh2, ow2, eps);
        let (h3, oh3, ow3) = self.stem3_down.forward(&h2, oh2, ow2, eps);
        let h3 = self.stem3_res.forward(&h3, oh3, ow3, eps);
        self.stem4_down.forward(&h3, oh3, ow3, eps)
    }
}

enum BlockMlpWeights {
    None,
    Monarch {
        norm2: Vec<f32>,
        down_r: Vec<f32>,
        down_l: Vec<f32>,
        up_r: Vec<f32>,
        up_l: Vec<f32>,
        res_gate_mlp: Vec<f32>,
        b1: usize,
        b2: usize,
    },
    SwiGlu {
        norm2: Vec<f32>,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
        ffn_dim: usize,
    },
}

struct BlockWeights {
    norm1: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w_g: Option<Vec<f32>>,
    res_gate_attn: Option<Vec<f32>>,
    mlp: BlockMlpWeights,
}

/// Foveated native-resolution ROI input crop `[3, roi_size, roi_size]` + normalized box.
pub struct RoiInput<'a> {
    pub pixels_chw: &'a [f32],
    pub box_norm: [f32; 4], // [x0, y0, x1, y1] in [0, 1]
}

/// Persistent L2-resident Stage-A clean-tile cache (`144 * D` floats).
pub struct SianSession {
    pub cached_global_tokens: Vec<f32>,
    pub populated: bool,
}

impl SianSession {
    pub fn new(cfg: &SianModelConfig) -> Self {
        Self {
            cached_global_tokens: vec![0.0f32; cfg.num_global_tiles() * cfg.dim],
            populated: false,
        }
    }
}

/// Output of `SianRuntime::encode`.
pub struct SianEncoded {
    pub registers: Vec<f32>,     // [num_registers * dim]
    pub global_tokens: Vec<f32>, // [num_global_tiles * dim]
    pub roi_tokens: Vec<f32>,    // [R * roi_side^2 * dim]
    pub all_tokens: Vec<f32>,    // [N_all * dim]
    pub n_tokens: usize,
    pub exit_depth: usize,
}

pub struct SianRuntime {
    pub config: SianModelConfig,
    pub quant: String,
    pub file_bytes: usize,
    stem: StemWeights,
    global_merge: Vec<f32>,
    global_norm: Vec<f32>,
    roi_proj: Vec<f32>,
    roi_norm: Vec<f32>,
    scale_proj_w: Vec<f32>,
    scale_proj_b: Vec<f32>,
    stream_embed: Vec<f32>, // [2, dim]
    registers: Vec<f32>,    // [num_registers, dim]
    blocks: Vec<BlockWeights>,
    ladder_norms: HashMap<usize, Vec<f32>>,
    global_coords: Vec<[f32; 2]>,
    global_scale_stream_bias: Vec<f32>, // precomputed scale_proj(log(1/gw, 1/gh)) + stream_embed[0]
}

impl SianRuntime {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut ar = SianArchive::load(path)?;
        let cfg = ar.config.clone();
        let c1 = cfg.stem_channels[0];
        let c2 = cfg.stem_channels[1];
        let c3 = cfg.stem_channels[2];
        let c4 = cfg.stem_channels[3];

        let stem = StemWeights {
            c1,
            stem1_conv: ar.take("tokenizer.stem.stem1_conv.weight")?.data,
            stem1_norm: ar.take("tokenizer.stem.stem1_norm.weight")?.data,
            stem2_down: DwSepConvWeights {
                dw: ar.take("tokenizer.stem.stem2_down.dw.weight")?.data,
                pw: ar.take("tokenizer.stem.stem2_down.pw.weight")?.data,
                norm: ar.take("tokenizer.stem.stem2_down.norm.weight")?.data,
                in_ch: c1,
                out_ch: c2,
                stride: 2,
            },
            stem2_res: ResDwWeights {
                norm: ar.take("tokenizer.stem.stem2_res.norm.weight")?.data,
                dw: ar.take("tokenizer.stem.stem2_res.dw.weight")?.data,
                pw: ar.take("tokenizer.stem.stem2_res.pw.weight")?.data,
                ch: c2,
            },
            stem3_down: DwSepConvWeights {
                dw: ar.take("tokenizer.stem.stem3_down.dw.weight")?.data,
                pw: ar.take("tokenizer.stem.stem3_down.pw.weight")?.data,
                norm: ar.take("tokenizer.stem.stem3_down.norm.weight")?.data,
                in_ch: c2,
                out_ch: c3,
                stride: 2,
            },
            stem3_res: ResDwWeights {
                norm: ar.take("tokenizer.stem.stem3_res.norm.weight")?.data,
                dw: ar.take("tokenizer.stem.stem3_res.dw.weight")?.data,
                pw: ar.take("tokenizer.stem.stem3_res.pw.weight")?.data,
                ch: c3,
            },
            stem4_down: DwSepConvWeights {
                dw: ar.take("tokenizer.stem.stem4_down.dw.weight")?.data,
                pw: ar.take("tokenizer.stem.stem4_down.pw.weight")?.data,
                norm: ar.take("tokenizer.stem.stem4_down.norm.weight")?.data,
                in_ch: c3,
                out_ch: c4,
                stride: 2,
            },
        };

        let global_merge = ar.take("tokenizer.global_merge.weight")?.data;
        let global_norm = ar.take("tokenizer.global_norm.weight")?.data;
        let roi_proj = ar.take("tokenizer.roi_proj.weight")?.data;
        let roi_norm = ar.take("tokenizer.roi_norm.weight")?.data;
        let scale_proj_w = ar.take("tokenizer.scale_proj.weight")?.data;
        let scale_proj_b = ar.take("tokenizer.scale_proj.bias")?.data;
        let stream_embed = ar.take("tokenizer.stream_embed.weight")?.data;
        let registers = ar.take("registers")?.data;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("blocks.{i}");
            let norm1 = ar.take(&format!("{p}.norm1.weight"))?.data;
            let w_q = ar.take(&format!("{p}.attn.w_q.weight"))?.data;
            let w_k = ar.take(&format!("{p}.attn.w_k.weight"))?.data;
            let w_v = ar.take(&format!("{p}.attn.w_v.weight"))?.data;
            let w_o = ar.take(&format!("{p}.attn.w_o.weight"))?.data;
            let q_norm = ar.take(&format!("{p}.attn.q_norm.weight"))?.data;
            let k_norm = ar.take(&format!("{p}.attn.k_norm.weight"))?.data;

            let w_g = if cfg.variant == "a1_gated_san" {
                Some(ar.take(&format!("{p}.attn.w_g.weight"))?.data)
            } else {
                None
            };

            let res_gate_attn = if cfg.variant != "a3_vit_swiglu" {
                Some(ar.take(&format!("{p}.res_gate_attn"))?.data)
            } else {
                None
            };

            let mlp = match cfg.variant.as_str() {
                "a2_monarch_san" => BlockMlpWeights::Monarch {
                    norm2: ar.take(&format!("{p}.norm2.weight"))?.data,
                    down_r: ar.take(&format!("{p}.mlp.down.blk_r"))?.data,
                    down_l: ar.take(&format!("{p}.mlp.down.blk_l"))?.data,
                    up_r: ar.take(&format!("{p}.mlp.up.blk_r"))?.data,
                    up_l: ar.take(&format!("{p}.mlp.up.blk_l"))?.data,
                    res_gate_mlp: ar.take(&format!("{p}.res_gate_mlp"))?.data,
                    b1: cfg.monarch_block_size,
                    b2: cfg.dim / cfg.monarch_block_size,
                },
                "a3_vit_swiglu" => BlockMlpWeights::SwiGlu {
                    norm2: ar.take(&format!("{p}.norm2.weight"))?.data,
                    w_gate: ar.take(&format!("{p}.mlp.w_gate.weight"))?.data,
                    w_up: ar.take(&format!("{p}.mlp.w_up.weight"))?.data,
                    w_down: ar.take(&format!("{p}.mlp.w_down.weight"))?.data,
                    ffn_dim: cfg.ffn_dim,
                },
                _ => BlockMlpWeights::None,
            };

            blocks.push(BlockWeights {
                norm1,
                w_q,
                w_k,
                w_v,
                w_o,
                q_norm,
                k_norm,
                w_g,
                res_gate_attn,
                mlp,
            });
        }

        let mut ladder_norms = HashMap::new();
        for &exit_l in &cfg.ladder_exits {
            let w = ar.take(&format!("ladder_norms.{exit_l}.weight"))?.data;
            ladder_norms.insert(exit_l, w);
        }

        // Precompute canonical 16x9 coordinates & scale+stream bias for global macro-tiles
        let gh = cfg.grid_h();
        let gw = cfg.grid_w();
        let mut global_coords = Vec::with_capacity(gh * gw);
        for r in 0..gh {
            let v = (r as f32 + 0.5) / (gh as f32);
            for c in 0..gw {
                let u = (c as f32 + 0.5) / (gw as f32);
                global_coords.push([u, v]);
            }
        }
        let log_w = (1.0f32 / gw as f32).ln();
        let log_h = (1.0f32 / gh as f32).ln();
        let mut global_scale_stream_bias = vec![0.0f32; cfg.dim];
        for j in 0..cfg.dim {
            let s = scale_proj_w[j * 2] * log_w + scale_proj_w[j * 2 + 1] * log_h + scale_proj_b[j];
            global_scale_stream_bias[j] = s + stream_embed[j];
        }

        Ok(Self {
            config: cfg,
            quant: ar.quant,
            file_bytes: ar.file_bytes,
            stem,
            global_merge,
            global_norm,
            roi_proj,
            roi_norm,
            scale_proj_w,
            scale_proj_b,
            stream_embed,
            registers,
            blocks,
            ladder_norms,
            global_coords,
            global_scale_stream_bias,
        })
    }

    /// Encode a single 32x32 macro-tile extracted from CHW global frame `[3, H, W]`.
    fn encode_single_tile(&self, frame_chw: &[f32], tile_idx: usize) -> Vec<f32> {
        let gw = self.config.grid_w();
        let ts = self.config.tile_size;
        let h = self.config.global_height;
        let w = self.config.global_width;
        let r = tile_idx / gw;
        let c = tile_idx % gw;

        let mut tile = vec![0.0f32; 3 * ts * ts];
        for ch in 0..3 {
            let ch_off = ch * h * w;
            let dst_ch = ch * ts * ts;
            for ty in 0..ts {
                let sy = r * ts + ty;
                let src_row = ch_off + sy * w + c * ts;
                let dst_row = dst_ch + ty * ts;
                tile[dst_row..dst_row + ts].copy_from_slice(&frame_chw[src_row..src_row + ts]);
            }
        }

        let (feat, _, _) = self.stem.forward(&tile, ts, ts, self.config.norm_eps); // [C4, 2, 2]
        let c4 = self.config.stem_channels[3];
        let d = self.config.dim;
        let mut merged = vec![0.0f32; d];
        linear_sgemm(&feat, &self.global_merge, None, 1, 4 * c4, d, &mut merged);

        let mut normed = vec![0.0f32; d];
        zero_centered_rmsnorm(&merged, &self.global_norm, self.config.norm_eps, &mut normed);
        for j in 0..d {
            normed[j] += self.global_scale_stream_bias[j];
        }
        normed
    }

    fn encode_rois(&self, rois: &[RoiInput<'_>]) -> (Vec<f32>, Vec<[f32; 2]>) {
        if rois.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let d = self.config.dim;
        let c4 = self.config.stem_channels[3];
        let side = self.config.roi_side();
        let n_per_roi = side * side;
        let mut all_tokens = Vec::with_capacity(rois.len() * n_per_roi * d);
        let mut all_coords = Vec::with_capacity(rois.len() * n_per_roi);

        for roi in rois {
            let (feat, oh, ow) = self.stem.forward(
                roi.pixels_chw,
                self.config.roi_size,
                self.config.roi_size,
                self.config.norm_eps,
            );
            debug_assert_eq!(oh, side);
            debug_assert_eq!(ow, side);

            // CHW [C4, side, side] -> [n_per_roi, C4]
            let mut patches = vec![0.0f32; n_per_roi * c4];
            for p in 0..n_per_roi {
                for ch in 0..c4 {
                    patches[p * c4 + ch] = feat[ch * n_per_roi + p];
                }
            }

            let mut proj = vec![0.0f32; n_per_roi * d];
            linear_sgemm(&patches, &self.roi_proj, None, n_per_roi, c4, d, &mut proj);
            let mut normed = vec![0.0f32; n_per_roi * d];
            zero_centered_rmsnorm(&proj, &self.roi_norm, self.config.norm_eps, &mut normed);

            let [x0, y0, x1, y1] = roi.box_norm;
            let bw = (x1 - x0).max(1e-4);
            let bh = (y1 - y0).max(1e-4);
            let log_pw = (bw / side as f32).max(1e-5).ln();
            let log_ph = (bh / side as f32).max(1e-5).ln();

            let mut bias = vec![0.0f32; d];
            for j in 0..d {
                let s = self.scale_proj_w[j * 2] * log_pw
                    + self.scale_proj_w[j * 2 + 1] * log_ph
                    + self.scale_proj_b[j];
                bias[j] = s + self.stream_embed[d + j];
            }

            for p in 0..n_per_roi {
                let row = &mut normed[p * d..(p + 1) * d];
                for j in 0..d {
                    row[j] += bias[j];
                }
                let py = p / side;
                let px = p % side;
                let u = x0 + ((px as f32 + 0.5) / side as f32) * bw;
                let v = y0 + ((py as f32 + 0.5) / side as f32) * bh;
                all_coords.push([u, v]);
            }
            all_tokens.extend_from_slice(&normed);
        }
        (all_tokens, all_coords)
    }

    /// Encode frame using exact Stage-A incremental dirty-tile cache + Stage-B SIAN stack.
    ///
    /// - If `dirty_mask` is `None` or `!session.populated`, performs a full cold Stage-A encode.
    /// - Otherwise, encodes ONLY tiles where `dirty_mask[i] == true` in parallel across CPU cores!
    pub fn encode(
        &self,
        frame_chw: &[f32],
        dirty_mask: Option<&[bool]>,
        session: &mut SianSession,
        rois: &[RoiInput<'_>],
        exit_depth: Option<usize>,
    ) -> Result<SianEncoded, String> {
        let n_tiles = self.config.num_global_tiles();
        let d = self.config.dim;

        // Stage A: Parallel dirty-tile encode (100% bit-exact vs cold!)
        let dirty_indices: Vec<usize> = match (dirty_mask, session.populated) {
            (Some(mask), true) => (0..n_tiles).filter(|&i| mask[i]).collect(),
            _ => (0..n_tiles).collect(),
        };

        if !dirty_indices.is_empty() {
            let updated: Vec<(usize, Vec<f32>)> = dirty_indices
                .into_par_iter()
                .map(|idx| (idx, self.encode_single_tile(frame_chw, idx)))
                .collect();
            for (idx, tok) in updated {
                session.cached_global_tokens[idx * d..(idx + 1) * d].copy_from_slice(&tok);
            }
        }
        session.populated = true;

        let (roi_tokens, roi_coords) = self.encode_rois(rois);
        let n_reg = self.config.num_registers;
        let n_roi = roi_coords.len();
        let n_all = n_reg + n_tiles + n_roi;

        let mut x = Vec::with_capacity(n_all * d);
        x.extend_from_slice(&self.registers);
        x.extend_from_slice(&session.cached_global_tokens);
        x.extend_from_slice(&roi_tokens);

        let mut coords = Vec::with_capacity(n_all);
        let mut is_spatial = Vec::with_capacity(n_all);
        for _ in 0..n_reg {
            coords.push([0.0f32, 0.0f32]);
            is_spatial.push(false);
        }
        coords.extend_from_slice(&self.global_coords);
        is_spatial.extend(std::iter::repeat(true).take(n_tiles));
        coords.extend_from_slice(&roi_coords);
        is_spatial.extend(std::iter::repeat(true).take(n_roi));

        let target_depth = exit_depth.unwrap_or(self.config.depth);
        let final_norm_w = self
            .ladder_norms
            .get(&target_depth)
            .ok_or_else(|| format!("Invalid ladder exit depth: {target_depth}"))?;

        let (cos, sin) = compute_rope_2d(
            &coords,
            &is_spatial,
            self.config.head_dim(),
            self.config.rope_theta,
            self.config.rope_coord_scale,
        );

        let kv_dim = self.config.num_kv_heads * self.config.head_dim();
        let mut x_norm = vec![0.0f32; n_all * d];
        let mut q = vec![0.0f32; n_all * d];
        let mut k = vec![0.0f32; n_all * kv_dim];
        let mut v = vec![0.0f32; n_all * kv_dim];
        let mut proj_o = vec![0.0f32; n_all * d];
        let mut gate_buf = vec![0.0f32; n_all * d];

        // Stage B: Compact global SIAN stack over N_all (~212) tokens
        for blk in &self.blocks[..target_depth] {
            zero_centered_rmsnorm(&x, &blk.norm1, self.config.norm_eps, &mut x_norm);
            linear_sgemm(&x_norm, &blk.w_q, None, n_all, d, d, &mut q);
            linear_sgemm(&x_norm, &blk.w_k, None, n_all, d, kv_dim, &mut k);
            linear_sgemm(&x_norm, &blk.w_v, None, n_all, d, kv_dim, &mut v);

            qk_norm_and_rope_inplace(
                &mut q,
                &blk.q_norm,
                &cos,
                &sin,
                n_all,
                self.config.num_heads,
                self.config.head_dim(),
                self.config.norm_eps,
            );
            qk_norm_and_rope_inplace(
                &mut k,
                &blk.k_norm,
                &cos,
                &sin,
                n_all,
                self.config.num_kv_heads,
                self.config.head_dim(),
                self.config.norm_eps,
            );

            let mut attn = gqa_attention(
                &q,
                &k,
                &v,
                n_all,
                self.config.num_heads,
                self.config.num_kv_heads,
                self.config.head_dim(),
            );

            if let Some(ref w_g) = blk.w_g {
                linear_sgemm(&x_norm, w_g, None, n_all, d, d, &mut gate_buf);
                for i in 0..attn.len() {
                    attn[i] *= silu(gate_buf[i]);
                }
            }

            linear_sgemm(&attn, &blk.w_o, None, n_all, d, d, &mut proj_o);

            if let Some(ref rg) = blk.res_gate_attn {
                for t in 0..n_all {
                    let row = &mut x[t * d..(t + 1) * d];
                    let delta = &proj_o[t * d..(t + 1) * d];
                    for j in 0..d {
                        row[j] += sigmoid(rg[j]) * delta[j];
                    }
                }
            } else {
                for i in 0..x.len() {
                    x[i] += proj_o[i];
                }
            }

            match &blk.mlp {
                BlockMlpWeights::None => {}
                BlockMlpWeights::Monarch {
                    norm2,
                    down_r,
                    down_l,
                    up_r,
                    up_l,
                    res_gate_mlp,
                    b1,
                    b2,
                } => {
                    zero_centered_rmsnorm(&x, norm2, self.config.norm_eps, &mut x_norm);
                    monarch_linear(&x_norm, down_r, down_l, n_all, *b1, *b2, &mut gate_buf);
                    for val in gate_buf.iter_mut() {
                        *val = silu(*val);
                    }
                    monarch_linear(&gate_buf, up_r, up_l, n_all, *b1, *b2, &mut proj_o);
                    for t in 0..n_all {
                        let row = &mut x[t * d..(t + 1) * d];
                        let delta = &proj_o[t * d..(t + 1) * d];
                        for j in 0..d {
                            row[j] += sigmoid(res_gate_mlp[j]) * delta[j];
                        }
                    }
                }
                BlockMlpWeights::SwiGlu {
                    norm2,
                    w_gate,
                    w_up,
                    w_down,
                    ffn_dim,
                } => {
                    zero_centered_rmsnorm(&x, norm2, self.config.norm_eps, &mut x_norm);
                    let mut g = vec![0.0f32; n_all * ffn_dim];
                    let mut u = vec![0.0f32; n_all * ffn_dim];
                    linear_sgemm(&x_norm, w_gate, None, n_all, d, *ffn_dim, &mut g);
                    linear_sgemm(&x_norm, w_up, None, n_all, d, *ffn_dim, &mut u);
                    for i in 0..g.len() {
                        g[i] = silu(g[i]) * u[i];
                    }
                    linear_sgemm(&g, w_down, None, n_all, *ffn_dim, d, &mut proj_o);
                    for i in 0..x.len() {
                        x[i] += proj_o[i];
                    }
                }
            }
        }

        let mut all_tokens = vec![0.0f32; n_all * d];
        zero_centered_rmsnorm(&x, final_norm_w, self.config.norm_eps, &mut all_tokens);

        let reg_end = n_reg * d;
        let glob_end = (n_reg + n_tiles) * d;

        Ok(SianEncoded {
            registers: all_tokens[..reg_end].to_vec(),
            global_tokens: all_tokens[reg_end..glob_end].to_vec(),
            roi_tokens: all_tokens[glob_end..].to_vec(),
            all_tokens,
            n_tokens: n_all,
            exit_depth: target_depth,
        })
    }
}
