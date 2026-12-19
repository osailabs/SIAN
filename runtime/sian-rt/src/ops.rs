//! Fast CPU kernels for SIAN: SGEMM, Conv2d, DWConv, RMSNorm, 2D Axial RoPE, Monarch, GQA.

use rayon::prelude::*;

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes `Y[M, N] = X[M, K] @ W[N, K]^T` (+ optional bias[N]) using `matrixmultiply::sgemm`,
/// sharded cleanly across Rayon worker threads along M (no nested thread pools).
pub fn linear_sgemm(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(out.len(), m * n);

    let chunk_rows = if m >= 64 { (m + 3) / 4 } else { m };
    if chunk_rows < m {
        out.par_chunks_mut(chunk_rows * n)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let row_start = ci * chunk_rows;
                let cur_m = out_chunk.len() / n;
                let x_slice = &x[row_start * k..(row_start + cur_m) * k];
                unsafe {
                    matrixmultiply::sgemm(
                        cur_m,
                        k,
                        n,
                        1.0,
                        x_slice.as_ptr(),
                        k as isize,
                        1,
                        w.as_ptr(),
                        1,
                        k as isize,
                        0.0,
                        out_chunk.as_mut_ptr(),
                        n as isize,
                        1,
                    );
                }
            });
    } else {
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                1.0,
                x.as_ptr(),
                k as isize,
                1,
                w.as_ptr(),
                1,
                k as isize,
                0.0,
                out.as_mut_ptr(),
                n as isize,
                1,
            );
        }
    }

    if let Some(b) = bias {
        for row in out.chunks_exact_mut(n) {
            for j in 0..n {
                row[j] += b[j];
            }
        }
    }
}

/// Zero-centered RMSNorm along the last dimension: x_hat * (1 + weight).
pub fn zero_centered_rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let d = weight.len();
    let inv_d = 1.0 / (d as f32);
    for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mut sum_sq = 0.0f32;
        for &v in src {
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq * inv_d + eps).sqrt();
        for j in 0..d {
            dst[j] = src[j] * inv_rms * (1.0 + weight[j]);
        }
    }
}

/// In-place channel-wise zero-centered RMSNorm2d on CHW buffer `[C, H, W]`.
pub fn rmsnorm_2d_inplace(buf: &mut [f32], weight: &[f32], c: usize, hw: usize, eps: f32) {
    let inv_c = 1.0 / (c as f32);
    for p in 0..hw {
        let mut sum_sq = 0.0f32;
        for ch in 0..c {
            let v = buf[ch * hw + p];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq * inv_c + eps).sqrt();
        for ch in 0..c {
            let idx = ch * hw + p;
            buf[idx] = buf[idx] * inv_rms * (1.0 + weight[ch]);
        }
    }
}

/// Standard 3x3 Conv2d (padding=1, no bias) on CHW image `[C_in, H, W]` -> `[C_out, H_out, W_out]`.
pub fn conv2d_3x3_p1(
    input: &[f32],
    weight: &[f32], // [C_out, C_in, 3, 3]
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    stride: usize,
) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 - 3) / stride + 1;
    let ow = (w + 2 - 3) / stride + 1;
    let hw_out = oh * ow;
    let k_cols = c_in * 9;

    // im2col: [k_cols, hw_out] or [hw_out, k_cols] -> use [hw_out, k_cols] for linear_sgemm
    let mut col = vec![0.0f32; hw_out * k_cols];
    for oy in 0..oh {
        let iy_base = (oy * stride) as isize - 1;
        for ox in 0..ow {
            let ix_base = (ox * stride) as isize - 1;
            let row_off = (oy * ow + ox) * k_cols;
            for ic in 0..c_in {
                let ic_off = ic * h * w;
                let k_base = row_off + ic * 9;
                for ky in 0..3isize {
                    let iy = iy_base + ky;
                    if iy >= 0 && (iy as usize) < h {
                        let y_off = ic_off + (iy as usize) * w;
                        for kx in 0..3isize {
                            let ix = ix_base + kx;
                            if ix >= 0 && (ix as usize) < w {
                                col[k_base + (ky as usize) * 3 + (kx as usize)] =
                                    input[y_off + (ix as usize)];
                            }
                        }
                    }
                }
            }
        }
    }

    // out_hw_c = col[hw_out, k_cols] @ weight[c_out, k_cols]^T -> [hw_out, c_out]
    let mut out_hw_c = vec![0.0f32; hw_out * c_out];
    linear_sgemm(&col, weight, None, hw_out, k_cols, c_out, &mut out_hw_c);

    // Transpose to CHW [c_out, hw_out]
    let mut out_chw = vec![0.0f32; c_out * hw_out];
    for p in 0..hw_out {
        let src = &out_hw_c[p * c_out..(p + 1) * c_out];
        for oc in 0..c_out {
            out_chw[oc * hw_out + p] = src[oc];
        }
    }
    (out_chw, oh, ow)
}

/// Depthwise 3x3 Conv2d (padding=1, groups=C, no bias) on CHW `[C, H, W]`.
pub fn dwconv2d_3x3_p1(
    input: &[f32],
    weight: &[f32], // [C, 1, 3, 3]
    c: usize,
    h: usize,
    w: usize,
    stride: usize,
) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 - 3) / stride + 1;
    let ow = (w + 2 - 3) / stride + 1;
    let mut out = vec![0.0f32; c * oh * ow];

    for ch in 0..c {
        let in_ch = &input[ch * h * w..(ch + 1) * h * w];
        let w_ch = &weight[ch * 9..(ch + 1) * 9];
        let out_ch = &mut out[ch * oh * ow..(ch + 1) * oh * ow];

        for oy in 0..oh {
            let iy_base = (oy * stride) as isize - 1;
            for ox in 0..ow {
                let ix_base = (ox * stride) as isize - 1;
                let mut acc = 0.0f32;
                for ky in 0..3isize {
                    let iy = iy_base + ky;
                    if iy >= 0 && (iy as usize) < h {
                        let y_off = (iy as usize) * w;
                        let wk_row = (ky as usize) * 3;
                        for kx in 0..3isize {
                            let ix = ix_base + kx;
                            if ix >= 0 && (ix as usize) < w {
                                acc += in_ch[y_off + (ix as usize)] * w_ch[wk_row + (kx as usize)];
                            }
                        }
                    }
                }
                out_ch[oy * ow + ox] = acc;
            }
        }
    }
    (out, oh, ow)
}

/// Pointwise 1x1 Conv2d (no bias) on CHW `[C_in, H, W]` -> `[C_out, H, W]`.
pub fn pwconv2d_1x1(
    input: &[f32],
    weight: &[f32], // [C_out, C_in]
    c_in: usize,
    hw: usize,
    c_out: usize,
) -> Vec<f32> {
    // out[C_out, HW] = weight[C_out, C_in] @ input[C_in, HW]
    let mut out = vec![0.0f32; c_out * hw];
    unsafe {
        matrixmultiply::sgemm(
            c_out,
            c_in,
            hw,
            1.0,
            weight.as_ptr(),
            c_in as isize,
            1,
            input.as_ptr(),
            hw as isize,
            1,
            0.0,
            out.as_mut_ptr(),
            hw as isize,
            1,
        );
    }
    out
}

/// Compute continuous 2D axial RoPE cos/sin tables `[N, head_dim / 2]`.
pub fn compute_rope_2d(
    coords: &[[f32; 2]],
    is_spatial: &[bool],
    head_dim: usize,
    theta: f32,
    coord_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = coords.len();
    let half = head_dim / 2;
    let axis_pairs = half / 2;
    let axis_dim = half as f32;

    let mut inv_freq = Vec::with_capacity(axis_pairs);
    for i in 0..axis_pairs {
        let exp = (2 * i) as f32 / axis_dim;
        inv_freq.push(1.0 / theta.powf(exp));
    }

    let mut cos = vec![1.0f32; n * half];
    let mut sin = vec![0.0f32; n * half];

    for t in 0..n {
        if !is_spatial[t] {
            continue;
        }
        let u = coords[t][0] * coord_scale;
        let v = coords[t][1] * coord_scale;
        let base = t * half;
        for i in 0..axis_pairs {
            let au = u * inv_freq[i];
            let av = v * inv_freq[i];
            cos[base + i] = au.cos();
            sin[base + i] = au.sin();
            cos[base + axis_pairs + i] = av.cos();
            sin[base + axis_pairs + i] = av.sin();
        }
    }
    (cos, sin)
}

/// Apply QK zero-centered RMSNorm + pairwise 2D RoPE in-place to `[N, H, head_dim]`.
pub fn qk_norm_and_rope_inplace(
    buf: &mut [f32],
    norm_w: &[f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let half = head_dim / 2;
    let inv_d = 1.0 / (head_dim as f32);
    for t in 0..n {
        let c_row = &cos[t * half..(t + 1) * half];
        let s_row = &sin[t * half..(t + 1) * half];
        for h in 0..num_heads {
            let off = (t * num_heads + h) * head_dim;
            let vec = &mut buf[off..off + head_dim];

            let mut sum_sq = 0.0f32;
            for &v in vec.iter() {
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq * inv_d + eps).sqrt();

            for i in 0..half {
                let x0 = vec[2 * i] * inv_rms * (1.0 + norm_w[2 * i]);
                let x1 = vec[2 * i + 1] * inv_rms * (1.0 + norm_w[2 * i + 1]);
                let c = c_row[i];
                let s = s_row[i];
                vec[2 * i] = x0 * c - x1 * s;
                vec[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// Multi-threaded Grouped-Query Attention: Q[N, Hq, Dh], K[N, Hkv, Dh], V[N, Hkv, Dh] -> Out[N, D].
pub fn gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let dim = num_heads * head_dim;
    let groups = num_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Compute each head in parallel -> [H_q][N * head_dim]
    let per_head: Vec<Vec<f32>> = (0..num_heads)
        .into_par_iter()
        .map(|h| {
            let kvh = h / groups;
            // Pack contiguous Qh [N, Dh], Kh [N, Dh], Vh [N, Dh] for cache-friendly SGEMM
            let mut qh = vec![0.0f32; n * head_dim];
            let mut kh = vec![0.0f32; n * head_dim];
            let mut vh = vec![0.0f32; n * head_dim];
            for t in 0..n {
                let q_src = (t * num_heads + h) * head_dim;
                let kv_src = (t * num_kv_heads + kvh) * head_dim;
                qh[t * head_dim..(t + 1) * head_dim].copy_from_slice(&q[q_src..q_src + head_dim]);
                kh[t * head_dim..(t + 1) * head_dim].copy_from_slice(&k[kv_src..kv_src + head_dim]);
                vh[t * head_dim..(t + 1) * head_dim].copy_from_slice(&v[kv_src..kv_src + head_dim]);
            }

            // Scores[N, N] = Qh @ Kh^T * scale
            let mut scores = vec![0.0f32; n * n];
            unsafe {
                matrixmultiply::sgemm(
                    n,
                    head_dim,
                    n,
                    scale,
                    qh.as_ptr(),
                    head_dim as isize,
                    1,
                    kh.as_ptr(),
                    1,
                    head_dim as isize,
                    0.0,
                    scores.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }

            // Row-wise softmax
            for row in scores.chunks_exact_mut(n) {
                let mut max_v = f32::NEG_INFINITY;
                for &val in row.iter() {
                    if val > max_v {
                        max_v = val;
                    }
                }
                let mut sum = 0.0f32;
                for val in row.iter_mut() {
                    let e = (*val - max_v).exp();
                    *val = e;
                    sum += e;
                }
                let inv_sum = 1.0 / sum;
                for val in row.iter_mut() {
                    *val *= inv_sum;
                }
            }

            // HeadOut[N, Dh] = Softmax(Scores)[N, N] @ Vh[N, Dh]
            let mut head_out = vec![0.0f32; n * head_dim];
            unsafe {
                matrixmultiply::sgemm(
                    n,
                    n,
                    head_dim,
                    1.0,
                    scores.as_ptr(),
                    n as isize,
                    1,
                    vh.as_ptr(),
                    head_dim as isize,
                    1,
                    0.0,
                    head_out.as_mut_ptr(),
                    head_dim as isize,
                    1,
                );
            }
            head_out
        })
        .collect();

    // Interleave heads back to [N, D]
    let mut out = vec![0.0f32; n * dim];
    for t in 0..n {
        for h in 0..num_heads {
            let dst = t * dim + h * head_dim;
            let src = &per_head[h][t * head_dim..(t + 1) * head_dim];
            out[dst..dst + head_dim].copy_from_slice(src);
        }
    }
    out
}

/// Exact Monarch linear transform M = P^T L P R matching PyTorch `MonarchLinear`,
/// parallelized cleanly over tokens with Rayon (L1-resident 16x16 blocks!).
pub fn monarch_linear(
    x: &[f32],      // [N, dim]
    blk_r: &[f32],  // [b1, b2, b2]
    blk_l: &[f32],  // [b2, b1, b1]
    _n: usize,
    b1: usize,
    b2: usize,
    out: &mut [f32],
) {
    let dim = b1 * b2;
    out.par_chunks_exact_mut(dim)
        .enumerate()
        .for_each(|(t, o_tok)| {
            let x_tok = &x[t * dim..(t + 1) * dim];
            let mut tmp_y = vec![0.0f32; dim];

            // Stage 1: y[i, k] = sum_j x[i, j] * R[i, j, k], stored transposed as y_t[k, i]
            for i in 0..b1 {
                let x_row = &x_tok[i * b2..(i + 1) * b2];
                let r_blk = &blk_r[i * b2 * b2..(i + 1) * b2 * b2];
                for k in 0..b2 {
                    let mut acc = 0.0f32;
                    for j in 0..b2 {
                        acc += x_row[j] * r_blk[j * b2 + k];
                    }
                    tmp_y[k * b1 + i] = acc;
                }
            }

            // Stage 2: z[k, p] = sum_i y_t[k, i] * L[k, i, p], stored transposed back to out[p, k]
            for k in 0..b2 {
                let yt_row = &tmp_y[k * b1..(k + 1) * b1];
                let l_blk = &blk_l[k * b1 * b1..(k + 1) * b1 * b1];
                for p in 0..b1 {
                    let mut acc = 0.0f32;
                    for i in 0..b1 {
                        acc += yt_row[i] * l_blk[i * b1 + p];
                    }
                    o_tok[p * b2 + k] = acc;
                }
            }
        });
}
