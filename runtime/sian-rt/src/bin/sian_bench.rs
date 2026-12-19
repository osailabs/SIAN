//! Native Rust CPU benchmark & cross-language PyTorch parity verifier for `.sian` models.

use std::env;
use std::fs;
use std::time::Instant;

use sian_rt::{RoiInput, SianRuntime, SianSession};

fn read_f32_bin(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed reading {path}: {e}"))?;
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_mode<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (percentile(&times, 0.50), percentile(&times, 0.95))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage:\n  sian_bench <model.sian> [--iters N]\n  sian_bench <model.sian> --verify <frame.f32> <roi.f32> <ref_out.f32>"
        );
        std::process::exit(2);
    }

    let model_path = &args[1];
    let rt = SianRuntime::from_file(model_path)?;

    if args.len() >= 6 && args[2] == "--verify" {
        let frame = read_f32_bin(&args[3])?;
        let roi = read_f32_bin(&args[4])?;
        let ref_out = read_f32_bin(&args[5])?;
        let roi_in = RoiInput {
            pixels_chw: &roi,
            box_norm: [0.20, 0.25, 0.45, 0.69],
        };
        let mut session = SianSession::new(&rt.config);
        let enc = rt.encode(&frame, None, &mut session, &[roi_in], None)?;

        if enc.all_tokens.len() != ref_out.len() {
            return Err(format!(
                "Length mismatch: rust={} vs ref={}",
                enc.all_tokens.len(),
                ref_out.len()
            ));
        }

        let mut max_abs = 0.0f32;
        let mut sum_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut n_a = 0.0f64;
        let mut n_b = 0.0f64;
        for (&a, &b) in enc.all_tokens.iter().zip(ref_out.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            dot += (a as f64) * (b as f64);
            n_a += (a as f64) * (a as f64);
            n_b += (b as f64) * (b as f64);
        }
        let mean_abs = sum_abs / (ref_out.len() as f64);
        let cos_sim = dot / (n_a.sqrt() * n_b.sqrt()).max(1e-12);

        println!(
            "{{\"variant\":\"{}\",\"quant\":\"{}\",\"file_mb\":{:.3},\"max_abs_err\":{:.6},\"mean_abs_err\":{:.6},\"cosine_sim\":{:.6}}}",
            rt.config.variant,
            rt.quant,
            rt.file_bytes as f64 / (1024.0 * 1024.0),
            max_abs,
            mean_abs,
            cos_sim
        );
        return Ok(());
    }

    let mut iters = 20usize;
    if args.len() >= 4 && args[2] == "--iters" {
        iters = args[3].parse().unwrap_or(20);
    }

    let n_tiles = rt.config.num_global_tiles();
    let frame = vec![0.35f32; 3 * rt.config.global_height * rt.config.global_width];
    let roi = vec![0.5f32; 3 * rt.config.roi_size * rt.config.roi_size];
    let roi_in = RoiInput {
        pixels_chw: &roi,
        box_norm: [0.20, 0.25, 0.45, 0.69],
    };

    // 10% dirty mask (~14 of 144 macro-tiles)
    let mut dirty_10 = vec![false; n_tiles];
    for i in 0..(n_tiles / 10).max(1) {
        dirty_10[i * 10] = true;
    }

    let mut session = SianSession::new(&rt.config);
    // Warm cold
    let (cold_p50, cold_p95) = bench_mode(3, iters, || {
        session.populated = false;
        let _ = rt.encode(&frame, None, &mut session, &[RoiInput { pixels_chw: &roi, box_norm: roi_in.box_norm }], None).unwrap();
    });

    // Populate cache once, benchmark 10% dirty incremental at full depth
    session.populated = false;
    let _ = rt.encode(&frame, None, &mut session, &[RoiInput { pixels_chw: &roi, box_norm: roi_in.box_norm }], None)?;
    let (incr_full_p50, incr_full_p95) = bench_mode(3, iters, || {
        let _ = rt.encode(&frame, Some(&dirty_10), &mut session, &[RoiInput { pixels_chw: &roi, box_norm: roi_in.box_norm }], None).unwrap();
    });

    // Benchmark fastest Matryoshka ladder exit (e.g., 4L watchdog exit, global-only + 10% dirty)
    let fast_exit = rt.config.ladder_exits[0];
    let (fast_p50, fast_p95) = bench_mode(3, iters, || {
        let _ = rt.encode(&frame, Some(&dirty_10), &mut session, &[], Some(fast_exit)).unwrap();
    });

    // Mid exit with ROI if available
    let mid_exit = rt.config.ladder_exits[rt.config.ladder_exits.len() / 2];
    let (mid_p50, _mid_p95) = bench_mode(3, iters, || {
        let _ = rt.encode(&frame, Some(&dirty_10), &mut session, &[RoiInput { pixels_chw: &roi, box_norm: roi_in.box_norm }], Some(mid_exit)).unwrap();
    });

    println!(
        "{{\"variant\":\"{}\",\"depth\":{},\"quant\":\"{}\",\"file_mb\":{:.3},\"cold_full_p50_ms\":{:.2},\"cold_full_p95_ms\":{:.2},\"incr10_full_p50_ms\":{:.2},\"incr10_full_p95_ms\":{:.2},\"incr10_mid_exit\":{},\"incr10_mid_p50_ms\":{:.2},\"incr10_fast_exit\":{},\"incr10_fast_p50_ms\":{:.2},\"incr10_fast_p95_ms\":{:.2}}}",
        rt.config.variant,
        rt.config.depth,
        rt.quant,
        rt.file_bytes as f64 / (1024.0 * 1024.0),
        cold_p50,
        cold_p95,
        incr_full_p50,
        incr_full_p95,
        mid_exit,
        mid_p50,
        fast_exit,
        fast_p50,
        fast_p95
    );
    Ok(())
}
