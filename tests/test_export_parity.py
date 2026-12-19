"""Cross-language parity tests: PyTorch SianEncoder <-> Native Rust `sian-rt` (.sian FP32 & INT8)."""

import json
import subprocess
from pathlib import Path

import pytest
import torch

from sian import SianConfig, SianEncoder
from sian.export import QuantMode, export_sian_binary, inspect_sian_binary

RUST_BENCH_BIN = Path(__file__).resolve().parents[1] / "runtime" / "sian-rt" / "target" / "release" / "sian_bench.exe"


@pytest.mark.parametrize(
    "cfg_fn",
    [
        SianConfig.a0_small,
        SianConfig.a1_gated,
        SianConfig.a2_monarch,
        SianConfig.a3_vit_5l,
    ],
)
def test_export_binary_and_rust_parity(tmp_path: Path, cfg_fn):
    torch.manual_seed(42)
    cfg = cfg_fn()
    enc = SianEncoder(cfg).eval()

    fp32_path = tmp_path / f"{cfg.variant.value}_fp32.sian"
    int8_path = tmp_path / f"{cfg.variant.value}_int8.sian"

    info_fp32 = export_sian_binary(enc, fp32_path, quant=QuantMode.FP32)
    info_int8 = export_sian_binary(enc, int8_path, quant=QuantMode.INT8)

    hdr_int8 = inspect_sian_binary(int8_path)
    assert hdr_int8["quant"] == "int8"
    assert info_int8["total_bytes"] < info_fp32["total_bytes"] * 0.35

    if not RUST_BENCH_BIN.exists():
        pytest.skip(f"Rust binary not built yet at {RUST_BENCH_BIN}")

    frame = torch.rand(1, 3, cfg.global_height, cfg.global_width)
    roi = torch.rand(1, 1, 3, cfg.roi_size, cfg.roi_size)
    box = torch.tensor([[[0.20, 0.25, 0.45, 0.69]]], dtype=torch.float32)

    with torch.no_grad():
        ref_out = enc(frame, roi_crops=roi, roi_boxes=box).all_tokens.squeeze(0).contiguous()

    frame_bin = tmp_path / "frame.f32"
    roi_bin = tmp_path / "roi.f32"
    ref_bin = tmp_path / "ref.f32"
    frame.squeeze(0).contiguous().numpy().astype("<f4").tofile(frame_bin)
    roi.squeeze(0).squeeze(0).contiguous().numpy().astype("<f4").tofile(roi_bin)
    ref_out.numpy().astype("<f4").tofile(ref_bin)

    # 1. FP32 cross-language parity MUST be exact (< 1e-3 max abs error, cosine > 0.99999)
    res_fp32 = subprocess.run(
        [str(RUST_BENCH_BIN), str(fp32_path), "--verify", str(frame_bin), str(roi_bin), str(ref_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics_fp32 = json.loads(res_fp32.stdout.strip())
    assert metrics_fp32["max_abs_err"] < 1e-3, f"FP32 parity mismatch: {metrics_fp32}"
    assert metrics_fp32["cosine_sim"] > 0.99999, f"FP32 cosine mismatch: {metrics_fp32}"

    # 2. INT8 per-channel quantization parity (high cosine similarity with ~4x smaller file!)
    res_int8 = subprocess.run(
        [str(RUST_BENCH_BIN), str(int8_path), "--verify", str(frame_bin), str(roi_bin), str(ref_bin)],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics_int8 = json.loads(res_int8.stdout.strip())
    assert metrics_int8["cosine_sim"] > 0.99, f"INT8 cosine drop too high: {metrics_int8}"
