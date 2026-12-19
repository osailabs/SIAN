"""Export any SIAN preset or checkpoint to `.sian` (FP32 & INT8) and verify Rust `sian-rt` parity."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import torch

from sian import SianConfig, SianEncoder
from sian.export import QuantMode, export_sian_binary

ROOT = Path(__file__).resolve().parents[1]
RUST_BENCH_BIN = ROOT / "runtime" / "sian-rt" / "target" / "release" / "sian_bench.exe"

PRESETS = {
    "a0_small": SianConfig.a0_small,
    "a0_deep": SianConfig.a0_deep,
    "a1_gated": SianConfig.a1_gated,
    "a2_monarch": SianConfig.a2_monarch,
    "a3_vit_5l": SianConfig.a3_vit_5l,
    "a3_vit_12l": SianConfig.a3_vit_12l,
    "base_gated": SianConfig.base_gated,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SIAN to .sian and verify Rust sian-rt parity")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="a1_gated")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "exported"))
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(42)
    cfg = PRESETS[args.preset]()
    enc = SianEncoder(cfg).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{args.preset}_fp32.sian"
    int8_path = out_dir / f"{args.preset}_int8.sian"

    info_fp32 = export_sian_binary(enc, fp32_path, quant=QuantMode.FP32)
    info_int8 = export_sian_binary(enc, int8_path, quant=QuantMode.INT8)
    print(f"Exported FP32: {info_fp32['total_mb']:.3f} MB -> {fp32_path}")
    print(f"Exported INT8: {info_int8['total_mb']:.3f} MB -> {int8_path}")

    if not RUST_BENCH_BIN.exists():
        print(f"Build Rust runtime first: cd runtime/sian-rt && cargo build --release")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        frame = torch.rand(1, 3, cfg.global_height, cfg.global_width)
        roi = torch.rand(1, 1, 3, cfg.roi_size, cfg.roi_size)
        box = torch.tensor([[[0.20, 0.25, 0.45, 0.69]]], dtype=torch.float32)
        with torch.no_grad():
            ref = enc(frame, roi_crops=roi, roi_boxes=box).all_tokens.squeeze(0).contiguous()

        f_bin, r_bin, o_bin = tmp_p / "frame.f32", tmp_p / "roi.f32", tmp_p / "ref.f32"
        frame.squeeze(0).numpy().astype("<f4").tofile(f_bin)
        roi.squeeze(0).squeeze(0).numpy().astype("<f4").tofile(r_bin)
        ref.numpy().astype("<f4").tofile(o_bin)

        for label, path in [("FP32", fp32_path), ("INT8", int8_path)]:
            res = subprocess.run(
                [str(RUST_BENCH_BIN), str(path), "--verify", str(f_bin), str(r_bin), str(o_bin)],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"Parity ({label}):", json.loads(res.stdout.strip()))

        bench = subprocess.run(
            [str(RUST_BENCH_BIN), str(int8_path), "--iters", str(args.iters)],
            check=True,
            capture_output=True,
            text=True,
        )
        print("CPU Benchmark (INT8):", json.loads(bench.stdout.strip()))


if __name__ == "__main__":
    main()
