"""Flat mmap-friendly `.sian` binary format serializer (FP32 and per-channel INT8).

Binary layout (little-endian):
  [0..8)   Magic: b"SIANBIN1"
  [8..12)  Format version: u32 (1)
  [12..16) JSON header length: u32
  [16..16+H) UTF-8 JSON header containing:
             - `config`: SianConfig fields
             - `quant`: "fp32" | "int8"
             - `tensors`: list of {name, dtype, shape, offset, nbytes, scale_offset?, scale_len?}
  [pad to 64-byte alignment]
  [data section] Raw contiguous little-endian tensor bytes (64-byte aligned per tensor)
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sian.models.sian import SianEncoder

SIAN_MAGIC = b"SIANBIN1"
SIAN_VERSION = 1
ALIGNMENT = 64


class QuantMode(str, Enum):
    FP32 = "fp32"
    INT8 = "int8"


def _pad_to(buf: bytearray, align: int = ALIGNMENT) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def _quantize_per_channel_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization along axis 0."""
    flat = arr.reshape(arr.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)
    return q.reshape(arr.shape), scales


def _should_quantize(name: str, arr: np.ndarray, quant: QuantMode) -> bool:
    if quant != QuantMode.INT8:
        return False
    # Keep 1D norms/gates/biases and tiny conditioning embeddings in FP32 for zero accuracy loss
    if arr.ndim < 2 or arr.size < 256:
        return False
    if "scale_proj" in name or "registers" in name or "stream_embed" in name:
        return False
    return True


def export_sian_binary(
    encoder: SianEncoder,
    output_path: str | Path,
    quant: QuantMode = QuantMode.FP32,
) -> dict[str, Any]:
    """Export a SianEncoder checkpoint into a standalone `.sian` flat binary for `sian-rt`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict = asdict(encoder.cfg)
    cfg_dict["variant"] = encoder.cfg.variant.value
    cfg_dict["stem_channels"] = list(encoder.cfg.stem_channels)
    cfg_dict["ladder_exits"] = list(encoder.cfg.ladder_exits)

    data_buf = bytearray()
    tensor_entries: list[dict[str, Any]] = []

    state = encoder.state_dict()
    for name, tensor in state.items():
        arr = tensor.detach().cpu().float().contiguous().numpy()
        _pad_to(data_buf)
        if _should_quantize(name, arr, quant):
            q_arr, scales = _quantize_per_channel_int8(arr)
            q_offset = len(data_buf)
            q_bytes = q_arr.tobytes()
            data_buf.extend(q_bytes)

            _pad_to(data_buf)
            s_offset = len(data_buf)
            s_bytes = scales.tobytes()
            data_buf.extend(s_bytes)

            tensor_entries.append(
                {
                    "name": name,
                    "dtype": "i8_pc0",
                    "shape": list(arr.shape),
                    "offset": q_offset,
                    "nbytes": len(q_bytes),
                    "scale_offset": s_offset,
                    "scale_len": int(scales.shape[0]),
                }
            )
        else:
            offset = len(data_buf)
            raw_bytes = arr.astype("<f4").tobytes()
            data_buf.extend(raw_bytes)
            tensor_entries.append(
                {
                    "name": name,
                    "dtype": "f32",
                    "shape": list(arr.shape),
                    "offset": offset,
                    "nbytes": len(raw_bytes),
                }
            )

    header_obj = {
        "version": SIAN_VERSION,
        "quant": quant.value,
        "config": cfg_dict,
        "tensors": tensor_entries,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")

    prefix = bytearray()
    prefix.extend(SIAN_MAGIC)
    prefix.extend(struct.pack("<II", SIAN_VERSION, len(header_bytes)))
    prefix.extend(header_bytes)
    _pad_to(prefix)

    with output_path.open("wb") as f:
        f.write(prefix)
        f.write(data_buf)

    total_bytes = len(prefix) + len(data_buf)
    return {
        "path": str(output_path),
        "quant": quant.value,
        "num_tensors": len(tensor_entries),
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024.0 * 1024.0),
    }


def inspect_sian_binary(path: str | Path) -> dict[str, Any]:
    """Read and validate the header of a `.sian` binary file."""
    raw = Path(path).read_bytes()
    if raw[:8] != SIAN_MAGIC:
        raise ValueError(f"Invalid .sian magic: {raw[:8]!r}")
    version, header_len = struct.unpack("<II", raw[8:16])
    if version != SIAN_VERSION:
        raise ValueError(f"Unsupported .sian version: {version}")
    header = json.loads(raw[16 : 16 + header_len].decode("utf-8"))
    header["file_bytes"] = len(raw)
    return header
