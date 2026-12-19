//! Binary `.sian` loader supporting FP32 and per-channel INT8 (`i8_pc0`) weights.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

pub const SIAN_MAGIC: &[u8; 8] = b"SIANBIN1";
pub const SIAN_VERSION: u32 = 1;
const ALIGNMENT: usize = 64;

#[derive(Debug, Clone, Deserialize)]
pub struct SianModelConfig {
    pub variant: String,
    pub dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_registers: usize,
    pub global_width: usize,
    pub global_height: usize,
    pub tile_size: usize,
    pub roi_size: usize,
    pub stem_channels: Vec<usize>,
    pub tile_isolated_stem: bool,
    pub rope_theta: f32,
    pub rope_coord_scale: f32,
    pub gate_low_rank: usize,
    pub monarch_block_size: usize,
    pub ffn_dim: usize,
    pub ladder_exits: Vec<usize>,
    pub norm_eps: f32,
}

impl SianModelConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
    pub fn grid_w(&self) -> usize {
        self.global_width / self.tile_size
    }
    pub fn grid_h(&self) -> usize {
        self.global_height / self.tile_size
    }
    pub fn num_global_tiles(&self) -> usize {
        self.grid_w() * self.grid_h()
    }
    pub fn roi_side(&self) -> usize {
        self.roi_size / 16
    }
}

#[derive(Debug, Clone, Deserialize)]
struct TensorEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
    scale_offset: Option<usize>,
    scale_len: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct BinaryHeader {
    version: u32,
    quant: String,
    config: SianModelConfig,
    tensors: Vec<TensorEntry>,
}

#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct SianArchive {
    pub quant: String,
    pub config: SianModelConfig,
    pub file_bytes: usize,
    pub tensors: HashMap<String, TensorData>,
}

impl SianArchive {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref()).map_err(|e| format!("Failed to read .sian file: {e}"))?;
        if raw.len() < 16 || &raw[0..8] != SIAN_MAGIC {
            return Err("Invalid .sian magic header".into());
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != SIAN_VERSION {
            return Err(format!("Unsupported .sian version {version}"));
        }
        let header_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        if 16 + header_len > raw.len() {
            return Err("Truncated .sian JSON header".into());
        }

        let header: BinaryHeader = serde_json::from_slice(&raw[16..16 + header_len])
            .map_err(|e| format!("Invalid .sian JSON header: {e}"))?;
        if header.version != SIAN_VERSION {
            return Err(format!("Header version mismatch: {}", header.version));
        }

        let mut data_start = 16 + header_len;
        let rem = data_start % ALIGNMENT;
        if rem != 0 {
            data_start += ALIGNMENT - rem;
        }
        let data_slice = &raw[data_start..];

        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for entry in header.tensors {
            let start = entry.offset;
            let end = start + entry.nbytes;
            if end > data_slice.len() {
                return Err(format!("Tensor {} out of bounds", entry.name));
            }
            let buf = &data_slice[start..end];

            let data: Vec<f32> = match entry.dtype.as_str() {
                "f32" => {
                    let count = entry.nbytes / 4;
                    let mut out = Vec::with_capacity(count);
                    for chunk in buf.chunks_exact(4) {
                        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    out
                }
                "i8_pc0" => {
                    let s_off = entry.scale_offset.ok_or("Missing scale_offset for i8_pc0")?;
                    let s_len = entry.scale_len.ok_or("Missing scale_len for i8_pc0")?;
                    let s_bytes = &data_slice[s_off..s_off + s_len * 4];
                    let mut scales = Vec::with_capacity(s_len);
                    for chunk in s_bytes.chunks_exact(4) {
                        scales.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    let total_elems: usize = entry.shape.iter().product();
                    let row_stride = total_elems / s_len;
                    let mut out = Vec::with_capacity(total_elems);
                    for (ch, &scale) in scales.iter().enumerate() {
                        let row = &buf[ch * row_stride..(ch + 1) * row_stride];
                        for &b in row {
                            out.push((b as i8) as f32 * scale);
                        }
                    }
                    out
                }
                other => return Err(format!("Unknown tensor dtype: {other}")),
            };

            tensors.insert(
                entry.name,
                TensorData {
                    shape: entry.shape,
                    data,
                },
            );
        }

        Ok(Self {
            quant: header.quant,
            config: header.config,
            file_bytes: raw.len(),
            tensors,
        })
    }

    pub fn take(&mut self, name: &str) -> Result<TensorData, String> {
        self.tensors
            .remove(name)
            .ok_or_else(|| format!("Missing tensor in .sian archive: {name}"))
    }
}
