//! CPU reference decoders (to f32) for the GGUF weight formats used by the engine's three models
//! (DeepSeek-V4.1-Flash + its DSpark draft, Qwen3.8 Q6, Qwen4-35B Q8).
//!
//! This crate is the ground truth that GPU kernels are tested against: plain scalar code that
//! follows ggml's `dequantize_row_*` (same block layouts, same lookup tables, same f32 operation
//! order). It is not meant to be fast.
//!
//! Formats: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ1_M and MXFP4
//! (ggml type 39).
//!
//! Entry points:
//! * [`QuantFormat`]: block size in values and bytes, ggml type ids, row sizes.
//! * [`decode_blocks`]: whole blocks to f32.
//! * [`decode_range`]: any value range of a flat buffer (partial blocks allowed).
//! * [`TensorView`]: a 2-D matrix or a stacked 3-D expert tensor; row / row-range / expert access.
//! * [`decode_and_dot`]: one quantised row against an f32 vector (reference for fused kernels).
//!
//! Input values are never rejected: NaN / infinite scales decode to NaN / infinite outputs, as
//! in ggml. Only lengths and shapes are checked, and every check returns a [`QuantError`]
//! rather than panicking.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod blocks;
pub mod nvfp4;
pub mod fp;
#[allow(unsafe_code)] // vector instructions, and threads that write to different rows of one matrix
pub mod refit;
pub mod tables;
mod tensor;

pub use tensor::TensorView;

use std::fmt;

/// A weight format (ggml tensor type) this crate can decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    /// IEEE f32, 1 value in 4 bytes.
    F32,
    /// IEEE binary16, 1 value in 2 bytes.
    F16,
    /// bfloat16, 1 value in 2 bytes.
    BF16,
    /// 32 values in 34 bytes: f16 scale + 32 int8.
    Q8_0,
    /// 256 values in 144 bytes: k-quant, 4 bits + 6-bit sub-block scales and mins.
    Q4K,
    /// 256 values in 176 bytes: k-quant, 5 bits + 6-bit sub-block scales and mins.
    Q5K,
    /// 256 values in 210 bytes: k-quant, 6 bits + int8 scales per 16 values.
    Q6K,
    /// 32 values in 18 bytes: f16 scale + 4-bit indices into a non-linear codebook.
    IQ4NL,
    /// 256 values in 66 bytes: 2.0625 bpw lattice quant (256-entry grid).
    IQ2XXS,
    /// 256 values in 74 bytes: 2.3125 bpw lattice quant (512-entry grid).
    IQ2XS,
    /// 256 values in 56 bytes: 1.75 bpw ternary grid (2048 entries) + delta.
    IQ1M,
    /// 32 values in 17 bytes: E8M0 shared exponent + 32 E2M1 (ggml type 39).
    MXFP4,
}

impl QuantFormat {
    /// Every supported format.
    pub const ALL: [QuantFormat; 12] = [
        QuantFormat::F32,
        QuantFormat::F16,
        QuantFormat::BF16,
        QuantFormat::Q8_0,
        QuantFormat::Q4K,
        QuantFormat::Q5K,
        QuantFormat::Q6K,
        QuantFormat::IQ4NL,
        QuantFormat::IQ2XXS,
        QuantFormat::IQ2XS,
        QuantFormat::IQ1M,
        QuantFormat::MXFP4,
    ];

    /// The format of a ggml type id (as stored in a GGUF tensor info).
    pub fn from_ggml_type(id: u32) -> Result<Self, QuantError> {
        Self::ALL
            .iter()
            .copied()
            .find(|f| f.ggml_type() == id)
            .ok_or(QuantError::UnknownGgmlType(id))
    }

    /// The ggml type id (`enum ggml_type`).
    pub fn ggml_type(self) -> u32 {
        match self {
            QuantFormat::F32 => 0,
            QuantFormat::F16 => 1,
            QuantFormat::Q8_0 => 8,
            QuantFormat::Q4K => 12,
            QuantFormat::Q5K => 13,
            QuantFormat::Q6K => 14,
            QuantFormat::IQ2XXS => 16,
            QuantFormat::IQ2XS => 17,
            QuantFormat::IQ4NL => 20,
            QuantFormat::IQ1M => 29,
            QuantFormat::BF16 => 30,
            QuantFormat::MXFP4 => 39,
        }
    }

    /// The ggml type name (`"Q5_K"`, `"IQ2_XXS"`, `"MXFP4"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            QuantFormat::F32 => "F32",
            QuantFormat::F16 => "F16",
            QuantFormat::BF16 => "BF16",
            QuantFormat::Q8_0 => "Q8_0",
            QuantFormat::Q4K => "Q4_K",
            QuantFormat::Q5K => "Q5_K",
            QuantFormat::Q6K => "Q6_K",
            QuantFormat::IQ4NL => "IQ4_NL",
            QuantFormat::IQ2XXS => "IQ2_XXS",
            QuantFormat::IQ2XS => "IQ2_XS",
            QuantFormat::IQ1M => "IQ1_M",
            QuantFormat::MXFP4 => "MXFP4",
        }
    }

    /// The format with this ggml type name (inverse of [`name`](Self::name)); `"T39"` is also
    /// accepted for MXFP4 (what header dumps that predate the type print).
    pub fn from_name(name: &str) -> Option<Self> {
        if name == "T39" {
            return Some(QuantFormat::MXFP4);
        }
        Self::ALL.iter().copied().find(|f| f.name() == name)
    }

    /// Values per block (1 for the plain float types).
    pub fn block_values(self) -> usize {
        match self {
            QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16 => 1,
            QuantFormat::Q8_0 | QuantFormat::IQ4NL | QuantFormat::MXFP4 => 32,
            QuantFormat::Q4K
            | QuantFormat::Q5K
            | QuantFormat::Q6K
            | QuantFormat::IQ2XXS
            | QuantFormat::IQ2XS
            | QuantFormat::IQ1M => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            QuantFormat::F32 => 4,
            QuantFormat::F16 | QuantFormat::BF16 => 2,
            QuantFormat::Q8_0 => 34,
            QuantFormat::Q4K => 144,
            QuantFormat::Q5K => 176,
            QuantFormat::Q6K => 210,
            QuantFormat::IQ4NL => 18,
            QuantFormat::IQ2XXS => 66,
            QuantFormat::IQ2XS => 74,
            QuantFormat::IQ1M => 56,
            QuantFormat::MXFP4 => 17,
        }
    }

    /// Bytes that hold `n_values` values. Errors when `n_values` is not a multiple of
    /// [`block_values`](Self::block_values) or the size overflows `usize`.
    pub fn row_bytes(self, n_values: usize) -> Result<usize, QuantError> {
        let bv = self.block_values();
        if n_values % bv != 0 {
            return Err(QuantError::NotBlockMultiple {
                format: self,
                values: n_values,
            });
        }
        (n_values / bv)
            .checked_mul(self.block_bytes())
            .ok_or(QuantError::Overflow)
    }

    /// Number of values decoded from `n_bytes` bytes. Errors when `n_bytes` is not a whole
    /// number of blocks.
    pub fn values_in(self, n_bytes: usize) -> Result<usize, QuantError> {
        let bb = self.block_bytes();
        if n_bytes % bb != 0 {
            return Err(QuantError::BytesNotBlockMultiple {
                format: self,
                bytes: n_bytes,
            });
        }
        (n_bytes / bb)
            .checked_mul(self.block_values())
            .ok_or(QuantError::Overflow)
    }

    fn block_fn(self) -> fn(&[u8], &mut [f32]) {
        match self {
            QuantFormat::F32 => blocks::f32_one,
            QuantFormat::F16 => blocks::f16_one,
            QuantFormat::BF16 => blocks::bf16_one,
            QuantFormat::Q8_0 => blocks::q8_0,
            QuantFormat::Q4K => blocks::q4_k,
            QuantFormat::Q5K => blocks::q5_k,
            QuantFormat::Q6K => blocks::q6_k,
            QuantFormat::IQ4NL => blocks::iq4_nl,
            QuantFormat::IQ2XXS => blocks::iq2_xxs,
            QuantFormat::IQ2XS => blocks::iq2_xs,
            QuantFormat::IQ1M => blocks::iq1_m,
            QuantFormat::MXFP4 => blocks::mxfp4,
        }
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Errors from length and shape checks. Decoding itself cannot fail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantError {
    /// A ggml type id this crate does not decode.
    UnknownGgmlType(u32),
    /// A value count (row length, range) that is not a whole number of blocks.
    NotBlockMultiple {
        /// The format.
        format: QuantFormat,
        /// The offending value count.
        values: usize,
    },
    /// A byte buffer that is not a whole number of blocks.
    BytesNotBlockMultiple {
        /// The format.
        format: QuantFormat,
        /// The offending byte length.
        bytes: usize,
    },
    /// The output slice has the wrong length.
    OutputLength {
        /// Length required by the input.
        expected: usize,
        /// Length given.
        got: usize,
    },
    /// The f32 vector of a dot product has the wrong length.
    VectorLength {
        /// Length required (the row length).
        expected: usize,
        /// Length given.
        got: usize,
    },
    /// The byte buffer of a tensor or range has the wrong length.
    DataLength {
        /// Bytes required by the shape.
        expected: usize,
        /// Bytes given.
        got: usize,
    },
    /// An expert, row or value index outside the tensor.
    OutOfRange {
        /// What was indexed ("expert", "row", "value").
        what: &'static str,
        /// The index (for a range: its end).
        index: usize,
        /// The number of items available.
        limit: usize,
    },
    /// A tensor view with row length 0.
    ZeroRowLength,
    /// A shape whose size does not fit in `usize`.
    Overflow,
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantError::UnknownGgmlType(t) => write!(f, "unsupported ggml type id {t}"),
            QuantError::NotBlockMultiple { format, values } => write!(
                f,
                "{values} values is not a multiple of the {format} block ({} values)",
                format.block_values()
            ),
            QuantError::BytesNotBlockMultiple { format, bytes } => write!(
                f,
                "{bytes} bytes is not a multiple of the {format} block ({} bytes)",
                format.block_bytes()
            ),
            QuantError::OutputLength { expected, got } => {
                write!(f, "output slice has {got} values, expected {expected}")
            }
            QuantError::VectorLength { expected, got } => {
                write!(f, "dot vector has {got} values, expected {expected}")
            }
            QuantError::DataLength { expected, got } => {
                write!(f, "data has {got} bytes, expected {expected}")
            }
            QuantError::OutOfRange { what, index, limit } => {
                write!(f, "{what} {index} out of range (limit {limit})")
            }
            QuantError::ZeroRowLength => write!(f, "tensor row length is 0"),
            QuantError::Overflow => write!(f, "tensor size overflows usize"),
        }
    }
}

impl std::error::Error for QuantError {}

/// Decodes whole blocks of `format` from `bytes` into `out`.
///
/// `bytes.len()` must be a multiple of [`QuantFormat::block_bytes`] and `out.len()` must equal
/// the number of values those blocks hold ([`QuantFormat::values_in`]).
pub fn decode_blocks(format: QuantFormat, bytes: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let n = format.values_in(bytes.len())?;
    if out.len() != n {
        return Err(QuantError::OutputLength {
            expected: n,
            got: out.len(),
        });
    }
    let f = format.block_fn();
    let bb = format.block_bytes();
    let bv = format.block_values();
    for (b, y) in bytes.chunks_exact(bb).zip(out.chunks_exact_mut(bv)) {
        f(b, y);
    }
    Ok(())
}

/// Decodes whole blocks into a new vector (convenience wrapper of [`decode_blocks`]).
pub fn decode_to_vec(format: QuantFormat, bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    let mut out = vec![0.0f32; format.values_in(bytes.len())?];
    decode_blocks(format, bytes, &mut out)?;
    Ok(out)
}

/// Decodes values `first .. first + out.len()` of a flat buffer of blocks.
///
/// `data` must be a whole number of blocks; the range may start and end inside a block (the
/// touched blocks are decoded in full and the requested part copied out).
pub fn decode_range(
    format: QuantFormat,
    data: &[u8],
    first: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    let total = format.values_in(data.len())?;
    let end = first.checked_add(out.len()).ok_or(QuantError::Overflow)?;
    if end > total {
        return Err(QuantError::OutOfRange {
            what: "value",
            index: end,
            limit: total,
        });
    }
    if out.is_empty() {
        return Ok(());
    }
    let bv = format.block_values();
    let bb = format.block_bytes();
    let f = format.block_fn();
    let mut tmp = [0.0f32; 256];
    let mut pos = first;
    let mut o = 0;
    while pos < end {
        let blk = pos / bv;
        let in_blk = pos % bv;
        let take = (bv - in_blk).min(end - pos);
        f(&data[blk * bb..blk * bb + bb], &mut tmp[..bv]);
        out[o..o + take].copy_from_slice(&tmp[in_blk..in_blk + take]);
        o += take;
        pos += take;
    }
    Ok(())
}

/// Dot product of one quantised row with an f32 vector, the reference for fused
/// decode-and-dot GPU kernels. Returns the f64 sum rounded to f32.
///
/// `row` must be whole blocks holding exactly `x.len()` values. Each weight is decoded exactly
/// as by [`decode_blocks`]; the products `w * x` are formed and summed in f64 in index order,
/// so the result is the correctly rounded dot of the decoded row up to f64 summation error
/// (far below any f32 kernel's error).
pub fn decode_and_dot(format: QuantFormat, row: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    decode_and_dot_f64(format, row, x).map(|v| v as f32)
}

/// As [`decode_and_dot`] but returns the f64 sum without the final rounding.
pub fn decode_and_dot_f64(format: QuantFormat, row: &[u8], x: &[f32]) -> Result<f64, QuantError> {
    let n = format.values_in(row.len())?;
    if x.len() != n {
        return Err(QuantError::VectorLength {
            expected: n,
            got: x.len(),
        });
    }
    let f = format.block_fn();
    let bb = format.block_bytes();
    let bv = format.block_values();
    let mut tmp = [0.0f32; 256];
    let mut acc = 0.0f64;
    for (b, xs) in row.chunks_exact(bb).zip(x.chunks_exact(bv)) {
        f(b, &mut tmp[..bv]);
        for (w, v) in tmp[..bv].iter().zip(xs) {
            acc += *w as f64 * *v as f64;
        }
    }
    Ok(acc)
}

#[cfg(test)]
mod tests;
