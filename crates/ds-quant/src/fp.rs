//! Scalar float conversions used by the block decoders.

/// IEEE 754 binary16 to f32, bit-exact (subnormals, infinities and NaN payloads kept).
///
/// Same result as ggml's `GGML_FP16_TO_FP32` on hardware with native half conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal half: value = man * 2^-24. Normalise the mantissa.
            let mut e: u32 = 113; // 127 - 15 + 1
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// bfloat16 to f32: the 16 bits become the high half of the f32 (exact).
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// E8M0 scale to f32 at HALF its nominal value (`2^(e-128)`), as ggml's `ggml_e8m0_to_fp32_half`.
///
/// MXFP4 stores E2M1 values doubled (`kvalues_fp4`), so the half scale gives the true value.
/// e = 0 and 1 give f32 subnormals; e = 255 is not special-cased (ggml does not either) and
/// gives `2^127`.
#[inline]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
pub(crate) fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
