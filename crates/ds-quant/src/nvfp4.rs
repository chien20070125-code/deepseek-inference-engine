//! NVFP4 as ModelOpt stores it in safetensors, and the FP8 (E4M3) values that go with it
//! (MXFP4 / NVFP4 layout).
//!
//! This is not a ggml block format, so it is not a [`crate::QuantFormat`]: the weights and their
//! scales are two byte arrays plus one f32 per matrix.
//!
//! `w[k] = E2M1(nibble k) * E4M3(scale[k / 16]) * global`, element `2j` in the low nibble of byte
//! `j`, element `2j + 1` in the high one. A row is `k / 2` weight bytes and `k / 16` scale bytes;
//! rows are packed, so every function takes one row or a whole matrix alike.
//!
//! The formula is evaluated as written, left to right. `E2M1 * E4M3` is exact in f32, so the
//! result is the correctly rounded value of the triple product.

#![allow(unsafe_code)] // the AVX2 kernel

use crate::QuantError;

/// Values that share one scale byte.
pub const GROUP: usize = 16;

/// OCP FP4: bit 3 is the sign, bits 2..0 the magnitude. Code 8 is -0.0.
pub const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// E4M3 "fn": 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinity, `S.1111.111` is NaN.
pub fn e4m3_to_f32(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = (((code >> 3) & 15) as i32, (code & 7) as f32);
    sign * match (e, code & 7) {
        (15, 7) => f32::NAN,
        (0, _) => m / 512.0, // subnormal: m / 8 * 2^-6
        _ => (1.0 + m / 8.0) * 2.0f32.powi(e - 7),
    }
}

fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| e4m3_to_f32(i as u8)))
}

/// An FP8 tensor with its scalar `weight_scale` (the PLE table): `out[i] = E4M3(b[i]) * factor`.
pub fn decode_e4m3(bytes: &[u8], factor: f32, out: &mut [f32]) -> Result<(), QuantError> {
    if out.len() != bytes.len() {
        return Err(QuantError::OutputLength { expected: bytes.len(), got: out.len() });
    }
    let t = e4m3_table();
    for (y, &b) in out.iter_mut().zip(bytes) {
        *y = t[b as usize] * factor;
    }
    Ok(())
}

/// `weight` holds `n / 2` bytes and `scale` `n / 16` bytes for `n` values, `n` a multiple of 16.
fn check(weight: &[u8], scale: &[u8], n: usize) -> Result<(), QuantError> {
    if n % GROUP != 0 {
        return Err(QuantError::OutputLength { expected: n.next_multiple_of(GROUP), got: n });
    }
    if weight.len() != n / 2 {
        return Err(QuantError::DataLength { expected: n / 2, got: weight.len() });
    }
    if scale.len() != n / GROUP {
        return Err(QuantError::DataLength { expected: n / GROUP, got: scale.len() });
    }
    Ok(())
}

fn scalar(weight: &[u8], scale: &[u8], global: f32, out: &mut [f32]) {
    let t = e4m3_table();
    for ((w, &s), y) in weight.chunks_exact(8).zip(scale).zip(out.chunks_exact_mut(GROUP)) {
        let s = t[s as usize];
        for (j, &b) in w.iter().enumerate() {
            y[2 * j] = E2M1[(b & 15) as usize] * s * global;
            y[2 * j + 1] = E2M1[(b >> 4) as usize] * s * global;
        }
    }
}

/// The plain decoder, the reference for [`decode_avx2`] and for GPU kernels.
pub fn decode_scalar(weight: &[u8], scale: &[u8], global: f32, out: &mut [f32]) -> Result<(), QuantError> {
    check(weight, scale, out.len())?;
    scalar(weight, scale, global, out);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn avx2(weight: &[u8], scale: &[u8], global: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let t = e4m3_table();
    // SAFETY: E2M1 has 16 f32, the first 8 (the magnitudes) are loaded.
    let mags = unsafe { _mm256_loadu_ps(E2M1.as_ptr()) };
    let low = _mm_set1_epi8(0x0f);
    let g = _mm256_set1_ps(global);
    for ((w, &s), y) in weight.chunks_exact(8).zip(scale).zip(out.chunks_exact_mut(GROUP)) {
        // SAFETY: `w` is exactly 8 bytes.
        let raw = unsafe { _mm_loadl_epi64(w.as_ptr().cast()) };
        let lo = _mm_and_si128(raw, low);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), low);
        let codes = _mm_unpacklo_epi8(lo, hi); // 16 codes in element order
        let s = _mm256_set1_ps(t[s as usize]);
        for (half, c) in [codes, _mm_srli_si128::<8>(codes)].into_iter().enumerate() {
            let idx = _mm256_cvtepu8_epi32(c);
            // permutevar8x32 looks at the low 3 bits only; bit 3 becomes the sign bit.
            let sign = _mm256_slli_epi32::<31>(_mm256_srli_epi32::<3>(idx));
            let v = _mm256_xor_ps(_mm256_permutevar8x32_ps(mags, idx), _mm256_castsi256_ps(sign));
            let v = _mm256_mul_ps(_mm256_mul_ps(v, s), g);
            // SAFETY: `y` is 16 values, half is 0 or 1.
            unsafe { _mm256_storeu_ps(y.as_mut_ptr().add(8 * half), v) };
        }
    }
}

/// AVX2 decoder, bit-equal to [`decode_scalar`]. `Ok(false)` (nothing written) without AVX2.
pub fn decode_avx2(weight: &[u8], scale: &[u8], global: f32, out: &mut [f32]) -> Result<bool, QuantError> {
    check(weight, scale, out.len())?;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was just detected.
        unsafe { avx2(weight, scale, global, out) };
        return Ok(true);
    }
    let _ = global;
    Ok(false)
}

/// Decodes a row or a matrix with the fastest decoder this CPU has.
pub fn decode(weight: &[u8], scale: &[u8], global: f32, out: &mut [f32]) -> Result<(), QuantError> {
    if !decode_avx2(weight, scale, global, out)? {
        scalar(weight, scale, global, out);
    }
    Ok(())
}

/// Dot product of one row with an f32 vector; products and sum in f64 in index order, as
/// [`crate::decode_and_dot_f64`].
pub fn decode_and_dot_f64(weight: &[u8], scale: &[u8], global: f32, x: &[f32]) -> Result<f64, QuantError> {
    check(weight, scale, x.len())?;
    let mut tmp = [0.0f32; GROUP];
    let mut acc = 0.0f64;
    for ((w, s), xs) in weight.chunks_exact(8).zip(scale.chunks_exact(1)).zip(x.chunks_exact(GROUP)) {
        decode(w, s, global, &mut tmp)?;
        for (w, v) in tmp.iter().zip(xs) {
            acc += *w as f64 * *v as f64;
        }
    }
    Ok(acc)
}

/// [`decode_and_dot_f64`] rounded to f32.
pub fn decode_and_dot(weight: &[u8], scale: &[u8], global: f32, x: &[f32]) -> Result<f32, QuantError> {
    decode_and_dot_f64(weight, scale, global, x).map(|v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn known_values() {
        for (code, v) in [(0x00, 0.0), (0x01, 1.0 / 512.0), (0x07, 7.0 / 512.0), (0x08, 1.0 / 64.0), (0x38, 1.0), (0x3c, 1.5), (0x77, 240.0), (0x78, 256.0), (0x7e, 448.0), (0xb8, -1.0)] {
            assert_eq!(e4m3_to_f32(code), v, "{code:#x}");
        }
        assert!(e4m3_to_f32(0x7f).is_nan() && e4m3_to_f32(0xff).is_nan());
        // Byte 0x71: element 0 is the low nibble (code 1), element 1 the high one (code 7).
        let mut y = [0.0f32; 16];
        decode_scalar(&[0x71, 0xf9, 0x80, 0, 0, 0, 0, 0], &[0x3c], 2.0, &mut y).unwrap();
        assert_eq!(y[..6], [1.5, 18.0, -1.5, -18.0, 0.0, -0.0]);
        assert!(y[5].is_sign_negative());
        let mut p = [0.0f32; 2];
        decode_e4m3(&[0x38, 0xbc], 0.25, &mut p).unwrap();
        assert_eq!(p, [0.25, -0.375]);
    }

    /// Every weight byte (so every pair of codes) under every scale byte, and random blocks,
    /// with ordinary and hostile global scales.
    #[test]
    fn avx2_is_bit_equal_to_scalar() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut weight = Vec::new();
        let mut scale = Vec::new();
        for code in 0..=255u8 {
            // 32 rows of 16 hold the 256 byte values once.
            weight.extend(0..=255u8);
            scale.extend([code; 32]);
        }
        for _ in 0..4096 {
            weight.extend((0..8).map(|_| rng(&mut s) as u8));
            scale.push(rng(&mut s) as u8);
        }
        let n = scale.len() * GROUP;
        let (mut a, mut b) = (vec![0.0f32; n], vec![1.0f32; n]);
        for global in [1.0, 0.00512695, 1.234567e-3, -3.5, 0.0, 1e-44, 3e38, f32::INFINITY] {
            decode_scalar(&weight, &scale, global, &mut a).unwrap();
            if !decode_avx2(&weight, &scale, global, &mut b).unwrap() {
                eprintln!("no AVX2 on this CPU: nothing compared");
                return;
            }
            for i in 0..n {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "value {i} global {global}: {} {}", a[i], b[i]);
            }
        }
    }

    #[test]
    fn dot_and_lengths() {
        let mut s = 7u64;
        let weight: Vec<u8> = (0..1024).map(|_| rng(&mut s) as u8).collect();
        let scale: Vec<u8> = (0..128).map(|_| (rng(&mut s) % 0x70) as u8).collect();
        let x: Vec<f32> = (0..2048).map(|_| (rng(&mut s) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut y = vec![0.0f32; 2048];
        decode(&weight, &scale, 0.01, &mut y).unwrap();
        let want: f64 = y.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        assert_eq!(decode_and_dot_f64(&weight, &scale, 0.01, &x).unwrap(), want);
        assert!(decode(&weight, &scale[1..], 1.0, &mut y).is_err());
        assert!(decode(&weight[1..], &scale, 1.0, &mut y).is_err());
        assert!(decode(&weight, &scale, 1.0, &mut y[..8]).is_err());
        assert!(decode_and_dot(&weight, &scale, 1.0, &x[..2040]).is_err());
        assert!(decode_e4m3(&weight, 1.0, &mut y).is_err());
    }
}
