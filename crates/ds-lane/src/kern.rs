//! Row kernels: `out[t][r] = w[r] . x[t]` for consecutive rows of one matrix and `T` (1 to 4) activation rows.
//!
//! The weights of a block are decoded once and used for all `T` rows. `f32` kernels keep the activations as they are;
//! `q8` kernels take them as int8 with one scale per 256 values (ggml's Q8_K, the Strata engine's lane).

use crate::tab::*;
use ds_quant::QuantFormat;
use std::arch::x86_64::*;

/// One activation vector in the forms the kernels read (pointers into the lane's own buffers).
#[derive(Clone, Copy)]
pub struct Act {
    /// f32 values; `n` of them.
    pub x: *const f32,
    /// q8: int8 values; `n`. Fine: `n` numbers of 16 bits.
    pub q: *const i8,
    /// q8, fine: scale of each 256 values; `n / 256`.
    pub qd: *const f32,
}

#[inline(always)]
unsafe fn rd<T: Copy>(p: *const u8, off: usize) -> T {
    (p.add(off) as *const T).read_unaligned()
}

/// Fetch the line 1 KB ahead: 7 to 20 % faster at 16 threads than the hardware prefetcher alone (three disturbed runs).
#[inline(always)]
unsafe fn ahead(p: *const u8) {
    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1024) as *const i8);
}

/// Horizontal sum.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn half(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

/// IQ1_M's f16 block scale: the top nibbles of the four scale words.
#[inline(always)]
fn iq1_d(sc: u64) -> u16 {
    ((sc >> 12) & 0xf | (sc >> 24) & 0xf0 | (sc >> 36) & 0xf00 | (sc >> 48) & 0xf000) as u16
}

/// IQ1_M: the four 12-bit indices of 32 values (8 bits of `qs` under 4 bits of `qh`: 3 index bits and the shift's
/// sign), two to a u32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn iq1_idx(p: *const u8, ib: usize) -> (u32, u32) {
    let o = _pdep_u64(rd::<u32>(p, 4 * ib) as u64, 0x00ff_00ff_00ff_00ff)
        | _pdep_u64(rd::<u16>(p, 32 + 2 * ib) as u64, 0x0f00_0f00_0f00_0f00);
    (o as u32, (o >> 32) as u32)
}

// ---------------------------------------------------------------- f32

/// 32 bytes at a byte offset of a table.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn at(tab: *const u8, off: usize) -> __m256 {
    _mm256_load_ps(tab.add(off) as *const f32)
}

/// `sum over 4 groups of g . x`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn dot32(g: &[__m256; 4], x: *const f32) -> __m256 {
    let a = _mm256_mul_ps(g[0], _mm256_loadu_ps(x));
    let a = _mm256_fmadd_ps(g[1], _mm256_loadu_ps(x.add(8)), a);
    let a = _mm256_fmadd_ps(g[2], _mm256_loadu_ps(x.add(16)), a);
    _mm256_fmadd_ps(g[3], _mm256_loadu_ps(x.add(24)), a)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn dot16(g0: __m256, g1: __m256, x: *const f32) -> __m256 {
    _mm256_fmadd_ps(g1, _mm256_loadu_ps(x.add(8)), _mm256_mul_ps(g0, _mm256_loadu_ps(x)))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn odd(byte_off: usize) -> __m256 {
    _mm256_broadcast_ss(&*((ODD_F.0.as_ptr() as *const u8).add(byte_off) as *const f32))
}

// Table offsets are formed in one shift and one mask (entries are 32 bytes: index << 5).

#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn xxs_f32<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
    let (gt, st) = (XXS_F.0.as_ptr() as *const u8, SIGN_F.0.as_ptr() as *const u8);
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let p = w.add(66 * b);
        ahead(p);
        let mut s = [_mm256_setzero_ps(); T];
        for ib in 0..8 {
            let a0 = rd::<u32>(p, 2 + 8 * ib);
            let a1 = rd::<u32>(p, 6 + 8 * ib);
            let g = |go: u32, so: u32| _mm256_xor_ps(at(gt, (go & 0x1fe0) as usize), at(st, (so & 0xfe0) as usize));
            let g = [g(a0 << 5, a1 << 5), g(a0 >> 3, a1 >> 2), g(a0 >> 11, a1 >> 9), g(a0 >> 19, a1 >> 16)];
            let sc = odd(((a1 >> 28) * 4) as usize);
            for t in 0..T {
                s[t] = _mm256_fmadd_ps(sc, dot32(&g, x[t].x.add(256 * b + 32 * ib)), s[t]);
            }
        }
        let d = _mm256_set1_ps(half(rd(p, 0)) * 0.125);
        for t in 0..T {
            acc[t] = _mm256_fmadd_ps(d, s[t], acc[t]);
        }
    }
    std::array::from_fn(|t| hsum(acc[t]))
}

#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn xs_f32<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
    let (gt, st) = (XS_F.0.as_ptr() as *const u8, SIGN_F.0.as_ptr() as *const u8);
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let p = w.add(74 * b);
        ahead(p);
        let mut s = [_mm256_setzero_ps(); T];
        for ib in 0..8 {
            let q = rd::<u32>(p, 2 + 8 * ib);
            let r = rd::<u32>(p, 6 + 8 * ib);
            let g = |go: u32, so: u32| _mm256_xor_ps(at(gt, (go & 0x3fe0) as usize), at(st, (so & 0xfe0) as usize));
            let g = [g(q << 5, q >> 4), g(q >> 11, q >> 20), g(r << 5, r >> 4), g(r >> 11, r >> 20)];
            let sb = *p.add(66 + ib) as usize;
            let (c0, c1) = (odd((sb & 15) * 4), odd((sb >> 4) * 4));
            for t in 0..T {
                let xp = x[t].x.add(256 * b + 32 * ib);
                s[t] = _mm256_fmadd_ps(c0, dot16(g[0], g[1], xp), s[t]);
                s[t] = _mm256_fmadd_ps(c1, dot16(g[2], g[3], xp.add(16)), s[t]);
            }
        }
        let d = _mm256_set1_ps(half(rd(p, 0)) * 0.125);
        for t in 0..T {
            acc[t] = _mm256_fmadd_ps(d, s[t], acc[t]);
        }
    }
    std::array::from_fn(|t| hsum(acc[t]))
}


// IQ1_M takes the grid with the +-1/8 shift inside, times 8, as bytes (32 KB) and widens them: the 128 KB f32 table
// misses L1 on every group and was slower on the P cores.

#[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2")]
unsafe fn iq1_f32<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
    let tab = IQ1_DB.0.as_ptr();
    let get = |i: u32| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(tab.add(i as usize) as *const __m128i)));
    let mut acc = [_mm256_setzero_ps(); T];
    for b in 0..nb {
        let p = w.add(56 * b);
        ahead(p);
        let scw: u64 = rd(p, 48);
        let mut s = [_mm256_setzero_ps(); T];
        for ib in 0..8 {
            let (o0, o1) = iq1_idx(p, ib);
            let g = [get(o0 & 0xffff), get(o0 >> 16), get(o1 & 0xffff), get(o1 >> 16)];
            let sw = (scw >> (8 * (ib & 6) + 6 * (ib & 1))) as u32;
            let (c0, c1) = (odd((sw & 7) as usize * 4), odd(((sw >> 3) & 7) as usize * 4));
            for t in 0..T {
                let xp = x[t].x.add(256 * b + 32 * ib);
                s[t] = _mm256_fmadd_ps(c0, dot16(g[0], g[1], xp), s[t]);
                s[t] = _mm256_fmadd_ps(c1, dot16(g[2], g[3], xp.add(16)), s[t]);
            }
        }
        let d = _mm256_set1_ps(half(iq1_d(scw)) * 0.125);
        for t in 0..T {
            acc[t] = _mm256_fmadd_ps(d, s[t], acc[t]);
        }
    }
    std::array::from_fn(|t| hsum(acc[t]))
}

// ---------------------------------------------------------------- q8

/// The q8 kernels, once with plain AVX2 and once with AVX-VNNI (`vpdpwssd` = `vpmaddwd` + add; integer, so the same bits).
macro_rules! q8_kernels {
    ($m:ident, $feat:literal, |$a:ident, $p:ident, $s:ident| $madd:expr) => {
        mod $m {
            use super::*;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn madd_add($a: __m256i, $p: __m256i, $s: __m256i) -> __m256i {
                $madd
            }

            /// Four table qwords into one vector (broadcast loads and blends: no shuffle port).
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn tab4(t: *const u64, a: usize, b: usize, c: usize, d: usize) -> __m256i {
                let q = |i: usize| _mm256_castpd_si256(_mm256_broadcast_sd(&*(t.add(i) as *const f64)));
                _mm256_blend_epi32::<0xF0>(_mm256_blend_epi32::<0x0C>(q(a), q(b)), _mm256_blend_epi32::<0xC0>(q(c), q(d)))
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn step(acc: __m256i, mag: __m256i, sgn: __m256i, sc: __m256i, q: *const i8) -> __m256i {
                let v = _mm256_sign_epi8(_mm256_loadu_si256(q as *const __m256i), sgn);
                madd_add(acc, _mm256_maddubs_epi16(mag, v), sc)
            }

            /// Two int16 scales: values 0..16 and 16..32 of a 32-value group.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn sc2(a: usize, b: usize) -> __m256i {
                let c = |i: usize| _mm256_set1_epi16((2 * i + 1) as i16);
                _mm256_blend_epi32::<0xF0>(c(a), c(b))
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn xxs<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let (grid, sg) = (XXS_B.0.as_ptr(), SIGN_B.0.as_ptr() as *const u64);
                let mut acc = [_mm256_setzero_ps(); T];
                for b in 0..nb {
                    let p = w.add(66 * b);
                    ahead(p);
                    let mut s = [[_mm256_setzero_si256(); 2]; T];
                    for ib in 0..8 {
                        let q: u64 = rd(p, 2 + 8 * ib);
                        let (a0, a1) = (q as u32 as usize, (q >> 32) as usize);
                        let m = tab4(grid, a0 & 255, (a0 >> 8) & 255, (a0 >> 16) & 255, a0 >> 24);
                        let g = tab4(sg, a1 & 127, (a1 >> 7) & 127, (a1 >> 14) & 127, (a1 >> 21) & 127);
                        let c = _mm256_set1_epi16((2 * (a1 >> 28) + 1) as i16);
                        for t in 0..T {
                            s[t][ib & 1] = step(s[t][ib & 1], m, g, c, x[t].q.add(256 * b + 32 * ib));
                        }
                    }
                    let d = half(rd(p, 0)) * 0.125;
                    for t in 0..T {
                        let v = _mm256_cvtepi32_ps(_mm256_add_epi32(s[t][0], s[t][1]));
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * *x[t].qd.add(b)), v, acc[t]);
                    }
                }
                std::array::from_fn(|t| hsum(acc[t]))
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn xs<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let (grid, sg) = (XS_B.0.as_ptr(), SIGN_B.0.as_ptr() as *const u64);
                let mut acc = [_mm256_setzero_ps(); T];
                for b in 0..nb {
                    let p = w.add(74 * b);
                    ahead(p);
                    let mut s = [[_mm256_setzero_si256(); 2]; T];
                    for ib in 0..8 {
                        let q = rd::<u64>(p, 2 + 8 * ib) as usize;
                        let m = tab4(grid, q & 511, (q >> 16) & 511, (q >> 32) & 511, (q >> 48) & 511);
                        let g = tab4(sg, (q >> 9) & 127, (q >> 25) & 127, (q >> 41) & 127, q >> 57);
                        let sb = *p.add(66 + ib) as usize;
                        let c = sc2(sb & 15, sb >> 4);
                        for t in 0..T {
                            s[t][ib & 1] = step(s[t][ib & 1], m, g, c, x[t].q.add(256 * b + 32 * ib));
                        }
                    }
                    let d = half(rd(p, 0)) * 0.125;
                    for t in 0..T {
                        let v = _mm256_cvtepi32_ps(_mm256_add_epi32(s[t][0], s[t][1]));
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * *x[t].qd.add(b)), v, acc[t]);
                    }
                }
                std::array::from_fn(|t| hsum(acc[t]))
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn iq1<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let grid = IQ1_DB.0.as_ptr() as *const u64;
                let mut acc = [_mm256_setzero_ps(); T];
                for b in 0..nb {
                    let p = w.add(56 * b);
                    ahead(p);
                    let scw: u64 = rd(p, 48);
                    let mut s = [[_mm256_setzero_si256(); 2]; T];
                    for ib in 0..8 {
                        let (o0, o1) = iq1_idx(p, ib);
                        let (o0, o1) = (o0 as usize, o1 as usize);
                        let g = tab4(grid, o0 & 0xffff, o0 >> 16, o1 & 0xffff, o1 >> 16);
                        let m = _mm256_abs_epi8(g);
                        let sw = (scw >> (8 * (ib & 6) + 6 * (ib & 1))) as usize;
                        let c = sc2(sw & 7, (sw >> 3) & 7);
                        for t in 0..T {
                            s[t][ib & 1] = step(s[t][ib & 1], m, g, c, x[t].q.add(256 * b + 32 * ib));
                        }
                    }
                    let d = half(iq1_d(scw)) * 0.125;
                    for t in 0..T {
                        let v = _mm256_cvtepi32_ps(_mm256_add_epi32(s[t][0], s[t][1]));
                        acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * *x[t].qd.add(b)), v, acc[t]);
                    }
                }
                std::array::from_fn(|t| hsum(acc[t]))
            }
        }
    };
}

q8_kernels!(q8_avx2, "avx2,fma,f16c,bmi1,bmi2", |a, p, s| _mm256_add_epi32(a, _mm256_madd_epi16(p, s)));
q8_kernels!(q8_vnni, "avx2,fma,f16c,bmi1,bmi2,avxvnni", |a, p, s| _mm256_dpwssd_avx_epi32(a, p, s));

// ---------------------------------------------------------------- scalar (tests, CPUs without AVX2)

unsafe fn scalar<const F: u32, const Q8: bool, const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
    let fmt = QuantFormat::from_ggml_type(F).expect("kernel format");
    let bb = fmt.block_bytes();
    let mut v = [0.0f32; 256];
    let mut acc = [0.0f64; T];
    for b in 0..nb {
        ds_quant::decode_blocks(fmt, std::slice::from_raw_parts(w.add(b * bb), bb), &mut v).expect("one block");
        for (a, x) in acc.iter_mut().zip(x) {
            let mut s = 0.0f64;
            for (i, &v) in v.iter().enumerate() {
                let xi = if Q8 { *x.q.add(256 * b + i) as f64 } else { *x.x.add(256 * b + i) as f64 };
                s += v as f64 * xi;
            }
            *a += if Q8 { s * *x.qd.add(b) as f64 } else { s };
        }
    }
    acc.map(|a| a as f32)
}

// ---------------------------------------------------------------- dispatch

/// How the products are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arith {
    /// f32 activations.
    Exact,
    /// Activations rounded to int8 with one scale per 256 values.
    Q8,
    /// Activations rounded to 16 bits with one scale per 256 values: an expert's output is off by 1e-4 (8 bits: 2e-2), in two thirds to four fifths of the time of f32. A CPU
    /// without the instructions (AVX-VNNI, GFNI) computes in f32.
    Fine,
}

/// Instruction set of the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    /// Plain Rust.
    Scalar,
    /// AVX2, FMA, F16C, BMI1/2.
    Avx2,
    /// The same with AVX-VNNI (used by `Q8` only).
    AvxVnni,
}

impl Isa {
    /// The best one this CPU has.
    pub fn detect() -> Isa {
        let base = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2");
        match (base, is_x86_feature_detected!("avxvnni")) {
            (false, _) => Isa::Scalar,
            (true, false) => Isa::Avx2,
            (true, true) => Isa::AvxVnni,
        }
    }
}

/// `out[t] = row . x[t]` for a fixed number of activations (`x` and `out` point to that many).
pub type RowFn = unsafe fn(w: *const u8, nb: usize, x: *const Act, out: *mut f32);

/// Kernels for 1, 2, 3 and 4 activations at once.
pub type RowFns = [RowFn; 4];

macro_rules! fns {
    ($($f:tt)+) => {{
        unsafe fn go<const T: usize>(w: *const u8, nb: usize, x: *const Act, out: *mut f32) {
            // SAFETY: the caller passes T activations and room for T results, and picked an ISA the CPU has.
            *(out as *mut [f32; T]) = $($f)+::<T>(w, nb, &*(x as *const [Act; T]));
        }
        [go::<1>, go::<2>, go::<3>, go::<4>]
    }};
}

macro_rules! scalar_fns {
    ($id:literal, $q8:literal) => {{
        unsafe fn go<const T: usize>(w: *const u8, nb: usize, x: *const Act, out: *mut f32) {
            // SAFETY: as in `fns`.
            *(out as *mut [f32; T]) = scalar::<$id, $q8, T>(w, nb, &*(x as *const [Act; T]));
        }
        [go::<1>, go::<2>, go::<3>, go::<4>]
    }};
}

/// The kernels of a format; `None` for a format the lane does not compute.
pub fn row_fns(fmt: QuantFormat, arith: Arith, isa: Isa) -> Option<RowFns> {
    use QuantFormat::*;
    Some(match (fmt, arith, isa) {
        (IQ1M, Arith::Exact, Isa::Scalar) => scalar_fns!(29, false),
        (IQ2XXS, Arith::Exact, Isa::Scalar) => scalar_fns!(16, false),
        (IQ2XS, Arith::Exact, Isa::Scalar) => scalar_fns!(17, false),
        (IQ1M, Arith::Q8, Isa::Scalar) => scalar_fns!(29, true),
        (IQ2XXS, Arith::Q8, Isa::Scalar) => scalar_fns!(16, true),
        (IQ2XS, Arith::Q8, Isa::Scalar) => scalar_fns!(17, true),
        (IQ1M, Arith::Exact, _) => fns!(iq1_f32),
        (IQ2XXS, Arith::Exact, _) => fns!(xxs_f32),
        (IQ2XS, Arith::Exact, _) => fns!(xs_f32),
        (IQ1M, Arith::Q8, Isa::Avx2) => fns!(q8_avx2::iq1),
        (IQ2XXS, Arith::Q8, Isa::Avx2) => fns!(q8_avx2::xxs),
        (IQ2XS, Arith::Q8, Isa::Avx2) => fns!(q8_avx2::xs),
        (IQ1M, Arith::Q8, Isa::AvxVnni) => fns!(q8_vnni::iq1),
        (IQ2XXS, Arith::Q8, Isa::AvxVnni) => fns!(q8_vnni::xxs),
        (IQ2XS, Arith::Q8, Isa::AvxVnni) => fns!(q8_vnni::xs),
        _ => return None,
    })
}

/// ggml's Q8_K rounding of 256 values: `q = min(127, rint(x * -127 / m))`, `m` the value of largest magnitude;
/// returns the scale `-m / 127`. A NaN makes the scale NaN, so that it shows in the result as in f32 arithmetic.
pub fn quant256(x: &[f32], q: &mut [i8]) -> f32 {
    let mut m = 0.0f32;
    for &v in x {
        // no value compares greater than a NaN, so it stays
        if v.abs() > m.abs() || v.is_nan() {
            m = v;
        }
    }
    if m == 0.0 {
        q.fill(0);
        return 0.0;
    }
    let inv = -127.0 / m;
    for (q, &v) in q.iter_mut().zip(x) {
        *q = (inv * v).round_ties_even() as i8;
    }
    1.0 / inv
}
