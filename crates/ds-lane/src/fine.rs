//! Row kernels for `Arith::Fine`: weights as whole numbers of 16 bits with their scale multiplied in, activations rounded to 16 bits with one scale per
//! 256 values. All sums within a block of 256 are whole numbers and exact, so it does not matter for the bits which kernel adds them up in which order:
//! one with 256-bit registers for the fast cores, and one with 128 bits for the others, which cut wider ones in two.
//!
//! What limits them are loads: 32 weights are four entries of a table, and a core does two or three loads a cycle. So a row is taken apart with vector instructions first (indices,
//! signs, scales), and a second pass only looks up, multiplies and adds.

use crate::kern::{Act, RowFns};
use crate::tab::{Al, IQ1_DB};
use ds_quant::tables::{IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use ds_quant::QuantFormat;
use std::arch::{asm, x86_64::*};

/// Largest value of a rounded activation. 32 products with weights of up to 43 * 31 fit into 32 bits, so a block has two times four sums.
const TOP: f32 = 32767.0;

/// Does this CPU have what the kernels need?
pub fn there() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("gfni")
}

/// Round 256 values. Returns the scale; NaN if a value is not finite.
///
/// # Safety
/// 256 values, room for 256 numbers, and [`there`].
#[target_feature(enable = "avx2,fma")]
pub unsafe fn round256(x: *const f32, q: *mut i16) -> f32 {
    let mut top = _mm256_setzero_si256();
    let abs = _mm256_set1_epi32(0x7fff_ffff);
    for i in 0..32 {
        // as whole numbers the magnitudes have the same order, with infinity and NaN at the top
        top = _mm256_max_epi32(top, _mm256_and_si256(_mm256_loadu_si256(x.add(8 * i) as *const __m256i), abs));
    }
    let mut v = [0u32; 8];
    _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, top);
    let m = f32::from_bits(v.into_iter().max().unwrap_or(0));
    if !m.is_finite() {
        return f32::NAN;
    }
    let up = TOP / m;
    if !up.is_finite() {
        std::ptr::write_bytes(q, 0, 256);
        return 0.0;
    }
    let s = _mm256_set1_ps(up);
    for i in 0..16 {
        let at = |k: usize| _mm256_cvtps_epi32(_mm256_mul_ps(s, _mm256_loadu_ps(x.add(16 * i + 8 * k))));
        _mm256_storeu_si256(q.add(16 * i) as *mut __m256i, _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(at(0), at(1))));
    }
    m / TOP
}

const fn wide<const N: usize>(g: &[u64; N]) -> [[i16; 8]; N] {
    let mut out = [[0i16; 8]; N];
    let mut i = 0;
    while i < N {
        let b = g[i].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            out[i][j] = b[j] as i8 as i16;
            j += 1;
        }
        i += 1;
    }
    out
}
const fn signs() -> [[i16; 8]; 128] {
    let mut out = [[1i16; 8]; 128];
    let mut i = 0;
    while i < 128 {
        let mut j = 0;
        while j < 8 {
            if (KSIGNS_IQ2XS[i] >> j) & 1 != 0 {
                out[i][j] = -1;
            }
            j += 1;
        }
        i += 1;
    }
    out
}
/// The signs of 8 values as 1 and -1.
static SIGN_W: Al<[[i16; 8]; 128]> = Al(signs());
/// The magnitudes with 16 bits each: 4 and 8 KB. (IQ1_M would need 64 KB, more than the first cache, and stays with bytes.)
static XXS_W: Al<[[i16; 8]; 256]> = Al(wide(&IQ2XXS_GRID));
static XS_W: Al<[[i16; 8]; 512]> = Al(wide(&IQ2XS_GRID));

/// 32 bytes, each made from its number.
macro_rules! bytes {
    ($name:ident, |$i:ident| $e:expr) => {
        static $name: Al<[u8; 32]> = Al({
            let mut t = [0u8; 32];
            let mut $i = 0usize;
            while $i < 32 {
                t[$i] = $e as u8;
                $i += 1;
            }
            t
        });
    };
}
// 0x80 for the numbers with an odd count of ones
bytes!(ODD, |i| if (i as u32 % 16).count_ones() % 2 == 1 { 0x80 } else { 0 });
// for the scales of 16 half groups: byte k twice in 32 bits, 0 to 7 and 8 to 15
bytes!(TWICE_LO, |i| if i % 2 == 0 { i / 4 } else { 0x80 });
bytes!(TWICE_HI, |i| if i % 2 == 0 { 8 + i / 4 } else { 0x80 });
// the sign bits of 8 values in 16 bits each: bit k twice, and the byte that has them (four bytes: of 32 values)
bytes!(BITS, |i| 1 << (i % 16 / 2));
bytes!(SIGN_LO, |i| i / 16);
bytes!(SIGN_HI, |i| 2 + i / 16);

/// Most blocks of a row.
pub const MOST: usize = 32;

/// A row taken apart: per 8 values the place of their magnitudes in the table (in units of 8 bytes), their signs as bits, per 16 values the scale (twice in 32 bits), per block
/// its own scale. In the order of the values.
#[repr(C, align(64))]
struct Parts {
    at: [[u16; 32]; MOST],
    c: [[u32; 16]; MOST],
    sign: [[u32; 8]; MOST],
    d: [f32; MOST],
}

#[inline(always)]
unsafe fn rd<V: Copy>(p: *const u8, off: usize) -> V {
    (p.add(off) as *const V).read_unaligned()
}

macro_rules! kernels {
    ($m:ident, $feat:literal, $wide:literal) => {
        mod $m {
            use super::*;
            /// Registers of 256 bits.
            const WIDE: bool = $wide;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn k32(t: &'static Al<[u8; 32]>) -> __m256i {
                _mm256_load_si256(t.0.as_ptr() as *const __m256i)
            }
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn put<V>(to: &mut V, v: __m256i, i: usize) {
                _mm256_store_si256((to as *mut V as *mut __m256i).add(i), v);
            }
            /// `2 s + 1` for 16 scales `s`.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn scales(to: &mut [u32; 16], s: __m128i) {
                let c = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s, s), _mm_set1_epi8(1)));
                put(to, _mm256_shuffle_epi8(c, k32(&TWICE_LO)), 0);
                put(to, _mm256_shuffle_epi8(c, k32(&TWICE_HI)), 1);
            }
            /// 7 signs a byte, and the eighth one, which makes their product +1.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn eighth(v: __m256i) -> __m256i {
                let (nib, odd) = (_mm256_set1_epi8(15), k32(&ODD));
                let p = _mm256_xor_si256(_mm256_shuffle_epi8(odd, _mm256_and_si256(v, nib)), _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16::<4>(v), nib)));
                _mm256_or_si256(v, p)
            }
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn half(h: u16) -> f32 {
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) * 0.125
            }
            #[inline(always)]
            unsafe fn ahead(p: *const u8) {
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1536) as *const i8);
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn part_iq1(w: *const u8, nb: usize, o: &mut Parts) {
                let nib = _mm_set1_epi8(15);
                for b in 0..nb {
                    let p = w.add(56 * b);
                    ahead(p);
                    // 12 bits an index: a byte, and 4 bits above it
                    let (q, h) = (_mm256_loadu_si256(p as *const __m256i), _mm_loadu_si128(p.add(32) as *const __m128i));
                    let (lo, hi) = (_mm_and_si128(h, nib), _mm_and_si128(_mm_srli_epi16::<4>(h), nib));
                    let n = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
                    let (a, c) = (_mm256_unpacklo_epi8(q, n), _mm256_unpackhi_epi8(q, n));
                    put(&mut o.at[b], _mm256_permute2x128_si256::<0x20>(a, c), 0);
                    put(&mut o.at[b], _mm256_permute2x128_si256::<0x31>(a, c), 1);
                    // 16 scales of 3 bits, and a quarter of the block's own scale above each four of them
                    let sc: u64 = rd(p, 48);
                    let s = _pext_u64(sc, 0x0fff_0fff_0fff_0fff);
                    scales(&mut o.c[b], _mm_set_epi64x(_pdep_u64(s >> 24, 0x0707_0707_0707_0707) as i64, _pdep_u64(s, 0x0707_0707_0707_0707) as i64));
                    o.d[b] = half(_pext_u64(sc, 0xf000_f000_f000_f000) as u16);
                }
            }
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn part_xxs(w: *const u8, nb: usize, o: &mut Parts) {
                for b in 0..nb {
                    let p = w.add(66 * b);
                    ahead(p);
                    let of = |off: usize| _mm256_castsi256_ps(_mm256_loadu_si256(p.add(off) as *const __m256i));
                    let line = |v: __m256i| _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
                    // of each 32 values a word with four indices, and one with four times 7 signs and the scale
                    let m = line(_mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(of(2), of(34))));
                    let v = line(_mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(of(2), of(34))));
                    let at = |v: __m128i| _mm256_slli_epi16::<1>(_mm256_cvtepu8_epi16(v));
                    put(&mut o.at[b], at(_mm256_castsi256_si128(m)), 0);
                    put(&mut o.at[b], at(_mm256_extracti128_si256::<1>(m)), 1);
                    let f = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                    let s = _mm256_or_si256(
                        _mm256_or_si256(f(v, 0x7f), f(_mm256_slli_epi32::<1>(v), 0x7f00)),
                        _mm256_or_si256(f(_mm256_slli_epi32::<2>(v), 0x7f_0000), f(_mm256_slli_epi32::<3>(v), 0x7f00_0000)),
                    );
                    put(&mut o.sign[b], if WIDE { eighth(s) } else { _mm256_add_epi8(s, s) }, 0);
                    // the scale of 32 values, twice in 32 bits
                    let c = _mm256_or_si256(f(_mm256_srli_epi32::<27>(v), 0x1e), _mm256_set1_epi32(1));
                    put(&mut o.c[b], _mm256_or_si256(c, _mm256_slli_epi32::<16>(c)), 0);
                    o.d[b] = half(rd(p, 0));
                }
            }
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn part_xs(w: *const u8, nb: usize, o: &mut Parts) {
                let nib = _mm_set1_epi8(15);
                for b in 0..nb {
                    let p = w.add(74 * b);
                    ahead(p);
                    // 9 bits for the magnitudes of 8 values, 7 for their signs
                    let (q0, q1) = (_mm256_loadu_si256(p.add(2) as *const __m256i), _mm256_loadu_si256(p.add(34) as *const __m256i));
                    let at = |q| _mm256_and_si256(_mm256_add_epi16(q, q), _mm256_set1_epi16(1022));
                    put(&mut o.at[b], at(q0), 0);
                    put(&mut o.at[b], at(q1), 1);
                    let s = _mm256_packus_epi16(_mm256_srli_epi16::<9>(q0), _mm256_srli_epi16::<9>(q1));
                    let s = _mm256_permute4x64_epi64::<0b11_01_10_00>(s);
                    put(&mut o.sign[b], if WIDE { eighth(s) } else { _mm256_add_epi8(s, s) }, 0);
                    let h = _mm_loadl_epi64(p.add(66) as *const __m128i);
                    scales(&mut o.c[b], _mm_unpacklo_epi8(_mm_and_si128(h, nib), _mm_and_si128(_mm_srli_epi16::<4>(h), nib)));
                    o.d[b] = half(rd(p, 0));
                }
            }

            /// `sum += w * x`, in pairs. In assembly, because the compiler makes two instructions of it to break the chain, which four sums do here.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn dot(sum: &mut __m256i, w: __m256i, x: *const i16) {
                if WIDE {
                    asm!("{{vex}} vpdpwssd {s}, {w}, ymmword ptr [{x}]", s = inout(ymm_reg) *sum, w = in(ymm_reg) w, x = in(reg) x, options(pure, readonly, nostack, preserves_flags));
                } else {
                    asm!("{{vex}} vpdpwssd {s:x}, {w:x}, xmmword ptr [{x}]", s = inout(ymm_reg) *sum, w = in(ymm_reg) w, x = in(reg) x, options(pure, readonly, nostack, preserves_flags));
                }
            }

            /// Four numbers of 16 bits, with one load.
            #[inline(always)]
            unsafe fn four(p: *const u16) -> [usize; 4] {
                let q = (p as *const u64).read() as usize;
                [q & 0xffff, (q >> 16) & 0xffff, (q >> 32) & 0xffff, q >> 48]
            }
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn all32(p: *const u32) -> __m256i {
                _mm256_castps_si256(_mm256_broadcast_ss(&*(p as *const f32)))
            }

            /// 32 weights with their scales and signs, times those of the rows. `s`: two sums a row.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn group<const T: usize, const KIND: usize>(tab: *const u8, o: &Parts, b: usize, g: usize, x: &[Act; T], s: &mut [[__m256i; 2]; T]) {
                let i = four(o.at[b].as_ptr().add(4 * g));
                let e = |k: usize| tab.add(8 * i[k]) as *const __m128i;
                let c = o.c[b].as_ptr();
                let c = if KIND == 1 { let c = all32(c.add(g)); [c, c] } else { [all32(c.add(2 * g)), all32(c.add(2 * g + 1))] };
                let at = |t: usize| (x[t].q as *const i16).add(256 * b + 32 * g);
                if WIDE {
                    let two = |j: usize, k: usize| match KIND {
                        0 => _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(_mm_loadl_epi64(e(j)), _mm_loadl_epi64(e(k)))),
                        _ => _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_load_si128(e(j))), _mm_load_si128(e(k))),
                    };
                    let mut w = [two(0, 1), two(2, 3)];
                    if KIND > 0 {
                        let sg = all32(o.sign[b].as_ptr().add(g));
                        let neg = |w: __m256i, of: __m256i| {
                            // a matrix of 8 equal rows takes bit k for byte 1 << k: 0xfefe where the sign is set, 0x0101 where not
                            _mm256_sign_epi16(w, _mm256_gf2p8affine_epi64_epi8::<1>(k32(&BITS), _mm256_shuffle_epi8(sg, of)))
                        };
                        w = [neg(w[0], k32(&SIGN_LO)), neg(w[1], k32(&SIGN_HI))];
                    }
                    let w = [_mm256_mullo_epi16(w[0], c[0]), _mm256_mullo_epi16(w[1], c[1])];
                    for t in 0..T {
                        dot(&mut s[t][0], w[0], at(t));
                        dot(&mut s[t][1], w[1], at(t).add(16));
                    }
                } else {
                    let get = |k: usize| if KIND == 0 { _mm_cvtepi8_epi16(_mm_loadl_epi64(e(k))) } else { _mm_load_si128(e(k)) };
                    let mut w = [get(0), get(1), get(2), get(3)];
                    if KIND > 0 {
                        let q = *(o.sign[b].as_ptr().add(g)) as usize;
                        let sg = |i: usize| _mm_load_si128((SIGN_W.0.as_ptr() as *const u8).add(8 * i) as *const __m128i);
                        w = [_mm_sign_epi16(w[0], sg(q & 255)), _mm_sign_epi16(w[1], sg((q >> 8) & 255)), _mm_sign_epi16(w[2], sg((q >> 16) & 255)), _mm_sign_epi16(w[3], sg(q >> 24))];
                    }
                    for k in 0..4 {
                        let w = _mm256_castsi128_si256(_mm_mullo_epi16(w[k], _mm256_castsi256_si128(c[k / 2])));
                        for t in 0..T {
                            dot(&mut s[t][k & 1], w, at(t).add(8 * k));
                        }
                    }
                }
            }

            /// `KIND`: 0 IQ1_M (no signs, a scale for 16 values), 1 IQ2_XXS (signs, one for 32), 2 IQ2_XS (signs, one for 16).
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn sums<const T: usize, const KIND: usize>(o: &Parts, nb: usize, x: &[Act; T]) -> [f32; T] {
                let tab = match KIND {
                    0 => IQ1_DB.0.as_ptr() as *const u8,
                    1 => XXS_W.0.as_ptr() as *const u8,
                    _ => XS_W.0.as_ptr() as *const u8,
                };
                let mut acc = [_mm_setzero_ps(); T];
                for b in 0..nb {
                    // two pairs of sums a row, so that eight groups do not wait for each other
                    let (mut s, mut r) = ([[_mm256_setzero_si256(); 2]; T], [[_mm256_setzero_si256(); 2]; T]);
                    for g in 0..4 {
                        group::<T, KIND>(tab, o, b, 2 * g, x, &mut s);
                        group::<T, KIND>(tab, o, b, 2 * g + 1, x, if T < 3 { &mut r } else { &mut s });
                    }
                    for t in 0..T {
                        if T < 3 {
                            (0..2).for_each(|k| s[t][k] = _mm256_add_epi32(s[t][k], r[t][k]));
                        }
                        // values 0 to 7 of every 16, and 8 to 15: the halves of a wide register, or a sum each
                        let (a, b16) = if WIDE {
                            let v = _mm256_add_epi32(s[t][0], s[t][1]);
                            (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
                        } else {
                            (_mm256_castsi256_si128(s[t][0]), _mm256_castsi256_si128(s[t][1]))
                        };
                        let v = _mm_add_ps(_mm_cvtepi32_ps(a), _mm_cvtepi32_ps(b16));
                        acc[t] = _mm_fmadd_ps(_mm_set1_ps(o.d[b] * *x[t].qd.add(b)), v, acc[t]);
                    }
                }
                std::array::from_fn(|t| {
                    let s = _mm_add_ps(acc[t], _mm_movehl_ps(acc[t], acc[t]));
                    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
                })
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn iq1<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let mut o = std::mem::MaybeUninit::<Parts>::uninit();
                let o = &mut *o.as_mut_ptr();
                part_iq1(w, nb, o);
                sums::<T, 0>(o, nb, x)
            }
            #[target_feature(enable = $feat)]
            pub unsafe fn xxs<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let mut o = std::mem::MaybeUninit::<Parts>::uninit();
                let o = &mut *o.as_mut_ptr();
                part_xxs(w, nb, o);
                sums::<T, 1>(o, nb, x)
            }
            #[target_feature(enable = $feat)]
            pub unsafe fn xs<const T: usize>(w: *const u8, nb: usize, x: &[Act; T]) -> [f32; T] {
                let mut o = std::mem::MaybeUninit::<Parts>::uninit();
                let o = &mut *o.as_mut_ptr();
                part_xs(w, nb, o);
                sums::<T, 2>(o, nb, x)
            }
        }
    };
}

kernels!(fast, "avx2,fma,f16c,bmi1,bmi2,avxvnni,gfni", true);
kernels!(slow, "avx2,fma,f16c,bmi1,bmi2,avxvnni,gfni", false);

macro_rules! fns {
    ($($f:tt)+) => {{
        unsafe fn go<const T: usize>(w: *const u8, nb: usize, x: *const Act, out: *mut f32) {
            // SAFETY: the caller passes T activations and room for T results, and has asked `there`.
            *(out as *mut [f32; T]) = $($f)+::<T>(w, nb, &*(x as *const [Act; T]));
        }
        [go::<1>, go::<2>, go::<3>, go::<4>]
    }};
}

/// The kernels of a format for the fast cores and for the others, if the lane has them and the CPU can run them.
pub fn row_fns(fmt: QuantFormat) -> Option<[RowFns; 2]> {
    Some(match fmt {
        _ if !there() => return None,
        QuantFormat::IQ1M => [fns!(fast::iq1), fns!(slow::iq1)],
        QuantFormat::IQ2XXS => [fns!(fast::xxs), fns!(slow::xxs)],
        QuantFormat::IQ2XS => [fns!(fast::xs), fns!(slow::xs)],
        _ => return None,
    })
}
