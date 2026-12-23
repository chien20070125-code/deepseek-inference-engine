//! Packed KV memory rows (kernels/pack.h has the layouts): the CPU pack / unpack (same bytes as the GPU's), the
//! window ring index helper, and the FFI of the bulk kernels.

use crate::{check, CudaError};
use std::ffi::c_void;
use std::ops::Range;

pub const KV_D: usize = 512;
pub const KEY_D: usize = 128;
/// Window length: rows a query sees, itself included.
pub const RING: u64 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fmt {
    /// Window ring row, FP8 (ds-ref `fp8_round`).
    Fp8 = 1,
    /// Compressed KV row, FP4 with E4M3 scales (`fp4_round_e4m3`).
    Fp4 = 2,
    /// Index key, FP4 with power-of-two scales (`fp4_round_pow2`).
    Fp4p = 3,
}

impl Fmt {
    pub const fn values(self) -> usize {
        match self {
            Fmt::Fp8 | Fmt::Fp4 => KV_D,
            Fmt::Fp4p => KEY_D,
        }
    }
    pub const fn row_bytes(self) -> usize {
        match self {
            Fmt::Fp8 => 528,
            Fmt::Fp4 => 288,
            Fmt::Fp4p => 80,
        }
    }
}

/// The one or two pieces of a ring of `size` rows (position p in row p % size) that hold the positions `at`: first ring row, offset in
/// `at`, number of rows.
pub fn ring_parts(at: Range<usize>, size: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    assert!(at.len() <= size, "{} positions in a ring of {size}", at.len());
    let slot = at.start % size;
    let first = at.len().min(size - slot);
    [(slot, 0, first), (0, first, at.len() - first)].into_iter().filter(|p| p.2 > 0)
}

/// Code of the E4M3FN value nearest to `x` (ties to even), saturating at 448 (0x7e); the sign is kept.
fn e4m3_code(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 24) & 0x80) as u8;
    let a = (x.abs() as f64).min(448.0);
    let code = if a < 1.0 / 64.0 {
        (a * 512.0).round_ties_even() as u32
    } else {
        let e = ((a.to_bits() >> 52) as i32) - 1023; // a is a normal f64 here
        let m = (a * 2f64.powi(3 - e)).round_ties_even() as u32; // 8 ..= 16; 16 carries into the exponent
        (((e + 7) as u32) << 3) + m - 8
    };
    sign | code.min(0x7e) as u8
}

fn e4m3_value(c: u8) -> f32 {
    if c & 0x7f == 0x7f {
        return f32::NAN; // rows nobody wrote are filled with 0xff
    }
    let (e, m) = (((c >> 3) & 15) as i32, (c & 7) as f32);
    let a = if e == 0 { m * (1.0 / 512.0) } else { (8.0 + m) * pow2(e - 10) };
    if c & 0x80 != 0 {
        -a
    } else {
        a
    }
}

/// 2^e for a normal f32.
fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// UE8M0 byte of `2^ceil(log2 v)`, v a positive normal f32.
fn pow2_ceil_byte(v: f32) -> u8 {
    let b = v.to_bits();
    ((b >> 23) + u32::from(b & 0x7f_ffff != 0)) as u8
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// E2M1 code (sign << 3 | index) of `v` in [-6, 6], nearest, ties to the even index.
fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let i = [a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5.0].iter().filter(|&&t| t).count();
    i as u8 | (((v.to_bits() >> 31) as u8) << 3)
}

fn e2m1_value(c: u8) -> f32 {
    f32::from_bits(E2M1[(c & 7) as usize].to_bits() | (((c & 8) as u32) << 28))
}

fn amax(g: &[f32], floor: f32) -> f32 {
    g.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(floor)
}

/// Pack one raw (unrounded) row; `raw` and `out` have the format's sizes. NaN / infinity are not supported.
pub fn pack_row(fmt: Fmt, raw: &[f32], out: &mut [u8]) {
    assert_eq!((raw.len(), out.len()), (fmt.values(), fmt.row_bytes()));
    out.fill(0);
    match fmt {
        Fmt::Fp8 => {
            for (g, x) in raw.chunks(32).enumerate() {
                let sb = pow2_ceil_byte(amax(x, 1e-4) / 448.0);
                let s = f32::from_bits((sb as u32) << 23);
                for (i, &v) in x.iter().enumerate() {
                    out[g * 32 + i] = e4m3_code((v / s).clamp(-448.0, 448.0));
                }
                out[KV_D + g] = sb;
            }
        }
        Fmt::Fp4 => {
            for (g, x) in raw.chunks(16).enumerate() {
                let sc = e4m3_code(amax(x, 6.0 * (1.0 / 512.0)) / 6.0);
                let s = e4m3_value(sc);
                for (i, &v) in x.iter().enumerate() {
                    let j = g * 16 + i;
                    out[j / 2] |= e2m1_code((v / s).clamp(-6.0, 6.0)) << ((j & 1) * 4);
                }
                out[KV_D / 2 + g] = sc;
            }
        }
        Fmt::Fp4p => {
            for (g, x) in raw.chunks(32).enumerate() {
                let sb = pow2_ceil_byte(amax(x, 6.0 * f32::MIN_POSITIVE) / 6.0);
                let s = f32::from_bits((sb as u32) << 23);
                for (i, &v) in x.iter().enumerate() {
                    let j = g * 32 + i;
                    out[j / 2] |= e2m1_code((v / s).clamp(-6.0, 6.0)) << ((j & 1) * 4);
                }
                out[KEY_D / 2 + g] = sb;
            }
        }
    }
}

/// The f32 values of one packed row.
pub fn unpack_row(fmt: Fmt, row: &[u8], out: &mut [f32]) {
    assert_eq!((out.len(), row.len()), (fmt.values(), fmt.row_bytes()));
    let ue = |b: u8| f32::from_bits((b as u32) << 23);
    for (i, o) in out.iter_mut().enumerate() {
        let nib = || row[i / 2] >> ((i & 1) * 4);
        *o = match fmt {
            Fmt::Fp8 => e4m3_value(row[i]) * ue(row[KV_D + i / 32]),
            Fmt::Fp4 => e2m1_value(nib()) * e4m3_value(row[KV_D / 2 + i / 16]),
            Fmt::Fp4p => e2m1_value(nib()) * ue(row[KEY_D / 2 + i / 32]),
        };
    }
}

/// The f32 values of whole packed rows.
pub fn unpack(fmt: Fmt, rows: &[u8]) -> Vec<f32> {
    let mut v = vec![0.0; rows.len() / fmt.row_bytes() * fmt.values()];
    rows.chunks_exact(fmt.row_bytes()).zip(v.chunks_exact_mut(fmt.values())).for_each(|(r, o)| unpack_row(fmt, r, o));
    v
}

/// Whole rows of values that ds-ref has rounded already (reference dumps): the bytes that unpack to exactly these values. A row of
/// NaN becomes 0xff bytes, as in memory nobody wrote.
pub fn pack_rounded(fmt: Fmt, v: &[f32]) -> Result<Vec<u8>, String> {
    let (d, codes) = (fmt.values(), fmt.values() * if fmt == Fmt::Fp8 { 8 } else { 4 } / 8);
    let per = if fmt == Fmt::Fp4 { 16 } else { 32 };
    let mut out = vec![0xffu8; v.len() / d * fmt.row_bytes()];
    for (n, (raw, row)) in v.chunks_exact(d).zip(out.chunks_exact_mut(fmt.row_bytes())).enumerate() {
        if raw.iter().all(|x| x.is_nan()) {
            continue;
        }
        pack_row(fmt, raw, row);
        for (g, x) in raw.chunks(per).enumerate() {
            // the scale of the raw row may have been another one than the scale its rounded values lead to
            let first = row[codes + g];
            let same = (0..=255u8).map(|k| first.wrapping_add(k)).any(|sb| {
                let s = if fmt == Fmt::Fp4 { e4m3_value(sb) } else { f32::from_bits((sb as u32) << 23) };
                row[codes + g] = sb;
                x.iter().enumerate().all(|(i, &want)| {
                    let (j, q) = (g * per + i, want / s);
                    let got = if fmt == Fmt::Fp8 {
                        row[j] = e4m3_code(q);
                        e4m3_value(row[j])
                    } else {
                        let c = e2m1_code(q);
                        row[j / 2] = row[j / 2] & (0xf0 >> ((j & 1) * 4)) | c << ((j & 1) * 4);
                        e2m1_value(c)
                    };
                    got * s == want
                })
            });
            if !same {
                return Err(format!("row {n}, values from {}: not rounded to {fmt:?}", g * per));
            }
        }
    }
    Ok(out)
}

/// Bookkeeping of one window ring of `slots` rows: position p lives in slot `p % slots`, a query at p sees
/// `max(0, p - 127) ..= p`. With `slots == 128` a row must be attended before the next one is written; writing T rows
/// and then attending them needs `slots >= 128 + T - 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ring {
    slots: u64,
    /// Positions `held()` are in the ring.
    lo: u64,
    len: u64,
}

impl Ring {
    pub fn new(slots: u64) -> Ring {
        assert!(slots >= RING);
        Ring { slots, lo: 0, len: 0 }
    }
    pub fn slot(&self, pos: u64) -> u64 {
        pos % self.slots
    }
    /// Positions written so far (the next position to write).
    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Positions whose rows are in the ring.
    pub fn held(&self) -> Range<u64> {
        self.lo..self.len
    }
    /// Positions a query at `pos` attends to (window only).
    pub fn window(pos: u64) -> Range<u64> {
        pos.saturating_sub(RING - 1)..pos + 1
    }
    /// Rows `len .. len + n` were written.
    pub fn push(&mut self, n: u64) {
        self.len += n;
        self.lo = self.lo.max(self.len.saturating_sub(self.slots));
    }
    /// May a query at `pos` (already written) read its whole window now?
    pub fn valid(&self, pos: u64) -> bool {
        pos < self.len && Ring::window(pos).start >= self.lo
    }
    /// Forget positions `>= len`. Returns the positions that must be written again (from a saved copy or recomputed)
    /// before a query at `len`: their slots were overwritten by the dropped rows. Empty = nothing to do.
    pub fn truncate(&mut self, len: u64) -> Range<u64> {
        assert!(len <= self.len, "truncate past the end");
        self.len = len;
        self.lo = self.lo.min(len);
        let need = len.saturating_sub(RING - 1);
        need..self.lo.max(need)
    }
    /// The rows returned by `truncate` were written back.
    pub fn restored(&mut self, rows: Range<u64>) {
        if rows.start < self.lo {
            assert!(rows.end >= self.lo, "restored rows leave a hole");
            self.lo = rows.start;
        }
    }
}

extern "C" {
    fn dsp_row_bytes(fmt: i32) -> i32;
    fn dsp_row_values(fmt: i32) -> i32;
    fn dsp_pack(fmt: i32, raw: *const f32, n: u64, out: *mut u8, stream: *mut c_void) -> i32;
    fn dsp_unpack(fmt: i32, rows: *const u8, n: u64, out: *mut f32, how: i32, stream: *mut c_void) -> i32;
    fn dsp_bench_attn(variant: i32, q: *const f32, wf: *const f32, cf: *const f32, wp: *const u8, cp: *const u8, sinks: *const f32, out: *mut f32, iters: i32, out_ms: *mut f64) -> i32;
}

/// (values, bytes) of one row as the CUDA side has them.
pub fn device_row_shape(fmt: Fmt) -> (usize, usize) {
    unsafe { (dsp_row_values(fmt as i32) as usize, dsp_row_bytes(fmt as i32) as usize) }
}

/// # Safety
/// `raw` holds `n` rows of f32 and `out` room for `n` packed rows, both device memory (`out` 16-byte aligned).
pub unsafe fn pack_device(fmt: Fmt, raw: *const f32, n: usize, out: *mut u8) -> Result<(), CudaError> {
    check(dsp_pack(fmt as i32, raw, n as u64, out, std::ptr::null_mut()))
}

/// # Safety
/// `rows` holds `n` packed rows and `out` room for `n` f32 rows, both device memory. `chunked` picks the 16-value
/// accessors instead of the single-value ones.
pub unsafe fn unpack_device(fmt: Fmt, rows: *const u8, n: usize, out: *mut f32, chunked: bool) -> Result<(), CudaError> {
    check(dsp_unpack(fmt as i32, rows, n as u64, out, chunked as i32, std::ptr::null_mut()))
}

/// # Safety
/// Device pointers: q [64][512], win_f [128][512], comp_f [512][512], win_p 128 FP8 rows, comp_p 512 FP4 rows,
/// sinks [64], out [64][512]. Returns ms per launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bench_attn(variant: i32, q: *const f32, win_f: *const f32, comp_f: *const f32, win_p: *const u8, comp_p: *const u8, sinks: *const f32, out: *mut f32, iters: i32) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(dsp_bench_attn(variant, q, win_f, comp_f, win_p, comp_p, sinks, out, iters, &mut ms))?;
    Ok(ms)
}
