//! Work stream XC: expert kernels on a re-laid-out (lossless) copy of the weights.

use crate::{check, CudaError, DevBuf, GemvJob, WFmt};
use std::ffi::c_void;

extern "C" {
    fn dsc_xc_xq(x: *const f32, k: i32, t: i32, ldx: u64, xq: *mut c_void, ns: i32, stream: *mut c_void) -> i32;
    fn dsc_xc_xq_row_bytes(k: i32, ns: i32) -> u64;
    fn dsc_xc_gemv_q(fmt: i32, r: i32, ns: i32, mode: i32, jobs: *const XqJob, nj: i32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
    fn dsc_xc_bench_q(fmt: i32, r: i32, ns: i32, mode: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, t: i32, jpl: i32, n_launch: i32, xq: *const c_void, y: *mut f32, out_ms: *mut f64) -> i32;
    fn dsc_xc_probe(op: i32, n: i32, gops: *mut f64) -> i32;
    fn dsc_xc_bench_diag(fun: i32, fmt: i32, variant: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, t: i32, jpl: i32, n_launch: i32, x: *const f32, y: *mut f32, out_ms: *mut f64) -> i32;
    fn dsc_xc_gemv_gguf(fmt: i32, r: i32, jobs: *const GemvJob, nj: i32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
    fn dsc_xc_bench_token(layers: *const crate::TokLayer, n_layers: i32, n_var: i32, t: i32, ns: i32, iters: i32, distinct: i32, out: *mut f64) -> i32;
    fn dsc_xc_diag(variant: i32, jobs: *const GemvJob, nj: i32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
}

/// Diagnostic IQ1_M kernels on the GGUF layout (variant 0..3: global/shared table x I2F/magic).
pub fn diag(variant: usize, jobs: &[GemvJob], rows: usize, k: usize, t: usize) -> Result<(), CudaError> {
    check(unsafe { dsc_xc_diag(variant as i32, jobs.as_ptr(), jobs.len() as i32, rows as i32, k as i32, t as i32, std::ptr::null_mut()) })
}

/// ms per launch; fun 0 = diag kernel `variant`, 1 = K1 dsc_gemv(variant).
#[allow(clippy::too_many_arguments)]
pub fn bench_diag(fun: i32, fmt: WFmt, variant: i32, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, t: usize, jpl: usize, n_launch: usize, x: &DevBuf, y: &DevBuf) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { dsc_xc_bench_diag(fun, fmt.id(), variant, pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, t as i32, jpl as i32, n_launch as i32, x.ptr() as *const f32, y.ptr() as *mut f32, &mut ms) })?;
    Ok(ms)
}

/// GEMV with the h16 mapping on GGUF bytes in place (half-warp per row; `r` rows per half-warp: 1, 2, 4; T in 1, 2, 4).
pub fn gemv_gguf(fmt: WFmt, r: usize, jobs: &[GemvJob], rows: usize, k: usize, t: usize) -> Result<(), CudaError> {
    check(unsafe { dsc_xc_gemv_gguf(fmt.id(), r as i32, jobs.as_ptr(), jobs.len() as i32, rows as i32, k as i32, t as i32, std::ptr::null_mut()) })
}

/// Instruction throughput probe (G lane-ops/s): op 0 FFMA, 1 IDP4A, 2 IDP2A, 3 F2I+xor (2 ops), 4 PRMT, 5 IMAD.
pub fn probe(op: i32, n: i32) -> Result<f64, CudaError> {
    let mut g = 0.0;
    check(unsafe { dsc_xc_probe(op, n, &mut g) })?;
    Ok(g)
}

// =============================================================================================
// The XC layout: a lossless, same-size re-arrangement of an IQ1_M / IQ2_XXS / IQ2_XS matrix
// (rows x K, K a multiple of 256) so that lane k (0..15) of a half-warp finds everything it needs
// for values 16k .. 16k+15 of a 256-block in one aligned 32-bit record (IQ1_M: a 28-bit record).
//
// IQ1_M  (56 B per block, per block in place): 16 records of 28 bits packed LSB-first into 14 u32:
//        rec_k = code(2k) | code(2k+1) << 12 | s_k << 24 | bit k of d16 << 27,
//        code(G) = qs[G] | qh-nibble(G) << 8 (11-bit grid index | delta-sign << 11), s_k = sub-scale k (3 bits),
//        d16 = the f16 super-scale (one bit in each of the 16 records).
// IQ2_XXS (66 B per block): plane A = [rows][nb][16] u32, rec_k = idx(l0) | idx(l1) << 8 | sgn(l0) << 16 | sgn(l1) << 23
//        | 2 bits of the 4-bit scale of the 32-value group k/2 << 30 (low half in lane 2j, high half in lane 2j+1),
//        l0 = 2(k&1), l1 = l0 + 1 (8-value sub-groups of group k/2); plane B = [rows][nb] u16 d16.
// IQ2_XS (74 B per block): plane A = [rows][nb][16] u32 rec_k = qs[2k] | qs[2k+1] << 16; plane B = [rows][nb] u64 scales
//        (the 8 GGUF scale bytes); plane C = [rows][nb] u16 d16.
// Planes follow each other in this order; total bytes = GGUF bytes. Matrix base: 16-byte aligned.
// =============================================================================================

/// Formats the XC layout covers.
pub fn xc_supported(f: WFmt) -> bool {
    matches!(f, WFmt::IQ1M | WFmt::IQ2XXS | WFmt::IQ2XS)
}

fn rd16(b: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u32
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Packs 16 records of 28 bits into 56 bytes (LSB-first).
fn pack28(rec: &[u32; 16], out: &mut [u8]) {
    let mut acc: u128 = 0;
    let mut bits = 0;
    let mut o = 0;
    for r in rec {
        acc |= ((*r & 0x0fff_ffff) as u128) << bits;
        bits += 28;
        while bits >= 8 {
            out[o] = acc as u8;
            acc >>= 8;
            bits -= 8;
            o += 1;
        }
    }
    debug_assert_eq!(o, 56);
}
fn unpack28(b: &[u8]) -> [u32; 16] {
    let mut rec = [0u32; 16];
    for (k, r) in rec.iter_mut().enumerate() {
        let bit = 28 * k;
        let mut v: u64 = 0;
        for i in 0..5 {
            let byte = bit / 8 + i;
            if byte < 56 {
                v |= (b[byte] as u64) << (8 * i);
            }
        }
        *r = ((v >> (bit % 8)) & 0x0fff_ffff) as u32;
    }
    rec
}

/// GGUF -> XC (same number of bytes). `gguf.len() == out.len() == rows * row_bytes`.
pub fn to_xc(f: WFmt, gguf: &[u8], rows: usize, k: usize, out: &mut [u8]) {
    assert!(xc_supported(f) && k % 256 == 0);
    let nb = k / 256;
    let bb = f.block_bytes();
    let nblk = rows * nb;
    assert_eq!(gguf.len(), nblk * bb);
    assert_eq!(out.len(), gguf.len());
    match f {
        WFmt::IQ1M => {
            for (b, o) in gguf.chunks_exact(56).zip(out.chunks_exact_mut(56)) {
                let sc = [rd16(b, 48), rd16(b, 50), rd16(b, 52), rd16(b, 54)];
                let d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
                let code = |g: usize| -> u32 { b[g] as u32 | (((b[32 + g / 2] as u32) >> (4 * (g & 1))) & 0xf) << 8 };
                let mut rec = [0u32; 16];
                for (kk, r) in rec.iter_mut().enumerate() {
                    let s = (sc[kk >> 2] >> (3 * (kk & 3))) & 7;
                    *r = code(2 * kk) | code(2 * kk + 1) << 12 | s << 24 | ((d16 >> kk) & 1) << 27;
                }
                pack28(&rec, o);
            }
        }
        WFmt::IQ2XXS => {
            let (pa, pb) = out.split_at_mut(nblk * 64);
            for (i, b) in gguf.chunks_exact(66).enumerate() {
                pb[2 * i..2 * i + 2].copy_from_slice(&b[0..2]);
                for kk in 0..16 {
                    let ib = kk >> 1;
                    let a0 = rd32(b, 2 + 8 * ib);
                    let a1 = rd32(b, 6 + 8 * ib);
                    let l0 = 2 * (kk & 1);
                    let l1 = l0 + 1;
                    let sb = ((a1 >> 28) >> (2 * (kk & 1))) & 3;
                    let r = ((a0 >> (8 * l0)) & 255) | ((a0 >> (8 * l1)) & 255) << 8 | ((a1 >> (7 * l0)) & 127) << 16 | ((a1 >> (7 * l1)) & 127) << 23 | sb << 30;
                    pa[(i * 16 + kk) * 4..(i * 16 + kk) * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
            }
        }
        WFmt::IQ2XS => {
            let (pa, rest) = out.split_at_mut(nblk * 64);
            let (pb, pc) = rest.split_at_mut(nblk * 8);
            for (i, b) in gguf.chunks_exact(74).enumerate() {
                pa[i * 64..i * 64 + 64].copy_from_slice(&b[2..66]);
                pb[i * 8..i * 8 + 8].copy_from_slice(&b[66..74]);
                pc[2 * i..2 * i + 2].copy_from_slice(&b[0..2]);
            }
        }
        _ => unreachable!(),
    }
}

/// XC -> GGUF (the inverse of `to_xc`; used to prove the layout is lossless).
pub fn from_xc(f: WFmt, xc: &[u8], rows: usize, k: usize, out: &mut [u8]) {
    assert!(xc_supported(f) && k % 256 == 0);
    let nb = k / 256;
    let nblk = rows * nb;
    assert_eq!(xc.len(), nblk * f.block_bytes());
    assert_eq!(out.len(), xc.len());
    match f {
        WFmt::IQ1M => {
            for (b, o) in xc.chunks_exact(56).zip(out.chunks_exact_mut(56)) {
                let rec = unpack28(b);
                let mut d16 = 0u32;
                for (kk, r) in rec.iter().enumerate() {
                    d16 |= ((r >> 27) & 1) << kk;
                }
                for g in 0..32 {
                    let c = (rec[g / 2] >> (12 * (g & 1))) & 0xfff;
                    o[g] = c as u8;
                    let nib = (c >> 8) & 0xf;
                    if g & 1 == 0 {
                        o[32 + g / 2] = nib as u8;
                    } else {
                        o[32 + g / 2] |= (nib << 4) as u8;
                    }
                }
                for w in 0..4 {
                    let mut v = 0u32;
                    for j in 0..4 {
                        v |= ((rec[4 * w + j] >> 24) & 7) << (3 * j);
                    }
                    v |= ((d16 >> (4 * w)) & 0xf) << 12;
                    o[48 + 2 * w..50 + 2 * w].copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
        }
        WFmt::IQ2XXS => {
            let (pa, pb) = xc.split_at(nblk * 64);
            for (i, o) in out.chunks_exact_mut(66).enumerate() {
                o[0..2].copy_from_slice(&pb[2 * i..2 * i + 2]);
                for ib in 0..8 {
                    let r0 = rd32(pa, (i * 16 + 2 * ib) * 4);
                    let r1 = rd32(pa, (i * 16 + 2 * ib + 1) * 4);
                    let a0 = (r0 & 255) | ((r0 >> 8) & 255) << 8 | (r1 & 255) << 16 | ((r1 >> 8) & 255) << 24;
                    let sc = (r0 >> 30) | (r1 >> 30) << 2;
                    let a1 = ((r0 >> 16) & 127) | ((r0 >> 23) & 127) << 7 | ((r1 >> 16) & 127) << 14 | ((r1 >> 23) & 127) << 21 | sc << 28;
                    o[2 + 8 * ib..6 + 8 * ib].copy_from_slice(&a0.to_le_bytes());
                    o[6 + 8 * ib..10 + 8 * ib].copy_from_slice(&a1.to_le_bytes());
                }
            }
        }
        WFmt::IQ2XS => {
            let (pa, rest) = xc.split_at(nblk * 64);
            let (pb, pc) = rest.split_at(nblk * 8);
            for (i, o) in out.chunks_exact_mut(74).enumerate() {
                o[2..66].copy_from_slice(&pa[i * 64..i * 64 + 64]);
                o[66..74].copy_from_slice(&pb[i * 8..i * 8 + 8]);
                o[0..2].copy_from_slice(&pc[2 * i..2 * i + 2]);
            }
        }
        _ => unreachable!(),
    }
}

/// GGUF -> XC of a whole expert-sized matrix using `threads` CPU threads (row ranges per thread).
pub fn to_xc_par(f: WFmt, gguf: &[u8], rows: usize, k: usize, out: &mut [u8], threads: usize) {
    if threads <= 1 || f != WFmt::IQ1M {
        // IQ2_* planes are matrix-wide: convert in one piece (still fast: a byte shuffle)
        return to_xc(f, gguf, rows, k, out);
    }
    let rb = f.row_bytes(k);
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (gi, (gc, oc)) in gguf.chunks(per * rb).zip(out.chunks_mut(per * rb)).enumerate() {
            let _ = gi;
            s.spawn(move || to_xc(f, gc, gc.len() / rb, k, oc));
        }
    });
}

/// One job of the XC integer-dot kernels (device pointers): `w` an XC matrix, `xq` T quantised input rows, `y` T x rows floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XqJob {
    pub w: *const c_void,
    pub xq: *const u8,
    pub y: *mut f32,
}

/// Bytes of one quantised input row of K values with `ns` byte planes (3 or 4).
pub fn xq_row_bytes(k: usize, ns: usize) -> usize {
    unsafe { dsc_xc_xq_row_bytes(k as i32, ns as i32) as usize }
}

/// x (T rows of K floats, row stride `ldx` floats) -> XQ (T rows of `xq_row_bytes`), default stream.
pub fn xq(x: *const f32, k: usize, t: usize, ldx: usize, out: *mut c_void, ns: usize) -> Result<(), CudaError> {
    check(unsafe { dsc_xc_xq(x, k as i32, t as i32, ldx as u64, out, ns as i32, std::ptr::null_mut()) })
}

/// Integer-dot GEMV on XC matrices; `r` rows per half-warp (1, 2, 4), `ns` 3 or 4, `swiglu`: jobs in (gate, up) pairs,
/// h = silu(gate) * up written to the gate job's y. T in 1, 2, 3, 4 (T = 3: r 1, 2, 4 only).
#[allow(clippy::too_many_arguments)]
pub fn gemv_q(fmt: WFmt, r: usize, ns: usize, swiglu: bool, jobs: &[XqJob], rows: usize, k: usize, t: usize) -> Result<(), CudaError> {
    check(unsafe { dsc_xc_gemv_q(fmt.id(), r as i32, ns as i32, swiglu as i32, jobs.as_ptr(), jobs.len() as i32, rows as i32, k as i32, t as i32, std::ptr::null_mut()) })
}

#[allow(clippy::too_many_arguments)]
pub fn bench_q(fmt: WFmt, r: usize, ns: usize, swiglu: bool, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, t: usize, jpl: usize, n_launch: usize, xq: &DevBuf, y: &DevBuf) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { dsc_xc_bench_q(fmt.id(), r as i32, ns as i32, swiglu as i32, pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, t as i32, jpl as i32, n_launch as i32, xq.ptr(), y.ptr() as *mut f32, &mut ms) })?;
    Ok(ms)
}

/// Token-window benchmark on XC matrices (`layers` = n_var * n_layers, pointers to XC copies): XQ of x, gate/up + SwiGLU,
/// XQ of h, down, combine, all in the timed CUDA graph. Returns (ms per window, sum |out| of one more window, all finite).
pub fn bench_token(layers: &[crate::TokLayer], n_layers: usize, t: usize, ns: usize, iters: usize, distinct: bool) -> Result<(f64, f64, bool), CudaError> {
    let n_var = layers.len() / n_layers;
    let mut out = [0.0f64; 3];
    check(unsafe { dsc_xc_bench_token(layers.as_ptr(), n_layers as i32, n_var as i32, t as i32, ns as i32, iters as i32, distinct as i32, out.as_mut_ptr()) })?;
    Ok((out[0], out[1], out[2] != 0.0))
}
