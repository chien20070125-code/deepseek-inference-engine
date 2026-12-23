//! One-block decoders, ported from ggml's `dequantize_row_*` (ggml `src/ggml-quants.c`, MIT; see NOTICE.md).
//!
//! Every function takes exactly one block (`b.len() == block_bytes`) and writes exactly
//! `block_values` outputs. Callers in `lib.rs` guarantee the lengths. The f32 operation order
//! follows the ggml C code so results are bit-identical to it when the C compiler does not
//! contract `a * b - c` into an FMA.

use crate::fp::{bf16_to_f32, e8m0_to_f32_half, f16_to_f32, rd_u16, rd_u32};
use crate::tables::{
    IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};

/// ggml `IQ1M_DELTA`.
const IQ1M_DELTA: f32 = 0.125;

pub(crate) fn f32_one(b: &[u8], y: &mut [f32]) {
    y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
}

pub(crate) fn f16_one(b: &[u8], y: &mut [f32]) {
    y[0] = f16_to_f32(rd_u16(b, 0));
}

pub(crate) fn bf16_one(b: &[u8], y: &mut [f32]) {
    y[0] = bf16_to_f32(rd_u16(b, 0));
}

/// Q8_0: `d` f16, `qs` i8[32]. `y = qs * d` (ggml `dequantize_row_q8_0`).
pub(crate) fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// ggml `get_scale_min_k4`.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Q4_K: `d` f16 @0, `dmin` f16 @2, `scales` u8[12] @4, `qs` u8[128] @16 (ggml `dequantize_row_q4_K`).
pub(crate) fn q4_k(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    let min = f16_to_f32(rd_u16(b, 2));
    for (j, y) in y.chunks_exact_mut(32).enumerate() {
        let (sc, m) = scale_min_k4(j, &b[4..16]);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        for (y, q) in y.iter_mut().zip(&b[16 + 32 * (j / 2)..]) {
            *y = d1 * (if j % 2 == 0 { q & 15 } else { q >> 4 }) as f32 - m1;
        }
    }
}

/// Q5_K: `d` f16 @0, `dmin` f16 @2, `scales` u8[12] @4, `qh` u8[32] @16, `qs` u8[128] @48
/// (ggml `dequantize_row_q5_K`).
pub(crate) fn q5_k(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    let min = f16_to_f32(rd_u16(b, 2));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let mut ql_off = 48;
    let mut is = 0;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    let mut yo = 0;
    for _ in 0..4 {
        let (sc, m) = scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = min * m as f32;
        let (sc, m) = scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = min * m as f32;
        let ql = &b[ql_off..ql_off + 32];
        for l in 0..32 {
            let q = (ql[l] & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
            y[yo + l] = d1 * q as f32 - m1;
        }
        for l in 0..32 {
            let q = (ql[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
            y[yo + 32 + l] = d2 * q as f32 - m2;
        }
        yo += 64;
        ql_off += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Q6_K: `ql` u8[128] @0, `qh` u8[64] @128, `scales` i8[16] @192, `d` f16 @208
/// (ggml `dequantize_row_q6_K`).
pub(crate) fn q6_k(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 208));
    for n in 0..2 {
        let ql = &b[64 * n..64 * n + 64];
        let qh = &b[128 + 32 * n..128 + 32 * n + 32];
        let sc = &b[192 + 8 * n..192 + 8 * n + 8];
        let yy = &mut y[128 * n..128 * n + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// IQ4_NL: `d` f16, `qs` u8[16]; element j = low nibble of qs[j], element j+16 = high nibble
/// (ggml `dequantize_row_iq4_nl`).
pub(crate) fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
    }
}

/// MXFP4: `e` E8M0 @0, `qs` u8[16] @1 (ggml `dequantize_row_mxfp4`).
pub(crate) fn mxfp4(b: &[u8], y: &mut [f32]) {
    let d = e8m0_to_f32_half(b[0]);
    for j in 0..16 {
        let q = b[1 + j];
        y[j] = KVALUES_FP4[(q & 0xF) as usize] as f32 * d;
        y[j + 16] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
    }
}

#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// IQ2_XXS: `d` f16 @0, `qs` u16[32] @2 (ggml `dequantize_row_iq2_xxs`).
pub(crate) fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib in 0..8 {
        let a0 = rd_u32(b, 2 + 8 * ib);
        let a1 = rd_u32(b, 2 + 8 * ib + 4);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            let yy = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
            for j in 0..8 {
                yy[j] = db * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

/// IQ2_XS: `d` f16 @0, `qs` u16[32] @2, `scales` u8[8] @66 (ggml `dequantize_row_iq2_xs`).
pub(crate) fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(rd_u16(b, 0));
    for ib in 0..8 {
        let s = b[66 + ib];
        let db = [
            d * (0.5 + (s & 0xF) as f32) * 0.25,
            d * (0.5 + (s >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let q = rd_u16(b, 2 + 2 * (4 * ib + l));
            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let yy = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
            for j in 0..8 {
                yy[j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
            }
        }
    }
}

/// IQ1_M: `qs` u8[32] @0, `qh` u8[16] @32, `scales` u16[4] @48 (holds the f16 super-scale in
/// its top nibbles) (ggml `dequantize_row_iq1_m`).
pub(crate) fn iq1_m(b: &[u8], y: &mut [f32]) {
    let sc = [rd_u16(b, 48), rd_u16(b, 50), rd_u16(b, 52), rd_u16(b, 54)];
    let d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(d16);
    for ib in 0..8 {
        let qs = &b[4 * ib..4 * ib + 4];
        let qh = &b[32 + 2 * ib..32 + 2 * ib + 2];
        let s = sc[ib / 2];
        let sh = 6 * (ib % 2);
        let dl1 = d * (2 * ((s >> sh) & 0x7) as i32 + 1) as f32;
        let dl2 = d * (2 * ((s >> (sh + 3)) & 0x7) as i32 + 1) as f32;
        let idx = [
            qs[0] as usize | (((qh[0] as usize) << 8) & 0x700),
            qs[1] as usize | (((qh[0] as usize) << 4) & 0x700),
            qs[2] as usize | (((qh[1] as usize) << 8) & 0x700),
            qs[3] as usize | (((qh[1] as usize) << 4) & 0x700),
        ];
        let delta = [
            if qh[0] & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if qh[0] & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if qh[1] & 0x08 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            if qh[1] & 0x80 != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[idx[l]].to_le_bytes();
            let yy = &mut y[32 * ib + 8 * l..32 * ib + 8 * l + 8];
            for j in 0..8 {
                yy[j] = dl * ((grid[j] as i8) as f32 + delta[l]);
            }
        }
    }
}
