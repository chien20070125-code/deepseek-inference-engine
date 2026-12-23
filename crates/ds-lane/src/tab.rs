//! Lookup tables in the shape the kernels load them, built at compile time from ds-quant's ggml tables.

use ds_quant::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};

/// Cache-line aligned (a 32-byte load of an entry never crosses a line).
#[repr(C, align(64))]
pub struct Al<T>(pub T);

const fn grid_f32<const N: usize>(g: &[u64; N]) -> [[f32; 8]; N] {
    let mut out = [[0.0f32; 8]; N];
    let mut i = 0;
    while i < N {
        let b = g[i].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            out[i][j] = (b[j] as i8) as f32;
            j += 1;
        }
        i += 1;
    }
    out
}

const fn sign_f32() -> [[u32; 8]; 128] {
    let mut out = [[0u32; 8]; 128];
    let mut i = 0;
    while i < 128 {
        let mut j = 0;
        while j < 8 {
            out[i][j] = if (KSIGNS_IQ2XS[i] >> j) & 1 != 0 { 0x8000_0000 } else { 0 };
            j += 1;
        }
        i += 1;
    }
    out
}

const fn sign_i8() -> [[i8; 8]; 128] {
    let mut out = [[1i8; 8]; 128];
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

const fn odd16() -> [f32; 16] {
    let mut out = [0.0f32; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = (2 * i + 1) as f32;
        i += 1;
    }
    out
}

/// IQ2_XXS magnitudes as f32 (8 KB).
pub static XXS_F: Al<[[f32; 8]; 256]> = Al(grid_f32(&IQ2XXS_GRID));
/// IQ2_XS magnitudes as f32 (16 KB).
pub static XS_F: Al<[[f32; 8]; 512]> = Al(grid_f32(&IQ2XS_GRID));
/// Sign bits of a 7-bit sign index as f32 sign masks (4 KB).
pub static SIGN_F: Al<[[u32; 8]; 128]> = Al(sign_f32());
/// The same as -1 / +1 bytes (1 KB).
pub static SIGN_B: Al<[[i8; 8]; 128]> = Al(sign_i8());
/// `2 s + 1`.
pub static ODD_F: Al<[f32; 16]> = Al(odd16());
/// The byte grids of ds-quant.
pub static XXS_B: Al<[u64; 256]> = Al(IQ2XXS_GRID);
pub static XS_B: Al<[u64; 512]> = Al(IQ2XS_GRID);

const fn iq1_shifted() -> [[i8; 8]; 4096] {
    let mut out = [[0i8; 8]; 4096];
    let mut i = 0;
    while i < 4096 {
        let b = IQ1S_GRID[i & 2047].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            out[i][j] = 8 * (b[j] as i8) + if i & 2048 != 0 { -1 } else { 1 };
            j += 1;
        }
        i += 1;
    }
    out
}

/// IQ1_M: 11 index bits and the shift's sign (bit 11): `8 grid +- 1` as bytes (32 KB).
pub static IQ1_DB: Al<[[i8; 8]; 4096]> = Al(iq1_shifted());
