//! Unit tests: hand-computed blocks, invariants and malformed input.
//!
//! What each numeric check is verified against is said per test. "Hand" = expected values worked
//! out by hand from the format definition (independent of the
//! decoder code). "Invariant" = a property that must hold for any correct decoder. "Self" = one
//! path of this crate against another (consistency only).

use super::*;
use crate::fp::{bf16_to_f32, e8m0_to_f32_half, f16_to_f32};

/// xorshift64*, deterministic test bytes.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 32) as u8).collect()
    }
}

/// Random blocks whose scales are finite and small, so decoded values are finite.
fn finite_blocks(f: QuantFormat, nblk: usize, rng: &mut Rng) -> Vec<u8> {
    let mut b = rng.bytes(nblk * f.block_bytes());
    for blk in b.chunks_exact_mut(f.block_bytes()) {
        // f16 0x2C00..0x2FFF = 0.0625 .. 0.125 (positive, finite)
        let h = (0x2C00u16 | (rng.next() as u16 & 0x03FF)).to_le_bytes();
        match f {
            QuantFormat::F32 => blk.copy_from_slice(&(rng.next() as u32 as f32 / 1e9).to_le_bytes()),
            QuantFormat::F16 | QuantFormat::BF16 => blk.copy_from_slice(&h),
            QuantFormat::Q8_0 | QuantFormat::IQ4NL | QuantFormat::IQ2XXS | QuantFormat::IQ2XS => {
                blk[..2].copy_from_slice(&h)
            }
            QuantFormat::Q4K | QuantFormat::Q5K => {
                blk[..2].copy_from_slice(&h);
                blk[2..4].copy_from_slice(&h);
            }
            QuantFormat::Q6K => blk[208..210].copy_from_slice(&h),
            QuantFormat::IQ1M => set_iq1m_d(blk, u16::from_le_bytes(h)),
            QuantFormat::MXFP4 => blk[0] = 100 + (blk[0] % 50),
        }
    }
    b
}

/// Writes the f16 super-scale of an IQ1_M block into the top nibbles of its 4 u16 scales.
fn set_iq1m_d(blk: &mut [u8], d16: u16) {
    for k in 0..4 {
        let off = 48 + 2 * k;
        let mut s = u16::from_le_bytes([blk[off], blk[off + 1]]);
        s = (s & 0x0FFF) | (((d16 >> (4 * k)) & 0xF) << 12);
        blk[off..off + 2].copy_from_slice(&s.to_le_bytes());
    }
}

// ---------------------------------------------------------------- format table

#[test]
fn block_sizes_match_documented_bpw() {
    // By hand (values, bytes, ggml id).
    let want = [
        ("F32", 1, 4, 0),
        ("F16", 1, 2, 1),
        ("BF16", 1, 2, 30),
        ("Q8_0", 32, 34, 8),
        ("Q4_K", 256, 144, 12),
        ("Q5_K", 256, 176, 13),
        ("Q6_K", 256, 210, 14),
        ("IQ4_NL", 32, 18, 20),
        ("IQ2_XXS", 256, 66, 16),
        ("IQ2_XS", 256, 74, 17),
        ("IQ1_M", 256, 56, 29),
        ("MXFP4", 32, 17, 39),
    ];
    for (name, bv, bb, id) in want {
        let f = QuantFormat::from_name(name).unwrap();
        assert_eq!((f.block_values(), f.block_bytes(), f.ggml_type()), (bv, bb, id), "{name}");
        assert_eq!(QuantFormat::from_ggml_type(id).unwrap(), f);
        assert_eq!(f.to_string(), name);
    }
    assert_eq!(QuantFormat::from_name("T39"), Some(QuantFormat::MXFP4));
    assert_eq!(QuantFormat::from_name("Q3_K"), None);
    assert_eq!(QuantFormat::from_ggml_type(11), Err(QuantError::UnknownGgmlType(11)));
    assert_eq!(QuantFormat::from_ggml_type(40), Err(QuantError::UnknownGgmlType(40)));
}

#[test]
fn row_bytes_match_inventory() {
    // Hand: per-expert row bytes worked out by hand (checked against model files).
    assert_eq!(QuantFormat::IQ1M.row_bytes(5120), Ok(1120));
    assert_eq!(QuantFormat::IQ2XXS.row_bytes(2304), Ok(594));
    assert_eq!(QuantFormat::IQ2XS.row_bytes(5120), Ok(1480));
    assert_eq!(QuantFormat::MXFP4.row_bytes(5120), Ok(2720));
    assert_eq!(QuantFormat::IQ4NL.row_bytes(256), Ok(144));
    assert_eq!(QuantFormat::Q8_0.row_bytes(160), Ok(170));
    assert_eq!(QuantFormat::Q6K.row_bytes(2560), Ok(2100));
    assert_eq!(
        QuantFormat::Q6K.row_bytes(640),
        Err(QuantError::NotBlockMultiple { format: QuantFormat::Q6K, values: 640 })
    );
    assert_eq!(QuantFormat::Q8_0.row_bytes(usize::MAX - 31), Err(QuantError::Overflow));
    assert_eq!(QuantFormat::IQ1M.values_in(112), Ok(512));
    assert!(matches!(
        QuantFormat::IQ1M.values_in(113),
        Err(QuantError::BytesNotBlockMultiple { bytes: 113, .. })
    ));
}

// ---------------------------------------------------------------- scalar conversions

#[test]
fn f16_exhaustive_against_formula() {
    // Independent: the binary16 definition evaluated in f64 for all 65,536 bit patterns.
    for h in 0..=u16::MAX {
        let s = if h & 0x8000 != 0 { -1.0f64 } else { 1.0 };
        let e = ((h >> 10) & 0x1F) as i32;
        let m = (h & 0x3FF) as f64;
        let got = f16_to_f32(h);
        if e == 31 {
            if m == 0.0 {
                assert_eq!(got as f64, s * f64::INFINITY);
            } else {
                assert!(got.is_nan());
            }
            continue;
        }
        let want = if e == 0 {
            s * m * 2f64.powi(-24)
        } else {
            s * (1.0 + m / 1024.0) * 2f64.powi(e - 15)
        };
        assert_eq!(got as f64, want, "h={h:#06x}");
        assert_eq!(got.is_sign_negative(), s < 0.0, "sign h={h:#06x}");
    }
}

#[test]
fn bf16_and_e8m0_against_definition() {
    // Hand: bf16 1.0 = 0x3F80, -2.5 = 0xC020; E8M0 half scale = 2^(e - 128) for every finite e.
    assert_eq!(bf16_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_to_f32(0xC020), -2.5);
    assert_eq!(bf16_to_f32(0x0000), 0.0);
    for e in 0..=254u8 {
        assert_eq!(e8m0_to_f32_half(e) as f64, 2f64.powi(e as i32 - 128), "e={e}");
    }
}

// ---------------------------------------------------------------- hand-computed blocks

#[test]
fn q8_0_hand() {
    // Hand: d = 0.5 (f16 0x3800), qs[j] = j - 16 -> w = (j - 16) / 2.
    let mut b = vec![0u8; 34];
    b[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    for j in 0..32 {
        b[2 + j] = (j as i8 - 16) as u8;
    }
    let y = decode_to_vec(QuantFormat::Q8_0, &b).unwrap();
    for j in 0..32 {
        assert_eq!(y[j], (j as f32 - 16.0) * 0.5);
    }
}

#[test]
fn q5_k_hand() {
    // Hand: d = 1, dmin = 0.5. Sub-block 0: sc 5, m 2 -> w = 5 q - 1. Sub-block 4: sc = (scales[8]&15) |
    // (scales[0]>>6)<<4 = 3 | 16 = 19, m = (scales[8]>>4) | (scales[4]>>6)<<4 = 1 | 0 = 1 -> w = 19 q - 0.5.
    let mut b = vec![0u8; 176];
    b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    b[4] = 5 | (1 << 6); // scales[0]
    b[8] = 2; // scales[4]
    b[12] = 3 | (1 << 4); // scales[8]
    b[48] = 0x03; // qs[0]: element 0 low nibble 3 (sub-block 0), element 32 high nibble 0 (sub-block 1)
    b[16] = 0x01 | 0x10; // qh[0]: bit 0 -> element 0 gets +16; bit 4 -> element 128 (sub-block 4) +16
    b[48 + 64] = 0x07; // qs[64]: element 128 low nibble 7
    let y = decode_to_vec(QuantFormat::Q5K, &b).unwrap();
    assert_eq!(y[0], 5.0 * 19.0 - 1.0);
    assert_eq!(y[1], -1.0); // q = 0
    assert_eq!(y[128], 19.0 * 23.0 - 0.5);
    assert_eq!(y[129], -0.5);
}

/// A block of Q4_K has the values of the block of Q5_K with codes twice as large and half the scale.
#[test]
fn q4_k_is_every_second_code_of_q5_k() {
    let mut rng = Rng(0x4b);
    for b in finite_blocks(QuantFormat::Q4K, 50, &mut rng).chunks_exact(144) {
        let mut five = vec![0u8; 176];
        five[..16].copy_from_slice(&b[..16]);
        let d = u16::from_le_bytes([b[0], b[1]]) - 0x0400; // f16 exponent - 1
        five[..2].copy_from_slice(&d.to_le_bytes());
        for (i, q) in b[16..].iter().enumerate() {
            let (p, l) = (i / 32, i % 32);
            let (lo, hi) = (2 * (q & 15), 2 * (q >> 4));
            five[48 + i] = (lo & 15) | (hi & 15) << 4;
            five[16 + l] |= (lo >> 4) << (2 * p) | (hi >> 4) << (2 * p + 1);
        }
        assert_eq!(decode_to_vec(QuantFormat::Q4K, b).unwrap(), decode_to_vec(QuantFormat::Q5K, &five).unwrap());
    }
}

#[test]
fn q6_k_hand() {
    // Hand: d = 1 (f16 at byte 208), scales[0] = 2, scales[2] = -3. Element 0: ql[0] low 5, qh[0] bits 0-1 = 2
    // -> q = 5 + 32 - 32 = 5 -> 10. Element 32: ql[32] low 1, qh[0] bits 2-3 = 0 -> q = 1 - 32 = -31 -> 93.
    let mut b = vec![0u8; 210];
    b[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
    b[192] = 2;
    b[194] = (-3i8) as u8;
    b[0] = 0x05;
    b[32] = 0x01;
    b[128] = 0x02;
    let y = decode_to_vec(QuantFormat::Q6K, &b).unwrap();
    assert_eq!(y[0], 10.0);
    assert_eq!(y[32], 93.0);
    assert_eq!(y[1], 2.0 * -32.0);
}

#[test]
fn iq4_nl_hand() {
    // Hand: d = 2, qs[0] = 0xF0 -> element 0 = 2 * kvalues[0] = -254, element 16 = 2 * kvalues[15] = 226.
    let mut b = vec![0u8; 18];
    b[..2].copy_from_slice(&0x4000u16.to_le_bytes());
    b[2] = 0xF0;
    b[3] = 0x98; // element 1 -> kvalues[8] = 1, element 17 -> kvalues[9] = 13
    let y = decode_to_vec(QuantFormat::IQ4NL, &b).unwrap();
    assert_eq!((y[0], y[16], y[1], y[17]), (-254.0, 226.0, 2.0, 26.0));
}

#[test]
fn mxfp4_hand() {
    // Hand (OCP MX spec): e = 128 -> scale 2^(128-127) = 2. E2M1 code 7 = 6.0 -> 12; code 0xA = -1.0 -> -2;
    // code 1 = 0.5 -> 1.
    let mut b = vec![0u8; 17];
    b[0] = 128;
    b[1] = 0xA7; // element 0 code 7, element 16 code 0xA
    b[2] = 0x01;
    let y = decode_to_vec(QuantFormat::MXFP4, &b).unwrap();
    assert_eq!((y[0], y[16], y[1], y[17]), (12.0, -2.0, 1.0, 0.0));
}

#[test]
fn iq2_xxs_hand() {
    // Hand: d = 1. Group 0: a0 bytes = grid indices (0, 1, 0, 0); a1 = scale 3 << 28 | sign index 1 for l = 0.
    // db = (0.5 + 3) / 4 = 0.875. grid[0] = all 8 -> 7.0; grid[1] = 0x080808080808082b -> byte 0 is 0x2b = 43.
    // ksigns[1] = 0b1000_0001 -> elements 0 and 7 negated.
    let mut b = vec![0u8; 66];
    b[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    b[2..6].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    b[6..10].copy_from_slice(&((3u32 << 28) | 1).to_le_bytes());
    let y = decode_to_vec(QuantFormat::IQ2XXS, &b).unwrap();
    assert_eq!(&y[0..8], &[-7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, -7.0]);
    assert_eq!(y[8], 0.875 * 43.0);
    assert_eq!(&y[9..16], &[7.0; 7]);
    // Group 1 untouched: a0 = 0 (grid 0), a1 = 0 -> db = 0.125 -> 1.0.
    assert_eq!(&y[32..40], &[1.0; 8]);
}

#[test]
fn iq2_xs_hand() {
    // Hand: d = 1, scales[0] = 0x51 -> db 0.375 (first 16 values), 1.375 (next 16).
    // qs16[0] = grid 1 (iq2xs_grid[1] = 0x080808080808082b), sign index 2 -> ksigns[2] = 0b1000_0010.
    let mut b = vec![0u8; 74];
    b[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    b[2..4].copy_from_slice(&(1u16 | (2 << 9)).to_le_bytes());
    b[66] = 0x51;
    let y = decode_to_vec(QuantFormat::IQ2XS, &b).unwrap();
    assert_eq!(crate::tables::IQ2XS_GRID[1], 0x080808080808082b);
    assert_eq!(y[0], 0.375 * 43.0);
    assert_eq!(y[1], -0.375 * 8.0);
    assert_eq!(y[7], -0.375 * 8.0);
    assert_eq!(y[2], 3.0);
    assert_eq!(y[16], 1.375 * 8.0);
}

#[test]
fn iq1_m_hand() {
    // Hand: d = 1 split over the 4 scale nibbles; sub-block scales 0 -> dl = 1; grid[0] = all -1.
    // Group 0 delta +0.125 -> -0.875; group 1 (qh[0] & 0x80) delta -0.125 -> -1.125.
    // Sub-block 1 uses scale bits 6..8 / 9..11 of sc[0]: set bits 6..8 = 2 -> dl1 = 5.
    let mut b = vec![0u8; 56];
    b[48..50].copy_from_slice(&(2u16 << 6).to_le_bytes());
    set_iq1m_d(&mut b, 0x3C00);
    b[32] = 0x80;
    let y = decode_to_vec(QuantFormat::IQ1M, &b).unwrap();
    assert_eq!(&y[0..8], &[-0.875; 8]);
    assert_eq!(&y[8..16], &[-1.125; 8]);
    assert_eq!(&y[32..40], &[5.0 * -0.875; 8]);
    // grid index 2047 = 0x0101010101010101 (all +1), via qh high bits: qs[0] = 0xFF, qh[0] low 3 bits = 7.
    b[0] = 0xFF;
    b[32] = 0x07;
    let y = decode_to_vec(QuantFormat::IQ1M, &b).unwrap();
    assert_eq!(&y[0..8], &[1.125; 8]);
}

#[test]
fn table_spot_values() {
    // Hand: values read off ggml-common.h (first/last entries) and the parity rule for ksigns.
    use crate::tables::*;
    assert_eq!(KVALUES_IQ4NL[0], -127);
    assert_eq!(KVALUES_IQ4NL[15], 113);
    assert_eq!(KVALUES_FP4, [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);
    for i in 0..128u32 {
        let want = i | ((i.count_ones() & 1) << 7);
        assert_eq!(KSIGNS_IQ2XS[i as usize] as u32, want);
    }
    assert_eq!(IQ2XXS_GRID[0], 0x0808080808080808);
    assert_eq!(IQ1S_GRID[0], 0xffffffffffffffff);
    assert_eq!(IQ1S_GRID[2047], 0x0101010101010101);
    // IQ1 grid bytes are -1, 0 or +1; IQ2 grid bytes are 8, 25 or 43 (0x08, 0x19, 0x2b).
    for g in IQ1S_GRID {
        assert!(g.to_le_bytes().iter().all(|&v| matches!(v as i8, -1..=1)));
    }
    for g in IQ2XXS_GRID.iter().chain(IQ2XS_GRID.iter()) {
        assert!(g.to_le_bytes().iter().all(|&v| matches!(v, 0x08 | 0x19 | 0x2b)));
    }
}

// ---------------------------------------------------------------- invariants

#[test]
fn all_zero_block_decodes_to_zero() {
    // Invariant: an all-zero block has scale 0 (or code 0 for MXFP4), so every value is +-0.
    for f in QuantFormat::ALL {
        let b = vec![0u8; 3 * f.block_bytes()];
        let y = decode_to_vec(f, &b).unwrap();
        assert_eq!(y.len(), 3 * f.block_values());
        assert!(y.iter().all(|&v| v == 0.0), "{f}");
    }
}

#[test]
fn doubling_the_scale_doubles_every_value() {
    // Invariant: scaling by a power of two is exact in f32, so doubling d (and dmin) doubles every output.
    let mut rng = Rng(0x1234_5678);
    for f in QuantFormat::ALL {
        if f.block_values() == 1 {
            continue;
        }
        let b = finite_blocks(f, 4, &mut rng);
        let mut b2 = b.clone();
        for blk in b2.chunks_exact_mut(f.block_bytes()) {
            let dbl = |h: u16| h + 0x0400; // f16 exponent + 1
            let rd = |blk: &[u8], o: usize| u16::from_le_bytes([blk[o], blk[o + 1]]);
            match f {
                QuantFormat::Q6K => {
                    let h = dbl(rd(blk, 208));
                    blk[208..210].copy_from_slice(&h.to_le_bytes());
                }
                QuantFormat::Q4K | QuantFormat::Q5K => {
                    for o in [0, 2] {
                        let h = dbl(rd(blk, o));
                        blk[o..o + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
                QuantFormat::IQ1M => {
                    let mut d16 = 0u16;
                    for k in 0..4 {
                        d16 |= (rd(blk, 48 + 2 * k) >> 12) << (4 * k);
                    }
                    set_iq1m_d(blk, dbl(d16));
                }
                QuantFormat::MXFP4 => blk[0] += 1,
                _ => {
                    let h = dbl(rd(blk, 0));
                    blk[0..2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        let y = decode_to_vec(f, &b).unwrap();
        let y2 = decode_to_vec(f, &b2).unwrap();
        assert!(y.iter().any(|&v| v != 0.0), "{f}: degenerate test data");
        for (a, c) in y.iter().zip(&y2) {
            assert_eq!(*a * 2.0, *c, "{f}");
        }
    }
}

#[test]
fn random_bytes_never_panic() {
    // Robustness: arbitrary bytes (including NaN / inf scales) decode without panicking.
    let mut rng = Rng(42);
    for f in QuantFormat::ALL {
        for _ in 0..50 {
            let b = rng.bytes(2 * f.block_bytes());
            let y = decode_to_vec(f, &b).unwrap();
            assert_eq!(y.len(), 2 * f.block_values());
        }
    }
}

// ---------------------------------------------------------------- range, dot, tensor view (self-consistency)

#[test]
fn decode_range_matches_full_decode() {
    // Self: decode_range against decode_blocks on the same bytes, many start/length pairs.
    let mut rng = Rng(7);
    for f in QuantFormat::ALL {
        let nblk = 3;
        let b = finite_blocks(f, nblk, &mut rng);
        let full = decode_to_vec(f, &b).unwrap();
        let n = full.len();
        for &(s, len) in &[(0, n), (1, n - 1), (n / 2, 1), (5 % n, n / 3), (n - 1, 1), (n, 0), (0, 0)] {
            let mut out = vec![0.0; len];
            decode_range(f, &b, s, &mut out).unwrap();
            assert_eq!(&out[..], &full[s..s + len], "{f} {s}+{len}");
        }
        let mut out = vec![0.0; 2];
        assert_eq!(
            decode_range(f, &b, n - 1, &mut out),
            Err(QuantError::OutOfRange { what: "value", index: n + 1, limit: n })
        );
        assert_eq!(decode_range(f, &b, usize::MAX, &mut out), Err(QuantError::Overflow));
    }
}

#[test]
fn dot_matches_decoded_dot() {
    // Self: decode_and_dot against an f64 dot of decode_blocks' output.
    let mut rng = Rng(99);
    for f in QuantFormat::ALL {
        let b = finite_blocks(f, 2, &mut rng);
        let w = decode_to_vec(f, &b).unwrap();
        let x: Vec<f32> = (0..w.len()).map(|i| (i as f32 * 0.37).sin()).collect();
        let want: f64 = w.iter().zip(&x).map(|(a, c)| *a as f64 * *c as f64).sum();
        assert_eq!(decode_and_dot_f64(f, &b, &x).unwrap(), want, "{f}");
        assert_eq!(decode_and_dot(f, &b, &x).unwrap(), want as f32, "{f}");
        assert_eq!(
            decode_and_dot(f, &b, &x[1..]),
            Err(QuantError::VectorLength { expected: w.len(), got: w.len() - 1 })
        );
    }
}

#[test]
fn tensor_view_addresses_experts_and_rows() {
    // Hand: a Q8_0 tensor 3 experts x 4 rows x 64 values where every block of (e, r) has d = 1 and qs = 10e + r,
    // so each decoded value names its expert and row. Checks the stacked layout (e * rows + r) * row_bytes.
    let (k, rows, experts) = (64, 4, 3);
    let rb = QuantFormat::Q8_0.row_bytes(k).unwrap();
    let mut data = vec![0u8; rb * rows * experts];
    for e in 0..experts {
        for r in 0..rows {
            for blk in data[(e * rows + r) * rb..][..rb].chunks_exact_mut(34) {
                blk[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                blk[2..].fill((10 * e + r) as u8);
            }
        }
    }
    let t = TensorView::new(QuantFormat::Q8_0, &data, k, rows, experts).unwrap();
    assert_eq!((t.k(), t.rows(), t.experts(), t.row_bytes(), t.expert_bytes()), (64, 4, 3, 68, 272));
    assert_eq!(t.format(), QuantFormat::Q8_0);
    let mut row = vec![0.0; k];
    for e in 0..experts {
        for r in 0..rows {
            t.decode_row(e, r, &mut row).unwrap();
            assert!(row.iter().all(|&v| v == (10 * e + r) as f32));
            let x = vec![1.0f32; k];
            assert_eq!(t.dot_row(e, r, &x).unwrap(), (64 * (10 * e + r)) as f32);
        }
        let m = t.decode_expert(e).unwrap();
        assert_eq!(m.len(), rows * k);
        assert_eq!(m[3 * k], (10 * e + 3) as f32);
        let mut y = vec![0.0; rows];
        t.matvec(e, &vec![0.5; k], &mut y).unwrap();
        assert_eq!(y[2], (32 * (10 * e + 2)) as f32);
    }
    let mut two = vec![0.0; 2 * k];
    t.decode_rows(2, 1, &mut two).unwrap();
    assert_eq!((two[0], two[k]), (21.0, 22.0));

    // Malformed use.
    assert_eq!(t.row(3, 0), Err(QuantError::OutOfRange { what: "expert", index: 3, limit: 3 }));
    assert_eq!(t.row(0, 4), Err(QuantError::OutOfRange { what: "row", index: 4, limit: 4 }));
    assert_eq!(
        t.decode_rows(0, 3, &mut two),
        Err(QuantError::OutOfRange { what: "row", index: 5, limit: 4 })
    );
    assert!(matches!(t.decode_rows(0, 0, &mut row[..10]), Err(QuantError::OutputLength { .. })));
    assert!(matches!(t.decode_row(0, 0, &mut two), Err(QuantError::OutputLength { .. })));
    assert!(matches!(t.matvec(0, &row, &mut two), Err(QuantError::OutputLength { .. })));
    assert!(matches!(t.matvec(0, &two, &mut [0.0; 4]), Err(QuantError::VectorLength { .. })));
    assert!(matches!(t.matvec(5, &row, &mut [0.0; 4]), Err(QuantError::OutOfRange { .. })));
    assert_eq!(t.row_range_bytes(0, usize::MAX, 2), Err(QuantError::Overflow));
    assert_eq!(
        TensorView::new(QuantFormat::Q8_0, &data[1..], k, rows, experts).unwrap_err(),
        QuantError::DataLength { expected: data.len(), got: data.len() - 1 }
    );
    assert!(matches!(
        TensorView::new_2d(QuantFormat::Q8_0, &data, 48, 1),
        Err(QuantError::NotBlockMultiple { values: 48, .. })
    ));
    assert_eq!(TensorView::new_2d(QuantFormat::Q8_0, &data, 0, 1).unwrap_err(), QuantError::ZeroRowLength);
    assert_eq!(
        TensorView::new(QuantFormat::Q8_0, &data, 32, usize::MAX, 2).unwrap_err(),
        QuantError::Overflow
    );
}

#[test]
fn malformed_lengths_are_errors() {
    for f in QuantFormat::ALL {
        let bb = f.block_bytes();
        let bv = f.block_values();
        let b = vec![0u8; 2 * bb];
        let mut out = vec![0.0; 2 * bv + 1];
        assert_eq!(
            decode_blocks(f, &b, &mut out),
            Err(QuantError::OutputLength { expected: 2 * bv, got: 2 * bv + 1 })
        );
        if bb > 1 {
            assert_eq!(
                decode_blocks(f, &b[..2 * bb - 1], &mut out[..2 * bv]),
                Err(QuantError::BytesNotBlockMultiple { format: f, bytes: 2 * bb - 1 })
            );
            assert!(decode_to_vec(f, &b[1..]).is_err());
            assert!(decode_and_dot(f, &b[1..], &[0.0; 1]).is_err());
            assert!(decode_range(f, &b[1..], 0, &mut out[..1]).is_err());
        }
        assert!(decode_to_vec(f, &[]).unwrap().is_empty());
    }
    // Error messages render.
    let e = QuantError::NotBlockMultiple { format: QuantFormat::IQ1M, values: 100 };
    assert!(e.to_string().contains("IQ1_M"));
}
