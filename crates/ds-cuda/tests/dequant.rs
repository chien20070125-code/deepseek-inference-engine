//! GPU dequantisation against the CPU ground truth (ds-quant, itself bit-exact against gguf-py):
//! the fixture slices of the real model files, random valid blocks of every format, f16 output, and the error on a
//! buffer that is not a whole number of blocks. The f32 comparison is bit equal (NaN equals NaN: the sign / payload
//! of a NaN made by inf * 0 differs between CPU and GPU and carries no information).

use ds_cuda::{dequant_host, DqFmt};
use ds_quant::QuantFormat;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("ds-quant").join("tests").join("fixtures")
}

fn qf(f: DqFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// f32 -> f16 bits, round to nearest even (reference implementation, independent of CUDA).
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 0xff {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let exp = e - 127 + 15;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        let shift = 14 - exp;
        if shift > 31 {
            return sign;
        }
        let m24 = m | 0x80_0000;
        let mut h = m24 >> shift;
        let rem = m24 & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((exp as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

fn same_f32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Decodes on the GPU and on the CPU, asserts bit equality (f32) and the rounding of the f16 output. Returns the value count.
fn check(label: &str, f: DqFmt, bytes: &[u8]) -> usize {
    let want = ds_quant::decode_to_vec(qf(f), bytes).unwrap();
    let (g32, g16) = dequant_host(f, bytes).unwrap();
    assert_eq!(g32.len(), want.len(), "{label}");
    if let Some(i) = (0..want.len()).find(|&i| !same_f32(g32[i], want[i])) {
        panic!("{label}: value {i} of {}: gpu {:e} ({:08x}) cpu {:e} ({:08x})", want.len(), g32[i], g32[i].to_bits(), want[i], want[i].to_bits());
    }
    for i in 0..want.len() {
        let r = f32_to_f16(want[i]);
        let ok = g16[i] == r || (want[i].is_nan() && (g16[i] & 0x7c00) == 0x7c00 && (g16[i] & 0x3ff) != 0);
        assert!(ok, "{label}: f16 value {i}: gpu {:04x} want {:04x} (f32 {:e})", g16[i], r, want[i]);
    }
    want.len()
}

#[test]
fn fixture_slices_of_the_model_files_are_bit_equal() {
    let text = std::fs::read_to_string(fixtures().join("manifest.tsv")).unwrap();
    let mut n = 0;
    let mut formats = std::collections::BTreeSet::new();
    for l in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let c: Vec<&str> = l.split('\t').collect();
        let f = DqFmt::from_name(c[1]).unwrap_or_else(|| panic!("format {}", c[1]));
        let bytes = std::fs::read(fixtures().join(format!("{}.bin", c[0]))).unwrap();
        let v = check(c[0], f, &bytes);
        // the golden file (gguf-py / numpy) too, directly
        let gold: Vec<f32> = std::fs::read(fixtures().join(format!("{}.f32", c[0]))).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let (g32, _) = dequant_host(f, &bytes).unwrap();
        assert!(g32.iter().zip(&gold).all(|(a, b)| same_f32(*a, *b)), "{}: differs from the gguf-py golden values", c[0]);
        n += v;
        formats.insert(f);
    }
    println!("fixtures: {n} values bit-equal in {} formats", formats.len());
    assert!(formats.len() >= 10);
}

#[test]
fn the_shipped_random_block_fixtures_are_bit_equal() {
    for name in ["Q8_0", "Q5_K", "Q6_K", "IQ4_NL", "IQ2_XXS", "IQ2_XS", "IQ1_M", "MXFP4"] {
        let f = DqFmt::from_name(name).unwrap();
        let bytes = std::fs::read(fixtures().join(format!("rand_{name}.bin"))).unwrap();
        let gold: Vec<f32> = std::fs::read(fixtures().join(format!("rand_{name}.f32"))).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let (g32, _) = dequant_host(f, &bytes).unwrap();
        assert_eq!(g32.len(), gold.len());
        assert!(g32.iter().zip(&gold).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: differs from gguf-py");
        check(&format!("rand_{name}"), f, &bytes);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Makes an f16 finite (exponent 31 -> 30).
fn finite16(h: u16) -> u16 {
    if (h >> 10) & 31 == 31 {
        h ^ 0x0400
    } else {
        h
    }
}

/// Random bytes with finite f16 scales: every grid entry, sign pattern, sub-scale bit and nibble occurs.
fn random_blocks(f: DqFmt, nblk: usize, seed: u64) -> Vec<u8> {
    let (_, bb) = f.block();
    let mut r = Rng(seed | 1);
    let mut v: Vec<u8> = (0..nblk * bb).map(|_| (r.next() >> 24) as u8).collect();
    let patch = |v: &mut [u8], o: usize| {
        let h = finite16(u16::from_le_bytes([v[o], v[o + 1]]));
        v[o..o + 2].copy_from_slice(&h.to_le_bytes());
    };
    for b in v.chunks_exact_mut(bb) {
        match f {
            DqFmt::F16 => patch(b, 0),
            DqFmt::Q8_0 | DqFmt::IQ4NL | DqFmt::IQ2XXS | DqFmt::IQ2XS => patch(b, 0),
            DqFmt::Q4K | DqFmt::Q5K => {
                patch(b, 0);
                patch(b, 2)
            }
            DqFmt::Q6K => patch(b, 208),
            DqFmt::IQ1M => {
                let sc: Vec<u16> = (0..4).map(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]])).collect();
                let d16 = finite16((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000));
                for k in 0..4 {
                    let w = (sc[k] & 0x0fff) | (((d16 >> (4 * k)) & 15) << 12);
                    b[48 + 2 * k..50 + 2 * k].copy_from_slice(&w.to_le_bytes());
                }
            }
            DqFmt::BF16 | DqFmt::MXFP4 | DqFmt::F32 => {}
        }
    }
    if f == DqFmt::F32 {
        for c in v.chunks_exact_mut(4) {
            if c[3] & 0x7f == 0x7f && c[2] & 0x80 != 0 {
                c[3] ^= 0x40; // finite
            }
        }
    }
    v
}

#[test]
fn random_valid_blocks_of_every_format_are_bit_equal() {
    let mut total = 0;
    for (i, f) in DqFmt::ALL.iter().enumerate() {
        let nblk = match f.block().0 {
            256 => 3000,
            32 => 20000,
            _ => 200_000,
        };
        let v = random_blocks(*f, nblk, 0x9e37_79b9_7f4a_7c15 ^ (i as u64 * 7919));
        total += check(f.name(), *f, &v);
    }
    println!("random valid blocks: {total} values bit-equal (f32) and correctly rounded (f16), 11 formats");
}

#[test]
fn a_buffer_that_is_not_whole_blocks_is_an_error_not_a_crash() {
    for f in DqFmt::ALL {
        let (_, bb) = f.block();
        for extra in [1usize, bb - 1] {
            if extra == 0 || extra >= bb {
                continue; // one-byte-per-block would make this a whole block
            }
            let bytes = random_blocks(f, 3, 5).into_iter().chain(std::iter::repeat(7u8).take(extra)).collect::<Vec<u8>>();
            let e = dequant_host(f, &bytes).expect_err(f.name());
            assert!(e.text.contains("not a whole number of blocks"), "{}: {e}", f.name());
        }
        // the error is not sticky: the next valid call works
        let ok = random_blocks(f, 2, 6);
        assert!(dequant_host(f, &ok).is_ok(), "{}", f.name());
    }
    // empty input is fine and decodes nothing
    let (a, b) = dequant_host(DqFmt::Q8_0, &[]).unwrap();
    assert!(a.is_empty() && b.is_empty());
}

#[test]
fn f16_source_converts_exactly() {
    // F16 -> f16 output must be the identity on every finite value
    let all: Vec<u8> = (0..65536u32).filter(|h| (h >> 10) & 31 != 31).flat_map(|h| (h as u16).to_le_bytes()).collect();
    let (g32, g16) = dequant_host(DqFmt::F16, &all).unwrap();
    for (i, c) in all.chunks_exact(2).enumerate() {
        assert_eq!(g16[i], u16::from_le_bytes([c[0], c[1]]));
        assert_eq!(g32[i].to_bits(), ds_quant::fp::f16_to_f32(g16[i]).to_bits());
    }
}

#[test]
fn page_locking_several_chunks_in_one_process() {
    let r = ds_cuda::bench_pin_chunks(64 << 20, 3, 0).unwrap();
    assert_eq!(r.ok, 3, "{r:?}");
    assert!(r.first_error.is_empty());
}
