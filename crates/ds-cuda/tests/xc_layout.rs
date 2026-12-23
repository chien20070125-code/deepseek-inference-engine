//! XC layout (work stream XC): lossless and same-size against GGUF, CPU only.
//! 1. GGUF -> XC -> GGUF gives back the same bytes (random valid blocks, random bytes, real fixture slices, whole real experts).
//! 2. A CPU decoder that reads ONLY the XC bytes, with the arithmetic the XC kernels use (w = S * c, S = the group scale,
//!    c = the integer code), gives f32 values bit-equal to ds-quant on the original GGUF bytes (NaN: both NaN).

use ds_cuda::xc::{from_xc, to_xc, xc_supported};
use ds_cuda::{synth, WFmt};
use ds_quant::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use ds_quant::QuantFormat;
use std::path::PathBuf;

const FMTS: [WFmt; 3] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS];

fn f16(h: u32) -> f32 {
    ds_quant::fp::f16_to_f32(h as u16)
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd16(b: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u32
}

/// Decodes row `r` of an XC matrix from the XC bytes alone.
pub fn xc_decode_row(f: WFmt, xc: &[u8], rows: usize, k: usize, r: usize, out: &mut [f32]) {
    let nb = k / 256;
    let nblk = rows * nb;
    for b in 0..nb {
        let bi = r * nb + b;
        for kk in 0..16 {
            let y = &mut out[b * 256 + 16 * kk..b * 256 + 16 * kk + 16];
            match f {
                WFmt::IQ1M => {
                    let blk = &xc[bi * 56..bi * 56 + 56];
                    let rec_of = |j: usize| -> u32 {
                        let bit = 28 * j;
                        let w0 = bit / 32;
                        let lo = rd32(blk, 4 * w0) as u64;
                        let hi = if w0 + 1 < 14 { rd32(blk, 4 * w0 + 4) as u64 } else { 0 };
                        (((hi << 32 | lo) >> (bit % 32)) & 0x0fff_ffff) as u32
                    };
                    let mut d16 = 0;
                    for j in 0..16 {
                        d16 |= ((rec_of(j) >> 27) & 1) << j;
                    }
                    let rec = rec_of(kk);
                    let s = (rec >> 24) & 7;
                    let sc = f16(d16) * (2 * s + 1) as f32 * 0.125;
                    for h in 0..2 {
                        let code = (rec >> (12 * h)) & 0xfff;
                        let g = IQ1S_GRID[(code & 2047) as usize].to_le_bytes();
                        let one = if code >> 11 != 0 { -1 } else { 1 };
                        for j in 0..8 {
                            y[8 * h + j] = sc * (8 * (g[j] as i8) as i32 + one) as f32;
                        }
                    }
                }
                WFmt::IQ2XXS => {
                    let rec = rd32(xc, (bi * 16 + kk) * 4);
                    let mate = rd32(xc, (bi * 16 + (kk ^ 1)) * 4);
                    let s4 = if kk & 1 == 0 { (rec >> 30) | (mate >> 30) << 2 } else { (mate >> 30) | (rec >> 30) << 2 };
                    let d = f16(rd16(xc, nblk * 64 + 2 * bi));
                    let db = d * (0.5 + s4 as f32) * 0.25;
                    for h in 0..2 {
                        let g = IQ2XXS_GRID[((rec >> (8 * h)) & 255) as usize].to_le_bytes();
                        let sg = KSIGNS_IQ2XS[((rec >> (16 + 7 * h)) & 127) as usize];
                        for j in 0..8 {
                            let c = if (sg >> j) & 1 != 0 { -(g[j] as i32) } else { g[j] as i32 };
                            y[8 * h + j] = db * c as f32;
                        }
                    }
                }
                WFmt::IQ2XS => {
                    let rec = rd32(xc, (bi * 16 + kk) * 4);
                    let sb = xc[nblk * 64 + bi * 8 + kk / 2] as u32;
                    let nib = if kk & 1 == 0 { sb & 15 } else { sb >> 4 };
                    let d = f16(rd16(xc, nblk * 72 + 2 * bi));
                    let db = d * (0.5 + nib as f32) * 0.25;
                    for h in 0..2 {
                        let q = (rec >> (16 * h)) & 0xffff;
                        let g = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let sg = KSIGNS_IQ2XS[(q >> 9) as usize];
                        for j in 0..8 {
                            let c = if (sg >> j) & 1 != 0 { -(g[j] as i32) } else { g[j] as i32 };
                            y[8 * h + j] = db * c as f32;
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

fn qf(f: WFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// Round trip + bit-exact decode for one matrix. Returns the number of values compared.
fn check_matrix(f: WFmt, gguf: &[u8], rows: usize, k: usize, what: &str) -> usize {
    let mut xc = vec![0u8; gguf.len()];
    to_xc(f, gguf, rows, k, &mut xc);
    let mut back = vec![0u8; gguf.len()];
    from_xc(f, &xc, rows, k, &mut back);
    assert!(back == gguf, "{what}: XC -> GGUF does not give back the GGUF bytes");
    let rb = f.row_bytes(k);
    let mut want = vec![0f32; k];
    let mut got = vec![0f32; k];
    for r in 0..rows {
        ds_quant::decode_blocks(qf(f), &gguf[r * rb..(r + 1) * rb], &mut want).unwrap();
        xc_decode_row(f, &xc, rows, k, r, &mut got);
        for i in 0..k {
            let (a, b) = (want[i], got[i]);
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{what} row {r} value {i}: ds-quant {a:e} ({:08x}) XC {b:e} ({:08x})", a.to_bits(), b.to_bits());
        }
    }
    rows * k
}

#[test]
fn xc_random_valid_blocks_round_trip_and_bit_exact() {
    for f in FMTS {
        assert!(xc_supported(f));
        for &(rows, k) in &[(1usize, 256usize), (3, 2304), (37, 5120), (64, 768)] {
            let m = synth::matrix(f, rows, k, 900 + rows as u64 + f.id() as u64);
            check_matrix(f, &m, rows, k, &format!("{} random {rows}x{k}", f.name()));
        }
    }
}

#[test]
fn xc_random_bytes_round_trip_and_bit_exact() {
    // every bit pattern, scales included (inf / NaN / subnormal f16)
    for f in FMTS {
        let mut r = synth::Rng::new(77 + f.id() as u64);
        let rows = 50;
        let k = 1024;
        let m: Vec<u8> = (0..rows * f.row_bytes(k)).map(|_| r.next_u64() as u8).collect();
        check_matrix(f, &m, rows, k, &format!("{} random bytes", f.name()));
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ds-quant/tests/fixtures").join(format!("{name}.bin"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn xc_real_fixture_slices() {
    for (name, f, k) in [
        ("iq1m_up_e0", WFmt::IQ1M, 5120),
        ("iq1m_up_e383", WFmt::IQ1M, 5120),
        ("iq1m_down_e5", WFmt::IQ1M, 2304),
        ("iq2xxs_up_e0", WFmt::IQ2XXS, 5120),
        ("iq2xxs_up_e100", WFmt::IQ2XXS, 5120),
        ("iq2xs_up_e0", WFmt::IQ2XS, 5120),
        ("iq2xs_up_e250", WFmt::IQ2XS, 5120),
        ("rand_IQ1_M", WFmt::IQ1M, 256),
        ("rand_IQ2_XXS", WFmt::IQ2XXS, 256),
        ("rand_IQ2_XS", WFmt::IQ2XS, 256),
    ] {
        let w = fixture(name);
        let rows = w.len() / f.row_bytes(k);
        let n = check_matrix(f, &w[..rows * f.row_bytes(k)], rows, k, name);
        println!("{name}: {rows} rows, {n} values bit-equal");
    }
}

pub fn model_first_shard() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("DS_QUANT_MODELS")?);
    let dir = if dir.join("DeepSeek-V4.1-Flash").is_dir() { dir.join("DeepSeek-V4.1-Flash") } else { dir };
    let mut v: Vec<_> = std::fs::read_dir(&dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).map_or(false, |n| n.ends_with(".gguf") && n.contains("-00001-of-"))).collect();
    v.sort();
    v.into_iter().next()
}

#[test]
fn xc_whole_real_experts_of_the_model_file() {
    // gate, up and down of one expert for every (gate-up, down) format pair of the 40 layers
    let Some(first) = model_first_shard() else {
        eprintln!("model files not found: test skipped (set DS_QUANT_MODELS)");
        return;
    };
    let set = ds_gguf::GgufSet::open(&first).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let mut total = 0;
    for l in 0..40usize {
        let g = set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().clone();
        let u = set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight")).unwrap().clone();
        let d = set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap().clone();
        let (fg, fd) = (WFmt::from_ggml(g.ty.id()).unwrap(), WFmt::from_ggml(d.ty.id()).unwrap());
        if !seen.insert((fg, fd)) {
            continue;
        }
        let e = (l as u64 * 53 + 11) % 384;
        for (t, f, rows, k) in [(&g, fg, 2304usize, 5120usize), (&u, fg, 2304, 5120), (&d, fd, 5120, 2304)] {
            let mut b = vec![0u8; rows * f.row_bytes(k)];
            set.read_expert_into(t, e, &mut b).unwrap();
            total += check_matrix(f, &b, rows, k, &format!("layer {l} {} expert {e}", t.name));
        }
        println!("layer {l} expert {e} {}/{}: gate, up, down bit-equal", fg.name(), fd.name());
    }
    println!("{} format pairs, {total} values", seen.len());
    assert!(seen.len() >= 2);
}
