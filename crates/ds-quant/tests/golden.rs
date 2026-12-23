//! Golden tests on slices of the real model files (tests/fixtures, listed in fixtures/manifest.tsv).
//!
//! Reference per format (see tests/fixtures/manifest.tsv, column golden_source):
//! * Q8_0, Q5_K, Q6_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ1_M, MXFP4: gguf-py `gguf.quants.dequantize`, an
//!   independent numpy implementation (separate code, IQ grids in its own packed-hex encoding).
//! * F32, F16, BF16: numpy views / shifts.
//!
//! The decoded values must match the golden values bit for bit (max abs error 0). Run with
//! `cargo test -p ds-quant --test golden -- --nocapture` to see the per-format report.

use ds_quant::{decode_and_dot_f64, decode_blocks, decode_range, QuantFormat, TensorView};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Fixture {
    name: String,
    format: QuantFormat,
    k: usize,
    n_rows: usize,
    source: String,
    model_file: String,
    abs_offset: u64,
    tensor_end: u64,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures")
}

fn manifest() -> Vec<Fixture> {
    let text = std::fs::read_to_string(fixture_dir().join("manifest.tsv")).expect("manifest.tsv");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            assert_eq!(c.len(), 11, "manifest line: {l}");
            Fixture {
                name: c[0].to_string(),
                format: QuantFormat::from_name(c[1]).expect("format"),
                k: c[2].parse().unwrap(),
                n_rows: c[3].parse().unwrap(),
                source: c[4].to_string(),
                model_file: c[5].to_string(),
                abs_offset: c[9].parse().unwrap(),
                tensor_end: c[10].parse().unwrap(),
            }
        })
        .collect()
}

fn read(name: &str, ext: &str) -> Vec<u8> {
    std::fs::read(fixture_dir().join(format!("{name}.{ext}"))).unwrap()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

/// The vector the golden dot products were made with.
fn test_vector(k: usize) -> Vec<f32> {
    (0..k as i64).map(|i| (((i * 7919 + 13) % 2001) - 1000) as f32 / 1000.0).collect()
}

#[test]
fn fixtures_match_independent_reference() {
    let fx = manifest();
    assert!(fx.len() >= 11);
    // format -> (values compared, max abs error, bit mismatches, dot rows, max dot rel error, sources)
    let mut report: BTreeMap<&str, (usize, f32, usize, usize, f64, String)> = BTreeMap::new();
    for f in &fx {
        let raw = read(&f.name, "bin");
        let gold = f32s(&read(&f.name, "f32"));
        let gdot = f64s(&read(&f.name, "dot"));
        assert_eq!(gold.len(), f.k * f.n_rows, "{}", f.name);
        assert_eq!(gdot.len(), f.n_rows);

        let mut got = vec![0.0f32; gold.len()];
        decode_blocks(f.format, &raw, &mut got).unwrap();
        let mut max_err = 0.0f32;
        let mut mism = 0;
        for (a, b) in got.iter().zip(&gold) {
            if a.to_bits() != b.to_bits() {
                mism += 1;
            }
            max_err = max_err.max((a - b).abs());
        }

        // Row access through a 2-D view of the slice, range decode, and decode-and-dot per row.
        let view = TensorView::new_2d(f.format, &raw, f.k, f.n_rows).unwrap();
        let x = test_vector(f.k);
        let mut row = vec![0.0f32; f.k];
        let mut max_rel = 0.0f64;
        for r in 0..f.n_rows {
            view.decode_row(0, r, &mut row).unwrap();
            assert_eq!(&row[..], &got[r * f.k..(r + 1) * f.k], "{} row {r}", f.name);
            let d = decode_and_dot_f64(f.format, view.row(0, r).unwrap(), &x).unwrap();
            let rel = (d - gdot[r]).abs() / gdot[r].abs().max(1e-30);
            max_rel = max_rel.max(rel);
        }
        let mid = gold.len() / 2 - 3;
        let mut part = vec![0.0f32; 7];
        decode_range(f.format, &raw, mid, &mut part).unwrap();
        assert_eq!(&part[..], &got[mid..mid + 7]);

        let e = report.entry(f.format.name()).or_insert((0, 0.0, 0, 0, 0.0, String::new()));
        e.0 += gold.len();
        e.1 = e.1.max(max_err);
        e.2 += mism;
        e.3 += f.n_rows;
        e.4 = e.4.max(max_rel);
        if !e.5.contains(&f.source) {
            if !e.5.is_empty() {
                e.5.push(',');
            }
            e.5.push_str(&f.source);
        }
    }
    println!("format    values  max_abs_err  bit_mismatches  dot_rows  dot_max_rel_err  reference");
    for (name, (n, err, mism, rows, rel, src)) in &report {
        println!("{name:<8} {n:>7}  {err:>11.3e}  {mism:>14}  {rows:>8}  {rel:>15.3e}  {src}");
    }
    assert_eq!(report.len(), 11, "every format has a fixture");
    for (name, (_, err, mism, _, rel, _)) in &report {
        assert_eq!(*mism, 0, "{name}: values differ from the reference");
        assert_eq!(*err, 0.0, "{name}");
        // Dot: both sides sum the same f32 products in f64, numpy in a different order.
        assert!(*rel < 1e-9, "{name}: dot rel error {rel}");
    }
}

/// Needs the real model files under $DS_QUANT_MODELS, at the paths of manifest.tsv: checks that the fixture bytes are
/// the bytes at the recorded offsets, and decodes up to 128 KB after each fixture (inside the same tensor) checking every value is finite.
#[test]
#[ignore = "needs the real model files (set DS_QUANT_MODELS)"]
fn fixtures_come_from_the_model_files() {
    use std::io::{Read, Seek, SeekFrom};
    let root = std::env::var("DS_QUANT_MODELS").expect("set DS_QUANT_MODELS to the folder of the model folders");
    for f in manifest() {
        let raw = read(&f.name, "bin");
        let mut file = std::fs::File::open(Path::new(&root).join(&f.model_file)).unwrap();
        file.seek(SeekFrom::Start(f.abs_offset)).unwrap();
        let mut buf = vec![0u8; raw.len()];
        file.read_exact(&mut buf).unwrap();
        assert_eq!(buf, raw, "{}: bytes differ from the model file", f.name);

        let rb = f.format.row_bytes(f.k).unwrap();
        let left = f.tensor_end - f.abs_offset - raw.len() as u64;
        let rows = ((128u64 << 10).min(left) as usize) / rb;
        let mut more = vec![0u8; rows * rb];
        let got = file.read(&mut more).unwrap();
        let rows = got / rb;
        let mut out = vec![0.0f32; rows * f.k];
        decode_blocks(f.format, &more[..rows * rb], &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "{}: non-finite value after the fixture", f.name);
        println!("{:<22} ok, +{rows} rows finite", f.name);
    }
}
