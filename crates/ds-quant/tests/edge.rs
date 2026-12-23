//! Edge cases of the public API added in review: size arithmetic near usize::MAX, empty tensors,
//! and range / row decoding checked against the independent gguf-py golden values (not only against
//! this crate's own `decode_blocks`).

use ds_quant::{decode_and_dot, decode_blocks, decode_range, QuantError, QuantFormat, TensorView};
use std::path::Path;

fn load(name: &str) -> (Vec<u8>, Vec<f32>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let raw = std::fs::read(dir.join(format!("rand_{name}.bin"))).unwrap();
    let gold = std::fs::read(dir.join(format!("rand_{name}.f32")))
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (raw, gold)
}

const RAND: [&str; 8] = ["Q8_0", "Q5_K", "Q6_K", "IQ4_NL", "IQ2_XXS", "IQ2_XS", "IQ1_M", "MXFP4"];

#[test]
fn decode_range_unaligned_against_gguf_py() {
    // Independent: golden from gguf-py; ranges start/end inside blocks and span several blocks.
    for name in RAND {
        let f = QuantFormat::from_name(name).unwrap();
        let (raw, gold) = load(name);
        let n = gold.len();
        for &(s, len) in &[(1, 31), (31, 2), (255, 3), (100, 700), (n - 257, 257), (n / 2 + 13, 1000), (0, n)] {
            let mut out = vec![0.0f32; len];
            decode_range(f, &raw, s, &mut out).unwrap();
            assert!(
                out.iter().zip(&gold[s..s + len]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name} range {s}+{len}"
            );
        }
    }
}

#[test]
fn tensor_view_rows_and_experts_against_gguf_py() {
    // Independent golden; the rand fixture is viewed as experts x rows x k (k = 2 blocks).
    for name in RAND {
        let f = QuantFormat::from_name(name).unwrap();
        let (raw, gold) = load(name);
        let k = 2 * f.block_values();
        let total_rows = gold.len() / k;
        let experts = 4;
        let rows = total_rows / experts;
        let used = experts * rows * f.row_bytes(k).unwrap();
        let t = TensorView::new(f, &raw[..used], k, rows, experts).unwrap();
        for e in 0..experts {
            let m = t.decode_expert(e).unwrap();
            let base = e * rows * k;
            assert!(m.iter().zip(&gold[base..base + rows * k]).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} e{e}");
            let mut row = vec![0.0; k];
            t.decode_row(e, rows - 1, &mut row).unwrap();
            let s = base + (rows - 1) * k;
            assert!(row.iter().zip(&gold[s..s + k]).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} last row");
        }
    }
}

#[test]
fn size_arithmetic_near_usize_max_is_an_error_not_a_wrap() {
    // 34 bytes hold 32 values, so a value count near usize::MAX overflows the byte count.
    let n = usize::MAX - usize::MAX % 32;
    assert_eq!(QuantFormat::Q8_0.row_bytes(n), Err(QuantError::Overflow));
    assert_eq!(QuantFormat::F32.row_bytes(n), Err(QuantError::Overflow));
    // The other direction: bytes -> values (32 values per 18 bytes).
    let b = usize::MAX - usize::MAX % 18;
    assert_eq!(QuantFormat::IQ4NL.values_in(b), Err(QuantError::Overflow));
    assert!(matches!(QuantFormat::Q6K.values_in(usize::MAX), Err(QuantError::BytesNotBlockMultiple { .. })));
    // A 110 GB tensor's byte count fits in usize (64-bit): 110e9 bytes of IQ2_XXS.
    let bytes = (110_000_000_000usize / 66) * 66;
    assert_eq!(QuantFormat::IQ2XXS.values_in(bytes).unwrap(), bytes / 66 * 256);
    // Offsets above 4 GiB: a row index of 5e8 with 8 blocks of IQ4_NL per row stays in usize arithmetic.
    let rb = QuantFormat::IQ4NL.row_bytes(256).unwrap();
    assert_eq!(500_000_000usize * rb, 72_000_000_000);
    // Shape whose element count overflows but data is tiny.
    assert_eq!(
        TensorView::new(QuantFormat::F32, &[], 1 << 40, 1 << 40, 1 << 40).unwrap_err(),
        QuantError::Overflow
    );
}

#[test]
fn empty_tensors_are_valid_and_empty() {
    for (rows, experts) in [(0usize, 3usize), (4, 0), (0, 0)] {
        let t = TensorView::new(QuantFormat::Q8_0, &[], 32, rows, experts).unwrap();
        if experts == 0 {
            assert!(matches!(t.expert(0), Err(QuantError::OutOfRange { what: "expert", .. })));
        } else {
            assert!(t.expert(0).unwrap().is_empty());
            assert!(t.decode_expert(0).unwrap().is_empty());
            assert!(matches!(t.row(0, 0), Err(QuantError::OutOfRange { what: "row", .. })));
            let mut y: [f32; 0] = [];
            t.matvec(0, &[0.0; 32], &mut y).unwrap();
        }
    }
    // Zero-length decode / dot.
    decode_blocks(QuantFormat::Q5K, &[], &mut []).unwrap();
    assert_eq!(decode_and_dot(QuantFormat::Q5K, &[], &[]).unwrap(), 0.0);
}

#[test]
fn decode_expert_checks_the_expert_before_allocating() {
    let data = vec![0u8; 34 * 8];
    let t = TensorView::new(QuantFormat::Q8_0, &data, 32, 4, 2).unwrap();
    assert!(matches!(t.decode_expert(2), Err(QuantError::OutOfRange { what: "expert", .. })));
}

#[test]
fn nan_and_inf_scales_propagate_like_ggml() {
    // f16 scale 0x7E00 (NaN) and 0x7C00 (inf): q * d is NaN / +-inf / NaN for q = 0 (0 * inf).
    let mut blk = vec![0u8; 34];
    blk[..2].copy_from_slice(&0x7C00u16.to_le_bytes());
    blk[2] = 1;
    blk[3] = 0xFF; // -1
    let y = ds_quant::decode_to_vec(QuantFormat::Q8_0, &blk).unwrap();
    assert_eq!((y[0], y[1]), (f32::INFINITY, f32::NEG_INFINITY));
    assert!(y[2].is_nan());
    blk[..2].copy_from_slice(&0x7E00u16.to_le_bytes());
    assert!(ds_quant::decode_to_vec(QuantFormat::Q8_0, &blk).unwrap().iter().all(|v| v.is_nan()));
}
