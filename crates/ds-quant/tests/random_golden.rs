//! Differential test on random blocks (tests/fixtures/rand_*.bin, golden values from gguf-py).
//!
//! Real model slices only reach the code paths that real weights use. These fixtures are random bytes with
//! finite scales, so every grid entry, sign pattern, sub-block scale bit and f16 scale class occurs. The
//! golden values are gguf-py's `dequantize` (an independent numpy decoder). Comparison is bit exact.

use ds_quant::{decode_blocks, QuantFormat};
use std::path::Path;

#[test]
fn random_blocks_match_gguf_py_bit_for_bit() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let mut total = 0;
    for name in ["Q8_0", "Q5_K", "Q6_K", "IQ4_NL", "IQ2_XXS", "IQ2_XS", "IQ1_M", "MXFP4"] {
        let f = QuantFormat::from_name(name).unwrap();
        let raw = std::fs::read(dir.join(format!("rand_{name}.bin"))).unwrap();
        let gold: Vec<f32> = std::fs::read(dir.join(format!("rand_{name}.f32")))
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut got = vec![0.0f32; gold.len()];
        decode_blocks(f, &raw, &mut got).unwrap();
        let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != gold[i].to_bits()).collect();
        assert!(
            bad.is_empty(),
            "{name}: {} of {} values differ, first at {} (got {:e}, gguf-py {:e})",
            bad.len(),
            got.len(),
            bad.first().copied().unwrap_or(0),
            got[bad[0]],
            gold[bad[0]]
        );
        total += got.len();
    }
    println!("random blocks: {total} values bit-exact");
}
