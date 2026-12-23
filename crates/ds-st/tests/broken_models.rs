//! Well-formed files that do not hold what the Qwen4 recipes expect.

use ds_st::{qwen4, StSet};

/// One file with these `(name, dtype, shape, bytes)` tensors.
fn set(file: &str, tensors: &[(&str, &str, &str, Vec<u8>)]) -> StSet {
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let (a, b) = (data.len(), data.len() + bytes.len());
        entries.push(format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{a},{b}]}}"#));
        data.extend_from_slice(bytes);
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(data);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(file);
    std::fs::write(&path, out).unwrap();
    StSet::open_files(&[path]).unwrap()
}

/// `shape` and `load` of the first `values` of a GGUF tensor.
fn both(st: &StSet, gguf: &str, values: usize) -> (Result<(u64, u64), String>, Result<Vec<f32>, String>) {
    let src = qwen4::source(gguf, 0).unwrap();
    let mut out = vec![0.0; values];
    let shape = qwen4::shape(st, &src).map_err(|e| e.0);
    let load = qwen4::load(st, &src, 0, &mut out).map_err(|e| e.0).map(|()| out);
    (shape, load)
}

fn refused(st: &StSet, gguf: &str, values: usize, what: &str) {
    let (shape, load) = both(st, gguf, values);
    for e in [shape.map(|_| ()).unwrap_err(), load.map(|_| ()).unwrap_err()] {
        assert!(e.contains(what), "wanted '{what}', got '{e}'");
    }
}

const L: &str = "model.language_model.layers.0.";

#[test]
fn missing_or_misshapen_scales() {
    let w = format!("{L}mlp.experts.0.gate_proj.weight");
    let s = format!("{L}mlp.experts.0.gate_proj.weight_scale");
    let g = format!("{L}mlp.experts.0.gate_proj.weight_scale_2");
    let gguf = "blk.0.ffn_gate_exps.weight";
    let weight = || (w.as_str(), "U8", "[1,8]", vec![0x11u8; 8]);
    let scale = |dtype, shape, n| (s.as_str(), dtype, shape, vec![0x38u8; n]);
    let global = |dtype, shape, b: &[u8]| (g.as_str(), dtype, shape, b.to_vec());
    let one = 1.0f32.to_le_bytes();

    let good = set("s0", &[weight(), scale("F8_E4M3", "[1,1]", 1), global("F32", "[]", &one)]);
    assert_eq!(both(&good, gguf, 16), (Ok((1, 16)), Ok(vec![0.5; 16])));
    refused(&set("s1", &[weight(), global("F32", "[]", &one)]), gguf, 16, "weight_scale");
    refused(&set("s2", &[weight(), scale("F8_E4M3", "[1,1]", 1)]), gguf, 16, "weight_scale_2");
    refused(&set("s3", &[weight(), scale("F8_E4M3", "[2,1]", 2), global("F32", "[]", &one)]), gguf, 16, "does not fit");
    refused(&set("s4", &[weight(), scale("U8", "[1,1]", 1), global("F32", "[]", &one)]), gguf, 16, "does not fit");
    refused(&set("s5", &[weight(), scale("F8_E4M3", "[1,1]", 1), global("BF16", "[2]", &one)]), gguf, 16, "not one F32");
}

#[test]
fn scales_that_are_not_numbers() {
    let p = format!("{L}mlp.experts.0.gate_proj.");
    let load = |code: u8, global: f32| {
        let (w, s, g) = (format!("{p}weight"), format!("{p}weight_scale"), format!("{p}weight_scale_2"));
        let st = set("n0", &[(&w, "U8", "[1,8]", vec![0x11; 8]), (&s, "F8_E4M3", "[1,1]", vec![code]), (&g, "F32", "[]", global.to_le_bytes().to_vec())]);
        both(&st, "blk.0.ffn_gate_exps.weight", 16).1
    };
    // The largest scale there is stays good.
    assert_eq!(load(0x7e, 1.0).unwrap(), vec![224.0; 16]);
    for code in [0x7f, 0x80, 0xb8, 0xff] {
        assert!(load(code, 1.0).unwrap_err().contains("scale code"), "{code:#x}");
    }
    for global in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(load(0x38, global).unwrap_err().contains("weight_scale_2: scale"), "{global}");
    }
    // The one scale of an FP8 table.
    let (w, s) = (format!("{L}ple.ple_embedding.ngram_embedding.shard_0.weight"), format!("{L}ple.ple_embedding.ngram_embedding.weight_scale"));
    let st = set("n1", &[(&w, "F8_E4M3", "[1,2]", vec![0x38; 2]), (&s, "F32", "[]", f32::NAN.to_le_bytes().to_vec())]);
    assert!(qwen4::decode_rows(&st, &w, 0, &mut [0.0; 2]).unwrap_err().0.contains("scale NaN"));
}

#[test]
fn value_head_tensors_that_are_too_short() {
    let bias = format!("{L}linear_attn.dt_bias");
    for n in [0usize, 10, 16, 31] {
        let st = set("v0", &[(&bias, "F32", &format!("[{n}]"), vec![0; 4 * n])]);
        refused(&st, "blk.0.ssm_dt.bias", n, "too few");
    }
    let bytes: Vec<u8> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let st = set("v1", &[(&bias, "F32", "[32]", bytes)]);
    assert_eq!(both(&st, "blk.0.ssm_dt.bias", 32).1.unwrap()[..4], [0.0, 2.0, 4.0, 6.0]);
    // Rows: in_proj_b and in_proj_a need all 32 value heads each.
    let (b, a) = (format!("{L}linear_attn.in_proj_b.weight"), format!("{L}linear_attn.in_proj_a.weight"));
    let st = set("v2", &[(&b, "F32", "[31,1]", vec![0; 124]), (&a, "F32", "[32,1]", vec![0; 128])]);
    refused(&st, "blk.0.ssm_beta_alpha.weight", 63, "too few");
}

#[test]
fn zero_size_tensors_with_huge_dimensions() {
    let h = format!("{L}attn_hyper_connection.");
    let (down, inject) = (format!("{h}input_mix_weight_down.weight"), format!("{h}block_inject_weight.weight"));
    // I8: one byte per value, so the header's size check lets the huge dimension through.
    let huge = "[18446744073709551615,0]";
    let st = set("z0", &[(&down, "I8", huge, Vec::new()), (&inject, "I8", huge, Vec::new())]);
    refused(&st, "blk.0.hc_attn_down_inject.weight", 0, "does not fit");
    let wide = "[0,18446744073709551615]";
    let st = set("z1", &[("mtp.fc_embedding.weight", "I8", wide, Vec::new()), ("mtp.fc_hidden.weight", "I8", wide, Vec::new())]);
    refused(&st, "blk.40.nextn.eh_proj.weight", 0, "does not fit");
}
