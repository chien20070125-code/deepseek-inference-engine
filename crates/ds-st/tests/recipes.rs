//! The recipes on small made-up tensors whose values say where they came from, so that the
//! tests hold without the model folder.

use ds_st::{qwen4, StSet};

fn set(file: &str, tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> StSet {
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let (a, b) = (data.len(), data.len() + bytes.len());
        entries.push(format!(r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{a},{b}]}}"#));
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

/// An F32 tensor holding `from, from + 1, ...`.
fn count(name: &str, shape: &[u64], from: u32) -> (String, &'static str, Vec<u64>, Vec<u8>) {
    let n = shape.iter().product::<u64>() as u32;
    (name.to_string(), "F32", shape.to_vec(), (from..from + n).flat_map(|i| (i as f32).to_le_bytes()).collect())
}

/// Rows `first ..` of expert `expert` of a GGUF tensor.
fn rows(st: &StSet, gguf: &str, expert: u64, first: u64, values: usize) -> Vec<f32> {
    let mut out = vec![0.0; values];
    qwen4::load(st, &qwen4::source(gguf, expert).unwrap(), first, &mut out).unwrap();
    out
}

const L: &str = "model.language_model.layers.0.";

#[test]
fn split_merged_and_side_by_side_tensors() {
    let index = format!("{L}self_attn.indexer.index_qk_proj.weight");
    let st = set("r0", &[count(&index, &[640, 1], 0)]);
    assert_eq!(rows(&st, "blk.0.indexer.q_proj.weight", 0, 510, 2), [510.0, 511.0]);
    assert_eq!(rows(&st, "blk.0.indexer.k_proj.weight", 0, 0, 2), [512.0, 513.0]);

    let st = set("r1", &[count("mtp.fc_embedding.weight", &[2, 2], 0), count("mtp.fc_hidden.weight", &[2, 3], 100)]);
    assert_eq!(rows(&st, "blk.40.nextn.eh_proj.weight", 0, 0, 10), [0.0, 1.0, 100.0, 101.0, 102.0, 2.0, 3.0, 103.0, 104.0, 105.0]);

    let h = format!("{L}mlp_hyper_connection.");
    let st = set("r2", &[count(&format!("{h}input_mix_weight_down.weight"), &[2, 2], 0), count(&format!("{h}block_inject_weight.weight"), &[1, 2], 50)]);
    assert_eq!(rows(&st, "blk.0.hc_ffn_down_inject.weight", 0, 1, 4), [2.0, 3.0, 50.0, 51.0]);

    let la = format!("{L}linear_attn.");
    let st = set("r3", &[count(&format!("{la}in_proj_b.weight"), &[32, 1], 0), count(&format!("{la}in_proj_a.weight"), &[32, 1], 100)]);
    assert_eq!(rows(&st, "blk.0.ssm_beta_alpha.weight", 0, 30, 4), [29.0, 31.0, 100.0, 102.0]);

    let mtp = "mtp.layers.0.mlp.experts.";
    let st = set("r4", &[count(&format!("{mtp}gate_up_proj"), &[2, 1024, 1], 0), count(&format!("{mtp}down_proj"), &[2, 2048, 1], 9000)]);
    assert_eq!(rows(&st, "blk.40.ffn_gate_exps.weight", 1, 0, 2), [1024.0, 1025.0]);
    assert_eq!(rows(&st, "blk.40.ffn_up_exps.weight", 1, 0, 2), [1536.0, 1537.0]);
    assert_eq!(rows(&st, "blk.40.ffn_down_exps.weight", 1, 2046, 2), [9000.0 + 4094.0, 9000.0 + 4095.0]);
}

#[test]
fn value_changes() {
    let la = format!("{L}linear_attn.");
    let st = set("r5", &[(format!("{la}A_log"), "F32", vec![32], vec![0; 128]), count(&format!("{L}self_attn.q_norm.weight"), &[3], 0)]);
    assert_eq!(rows(&st, "blk.0.ssm_a", 0, 0, 32), [-1.0; 32]);
    assert_eq!(rows(&st, "blk.0.attn_q_norm.weight", 0, 0, 3), [1.0, 2.0, 3.0]);
}

#[test]
fn nvfp4_rows_from_the_middle() {
    // Three rows of 32 values: row r has code r + 1 everywhere and scale codes for 1 and 2.
    let p = format!("{L}mlp.experts.7.down_proj.");
    let weight: Vec<u8> = (0..3u8).flat_map(|r| [(r + 1) * 0x11; 16]).collect();
    let st = set(
        "r6",
        &[
            (format!("{p}weight"), "U8", vec![3, 16], weight),
            (format!("{p}weight_scale"), "F8_E4M3", vec![3, 2], [0x38, 0x40].repeat(3)),
            (format!("{p}weight_scale_2"), "F32", vec![], 4.0f32.to_le_bytes().to_vec()),
        ],
    );
    let got = rows(&st, "blk.0.ffn_down_exps.weight", 7, 1, 64);
    let want: Vec<f32> = [1.0f32, 1.5].iter().flat_map(|&v| [[v * 4.0; 16], [v * 8.0; 16]].concat()).collect();
    assert_eq!(got, want);
}
