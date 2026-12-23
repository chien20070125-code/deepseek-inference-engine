//! The picture positions of `ds-ref` on the real trunk (ignored unless asked for; about 6 GB of memory):
//! `cargo test -p ds-vision --release --offline --test trunk -- --ignored --nocapture`
//! `DSVISION_MODEL_DIR` names another folder.

use ds_quant::{decode_to_vec, QuantFormat};
use ds_ref::{mat, ops, Model, Options, State, Trace};
use std::path::PathBuf;


/// The trunk's and the Engram's shards `*-NNNNN-of-MMMMM.gguf`, in the order of their numbers.
fn shards(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).expect("model folder") {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let no = name.strip_suffix(".gguf").and_then(|n| n.rsplit_once("-of-")).and_then(|(n, _)| n.rsplit_once('-'));
        if let Some(n) = no.and_then(|(_, n)| n.parse().ok()) {
            v.push((n, p));
        }
    }
    v.sort();
    v.into_iter().map(|x| x.1).collect()
}

/// Token `tok`'s embedding row, as the trunk takes it.
fn embedding(m: &Model, tok: u32) -> Vec<f32> {
    let t = &m.tok_embd;
    let fmt = QuantFormat::from_ggml_type(t.ty.id()).unwrap();
    let rb = fmt.row_bytes(m.cfg.dim).unwrap();
    let mut buf = vec![0u8; rb];
    m.set.read_range_into(t, tok as u64 * rb as u64, &mut buf).unwrap();
    decode_to_vec(fmt, &buf).unwrap().into_iter().map(ops::bf16_round).collect()
}

/// BOS, the position under test, one text token.
fn three(m: &Model, mid: u32, row: Option<&[f32]>) -> (State, Trace, Vec<f32>) {
    let mut st = State::default();
    m.forward(&mut st, 0, false).unwrap();
    let tr = match row {
        Some(r) => m.forward_picture(&mut st, mid, r, false).unwrap().1,
        None => m.forward(&mut st, mid, false).unwrap().1,
    };
    let logits = m.forward(&mut st, 3240, false).unwrap().0;
    (st, tr, logits)
}

fn picks(t: &Trace) -> Vec<Vec<usize>> {
    t.route.iter().map(|r| r.0.clone()).collect()
}

#[test]
#[ignore]
fn picture_position_rules() {
    let dir = std::env::var_os("DSVISION_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| panic!("set DSVISION_MODEL_DIR to the model's folder"));
    mat::set_threads(8);
    let mut m = Model::load(&shards(&dir), Options::default(), &mut |_| {}).expect("load");
    assert!(m.blocks.iter().all(|b| b.probs_b_vl.as_ref().is_some_and(|v| v != &b.probs_b)), "no picture routing bias");
    let row = embedding(&m, 11273);

    // the row and not the token is read, no Engram rows, and no later n-gram reaches the token id there
    let (st, a, la) = three(&m, 260, Some(&row));
    assert_eq!(st.picture, [false, true, false]);
    assert!(a.engram_gates.iter().all(Option::is_none), "Engram rows at a picture position");
    let (_, b, lb) = three(&m, 294, Some(&row));
    assert!(picks(&a) == picks(&b) && la == lb, "the picture position's token id shows");

    // it routes with exp_probs_b_vl. Without the Engram, a text position fed the same row picks other experts (only the
    // bias is left to differ), and the same ones once the text bias is replaced by the picture's
    m.opts.no_engram = true;
    let (_, t, _) = three(&m, 11273, None);
    let (_, n, _) = three(&m, 260, Some(&row));
    assert!(picks(&t) != picks(&n), "a picture position routes like a text one");
    for bl in &mut m.blocks {
        bl.probs_b = bl.probs_b_vl.clone().unwrap();
    }
    let (_, p, _) = three(&m, 260, Some(&row));
    let mut st = State::default();
    m.forward(&mut st, 0, false).unwrap();
    let (lp, s) = m.forward(&mut st, 11273, false).unwrap();
    assert_eq!(picks(&s), picks(&p));
    let mut st = State::default();
    m.forward(&mut st, 0, false).unwrap();
    let (lq, _) = m.forward_picture(&mut st, 260, &row, false).unwrap();
    assert!(lp == lq, "a picture position with a token's row differs from that token");
}
