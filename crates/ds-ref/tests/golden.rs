//! Golden-value test on the real weights (review addition). Needs the model, so it is ignored unless asked for:
//!
//! ```text
//! DSREF_MODEL_DIR=<model folder> \
//!   cargo test --release -p ds-ref --test golden -- --ignored --nocapture
//! ```
//!
//! The 13 ids are the chat prompt "Name three colors of a rainbow, please." (ds-tok, non-thinking template). The golden
//! numbers were written down from the reference's own run (12 threads); they pin the routing of
//! every layer shown, the next-token distribution and the size of the last hidden state, so a wiring change in any
//! step of a block (rope, norm, HC, router, Engram, attention, expert read) moves at least one of them. The tolerances
//! are tight enough to see a wrong step, loose enough for the rounding differences measured in review.

use ds_ref::{mat, ops, Model, Options, State};
use std::path::PathBuf;

const IDS: [u32; 13] = [0, 128803, 3240, 2038, 11273, 294, 260, 60937, 14, 8033, 16, 128804, 128822];
/// Experts picked at the last position (index 12), `(layer, [6 ids in picked order])`.
const PICKS: [(usize, [usize; 6]); 6] = [
    (0, [10, 250, 282, 369, 254, 355]),
    (1, [124, 317, 95, 345, 369, 355]),
    (2, [98, 173, 181, 248, 250, 333]),
    (14, [375, 88, 380, 157, 210, 3]),
    (20, [352, 167, 357, 307, 98, 338]),
    (39, [30, 84, 56, 306, 268, 33]),
];

fn shards(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).expect("model dir") {
        let p = e.unwrap().path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if let (true, Some(i)) = (name.ends_with(".gguf"), name.rfind("-of-")) {
            if let Some(j) = name[..i].rfind('-') {
                if let Ok(n) = name[j + 1..i].parse::<u32>() {
                    v.push((n, p));
                }
            }
        }
    }
    v.sort();
    v.into_iter().map(|x| x.1).collect()
}

#[test]
#[ignore]
fn golden_chat_prompt() {
    // The test only runs when asked for (--ignored), so a missing model must fail, not pass silently (it used to
    // return early when DSREF_MODEL_DIR was unset and report "ok" after 0 s).
    let dir = std::env::var_os("DSREF_MODEL_DIR")
        .or_else(|| std::env::var_os("DSRS_GGUF"))
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set DSREF_MODEL_DIR to the model's folder"));
    assert!(dir.is_dir(), "model folder {} not found: set DSREF_MODEL_DIR", dir.display());
    mat::set_threads(12);
    let model = Model::load(&shards(&dir), Options::default(), &mut |_| {}).expect("load");
    let mut st = State::default();
    let mut last = None;
    for &id in &IDS {
        last = Some(model.forward(&mut st, id, true).expect("forward"));
    }
    let (logits, tr) = last.unwrap();
    let lp = ops::log_softmax(&logits);
    let top = (0..lp.len()).max_by(|&a, &b| lp[a].partial_cmp(&lp[b]).unwrap()).unwrap();
    let norm39 = tr.norms[39];
    eprintln!("top1 {top} logp {:.5} norm39 {norm39:.3}", lp[top]);
    let mut bad: Vec<String> = Vec::new();
    for (l, want) in PICKS {
        if tr.route[l].0 != want {
            bad.push(format!("layer {l} picks {:?} want {:?}", tr.route[l].0, want));
        }
    }
    if top != 14238 {
        bad.push(format!("top-1 token {top}, want 14238"));
    }
    if (lp[14238] - (-0.67209)).abs() > 0.03 {
        bad.push(format!("log-prob of top-1 {:.4}, want -0.6721 +- 0.03", lp[14238]));
    }
    if (norm39 / 486.407 - 1.0).abs() > 0.03 {
        bad.push(format!("stream norm after block 39 {norm39:.2}, want 486.4 +- 3%"));
    }
    assert!(bad.is_empty(), "golden mismatch: {bad:#?}");
}
