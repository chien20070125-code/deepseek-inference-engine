//! Pictures in a prompt, on the whole model against the CPU reference (ds-ref, ds-vision). Needs the model files (env DSRS_GGUF, default
//! the 1214 folder) and the RTX 5090 with about 25 GB free:
//!   cargo test -p ds-engine --release --offline --test gpu_picture -- --ignored --nocapture --test-threads 1
//!
//! The encoder itself is checked in ds-cuda (tests/vision.rs). Here: what the trunk makes of its rows.

use ds_cuda::pack::{unpack, Fmt};
use ds_engine::{EngineOpts, PictureRows, PICTURE_TOKEN};
use ds_ref::{mat, ops::log_softmax, Model, Options, State};
use ds_vision::{to_bf16, unbf16, Tower, Variant};
use std::path::PathBuf;
use std::sync::Arc;

mod support;
use support::{dir, load, tokenizer};

const D: usize = 5120;

fn mmproj() -> PathBuf {
    let named = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().starts_with("mmproj");
    std::fs::read_dir(dir()).unwrap().map(|e| e.unwrap().path()).find(named).expect("no mmproj file")
}

fn opts() -> EngineOpts {
    EngineOpts { expert_bytes: 12_000_000_000, counts: support::exact().counts, max_pos: 4096, ..EngineOpts::default() }
}

/// What the chat template writes for a picture and a text behind it, without thinking: the ids, and where the picture's `n` positions are.
fn prompt(t: &ds_tok::Tokenizer, n: usize, text: &str) -> (Vec<u32>, std::ops::Range<usize>) {
    let mut ids = t.encode("<｜begin▁of▁sentence｜><｜User｜>", true);
    let at = ids.len()..ids.len() + n;
    ids.extend(std::iter::repeat_n(t.token_id(PICTURE_TOKEN).unwrap(), n));
    ids.extend(t.encode(&format!("\n\n{text}"), false));
    ids.extend(t.encode("<｜Assistant｜></think>", true));
    (ids, at)
}

fn best(lp: &[f32], n: usize) -> Vec<usize> {
    let mut o: Vec<usize> = (0..lp.len()).collect();
    o.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    o.truncate(n);
    o
}

fn error<'a>(rows: impl Iterator<Item = (Vec<f32>, &'a [f32])>) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (a, b) in rows {
        for (x, y) in a.iter().zip(b) {
            d += (*x as f64 - *y as f64).powi(2);
            n += (*y as f64).powi(2);
        }
    }
    (d / n).sqrt()
}

/// A small picture (3 x 3 cells): the window rows of every layer and the first token, against the reference.
#[test]
#[ignore = "needs the model files, the RTX 5090 and about 2 minutes of CPU"]
fn every_layer_reads_a_picture_as_the_reference() {
    const SIDE: usize = 126;
    let rgb: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = ((i % SIDE) as i32, (i / SIDE) as i32);
            if (x - 40).pow(2) + (y - 40).pow(2) < 900 { [220, 20, 20] } else if y > 90 && x > 20 { [20, 40, 220] } else { [255, 255, 255] }
        })
        .collect();
    let bf = Arc::new(to_bf16(&Tower::load(&mmproj()).unwrap().encode(&rgb, SIDE, SIDE, 16, Variant::default()).unwrap()));
    let rows = unbf16(&bf);
    mat::set_threads(16);
    let m = Model::load(&ds_engine::shards(&dir()).unwrap(), Options::default(), &mut |_| {}).unwrap();
    let (ids, at) = prompt(&tokenizer(&m.set), rows.len() / D, "Which shapes and colours are these?");
    let (mut st, mut want) = (State::default(), Vec::new());
    let t0 = std::time::Instant::now();
    for (p, &id) in ids.iter().enumerate() {
        let r = if at.contains(&p) { m.forward_picture(&mut st, id, &rows[(p - at.start) * D..][..D], false) } else { m.forward(&mut st, id, false) };
        want = r.unwrap().0;
    }
    println!("reference: {} positions, {} of the picture, {:.0} s", ids.len(), at.len(), t0.elapsed().as_secs_f64());
    drop(m);
    let mut e = load(opts());
    e.show(vec![PictureRows { at: at.start, rows: bf.clone() }]);
    let got = e.read(0, &ids).unwrap();
    let (mut worst, mut first) = (0f64, 0f64);
    for l in 0..40 {
        let w = e.stages().iter().find(|s| s.layers().contains(&l)).unwrap().held(0, l).unwrap().0;
        let of = |keep: &dyn Fn(usize) -> bool| error((0..ids.len()).filter(|&p| keep(p)).map(|p| (unpack(Fmt::Fp8, &w[p * Fmt::Fp8.row_bytes()..][..Fmt::Fp8.row_bytes()]), &st.win[l][p][..])));
        let (pic, before, behind) = (of(&|p| at.contains(&p)), of(&|p| p < at.start), of(&|p| p >= at.end));
        println!("layer {l:2}: error of the window rows: before the picture {before:.4}, in it {pic:.4}, behind it {behind:.4}");
        worst = worst.max(pic).max(behind);
        if l <= 2 {
            first = first.max(pic).max(behind);
        }
    }
    let (a, b) = (log_softmax(&got), log_softmax(&want));
    for i in best(&b, 6) {
        println!("token {i}: log-prob {:.4}, reference {:.4}", a[i], b[i]);
    }
    // Every layer by itself is as close to the reference as with text (tests/read.rs of ds-cuda, block*_picture). From layer to layer the
    // difference grows, since experts whose scores are all but equal change places.
    assert!(first < 0.03 && worst < 0.6, "rows differ by {first} in layers 1 and 2, by {worst} in all");
    assert_eq!(best(&a, 1), best(&b, 1), "the first token");

    // in parts, the first of which ends in the middle of the picture
    e.reset();
    e.show(vec![PictureRows { at: at.start, rows: bf }]);
    e.read(0, &ids[..at.start + 5]).unwrap();
    let c = log_softmax(&e.read(0, &ids[at.start + 5..]).unwrap());
    let far = best(&b, 3).into_iter().map(|i| (a[i] - c[i]).abs()).fold(0.0, f32::max);
    println!("read in two parts: the best tokens are {far:.3} nats from those of one read");
    assert_eq!(best(&c, 1), best(&a, 1));
}
