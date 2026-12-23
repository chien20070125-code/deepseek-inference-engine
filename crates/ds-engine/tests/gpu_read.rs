//! Bulk reads (read.rs) against windows, on the whole model. Needs the model files (env DSRS_GGUF) and the
//! RTX 5090 with about 25 GB free:
//!   cargo test -p ds-engine --release --offline --test gpu_read -- --ignored --nocapture --test-threads 1
//!
//! The layers' arithmetic is checked against ds-ref in ds-cuda (tests read, read_moe). Here: that a conversation goes on after a read
//! as it goes on after windows, whatever the read's blocks and the stages are.

use ds_cuda::pack::{unpack, Fmt};
use ds_cuda::stage::Sub;
use ds_engine::{Engine, EngineOpts};
use std::time::Instant;

mod support;
use support::{load, tokens};

/// Tokens at the end of a text that are scored in windows after the read.
const TAIL: usize = 129;

/// An English passage of so many characters, and a Chinese one, as token ids.
fn texts(e: &Engine, chars: usize) -> [Vec<u32>; 2] {
    let doc = include_str!("../../ds-ref/src/model.rs");
    let i = doc.find("\n## ").unwrap();
    let en: String = doc[i..].chars().take(chars).collect();
    [&en, include_str!("data/passage_zh.txt")].map(|t| tokens(e, t))
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64
}

/// Root mean square of the difference.
fn rms(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(a, b)| (a - b) as f64 * (a - b) as f64).sum::<f64>() / a.len() as f64).sqrt()
}

fn error(a: &[f32], b: &[f32]) -> f64 {
    let n = b.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    rms(a, b) * (a.len() as f64).sqrt() / n
}

type Held = Vec<(Vec<u8>, Option<ds_engine::read::SourceBytes>)>;

fn held(e: &Engine) -> Held {
    (0..40).map(|l| e.stages().iter().find(|s| s.layers().contains(&l)).unwrap().held(0, l).unwrap()).collect()
}

/// Relative error of the rows a conversation holds, per layer: the last 128 window rows, compressed rows, keys.
fn compare(got: &Held, held: &Held, end: usize) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for (l, (w, src)) in got.iter().enumerate() {
        let pick = |w: &[u8]| -> Vec<f32> {
            let n = Fmt::Fp8.row_bytes();
            (end.saturating_sub(128)..end).flat_map(|p| unpack(Fmt::Fp8, &w[p % 256 * n..(p % 256 + 1) * n])).collect()
        };
        let mut r = [error(&pick(w), &pick(&held[l].0)), 0.0, 0.0];
        if let (Some(a), Some(b)) = (src, &held[l].1) {
            r[1] = error(&unpack(Fmt::Fp4, &a.rows), &unpack(Fmt::Fp4, &b.rows));
            r[2] = error(&unpack(Fmt::Fp4p, &a.keys), &unpack(Fmt::Fp4p, &b.keys));
        }
        out.push(r);
    }
    out
}

fn show(what: &str, e: &[[f64; 3]]) {
    println!("  {what}: window rows, layer by layer: {}", e.iter().map(|x| format!("{:.3}", x[0])).collect::<Vec<_>>().join(" "));
    println!("  {what}: compressed rows / keys of layers 2, 8, 14, 20: {}", [2, 8, 14, 20].map(|l| format!("{:.3} / {:.3}", e[l][1], e[l][2])).join(", "));
}

/// The rest of a text after one or more ways to read its first rows: rows and log-probabilities against those of `want`. Adds the
/// differences of the log-probabilities to `all`.
fn check(e: &mut Engine, ids: &[u32], what: &str, block: usize, cuts: &[usize], want: &(Held, Vec<f32>), all: &mut Vec<f32>) {
    let n = ids.len() - TAIL;
    e.reset();
    e.take_times();
    e.read_block = block;
    let mut at = 0;
    let t0 = Instant::now();
    for (i, &end) in cuts.iter().chain([&n]).enumerate() {
        if end < n && i % 2 == 0 {
            e.feed(0, &ids[at..end], 2).unwrap();
        } else {
            e.read(0, &ids[at..end]).unwrap();
        }
        at = end;
    }
    println!("  {what}: {:.2} s {:?}", t0.elapsed().as_secs_f64(), e.take_times().read);
    assert_eq!(e.pos(0), n);
    let err = compare(&held(e), &want.0, n);
    show(what, &err);
    let got = e.score(0, &ids[n..], 8).unwrap();
    let (d, r) = (mean(&got) - mean(&want.1), rms(&got, &want.1));
    println!("  {what}: mean log-prob after it {:.4} against {:.4}, rms per token {r:.3}", mean(&got), mean(&want.1));
    // One token differs by 0.1 to 0.3 (last bits, rows of FP8), so one short text says little about the mean; see `same_mean`.
    assert!(d.abs() < 4.0 * r / (got.len() as f64).sqrt(), "the text after the read");
    assert!(err.iter().flatten().all(|&x| x < 0.5), "rows differ");
    all.extend(got.iter().zip(&want.1).map(|(a, b)| a - b));
}

/// All reads of a test together: a text is as likely after a read as after windows.
fn same_mean(all: &[f32]) {
    let se = rms(all, &vec![0.0; all.len()]) / (all.len() as f64).sqrt();
    println!("all reads together: {:+.4} per token over {} tokens, standard error {se:.4}", mean(all), all.len());
    assert!(mean(all).abs() < 0.03);
}

/// With [`Sub::bytes`].
fn in_bytes(e: &mut Engine, f: impl FnOnce(&mut Engine)) {
    e.set_sub(Sub { bytes: true, ..Sub::default() });
    f(e);
    e.set_sub(Sub::default());
}

fn opts() -> EngineOpts {
    EngineOpts { expert_bytes: 12_000_000_000, counts: support::exact().counts, max_pos: 8192, read_from: usize::MAX, ..EngineOpts::default() }
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn text_goes_on_after_a_read_as_after_windows() {
    let mut e = load(opts());
    let mut all = Vec::new();
    for ids in texts(&e, 2000) {
        let n = ids.len() - TAIL;
        println!("{n} rows, then {} tokens scored", TAIL - 1);
        let mut windows = || {
            e.reset();
            let t0 = Instant::now();
            e.feed(0, &ids[..n], 8).unwrap();
            let (s, h) = (t0.elapsed().as_secs_f64(), held(&e));
            let lp = e.score(0, &ids[n..], 8).unwrap();
            println!("  windows: {s:.2} s; mean log-prob after them {:.4}", mean(&lp));
            (h, lp)
        };
        let want = windows();
        if n < 300 {
            // with experts in VRAM two runs differ in the last bits of their sums: how far that goes
            let (h, lp) = windows();
            show("a second run in windows", &compare(&h, &want.0, n));
            println!("  a second run in windows: rms per token {:.3}", rms(&lp, &want.1));
        }
        check(&mut e, &ids, "one read", 8192, &[], &want, &mut all);
        // reads that start at odd positions behind windows
        check(&mut e, &ids, "windows, then reads", 130, &[5, 136, 143], &want, &mut all);
        check(&mut e, &ids, "windows, then one block from an odd position", 8192, &[5], &want, &mut all);
        in_bytes(&mut e, |e| check(e, &ids, "one read, experts in 8 bits", 8192, &[], &want, &mut all));
    }
    same_mean(&all);
}

/// More rows than the layers behind the last KV source need.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn a_long_read_in_one_block_or_more() {
    let mut e = load(opts());
    let [ids, _] = texts(&e, 9000);
    let n = ids.len() - TAIL;
    assert!(n > 3000);
    e.read(0, &ids[..n]).unwrap();
    println!("{n} rows: {:?}", e.take_times().read);
    let h = held(&e);
    let want = (h, e.score(0, &ids[n..], 8).unwrap());
    let mut all = Vec::new();
    check(&mut e, &ids, "blocks of 1100", 1100, &[], &want, &mut all);
    check(&mut e, &ids, "a window, then blocks of 2048", 2048, &[7], &want, &mut all);
    in_bytes(&mut e, |e| check(e, &ids, "blocks of 2048, experts in 8 bits", 2048, &[7], &want, &mut all));
    same_mean(&all);
}
