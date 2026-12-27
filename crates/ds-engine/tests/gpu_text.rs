//! The whole model on the GPU against the CPU reference (ds-ref). Needs the model files (env DSRS_GGUF)
//! and the RTX 5090 with about 23 GB free:
//!   cargo test -p ds-engine --release --offline --test gpu_text -- --ignored --nocapture --test-threads 1

use ds_engine::{Engine, EngineOpts};
use ds_ref::ops::log_softmax;
use ds_ref::{Model, Options, State};
use std::sync::Arc;

mod support;
use support::{dir, exact, load, tokenizer};

/// ds-ref's greedy steps with its two best tokens (format in the file).
const REF: &str = include_str!("data/ref_greedy.txt");

/// Test prompts and the black-hole question.
const CASES: [(&str, &str); 4] = [
    ("en", "Why is the sky blue? Answer in two sentences."),
    ("zh", "請用兩句話解釋為什麼冬天比夏天冷。"),
    ("py", "Write a Python function that checks whether a number is prime."),
    ("black hole", "用一句話說明什麼是黑洞。"),
];

/// ds-ref's greedy tokens of a case with the natural logarithm of their probabilities.
fn reference(case: &str) -> (Vec<u32>, Vec<f64>) {
    REF.lines()
        .filter(|l| !l.starts_with('#') && l.split(" | ").next() == Some(case))
        .map(|l| {
            let f: Vec<&str> = l.split(" | ").collect();
            (f[2].parse::<u32>().unwrap(), f[4].parse::<f64>().unwrap().max(0.00005).ln())
        })
        .unzip()
}

fn chat(tok: &ds_tok::Tokenizer, prompt: &str) -> Vec<u32> {
    tok.encode(&format!("<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"), true)
}

/// Greedy generation of up to `max` tokens (stops after end-of-text, id 1).
fn greedy(e: &mut Engine, prompt: &[u32], max: usize, window: usize) -> Vec<u32> {
    let mut logits = e.feed(0, prompt, window).unwrap();
    let mut out = Vec::new();
    loop {
        let next = ds_sample::argmax(&logits).unwrap() as u32;
        out.push(next);
        if next == 1 || out.len() == max {
            return out;
        }
        logits = e.feed(0, &[next], 1).unwrap();
    }
}

/// The engine's greedy ids for every prompt. How probable it finds ds-ref's text must be what ds-ref says, on average: the texts
/// themselves part where two tokens are close, because the rounding of a sum moves the margin between ds-ref's own two best tokens by
/// 0.45 to 0.56 nats (rms) per step. The arithmetic is checked layer by layer below.
fn check(e: &mut Engine, tok: &ds_tok::Tokenizer, what: &str) -> Vec<Vec<u32>> {
    let (mut all, mut diffs) = (Vec::new(), Vec::new());
    for (case, prompt) in CASES {
        let (ids, lp) = reference(case);
        let p = chat(tok, prompt);
        e.reset();
        let got = e.score(0, &[&p[..], &ids[..]].concat(), 8).unwrap();
        diffs.extend(got[p.len() - 1..].iter().zip(&lp).map(|(g, r)| *g as f64 - r));
        e.reset();
        // the last reference token of the black-hole answer is end-of-text; the other runs were cut at 24 tokens
        let own = greedy(e, &p, if ids[ids.len() - 1] == 1 { 64 } else { ids.len() }, 2);
        let same = own.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        println!("{what}, {case}: {same} of {} tokens as ds-ref, {:?}", ids.len(), tok.decode_lossy(&own).unwrap());
        all.push(own);
    }
    let n = diffs.len() as f64;
    let (mean, rms) = (diffs.iter().sum::<f64>() / n, (diffs.iter().map(|d| d * d).sum::<f64>() / n).sqrt());
    println!("{what}: log-probability of ds-ref's {n} tokens, GPU - ds-ref: mean {mean:.4}, rms {rms:.4} nats");
    assert!(mean.abs() < 0.05 && rms < 0.3);
    all
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn greedy_text_one_stage_and_split() {
    let mut e = load(exact());
    let tok = tokenizer(&e.host().set);
    let ids = check(&mut e, &tok, "one stage");

    // the prompt one position per pass gives the same tokens as two
    let p = chat(&tok, CASES[1].1);
    e.reset();
    let one = greedy(&mut e, &p, ids[1].len(), 1);
    assert_eq!(one, ids[1], "window 1 against 2");

    // cut the conversation inside an R = 2 group (position 18 is its first half, 19 the second) and go on: the same tokens
    e.reset();
    let first = greedy(&mut e, &p, 16, 2);
    let k = 4;
    let keep = p.len() + k; // first[..k] are fed, first[k] is the next token
    assert_eq!(keep % 2, 1, "the cut must split a compressor group");
    e.truncate(0, keep).unwrap();
    assert_eq!(e.pos(0), keep);
    let mut again = first[..=k].to_vec();
    while again.len() < first.len() {
        let l = e.feed(0, &[again[again.len() - 1]], 1).unwrap();
        again.push(ds_sample::argmax(&l).unwrap() as u32);
    }
    assert_eq!(again, first, "after truncate");
    let c = e.take_times().cache;
    println!("expert cache: {} lookups, {:.2} % hits", c.lookups, 100.0 * c.hits as f64 / c.lookups as f64);
    drop(e);

    // two stages in one process, cut at layer 20: the boundary carries position, token ids, streams and pre vectors only
    let mut e = load(EngineOpts { split: vec![20], ..exact() });
    assert_eq!(e.stages().len(), 2);
    assert_eq!(check(&mut e, &tok, "split at 20"), ids, "two stages give the ids of one");
}

/// The two most probable tokens.
fn top2(logits: &[f32]) -> [usize; 2] {
    let mut i: Vec<usize> = (0..logits.len()).collect();
    i.select_nth_unstable_by(1, |&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    [i[0], i[1]]
}

/// Every layer on ds-ref's own inputs (computed here on the CPU, about 3 s per position): same router picks, same compressed
/// rows, streams within `limit` relative L2, and the same final log-probabilities. This checks the whole path (Engram, both rows
/// of a window, compressor, indexer, experts, head) without the drift of a free run, where one rounding flip early on moves
/// everything after it.
fn layerwise(ix_topk: Option<usize>, ids: &[u32]) {
    const LIMIT: f64 = 1e-2; // one flipped rounding of a KV or compressed row gave up to 9.5e-3 on longer runs
    let paths = ds_engine::shards(&dir()).unwrap();
    let opts = Options { ix_topk, ..Default::default() };
    ds_ref::mat::set_threads(8);
    let m = Model::load(&paths, opts, &mut |_| {}).unwrap();
    let mut st = State::default();
    let mut refs = Vec::new(); // per position: (logits, streams after every layer, pre vector entering every layer, picks, compressed rows)
    for &id in ids {
        let (logits, tr) = m.forward(&mut st, id, true).unwrap();
        let pre: Vec<Vec<f32>> = tr.detail.iter().map(|d| d.pre_in.clone()).collect();
        let comp: Vec<Vec<usize>> = tr.detail.iter().map(|d| d.comp_rows.clone()).collect();
        let picks: Vec<Vec<usize>> = tr.route.iter().map(|r| r.0.to_vec()).collect();
        refs.push((logits, tr.hidden, pre, picks, comp));
    }
    let scored = refs.iter().any(|r| r.4.iter().any(|v| v.iter().enumerate().any(|(i, &x)| i != x)));
    drop(m);
    let mut e = load(EngineOpts { ix_topk, per_layer: true, read_from: usize::MAX, ..EngineOpts::default() });
    let emb: Vec<Vec<f32>> = ids.iter().map(|&i| e.host().embed(i).unwrap()).collect();
    let (d, hc) = (e.host().cfg.dim, e.host().cfg.hc);
    let refs = Arc::new(refs);
    let r2 = refs.clone();
    e.set_inputs(Some(Arc::new(move |l: usize, p0: usize, t: usize| {
        let (mut h, mut pre) = (Vec::new(), Vec::new());
        for p in p0..p0 + t {
            if l == 0 {
                (0..hc).for_each(|_| h.extend_from_slice(&emb[p]));
            } else {
                h.extend_from_slice(&r2[p].1[l - 1]);
            }
            pre.extend_from_slice(&r2[p].2[l]);
        }
        Ok((h, pre))
    })));
    e.set_trace(true);
    let (mut worst, mut flips, mut pairs) = ((0.0f64, 0, 0), Vec::new(), 0);
    let (mut far, mut off) = (Vec::new(), Vec::new()); // (layer, position, stream error) and log-probabilities outside the limits
    for w in ids.chunks(2) {
        let p0 = e.pos(0);
        let logits = e.feed(0, w, 2).unwrap();
        for t in e.take_trace() {
            for r in 0..w.len() {
                let (p, l) = (t.p0 + r, t.layer);
                pairs += 1;
                let (mut dd, mut rr) = (0.0f64, 0.0f64);
                for (a, b) in t.h[r * hc * d..(r + 1) * hc * d].iter().zip(&refs[p].1[l]) {
                    dd += (*a as f64 - *b as f64).powi(2);
                    rr += (*b as f64).powi(2);
                }
                let err = (dd / rr).sqrt();
                assert!(err.is_finite(), "layer {l} position {p}");
                if err > worst.0 {
                    worst = (err, l, p);
                }
                if err >= LIMIT {
                    far.push((l, p, err as f32));
                }
                assert_eq!(t.comp[r], refs[p].4[l], "layer {l} position {p}: compressed rows");
                let (mut a, mut b) = (t.picks[r].to_vec(), refs[p].3[l].clone());
                a.sort();
                b.sort();
                if a != b {
                    flips.push((l, p));
                }
            }
        }
        let p = p0 + w.len() - 1;
        let (g, r) = (log_softmax(&logits), log_softmax(&refs[p].0));
        println!("position {p}: best two tokens {:?}", top2(&refs[p].0).map(|i| (i, r[i], g[i])));
        for i in top2(&refs[p].0) {
            if (g[i] - r[i]).abs() >= 0.01 {
                off.push((p, i, g[i], r[i]));
            }
        }
    }
    println!("ix_topk {ix_topk:?}: {pairs} (layer, position) pairs, worst stream error {:.2e} (layer {}, position {}), router picks differ at {flips:?}, scored rows chosen: {scored}", worst.0, worst.1, worst.2);
    assert!(far.is_empty(), "{} of {pairs} pairs (layer, position, error) over the limit: {:.4?}", far.len(), &far[..far.len().min(12)]);
    assert!(off.is_empty(), "log-probabilities (position, token, GPU, reference): {off:?}");
    assert!(flips.len() * 200 <= pairs, "more than 0.5 % of the router picks differ: {flips:?}");
    if ix_topk.is_some() {
        assert!(scored, "the indexer never had to choose: the test does not reach its scoring path");
    }
}

#[test]
#[ignore = "needs the model files, the RTX 5090 and about 1 minute of CPU"]
fn every_layer_matches_the_reference() {
    let set = ds_gguf::GgufSet::open_paths(&ds_engine::shards(&dir()).unwrap()).unwrap();
    let tok = tokenizer(&set);
    let ids = chat(&tok, CASES[3].1);
    layerwise(None, &ids[..10]);
    layerwise(Some(2), &ids[..10]);
}

/// The same text over and over with every expert on the CPU, so that nothing depends on the expert cache: the same bits each time.
/// First with a graph per layer, where a difference names its layer, then with one graph for all layers as in normal use.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn windows_repeat_bit_for_bit() {
    let rounds: usize = std::env::var("DSRS_ROUNDS").map_or(40, |v| v.parse().unwrap());
    let mut bad = Vec::new();
    for per_layer in [true, false] {
        let mut e = load(EngineOpts { per_layer, read_from: usize::MAX, ..exact() });
        let ids = chat(&tokenizer(&e.host().set), CASES[3].1);
        e.set_trace(per_layer);
        let mut first = None;
        let (mut n, t0) = (0, std::time::Instant::now());
        for round in 0..rounds {
            e.reset();
            let logits: Vec<Vec<f32>> = ids.chunks(2).map(|w| e.feed(0, w, 2).unwrap()).collect();
            let trace = if per_layer { e.take_trace() } else { Vec::new() };
            n += logits.len();
            let Some((l0, t0)) = &first else {
                first = Some((logits, trace));
                continue;
            };
            let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).enumerate().filter(|(_, (x, y))| x.to_bits() != y.to_bits()).map(|(i, _)| i).collect::<Vec<_>>();
            if let Some((a, d)) = trace.iter().zip(t0).map(|(a, b)| (a, bits(&a.h, &b.h))).find(|(_, d)| !d.is_empty()) {
                bad.push(format!("round {round}, window at {}, layer {}: {} stream values differ, the first is {}", a.p0, a.layer, d.len(), d[0]));
            } else if let Some((w, d)) = logits.iter().zip(l0).map(|(a, b)| bits(a, b)).enumerate().find(|(_, d)| !d.is_empty()) {
                bad.push(format!("round {round}, graph per layer: {per_layer}, window {w}: {} logits differ", d.len()));
            }
        }
        println!("graph per layer: {per_layer}: {n} windows in {:.1} s, {} rounds differ so far", t0.elapsed().as_secs_f64(), bad.len());
    }
    assert!(bad.is_empty(), "{:#?}", &bad[..bad.len().min(30)]);
}

/// With DSRS_LATE the bookkeeping of a window is done while the next one runs, so experts come into VRAM and lose their host copies beside a graph. A text in windows
/// right behind each other must be as likely as without it, up to what CPU and GPU round differently: an expert that changes under a graph would show at once.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn a_text_is_as_likely_with_the_bookkeeping_beside_the_windows() {
    let doc = include_str!("../../ds-ref/src/model.rs");
    let score = |late: bool| {
        if late { std::env::set_var("DSRS_LATE", "1") } else { std::env::remove_var("DSRS_LATE") }
        // slots for a few experts, and host memory that does not hold the others, as on the worker: copies go on both ways all the time
        let mut e = load(EngineOpts { expert_bytes: 8_000_000_000, ..exact() });
        let ids = support::tokens(&e, &doc.chars().skip(1000).take(9_000).collect::<String>());
        let t0 = std::time::Instant::now();
        let lp = e.score(0, &ids, 2).unwrap();
        let (s, c) = (t0.elapsed().as_secs_f64(), e.take_times().cache);
        let hits = 100.0 * c.hits as f64 / c.lookups as f64;
        println!("late {late}: {} tokens in {s:.1} s, {hits:.2} % of the picks in VRAM, {} copies in, {} back", ids.len(), c.copies, c.saves);
        lp
    };
    let (a, b) = (score(false), score(true));
    let d: Vec<f64> = a.iter().zip(&b).map(|(a, b)| (b - a) as f64).collect();
    let (n, mean) = (d.len() as f64, d.iter().sum::<f64>() / d.len() as f64);
    let rms = (d.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    let far = d.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
    println!("log-probability of {n} tokens, with it - without: mean {mean:.4} +- {:.4}, rms {rms:.4} nats, the largest {:.2} at token {}", rms / n.sqrt(), far.1, far.0 + 1);
    assert!(mean.abs() < 4.0 * rms / n.sqrt() && rms < 0.35);
}

/// The same with a small expert cache, so that some experts are in VRAM, some are not and copies go on all the time. Every layer gets
/// the same inputs each time; where an expert is computed then moves only the last bits of what the layer gives. With DSRS_LOADS the
/// engine is loaded so many times, for DSRS_ROUNDS rounds each: what goes wrong only at the start shows up here.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn layers_repeat_with_a_small_cache() {
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (rounds, loads) = (env("DSRS_ROUNDS", 60), env("DSRS_LOADS", 1));
    let mut base: Option<(Vec<Vec<f32>>, Arc<Vec<ds_engine::stage::LayerTrace>>)> = None;
    let (mut bad, mut worst) = (Vec::new(), (0f64, 0, 0));
    for n in 0..loads {
        let mut e = load(EngineOpts { per_layer: true, expert_bytes: 4_000_000_000, ..exact() });
        let ids = chat(&tokenizer(&e.host().set), CASES[3].1);
        let (d, hc) = (e.host().cfg.dim, e.host().cfg.hc);
        let emb: Vec<Vec<f32>> = ids.iter().map(|&i| e.host().embed(i).unwrap()).collect();
        e.set_trace(true);
        let feed = |e: &mut Engine| {
            e.reset();
            let logits: Vec<Vec<f32>> = ids.chunks(2).map(|w| log_softmax(&e.feed(0, w, 2).unwrap())).collect();
            (logits, e.take_trace())
        };
        if base.is_none() {
            let (l0, t0) = feed(&mut e);
            println!("window 0: log-probs of its two best tokens {:?}", top2(&l0[0]).map(|i| (i, l0[0][i])));
            base = Some((l0, Arc::new(t0)));
        }
        let (l0, base) = base.as_ref().unwrap();
        let b = base.clone();
        e.set_inputs(Some(Arc::new(move |l: usize, p0: usize, t: usize| {
            if l == 0 {
                return Ok((emb[p0..p0 + t].iter().flat_map(|v| v.repeat(hc)).collect(), [1.0, 0.0, 0.0, 0.0].repeat(t)));
            }
            let r = b.iter().find(|r| (r.layer, r.p0) == (l - 1, p0)).ok_or("no such window")?;
            Ok((r.h.clone(), r.pre.clone()))
        })));
        for round in 1..=rounds {
            let at = format!("load {n}, round {round}");
            let (logits, trace) = feed(&mut e);
            for (a, b) in trace.iter().zip(&**base) {
                for (r, (x, y)) in a.h.chunks(hc * d).zip(b.h.chunks(hc * d)).enumerate() {
                    let (dd, rr) = x.iter().zip(y).fold((0f64, 0f64), |s, (x, y)| (s.0 + ((x - y) as f64).powi(2), s.1 + (*y as f64).powi(2)));
                    let err = (dd / rr).sqrt();
                    if err > worst.0 {
                        worst = (err, a.layer, a.p0 + r);
                    }
                    // (the CPUs take a row in 16 bits, which alone is worth up to 1.0e-4 of an expert's output)
                    if !(err < 3e-4) || a.picks[r] != b.picks[r] {
                        let far = x.iter().zip(y).enumerate().filter(|(_, (x, y))| (*x - *y).abs() > 1e-3 * y.abs().max(1e-3)).map(|(i, _)| i).collect::<Vec<_>>();
                        bad.push(format!("{at}, layer {}, position {}: error {err:.2e}, picks {:?} for {:?}, {} values off, {:?} to {:?}", a.layer, a.p0 + r, a.picks[r], b.picks[r], far.len(), far.first(), far.last()));
                    }
                }
            }
            for (w, (a, b)) in logits.iter().zip(l0).enumerate() {
                let i = ds_sample::argmax(b).unwrap();
                if (a[i] - b[i]).abs() > 1e-3 {
                    bad.push(format!("{at}, window {w}: log-prob of token {i}: {} for {}", a[i], b[i]));
                }
            }
        }
        let c = e.take_times().cache;
        println!("load {n}: {rounds} rounds, worst error so far {:.2e} (layer {}, position {}), {} wrong; expert cache: {} lookups, {:.1} % hits", worst.0, worst.1, worst.2, bad.len(), c.lookups, 100.0 * c.hits as f64 / c.lookups as f64);
        bad.iter().take(30).for_each(|b| println!("  {b}"));
    }
    assert!(bad.is_empty(), "{} wrong", bad.len());
}
