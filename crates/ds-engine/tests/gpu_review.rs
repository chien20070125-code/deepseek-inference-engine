//! Review: states the first tests do not reach. GPU test `states` (smallest expert cache, two conversations, truncate
//! then another continuation, a failed window, follower stages); `ref_long` (CPU, writes runs/rev/long.bin) + `gpu_long`
//! (more than 512 compressed rows, every layer on ds-ref's inputs).
//!   cargo test -p ds-engine --release --offline --test gpu_review -- --ignored --nocapture --exact <name>

use ds_engine::{Engine, EngineOpts};
use ds_ref::ops::log_softmax;
use ds_ref::{Model, Options, State};
use std::io::{Read, Write};
use std::sync::Arc;

const LONG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/rev/long.bin");

/// About `n` tokens of varied plain text.
fn text(tok: &ds_tok::Tokenizer, n: usize, salt: usize) -> Vec<u32> {
    let mut s = String::from("<｜begin▁of▁sentence｜><｜User｜>請整理下面的倉庫盤點紀錄。\n");
    let items = ["螺絲", "bearing", "電容", "gasket", "感測器", "cable"];
    for i in 0.. {
        let k = i + salt;
        s += &format!("Shelf {k}: {} x {} (checked by worker {}), 備註：第 {} 批。\n", items[k % 6], 7 * k % 113, k % 9, k * 3 % 41);
        if tok.encode(&s, true).len() >= n {
            break;
        }
    }
    let mut v = tok.encode(&s, true);
    v.truncate(n);
    v
}

/// The logits after `ids` and `steps` greedy tokens more: (tokens, final logits).
fn gen(e: &mut Engine, ids: &[u32], steps: usize, window: usize) -> (Vec<u32>, Vec<f32>) {
    let mut l = e.feed(0, ids, window).unwrap();
    let mut out = Vec::new();
    for _ in 0..steps {
        let t = ds_sample::argmax(&l).unwrap() as u32;
        out.push(t);
        l = e.feed(0, &[t], 1).unwrap();
    }
    (out, l)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn same(what: &str, got: &(Vec<u32>, Vec<f32>), want: &(Vec<u32>, Vec<f32>), bad: &mut Vec<String>) {
    let d = max_diff(&got.1, &want.1);
    println!("{what}: ids equal {}, max logit difference {d:e}", got.0 == want.0);
    if got.0 != want.0 || d != 0.0 {
        bad.push(what.to_string());
    }
}

mod support;
use support::{dir, exact, load, tokenizer};

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn states_cache() {
    let mut a = load(exact());
    let tok = tokenizer(&a.host().set);
    let p = text(&tok, 45, 0);
    let q = text(&tok, 33, 500);
    a.reset();
    let want_p = gen(&mut a, &p, 4, 2);
    a.reset();
    let want_q = gen(&mut a, &q, 4, 2);
    drop(a);
    // almost no expert slots and no host copies: nearly every expert is read from the files and computed on the CPU
    let mut b = load(EngineOpts { expert_bytes: 600_000_000, ram_bytes: 0, read_from: usize::MAX, ..EngineOpts::default() });
    assert!(b.stages()[0].cache_fill().0 < 80);
    let got_p = gen(&mut b, &p, 4, 2);
    b.reset();
    let got_q = gen(&mut b, &q, 4, 2);
    let c = b.take_times().cache;
    println!("few slots: {} picks, {} in VRAM, {} on the CPU, {} from the files", c.lookups, c.hits, c.cpu_experts, c.file_experts);
    assert!(c.hits * 5 < c.lookups && c.file_experts == c.cpu_experts);
    // another order of additions: close, not equal. A KV value that crosses a rounding step moves the logits by about 1, as it does
    // inside ds-ref; a wrong expert moves them by far more.
    for (what, got, want) in [("p", got_p, want_p), ("q", got_q, want_q)] {
        let d = max_diff(&got.1, &want.1);
        println!("few slots, conversation {what}: ids equal {}, max logit difference {d:e}", got.0 == want.0);
        assert!(got.0 == want.0 && d < 4.0, "conversation {what}");
    }
}

/// Truncate then another continuation, a failed window, a second conversation, on an engine with `split`.
fn stages(split: Vec<usize>) {
    let what = format!("split {split:?}");
    let mut e = load(EngineOpts { split, ..exact() });
    let tok = tokenizer(&e.host().set);
    let p = text(&tok, 201, 0); // longer than the 128-token window
    let q = text(&tok, 37, 500);
    let other = text(&tok, 90, 900)[60..].to_vec();
    // cut points the KV rings still hold after 201 + 8 positions: odd (through a compressor group) and even
    let cuts = [199usize, 160, 84];
    let fresh: Vec<_> = cuts
        .iter()
        .map(|&n| {
            e.reset();
            let mut ids = p[..n].to_vec();
            ids.extend_from_slice(&other);
            gen(&mut e, &ids, 6, 2)
        })
        .collect();
    e.reset();
    let want_q = gen(&mut e, &q, 8, 2);
    e.reset();
    let want_p = gen(&mut e, &p, 8, 2);
    println!("{what}: p ids {:?}, q ids {:?}", want_p.0, want_q.0);
    let mut bad = Vec::new();
    e.reset();
    same(&format!("{what}: window 1 against 2, 201 tokens"), &gen(&mut e, &p, 8, 1), &want_p, &mut bad);
    for (k, &n) in cuts.iter().enumerate() {
        e.truncate(0, n).unwrap();
        same(&format!("{what}: truncate to {n}, other continuation"), &gen(&mut e, &other, 6, 2), &fresh[k], &mut bad);
    }
    // a window that fails inside a stage leaves no trace
    e.reset();
    e.feed(0, &q[..20], 2).unwrap();
    e.set_inputs(Some(Arc::new(|_, _, _| Err("injected".into()))));
    assert!(e.feed(0, &other[..2], 2).is_err());
    e.set_inputs(None);
    assert_eq!(e.pos(0), 20);
    same(&format!("{what}: after a failed window"), &gen(&mut e, &q[20..], 8, 2), &want_q, &mut bad);
    assert!(bad.is_empty(), "differs: {bad:?}");
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn states_one() {
    stages(vec![]);
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn states_split() {
    stages(vec![8, 20]);
}

const LONG_TOKENS: usize = 560;

fn put_f32(w: &mut impl Write, v: &[f32]) {
    for x in v {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn put_u32(w: &mut impl Write, v: &[usize]) {
    w.write_all(&(v.len() as u32).to_le_bytes()).unwrap();
    for &x in v {
        w.write_all(&(x as u32).to_le_bytes()).unwrap();
    }
}

fn get_f32(r: &mut impl Read, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn get_u32(r: &mut impl Read) -> Vec<usize> {
    let mut n = [0u8; 4];
    r.read_exact(&mut n).unwrap();
    let mut b = vec![0u8; u32::from_le_bytes(n) as usize * 4];
    r.read_exact(&mut b).unwrap();
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()
}

#[test]
#[ignore = "needs the model files and tens of CPU minutes"]
fn ref_long() {
    ds_ref::mat::set_threads(8);
    let m = Model::load(&ds_engine::shards(&dir()).unwrap(), Options::default(), &mut |_| {}).unwrap();
    let ids = text(&tokenizer(&m.set), LONG_TOKENS, 0);
    let mut st = State::default();
    let mut w = std::io::BufWriter::new(std::fs::File::create(LONG).unwrap());
    let t0 = std::time::Instant::now();
    for (p, &id) in ids.iter().enumerate() {
        let (logits, tr) = m.forward(&mut st, id, true).unwrap();
        put_u32(&mut w, &[id as usize]);
        for l in 0..m.cfg.n_layers {
            put_f32(&mut w, &tr.hidden[l]);
            put_f32(&mut w, &tr.detail[l].pre_in);
            put_u32(&mut w, &tr.route[l].0);
            put_u32(&mut w, &tr.detail[l].comp_rows);
        }
        put_f32(&mut w, &[logits.len() as f32]);
        if p + 8 >= ids.len() {
            put_f32(&mut w, &logits);
        }
        if p % 50 == 0 {
            println!("ref position {p}, {:.0} s", t0.elapsed().as_secs_f64());
        }
    }
}

struct Pos {
    id: u32,
    h: Vec<Vec<f32>>,
    pre: Vec<Vec<f32>>,
    picks: Vec<Vec<usize>>,
    comp: Vec<Vec<usize>>,
    logits: Vec<f32>,
}

#[test]
#[ignore = "needs runs/rev/long.bin (ref_long) and the RTX 5090"]
fn gpu_long() {
    let mut e = load(EngineOpts { read_from: usize::MAX, ..EngineOpts::default() });
    let (d, hc, nl) = (e.host().cfg.dim, e.host().cfg.hc, e.host().cfg.n_layers);
    let mut r = std::io::BufReader::new(std::fs::File::open(LONG).unwrap());
    let mut refs = Vec::with_capacity(LONG_TOKENS);
    for p in 0..LONG_TOKENS {
        let mut x = Pos { id: get_u32(&mut r)[0] as u32, h: vec![], pre: vec![], picks: vec![], comp: vec![], logits: vec![] };
        for _ in 0..nl {
            x.h.push(get_f32(&mut r, hc * d));
            x.pre.push(get_f32(&mut r, hc));
            x.picks.push(get_u32(&mut r));
            x.comp.push(get_u32(&mut r));
        }
        let n = get_f32(&mut r, 1)[0] as usize;
        if p + 8 >= LONG_TOKENS {
            x.logits = get_f32(&mut r, n);
        }
        refs.push(x);
    }
    let ids: Vec<u32> = refs.iter().map(|x| x.id).collect();
    let emb: Vec<Vec<f32>> = ids.iter().map(|&i| e.host().embed(i).unwrap()).collect();
    let refs = Arc::new(refs);
    let r2 = refs.clone();
    e.set_inputs(Some(Arc::new(move |l: usize, p0: usize, t: usize| {
        let (mut h, mut pre) = (Vec::new(), Vec::new());
        for p in p0..p0 + t {
            if l == 0 {
                (0..hc).for_each(|_| h.extend_from_slice(&emb[p]));
            } else {
                h.extend_from_slice(&r2[p].h[l - 1]);
            }
            pre.extend_from_slice(&r2[p].pre[l]);
        }
        Ok((h, pre))
    })));
    e.set_trace(true);
    let (mut worst, mut flips, mut pairs, mut rows_diff, mut selected, mut lists) = (0.0f64, 0usize, 0usize, Vec::new(), 0usize, 0usize);
    let mut last_rows = Vec::new();
    for w in ids.chunks(2) {
        let p0 = e.pos(0);
        let logits = e.feed(0, w, 2).unwrap();
        for t in e.take_trace() {
            for k in 0..w.len() {
                let (p, l) = (t.p0 + k, t.layer);
                pairs += 1;
                let (mut dd, mut rr) = (0.0f64, 0.0f64);
                for (a, b) in t.h[k * hc * d..(k + 1) * hc * d].iter().zip(&refs[p].h[l]) {
                    dd += (*a as f64 - *b as f64).powi(2);
                    rr += (*b as f64).powi(2);
                }
                assert!((dd / rr).is_finite(), "layer {l} position {p}");
                worst = worst.max((dd / rr).sqrt());
                let (mut a, mut b) = (t.picks[k].to_vec(), refs[p].picks[l].clone());
                a.sort();
                b.sort();
                flips += (a != b) as usize;
                let want = &refs[p].comp[l];
                if !want.is_empty() {
                    lists += 1;
                    let chosen = want.iter().enumerate().any(|(i, &x)| i != x);
                    selected += chosen as usize;
                    if *want != t.comp[k] {
                        let common = t.comp[k].iter().filter(|x| want.contains(x)).count();
                        rows_diff.push((l, p, want.len(), t.comp[k].len(), common));
                    }
                    if p + 1 == LONG_TOKENS {
                        last_rows.push((l, want.len(), chosen, *want == t.comp[k]));
                    }
                }
            }
        }
        let p = p0 + w.len() - 1;
        if !refs[p].logits.is_empty() {
            let (g, f) = (log_softmax(&logits), log_softmax(&refs[p].logits));
            let top = ds_sample::argmax(&refs[p].logits).unwrap() as usize;
            println!("position {p}: ds-ref top token {top}: log-prob GPU {:.4} ds-ref {:.4}, GPU top {}", g[top], f[top], ds_sample::argmax(&logits).unwrap());
        }
    }
    println!("{pairs} (layer, position) pairs: worst stream error {worst:.2e}, router picks differ in {flips}");
    println!("compressed-row lists: {lists} compared, {selected} of them a real selection (not 0..n), {} differ", rows_diff.len());
    println!("(layer, position, ds-ref rows, GPU rows, common), first 20: {:?}", &rows_diff[..rows_diff.len().min(20)]);
    println!("last position (layer, rows, selection, equal): {last_rows:?}");
    assert!(selected > 0, "no selection ran");
    assert!(worst < 2e-2 && flips * 200 <= pairs && rows_diff.len() * 100 <= lists);
}
