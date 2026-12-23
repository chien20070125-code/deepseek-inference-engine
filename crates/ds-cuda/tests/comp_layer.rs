//! whole trunk layers with the compressor and the indexer on the GPU, on the real weights, against the CPU reference (ds-ref).
//! Chain mode: from position 0 on, window rows, compressor inputs, compressed rows, index keys, candidate blocks and the choice of
//! rows are the ones the GPU made itself; layers that read another layer's rows run that source layer first in every call.
//!
//! Needs the model (env DSRS_GGUF) and two dumps, made with (about 8 and 40 minutes on 12 CPU threads, 1.1 and 0.8 GB):
//!   dsrs layer-dump --gguf <model> --out runs/comp/short --layers 2,3,8,14,20,24,36,39 \
//!        --prompt-file crates/ds-cuda/tests/data/prompt_short.txt --ix-topk 24 --cand-blocks 6
//!   dsrs layer-dump --gguf <model> --out runs/comp/long --layers 2,3,8,14,20,24,36,39 \
//!        --prompt-file crates/ds-cuda/tests/data/prompt_long.txt --max-pos 1152 --detail-last 24
//! (env DSRS_COMP_SHORT / DSRS_COMP_LONG for other folders). The short one uses a small top-k and few candidate blocks so that
//! every path runs; the long one uses the model's own top-k 512. A missing dump fails the test. Run with
//!   gpulock.sh cargo test --release -p ds-cuda --test comp_layer -- --ignored --test-threads 1 [short|long|repeat]

#[path = "layer_support/mod.rs"]
mod layer_support;

use ds_quant::QuantFormat;
use ds_ref::{mat, ops};
use layer_support::{comp, Setup};
use std::path::PathBuf;
use std::sync::Arc;

/// The layer criterion (tests/layer.rs): relative L2 error of the streams leaving the layer, at every position.
const TOL_H: f64 = 1e-3;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Dump {
    Short,
    Long,
}
use Dump::{Long, Short};

/// Why a position misses the layer criterion although compressor and indexer agree with the reference.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Cause {
    /// a value of a window KV row in view landed on the other side of an FP8 rounding border (layer part)
    Fp8Step,
    /// two router scores a few f32 steps apart changed places
    RouterTie,
}
use Cause::{Fp8Step, RouterTie};

/// Known misses of these two prompts, one by one (each cause was checked). This is not a tolerance: any
/// other position over the line fails the test, and a listed one must show its cause. The rule for FP8 steps is a later task.
const KNOWN: &[(Dump, usize, usize, Cause)] = &[
    (Short, 3, 38, RouterTie),
    (Short, 14, 137, RouterTie),
    (Short, 24, 131, Fp8Step),
    (Short, 24, 132, Fp8Step),
    (Short, 24, 152, Fp8Step),
    (Short, 36, 86, Fp8Step),
    (Short, 36, 162, RouterTie),
];

/// Stored index keys that landed one FP4 step away from the reference, because their input x_attn differs in its last bits (the P4
/// kernel k_premix_norm sums in f32, ds-ref in f64): (dump, KV source, compressed row). For the simple kernels. The test checks that the reference's own
/// value lies on the rounding border; exact_inputs_* shows that the step disappears with the reference's x_attn. Such a key stays
/// in the store, so it can change later choices; those positions are only accepted when they swap exactly this row.
const KNOWN_KEY_STEPS: &[(Dump, usize, usize)] = &[(Long, 8, 292)];

fn gguf() -> PathBuf {
    std::env::var_os("DSRS_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder"))
}

fn dir(d: Dump) -> PathBuf {
    let (var, sub) = if d == Short { ("DSRS_COMP_SHORT", "short") } else { ("DSRS_COMP_LONG", "long") };
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/comp").join(sub))
}

/// With the simple kernels, whose known misses are listed above, and with the fast ones, which may miss elsewhere for the same reasons.
fn check(d: Dump, layer: usize, t: usize) {
    check_with(d, layer, t, false);
    check_with(d, layer, t, true);
}

fn check_with(d: Dump, layer: usize, t: usize, fast: bool) {
    let rep = layer_support::run_check(&gguf(), &dir(d), layer, t, fast).unwrap_or_else(|e| panic!("layer {layer} T {t}: {e}"));
    println!("{d:?} dump, layer {layer}, T = {t}, fast {fast}, {} positions with all steps\n{}", rep.positions, rep.text());
    let c = rep.comp.as_ref().expect("the layer ran without its compressor / indexer (dump of a source layer missing?)");

    // the paths really ran
    let source = c.step("latent").is_some();
    let index = c.step("score").is_some();
    assert_eq!(source, [2, 8, 14, 20].contains(&layer), "compressor");
    assert_eq!(index, layer != 3 && layer != 39, "indexer");
    assert!(rep.positions >= if d == Short { 226 } else { 24 } && c.lists >= if d == Short { 226 } else { 1152 }, "too few positions");
    assert!(c.scored >= 100, "the choice by score ran at {} positions only", c.scored);
    assert!(t == 1 || c.same_call >= 100, "no second row that needs a compressed row of its own call");
    assert!(d == Long || layer < 20 || !index || c.masks >= 170, "candidate blocks checked at {} positions only", c.masks);

    // this task's part: the choice (near-ties apart), the candidate blocks, every compressed row and key the GPU kept
    assert!(c.mask_diffs.is_empty(), "candidate blocks differ at {:?}", c.mask_diffs);
    let kept: Vec<_> = c.history.iter().filter(|h| h.0 != "window").collect();
    assert!(!kept.is_empty() && kept.iter().all(|h| h.2 > 0), "no compressed rows / index keys compared: {kept:?}");
    let src = *[2, 8, 14, 20].iter().filter(|&&s| s <= layer).max().unwrap();
    // the fast kernels have other last bits in x_attn, so another value may take the step: it must lie on a border as well
    let step = |row: usize| if fast { c.steps_off.iter().any(|o| o.0 == "keys" && o.1 == row) } else { KNOWN_KEY_STEPS.contains(&(d, src, row)) };
    assert!(c.steps_off.len() <= 2, "stored values differ: {:?}", c.steps_off);
    for o in &c.steps_off {
        assert!(fast || (o.0 == "keys" && step(o.1)), "a stored value differs: {o:?}");
        let (b, typical) = border_distance(d, o.0 == "keys", src, o.1, o.2);
        println!("{} row {}, element {}: the reference's value before rounding is {b:.1e} (relative) from an FP4 rounding border; median of the row {typical:.1e}", o.0, o.1, o.2);
        assert!(b <= 1e-6, "not a rounding border ({b:.1e}): {o:?}");
    }
    for w in c.wrong_choices() {
        // two rows change places because one's key took a step; or (fast kernels) a value of this position's query did, which moves every
        // score a little: then the rows must be the best by the GPU's own scores
        let mut query: Vec<_> = c.query_off.iter().filter(|q| q.0 == w.pos).collect();
        query.sort_by_key(|q| q.1);
        query.dedup_by_key(|q| q.1); // windows overlap: the position was compared more than once
        for &&(p, e, r, g) in &query {
            let (b, typical) = query_border_distance(d, c.ix_source, p, e);
            println!("query of position {p}, element {e} ({r:e}, GPU {g:e}): the reference's value before rounding is {b:.1e} (relative) from an FP4 rounding border; median of the query {typical:.1e}");
            assert!(b <= 1e-6, "not a rounding border ({b:.1e}): {q:?}", q = (p, e, r, g));
        }
        let by_key = w.rows.len() == 2 && w.rows.iter().filter(|r| step(r.0)).count() == 1;
        let by_query = fast && query.len() == 1 && w.best_of_own && w.rows.len() <= 8;
        assert!(w.one_for_one && (by_key || by_query), "chosen compressed rows differ: {w:?}");
    }
    // one FP4 step in the 4,096 values of a query moves it by up to 4.4e-3 and the scores by up to 1.2e-3; the fast kernels
    // have a position where a large value takes the step (1.1e-2), so there the number of steps is limited as well
    for (name, tol) in [("ckr", 1e-6), ("cgr", 1e-6), ("latent", 1e-6), ("ix_weights", 1e-6), ("ix_query", if fast { 2e-2 } else { 1e-2 }), ("score", 5e-3), ("score, q off", if fast { 2e-2 } else { 5e-3 })] {
        if let Some(s) = c.step(name) {
            assert!(s.max_rel() <= tol, "{name}: max rel L2 {:.3e} > {tol:e}", s.max_rel());
            assert!(name != "ix_query" || s.differ <= 8, "{} values of the queries took another step", s.differ);
        }
    }

    // the whole layer: the layer criterion at every position that is not a known miss
    let known = |p: usize| {
        let why = |o: &layer_support::comp::OverLimit| if o.same_picks { Fp8Step } else { RouterTie };
        match fast {
            true => c.over.iter().find(|o| o.pos == p).map(why).or(Some(RouterTie)),
            false => KNOWN.iter().find(|k| k.0 == d && k.1 == layer && k.2 == p).map(|k| k.3),
        }
    };
    for o in &c.over {
        match known(o.pos) {
            None => panic!("h_out {:.3e} > {TOL_H:e} at position {}: {o:?}", o.h_out, o.pos),
            Some(Fp8Step) => assert!(o.kv_values + o.window_rows > 0 && o.same_picks, "listed as an FP8 step, but no window row differs: {o:?}"),
            Some(RouterTie) => assert!(!o.same_picks, "listed as a router tie, but the picks agree: {o:?}"),
        }
    }
    for k in &rep.pick_diffs {
        assert_eq!(known(k.pos), Some(RouterTie), "router picks differ at position {}: {k:?}", k.pos);
        // a tie: either only the order of the six changed, or the swapped experts' reference scores are within 2e-6 of each other
        let s: Vec<f32> = k.detail.iter().map(|x| x.1).collect();
        let (lo, hi) = s.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &v| (a.0.min(v), a.1.max(v)));
        assert!(s.is_empty() || (hi - lo) / hi <= 2e-6, "not a tie: {k:?}");
    }
    let worst = rep.step("h_out").unwrap().rel.iter().cloned().fold(0.0f64, f64::max);
    println!("h_out max rel L2 {worst:.3e}; known misses at positions {:?}", c.over.iter().map(|o| o.pos).collect::<Vec<_>>());
}

macro_rules! layers {
    ($($name:ident: $dump:ident, $layer:expr, $t:expr;)*) => {$(
        #[test]
        #[ignore = "needs the model and the dumps named at the top of tests/comp_layer.rs; run with -- --ignored"]
        fn $name() {
            check($dump, $layer, $t);
        }
    )*};
}

layers! {
    // KV source + index source, ratio 2
    short_layer2_t1: Short, 2, 1;
    short_layer2_t2: Short, 2, 2;
    short_layer8_t1: Short, 8, 1;
    short_layer8_t2: Short, 8, 2;
    short_layer14_t1: Short, 14, 1;
    short_layer14_t2: Short, 14, 2;
    // KV source + index source, ratio 1, makes the candidate blocks
    short_layer20_t1: Short, 20, 1;
    short_layer20_t2: Short, 20, 2;
    // index source only: layer 20's keys, inside layer 20's candidate blocks
    short_layer24_t1: Short, 24, 1;
    short_layer24_t2: Short, 24, 2;
    short_layer36_t1: Short, 36, 1;
    short_layer36_t2: Short, 36, 2;
    // readers: 3 uses the rows and the choice of 2; 39 the rows of 20 and the choice of 36
    short_layer3_t1: Short, 3, 1;
    short_layer3_t2: Short, 3, 2;
    short_layer39_t1: Short, 39, 1;
    short_layer39_t2: Short, 39, 2;
    // the same with the model's own top-k 512
    long_layer2_t1: Long, 2, 1;
    long_layer2_t2: Long, 2, 2;
    long_layer3_t1: Long, 3, 1;
    long_layer3_t2: Long, 3, 2;
    long_layer8_t1: Long, 8, 1;
    long_layer8_t2: Long, 8, 2;
    long_layer14_t1: Long, 14, 1;
    long_layer14_t2: Long, 14, 2;
    long_layer20_t1: Long, 20, 1;
    long_layer20_t2: Long, 20, 2;
    long_layer24_t1: Long, 24, 1;
    long_layer24_t2: Long, 24, 2;
    long_layer36_t1: Long, 36, 1;
    long_layer36_t2: Long, 36, 2;
    long_layer39_t1: Long, 39, 1;
    long_layer2_t8: Long, 2, 8;
    long_layer20_t8: Long, 20, 8;
    long_layer39_t8: Long, 39, 8;
    long_layer39_t2: Long, 39, 2;
}

/// The rule that excuses a swap at the k-th place (no GPU, no model).
#[test]
fn near_tie_rule() {
    let score = [5.0f32, 1.0, 3.0, 1.000_005, 4.0, 0.5, f32::NAN]; // the best 4: rows 0, 2, 3, 4; row 1 is 5e-6 below row 3
    let (want, kth) = ([0, 2, 3, 4], score[3]);
    assert!(comp::is_near_tie(&want, &[0, 1, 2, 4], &score, kth), "a swap of two rows 5e-6 apart");
    for (bad, why) in [
        (&[0, 2, 4][..], "one row short: the lost row is the k-th itself"),
        (&[0, 1, 2, 3, 4], "one row too many"),
        (&[0, 2, 4, 5], "a row far below the k-th"),
        (&[1, 2, 3, 4], "a row far above the k-th is lost"),
        (&[0, 2, 4, 4], "a row twice"),
        (&[0, 2, 4, 1], "not in row order"),
        (&[0, 3, 2, 4], "the same rows in another order"),
        (&[0, 2, 4, 6], "a row without a score"),
        (&[0, 2, 4, 9], "a row that does not exist"),
        (&[-1, 0, 2, 4], "a list nobody wrote"),
        (&[], "no list"),
    ] {
        assert!(!comp::is_near_tie(&want, bad, &score, kth), "{why}");
    }
    assert!(!comp::is_near_tie(&[0, 1, 2], &[0, 1, 3], &[], 0.0), "no scores were needed: every difference counts");
}

fn ref_mat(s: &Setup, l: usize, name: &str) -> mat::Mat {
    let t = s.set.require_tensor(&format!("blk.{l}.{name}")).unwrap();
    mat::Mat { fmt: QuantFormat::from_ggml_type(t.ty.id()).unwrap(), k: t.dims[0] as usize, rows: t.n_rows() as usize, data: Arc::new(s.set.read_tensor(t).unwrap()), off: 0 }
}

/// How far a value of the reference's index key (`key`) or compressed row is from the nearest FP4 (E2M1) rounding border before it is
/// rounded (relative), and the median of that distance over the row. The values are the reference's own: rounded, they give what it stored.
fn border_distance(d: Dump, key: bool, src: usize, row: usize, elem: usize) -> (f64, f64) {
    let s = layer_support::setup(&gguf(), &dir(d), src).unwrap();
    let mut k = s.dump.all("lat").unwrap()[row * 512..(row + 1) * 512].to_vec();
    if key {
        k = ops::rms(&mat::matvec(&ref_mat(&s, src, "indexer.attn_k.weight"), &k), &ref_mat(&s, src, "indexer.k_norm.weight").to_f32(), s.cfg.eps);
    }
    ops::rope_tail(&mut k, &s.cfg.freqs, row * s.dump.ratio, false);
    let (n, mut rounded) = (k.len(), k.clone());
    (if key { ops::fp4_round_pow2 } else { ops::fp4_round_e4m3 })(&mut rounded);
    assert_eq!(rounded, s.dump.all(if key { "ik" } else { "comp" }).unwrap()[row * n..(row + 1) * n], "the recomputed row is not the reference's");
    from_border(&k, key, elem)
}

/// Of element `elem` of `k` before the FP4 rounding, and the median over `k`. `pow2`: blocks of 32 with a power-of-two scale.
fn from_border(k: &[f32], pow2: bool, elem: usize) -> (f64, f64) {
    let dist = |e: usize| {
        let per = if pow2 { 32 } else { 16 };
        let m = k[e / per * per..e / per * per + per].iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if pow2 { ops::pow2_ceil(m.max(6.0 * f32::MIN_POSITIVE) / 6.0) } else { ops::e4m3_round(m.max(6.0 * 2f32.powi(-9)) / 6.0) };
        let v = (k[e] / scale).abs() as f64;
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].iter().map(|b| (v - b).abs() / b).fold(f64::INFINITY, f64::min)
    };
    let mut all: Vec<f64> = (0..k.len()).map(dist).collect();
    all.sort_by(f64::total_cmp);
    (dist(elem), all[k.len() / 2])
}

/// The same for a value of the reference's index query of layer `l` at position `p`.
fn query_border_distance(d: Dump, l: usize, p: usize, elem: usize) -> (f64, f64) {
    let s = layer_support::setup(&gguf(), &dir(d), l).unwrap();
    let mut q = mat::matvec(&ref_mat(&s, l, "indexer.attn_q_b.weight"), &attention_inputs(&s, p).1);
    for head in q.chunks_mut(128) {
        ops::rope_tail(head, &s.cfg.freqs, p, false);
    }
    let (n, mut rounded) = (q.len(), q.clone());
    ops::fp4_round_pow2(&mut rounded);
    let k = (0..p).filter(|q| s.dump.meta.contains_key(&format!("score_n.{q}"))).count(); // record number
    assert_eq!(rounded, s.dump.all("iq").unwrap()[k * n..(k + 1) * n], "the recomputed query is not the reference's");
    from_border(&q, true, elem)
}

/// The reference's x_attn and qr of position `p`, computed with ds-ref's functions from the dumped streams.
fn attention_inputs(h: &Setup, p: usize) -> (Vec<f32>, Vec<f32>) {
    let l = h.dump.layer;
    // the streams the attention half sees: after the Engram step where the layer has one
    let hs = h.dump.rec(if h.dump.engram { "engram_in" } else { "h_in" }, p, 4 * 5120).unwrap();
    let x = ops::rms(&ops::hc_pre(&hs, &h.dump.rec("pre_in", p, 4).unwrap(), 5120), &ref_mat(h, l, "attn_norm.weight").to_f32(), h.cfg.eps);
    let q = ops::rms(&mat::matvec(&ref_mat(h, l, "attn_q_a.weight"), &x), &ref_mat(h, l, "attn_q_a_norm.weight").to_f32(), h.cfg.eps);
    (x, q)
}

/// The new steps alone, with the reference's own inputs: x_attn and qr of every position, computed with ds-ref's functions from the
/// dumped streams. No input difference is left, so nothing may differ: products, stored rows and keys, queries, weights, choice.
fn exact(d: Dump, layer: usize, t: usize) {
    mat::set_threads(8);
    let s = layer_support::setup(&gguf(), &dir(d), layer).unwrap();
    let np = s.dump.positions;
    let c = s.comp.as_ref().expect("no compressor / indexer attached");
    let inputs: Vec<Vec<(Vec<f32>, Vec<f32>)>> = c
        .helpers()
        .iter()
        .chain([&s])
        .map(|h| {
            let l = h.dump.layer;
            let (an, qa, qn) = (ref_mat(h, l, "attn_norm.weight").to_f32(), ref_mat(h, l, "attn_q_a.weight"), ref_mat(h, l, "attn_q_a_norm.weight").to_f32());
            (0..np)
                .map(|p| {
                    // the streams the attention half sees: after the Engram step where the layer has one
                    let hs = h.dump.rec(if h.dump.engram { "engram_in" } else { "h_in" }, p, 4 * 5120).unwrap();
                    let x = ops::rms(&ops::hc_pre(&hs, &h.dump.rec("pre_in", p, 4).unwrap(), 5120), &an, h.cfg.eps);
                    let q = ops::rms(&mat::matvec(&qa, &x), &qn, h.cfg.eps);
                    (x, q)
                })
                .collect()
        })
        .collect();
    let mut rep = comp::CompReport::default();
    let calls = comp::calls(&s, t);
    for (i, &(p0, t, restart)) in calls.iter().enumerate() {
        if restart {
            comp::restart(&s).unwrap();
        }
        let cat = |v: &Vec<(Vec<f32>, Vec<f32>)>| -> (Vec<f32>, Vec<f32>) { (v[p0..p0 + t].iter().flat_map(|a| a.0.iter().copied()).collect(), v[p0..p0 + t].iter().flat_map(|a| a.1.iter().copied()).collect()) };
        comp::step_only(&s, p0, t, &inputs.iter().map(cat).collect::<Vec<_>>()).unwrap();
        comp::check_call(&s, p0, t, &mut rep).unwrap();
        if calls.get(i + 1).map_or(true, |n| n.2) {
            comp::check_history(&s, p0 + t, &mut rep).unwrap();
        }
    }
    rep.history.retain(|h| h.0 != "window"); // part A did not run
    println!("{d:?} dump, layer {layer}, T = {t}, the reference's own x_attn and qr\n{}", rep.text());
    assert!(rep.lists >= np && rep.scored >= 100 && rep.history.len() >= 2, "too little compared");
    assert!(rep.diffs.is_empty() && rep.mask_diffs.is_empty(), "the choice differs: {:?} {:?}", rep.diffs, rep.mask_diffs);
    assert!(rep.steps_off.is_empty(), "stored rows / keys differ: {:?}", rep.steps_off);
    for name in ["ckr", "cgr", "ix_query", "ix_weights"] {
        assert_eq!(rep.step(name).map_or(0, |s| s.differ), 0, "{name}");
    }
    for name in ["latent", "score"] {
        assert!(rep.step(name).map_or(0.0, |s| s.max_rel()) <= 1e-7, "{name}: {:.2e}", rep.step(name).unwrap().max_rel());
    }
}

macro_rules! exacts {
    ($($name:ident: $dump:ident, $layer:expr, $t:expr;)*) => {$(
        #[test]
        #[ignore = "needs the model and the dumps named at the top of tests/comp_layer.rs; run with -- --ignored"]
        fn $name() {
            exact($dump, $layer, $t);
        }
    )*};
}

exacts! {
    exact_inputs_short_layer14_t2: Short, 14, 2; // Engram layer: its streams are dumped at every position only in the short dump
    exact_inputs_short_layer24_t2: Short, 24, 2; // candidate blocks
    exact_inputs_long_layer2_t2: Long, 2, 2;
    exact_inputs_long_layer8_t1: Long, 8, 1;
    exact_inputs_long_layer8_t2: Long, 8, 2;
    exact_inputs_long_layer20_t2: Long, 20, 2;
    exact_inputs_long_layer24_t2: Long, 24, 2;
    exact_inputs_long_layer36_t2: Long, 36, 2;
    // wide windows: a row must see the rows before it in the same call and none after it
    exact_inputs_short_layer14_t8: Short, 14, 8;
    exact_inputs_short_layer24_t8: Short, 24, 8;
    exact_inputs_long_layer2_t8: Long, 2, 8;
    exact_inputs_long_layer20_t5: Long, 20, 5;
    exact_inputs_long_layer36_t8: Long, 36, 8;
}

/// 30 runs of each of the last 24 positions, everything the layer writes bit-identical, and a CUDA graph of the layer as well.
fn repeat(layer: usize, t: usize) {
    let (calls, bad, graph) = layer_support::run_repeat(&gguf(), &dir(Short), layer, t, 30, true).unwrap_or_else(|e| panic!("layer {layer} T {t}: {e}"));
    println!("layer {layer}, T = {t}: {calls} calls, {bad} buffers differed from the first run of their position, graph replay differs: {graph}");
    assert!(calls >= 30 * 24 / t);
    assert_eq!(bad, 0, "outputs differ between identical runs (race?)");
    assert!(!graph, "CUDA graph replay differs from the eager run");
}

macro_rules! repeats {
    ($($name:ident: $layer:expr, $t:expr;)*) => {$(
        #[test]
        #[ignore = "needs the model and the dumps named at the top of tests/comp_layer.rs; run with -- --ignored"]
        fn $name() {
            repeat($layer, $t);
        }
    )*};
}

repeats! {
    repeat_layer2_t1: 2, 1;
    repeat_layer2_t2: 2, 2;
    repeat_layer20_t1: 20, 1;
    repeat_layer20_t2: 20, 2;
    repeat_layer20_t8: 20, 8;
    repeat_layer24_t1: 24, 1;
    repeat_layer24_t2: 24, 2;
    repeat_layer39_t2: 39, 2;
}
