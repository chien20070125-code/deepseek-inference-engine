//! The stage graph (kernels/stage.h) with one real layer and two thirds of its experts in VRAM: which picks give way to an expert in
//! VRAM and which are left out (kernels/layer.h, DslSub) against plain arithmetic on the router's scores, what the host is asked
//! for, and the streams behind the layer against the same experts run outside a stage. Files as for tests/layer.rs. Run with:
//! cargo test --release -p ds-cuda --test stage -- --ignored --nocapture --test-threads 1

#[path = "layer_support/mod.rs"]
mod layer_support;

use ds_cuda::layer::{Buf, LayerGpu, Row, Share, Tensor, WsOpts, TMAX};
use ds_cuda::stage::{set_device, BlobAt, EngramRows, Feed, Mark, Miss, NoEngram, PairEnd, Picked, RowsTo, Serve, StageGpu, Sub, WindowTime, AHEAD, KE, NEXPERTS};
use ds_cuda::short::{ShortHead, TopHead};
use ds_cuda::{DevBuf, HostBuf};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const D: usize = 5120;
const HC: usize = 4;

fn path(var: &str, or: &str) -> PathBuf {
    std::env::var_os(var).map_or_else(|| or.into(), PathBuf::from)
}

struct Row6 {
    own: Vec<i32>,
    picks: Vec<i32>,
    weights: Vec<f32>,
    miss: Vec<u8>,
}

/// One row, `here[e]` = expert e is in VRAM.
fn route(score: &[f32], bias: &[f32], here: &[bool], sub: Sub, scale: f32) -> Row6 {
    // the largest score + bias, the lower index on a tie
    let best = |ok: &dyn Fn(usize) -> bool| (0..NEXPERTS).filter(|&e| ok(e)).reduce(|a, b| if score[b] + bias[b] > score[a] + bias[a] { b } else { a });
    let mut own: Vec<usize> = Vec::new();
    for _ in 0..KE {
        let e = best(&|e| !own.contains(&e)).unwrap();
        own.push(e);
    }
    let mut picks = own.clone();
    for r in (0..KE).rev().take_while(|_| sub.rho > 0.0) {
        if here[picks[r]] {
            continue;
        }
        match best(&|e| here[e] && !own.contains(&e) && !picks.contains(&e)) {
            Some(c) if score[c] >= sub.rho * score[picks[r]] => picks[r] = c,
            _ => break,
        }
    }
    let sum: f32 = picks.iter().map(|&e| score[e]).sum();
    let weights: Vec<f32> = picks.iter().map(|&e| score[e] / (sum + 1e-20) * scale).collect();
    let all: f32 = weights.iter().sum();
    let miss = picks.iter().zip(&weights).map(|(&e, &w)| if here[e] { 0 } else if w < sub.skip * all { 2 } else { 1 }).collect();
    let ids = |v: &[usize]| v.iter().map(|&e| e as i32).collect();
    Row6 { own: ids(&own), picks: ids(&picks), weights, miss }
}

#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn picks_give_way_or_are_left_out() {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let mut alone = layer_support::setup(&model, &dump, 0).unwrap();
    let s = layer_support::setup(&model, &dump, 0).unwrap();
    let bias: Vec<f32> = {
        let t = s.set.require_tensor("blk.0.exp_probs_b.bias").unwrap();
        s.set.read_tensor(t).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    let here: Vec<bool> = (0..NEXPERTS).map(|e| e % 3 != 0).collect();
    let (mut blobs, mut table, mut at) = (Vec::new(), vec![std::ptr::null(); NEXPERTS], BlobAt::default());
    for e in (0..NEXPERTS).filter(|&e| here[e]) {
        let m = s.expert(e).unwrap();
        at = BlobAt { up: m[0].len(), down: m[0].len() + m[1].len(), bytes: m.iter().map(Vec::len).sum() };
        let b = DevBuf::from_slice(&m.concat()).unwrap();
        table[e] = b.ptr() as *const _;
        blobs.push(b);
    }
    let layer_support::Setup { gpu, dump, cfg, .. } = s;
    let mut st = StageGpu::new(vec![gpu], &[at], &[Mark::default()], None, None, None).unwrap();
    st.set_table(&table).unwrap();

    let n = dump.positions;
    for (rho, skip, once) in [(0.0, 0.0), (0.9, 0.16), (0.7, 0.0), (0.0, 0.16), (0.01, 0.0), (0.0, 1.0)].into_iter().flat_map(|(a, b)| [(a, b, false), (a, b, true)]) {
        st.sub = Sub { rho, skip, once, ..Sub::default() };
        alone.gpu.set_fast(true, once).unwrap(); // as the stage does
        let mut sum = WindowTime::default();
        for t in [1, 2, 5] {
            for p0 in (0..=n - t).step_by(t) {
                let what = format!("rho {rho}, skip {skip}, once {once}, {t} rows at {p0}");
                let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
                let (h, pre) = (rec("h_in", HC * D), rec("pre_in", HC));
                let (mut picks, mut time, mut asked) = (Vec::new(), WindowTime::default(), None);
                let out = st.run(&Row::run(p0, t)[..t], &h, &pre, &mut NoEngram, &mut picks, &mut |m: Miss, y: &mut [f32]| {
                    asked = Some((m.picks.to_vec(), m.weights.to_vec(), m.miss.to_vec()));
                    y.fill(0.0);
                    Ok(())
                }, &mut time).unwrap();

                let mut score = vec![0f32; t * NEXPERTS];
                st.layers()[0].download(Buf::Score, &mut score).unwrap();
                let rows: Vec<Row6> = score.chunks(NEXPERTS).map(|s| route(s, &bias, &here, st.sub, cfg.route_scale)).collect();
                let ids = |f: fn(&Row6) -> &Vec<i32>| rows.iter().flat_map(|r| f(r).clone()).collect::<Vec<i32>>();
                let (own, last) = (ids(|r| &r.own), ids(|r| &r.picks));
                let weights: Vec<f32> = rows.iter().flat_map(|r| r.weights.clone()).collect();
                let miss: Vec<u8> = rows.iter().flat_map(|r| r.miss.clone()).collect();
                assert_eq!(picks, own, "{what}: the router's own picks");
                let mut got = vec![0i32; t * KE];
                st.layers()[0].download(Buf::Picks, &mut got).unwrap();
                assert_eq!(got, last, "{what}: picks");
                let mut w = vec![0f32; t * KE];
                st.layers()[0].download(Buf::Rw, &mut w).unwrap();
                assert_eq!(w, weights, "{what}: weights");
                let host = miss.iter().filter(|&&m| m == 1).count();
                assert_eq!(asked, (host > 0).then(|| (last.clone(), weights.clone(), miss.clone())), "{what}: the request");
                let count = (host as u64, own.iter().zip(&last).filter(|(a, b)| a != b).count() as u64, miss.iter().filter(|&&m| m == 2).count() as u64);
                assert_eq!((time.misses, time.replaced, time.left_out), count, "{what}: counts");
                // a pick that gave way, or that has too little weight, whether it is in VRAM or not
                let light = |r: &Row6| -> Vec<bool> {
                    let least = skip * r.weights.iter().sum::<f32>();
                    (0..KE).map(|i| r.own[i] != r.picks[i] || r.weights[i] < least).collect()
                };
                assert_eq!(time.light, rows.iter().flat_map(light).collect::<Vec<_>>(), "{what}: picks that would have cost no time");
                (sum.misses, sum.replaced, sum.left_out) = (sum.misses + count.0, sum.replaced + count.1, sum.left_out + count.2);

                // the same picks without a stage; what is not in VRAM (and what the host was asked for: it answered 0) has no weight
                let ncomp = alone.load_inputs(p0, t).unwrap();
                alone.gpu.part_a(t, p0, &ncomp).unwrap();
                let six: Vec<[usize; KE]> = last.chunks(KE).map(|r| std::array::from_fn(|i| r[i] as usize)).collect();
                for &e in six.iter().flatten() {
                    if !alone.gpu.has_expert(e) {
                        let m = alone.expert(e).unwrap();
                        alone.gpu.ensure_expert(e, &mut |_| Ok(m.clone())).unwrap();
                    }
                }
                let kept: Vec<f32> = weights.iter().zip(&miss).map(|(&w, &m)| if m == 0 { w } else { 0.0 }).collect();
                alone.gpu.upload(Buf::Rw, 0, &kept).unwrap();
                let ex = alone.gpu.expert_table(&six).unwrap();
                alone.gpu.part_b(t, &ex).unwrap();
                let mut want = vec![0f32; t * HC * D];
                alone.gpu.download(Buf::HOut, &mut want).unwrap();
                assert!(out.h == want, "{what}: streams");

                // what the host answers is added to the experts' output, so to each stream with its weight in the last mix; its answer for a
                // row that lacks no expert is not read
                if host > 0 {
                    let lacks = |r: usize| miss[r * KE..][..KE].contains(&1);
                    let y = |i: usize| ((i * 7 + p0 * 3 + t) % 101) as f32 * 0.01 - 0.5;
                    let with = st.run(&Row::run(p0, t)[..t], &h, &pre, &mut NoEngram, &mut picks, &mut |_: Miss, o: &mut [f32]| {
                        o[..t * D].iter_mut().enumerate().for_each(|(i, v)| *v = if lacks(i / D) { y(i) } else { f32::NAN });
                        Ok(())
                    }, &mut time).unwrap();
                    let mut mix = vec![0f32; t * 24];
                    st.layers()[0].download(Buf::FMix, &mut mix).unwrap();
                    let (mut dd, mut rr) = (0f64, 0f64);
                    for (i, (a, b)) in with.h.iter().zip(&out.h).enumerate() {
                        let (r, s, e) = (i / (HC * D), i / D % HC, i % D);
                        let more = if lacks(r) { (mix[r * 24 + HC + s] * y(r * D + e)) as f64 } else { 0.0 };
                        dd += ((a - b) as f64 - more).powi(2);
                        rr += more * more;
                    }
                    assert!((dd / rr).sqrt() < 1e-4, "{what}: the host's part arrives {:.2e} off", (dd / rr).sqrt());
                }
            }
        }
        println!("rho {rho}, skip {skip}, once {once}: {} for the host, {} gave way, {} left out", sum.misses, sum.replaced, sum.left_out);
        assert!((sum.replaced > 0) == (rho > 0.0) && (sum.left_out > 0) == (skip > 0.0), "the cases must occur");
        assert!(if skip == 1.0 { sum.misses == 0 } else { sum.misses > 0 || rho == 0.01 }, "misses");
    }
    const { assert!(TMAX >= 5) }
}

/// The layer in two halves on two cards (devices 0 and DSRS_SECOND, else 1) against the whole layer: the same experts, and the same
/// streams but for the order in which the products are added up. Both halves must have the same bits, whatever the window a row was in.
/// One card cannot run both: while one half waits for the other's sums, it holds the SMs that the other one needs.
#[test]
#[ignore = "needs two cards, the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn two_halves_are_the_whole() {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let here = |e: usize| e % 3 != 0;
    let whole = layer_support::setup(&model, &dump, 0).unwrap();
    let mats: Vec<Option<[Vec<u8>; 3]>> = (0..NEXPERTS).map(|e| here(e).then(|| whole.expert(e).unwrap())).collect();
    let down = whole.cfg.fmt_exp_down;
    let mark = Mark { tap: Some(2), last: true, first: false };
    let second = std::env::var("DSRS_SECOND").map_or(1, |v| v.parse().unwrap());
    let mut keep = Vec::new();
    let off = |g: &[f32], w: &[f32]| {
        let (mut dd, mut rr) = (0f64, 0f64);
        g.iter().zip(w).for_each(|(&g, &w)| (dd, rr) = (dd + (g as f64 - w as f64).powi(2), rr + (w as f64).powi(2)));
        if rr > 0.0 { (dd / rr).sqrt() } else { dd.sqrt() }
    };
    // a stage with the experts of `share` in VRAM
    let mut stage = |s: layer_support::Setup, share: Share, end: Option<PairEnd>| {
        let (mut table, mut at) = (vec![std::ptr::null(); NEXPERTS], BlobAt::default());
        for (e, m) in mats.iter().enumerate() {
            let Some(m) = m else { continue };
            let [g, u, d] = share.expert_bytes([m[0].len(), m[1].len(), m[2].len()]);
            at = BlobAt { up: g, down: g + u, bytes: g + u + d };
            let mut part = vec![0; at.bytes];
            share.expert(down, [&m[0], &m[1], &m[2]], &mut part).unwrap();
            let b = DevBuf::from_slice(&part).unwrap();
            table[e] = b.ptr() as *const _;
            keep.push(b);
        }
        let layer_support::Setup { gpu, dump, .. } = s;
        let mut st = StageGpu::new(vec![gpu], &[at], &[mark], None, None, end).unwrap();
        st.set_table(&table).unwrap();
        (st, dump)
    };
    let (mut one, dm) = stage(whole, Share::WHOLE, None);
    for l in 0..2 {
        let [sa, sb] = Share::halves(l);
        let [ea, eb] = PairEnd::both(1).unwrap();
        let half = |s: &Share| layer_support::setup_share(&model, &dump, 0, s.clone()).unwrap();
        set_device(second).expect("the second card");
        let (mut b, _) = stage(half(&sb), sb.clone(), Some(eb));
        set_device(0).unwrap();
        let (mut a, _) = stage(half(&sa), sa.clone(), Some(ea));
        let mut first: std::collections::HashMap<(usize, usize), Vec<f32>> = Default::default();
        let (mut worst, mut runs, mut asked) = (0f64, 0, 0);
        let once = Sub { once: true, ..Sub::default() };
        for (kind, sub) in [Sub::default(), Sub { rho: 0.9, skip: 0.16, ..Sub::default() }, once, Sub { rho: 0.9, skip: 0.16, ..once }].into_iter().enumerate() {
            (one.sub, a.sub) = (sub, sub);
            for t in [1, 2, 5, 8, 3, 4, 7, 1] {
                for p0 in (0..=dm.positions - t).step_by(t) {
                    let what = format!("halves {l}, {sub:?}, {t} rows at {p0}");
                    let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| dm.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
                    let (h, pre) = (rec("h_in", HC * D), rec("pre_in", HC));
                    let rows = &Row::run(p0, t)[..t];
                    let mut ask = Vec::new();
                    let mut serve = |m: ds_cuda::stage::Miss, y: &mut [f32]| {
                        // the row of a position without a missing expert is not written
                        let x = (0..t).filter(|r| m.miss[r * KE..][..KE].contains(&1)).flat_map(|r| m.x[r * D..][..D].to_vec()).collect::<Vec<f32>>();
                        ask.push(((m.picks.to_vec(), m.miss.to_vec()), m.weights.to_vec(), x));
                        for (r, y) in y[..t * D].chunks_mut(D).enumerate() {
                            let wanted = m.miss[r * KE..][..KE].contains(&1);
                            y.iter_mut().enumerate().for_each(|(i, v)| *v = if wanted { (((p0 + r) * 77 + i * 7) % 101) as f32 * 0.002 - 0.1 } else { 0.0 });
                        }
                        Ok(())
                    };
                    let (mut p1, mut p2, mut time) = (Vec::new(), Vec::new(), WindowTime::default());
                    let want = one.run(rows, &h, &pre, &mut NoEngram, &mut p1, &mut serve, &mut time).unwrap();
                    let got = a.run_pair(&mut b, rows, &h, &pre, &mut NoEngram, &mut p2, &mut serve, &mut time).unwrap();
                    assert_eq!(p1, p2, "{what}: picks");
                    assert!(ask.len() % 2 == 0 && ask.chunks(2).all(|c| c[0].0 == c[1].0), "{what}: the host was asked for other experts");
                    for c in ask.chunks(2) {
                        let (w, x) = (off(&c[1].1, &c[0].1), off(&c[1].2, &c[0].2));
                        assert!(w < 1e-5 && x < 1e-5, "{what}: the host's question: weights {w:.2e}, rows {x:.2e} off");
                    }
                    asked += ask.len() / 2;
                    runs += 1;
                    set_device(second).unwrap();
                    let other = streams(&b, t);
                    set_device(0).unwrap();
                    let (whole, got_h) = (streams(&one, t), streams(&a, t));
                    assert!(got_h == other && got.pre == b.output(t).pre, "{what}: the halves differ");
                    assert_eq!(got.taps, want.taps, "{what}: tap");
                    for (name, g, w, n) in [("streams", &got_h, &whole, HC * D), ("output row", &got.x, &want.x, D)] {
                        for (r, (g, w)) in g.chunks(n).zip(w.chunks(n)).enumerate() {
                            let off = off(g, w);
                            assert!(off < 1e-5, "{what}, row {r}: {name} {off:.2e} off");
                            worst = worst.max(off);
                        }
                    }
                    for r in 0..t {
                        let now = [&got_h[r * HC * D..][..HC * D], &got.pre[r * HC..][..HC]].concat();
                        let was = first.entry((p0 + r, kind)).or_insert_with(|| now.clone());
                        assert!(now.iter().zip(was.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}, row {r}: other bits than in another window");
                    }
                }
            }
        }
        println!("halves {l}: {runs} windows, {asked} with a question for the host, at most {worst:.2e} off the whole layer");
        assert!(asked > 0);
        // one of them alone gives up after a while, and says why; the next window is not disturbed by it
        let (rows, h, pre) = (&Row::run(0, 1)[..1], dm.rec("h_in", 0, HC * D).unwrap(), dm.rec("pre_in", 0, HC).unwrap());
        assert!(a.run(rows, &h, &pre, &mut NoEngram, &mut Vec::new(), &mut |_: Miss, _: &mut [f32]| Ok(()), &mut WindowTime::default()).is_err(), "half a layer ran alone");
        assert!(b.run_pair(&mut a, rows, &h, &pre, &mut NoEngram, &mut Vec::new(), &mut |_: Miss, _: &mut [f32]| Ok(()), &mut WindowTime::default()).is_err(), "the halves in the wrong order");
    }
}

/// What the last window of `t` rows left in the streams behind the only layer, when that ends the trunk. The layer's card is the current device.
fn streams(st: &StageGpu, t: usize) -> Vec<f32> {
    let mut h = vec![0f32; t * HC * D];
    st.layers()[0].download(Buf::HOut, &mut h).unwrap();
    h
}

/// The same positions over and over, in windows of 1 to 8 rows and with other answers of the host in between: a row's result must be the
/// same bits each time whatever window it was in, and whether its four streams, which are the same, came one by one or once. The trunk's
/// output row must be the streams mixed with the last pre vector, and the tap the mean of the streams that came in.
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn windows_repeat_bit_for_bit() {
    let model = gguf_dir();
    let dump_dir = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let rounds: usize = std::env::var("DSRS_ROUNDS").map_or(60, |v| v.parse().unwrap());
    let s = layer_support::setup(&model, &dump_dir, 0).unwrap();
    let (mut blobs, mut table, mut at) = (Vec::new(), vec![std::ptr::null(); NEXPERTS], BlobAt::default());
    for e in (0..NEXPERTS).filter(|e| e % 3 != 0) {
        let m = s.expert(e).unwrap();
        at = BlobAt { up: m[0].len(), down: m[0].len() + m[1].len(), bytes: m.iter().map(Vec::len).sum() };
        let b = DevBuf::from_slice(&m.concat()).unwrap();
        table[e] = b.ptr() as *const _;
        blobs.push(b);
    }
    let layer_support::Setup { gpu, dump, .. } = s;
    let mut stages = [(gpu, false), (layer_support::setup(&model, &dump_dir, 0).unwrap().gpu, true)].map(|(gpu, first)| {
        let mut st = StageGpu::new(vec![gpu], &[at], &[Mark { tap: Some(2), last: true, first }], None, None, None).unwrap();
        st.set_table(&table).unwrap();
        st
    });
    let mut first: std::collections::HashMap<(usize, usize, bool), (usize, Vec<f32>)> = Default::default(); // (position, answer, once): rows of that window, result
    let (mut runs, mut asked) = (0, 0);
    let mut bad: Vec<String> = Vec::new();
    for round in 0..rounds {
        let once = round * 2 >= rounds;
        stages.iter_mut().for_each(|s| s.sub.once = once);
        for t in [2, 1, 5, 8, 3, 4, 7] {
            for p0 in (0..=dump.positions - t).step_by(t) {
                let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
                let (h, pre) = (rec("h_in", HC * D), rec("pre_in", HC));
                let (st, kind) = (&mut stages[round % 2], round % 3);
                let (mut picks, mut time) = (Vec::new(), WindowTime::default());
                let out = st.run(&Row::run(p0, t)[..t], &h, &pre, &mut NoEngram, &mut picks, &mut |m: Miss, y: &mut [f32]| {
                    asked += 1;
                    for (r, y) in y[..t * D].chunks_mut(D).enumerate() {
                        let wanted = m.miss[r * 6..][..6].contains(&1);
                        let f = |i: usize| (((p0 + r) * 77 + i * 7 + kind * 31) % 101) as f32 * 0.02 - kind as f32;
                        y.iter_mut().enumerate().for_each(|(i, v)| *v = if wanted { f(i) } else { 0.0 });
                    }
                    Ok(())
                }, &mut time).unwrap();
                runs += 1;
                let hout = streams(st, t);
                for r in 0..t {
                    let at = |k: usize, e: usize| hout[(r * HC + k) * D + e];
                    let w = &out.pre[r * HC..][..HC];
                    let x = (0..D).filter(|&e| (1..HC).fold(w[0] * at(0, e), |a, k| w[k].mul_add(at(k, e), a)) != out.x[r * D + e]).count();
                    let hin = |k: usize, e: usize| h[(r * HC + k) * D + e] as f64;
                    let tap = (0..D).filter(|&e| (0.25 * (((hin(0, e) + hin(1, e)) + hin(2, e)) + hin(3, e))) as f32 != out.taps[2][r * D + e]).count();
                    if x + tap > 0 {
                        bad.push(format!("round {round}, {t} rows at {p0}, row {r}: {x} values of the output row and {tap} of the tap are wrong"));
                    }
                }
                for r in 0..t {
                    let now = [&hout[r * HC * D..][..HC * D], &out.pre[r * HC..][..HC]].concat();
                    let (rows, was) = first.entry((p0 + r, kind, once)).or_insert_with(|| (t, now.clone()));
                    let d: Vec<usize> = (0..now.len()).filter(|&i| now[i].to_bits() != was[i].to_bits()).collect();
                    if !d.is_empty() {
                        bad.push(format!("round {round}, position {}, answer {kind}: {} values are others in a window of {t} rows than in one of {rows} (first {})", p0 + r, d.len(), d[0]));
                    }
                }
            }
        }
    }
    println!("{runs} windows, {asked} with a question for the host, {} wrong", bad.len());
    assert!(bad.is_empty(), "{:#?}", &bad[..bad.len().min(20)]);
}

/// The GPU marks what it tells the host with the window's number modulo 2,048, and the words of row 7 are as old as the last window of 8 rows:
/// such words must not be taken for new ones.
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn old_words_are_not_new_ones() {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let s = layer_support::setup(&model, &dump, 0).unwrap();
    let m = s.expert(0).unwrap();
    let at = BlobAt { up: m[0].len(), down: m[0].len() + m[1].len(), bytes: m.iter().map(Vec::len).sum() };
    let layer_support::Setup { gpu, dump, .. } = s;
    let mut st = StageGpu::new(vec![gpu], &[at], &[Mark::default()], None, None, None).unwrap();
    st.set_table(&[std::ptr::null(); NEXPERTS]).unwrap();
    st.sub = Sub { skip: 1.0, ..Sub::default() }; // no expert is there, and none is asked for
    let mut run = |p0: usize, t: usize| {
        let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
        let mut picks = Vec::new();
        st.run(&Row::run(p0, t)[..t], &rec("h_in", HC * D), &rec("pre_in", HC), &mut NoEngram, &mut picks, &mut |_: Miss, _: &mut [f32]| Ok(()), &mut WindowTime::default()).unwrap();
        picks
    };
    let want: Vec<i32> = (0..TMAX).flat_map(|p| run(p, 1)).collect();
    assert_ne!(run(8, TMAX), want);
    (1..2048).for_each(|_| assert_eq!(run(0, 1), want[..KE]));
    assert_eq!(run(0, TMAX), want);
}

/// Table rows that a thread brings some time after the launch, the last one first.
struct Later {
    rows: Vec<Vec<u8>>,
    after: Option<Duration>,
    thread: Option<std::thread::JoinHandle<()>>,
}

// SAFETY: `wait` ends the thread that has the place.
unsafe impl EngramRows for Later {
    fn start(&mut self, k: usize, to: RowsTo) -> Result<(), String> {
        assert_eq!(k, 0);
        let (rows, after) = (self.rows.clone(), self.after.ok_or("no such file")?);
        self.thread = Some(std::thread::spawn(move || {
            std::thread::sleep(after / 2);
            rows.iter().enumerate().rev().for_each(|(i, r)| to.put(i, r));
            std::thread::sleep(after / 2);
            to.end();
        }));
        Ok(())
    }
    fn wait(&mut self) -> Result<(), String> {
        self.thread.take().map_or(Ok(()), |t| t.join().map_err(|_| "the thread panicked".to_string()))
    }
}

/// Layer 1 alone, two thirds of its experts in VRAM, the dump of its inputs, and the model.
fn layer_1() -> (StageGpu, layer_support::Dump, ds_gguf::GgufSet, Vec<DevBuf>) {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let s = layer_support::setup(&model, &dump, 1).unwrap();
    let (mut blobs, mut table, mut at) = (Vec::new(), vec![std::ptr::null(); NEXPERTS], BlobAt::default());
    for e in (0..NEXPERTS).filter(|e| e % 3 != 0) {
        let m = s.expert(e).unwrap();
        at = BlobAt { up: m[0].len(), down: m[0].len() + m[1].len(), bytes: m.iter().map(Vec::len).sum() };
        let b = DevBuf::from_slice(&m.concat()).unwrap();
        table[e] = b.ptr() as *const _;
        blobs.push(b);
    }
    let layer_support::Setup { gpu, dump, set, .. } = s;
    let mut st = StageGpu::new(vec![gpu], &[at], &[Mark::default()], None, None, None).unwrap();
    st.set_table(&table).unwrap();
    (st, dump, set, blobs)
}

/// An Engram layer whose table rows come while the graph runs, and so late that it gave up: the same bits each time, and also when the host's experts do. When rows cannot be
/// read, that is the window's error, and it does not disturb the next one.
#[test]
#[ignore = "needs the model and a dump of layer 1 from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn table_rows_may_come_late() {
    let (mut st, dump, set, _blobs) = layer_1();
    let t = set.require_tensor("per_layer_token_embd.weight").unwrap();
    let rb = t.row_bytes().unwrap() as usize;
    let read = |row: u64| {
        let mut b = vec![0u8; rb];
        set.read_range_into(t, row * rb as u64, &mut b).unwrap();
        b
    };
    let mut first: Vec<Vec<f32>> = Vec::new();
    let mut run = |k: usize, n: usize, after: Option<Duration>, slow: bool| {
        let p0 = k * n;
        let rec = |name: &str, len: usize| (p0..p0 + n).flat_map(|p| dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
        let mut eng = Later { rows: (p0..p0 + n).flat_map(|p| dump.engram_rows[p].iter().map(|&r| read(r))).collect(), after, thread: None };
        let (mut picks, mut asked, t0) = (Vec::new(), 0, Instant::now());
        let out = st.run(&Row::run(p0, n)[..n], &rec("h_in", HC * D), &rec("pre_in", HC), &mut eng, &mut picks, &mut |_: Miss, y: &mut [f32]| {
            asked += 1;
            if slow && asked == 1 {
                std::thread::sleep(Duration::from_millis(1900));
            }
            y[..n * D].fill(0.25);
            Ok(())
        }, &mut WindowTime::default());
        (out.map(|o| o.h), asked, t0.elapsed())
    };
    let n = 3;
    for (round, ms) in [0, 0, 1, 30, 0].into_iter().enumerate() {
        for k in 0..dump.positions / n {
            let what = format!("round {round}, window {k}");
            // in the last round one window comes too late, and one never
            let after = if round == 4 && k == 2 { 1900 } else { ms };
            if round == 4 && k == 4 {
                assert_eq!(run(k, n, None, false).0.unwrap_err(), "no such file", "{what}");
            }
            let (h, asked, time) = run(k, n, Some(Duration::from_millis(after)), false);
            let h = h.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(time >= Duration::from_millis(after), "{what}: done in {time:?}, before its rows were there");
            assert!(after < 1900 || asked == 2, "{what}: {asked} questions for the host in two runs");
            match first.get(k) {
                Some(f) => assert!(f.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: other bits"),
                None => first.push(h),
            }
        }
    }
    assert!(first.len() > 4 && first.iter().flatten().all(|v| v.is_finite()));
    // the host's experts too may come too late: the graph gives up, and runs once more
    let (h, asked, _) = run(2, n, Some(Duration::ZERO), true);
    assert_eq!(asked, 2, "questions for the host in two runs");
    assert!(first[2].iter().zip(&h.unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "late experts: other bits");
}

/// The writer asks for all logits of a row while the graph of the next window waits for that same thread. The first time too: a kernel that CUDA only loads then would wait for the graph.
#[test]
#[ignore = "needs the model and a dump of layer 1 from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn all_logits_while_the_graph_waits_for_the_host() {
    let (mut st, dump, set, _blobs) = layer_1();
    let t = set.require_tensor("output.weight").unwrap();
    let norm = vec![0.33; D];
    let head = ds_cuda::layer::whole::Head::new(&set.read_tensor(t).unwrap(), t.ty.id(), t.n_rows() as usize, &norm, 1e-6).unwrap();
    let mut top = TopHead::new(Arc::new(ShortHead::new(head.matrix(), t.n_rows() as usize).unwrap()), &norm, 1e-6, 13.0).unwrap();
    let mut lot = Lot(5);
    let row: Vec<f32> = (0..D).map(|_| lot.below(2001) as f32 / 1000.0 - 1.0).collect();
    let best = top.top(&row).unwrap().remove(0);
    let rb = set.require_tensor("per_layer_token_embd.weight").unwrap().row_bytes().unwrap() as usize;
    let (n, mut times) = (3, Vec::new());
    for k in 0..2 {
        let rec = |name: &str, len: usize| (k * n..(k + 1) * n).flat_map(|p| dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
        let rows = (k * n..(k + 1) * n).flat_map(|p| dump.engram_rows[p].iter().map(|_| vec![0u8; rb])).collect();
        let mut eng = Later { rows, after: Some(Duration::ZERO), thread: None };
        let mut asked = 0;
        st.run(&Row::run(k * n, n)[..n], &rec("h_in", HC * D), &rec("pre_in", HC), &mut eng, &mut Vec::new(), &mut |_: Miss, y: &mut [f32]| {
            asked += 1;
            let t0 = Instant::now();
            let all = top.all(0)?;
            times.push(t0.elapsed());
            assert!(best.iter().flat_map(|b| &b.best).all(|&(id, v)| all[id as usize].to_bits() == v.to_bits()));
            y[..n * D].fill(0.25);
            Ok(())
        }, &mut WindowTime::default()).unwrap();
        assert!(asked > 0, "no expert came from the host");
    }
    println!("all logits after {times:?}");
    assert!(times.iter().all(|t| *t < Duration::from_millis(50)), "{times:?}");
}

/// The table rows of two Engram layers, each brought by a thread of its own.
struct Both {
    layers: [Later; 2],
}

// SAFETY: as for one.
unsafe impl EngramRows for Both {
    fn start(&mut self, k: usize, to: RowsTo) -> Result<(), String> {
        self.layers[k].start(0, to)
    }
    fn wait(&mut self) -> Result<(), String> {
        self.layers.iter_mut().fold(Ok(()), |r, l| r.and(l.wait()))
    }
}

/// A stage with two Engram layers makes the product of the second one ahead, on a branch of the graph. Whenever the rows of the two come, the
/// bits must be those of a graph without branches.
#[test]
#[ignore = "needs the model and dumps of layers 0 and 1 from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn the_second_product_is_made_ahead() {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let of = [0, 1].map(|l| layer_support::setup(&model, &dump, l).unwrap());
    let m = of[0].expert(0).unwrap();
    let at = BlobAt { up: m[0].len(), down: m[0].len() + m[1].len(), bytes: m.iter().map(Vec::len).sum() };
    const LAYERS: [usize; 5] = [0, 1, 0, 0, 1];
    let stage = || {
        let mut gpu: Vec<LayerGpu> = Vec::new();
        for l in LAYERS {
            let mut get = |n: &str| match of[l].set.tensor(&format!("blk.{l}.{n}")) {
                None => Ok(None),
                Some(t) => Ok(Some(Tensor { fmt: t.ty.id(), bytes: of[l].set.read_tensor(t).map_err(|e| e.to_string())? })),
            };
            gpu.push(LayerGpu::new_in(&of[l].cfg, &WsOpts { ring: 0, seats: 1, share: gpu.first() }, &mut get).unwrap());
        }
        let mut st = StageGpu::new(gpu, &[at; LAYERS.len()], &[Mark::default(); LAYERS.len()], None, None, None).unwrap();
        st.set_table(&[std::ptr::null(); LAYERS.len() * NEXPERTS]).unwrap();
        st.sub = Sub { skip: 1.0, ..Sub::default() }; // no expert is there, and none is asked for
        st
    };
    std::env::set_var("DSRS_ONE", "1");
    let mut plain = stage();
    std::env::remove_var("DSRS_ONE");
    let mut st = stage();
    let t = of[1].set.require_tensor("per_layer_token_embd.weight").unwrap();
    let rb = t.row_bytes().unwrap() as usize;
    let dump = &of[1].dump;
    let n = dump.positions;
    let rows: Vec<Vec<Vec<u8>>> = dump.engram_rows.iter().map(|r| r.iter().map(|&r| {
        let mut b = vec![0u8; rb];
        of[1].set.read_range_into(t, r * rb as u64, &mut b).unwrap();
        b
    }).collect()).collect();
    let run = |st: &mut StageGpu, p0: usize, t: usize, after: [Option<Duration>; 2]| {
        let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| of[0].dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
        // the second layer has the rows of other positions
        let layers = [0, 1].map(|k| Later { rows: (p0..p0 + t).flat_map(|p| rows[if k == 0 { p } else { n - 1 - p }].clone()).collect(), after: after[k], thread: None });
        st.run(&Row::run(p0, t)[..t], &rec("h_in", HC * D), &rec("pre_in", HC), &mut Both { layers }, &mut Vec::new(), &mut |_: Miss, _: &mut [f32]| Ok(()), &mut WindowTime::default()).map(|o| [o.h, o.pre].concat())
    };
    let ms = |a: u64, b: u64| [a, b].map(|v| Some(Duration::from_millis(v)));
    let mut windows = 0;
    for after in [ms(0, 0), ms(0, 3), ms(3, 0), ms(1, 1), ms(0, 0)] {
        for t in [1, 2, 3, 8] {
            for p0 in (0..=n - t).step_by(t) {
                let want = run(&mut plain, p0, t, ms(0, 0)).unwrap();
                let got = run(&mut st, p0, t, after).unwrap();
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{t} rows at {p0}, table rows after {after:?}: other bits");
                windows += 1;
            }
        }
    }
    // rows that never come are the window's error; rows that come after the graph gave up make it run again
    let want = run(&mut plain, 0, 2, ms(0, 0)).unwrap();
    assert_eq!(run(&mut st, 0, 2, [Some(Duration::ZERO), None]).unwrap_err(), "no such file");
    let got = run(&mut st, 0, 2, ms(0, 1900)).unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "table rows that come too late: other bits");
    println!("{windows} windows");
}

/// Numbers that look random, the same ones every time.
struct Lot(u64);
impl Lot {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// A stage of `N` layers, all with the weights of layer 0, on one card or two.
mod chain {
    use super::*;
    pub const N: usize = 6;

    pub struct Card {
        pub device: i32,
        pub st: StageGpu,
        pub feed: Arc<Feed>,
        /// Bytes of an expert on this card, in the even and in the odd layers.
        pub bytes: [usize; 2],
        /// All of them in host memory and in VRAM: first in the form of the even layers, then of the odd ones.
        pub host: HostBuf,
        pub vram: DevBuf,
        /// Where experts come while a window runs.
        pub slots: DevBuf,
    }
    pub const SLOTS: usize = 16;

    impl Card {
        /// Where the `i`-th of `n` experts begins in `host` and `vram`.
        pub fn at(&self, l: usize, i: usize, n: usize) -> usize {
            if l % 2 == 0 { i * self.bytes[0] } else { n * self.bytes[0] + i * self.bytes[1] }
        }
        pub fn slot(&self, i: usize) -> usize {
            i * self.bytes[0].max(self.bytes[1])
        }
    }

    /// `experts[i]`: gate, up and down matrix of the i-th expert that exists.
    pub fn card(s: &layer_support::Setup, experts: &[[Vec<u8>; 3]], device: i32, share: impl Fn(usize) -> Share, end: Option<PairEnd>) -> Card {
        set_device(device).unwrap();
        let mut gpu: Vec<LayerGpu> = Vec::new();
        for l in 0..N {
            let mut get = |n: &str| match s.set.tensor(&format!("blk.0.{n}")) {
                None => Ok(None),
                Some(t) => Ok(Some(Tensor { fmt: t.ty.id(), bytes: s.set.read_tensor(t).map_err(|e| e.to_string())? })),
            };
            let mut cfg = s.cfg.clone();
            cfg.share = share(l);
            gpu.push(LayerGpu::new_in(&cfg, &WsOpts { ring: 0, seats: 1, share: gpu.first() }, &mut get).unwrap());
        }
        let len = [0, 1, 2].map(|m| experts[0][m].len());
        let at = |l: usize| {
            let [g, u, d] = share(l).expert_bytes(len);
            BlobAt { up: g, down: g + u, bytes: g + u + d }
        };
        let bytes = [at(0).bytes, at(1).bytes];
        let mut host = HostBuf::new(experts.len() * (bytes[0] + bytes[1])).unwrap();
        let mut rest = host.as_mut_slice();
        for l in 0..2 {
            for m in experts {
                let (b, r) = rest.split_at_mut(bytes[l]);
                if share(l) == Share::WHOLE {
                    b.copy_from_slice(&m.concat());
                } else {
                    share(l).expert(s.cfg.fmt_exp_down, [&m[0], &m[1], &m[2]], b).unwrap();
                }
                rest = r;
            }
        }
        let vram = DevBuf::from_slice(host.as_mut_slice()).unwrap();
        let mut st = StageGpu::new(gpu, &[0, 1, 2, 3, 4, 5].map(at), &[Mark::default(); N], None, None, end).unwrap();
        let feed = Arc::new(Feed::new(N).unwrap());
        assert!(st.set_feed(feed.clone()).unwrap());
        Card { device, st, feed, bytes, host, vram, slots: DevBuf::new(SLOTS * bytes[0].max(bytes[1])).unwrap() }
    }
}

/// What the host does for a window of the chain: its answers depend only on the layer and the position, and if `experts` is given, it sends
/// for some of them while the window runs.
struct Host<'a> {
    feeds: Vec<Arc<Feed>>,
    p0: usize,
    lot: &'a mut Lot,
    /// By layer: which experts are in no table, and which of them has been sent for.
    gone: Vec<Vec<usize>>,
    sent: &'a mut u32,
    /// Places for them that are still free.
    slots: usize,
    guesses: Vec<Vec<i32>>,
    /// By layer: (picks, which of them were not there).
    asked: Vec<Option<(Vec<i32>, Vec<u8>)>>,
    /// Card, layer, expert, slot: where the expert's bytes are in host memory, how many, and where the slot is.
    places: &'a dyn Fn(usize, usize, usize, usize) -> (*const u8, usize, *mut std::ffi::c_void),
}

impl Serve for Host<'_> {
    fn picked(&mut self, p: &Picked) -> Result<(), String> {
        assert!(p.came <= *self.sent);
        assert_eq!(p.guess.is_some(), p.layer + AHEAD < chain::N, "layer {}", p.layer);
        if let Some((ids, keys)) = p.guess {
            assert!(keys.chunks(KE).all(|k| k.windows(2).all(|w| w[0] >= w[1])), "a guess in another order: {keys:?}");
            self.guesses.push(ids.to_vec());
        }
        for _ in 0..self.lot.below(4) {
            // for the layer of the guess, or any other one that is still to come
            let (l, e) = match p.guess {
                Some((ids, _)) if self.lot.below(4) > 0 => (p.layer + AHEAD, ids[self.lot.below(ids.len())] as usize),
                _ => (p.layer + 1 + self.lot.below(3), self.lot.below(NEXPERTS)),
            };
            if self.slots == 0 || l >= chain::N {
                continue;
            }
            let Some(i) = self.gone[l].iter().position(|&g| g == e) else { continue };
            self.gone[l].swap_remove(i);
            self.slots -= 1;
            *self.sent += 1;
            for (k, feed) in self.feeds.iter().enumerate() {
                let (from, n, to) = (self.places)(k, l, e, self.slots);
                // SAFETY: page-locked memory of the card, and a slot that nothing has used since it was filled with nonsense.
                unsafe { feed.send(l, e, std::slice::from_raw_parts(from, n), to, *self.sent)? };
            }
        }
        Ok(())
    }

    fn compute(&mut self, m: Miss, y: &mut [f32]) -> Result<(), String> {
        for (r, y) in y[..m.t * D].chunks_mut(D).enumerate() {
            let wanted = m.miss[r * KE..][..KE].contains(&1);
            y.iter_mut().enumerate().for_each(|(i, v)| *v = if wanted { (((self.p0 + r) * 77 + i * 7 + m.layer * 13) % 101) as f32 * 0.002 - 0.1 } else { 0.0 });
        }
        self.asked[m.layer] = Some((m.picks.to_vec(), m.miss.to_vec()));
        let wait = Instant::now();
        while wait.elapsed() < Duration::from_micros(30 * self.lot.below(16) as u64) {}
        Ok(())
    }
}

/// Copies that end while a window runs: a layer has an expert as soon as it is there as a whole, never sooner, and two cards agree about it. The
/// same window with the experts it had, all from the start, must leave the same bits. Half of the experts exist only for the host, and
/// of the others half are in VRAM. Every layer has the same router, so the guess for a later one is what the layer picks itself.
fn experts_come(second: Option<i32>) {
    let model = gguf_dir();
    let dump = path("DSRS_LAYER_DUMP", concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/layer/dump"));
    let rounds = std::env::var("DSRS_ROUNDS").map_or(12, |v| v.parse().unwrap());
    let s = layer_support::setup(&model, &dump, 0).unwrap();
    let ids: Vec<usize> = (0..NEXPERTS).filter(|e| e % 2 == 0).collect();
    let experts: Vec<[Vec<u8>; 3]> = ids.iter().map(|&e| s.expert(e).unwrap()).collect();
    let n = ids.len();
    let mut cards = Vec::new();
    if let Some(d) = second {
        let [a, b] = PairEnd::both(chain::N).unwrap();
        cards.push(chain::card(&s, &experts, d, |l| Share::halves(l)[1].clone(), Some(b)));
        cards.insert(0, chain::card(&s, &experts, 0, |l| Share::halves(l)[0].clone(), Some(a)));
    } else {
        cards.push(chain::card(&s, &experts, 0, |_| Share::WHOLE, None));
    }
    let nonsense = vec![0xffu8; cards.iter().map(|c| c.slots.len()).max().unwrap()];
    let (mut lot, mut sent) = (Lot(5), 0u32);
    let (mut runs, mut skipped, mut arrived, mut compared, mut guessed, mut bad) = (0, 0, 0, 0, 0, Vec::new());
    for round in 0..rounds {
        cards.iter_mut().for_each(|c| c.st.sub.once = round % 2 == 1);
        for t in [1, 2, 1, 3, 8, 1] {
            for p0 in (0..=s.dump.positions - t).step_by(t) {
                let what = format!("round {round}, {t} rows at {p0}");
                let rec = |name: &str, len: usize| (p0..p0 + t).flat_map(|p| s.dump.rec(name, p, len).unwrap()).collect::<Vec<f32>>();
                let (h, pre) = (rec("h_in", HC * D), rec("pre_in", HC));
                let rows = &Row::run(p0, t)[..t];
                // the experts of `here` are in the table
                let set = |cards: &mut Vec<chain::Card>, here: &dyn Fn(usize, usize) -> bool| {
                    for c in cards.iter_mut().rev() {
                        set_device(c.device).unwrap();
                        let mut table = vec![std::ptr::null(); chain::N * NEXPERTS];
                        for l in 0..chain::N {
                            for (i, &e) in ids.iter().enumerate().filter(|(_, &e)| here(l, e)) {
                                table[l * NEXPERTS + e] = c.vram.at(c.at(l, i, n)) as *const _;
                            }
                        }
                        c.st.set_table(&table).unwrap();
                        // changes that are taken back before the window do not count
                        for i in (p0..table.len()).step_by(17) {
                            let (l, e) = (i / NEXPERTS, i % NEXPERTS);
                            c.st.set_expert(l, e, if table[i].is_null() { c.slots.ptr() } else { std::ptr::null_mut() });
                        }
                        (p0..table.len()).step_by(17).for_each(|i| c.st.set_expert(i / NEXPERTS, i % NEXPERTS, table[i]));
                    }
                };
                let in_table: Vec<bool> = (0..chain::N * NEXPERTS).map(|_| lot.below(2) == 0).collect();
                let here = |l: usize, e: usize| e % 2 == 0 && in_table[l * NEXPERTS + e];
                set(&mut cards, &here);
                for c in cards.iter_mut().rev() {
                    set_device(c.device).unwrap();
                    c.slots.upload(0, &nonsense[..c.slots.len()]).unwrap();
                    c.st.first = sent + 1;
                }
                let gone = (0..chain::N).map(|l| ids.iter().copied().filter(|&e| !here(l, e)).collect()).collect::<Vec<Vec<usize>>>();
                let go = |cards: &mut Vec<chain::Card>, gone: Vec<Vec<usize>>, lot: &mut Lot, sent: &mut u32| {
                    let at: Vec<_> = cards.iter().map(|c| (c.host.ptr() as usize, c.slots.ptr() as usize, c.bytes, [0, 1].map(|l| c.at(l, 0, n)), c.slot(1))).collect();
                    let places = |k: usize, l: usize, e: usize, slot: usize| {
                        let (host, slots, bytes, from, step) = at[k];
                        ((host + from[l % 2] + e / 2 * bytes[l % 2]) as *const u8, bytes[l % 2], (slots + slot * step) as *mut std::ffi::c_void)
                    };
                    let feeds = cards.iter().map(|c| c.feed.clone()).collect();
                    let slots = if gone.is_empty() { 0 } else { chain::SLOTS };
                    let mut host = Host { feeds, p0, lot, gone, sent, slots, guesses: Vec::new(), asked: vec![None; chain::N], places: &places };
                    let (mut picks, mut time) = (Vec::new(), WindowTime::default());
                    let out = match &mut cards[..] {
                        [a, b] => a.st.run_pair(&mut b.st, rows, &h, &pre, &mut NoEngram, &mut picks, &mut host, &mut time),
                        c => c[0].st.run(rows, &h, &pre, &mut NoEngram, &mut picks, &mut host, &mut time),
                    };
                    (out.unwrap_or_else(|e| panic!("{what}: {e}")), picks, host.guesses, host.asked)
                };
                let (got, picks, guesses, asked) = go(&mut cards, gone, &mut lot, &mut sent);
                cards.iter().for_each(|c| c.feed.wait().unwrap());
                runs += 1;
                for (l, g) in guesses.iter().enumerate() {
                    assert_eq!(g[..], picks[l * t * KE..][..t * KE], "{what}: the guess of layer {l}");
                    guessed += g.len();
                }
                // which experts did the layers have?
                let mut had = vec![None; chain::N * NEXPERTS];
                let mut clear = true;
                for l in 0..chain::N {
                    for (i, &e) in picks[l * t * KE..][..t * KE].iter().enumerate() {
                        let there = asked[l].as_ref().is_none_or(|a| a.1[i] == 0);
                        let at = l * NEXPERTS + e as usize;
                        clear &= *had[at].get_or_insert(there) == there; // it may come between the reads of two rows
                        assert!(there || !here(l, e as usize), "{what}: layer {l} did not have expert {e}");
                        arrived += (there && !here(l, e as usize)) as usize;
                    }
                }
                if !clear {
                    skipped += 1;
                    continue;
                }
                set(&mut cards, &|l, e| had[l * NEXPERTS + e] == Some(true));
                cards.iter_mut().for_each(|c| c.st.first = sent + 1);
                let before = sent;
                let (want, p2, _, asked2) = go(&mut cards, Vec::new(), &mut lot, &mut sent);
                assert_eq!(before, sent);
                let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                if p2 != picks || asked != asked2 || !same(&got.h, &want.h) || !same(&got.pre, &want.pre) {
                    bad.push(what);
                }
                compared += 1;
            }
        }
    }
    println!("{runs} windows, {sent} copies, {arrived} picks of experts that came in time, {guessed} guesses; {compared} windows compared, {skipped} not, {} wrong", bad.len());
    assert!(bad.is_empty(), "{:?}", &bad[..bad.len().min(20)]);
    assert!(arrived > runs / 4 && skipped < runs / 10, "the case must occur");
}

#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn experts_may_come_while_a_window_runs() {
    experts_come(None);
}

#[test]
#[ignore = "needs two cards (0 and DSRS_SECOND, else 1), the model and a dump from dsrs layer-dump; run with -- --ignored"]
fn experts_may_come_on_two_cards() {
    experts_come(Some(std::env::var("DSRS_SECOND").map_or(1, |v| v.parse().unwrap())));
}

/// The folder of the model's files.
fn gguf_dir() -> PathBuf {
    std::env::var_os("DSRS_GGUF").map(PathBuf::from).unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder"))
}
