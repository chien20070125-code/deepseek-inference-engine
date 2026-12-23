//! `dsrs bench-chain`: one decode window of a synthetic stage (real shapes, random valid weights, synthetic KV),
//! whole stage vs weight products alone, CUDA graph vs stream launches, sustained vs one window every P ms.
//! The small kernels are TIMING STAND-INS (see crates/ds-cuda/kernels/chain.cu).

use crate::k1cli::{die, median, ok, opt, opt_list, opt_num};
use ds_cuda::chain::{launch_cost, ChainMode, ChainPart, ChainStage};

fn help() {
    println!("dsrs bench-chain [--layers 20] [--first-layer 0] [--t 1,2] [--kv 1500,100000] [--runs 5] [--iters 50]");
    println!("                 [--period 8] [--bursts 60] [--floor 1696.6] [--no-engram] [--seed 1]");
    println!("  --layers / --first-layer: the stage (20 layers from 0 = main PC; 10 from 20 or 30 = a worker card)");
    println!("  --kv: tokens already in the KV memory; every number is the median of --runs runs");
}

pub fn run(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return help();
    }
    let layers: usize = opt_num(args, "--layers", 20);
    let first: usize = opt_num(args, "--first-layer", 0);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2");
    let kvs: Vec<usize> = opt_list(args, "--kv", "1500,100000");
    let runs: usize = opt_num(args, "--runs", 5);
    let iters: usize = opt_num(args, "--iters", 50);
    let period: f64 = opt_num(args, "--period", 8.0);
    let bursts: usize = opt_num(args, "--bursts", 60);
    let floor: f64 = opt_num(args, "--floor", 1696.6);
    let seed: u64 = opt_num(args, "--seed", 1);
    let engram = !args.iter().any(|a| a == "--no-engram");
    if first + layers > 40 || layers == 0 {
        die("--first-layer + --layers must be <= 40");
    }
    let d = ok(ds_cuda::device_info(0));
    let used = d.total_mib - d.free_mib;
    println!("bench-chain | gpu: {} | {} MiB total, {} MiB in use before the run", d.name, d.total_mib, used);
    if used > 6000 && std::env::var("DSRS_ALLOW_BUSY_GPU").is_err() {
        die("more than 6000 MiB of VRAM in use (another program may have loaded a model): not benchmarking");
    }
    println!("stage: layers {}..{} ({} layers), engram {}, floor {:.1} GB/s; {} runs per number, median;", first, first + layers - 1, layers, engram, floor, runs);
    println!("sustained = {iters} windows back to back per run (ms per window); P{period} = one window every {period} ms, {bursts} windows per run, median per run");
    println!("TIMING STAND-INS: kernels do the real work on the real sizes; no CPU reference of the whole layer yet");



    if let Some(part) = opt(args, "--soak") {
        // reviewer check: one config, one part, sustained windows for a long time; prints ms per window every ~0.5 s
        let part = match part { "whole" => ChainPart::Whole, "products" => ChainPart::Products, _ => ChainPart::Small };
        let secs: f64 = opt_num(args, "--secs", 8.0);
        let st = ok(ChainStage::new(layers, first, ts[0], kvs[0], engram, None, seed));
        let t0 = std::time::Instant::now();
        let mut v = Vec::new();
        while t0.elapsed().as_secs_f64() < secs {
            let ms = ok(st.bench_sustained(part, ChainMode::Graph, 100));
            v.push(ms);
        }
        let line: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
        println!("soak {:?}: {} runs of 100 windows: {}", opt(args, "--soak"), v.len(), line.join(" "));
        return;
    }
    if args.iter().any(|a| a == "--check-state") {
        // reviewer check: do the benchmark windows (h is not reset between windows) stay finite and on the normal paths?
        for &t in &ts {
            for &kv in &kvs {
                let st = ok(ChainStage::new(layers, first, t, kv, engram, None, seed));
                let p0 = ok(st.probe());
                println!("state T={t} KV={kv}: after create: nonfinite {} max|h| {:.3e} rms {:.3e} overflow {}", p0[0], p0[1], p0[2], p0[3]);
                let _ = ok(st.run_once(ChainMode::Graph));
                let pp = ok(st.probe());
                println!("  coverage after one window: attention chunks with weight (t0, head 0, last layer) {} (16 rows each); finite index scores (last index source) {}; strictly increasing picks of the last in-stage index source {}", pp[4], pp[5], pp[6]);
                let mut total = 0;
                for step in 0..6 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..(if step < 3 { 1 } else { 10 }) {
                        ok(st.bench_sustained(ChainPart::Whole, ChainMode::Graph, 50));
                        total += 55;
                    }
                    let p = ok(st.probe());
                    println!("  after {total:>5} windows: nonfinite {} max|h| {:.3e} rms {:.3e} overflow {}  ({:.2}s wall)", p[0], p[1], p[2], p[3], t0.elapsed().as_secs_f64());
                }
            }
        }
        return;
    }

    // launch cost of an empty kernel
    for &(mode, name) in &[(ChainMode::Graph, "graph"), (ChainMode::Stream, "stream")] {
        let us = median((0..runs).map(|_| ok(launch_cost(300, mode, 20)) * 1000.0).collect());
        println!("empty kernel, 300 dependent launches, {name}: {us:.2} us per launch");
    }

    println!();
    println!(
        "{:>2} {:>7} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} | {:>7} {:>7} {:>6} {:>8} {:>6}",
        "T", "KV", "whole G", "whole S", "prod G", "small G", "whole G", "whole S", "prod G", "small G", "small", "small", "launch", "/layer", "prod", "floor", "whole"
    );
    println!(
        "{:>2} {:>7} | {:>35} | {:>35} | {:>8} {:>8} | {:>7} {:>7} {:>6} {:>8} {:>6}",
        "", "tokens", "sustained ms", format!("P{period} ms (GPU time per window)"), "=W-P sus", format!("=W-P P{period}"), "total", "avg", "/layer", "ms", "/floor"
    );
    for &t in &ts {
        for &kv in &kvs {
            let st = ok(ChainStage::new(layers, first, t, kv, engram, None, seed));
            let info = ok(st.info());
            let sus = |part, mode| median((0..runs).map(|_| ok(st.bench_sustained(part, mode, iters))).collect());
            let bur = |part, mode| median((0..runs).map(|_| median(ok(st.bench_bursty(part, mode, period, bursts)))).collect());
            let wg = sus(ChainPart::Whole, ChainMode::Graph);
            let ws = sus(ChainPart::Whole, ChainMode::Stream);
            let pg = sus(ChainPart::Products, ChainMode::Graph);
            let sg = sus(ChainPart::Small, ChainMode::Graph);
            let bwg = bur(ChainPart::Whole, ChainMode::Graph);
            let bws = bur(ChainPart::Whole, ChainMode::Stream);
            let bpg = bur(ChainPart::Products, ChainMode::Graph);
            let bsg = bur(ChainPart::Small, ChainMode::Graph);
            let bytes = info.bytes_products + info.bytes_small_weights + info.bytes_kv;
            let floor_ms = bytes / floor / 1e6;
            let info2 = ok(st.info());
            println!(
                "{:>2} {:>7} | {:>8.3} {:>8.3} {:>8.3} {:>8.3} | {:>8.3} {:>8.3} {:>8.3} {:>8.3} | {:>8.3} {:>8.3} | {:>7} {:>7.2} {:>6.2} {:>8.3} {:>6.2}{}",
                t,
                kv,
                wg,
                ws,
                pg,
                sg,
                bwg,
                bws,
                bpg,
                bsg,
                wg - pg,
                bwg - bpg,
                info.launches_total,
                info.launches_total as f64 / layers as f64,
                info.launches_products as f64 / layers as f64,
                floor_ms,
                wg / floor_ms,
                if info2.topk_overflow > 0 { "  (top-k overflow: approximate)" } else { "" }
            );
            let per_layer: Vec<String> = info.launches_layer[..layers].iter().map(|x| x.to_string()).collect();
            println!(
                "      bytes MB: products {:.1} (experts {:.1}), small-kernel weights {:.1}, KV {:.1}; floor of products {:.3} ms, of small-kernel bytes {:.3} ms; launches per layer [{}]; compressed rows (src 2,8,14,20) {:?}",
                info.bytes_products / 1e6,
                info.bytes_expert / 1e6,
                info.bytes_small_weights / 1e6,
                info.bytes_kv / 1e6,
                info.bytes_products / floor / 1e6,
                (info.bytes_small_weights + info.bytes_kv) / floor / 1e6,
                per_layer.join(" "),
                info.n_comp
            );
            let small_launches = info.launches_total - info.launches_products;
            println!(
                "      small launches {} per window: (whole G - prod G) / small launches = {:.2} us; stream - graph = {:.3} ms sustained, {:.3} ms P{}",
                small_launches,
                (wg - pg) * 1000.0 / small_launches as f64,
                ws - wg,
                bws - bwg,
                period
            );
            // reviewer: whole and products measured in ALTERNATING order inside the same run (so clock / power drift and
            // heat cancel), W-P taken per pair, median of the pairs; sustained and one window every `period` ms
            {
                let (mut ds, mut db, mut ws_, mut ps_, mut wb_, mut pb_) = (vec![], vec![], vec![], vec![], vec![], vec![]);
                for i in 0..runs {
                    let (w, p, wb, pb);
                    if i % 2 == 0 {
                        w = ok(st.bench_sustained(ChainPart::Whole, ChainMode::Graph, iters));
                        p = ok(st.bench_sustained(ChainPart::Products, ChainMode::Graph, iters));
                        wb = median(ok(st.bench_bursty(ChainPart::Whole, ChainMode::Graph, period, bursts)));
                        pb = median(ok(st.bench_bursty(ChainPart::Products, ChainMode::Graph, period, bursts)));
                    } else {
                        p = ok(st.bench_sustained(ChainPart::Products, ChainMode::Graph, iters));
                        w = ok(st.bench_sustained(ChainPart::Whole, ChainMode::Graph, iters));
                        pb = median(ok(st.bench_bursty(ChainPart::Products, ChainMode::Graph, period, bursts)));
                        wb = median(ok(st.bench_bursty(ChainPart::Whole, ChainMode::Graph, period, bursts)));
                    }
                    ds.push(w - p); db.push(wb - pb);
                    ws_.push(w); ps_.push(p); wb_.push(wb); pb_.push(pb);
                }
                let (sa, sb_) = (ds.iter().cloned().fold(f64::MAX, f64::min), ds.iter().cloned().fold(0.0, f64::max));
                let (ba, bb) = (db.iter().cloned().fold(f64::MAX, f64::min), db.iter().cloned().fold(0.0, f64::max));
                println!(
                    "      INTERLEAVED pairs (W,P alternate; {} pairs, median, [min..max]): W-P sustained {:.3} [{:.3}..{:.3}] (W {:.3}, P {:.3}); W-P P{} {:.3} [{:.3}..{:.3}] (W {:.3}, P {:.3})",
                    runs, median(ds), sa, sb_, median(ws_), median(ps_), period, median(db), ba, bb, median(wb_), median(pb_)
                );
            }
            if opt(args, "--verbose").is_some() {
                println!("      {:?}", info);
            }
        }
    }
}
