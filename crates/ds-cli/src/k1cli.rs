//! Benchmarks: memory floor, fused GEMV, token equivalent of the expert part, expert misses.
//! Every number is the median of 3 runs.

use ds_cuda::{synth, DevBuf, TokLayer, WFmt, GEMV_VARIANTS};
use std::ffi::c_void;

const I: usize = 2304; // expert inner size (rows of gate / up, K of down)
const D: usize = 5120; // model width
const GIB: f64 = (1u64 << 30) as f64;

pub(crate) fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}
pub(crate) fn opt_num<T: std::str::FromStr>(args: &[String], name: &str, def: T) -> T {
    opt(args, name).map(|s| s.parse().unwrap_or_else(|_| die(&format!("bad value for {name}: {s}")))).unwrap_or(def)
}
pub(crate) fn opt_list<T: std::str::FromStr>(args: &[String], name: &str, def: &str) -> Vec<T> {
    opt(args, name).unwrap_or(def).split(',').map(|s| s.trim().parse().unwrap_or_else(|_| die(&format!("bad list for {name}")))).collect()
}
pub(crate) fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2)
}
pub(crate) fn ok<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
    r.unwrap_or_else(|e| die(&e.to_string()))
}

pub(crate) fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f64 * p).round() as usize]
}
pub(crate) fn med3<F: FnMut() -> f64>(mut f: F) -> f64 {
    median((0..3).map(|_| f()).collect())
}

/// Prints the card and refuses to run when more than 4000 MiB are in use (a model is loaded).
pub(crate) fn header(what: &str) {
    let d = ok(ds_cuda::device_info(0));
    let used = d.total_mib - d.free_mib;
    println!("{what} | gpu: {} | {} MiB total, {} MiB in use", d.name, d.total_mib, used);
    if used > 4000 && std::env::var("DSRS_ALLOW_BUSY_GPU").is_err() {
        die("more than 4000 MiB of VRAM in use (a model may be loaded): not benchmarking");
    }
}

/// Median-of-3 read bandwidth over 4 GiB (best of the two read kernels), GB/s.
pub(crate) fn floor_gbps(args: &[String]) -> f64 {
    if let Some(f) = opt(args, "--floor") {
        return f.parse().unwrap_or_else(|_| die("bad --floor"));
    }
    let bytes = 4u64 << 30;
    let a = med3(|| ok(ds_cuda::bench_membw(bytes, 0, 16, 10)));
    let b = med3(|| ok(ds_cuda::bench_membw(bytes, 1, 64, 10)));
    let f = bytes as f64 / 1e6 / a.min(b);
    println!("floor (measured now, 4 GiB read, median of 3): {f:.1} GB/s");
    f
}

pub fn bench_membw(args: &[String]) {
    header("bench-membw");
    let gib: u64 = opt_num(args, "--gib", 4);
    let bytes = gib << 30;
    let iters = 10;
    println!("VRAM read bandwidth over {gib} GiB ({:.2} GB), {iters} passes per run after a warm-up, 3 runs, median; GB/s = 1e9 bytes/s", bytes as f64 / 1e9);
    println!("{:<44} {:>10} {:>10}", "kernel", "ms/pass", "GB/s");
    let mut best = 0.0f64;
    for &bps in &[2, 4, 8, 16] {
        let ms = med3(|| ok(ds_cuda::bench_membw(bytes, 0, bps, iters)));
        let g = bytes as f64 / 1e6 / ms;
        best = best.max(g);
        println!("{:<44} {:>10.3} {:>10.1}", format!("read uint4 grid-stride, {bps} blocks x 512 / SM"), ms, g);
    }
    for &(var, desc) in &[(3, "1 load, 512 thr"), (4, "2 loads, 512 thr"), (1, "4 loads, 512 thr"), (5, "8 loads, 512 thr"), (6, "4 loads, 256 thr"), (7, "4 loads, 1024 thr")] {
        for &kib in &[64, 256, 1024] {
            let ms = med3(|| ok(ds_cuda::bench_membw(bytes, var, kib, iters)));
            let g = bytes as f64 / 1e6 / ms;
            best = best.max(g);
            println!("{:<44} {:>10.3} {:>10.1}", format!("read chunk {kib} KiB/block, {desc}"), ms, g);
        }
    }
    for &(var, desc) in &[(8, "8 loads (ldcs), 256 thr"), (9, "2 loads (ldcs), 256 thr"), (10, "4 loads (ldcs), 1024 thr")] {
        for &bps in &[4, 8, 16, 32] {
            let ms = med3(|| ok(ds_cuda::bench_membw(bytes, var, bps, iters)));
            let g = bytes as f64 / 1e6 / ms;
            best = best.max(g);
            println!("{:<44} {:>10.3} {:>10.1}", format!("read grid-stride {desc}, {bps} blk/SM"), ms, g);
        }
    }
    let half = bytes / 2;
    let ms = med3(|| ok(ds_cuda::bench_membw(half, 2, 0, iters)));
    println!(
        "{:<44} {:>10.3} {:>10.1}  (copy size / time; read+write = {:.1})",
        format!("cudaMemcpy device->device {} GiB", gib as f64 / 2.0),
        ms,
        half as f64 / 1e6 / ms,
        2.0 * half as f64 / 1e6 / ms
    );
    println!("floor = best read: {best:.1} GB/s");
}

fn shapes() -> Vec<(usize, usize, usize, String)> {
    // rows, K, jobs per launch (as in a layer: gate+up of 6 experts = 12, down of 6 = 6), label
    vec![(I, D, 12, "2304x5120 (gate/up), 12 per launch".into()), (D, I, 6, "5120x2304 (down), 6 per launch".into())]
}

pub fn bench_gemv(args: &[String]) {
    header("bench-gemv");
    let fmts: Vec<WFmt> = opt(args, "--fmt")
        .map(|s| s.split(',').map(|f| WFmt::from_name(f).unwrap_or_else(|| die("unknown format"))).collect())
        .unwrap_or_else(|| WFmt::ALL.to_vec());
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4,8,16");
    let pool_gb: f64 = opt_num(args, "--pool-gb", 1.5);
    let n_launch: usize = opt_num(args, "--launches", 100);
    let shapes = match opt(args, "--shapes") {
        Some(s) => s.split(',').map(|s| s.split('x').map(|v| v.parse().unwrap_or_else(|_| die("--shapes rows x K x jobs, ..."))).collect::<Vec<usize>>()).map(|v| (v[0], v[1], v[2], String::new())).collect(),
        None => shapes(),
    };
    let floor = floor_gbps(args);
    println!("fused decode GEMV from VRAM; pool of distinct matrices > {pool_gb} GB taken in turn (no L2 reuse);");
    println!("{n_launch} launches per run, 3 runs, median; GB/s = weight bytes read / time; ratio = best / floor {floor:.1}");
    let tmax = *ts.iter().max().unwrap();
    for &f in &fmts {
        let names: Vec<_> = (0..GEMV_VARIANTS.len()).map(|v| ds_cuda::gemv_variant_name(f, v)).collect();
        println!("{:<8} {:<36} {:>3} {} {:>10} {:>6} {:>8}", "format", "shape", "T", names.iter().map(|v| format!("{v:>10}")).collect::<Vec<_>>().join(" "), "best", "ratio", "us/mat");
        for (rows, k, jpl, label) in &shapes {
            let (&rows, &k, &jpl) = (rows, k, jpl);
            let label = if label.is_empty() { format!("{rows}x{k}, {jpl} per launch") } else { label.clone() };
            let mat = rows * f.row_bytes(k);
            let n_mats = ((pool_gb * 1e9 / mat as f64).ceil() as usize).max(jpl * 2);
            let pool = ok(DevBuf::new(n_mats * mat));
            let tmpl: Vec<Vec<u8>> = (0..4).map(|s| synth::matrix(f, rows, k, 11 + s)).collect();
            for i in 0..n_mats {
                ok(pool.upload(i * mat, &tmpl[i % 4]));
            }
            let mut rng = synth::Rng::new(5);
            let xs: Vec<f32> = (0..tmax * k).map(|_| rng.unit()).collect();
            let x = ok(DevBuf::from_slice(&xs));
            let y = ok(DevBuf::new(jpl * tmax * rows * 4));
            for &t in &ts {
                let mut line = format!("{:<8} {:<36} {:>3}", f.name(), label, t);
                let mut best = (0.0f64, 0usize, 0.0f64);
                for v in 0..GEMV_VARIANTS.len() {
                    let ms = med3(|| ok(ds_cuda::bench_gemv(f, v, &pool, n_mats, mat, rows, k, t, jpl, n_launch, &x, &y)));
                    let g = (jpl * mat) as f64 / 1e6 / ms;
                    if g > best.0 {
                        best = (g, v, ms * 1000.0 / jpl as f64);
                    }
                    line += &format!(" {:>10.1}", g);
                }
                line += &format!(" {:>10} {:>6.3} {:>8.2}", names[best.1], best.0 / floor, best.2);
                println!("{line}");
            }
        }
    }
    println!("(default mapping used by the engine for variant=auto: see dsc_gemv_pick; override DSRS_GEMV_VARIANT)");
}

/// (gate/up, down) formats per layer for synthetic runs: the real model's mix.
fn synthetic_layer_formats(n: usize) -> Vec<(WFmt, WFmt)> {
    use WFmt::*;
    let mix = [(IQ1M, IQ1M, 14), (IQ1M, IQ2XXS, 2), (IQ2XXS, IQ1M, 9), (IQ2XXS, IQ2XXS, 5), (IQ2XXS, IQ2XS, 3), (IQ2XS, IQ1M, 5), (IQ2XS, IQ2XXS, 1), (IQ2XS, IQ2XS, 1)];
    let mut v = Vec::new();
    for (a, b, c) in mix {
        for _ in 0..c {
            v.push((a, b));
        }
    }
    // interleave so a short run (--layers < 40) still sees a mix
    let mut out = Vec::new();
    let mut i = 0;
    while out.len() < n {
        out.push(v[(i * 7) % v.len()]);
        i += 1;
    }
    out
}

struct ExpertSet {
    _bufs: Vec<DevBuf>,
    layers: Vec<TokLayer>, // n_var * n_layers
    bytes_per_token: usize,
    source: String,
}

fn ggml_fmt(t: &ds_gguf::TensorInfo) -> WFmt {
    WFmt::from_ggml(t.ty.id()).unwrap_or_else(|| die(&format!("{}: format {} not supported by the GEMV", t.name, t.ty.name())))
}

/// Loads `per_layer` distinct experts for each of `n_layers` layers into VRAM.
fn load_experts(args: &[String], n_layers: usize, per_layer: usize) -> ExpertSet {
    let n_var = per_layer / 6;
    let force: Option<WFmt> = opt(args, "--fmt").map(|s| WFmt::from_name(s).unwrap_or_else(|| die("unknown --fmt")));
    let gguf = opt(args, "--gguf").map(open_gguf);
    let mut bufs = Vec::new();
    let mut per_layer_ptrs: Vec<Vec<[*const c_void; 3]>> = Vec::new();
    let mut fmts = Vec::new();
    let mut bytes_per_token = 0;
    let synth_fmts = synthetic_layer_formats(n_layers);
    let mut synth_cache: std::collections::HashMap<(WFmt, usize, usize, u64), Vec<u8>> = Default::default();
    for l in 0..n_layers {
        let (fg, fd, gate_t, up_t, down_t) = if let Some(set) = &gguf {
            let g = ok(set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight"))).clone();
            let u = ok(set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight"))).clone();
            let d = ok(set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight"))).clone();
            (ggml_fmt(&g), ggml_fmt(&d), Some(g), Some(u), Some(d))
        } else {
            let (a, b) = force.map(|f| (f, f)).unwrap_or(synth_fmts[l]);
            (a, b, None, None, None)
        };
        let gu = I * fg.row_bytes(D);
        let dn = D * fd.row_bytes(I);
        let stride = (2 * gu + dn + 255) & !255;
        let buf = ok(DevBuf::new(per_layer * stride));
        let mut ptrs = Vec::new();
        for j in 0..per_layer {
            let base = j * stride;
            if let (Some(set), Some(g), Some(u), Some(d)) = (&gguf, &gate_t, &up_t, &down_t) {
                let e = (j * 384 / per_layer) as u64;
                let mut tmp = vec![0u8; gu];
                ok(set.read_expert_into(g, e, &mut tmp));
                ok(buf.upload(base, &tmp));
                ok(set.read_expert_into(u, e, &mut tmp));
                ok(buf.upload(base + gu, &tmp));
                let mut td = vec![0u8; dn];
                ok(set.read_expert_into(d, e, &mut td));
                ok(buf.upload(base + 2 * gu, &td));
            } else {
                let s = (j % 2) as u64;
                for (off, f, rows, k, salt) in [(0, fg, I, D, 1u64), (gu, fg, I, D, 2), (2 * gu, fd, D, I, 3)] {
                    let m = synth_cache.entry((f, rows, k, s * 10 + salt)).or_insert_with(|| synth::matrix(f, rows, k, 100 + s * 10 + salt));
                    ok(buf.upload(base + off, m));
                }
            }
            ptrs.push([buf.at(base) as *const c_void, buf.at(base + gu) as *const c_void, buf.at(base + 2 * gu) as *const c_void]);
        }
        bytes_per_token += 6 * (2 * gu + dn);
        bufs.push(buf);
        per_layer_ptrs.push(ptrs);
        fmts.push((fg, fd));
    }
    let mut layers = Vec::new();
    for v in 0..n_var {
        for l in 0..n_layers {
            let mut tl = TokLayer { gate: [std::ptr::null(); 6], up: [std::ptr::null(); 6], down: [std::ptr::null(); 6], fmt_gu: fmts[l].0.id(), fmt_down: fmts[l].1.id() };
            for e in 0..6 {
                let p = per_layer_ptrs[l][v * 6 + e];
                tl.gate[e] = p[0];
                tl.up[e] = p[1];
                tl.down[e] = p[2];
            }
            layers.push(tl);
        }
    }
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    for (a, b) in &fmts {
        *counts.entry(format!("{}/{}", a.name(), b.name())).or_default() += 1;
    }
    let mix: Vec<String> = counts.iter().map(|(k, v)| format!("{k} x{v}")).collect();
    let source = format!(
        "{} experts: {} layers x {} distinct = {:.2} GiB in VRAM; layer formats (gate-up/down): {}",
        if gguf.is_some() { "REAL (ds-gguf)" } else { "synthetic random valid" },
        n_layers,
        per_layer,
        bufs.iter().map(|b| b.len()).sum::<usize>() as f64 / GIB,
        mix.join(", ")
    );
    ExpertSet { _bufs: bufs, layers, bytes_per_token, source }
}

pub(crate) fn open_gguf(dir: &str) -> ds_gguf::GgufSet {
    let p = std::path::Path::new(dir);
    let file = if p.is_dir() {
        let mut v: Vec<_> = ok(std::fs::read_dir(p))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|f| {
                let n = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.ends_with(".gguf") && n.contains("-00001-of-")
            })
            .collect();
        v.sort();
        v.into_iter().next().unwrap_or_else(|| die("no *-00001-of-*.gguf in --gguf dir"))
    } else {
        p.to_path_buf()
    };
    ok(ds_gguf::GgufSet::open(&file))
}

pub fn bench_token(args: &[String]) {
    header("bench-token");
    let n_layers: usize = opt_num(args, "--layers", 40);
    let distinct = args.iter().any(|a| a == "--distinct");
    let mut per_layer: usize = opt_num(args, "--per-layer", 12);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4");
    if distinct {
        let tmax = *ts.iter().max().unwrap();
        if tmax > 5 {
            die("--distinct supports T <= 5");
        }
        per_layer = per_layer.max(6 * tmax);
    }
    if per_layer < 12 || per_layer % 6 != 0 {
        die("--per-layer must be a multiple of 6 and >= 12 (two or more token-equivalent variants)");
    }
    let iters: usize = opt_num(args, "--iters", 200);
    let bursts: usize = opt_num(args, "--bursts", 100);
    let periods: Vec<f64> = opt_list(args, "--periods", "8,12");
    let floor = floor_gbps(args);
    let set = load_experts(args, n_layers, per_layer);
    println!("{}", set.source);
    let n_var = per_layer / 6;
    println!(
        "token equivalent = {n_layers} layers x 6 experts (gate+up 5120->2304, SwiGLU, down 2304->5120, combine), {:.1} MB of weights;",
        set.bytes_per_token as f64 / 1e6
    );
    if distinct {
        println!("--distinct: each of the T rows uses its own 6 experts per layer (T x the bytes per token equivalent, GB/s counts all of them); row r takes variant (v + r) mod {n_var}; {n_var} variants in turn (one CUDA graph each); reuse distance >= one whole token equivalent ({:.0} MB) >> L2", set.bytes_per_token as f64 / 1e6);
    } else {
        println!("T rows share the same 6 experts per layer; {n_var} variants in turn (one CUDA graph each), reuse distance {:.0} MB >> L2", set.bytes_per_token as f64 * (n_var - 1) as f64 / 1e6);
    }
    println!("sustained: {iters} graphs back to back per run; bursty: {bursts} bursts per run, one every P ms, GPU time per burst (events); 3 runs, median");
    let mut h = format!("{:>3} {:>12} {:>9} {:>6}", "T", "sustained ms", "GB/s", "ratio");
    for p in &periods {
        h += &format!(" {:>11} {:>11} {:>9}", format!("P{p} p50 ms"), format!("P{p} p90 ms"), "p50/sus");
    }
    println!("{h}");
    for &t in &ts {
        let ms = med3(|| ok(ds_cuda::bench_token_sustained(&set.layers, n_layers, t, iters, distinct)));
        let g = set.bytes_per_token as f64 * if distinct { t as f64 } else { 1.0 } / 1e6 / ms;
        let mut line = format!("{:>3} {:>12.3} {:>9.1} {:>6.3}", t, ms, g, g / floor);
        for &p in &periods {
            let mut p50 = Vec::new();
            let mut p90 = Vec::new();
            for _ in 0..3 {
                let v = ok(ds_cuda::bench_token_bursty(&set.layers, n_layers, t, p, bursts, distinct));
                p50.push(pct(&v, 0.5));
                p90.push(pct(&v, 0.9));
            }
            let a = median(p50);
            line += &format!(" {:>11.3} {:>11.3} {:>9.2}", a, median(p90), a / ms);
        }
        println!("{line}");
    }
}

pub fn bench_miss(args: &[String]) {
    header("bench-miss");
    let t: usize = opt_num(args, "--t", 1);
    let ms_list: Vec<usize> = opt_list(args, "--m", "1,2,4,8,16");
    let iters: usize = opt_num(args, "--iters", 50);
    let pool_n: usize = opt_num(args, "--pool", 48);
    let (tmpl, fg, fd, src) = if let Some(dir) = opt(args, "--gguf") {
        let set = open_gguf(dir);
        let l: usize = opt_num(args, "--layer", 0);
        let g = ok(set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight"))).clone();
        let u = ok(set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight"))).clone();
        let d = ok(set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight"))).clone();
        let (fg, fd) = (ggml_fmt(&g), ggml_fmt(&d));
        let gu = I * fg.row_bytes(D);
        let dn = D * fd.row_bytes(I);
        let mut v = vec![0u8; 2 * gu + dn];
        ok(set.read_expert_into(&g, 0, &mut v[..gu]));
        ok(set.read_expert_into(&u, 0, &mut v[gu..2 * gu]));
        ok(set.read_expert_into(&d, 0, &mut v[2 * gu..]));
        (v, fg, fd, format!("REAL expert 0 of layer {l}"))
    } else {
        let s = opt(args, "--fmt").unwrap_or("IQ1_M");
        let mut it = s.split('/');
        let fg = WFmt::from_name(it.next().unwrap()).unwrap_or_else(|| die("unknown --fmt"));
        let fd = it.next().map(|f| WFmt::from_name(f).unwrap_or_else(|| die("unknown --fmt"))).unwrap_or(fg);
        let mut v = synth::matrix(fg, I, D, 1);
        v.extend(synth::matrix(fg, I, D, 2));
        v.extend(synth::matrix(fd, D, I, 3));
        (v, fg, fd, "synthetic random valid expert".to_string())
    };
    let gu = I * fg.row_bytes(D);
    let dn = D * fd.row_bytes(I);
    let eb = tmpl.len();
    println!(
        "{src}: gate/up {} + down {}, {:.2} MB per expert; T = {t}; pool of {pool_n} distinct copies (no L2 reuse)",
        fg.name(),
        fd.name(),
        eb as f64 / 1e6
    );
    println!("ms for m experts of one layer (gate+up, SwiGLU, down, combine); {iters} iterations per run, 3 runs, median");
    println!("(a) in VRAM | (b) cudaMemcpyAsync page-locked RAM -> VRAM slot, kernels start per expert as its copy lands | (c) kernels read mapped page-locked RAM, automatic mapping | (d) same, staged R2 mapping (16-byte loads)");
    println!("{:>3} {:>9} {:>9} {:>9} {:>9} {:>11} {:>11} {:>11} {:>11} {:>14} {:>14} {:>14}", "m", "(a) ms", "(b) ms", "(c) ms", "(d) ms", "(a) ms/exp", "(b) ms/exp", "(c) ms/exp", "(d) ms/exp", "(b)-(a) /miss", "(c)-(a) /miss", "(d)-(a) /miss");
    for &m in &ms_list {
        let run = |way: i32| -> Option<f64> {
            let mut v = Vec::new();
            for _ in 0..3 {
                match ok(ds_cuda::bench_miss(&tmpl, gu, dn, fg, fd, way, m, t, pool_n, iters)) {
                    Some(x) => v.push(x),
                    None => return None,
                }
            }
            Some(median(v))
        };
        let a = run(0).unwrap();
        let b = run(1).unwrap();
        let c = run(2);
        let dd = run(3);
        let f = |x: Option<f64>, w: usize| x.map(|v| format!("{v:>w$.3}")).unwrap_or_else(|| format!("{:>w$}", "unsupp."));
        println!(
            "{:>3} {:>9.3} {:>9.3} {} {} {:>11.3} {:>11.3} {} {} {:>14.3} {} {}",
            m,
            a,
            b,
            f(c, 9),
            f(dd, 9),
            a / m as f64,
            b / m as f64,
            f(c.map(|c| c / m as f64), 11),
            f(dd.map(|c| c / m as f64), 11),
            (b - a) / m as f64,
            f(c.map(|c| (c - a) / m as f64), 14),
            f(dd.map(|c| (c - a) / m as f64), 14)
        );
    }
    if ok(ds_cuda::HostBuf::new(4096)).device_ptr().ok().flatten().is_none() {
        println!("(c) is not supported: this card cannot map host memory");
    }
}
