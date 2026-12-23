//! `dsrs bench-xa`: benchmarks and quick checks of the xa expert kernels.
//!   bench-xa token --gguf <dir> --layers 20 --t 1,2,4 --floor 1696.6   token equivalent (shared | distinct), against the K1 kernels in the same command
//!   bench-xa table [--floor 1696.6]                                     per format: gate-up and down shapes, T = 1, 2
//!   bench-xa check                                                      xa against the K1 GEMV on random blocks (quick; the real tests are tests/xa.rs)
use crate::k1cli::{die, header, med3, ok, open_gguf, opt, opt_list, opt_num};
use ds_cuda::{synth, DevBuf, TokLayer, WFmt};
use std::ffi::c_void;

const I: usize = 2304;
const D: usize = 5120;
const GIB: f64 = (1u64 << 30) as f64;

pub fn run(args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("token") => token(&args[1..]),
        Some("table") => table(&args[1..]),
        Some("check") => check_all(&args[1..]),
        Some("probe") => probe(&args[1..]),
        _ => println!("bench-xa token|table|check   (see the top of xacli.rs)"),
    }
}

fn pool_for(f: WFmt, rows: usize, k: usize, min_bytes: f64, min_mats: usize) -> (DevBuf, usize, usize) {
    let mat = rows * f.row_bytes(k);
    let n = ((min_bytes / mat as f64).ceil() as usize).max(min_mats);
    let pool = ok(DevBuf::new(n * mat));
    let tmpl: Vec<Vec<u8>> = (0..4).map(|s| synth::matrix(f, rows, k, 11 + s)).collect();
    for i in 0..n {
        ok(pool.upload(i * mat, &tmpl[i % 4]));
    }
    (pool, n, mat)
}

fn table(args: &[String]) {
    header("bench-xa table");
    let floor: f64 = opt_num(args, "--floor", 1696.6);
    let fmts: Vec<WFmt> = match opt(args, "--fmt") {
        Some(s) => s.split(',').map(|f| WFmt::from_name(f).unwrap_or_else(|| die("unknown format"))).collect(),
        None => vec![WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS],
    };
    println!("per format, 6 experts per launch, synthetic random valid blocks, pool > 1.5 GB of distinct matrices; CUDA graph of 20 launches, 10 graphs per run, 3 runs, median");
    println!("K1 = fused GEMV of K1 (gate and up as 12 jobs, no SwiGLU; down as 6 jobs, no combine) at its default mapping; xa = gate+up+SwiGLU in one launch / down in one launch");
    println!("{:<8} {:<10} {:>2} {:>10} {:>8} {:>6} {:>10} {:>8} {:>6} {:>7}", "format", "shape", "T", "K1 us", "K1 GB/s", "ratio", "xa us", "xa GB/s", "ratio", "speedup");
    for &f in &fmts {
        for (kind_xa, kind_base, rows, k, nm, label) in [(0, 2, I, D, 12usize, "gate-up"), (1, 3, D, I, 6usize, "down")] {
            let (pool, n, mat) = pool_for(f, rows, k, opt_num(args, "--pool-mb", 1500.0f64) * 1e6, nm * 2);
            let jpl = if kind_xa == 0 { 6 } else { 6 };
            for nt in [1usize, 2] {
                let mut rng = synth::Rng::new(5);
                let xs: Vec<f32> = (0..jpl * nt * k).map(|_| rng.unit()).collect();
                let x = ok(DevBuf::from_slice(&xs));
                let out = ok(DevBuf::new(2 * jpl * nt * rows * 4));
                let bytes = (nm * mat) as f64;
                let tb = med3(|| ok(ds_cuda::xa::bench_pool(kind_base, f, &pool, n, mat, rows, k, nt, jpl, &x, &out)));
                let tx = med3(|| ok(ds_cuda::xa::bench_pool(kind_xa, f, &pool, n, mat, rows, k, nt, jpl, &x, &out)));
                let gb = bytes / 1e6 / tb;
                let gx = bytes / 1e6 / tx;
                println!("{:<8} {:<10} {:>2} {:>10.2} {:>8.1} {:>6.3} {:>10.2} {:>8.1} {:>6.3} {:>7.2}", f.name(), label, nt, tb * 1000.0, gb, gb / floor, tx * 1000.0, gx, gx / floor, tb / tx);
            }
        }
    }
}


fn token(args: &[String]) {
    header("bench-xa token");
    let n_layers: usize = opt_num(args, "--layers", 20);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4");
    let iters: usize = opt_num(args, "--iters", 200);
    let floor: f64 = opt_num(args, "--floor", 1696.6);
    let no_base = args.iter().any(|a| a == "--no-base");
    let tmax = *ts.iter().max().unwrap();
    let per_layer = (6 * tmax.max(2)).max(12);
    let set = load_experts(args, n_layers, per_layer);
    println!("{}", set.source);
    println!(
        "token equivalent = {n_layers} layers x 6 experts (gate+up, SwiGLU, down, combine), {:.1} MB of weights; floor {floor} GB/s = {:.3} ms; sustained, {iters} graphs back to back, 3 runs, median; GB/s counts original GGUF bytes",
        set.bytes_per_token as f64 / 1e6,
        set.bytes_per_token as f64 / 1e6 / floor
    );
    println!("{:>8} {:>2} {:>10} {:>9} {:>6} {:>10} {:>9} {:>6} {:>8}", "mode", "T", "xa ms", "xa GB/s", "ratio", "K1 ms", "K1 GB/s", "ratio", "xa / K1");
    for distinct in [false, true] {
        let n_var = per_layer / 6;
        let sel: Vec<TokLayer> = set.layers.clone();
        let _ = n_var;
        for &t in &ts {
            if distinct && t > 5 {
                continue;
            }
            let ms = med3(|| ok(ds_cuda::xa::bench_token(&sel, n_layers, t, iters, distinct)));
            let by = set.bytes_per_token as f64 * if distinct { t as f64 } else { 1.0 };
            let g = by / 1e6 / ms;
            let (bms, bg, br) = if no_base {
                (0.0, 0.0, 0.0)
            } else {
                let b = med3(|| ok(ds_cuda::bench_token_sustained(&sel, n_layers, t, iters, distinct)));
                (b, by / 1e6 / b, by / 1e6 / b / floor)
            };
            println!("{:>8} {:>2} {:>10.3} {:>9.1} {:>6.3} {:>10.3} {:>9.1} {:>6.3} {:>8.3}", if distinct { "distinct" } else { "shared" }, t, ms, g, g / floor, bms, bg, br, ms / bms);
        }
    }
}

/// Quick comparison of xa gate+up+swiglu with the K1 GEMV (both run on the GPU; the real test against ds-quant is tests/xa.rs).
fn check(args: &[String]) {
    let f = WFmt::from_name(opt(args, "--fmt").unwrap_or("IQ1_M")).unwrap();
    let nt: usize = opt_num(args, "--nt", 1);
    let rows = I;
    let gate = synth::matrix(f, rows, D, 1);
    let up = synth::matrix(f, rows, D, 2);
    let mut rng = synth::Rng::new(9);
    let xs: Vec<f32> = (0..nt * D).map(|_| rng.unit()).collect();
    let x = ok(DevBuf::from_slice(&xs));
    let dg = ok(DevBuf::from_slice(&gate));
    let du = ok(DevBuf::from_slice(&up));
    let yg = ok(DevBuf::new(nt * rows * 4));
    let yu = ok(DevBuf::new(nt * rows * 4));
    ok(ds_cuda::gemv(f, None, &[ds_cuda::GemvJob { w: dg.ptr(), x: x.ptr() as *const f32, y: yg.ptr() as *mut f32 }], rows, D, nt));
    ok(ds_cuda::gemv(f, None, &[ds_cuda::GemvJob { w: du.ptr(), x: x.ptr() as *const f32, y: yu.ptr() as *mut f32 }], rows, D, nt));
    let h = ok(DevBuf::new(nt * rows * 4));
    ok(ds_cuda::xa::gu(f, &[ds_cuda::xa::XaGuJob { gate: dg.ptr(), up: du.ptr(), xr: 0, pad: 0, h: h.ptr() as *mut f32, pf: std::ptr::null(), pf_bytes: 0 }], nt, rows, D, &x, nt));
    let (mut a, mut b, mut c) = (vec![0f32; nt * rows], vec![0f32; nt * rows], vec![0f32; nt * rows]);
    ok(yg.download(0, &mut a));
    ok(yu.download(0, &mut b));
    ok(h.download(0, &mut c));
    let mut worst = 0f64;
    let mut scale = 0f64;
    for i in 0..nt * rows {
        let r = a[i] as f64 / (1.0 + (-(a[i] as f64)).exp()) * b[i] as f64;
        scale = scale.max(r.abs());
        worst = worst.max((r - c[i] as f64).abs());
    }
    println!("{} nt {nt}: max |xa - ref| = {worst:.3e}, max |ref| = {scale:.3e}, first {:?} vs {:?}", f.name(), &c[..3], &a[..3]);
}

fn check_down(f: WFmt, nt: usize) {
    let (rows, k) = (D, I);
    let w = synth::matrix(f, rows, k, 3);
    let mut rng = synth::Rng::new(19);
    let hs: Vec<f32> = (0..nt * k).map(|_| rng.unit()).collect();
    let hin = ok(DevBuf::from_slice(&hs));
    let dw = ok(DevBuf::from_slice(&w));
    let yr = ok(DevBuf::new(nt * rows * 4));
    ok(ds_cuda::gemv(f, None, &[ds_cuda::GemvJob { w: dw.ptr(), x: hin.ptr() as *const f32, y: yr.ptr() as *mut f32 }], rows, k, nt));
    let y = ok(DevBuf::new(nt * rows * 4));
    ok(ds_cuda::xa::down(f, &[ds_cuda::xa::XaDownJob { w: dw.ptr(), hr: 0, pad: 0, y: y.ptr() as *mut f32 }], nt, rows, k, &hin, nt));
    let (mut a, mut c) = (vec![0f32; nt * rows], vec![0f32; nt * rows]);
    ok(yr.download(0, &mut a));
    ok(y.download(0, &mut c));
    let worst = a.iter().zip(&c).map(|(a, c)| (*a as f64 - *c as f64).abs()).fold(0.0, f64::max);
    let scale = a.iter().map(|a| (*a as f64).abs()).fold(0.0, f64::max);
    println!("down {} nt {nt}: max |xa - ref| = {worst:.3e}, max |ref| = {scale:.3e}", f.name());
}

pub fn check_all(args: &[String]) {
    let _ = args;
    for f in [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS] {
        for nt in [1, 2] {
            check(&["--fmt".into(), f.name().into(), "--nt".into(), nt.to_string()]);
            check_down(f, nt);
        }
    }
}

// ---- copied from k1cli.rs (private there) ----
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


pub fn probe(args: &[String]) {
    header("bench-xa probe");
    let floor: f64 = opt_num(args, "--floor", 1696.6);
    let f = WFmt::IQ1M;
    let (pool, n, mat) = pool_for(f, I, D, 1.5e9, 24);
    for v in [0, 1, 2] {
        let ms = med3(|| ok(ds_cuda::xa::bench_probe(v, &pool, n, mat, I, D, 6)));
        let by = (12 * mat) as f64;
        println!("probe variant {v}: {:.2} us, {:.1} GB/s, ratio {:.3}", ms * 1000.0, by / 1e6 / ms, by / 1e6 / ms / floor);
    }
}
