//! `dsrs bench-xc`: expert kernels on a re-laid-out (lossless) copy of the weights (work stream XC).

use crate::k1cli::{die, med3, ok, opt, opt_list, opt_num};
use ds_cuda::{synth, DevBuf, WFmt};

const I: usize = 2304;
const D: usize = 5120;

fn header(what: &str) {
    let d = ok(ds_cuda::device_info(0));
    let used = d.total_mib - d.free_mib;
    println!("{what} | gpu: {} | {} MiB total, {} MiB in use", d.name, d.total_mib, used);
    if used > 6000 && std::env::var("DSRS_ALLOW_BUSY_GPU").is_err() {
        die("more than 6000 MiB of VRAM in use (another program may have loaded a model): not benchmarking");
    }
}

pub fn run(args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("diag") => diag(&args[1..]),
        Some("gemv") => gemv(&args[1..]),
        Some("token") => token(&args[1..]),
        Some("probe") => {
            header("bench-xc probe");
            for (op, name) in [(0, "FFMA"), (1, "IDP4A"), (2, "IDP2A"), (3, "F2I+LOP"), (4, "PRMT"), (5, "IMAD"), (6, "IDP4A|PRMT"), (7, "IDP4A|FFMA"), (8, "PRMT|FFMA"), (9, "IMAD|PRMT"), (10, "LOPx3|FFMA")] {
                let g = med3(|| ok(ds_cuda::xc::probe(op, 4096)));
                println!("{name:<8} {g:>10.0} G lane-ops/s");
            }
        }
        _ => {
            println!("usage: dsrs bench-xc token [--gguf DIR] [--layers 20] [--t 1,2,4] [--ns 4,3] [--floor GB/s] [--iters 100] [--which k1,xc]");
            println!("       dsrs bench-xc gemv [--fmt F] [--t 1,2,4] [--r 1,2,4] [--ns 4,3] [--which k1,h16,q] [--floor GB/s]");
            println!("       dsrs bench-xc diag [--t 1,2,4] [--floor GB/s] | probe");
        }
    }
}

fn diag(args: &[String]) {
    header("bench-xc diag");
    let floor: f64 = opt_num(args, "--floor", 1696.8);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2");
    let n_launch: usize = opt_num(args, "--launches", 100);
    let f = WFmt::IQ1M;
    for (rows, k, jpl) in [(I, D, 12usize), (D, I, 6)] {
        let mat = rows * f.row_bytes(k);
        let n_mats = ((1.5e9 / mat as f64).ceil() as usize).max(jpl * 2);
        let pool = ok(DevBuf::new(n_mats * mat));
        let tmpl: Vec<Vec<u8>> = (0..4).map(|s| synth::matrix(f, rows, k, 11 + s)).collect();
        for i in 0..n_mats {
            ok(pool.upload(i * mat, &tmpl[i % 4]));
        }
        let mut rng = synth::Rng::new(5);
        let xs: Vec<f32> = (0..4 * k).map(|_| rng.unit()).collect();
        let x = ok(DevBuf::from_slice(&xs));
        let y = ok(DevBuf::new(jpl * 4 * rows * 4));
        for &t in &ts {
            let mut line = format!("IQ1_M {rows}x{k} T{t}:");
            let k1 = med3(|| ok(ds_cuda::xc::bench_diag(1, f, -1, &pool, n_mats, mat, rows, k, t, jpl, n_launch, &x, &y)));
            line += &format!(" K1auto {:.3}", (jpl * mat) as f64 / 1e6 / k1 / floor);
            for (v, name) in ["glob+i2f", "glob+magic", "smem+i2f", "smem+magic", "R2U2", "R2U4", "R1U4", "R4U2", "notab", "nox", "notab+nox", "loadonly"].iter().enumerate().filter(|(v, _)| *v == 1 || *v >= 8) {
                let ms = med3(|| ok(ds_cuda::xc::bench_diag(0, f, v as i32, &pool, n_mats, mat, rows, k, t, jpl, n_launch, &x, &y)));
                line += &format!(" | {name} {:.3}", (jpl * mat) as f64 / 1e6 / ms / floor);
            }
            println!("{line}");
        }
    }
    let _ = opt(args, "--x");
}

fn fmts_arg(args: &[String]) -> Vec<WFmt> {
    opt(args, "--fmt").map(|s| s.split(',').map(|f| WFmt::from_name(f).unwrap_or_else(|| die("unknown format"))).collect()).unwrap_or_else(|| vec![WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS])
}

/// GEMV micro-benchmark: K1 (auto mapping) against the XC kernels, pool > 1.5 GB, 100 launches, median of 3.
fn gemv(args: &[String]) {
    header("bench-xc gemv");
    let floor: f64 = opt_num(args, "--floor", 1696.8);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4");
    let rs: Vec<usize> = opt_list(args, "--r", "1,2,4");
    let n_launch: usize = opt_num(args, "--launches", 100);
    println!("ratio = GB/s of GGUF bytes / floor {floor}; pool > 1.5 GB; {n_launch} launches per run, median of 3 runs");
    for f in fmts_arg(args) {
        for (rows, k, jpl) in [(I, D, 12usize), (D, I, 6)] {
            let mat = rows * f.row_bytes(k);
            let n_mats = ((1.5e9 / mat as f64).ceil() as usize).max(jpl * 2);
            let pool = ok(DevBuf::new(n_mats * mat));
            let tmpl: Vec<Vec<u8>> = (0..4).map(|s| synth::matrix(f, rows, k, 11 + s)).collect();
            for i in 0..n_mats {
                ok(pool.upload(i * mat, &tmpl[i % 4]));
            }
            let mut rng = synth::Rng::new(5);
            let xs: Vec<f32> = (0..4 * k).map(|_| rng.unit()).collect();
            let x = ok(DevBuf::from_slice(&xs));
            let y = ok(DevBuf::new(jpl * 4 * rows * 4));
            // agreement check against K1 on the first two matrices, T = 2
            if opt(args, "--which").unwrap_or("k1,q").contains("h16") {
                let ya = ok(DevBuf::new(2 * 2 * rows * 4));
                let yb = ok(DevBuf::new(2 * 2 * rows * 4));
                let mk = |yb: &DevBuf| -> Vec<ds_cuda::GemvJob> { (0..2).map(|j| ds_cuda::GemvJob { w: pool.at(j * mat), x: x.ptr() as *const f32, y: yb.at(j * 2 * rows * 4) as *mut f32 }).collect() };
                ok(ds_cuda::gemv(f, None, &mk(&ya), rows, k, 2));
                for &r in &rs {
                    ok(ds_cuda::xc::gemv_gguf(f, r, &mk(&yb), rows, k, 2));
                    let mut va = vec![0f32; 4 * rows];
                    let mut vb = vec![0f32; 4 * rows];
                    ok(ya.download(0, &mut va));
                    ok(yb.download(0, &mut vb));
                    let scale = va.iter().map(|v| v.abs()).fold(0f32, f32::max);
                    let md = va.iter().zip(&vb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    if md > 1e-4 * scale {
                        die(&format!("h16 {} R{r} {rows}x{k}: max diff {md} against K1 (max |y| {scale})", f.name()));
                    }
                }
            }
            // XC pool (same matrices, converted) and the quantised x for both byte-plane counts
            let xpool = ok(DevBuf::new(n_mats * mat));
            let xt: Vec<Vec<u8>> = tmpl.iter().map(|m| { let mut o = vec![0u8; m.len()]; ds_cuda::xc::to_xc(f, m, rows, k, &mut o); o }).collect();
            for i in 0..n_mats {
                ok(xpool.upload(i * mat, &xt[i % 4]));
            }
            let nss: Vec<usize> = opt_list(args, "--ns", "4,3");
            let xqs: Vec<DevBuf> = nss.iter().map(|&ns| { let b = ok(DevBuf::new(4 * ds_cuda::xc::xq_row_bytes(k, ns))); ok(ds_cuda::xc::xq(x.ptr() as *const f32, k, 4, k, b.ptr(), ns)); b }).collect();
            {
                let ya = ok(DevBuf::new(2 * 2 * rows * 4));
                let yb = ok(DevBuf::new(2 * 2 * rows * 4));
                let mk = |yb: &DevBuf| -> Vec<ds_cuda::GemvJob> { (0..2).map(|j| ds_cuda::GemvJob { w: pool.at(j * mat), x: x.ptr() as *const f32, y: yb.at(j * 2 * rows * 4) as *mut f32 }).collect() };
                ok(ds_cuda::gemv(f, None, &mk(&ya), rows, k, 2));
                let mut va = vec![0f32; 4 * rows];
                ok(ya.download(0, &mut va));
                let scale = va.iter().map(|v| v.abs()).fold(0f32, f32::max);
                for (ni, &ns) in nss.iter().enumerate() {
                    for &r in &rs {
                        let jobs: Vec<ds_cuda::xc::XqJob> = (0..2).map(|j| ds_cuda::xc::XqJob { w: xpool.at(j * mat), xq: xqs[ni].ptr() as *const u8, y: yb.at(j * 2 * rows * 4) as *mut f32 }).collect();
                        ok(ds_cuda::xc::gemv_q(f, r, ns, false, &jobs, rows, k, 2));
                        let mut vb = vec![0f32; 4 * rows];
                        ok(yb.download(0, &mut vb));
                        let md = va.iter().zip(&vb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        if md > 1e-4 * scale && !args.iter().any(|a| a == "--nocheck") {
                            die(&format!("xq {} NS{ns} R{r} {rows}x{k}: max diff {md} against K1 (max |y| {scale})", f.name()));
                        }
                    }
                }
            }
            let which = opt(args, "--which").unwrap_or("k1,q");
            for &t in &ts {
                let mut line = format!("{:<8} {rows}x{k} T{t}:", f.name());
                if which.contains("k1") {
                    let k1 = med3(|| ok(ds_cuda::xc::bench_diag(1, f, -1, &pool, n_mats, mat, rows, k, t, jpl, n_launch, &x, &y)));
                    line += &format!(" K1 {:.3}", (jpl * mat) as f64 / 1e6 / k1 / floor);
                }
                if which.contains("h16") {
                    for &r in &rs {
                        let ms = med3(|| ok(ds_cuda::xc::bench_diag(2, f, r as i32, &pool, n_mats, mat, rows, k, t, jpl, n_launch, &x, &y)));
                        line += &format!(" | h16-gguf R{r} {:.3}", (jpl * mat) as f64 / 1e6 / ms / floor);
                    }
                }
                if which.contains('q') {
                    for (ni, &ns) in nss.iter().enumerate() {
                        for &r in &rs {
                            let ms = med3(|| ok(ds_cuda::xc::bench_q(f, r, ns, args.iter().any(|a| a == "--swiglu") && rows == I, &xpool, n_mats, mat, rows, k, t, jpl, n_launch, &xqs[ni], &y)));
                            line += &format!(" | q NS{ns} R{r} {:.3}", (jpl * mat) as f64 / 1e6 / ms / floor);
                        }
                    }
                }
                println!("{line}");
            }
        }
    }
}

/// (gate/up, down) formats per synthetic layer: the real model's mix (same list as bench-token).
fn synthetic_layer_formats(n: usize) -> Vec<(WFmt, WFmt)> {
    use WFmt::*;
    let mix = [(IQ1M, IQ1M, 14), (IQ1M, IQ2XXS, 2), (IQ2XXS, IQ1M, 9), (IQ2XXS, IQ2XXS, 5), (IQ2XXS, IQ2XS, 3), (IQ2XS, IQ1M, 5), (IQ2XS, IQ2XXS, 1), (IQ2XS, IQ2XS, 1)];
    let mut v = Vec::new();
    for (a, b, c) in mix {
        for _ in 0..c {
            v.push((a, b));
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while out.len() < n {
        out.push(v[(i * 7) % v.len()]);
        i += 1;
    }
    out
}

struct TwoSets {
    _bufs: Vec<DevBuf>,
    k1: Vec<ds_cuda::TokLayer>,
    xc: Vec<ds_cuda::TokLayer>,
    bytes_per_token: usize,
    conv_ms: Vec<(String, f64, f64)>, // (format pair, ms per expert with `threads` CPU threads, ms per expert 1 thread)
    source: String,
}

/// Loads `per_layer` experts per layer twice: GGUF bytes (for K1) and the XC copy (converted on the CPU here).
fn load_two(args: &[String], n_layers: usize, per_layer: usize, threads: usize, want_k1: bool) -> TwoSets {
    let gguf = opt(args, "--gguf").map(crate::k1cli::open_gguf);
    let synth_fmts = synthetic_layer_formats(n_layers);
    let mut bufs = Vec::new();
    let mut k1p: Vec<Vec<[*const std::ffi::c_void; 6]>> = Vec::new();
    let mut fmts = Vec::new();
    let mut bytes_per_token = 0;
    let mut conv: std::collections::BTreeMap<String, (f64, f64, usize)> = Default::default();
    let mut cache: std::collections::HashMap<(WFmt, usize, usize, u64), Vec<u8>> = Default::default();
    for l in 0..n_layers {
        let (fg, fd, tens) = if let Some(set) = &gguf {
            let g = ok(set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight"))).clone();
            let u = ok(set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight"))).clone();
            let d = ok(set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight"))).clone();
            let f = |t: &ds_gguf::TensorInfo| WFmt::from_ggml(t.ty.id()).unwrap_or_else(|| die(&format!("{}: format {} not supported", t.name, t.ty.name())));
            (f(&g), f(&d), Some((g, u, d)))
        } else {
            let (a, b) = synth_fmts[l];
            (a, b, None)
        };
        if !ds_cuda::xc::xc_supported(fg) || !ds_cuda::xc::xc_supported(fd) {
            die(&format!("layer {l}: format {}/{} has no XC layout", fg.name(), fd.name()));
        }
        let gu = I * fg.row_bytes(D);
        let dn = D * fd.row_bytes(I);
        let stride = (2 * gu + dn + 255) & !255;
        let nk = if want_k1 { per_layer } else { 0 };
        let buf = ok(DevBuf::new((nk + per_layer) * stride));
        let mut ptrs = Vec::new();
        for j in 0..per_layer {
            let mut mats: Vec<Vec<u8>> = Vec::new();
            if let (Some(set), Some((g, u, d))) = (&gguf, &tens) {
                let e = (j * 384 / per_layer) as u64;
                for (t, n) in [(g, gu), (u, gu), (d, dn)] {
                    let mut v = vec![0u8; n];
                    ok(set.read_expert_into(t, e, &mut v));
                    mats.push(v);
                }
            } else {
                let s = (j % 2) as u64;
                for (f, rows, k, salt) in [(fg, I, D, 1u64), (fg, I, D, 2), (fd, D, I, 3)] {
                    mats.push(cache.entry((f, rows, k, s * 10 + salt)).or_insert_with(|| synth::matrix(f, rows, k, 100 + s * 10 + salt)).clone());
                }
            }
            let base = j * stride;
            let xbase = (nk + j) * stride;
            let shapes = [(fg, I, D, 0usize), (fg, I, D, gu), (fd, D, I, 2 * gu)];
            let mut xcm = Vec::new();
            let t0 = std::time::Instant::now();
            for (m, &(f, rows, k, _)) in mats.iter().zip(shapes.iter()) {
                let mut o = vec![0u8; m.len()];
                ds_cuda::xc::to_xc_par(f, m, rows, k, &mut o, threads);
                xcm.push(o);
            }
            let ms_par = t0.elapsed().as_secs_f64() * 1e3;
            let ms_one = if j < 2 {
                let t1 = std::time::Instant::now();
                for (m, &(f, rows, k, _)) in mats.iter().zip(shapes.iter()) {
                    let mut o = vec![0u8; m.len()];
                    ds_cuda::xc::to_xc(f, m, rows, k, &mut o);
                    std::hint::black_box(&o);
                }
                t1.elapsed().as_secs_f64() * 1e3
            } else {
                f64::NAN
            };
            let c = conv.entry(format!("{}/{}", fg.name(), fd.name())).or_insert((0.0, 0.0, 0));
            c.0 += ms_par;
            if !ms_one.is_nan() {
                c.1 += ms_one;
                c.2 += 1;
            }
            for (i, &(_, _, _, off)) in shapes.iter().enumerate() {
                if want_k1 {
                    ok(buf.upload(base + off, &mats[i]));
                }
                ok(buf.upload(xbase + off, &xcm[i]));
            }
            let p = |b: usize| buf.at(b) as *const std::ffi::c_void;
            let kb = if want_k1 { base } else { xbase };
            ptrs.push([p(kb), p(kb + gu), p(kb + 2 * gu), p(xbase), p(xbase + gu), p(xbase + 2 * gu)]);
        }
        bytes_per_token += 6 * (2 * gu + dn);
        bufs.push(buf);
        k1p.push(ptrs);
        fmts.push((fg, fd));
    }
    let n_var = per_layer / 6;
    let mut k1 = Vec::new();
    let mut xc = Vec::new();
    for v in 0..n_var {
        for l in 0..n_layers {
            let mk = |o: usize| {
                let mut tl = ds_cuda::TokLayer { gate: [std::ptr::null(); 6], up: [std::ptr::null(); 6], down: [std::ptr::null(); 6], fmt_gu: fmts[l].0.id(), fmt_down: fmts[l].1.id() };
                for e in 0..6 {
                    let p = k1p[l][v * 6 + e];
                    tl.gate[e] = p[o];
                    tl.up[e] = p[o + 1];
                    tl.down[e] = p[o + 2];
                }
                tl
            };
            k1.push(mk(0));
            xc.push(mk(3));
        }
    }
    let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
    for (a, b) in &fmts {
        *counts.entry(format!("{}/{}", a.name(), b.name())).or_default() += 1;
    }
    let mix: Vec<String> = counts.iter().map(|(k, v)| format!("{k} x{v}")).collect();
    let n_exp = (n_layers * per_layer) as f64;
    let conv_ms = conv.into_iter().map(|(k, (p, o, n))| (k, p, o / n.max(1) as f64)).collect::<Vec<_>>();
    let _ = n_exp;
    let source = format!(
        "{} experts: {} layers x {} distinct, XC copy (+ GGUF copy when K1 runs) = {:.2} GiB in VRAM; layer formats (gate-up/down): {}",
        if gguf.is_some() { "REAL (ds-gguf)" } else { "synthetic random valid" },
        n_layers,
        per_layer,
        bufs.iter().map(|b| b.len()).sum::<usize>() as f64 / (1u64 << 30) as f64,
        mix.join(", ")
    );
    // per-expert conversion: total ms of the format pair / experts of that pair
    let conv_ms = conv_ms
        .into_iter()
        .map(|(k, p, o)| {
            let n = counts.get(&k).copied().unwrap_or(1) * per_layer;
            (k, p / n as f64, o)
        })
        .collect();
    TwoSets { _bufs: bufs, k1, xc, bytes_per_token, conv_ms, source }
}

fn token(args: &[String]) {
    header("bench-xc token");
    let n_layers: usize = opt_num(args, "--layers", 20);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4");
    let nss: Vec<usize> = opt_list(args, "--ns", "4,3");
    let which = opt(args, "--which").unwrap_or("k1,xc").to_string();
    let iters: usize = opt_num(args, "--iters", 100);
    let threads: usize = opt_num(args, "--threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8));
    let dts: Vec<usize> = opt_list(args, "--distinct-t", &ts.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let tmax = dts.iter().copied().max().unwrap_or(1);
    if tmax > 5 || ts.iter().any(|&t| t > 5) {
        die("T <= 5");
    }
    let mut per_layer: usize = opt_num(args, "--per-layer", 12);
    per_layer = per_layer.max(6 * tmax).max(12);
    let floor = crate::k1cli::floor_gbps(args);
    let distinct_ts: Vec<usize> = opt_list(args, "--distinct-t", &ts.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let t0 = std::time::Instant::now();
    let set = load_two(args, n_layers, per_layer, threads, which.contains("k1"));
    println!("load + convert: {:.1} s", t0.elapsed().as_secs_f64());
    println!("{}", set.source);
    let n_var = per_layer / 6;
    let tok = set.bytes_per_token as f64;
    println!("window = {n_layers} layers x 6 experts, {:.1} MB of GGUF bytes per row set; {n_var} variants in turn (one CUDA graph each), reuse distance >= {:.0} MB", tok / 1e6, tok * (n_var as f64 - 1.0) / 1e6);
    println!("XC window: XQ(x) + gate/up+SwiGLU (1 launch) + XQ(h) + down (1 launch) + combine per layer; K1 window: bench-token's graph");
    println!("{iters} windows back to back per run, 3 runs, median; GB/s counts ORIGINAL GGUF bytes (distinct: T x); ratio = GB/s / floor {floor:.1}");
    println!("{:<10} {:>3} {:>10} {:>9} {:>6}   {:>10} {:>9} {:>6}", "kernel", "T", "shared ms", "GB/s", "ratio", "distinct", "GB/s", "ratio");
    let mut cols: Vec<(String, Box<dyn Fn(usize, bool) -> (f64, f64)>)> = Vec::new();
    if which.contains("k1") {
        let l = set.k1.clone();
        cols.push(("K1".into(), Box::new(move |t, d| (ok(ds_cuda::bench_token_sustained(&l, n_layers, t, iters, d)), f64::NAN))));
    }
    if which.contains("xc") {
        for &ns in &nss {
            let l = set.xc.clone();
            cols.push((format!("XC NS{ns}"), Box::new(move |t, d| {
                let (ms, cs, fin) = ok(ds_cuda::xc::bench_token(&l, n_layers, t, ns, iters, d));
                if !fin {
                    die("XC token window: non-finite output");
                }
                (ms, cs)
            })));
        }
    }
    for (name, f) in &cols {
        for &t in &ts {
            let mut cs = f64::NAN;
            let a = med3(|| {
                let (ms, c) = f(t, false);
                cs = c;
                ms
            });
            let b = if distinct_ts.contains(&t) { med3(|| f(t, true).0) } else { f64::NAN };
            let ga = tok / 1e6 / a;
            let gb = tok * t as f64 / 1e6 / b;
            let csn = if cs.is_nan() { String::new() } else { format!("   checksum sum|out| {cs:.6e}") };
            println!("{name:<10} {t:>3} {a:>10.3} {ga:>9.1} {:>6.3}   {b:>10.3} {gb:>9.1} {:>6.3}{csn}", ga / floor, gb / floor);
        }
    }
    println!("GGUF -> XC conversion on the CPU (to_xc_par, {threads} threads; 1 thread = to_xc), per expert (gate + up + down):");
    for (k, p, o) in &set.conv_ms {
        println!("  {k:<16} {p:>8.2} ms ({threads} threads)   {o:>8.2} ms (1 thread)");
    }
}
