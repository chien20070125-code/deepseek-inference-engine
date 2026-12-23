//! `dsrs bench-xb`: partial-sum table kernels against the direct fused GEMV.
//! Every number is the median of 3 runs inside the command.

use ds_cuda::{synth, xb, DevBuf, TokLayer, WFmt};
use std::ffi::c_void;

const I: usize = 2304;
const D: usize = 5120;
const GIB: f64 = (1u64 << 30) as f64;

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}
fn opt_list<T: std::str::FromStr>(args: &[String], name: &str, def: &str) -> Vec<T> {
    opt(args, name).unwrap_or(def).split(',').map(|s| s.trim().parse().unwrap_or_else(|_| die(&format!("bad list for {name}")))).collect()
}
fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2)
}
fn ok<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
    r.unwrap_or_else(|e| die(&e.to_string()))
}
fn med3<F: FnMut() -> f64>(mut f: F) -> f64 {
    let mut v: Vec<f64> = (0..3).map(|_| f()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[1]
}

fn header(what: &str) {
    let d = ok(ds_cuda::device_info(0));
    let used = d.total_mib - d.free_mib;
    println!("{what} | gpu: {} | {} MiB total, {} MiB in use", d.name, d.total_mib, used);
    if used > 6000 && std::env::var("DSRS_ALLOW_BUSY_GPU").is_err() {
        die("more than 6000 MiB of VRAM in use (a model may be loaded): not benchmarking");
    }
}

fn floor_gbps(args: &[String]) -> f64 {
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

/// Per format and shape: table kernel against the direct kernel, as in a layer (gate/up: 12 matrices sharing x; down: 6 matrices,
/// each its own x). Pool of distinct matrices > 1.6 GB, taken in turn (no L2 reuse).
fn per_format(args: &[String], floor: f64) {
    let fmts: Vec<WFmt> = opt(args, "--fmt").map(|s| s.split(',').map(|f| WFmt::from_name(f).unwrap_or_else(|| die("unknown format"))).collect()).unwrap_or_else(|| vec![WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS]);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2");
    let vlist: Option<Vec<usize>> = opt(args, "--v").map(|s| s.split(',').map(|v| v.parse().unwrap()).collect());
    let n_launch = 200;
    let graph = !args.iter().any(|a| a == "--no-graph");
    if graph && std::env::var("XB_BENCH_GRAPH").is_err() {
        // read by xb_bench_gemv (C side): the 200 launches are captured in CUDA graphs and replayed, as the engine runs them
        unsafe { std::env::set_var("XB_BENCH_GRAPH", "1") };
    }
    println!(
        "per format: ms per launch ({}; 200 launches per run, 3 runs, median); GB/s of original GGUF bytes; ratio = GB/s / floor {floor:.1}",
        if graph { "launches inside CUDA graphs, replayed 4x" } else { "plain launches back to back (--no-graph)" }
    );
    println!("{:<8} {:<34} {:>2} {:<30} {:>9} {:>8} {:>6}", "format", "shape", "T", "kernel", "ms", "GB/s", "ratio");
    for &f in &fmts {
        let shapes: Vec<(usize, usize, usize, usize, String)> = match opt(args, "--nw") {
            // experiment: gate/up shape with n matrices sharing x, and down shape with n groups of one matrix
            Some(l) => l.split(',').flat_map(|n| {
                let n: usize = n.parse().unwrap();
                [(I, D, 1, n, format!("gate/up, {n} share x")), (D, I, n, 1, format!("down, {n} own x"))]
            }).collect(),
            None => vec![(I, D, 1usize, 12usize, "gate/up 2304x5120, 12 share x".to_string()), (D, I, 6, 1, "down 5120x2304, 6 own x".to_string())],
        };
        // the same for the parts that the two cards of a pair have
        let halves = [(1280, D, 1, 12, "gate/up 1280x5120, 12 share x"), (1024, D, 1, 12, "gate/up 1024x5120, 12 share x"), (D, 1280, 6, 1, "down 5120x1280, 6 own x"), (D, 1024, 6, 1, "down 5120x1024, 6 own x")];
        let halves = halves.map(|(a, b, c, d, l)| (a, b, c, d, l.to_string())).into_iter().filter(|_| args.iter().any(|a| a == "--halves"));
        for (rows, k, ng, nw, label) in shapes.into_iter().chain(halves) {
            let mat = rows * f.row_bytes(k);
            let n_mats = ((1.6e9 / mat as f64).ceil() as usize).max(2 * ng * nw);
            let pool = ok(DevBuf::new(n_mats * mat));
            let tmpl: Vec<Vec<u8>> = (0..4).map(|s| synth::matrix(f, rows, k, 11 + s)).collect();
            for i in 0..n_mats {
                ok(pool.upload(i * mat, &tmpl[i % 4]));
            }
            let mut rng = synth::Rng::new(5);
            let xs: Vec<f32> = (0..ng * 2 * k).map(|_| rng.unit()).collect();
            let x = ok(DevBuf::from_slice(&xs));
            let y = ok(DevBuf::new(20 * ng * nw * 2 * rows * 4));
            let label = label.as_str();
            for &t in ts.iter().filter(|&&t| t == 1 || k >= I) {
                let mut kernels: Vec<(Option<usize>, String)> = vec![(None, format!("direct ({})", ds_cuda::gemv_variant_name(f, ds_cuda::gemv_pick(f, rows, k, t))))];
                if xb::has_table(f) {
                    let vs = vlist.clone().unwrap_or_else(|| xb::pick(f, k, t).into_iter().collect());
                    for v in vs {
                        kernels.push((Some(v), format!("table v{v} ({})", xb::variant_name(v))));
                    }
                }
                for (v, name) in kernels {
                    let ms = med3(|| ok(xb::bench_gemv(f, v, &pool, n_mats, mat, rows, k, t, ng, nw, n_launch, &x, &y)));
                    let g = (ng * nw * mat) as f64 / 1e6 / ms;
                    println!("{:<8} {:<34} {:>2} {:<30} {:>9.4} {:>8.1} {:>6.3}", f.name(), label, t, name, ms, g, g / floor);
                }
            }
        }
    }
}

/// (gate/up, down) formats per layer for synthetic runs: the real model's mix (copied from k1cli).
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

struct ExpertSet {
    _bufs: Vec<DevBuf>,
    layers: Vec<TokLayer>,
    bytes_per_token: usize,
    source: String,
}

fn open_gguf(dir: &str) -> ds_gguf::GgufSet {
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

fn ggml_fmt(t: &ds_gguf::TensorInfo) -> WFmt {
    WFmt::from_ggml(t.ty.id()).unwrap_or_else(|| die(&format!("{}: format {} not supported", t.name, t.ty.name())))
}

/// `per_layer` distinct experts for each of `n_layers` layers in VRAM (same selection as k1cli: expert j * 384 / per_layer).
fn load_experts(args: &[String], n_layers: usize, per_layer: usize) -> ExpertSet {
    let n_var = per_layer / 6;
    let gguf = opt(args, "--gguf").map(open_gguf);
    let mut bufs = Vec::new();
    let mut per_layer_ptrs: Vec<Vec<[*const c_void; 3]>> = Vec::new();
    let mut fmts = Vec::new();
    let mut bytes_per_token = 0;
    let synth_fmts = synthetic_layer_formats(n_layers);
    let mut synth_cache: std::collections::HashMap<(WFmt, usize, usize, u64), Vec<u8>> = Default::default();
    for l in 0..n_layers {
        let (fg, fd, ts) = if let Some(set) = &gguf {
            let g = ok(set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight"))).clone();
            let u = ok(set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight"))).clone();
            let d = ok(set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight"))).clone();
            (ggml_fmt(&g), ggml_fmt(&d), Some((g, u, d)))
        } else {
            let (a, b) = synth_fmts[l];
            (a, b, None)
        };
        let gu = I * fg.row_bytes(D);
        let dn = D * fd.row_bytes(I);
        let stride = (2 * gu + dn + 255) & !255;
        let buf = ok(DevBuf::new(per_layer * stride));
        let mut ptrs = Vec::new();
        for j in 0..per_layer {
            let base = j * stride;
            if let (Some(set), Some((g, u, d))) = (&gguf, &ts) {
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

fn token(args: &[String], floor: f64) {
    let n_layers: usize = opt(args, "--layers").map(|s| s.parse().unwrap()).unwrap_or(20);
    let ts: Vec<usize> = opt_list(args, "--t", "1,2,4");
    let iters: usize = opt(args, "--iters").map(|s| s.parse().unwrap()).unwrap_or(200);
    let per_layer = 24; // 4 variants of 6 experts: distinct T = 4 needs 4
    let set = load_experts(args, n_layers, per_layer);
    println!("{}", set.source);
    println!(
        "token equivalent = {n_layers} layers x 6 experts (gate+up 5120->2304, SwiGLU, down 2304->5120, combine), {:.1} MB of weights; floor {:.3} ms",
        set.bytes_per_token as f64 / 1e6,
        set.bytes_per_token as f64 / 1e6 / floor
    );
    println!("4 variants in turn (one CUDA graph each); shared: the T rows use the same 6 experts (reuse distance {:.0} MB); distinct: row r uses variant (v + r) mod 4 (T x the bytes)", set.bytes_per_token as f64 * 3.0 / 1e6);
    println!("sustained: {iters} graphs back to back per run, 3 runs, median; GB/s counts every byte read (distinct: T x); checksum of the last outputs");
    println!("base = dsc_bench_token (K1 direct kernels, same experts, same process); xb = xb_layer: table kernels where the format has one (T <= 2 per call), direct otherwise");
    println!("{:<9} {:>2} | {:>9} {:>8} {:>6} | {:>9} {:>8} {:>6} {:>8} | {:>14}", "mode", "T", "base ms", "GB/s", "ratio", "xb ms", "GB/s", "ratio", "xb/base", "checksum");
    for &distinct in &[false, true] {
        for &t in &ts {
            let nb = set.bytes_per_token as f64 * if distinct { t as f64 } else { 1.0 };
            let base = med3(|| ok(ds_cuda::bench_token_sustained(&set.layers, n_layers, t, iters, distinct)));
            let mut cs = 0.0;
            let x = med3(|| {
                let (ms, c) = ok(xb::bench_token(&set.layers, n_layers, t, distinct, -2, -2, iters));
                cs = c;
                ms
            });
            let gb = nb / 1e6 / base;
            let gx = nb / 1e6 / x;
            println!(
                "{:<9} {:>2} | {:>9.3} {:>8.1} {:>6.3} | {:>9.3} {:>8.1} {:>6.3} {:>8.3} | {:>14.6e}",
                if distinct { "distinct" } else { "shared" },
                t,
                base,
                gb,
                gb / floor,
                x,
                gx,
                gx / floor,
                x / base,
                cs
            );
        }
    }
}

pub fn run(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("dsrs bench-xb [--gguf <model dir>] [--layers 20] [--t 1,2,4] [--floor GB/s] [--fmt IQ1_M,...] [--v variants] [--nw 4,8,..] [--halves] [--no-graph] [--only token|format]");
        println!("  token table (T x shared | distinct, against the K1 direct kernels) and per-format table (T = 1, 2); synthetic blocks without --gguf");
        return;
    }
    header("bench-xb");
    let floor = floor_gbps(args);
    let only = opt(args, "--only");
    if only != Some("format") {
        token(args, floor);
    }
    if only != Some("token") {
        let mut a2: Vec<String> = args.to_vec();
        if let Some(i) = a2.iter().position(|a| a == "--t") {
            a2.remove(i);
            a2.remove(i);
        }
        per_format(&a2, floor);
    }
}
