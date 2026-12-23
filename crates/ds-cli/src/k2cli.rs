//! GPU dequantisation timing, page-locking several allocations in one process, cuBLAS prefill benchmark.

use crate::k1cli::{die, floor_gbps, header, med3, ok, opt_num};
#[cfg(feature = "cublas")]
use crate::k1cli::{median, open_gguf, opt, opt_list};
use ds_cuda::{DevBuf, DqFmt};

#[cfg(feature = "cublas")]
const I: usize = 2304;
#[cfg(feature = "cublas")]
const D: usize = 5120;

/// dsrs bench-pin-chunks <chunk_gib> <count> [flags]: `count` page-locked allocations of `chunk_gib` GiB each, all held in this process.
pub fn bench_pin_chunks(args: &[String]) {
    if args.len() < 2 {
        die("usage: bench-pin-chunks <chunk_gib> <count> [flags: 0 default, 1 portable, 2 mapped, 4 write-combined]");
    }
    let chunk_gib: f64 = args[0].parse().unwrap_or_else(|_| die("bad chunk_gib"));
    let count: usize = args[1].parse().unwrap_or_else(|_| die("bad count"));
    let flags: u32 = args.get(2).map(|s| s.parse().unwrap_or_else(|_| die("bad flags"))).unwrap_or(0);
    let bytes = (chunk_gib * (1u64 << 30) as f64) as u64;
    if let Ok(d) = ds_cuda::device_info(0) {
        println!("gpu 0: {} | {} MiB total, {} MiB free", d.name, d.total_mib, d.free_mib);
    }
    println!("page-locking {count} allocations of {chunk_gib} GiB ({:.2} GiB in all) inside one process, cudaHostAlloc flags {flags}", chunk_gib * count as f64);
    let r = ok(ds_cuda::bench_pin_chunks(bytes, count, flags));
    println!("succeeded: {} of {count} ({:.2} GiB held at the same time)", r.ok, r.ok as f64 * chunk_gib);
    println!("time: alloc {:.3} s, touch every page {:.3} s, free {:.3} s", r.alloc_sec, r.touch_sec, r.free_sec);
    if r.first_error.is_empty() {
        println!("first error: none");
    } else {
        println!("first error: {}", r.first_error);
    }
}

/// dsrs bench-dequant [--mib 64] [--iters 50] [--floor <GB/s>]: decode speed of every format, f16 and f32 output.
pub fn bench_dequant(args: &[String]) {
    header("bench-dequant");
    let mib: usize = opt_num(args, "--mib", 64);
    let iters: usize = opt_num(args, "--iters", 50);
    let floor = floor_gbps(args);
    println!("decode {mib} MiB of random blocks per call (scales not finite-patched: timing only); {iters} calls per run, 3 runs, median; GB/s = (read + written bytes) / time");
    println!("{:<8} {:>10} {:>11} {:>11} | {:>11} {:>11} {:>8}", "format", "Mvalues", "f16 ms", "f16 GB/s", "f32 ms", "f32 GB/s", "of floor");
    for f in DqFmt::ALL {
        let (bv, bb) = f.block();
        let nblk = (mib << 20) / bb;
        let mut rng = 0x2545f4914f6cdd1du64;
        let bytes: Vec<u8> = (0..nblk * bb)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 24) as u8
            })
            .collect();
        let src = ok(DevBuf::from_slice(&bytes));
        let n = nblk * bv;
        let o16 = ok(DevBuf::new(n * 2 + 16));
        let o32 = ok(DevBuf::new(n * 4 + 32));
        let t16 = med3(|| ok(ds_cuda::bench_dequant(f, &src, nblk, &o16, true, iters)));
        let t32 = med3(|| ok(ds_cuda::bench_dequant(f, &src, nblk, &o32, false, iters)));
        let g16 = (nblk * bb + n * 2) as f64 / 1e6 / t16;
        let g32 = (nblk * bb + n * 4) as f64 / 1e6 / t32;
        println!("{:<8} {:>10.1} {:>11.4} {:>11.1} | {:>11.4} {:>11.1} {:>7.0}%", f.name(), n as f64 / 1e6, t16, g16, t32, g32, 100.0 * g16.max(g32) / floor);
    }
}

#[cfg(not(feature = "cublas"))]
pub fn bench_prefill(_args: &[String]) {
    die("bench-prefill needs the cuBLAS build: cargo build --release -p ds-cli --features cublas (it then needs cublas64_13.dll on PATH)");
}

/// dsrs bench-prefill [--gguf <dir>] [--layer 10] [--n 32] [--m 64,128,256,512,2048] [--iters 5] [--acc16]
#[cfg(feature = "cublas")]
pub fn bench_prefill(args: &[String]) {
    header("bench-prefill (cuBLAS half-precision GEMM)");
    let dir = opt(args, "--gguf").unwrap_or(r"models/DeepSeek-V4.1-Flash");
    let layer: usize = opt_num(args, "--layer", 10);
    let n: usize = opt_num(args, "--n", 32);
    let iters: usize = opt_num(args, "--iters", 5);
    let ms_list: Vec<usize> = opt_list(args, "--m", "64,128,256,512,2048");
    let acc16 = args.iter().any(|a| a == "--acc16");
    let layers_per_token: f64 = opt_num(args, "--layers", 21.0);
    let set = open_gguf(dir);
    let g = ok(set.require_tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))).clone();
    let u = ok(set.require_tensor(&format!("blk.{layer}.ffn_up_exps.weight"))).clone();
    let d = ok(set.require_tensor(&format!("blk.{layer}.ffn_down_exps.weight"))).clone();
    let fg = DqFmt::from_ggml(g.ty.id()).unwrap_or_else(|| die("gate format not supported"));
    let fd = DqFmt::from_ggml(d.ty.id()).unwrap_or_else(|| die("down format not supported"));
    let gu = I * fg.block().1 * (D / fg.block().0);
    let dn = D * fd.block().1 * (I / fd.block().0);
    let mut experts = vec![0u8; n * (2 * gu + dn)];
    for j in 0..n {
        let e = (j * 384 / n) as u64;
        let base = j * (2 * gu + dn);
        ok(set.read_expert_into(&g, e, &mut experts[base..base + gu]));
        ok(set.read_expert_into(&u, e, &mut experts[base + gu..base + 2 * gu]));
        ok(set.read_expert_into(&d, e, &mut experts[base + 2 * gu..base + 2 * gu + dn]));
    }
    let floor = floor_gbps(args);
    println!(
        "REAL experts of layer {layer}: {n} distinct (ids {}..), gate/up {} + down {}, {:.2} MB each; accumulation {}; iters {iters} passes over the {n} experts, 3 runs, median",
        0,
        fg.name(),
        fd.name(),
        (2 * gu + dn) as f64 / 1e6,
        if acc16 { "f16 (CUBLAS_COMPUTE_16F)" } else { "f32" }
    );
    println!("per expert: decode = gate + up + down to f16; GEMM = gate, up, down only (4 rotating weight sets); e2e = decode + GEMMs + SwiGLU.");
    println!("rate = rows x experts per second = M / e2e ms; prompt token = 6 experts x {layers_per_token} layers = {} expert-rows; ms/token = {} x e2e ms / M", 6.0 * layers_per_token, 6.0 * layers_per_token);
    println!("decode f16 write+read per expert = {:.1} MB; floor {:.0} GB/s => {:.3} ms minimum", (3 * I * D * 2 + 2 * gu + dn) as f64 / 1e6, floor, (3 * I * D * 2 + 2 * gu + dn) as f64 / 1e6 / floor);
    println!(
        "{:>5} {:>10} {:>10} {:>9} {:>9} | {:>10} {:>12} {:>11} | {:>10} {:>12} {:>11} {:>9} | {:>9}",
        "M", "decode ms", "GEMM ms", "TFLOP/s", "SwiGLU ms", "e2e ser ms", "rows*exp/s", "ms/token", "e2e ovl ms", "rows*exp/s", "ms/token", "copy GB/s", "max rel err"
    );
    for &m in &ms_list {
        let run = |overlap: bool, contend: bool| -> Vec<ds_cuda::Prefill> { (0..3).map(|_| ok(ds_cuda::bench_prefill(&experts, gu, dn, fg, fd, n, m, overlap, contend, acc16, iters))).collect() };
        let med = |v: &[ds_cuda::Prefill], f: fn(&ds_cuda::Prefill) -> f64| median(v.iter().map(f).collect());
        let ser = run(false, false);
        let ovl = run(true, false);
        let con = run(true, true);
        let cser = run(false, true);
        let line = |label: &str, v: &[ds_cuda::Prefill]| {
            let e2e = med(v, |p| p.e2e_ms);
            let rate = m as f64 / e2e * 1e3;
            (label.to_string(), e2e, rate, 6.0 * layers_per_token * e2e / m as f64)
        };
        let (_, s_ms, s_rate, s_tok) = line("ser", &ser);
        let (_, o_ms, o_rate, o_tok) = line("ovl", &ovl);
        println!(
            "{:>5} {:>10.3} {:>10.3} {:>9.1} {:>9.3} | {:>10.3} {:>12.0} {:>11.3} | {:>10.3} {:>12.0} {:>11.3} {:>9} | {:>9.1e}",
            m,
            med(&ser, |p| p.decode_ms),
            med(&ser, |p| p.gemm_ms),
            med(&ser, |p| p.gemm_tflops),
            med(&ser, |p| p.swiglu_ms),
            s_ms,
            s_rate,
            s_tok,
            o_ms,
            o_rate,
            o_tok,
            "-",
            med(&ser, |p| p.max_rel_err)
        );
        let (_, c_ms, c_rate, c_tok) = line("con", &con);
        let (_, cs_ms, cs_rate, cs_tok) = line("cser", &cser);
        println!(
            "      while a second thread copies page-locked RAM to the GPU:  serial {:>8.3} ms {:>10.0} rows*exp/s {:>8.3} ms/token | overlapped {:>8.3} ms {:>10.0} rows*exp/s {:>8.3} ms/token | copy {:.1} GB/s (overlapped run), {:.1} GB/s (serial run)",
            cs_ms,
            cs_rate,
            cs_tok,
            c_ms,
            c_rate,
            c_tok,
            med(&con, |p| p.copy_gbps),
            med(&cser, |p| p.copy_gbps)
        );
    }
}
