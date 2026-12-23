//! `dsrs bench-dram` - CPU readers, uploads and GPU compute on the same page-locked RAM, measured together.
//! Every number is the median of --runs (3) windows. Options: --devices 0[,1] --arena-gib 16 --threads 4,8,16,24 --secs 2
//! --sections 1,2,3,4,6 (5 = lane kernel micro-benchmark) --compute-threads 16 --layers 40 --slots 48 --streams 1 --t 1

use crate::k1cli::{die, header, median, ok, opt_list, opt_num};
use ds_cuda::dram::{reader_loop, upload_loop, Arena, ReadMode, K};
use ds_cuda::{synth, DevBuf, TokLayer, WFmt};
use ds_quant::QuantFormat;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const I: usize = 2304;
const D: usize = 5120;
const CHUNK: usize = 9 << 20; // one upload piece: 9 MiB

#[derive(Clone)]
struct Cfg {
    cap: f64, // total GB/s limit of the reader threads, 0 = none
    devs: Vec<i32>,
    secs: f64,
    runs: usize,
    slots: usize,
    streams: usize,
}

#[derive(Clone, Default)]
struct Win {
    read: f64,
    up: Vec<f64>,
    work: f64,
}

fn gbps(b0: u64, b1: u64, dt: f64) -> f64 {
    (b1 - b0) as f64 / dt / 1e9
}

/// One measurement window: reader threads (optional), one upload thread per card in `devs`, optional `work` run in the
/// calling thread (its return value is stored in Win.work) instead of sleeping `secs`.
fn window(arena: &Arena, cfg: &Cfg, readers: Option<(ReadMode, usize)>, devs: &[i32], has_work: bool, work: &mut dyn FnMut() -> f64) -> Win {
    let ptrs = arena.ptrs();
    let pb = arena.piece_bytes;
    let stop = AtomicI32::new(0);
    let n = readers.map(|r| r.1).unwrap_or(0);
    let rc: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
    let uc: Vec<AtomicU64> = devs.iter().map(|_| AtomicU64::new(0)).collect();
    let x: Vec<f32> = (0..K).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
    let lane_slow = |row: &[u8]| ds_quant::decode_and_dot_f64(QuantFormat::IQ1M, row, &x).unwrap();
    let xs: Vec<f32> = x.chunks(8).map(|c| c.iter().sum()).collect();
    let lane_fast = |row: &[u8]| iq1m_dot_fast(row, &x, &xs) as f64;
    let cap = cfg.cap * 1e9 / n.max(1) as f64;
    let mut win = Win::default();
    std::thread::scope(|s| {
        if let Some((mode, n)) = readers {
            for t in 0..n {
                let (ptrs, stop, c) = (&ptrs, &stop, &rc[t]);
                let lane: &(dyn Fn(&[u8]) -> f64 + Sync) = if mode == ReadMode::LaneFast { &lane_fast } else { &lane_slow };
                s.spawn(move || std::hint::black_box(reader_loop(ptrs, pb, t, n, mode, cap, lane, stop, c)));
            }
        }
        for (i, &d) in devs.iter().enumerate() {
            let (ptrs, stop, c, cfg) = (&ptrs, &stop, &uc[i], cfg);
            s.spawn(move || {
                if let Err(e) = upload_loop(d, ptrs, pb, CHUNK, cfg.slots, cfg.streams, stop, c) {
                    eprintln!("upload thread (card {d}): {e}");
                }
            });
        }
        std::thread::sleep(Duration::from_millis(600)); // warm-up: every thread running, rings filled
        let r0: u64 = rc.iter().map(|c| c.load(Ordering::Relaxed)).sum();
        let u0: Vec<u64> = uc.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let t0 = Instant::now();
        win.work = if has_work {
            work()
        } else {
            std::thread::sleep(Duration::from_secs_f64(cfg.secs));
            0.0
        };
        let dt = t0.elapsed().as_secs_f64();
        let r1: u64 = rc.iter().map(|c| c.load(Ordering::Relaxed)).sum();
        let u1: Vec<u64> = uc.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        stop.store(1, Ordering::Relaxed);
        win.read = gbps(r0, r1, dt);
        win.up = (0..devs.len()).map(|i| gbps(u0[i], u1[i], dt)).collect();
    });
    win
}

/// Median of each field over `runs` windows.
fn med_windows(arena: &Arena, cfg: &Cfg, readers: Option<(ReadMode, usize)>, devs: &[i32], has_work: bool, work: &mut dyn FnMut() -> f64) -> Win {
    let mut v = Vec::new();
    for _ in 0..cfg.runs {
        v.push(window(arena, cfg, readers, devs, has_work, work));
    }
    Win {
        read: median(v.iter().map(|w| w.read).collect()),
        up: (0..devs.len()).map(|i| median(v.iter().map(|w| w.up[i]).collect())).collect(),
        work: median(v.iter().map(|w| w.work).collect()),
    }
}

fn fmt_up(up: &[f64]) -> String {
    up.iter().map(|u| format!("{u:6.1}")).collect::<Vec<_>>().join(" ")
}

struct Set {
    _bufs: Vec<DevBuf>,
    layers: Vec<TokLayer>,
    n_layers: usize,
    bytes_per_token: usize,
}

/// Synthetic IQ1_M / IQ1_M experts in VRAM (12 distinct per layer = 2 variants of the token equivalent).
fn build_set(n_layers: usize) -> Set {
    let f = WFmt::IQ1M;
    let gu = I * f.row_bytes(D);
    let dn = D * f.row_bytes(I);
    let stride = (2 * gu + dn + 255) & !255;
    let per_layer = 12;
    let mats: Vec<[Vec<u8>; 3]> = (0..2u64).map(|s| [synth::matrix(f, I, D, 100 + s * 10 + 1), synth::matrix(f, I, D, 100 + s * 10 + 2), synth::matrix(f, D, I, 100 + s * 10 + 3)]).collect();
    let mut bufs = Vec::new();
    let mut ptrs: Vec<Vec<[*const c_void; 3]>> = Vec::new();
    for _ in 0..n_layers {
        let buf = ok(DevBuf::new(per_layer * stride));
        let mut lp = Vec::new();
        for j in 0..per_layer {
            let base = j * stride;
            let m = &mats[j % 2];
            ok(buf.upload(base, &m[0]));
            ok(buf.upload(base + gu, &m[1]));
            ok(buf.upload(base + 2 * gu, &m[2]));
            lp.push([buf.at(base) as *const c_void, buf.at(base + gu) as *const c_void, buf.at(base + 2 * gu) as *const c_void]);
        }
        bufs.push(buf);
        ptrs.push(lp);
    }
    let mut layers = Vec::new();
    for v in 0..per_layer / 6 {
        for l in 0..n_layers {
            let mut tl = TokLayer { gate: [std::ptr::null(); 6], up: [std::ptr::null(); 6], down: [std::ptr::null(); 6], fmt_gu: f.id(), fmt_down: f.id() };
            for e in 0..6 {
                let p = ptrs[l][v * 6 + e];
                tl.gate[e] = p[0];
                tl.up[e] = p[1];
                tl.down[e] = p[2];
            }
            layers.push(tl);
        }
    }
    Set { _bufs: bufs, layers, n_layers, bytes_per_token: n_layers * 6 * (2 * gu + dn) }
}

pub fn run(args: &[String]) {
    if args.iter().any(|a| a == "--help") {
        println!("dsrs bench-dram [--devices 0[,1]] [--arena-gib 16] [--piece-gib 1] [--threads 4,8,16,24] [--secs 2] [--runs 3] [--sections 1,2,3,4,6 (5 = lane kernel micro-benchmark)] [--compute-threads 16] [--layers 40] [--slots 48] [--streams 1] [--t 1]");
        return;
    }
    header("bench-dram");
    let cfg = Cfg { cap: 0.0, devs: opt_list(args, "--devices", "0"), secs: opt_num(args, "--secs", 2.0), runs: opt_num(args, "--runs", 3), slots: opt_num(args, "--slots", 48), streams: opt_num(args, "--streams", 1) };
    let arena_gib: usize = opt_num(args, "--arena-gib", 16);
    let piece_gib: usize = opt_num(args, "--piece-gib", 1);
    let threads: Vec<usize> = opt_list(args, "--threads", "4,8,16,24");
    let sections: Vec<u32> = opt_list(args, "--sections", "1,2,3,4,6");
    let cthreads: usize = opt_num(args, "--compute-threads", 16);
    let n_layers: usize = opt_num(args, "--layers", 40);
    let t: usize = opt_num(args, "--t", 1);
    if arena_gib > 24 {
        die("--arena-gib above 24 refused");
    }
    let t0 = Instant::now();
    let arena = ok(Arena::new(arena_gib << 30, piece_gib << 30));
    println!(
        "arena: {} pieces x {} GiB page-locked (cudaHostAlloc, mapped+portable), filled with valid IQ1_M rows, {:.1} s to allocate and fill; cards {:?}; readers: whole-row chunks of {} KB, AVX2 = {}, logical CPUs = {}",
        arena.n_pieces(),
        piece_gib,
        t0.elapsed().as_secs_f64(),
        cfg.devs,
        ds_cuda::dram::READ_CHUNK / 1000,
        std::is_x86_feature_detected!("avx2"),
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
    );
    println!("window = {} s after a 0.6 s warm-up, {} windows per cell, median; upload = {} MiB pieces cycled over the whole arena into a ring of {} VRAM slots ({} copy stream(s) per card); GB/s = 1e9 bytes/s", cfg.secs, cfg.runs, CHUNK >> 20, cfg.slots, cfg.streams);
    check_lane(&arena);
    if sections.contains(&5) {
        println!("\n[5] lane kernel micro-benchmark");
        lane_micro(&arena);
    }
    let two = cfg.devs.len() > 1;
    let mut nop = || 0.0;

    let mut alone_sum = Vec::new();
    let mut alone_lane = Vec::new();
    let mut alone_fast = Vec::new();
    if sections.contains(&1) {
        println!("\n[1] CPU readers alone (total GB/s)");
        println!("{:>8} {:>12} {:>14} {:>14} {:>16} {:>16}", "threads", "read+sum", "lane ds-quant", "lane AVX2", "ds-quant/thread", "AVX2/thread");
        for &n in &threads {
            let a = med_windows(&arena, &cfg, Some((ReadMode::Sum, n)), &[], false, &mut nop).read;
            let b = med_windows(&arena, &cfg, Some((ReadMode::Lane, n)), &[], false, &mut nop).read;
            alone_sum.push(a);
            alone_lane.push(b);
            let c = med_windows(&arena, &cfg, Some((ReadMode::LaneFast, n)), &[], false, &mut nop).read;
            alone_fast.push(c);
            println!("{:>8} {:>12.1} {:>14.2} {:>14.2} {:>16.3} {:>16.3}", n, a, b, c, b / n as f64, c / n as f64);
        }
    }
    let mut up_alone = Vec::new();
    if sections.contains(&2) {
        println!("\n[2] upload alone (GB/s per card)");
        for d in &cfg.devs {
            let w = med_windows(&arena, &cfg, None, &[*d], false, &mut nop);
            println!("card {d} alone: {}", fmt_up(&w.up));
            up_alone.push(w.up[0]);
        }
        if two {
            let w = med_windows(&arena, &cfg, None, &cfg.devs, false, &mut nop);
            println!("cards {:?} at once: {} (sum {:.1})", cfg.devs, fmt_up(&w.up), w.up.iter().sum::<f64>());
        }
    }
    if sections.contains(&3) {
        println!("\n[3] readers and upload together on the same arena (GB/s: read total | upload per card{})", if two { " | upload sum | read+upload sum" } else { " | read+upload sum" });
        println!("{:>8} {:>5} {:>10} {:>14} {:>10} {:>10}", "threads", "mode", "read", "upload", "up sum", "total");
        for (i, &n) in threads.iter().enumerate() {
            for mode in [ReadMode::Sum, ReadMode::LaneFast, ReadMode::Lane] {
                let w = med_windows(&arena, &cfg, Some((mode, n)), &cfg.devs, false, &mut nop);
                let us: f64 = w.up.iter().sum();
                let alone = match mode { ReadMode::Sum => alone_sum.get(i), ReadMode::Lane => alone_lane.get(i), ReadMode::LaneFast => alone_fast.get(i) };
                println!(
                    "{:>8} {:>5} {:>10.1} {:>14} {:>10.1} {:>10.1}{}",
                    n,
                    match mode { ReadMode::Sum => "sum", ReadMode::Lane => "lane", ReadMode::LaneFast => "avx2" },
                    w.read,
                    fmt_up(&w.up),
                    us,
                    w.read + us,
                    alone.map(|a| format!("   (readers alone {a:.1})")).unwrap_or_default()
                );
            }
        }
    }
    if sections.contains(&6) {
        println!("\n[6] {cthreads} sum-readers paced to a total cap (GB/s), upload on {:?}: who gets what when the readers are not greedy", cfg.devs);
        println!("{:>10} {:>10} {:>14} {:>10}", "cap", "read", "upload", "total");
        for cap in [0.0, 50.0, 40.0, 35.0, 30.0, 20.0] {
            let c2 = Cfg { cap, ..cfg.clone() };
            let w = med_windows(&arena, &c2, Some((ReadMode::Sum, cthreads)), &cfg.devs, false, &mut nop);
            println!("{:>10} {:>10.1} {:>14} {:>10.1}", if cap == 0.0 { "none".to_string() } else { format!("{cap}") }, w.read, fmt_up(&w.up), w.read + w.up.iter().sum::<f64>());
        }
    }
    if sections.contains(&4) {
        println!("\n[4] GPU compute (fused GEMV token equivalent, {n_layers} layers x 6 IQ1_M experts, T = {t}, VRAM-resident, CUDA graph) beside an upload on card {}", cfg.devs[0]);
        let set = build_set(n_layers);
        let one = std::slice::from_ref(&cfg.devs[0]);
        // iterations so that the timed part lasts about 2 s
        let probe = ok(ds_cuda::bench_token_sustained(&set.layers, set.n_layers, t, 50, false));
        let iters = ((2000.0 / probe) as usize).max(100);
        println!("{:.1} MB of weights per token equivalent; {iters} graphs per run (probe {probe:.3} ms)", set.bytes_per_token as f64 / 1e6);
        println!("{:<44} {:>9} {:>9} {:>9} {:>14}", "case", "ms/token", "slowdown", "read GB/s", "upload GB/s");
        let mut base = 0.0;
        let mut cases: Vec<(String, Option<(ReadMode, usize)>, &[i32])> = vec![("compute alone".into(), None, &[])];
        cases.push(("+ upload (1 stream, ring of slots)".into(), None, one));
        cases.push((format!("+ {cthreads} readers (sum), no upload"), Some((ReadMode::Sum, cthreads)), &[]));
        cases.push((format!("+ upload + {cthreads} readers (sum)"), Some((ReadMode::Sum, cthreads)), one));
        cases.push((format!("+ upload + {cthreads} readers (lane AVX2)"), Some((ReadMode::LaneFast, cthreads)), one));
        for (name, rd, up) in cases {
            let layers = &set.layers;
            let mut f = || {
                let mut v = Vec::new();
                for _ in 0..1 {
                    v.push(ok(ds_cuda::bench_token_sustained(layers, set.n_layers, t, iters, false)));
                }
                v[0]
            };
            let w = med_windows(&arena, &cfg, rd, up, true, &mut f);
            if base == 0.0 {
                base = w.work;
            }
            println!("{:<44} {:>9.3} {:>8.1}% {:>9} {:>14}", name, w.work, (w.work / base - 1.0) * 100.0, if rd.is_some() { format!("{:.1}", w.read) } else { "-".into() }, if up.is_empty() { "-".into() } else { fmt_up(&w.up) });
        }
    }
}

/// Hand-written IQ1_M row dot (f32, AVX2 + FMA): same decode as ds-quant `iq1_m`, grid from ds-quant's table.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq1m_dot_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let grid = ds_quant::tables::IQ1S_GRID.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let nb = row.len() / 56;
    for b in 0..nb {
        let p = row.as_ptr().add(b * 56);
        let u16at = |o: usize| (p.add(o) as *const u16).read_unaligned();
        let sc = [u16at(48), u16at(50), u16at(52), u16at(54)];
        let d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = ds_quant::fp::f16_to_f32(d16);
        let xb = x.as_ptr().add(b * 256);
        for ib in 0..8 {
            let qs = p.add(4 * ib);
            let qh0 = *p.add(32 + 2 * ib) as usize;
            let qh1 = *p.add(33 + 2 * ib) as usize;
            let s = sc[ib / 2];
            let sh = 6 * (ib % 2);
            let dl1 = d * (2 * ((s >> sh) & 7) as i32 + 1) as f32;
            let dl2 = d * (2 * ((s >> (sh + 3)) & 7) as i32 + 1) as f32;
            let idx = [*qs as usize | ((qh0 << 8) & 0x700), *qs.add(1) as usize | ((qh0 << 4) & 0x700), *qs.add(2) as usize | ((qh1 << 8) & 0x700), *qs.add(3) as usize | ((qh1 << 4) & 0x700)];
            let dl = [if qh0 & 0x08 != 0 { -0.125f32 } else { 0.125 }, if qh0 & 0x80 != 0 { -0.125 } else { 0.125 }, if qh1 & 0x08 != 0 { -0.125 } else { 0.125 }, if qh1 & 0x80 != 0 { -0.125 } else { 0.125 }];
            let mut t = [_mm256_setzero_ps(); 4];
            for l in 0..4 {
                let g = _mm_cvtsi64_si128(*grid.add(idx[l]) as i64);
                let gf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(g));
                let xv = _mm256_loadu_ps(xb.add(32 * ib + 8 * l));
                t[l] = _mm256_mul_ps(_mm256_add_ps(gf, _mm256_set1_ps(dl[l])), xv);
            }
            acc = _mm256_fmadd_ps(_mm256_add_ps(t[0], t[1]), _mm256_set1_ps(dl1), acc);
            acc = _mm256_fmadd_ps(_mm256_add_ps(t[2], t[3]), _mm256_set1_ps(dl2), acc);
        }
    }
    let mut o = [0f32; 8];
    _mm256_storeu_ps(o.as_mut_ptr(), acc);
    o.iter().sum()
}

fn iq1m_dot_fast(row: &[u8], x: &[f32], xs: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { iq1m_dot_b(row, x, xs) };
        }
    }
    ds_quant::decode_and_dot(QuantFormat::IQ1M, row, x).unwrap()
}

fn iq1m_dot(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { iq1m_dot_avx2(row, x) };
        }
    }
    ds_quant::decode_and_dot(QuantFormat::IQ1M, row, x).unwrap()
}

/// Checks the hand-written kernel against ds-quant on rows of the arena data.
fn check_lane(arena: &Arena) {
    let x: Vec<f32> = (0..K).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
    let xs: Vec<f32> = x.chunks(8).map(|c| c.iter().sum()).collect();
    let p = arena.ptrs()[0] as *const u8;
    let mut worst = 0.0f64;
    for r in 0..200 {
        let row = unsafe { std::slice::from_raw_parts(p.add(r * 1120), 1120) };
        let a = ds_quant::decode_and_dot_f64(QuantFormat::IQ1M, row, &x).unwrap();
        let b = iq1m_dot_fast(row, &x, &xs) as f64;
        worst = worst.max((a - b).abs() / (a.abs() + 1.0));
    }
    println!("lane check: hand-written AVX2 kernel (variant B) vs ds-quant on 200 rows, worst relative difference {worst:.2e}");
    if worst > 1e-3 {
        die("fast lane kernel disagrees with ds-quant");
    }
}

/// Variant B: vector index build, one gather per 32 values, the +-1/8 shift taken out of the inner product
/// (sum over a group of (g + delta) * x = g.x + delta * sum(x)), so `xs` (group sums of x, 640 values) is precomputed once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq1m_dot_b(row: &[u8], x: &[f32], xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let grid = ds_quant::tables::IQ1S_GRID.as_ptr() as *const i64;
    let mut acc = _mm256_setzero_ps();
    let mut accd = _mm_setzero_ps();
    let nb = row.len() / 56;
    let sl = _mm_setr_epi32(8, 4, 0, 32);
    let sr = _mm_setr_epi32(32, 32, 32, 4);
    let m700 = _mm_set1_epi32(0x700);
    let bits = _mm_setr_epi32(0x8, 0x80, 0x800, 0x8000);
    let pos = _mm_set1_ps(0.125);
    let neg = _mm_set1_ps(-0.125);
    for b in 0..nb {
        let p = row.as_ptr().add(b * 56);
        let sc = (p.add(48) as *const u64).read_unaligned();
        let s0 = sc as u16;
        let s1 = (sc >> 16) as u16;
        let s2 = (sc >> 32) as u16;
        let s3 = (sc >> 48) as u16;
        let d16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16 as i32)));
        let scs = [s0, s1, s2, s3];
        let xb = x.as_ptr().add(b * 256);
        let xsb = xs.as_ptr().add(b * 32);
        for ib in 0..8 {
            let qs = _mm_cvtsi32_si128((p.add(4 * ib) as *const i32).read_unaligned());
            let v16 = (p.add(32 + 2 * ib) as *const u16).read_unaligned() as i32;
            let vb = _mm_set1_epi32(v16);
            let hi = _mm_and_si128(_mm_or_si128(_mm_sllv_epi32(vb, sl), _mm_srlv_epi32(vb, sr)), m700);
            let idx = _mm_or_si128(_mm_cvtepu8_epi32(qs), hi);
            let g = _mm256_i32gather_epi64(grid, idx, 8);
            let delta = _mm_blendv_ps(pos, neg, _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(vb, bits), bits)));
            let s = scs[ib / 2] as u32;
            let sh = 6 * (ib % 2) as u32;
            let dl1 = d * (2 * ((s >> sh) & 7) + 1) as f32;
            let dl2 = d * (2 * ((s >> (sh + 3)) & 7) + 1) as f32;
            let lo = _mm256_castsi256_si128(g);
            let hi = _mm256_extracti128_si256(g, 1);
            let x0 = _mm256_loadu_ps(xb.add(32 * ib));
            let x1 = _mm256_loadu_ps(xb.add(32 * ib + 8));
            let x2 = _mm256_loadu_ps(xb.add(32 * ib + 16));
            let x3 = _mm256_loadu_ps(xb.add(32 * ib + 24));
            let t01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), x0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), x1));
            let t23 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), x2, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), x3));
            acc = _mm256_fmadd_ps(t01, _mm256_set1_ps(dl1), acc);
            acc = _mm256_fmadd_ps(t23, _mm256_set1_ps(dl2), acc);
            let dls = _mm_setr_ps(dl1, dl1, dl2, dl2);
            accd = _mm_fmadd_ps(_mm_mul_ps(delta, dls), _mm_loadu_ps(xsb.add(4 * ib)), accd);
        }
    }
    let mut o = [0f32; 8];
    _mm256_storeu_ps(o.as_mut_ptr(), acc);
    let mut od = [0f32; 4];
    _mm_storeu_ps(od.as_mut_ptr(), accd);
    o.iter().sum::<f32>() + od.iter().sum::<f32>()
}

/// Single thread, data resident in L2 (one 1 MB chunk, repeated): decode-and-dot rate of each kernel variant, GB/s of weight bytes.
fn lane_micro(arena: &Arena) {
    let x: Vec<f32> = (0..K).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
    let xs: Vec<f32> = x.chunks(8).map(|c| c.iter().sum()).collect();
    let p = arena.ptrs()[0] as *const u8;
    let rows = 896;
    let mut worst = 0.0f64;
    for r in 0..200 {
        let row = unsafe { std::slice::from_raw_parts(p.add(r * 1120), 1120) };
        let a = ds_quant::decode_and_dot_f64(QuantFormat::IQ1M, row, &x).unwrap();
        let b = unsafe { iq1m_dot_b(row, &x, &xs) } as f64;
        worst = worst.max((a - b).abs() / (a.abs() + 1.0));
    }
    println!("variant B check vs ds-quant: worst relative difference {worst:.2e}");
    let run = |name: &str, f: &dyn Fn(&[u8]) -> f64| {
        let mut best = 0.0f64;
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut acc = 0.0;
            for _ in 0..50 {
                for r in 0..rows {
                    acc += f(unsafe { std::slice::from_raw_parts(p.add(r * 1120), 1120) });
                }
            }
            std::hint::black_box(acc);
            best = best.max(50.0 * rows as f64 * 1120.0 / t0.elapsed().as_secs_f64() / 1e9);
        }
        println!("  {name}: {best:.2} GB/s of weights, 1 thread, L2-resident (best of 3)");
    };
    run("ds-quant decode_and_dot_f64", &|r| ds_quant::decode_and_dot_f64(QuantFormat::IQ1M, r, &x).unwrap());
    run("variant A (scalar index, per-group delta)", &|r| iq1m_dot(r, &x) as f64);
    run("variant B (gather, delta folded out)", &|r| unsafe { iq1m_dot_b(r, &x, &xs) } as f64);
}
