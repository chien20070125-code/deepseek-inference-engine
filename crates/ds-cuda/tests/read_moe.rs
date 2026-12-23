//! The expert half of the bulk reader (ds_cuda::read_moe) against ds-ref's expert sums (f32 weights and rows, f64 sums),
//! and bit equality under any share of resident experts and any processing order.
//! Synthetic weights run by default; the real layers are `--ignored` (model: DSRS_MODEL, picks: DSRS_REF_RUNS).
//! GPU test: run with --release --test-threads=1.

use ds_cuda::layer::Share;
use ds_cuda::read::BEHIND;
use ds_cuda::read_moe::{Entry, ExpertPtrs, Few, Help, HelpRoom, Helped, MoeCfg, MoeIo, MoeStats, Next, ReadMoe, D, PICKS};
use ds_cuda::{sync, synth, DevBuf, HostBuf, WFmt};
use ds_gguf::GgufSet;
use ds_quant::QuantFormat;
use ds_ref::mat::{dot, Mat};
use ds_ref::ops::swiglu;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FF: usize = 2304;
const THREADS: usize = 4;

/// One expert's GGUF bytes, gate | up | down, in page-locked host memory.
struct Expert {
    blob: HostBuf,
    len: [usize; 3],
    fmt: [u32; 3],
}

impl Expert {
    fn new(parts: [Vec<u8>; 3], fmt: [u32; 3]) -> Expert {
        let len = [parts[0].len(), parts[1].len(), parts[2].len()];
        let mut blob = HostBuf::new(len.iter().sum()).unwrap();
        let mut at = 0;
        for p in &parts {
            blob.as_mut_slice()[at..at + p.len()].copy_from_slice(p);
            at += p.len();
        }
        Expert { blob, len, fmt }
    }
    fn part(&mut self, i: usize) -> &[u8] {
        let at: usize = self.len[..i].iter().sum();
        let n = self.len[i];
        &self.blob.as_mut_slice()[at..at + n]
    }
    fn ptrs(&mut self) -> ExpertPtrs {
        let p = self.blob.as_mut_slice().as_ptr();
        // SAFETY: offsets inside the blob.
        unsafe { ExpertPtrs { gate: p, up: p.add(self.len[0]), down: p.add(self.len[0] + self.len[1]) } }
    }
    fn mat(&mut self, i: usize) -> Mat {
        let (k, rows) = if i < 2 { (D, FF) } else { (FF, D) };
        let fmt = QuantFormat::from_ggml_type(self.fmt[i]).unwrap();
        Mat { fmt, k, rows, data: Arc::new(self.part(i).to_vec()), off: 0 }
    }
}

/// y[t] = W x[t] with ds-ref's row decode and dot; every matrix row is decoded once.
fn matmul(w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    matmul_by(w, xs, |a, b| dot(a, b) as f32)
}

fn matmul_by(w: &Mat, xs: &[Vec<f32>], dot: fn(&[f32], &[f32]) -> f32) -> Vec<Vec<f32>> {
    let per = w.rows.div_ceil(THREADS);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS)
            .map(|t| {
                s.spawn(move || {
                    let mut buf = vec![0.0f32; w.k];
                    let mut out = Vec::new();
                    for r in (t * per).min(w.rows)..((t + 1) * per).min(w.rows) {
                        w.decode_row(r, &mut buf);
                        out.extend(xs.iter().map(|x| dot(&buf, x)));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let flat: Vec<f32> = parts.concat();
    (0..xs.len()).map(|t| (0..w.rows).map(|r| flat[r * xs.len() + t]).collect()).collect()
}

/// The rows of one call, on the host.
struct Rows {
    s: usize,
    x: Vec<f32>,
    picks: Vec<u16>,
    w: Vec<f32>,
}

/// A row as kernels/read_q8.cu takes it: 64 values are bytes with one scale, the largest is 127.
fn bytes(x: &[f32]) -> Vec<f32> {
    x.chunks(64)
        .flat_map(|v| {
            let top = v.iter().fold(0f32, |m, a| m.max(a.abs()));
            v.iter().map(move |a| if top > 0.0 { (a * (127.0 / top)).round_ties_even() * (top / 127.0) } else { 0.0 })
        })
        .collect()
}

/// The expert sums as ds-ref computes them (ARCH 2.3, without the shared expert).
fn reference(rows: &Rows, experts: &mut [Option<Expert>]) -> Vec<f64> {
    reference_of(rows, experts, |x| x.to_vec(), |a, b| dot(a, b) as f32)
}

/// The same with what goes into every product changed before.
fn reference_of(rows: &Rows, experts: &mut [Option<Expert>], input: fn(&[f32]) -> Vec<f32>, dot: fn(&[f32], &[f32]) -> f32) -> Vec<f64> {
    let matmul = |w: &Mat, xs: &[Vec<f32>]| matmul_by(w, xs, dot);
    let mut y = vec![0.0f64; rows.s * D];
    for (e, ex) in experts.iter_mut().enumerate() {
        let uses: Vec<(usize, f32)> = (0..rows.s * PICKS).filter(|&i| rows.picks[i] as usize == e).map(|i| (i / PICKS, rows.w[i])).collect();
        if uses.is_empty() {
            continue;
        }
        let ex = ex.as_mut().expect("picked expert loaded");
        let xs: Vec<Vec<f32>> = uses.iter().map(|&(r, _)| input(&rows.x[r * D..(r + 1) * D])).collect();
        let g = matmul(&ex.mat(0), &xs);
        let u = matmul(&ex.mat(1), &xs);
        let h: Vec<Vec<f32>> = g.iter().zip(&u).map(|(g, u)| input(&g.iter().zip(u).map(|(&g, &u)| swiglu(g, u, 10.0)).collect::<Vec<_>>())).collect();
        let dn = matmul(&ex.mat(2), &h);
        for (t, &(r, w)) in uses.iter().enumerate() {
            for i in 0..D {
                y[r * D + i] += w as f64 * dn[t][i] as f64;
            }
        }
    }
    y
}

/// (worst row's |y - ref|_2 / |ref|_2, worst element's |y - ref| / largest |ref| of its row)
fn errors(y: &[f32], r: &[f64]) -> (f64, f64) {
    let (mut l2, mut el) = (0.0f64, 0.0f64);
    for (y, r) in y.chunks(D).zip(r.chunks(D)) {
        let (mut num, mut den, mut worst, mut top) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in y.iter().zip(r) {
            let d = a as f64 - b;
            num += d * d;
            den += b * b;
            worst = worst.max(d.abs());
            top = top.max(b.abs());
        }
        assert!(num.is_finite() && den > 0.0, "non-finite output or empty reference row");
        l2 = l2.max((num / den).sqrt());
        el = el.max(worst / top);
    }
    (l2, el)
}

#[derive(Clone, Copy)]
struct Run {
    full_f32: bool,
    q8: bool,
    gemv_max: i32,
    group: i32,
    /// expert e is in VRAM when this is true
    resident: fn(usize) -> bool,
    reverse: bool,
    /// three separate host copies per expert instead of one blob
    split_host: bool,
}

const RUN: Run = Run { full_f32: false, q8: false, gemv_max: ds_cuda::read_moe::GEMV_MAX_ROWS, group: 4, resident: |_| false, reverse: false, split_host: false };

fn gpu(rows: &Rows, experts: &mut [Option<Expert>], run: Run, y0: &[f32]) -> (Vec<f32>, MoeStats) {
    let n = experts.len();
    let fmt = experts.iter().flatten().next().unwrap().fmt;
    let mut cfg = MoeCfg::new(fmt[0], fmt[1], fmt[2], rows.s);
    cfg.n_experts = n as i32;
    cfg.full_f32 = run.full_f32 as i32;
    cfg.q8 = run.q8 as i32;
    cfg.gemv_max_rows = run.gemv_max;
    cfg.slots = run.group;
    let mut moe = ReadMoe::new(&cfg).unwrap();
    if run.reverse {
        moe.order = Some((0..n as u16).rev().collect());
    }
    let mut host = vec![ExpertPtrs::NONE; n];
    let mut res = vec![ExpertPtrs::NONE; n];
    let (mut vram, mut apart) = (Vec::new(), Vec::new());
    for (e, ex) in experts.iter_mut().enumerate() {
        let Some(ex) = ex else { continue };
        host[e] = ex.ptrs();
        if (run.resident)(e) {
            let b: Vec<DevBuf> = (0..3).map(|i| DevBuf::from_slice(ex.part(i)).unwrap()).collect();
            res[e] = ExpertPtrs { gate: b[0].ptr() as *const u8, up: b[1].ptr() as *const u8, down: b[2].ptr() as *const u8 };
            vram.push(b);
            host[e] = ExpertPtrs::NONE; // a resident expert must not be read from the host
        } else if run.split_host {
            let b: Vec<Vec<u8>> = (0..3).map(|i| ex.part(i).to_vec()).collect();
            host[e] = ExpertPtrs { gate: b[0].as_ptr(), up: b[1].as_ptr(), down: b[2].as_ptr() };
            apart.push(b);
        }
    }
    let x = DevBuf::from_slice(&rows.x).unwrap();
    let picks = DevBuf::from_slice(&rows.picks).unwrap();
    let w = DevBuf::from_slice(&rows.w).unwrap();
    let y = DevBuf::from_slice(y0).unwrap();
    let io = MoeIo { x: x.ptr() as *const f32, picks: picks.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s: rows.s, stream: std::ptr::null_mut() };
    // SAFETY: the buffers above have the sizes of `rows`, the expert buffers are whole matrices and live until sync.
    let st = unsafe { moe.run(&io, &host, &res) }.unwrap();
    sync().unwrap();
    let mut out = vec![0.0f32; rows.s * D];
    y.download(0, &mut out).unwrap();
    (out, st)
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

/// Six distinct experts per row; experts 0..3 are popular (GEMM path), the rest get few rows (GEMV path).
fn skewed_picks(s: usize, n: usize, seed: u64) -> (Vec<u16>, Vec<f32>) {
    let mut r = synth::Rng::new(seed);
    let mut picks = Vec::new();
    let mut w = Vec::new();
    for _ in 0..s {
        let mut p: Vec<u16> = Vec::new();
        while p.len() < PICKS {
            let v = r.next_u64();
            let e = if p.len() < 3 { v % 4 } else { v % n as u64 } as u16;
            if !p.contains(&e) {
                p.push(e);
            }
        }
        picks.extend(p);
        w.extend((0..PICKS).map(|_| 0.05 + 0.2 * (r.unit() + 1.0)));
    }
    (picks, w)
}

fn check_identity(label: &str, rows: &Rows, experts: &mut [Option<Expert>]) {
    identity(label, rows, experts, RUN)
}

fn identity(label: &str, rows: &Rows, experts: &mut [Option<Expert>], like: Run) {
    let zero = vec![0.0f32; rows.s * D];
    let (base, st) = gpu(rows, experts, like, &zero);
    eprintln!("{label}: {} experts with rows, {} streamed, {} by GEMV, {} by cuBLAS", st.experts, st.streamed, st.gemv_experts, st.gemm_experts);
    assert_eq!(st.streamed, st.experts);
    let variants: [(&str, Run); 6] = [
        ("all resident", Run { resident: |_| true, ..like }),
        ("every second resident", Run { resident: |e| e % 2 == 0, ..like }),
        ("every fourth streamed, group 1", Run { resident: |e| e % 4 != 1, group: 1, ..like }),
        ("reverse order, group 3", Run { reverse: true, group: 3, ..like }),
        ("reverse order, half resident", Run { reverse: true, resident: |e| e % 3 == 0, ..like }),
        ("separate host pointers", Run { split_host: true, group: 8, ..like }),
    ];
    for (name, v) in variants {
        let (y, st) = gpu(rows, experts, v, &zero);
        assert_eq!(bits(&y), bits(&base), "{label}: {name}");
        eprintln!("{label}: bit-identical: {name} ({} of {} streamed)", st.streamed, st.experts);
    }
    // the call adds to Y
    let y0: Vec<f32> = (0..rows.s * D).map(|i| ((i % 977) as f32 - 488.0) / 97.0).collect();
    let (y, _) = gpu(rows, experts, Run { resident: |e| e % 2 == 1, ..like }, &y0);
    let want: Vec<f32> = y0.iter().zip(&base).map(|(a, b)| a + b).collect();
    assert_eq!(bits(&y), bits(&want), "{label}: Y is added to");
}

/// The three paths against the reference. Returns the worst row error of the fp16 path.
fn check_accuracy(label: &str, rows: &Rows, experts: &mut [Option<Expert>]) -> f64 {
    let want = reference(rows, experts);
    let zero = vec![0.0f32; rows.s * D];
    let mut fp16 = 0.0;
    for (name, run, limit) in [
        ("GEMV f32", Run { gemv_max: i32::MAX, ..RUN }, 1e-4),
        ("cuBLAS f32", Run { full_f32: true, gemv_max: 0, ..RUN }, 1e-4),
        ("cuBLAS fp16", Run { gemv_max: 0, ..RUN }, 2e-3),
        ("default (by row count)", RUN, 2e-3),
    ] {
        let (y, st) = gpu(rows, experts, run, &zero);
        let (l2, el) = errors(&y, &want);
        eprintln!("{label}: {name}: worst row rel L2 {l2:.2e}, worst element/row max {el:.2e} (GEMV {}, cuBLAS {} experts)", st.gemv_experts, st.gemm_experts);
        assert!(l2 < limit, "{label}: {name}: {l2:.2e}");
        if name == "cuBLAS fp16" {
            fp16 = l2;
        }
    }
    fp16
}

fn synthetic(fmt: [WFmt; 3], n: usize) -> Vec<Option<Expert>> {
    (0..n as u64)
        .map(|e| {
            let m = |i: usize, rows: usize, k: usize| synth::matrix(fmt[i], rows, k, 100 * e + i as u64 + 1);
            Some(Expert::new([m(0, FF, D), m(1, FF, D), m(2, D, FF)], [fmt[0].id() as u32, fmt[1].id() as u32, fmt[2].id() as u32]))
        })
        .collect()
}

#[test]
fn synthetic_weights_match_the_reference_and_do_not_depend_on_residency_or_order() {
    for (label, fmt) in [("IQ2_XXS/IQ1_M", [WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ1M]), ("IQ1_M/IQ2_XS/IQ2_XS", [WFmt::IQ1M, WFmt::IQ2XS, WFmt::IQ2XS])] {
        let (n, s) = (12, 24);
        let mut experts = synthetic(fmt, n);
        let mut r = synth::Rng::new(5);
        let (picks, w) = skewed_picks(s, n, 11);
        let rows = Rows { s, x: (0..s * D).map(|_| r.unit() * 0.3).collect(), picks, w };
        check_accuracy(label, &rows, &mut experts);
        check_identity(label, &rows, &mut experts);
    }
}

/// All pairs of formats, experts with one row to 5,000, in units of up to 64 rows: the products of rows in 8 bits, to the last few bits of f32, the same bits wherever an
/// expert is and whatever else is in a launch, and how far they are from the products of the rows themselves.
#[test]
fn rows_in_8_bits() {
    use WFmt::{IQ1M, IQ2XS, IQ2XXS};
    for (i, fmt) in [[IQ2XXS, IQ2XXS, IQ1M], [IQ1M, IQ1M, IQ2XS], [IQ2XS, IQ2XS, IQ2XXS], [IQ1M; 3], [IQ2XXS; 3], [IQ2XS; 3]].into_iter().enumerate() {
        let (n, s) = (12, 24);
        let mut experts = synthetic(fmt, n);
        let mut r = synth::Rng::new(80 + i as u64);
        let (picks, w) = skewed_picks(s, n, 81);
        let mut x: Vec<f32> = (0..s * D).map(|_| r.unit() * 0.3).collect();
        x[3 * D..3 * D + 64].fill(0.0); // a scale of nothing
        x[5 * D + 700] = 40.0; // and one value far above the others
        let rows = Rows { s, x, picks, w };
        let q8 = Run { q8: true, gemv_max: 0, ..RUN };
        let zero = vec![0.0f32; s * D];
        let (exact, want) = (reference(&rows, &mut experts), reference_of(&rows, &mut experts, bytes, |a, b| a.iter().zip(b).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32));
        let (y, st) = gpu(&rows, &mut experts, q8, &zero);
        let each = |want: &[f64]| y.chunks(D).zip(want.chunks(D)).map(|(y, w)| errors(y, w).0).collect::<Vec<_>>();
        let (mut near, mut far) = (each(&want), each(&exact));
        // a value of the hidden layer on the border of two bytes may become the other one: that alone moves a row by about 1e-3
        near.sort_by(f64::total_cmp);
        let outlier = far.remove(5);
        let far = far.iter().fold(0f64, |m, &v| m.max(v));
        eprintln!("{fmt:?}: rows from the reference {:.1e} (a third of them), {:.1e}, {:.1e} at most; from the rows in f32 {far:.1e}, with a value far above the others {outlier:.1e}", near[8], near[16], near[23]);
        assert!(near[23] < 3e-3 && far < 2e-2 && outlier < 0.1 && st.gemm_experts == st.experts, "{fmt:?}: {near:?}, {far:.2e}, {outlier:.2e}");
        if i < 3 {
            identity(&format!("{fmt:?}"), &rows, &mut experts, q8);
        }
        for s in [1, 17, 100, 1500, 10_000] {
            if s > 100 && i > 0 {
                continue;
            }
            let (rows, want) = tiled(&rows, &want, s);
            let zero = vec![0.0f32; s * D];
            let (z, _) = gpu(&rows, &mut experts, Run { resident: |e| e % 3 == 0, group: 5, ..q8 }, &zero);
            // a row has the bits that it has alone
            for (r, z) in z.chunks(D).enumerate() {
                assert!(bits(z) == bits(&y[r % 24 * D..][..D]), "{fmt:?}: row {r} of {s}");
            }
            let (l2, _) = errors(&z, &want);
            assert!(l2 < 5e-3, "{fmt:?}, S {s}: {l2:.2e}");
        }
    }
}

/// Times of a call with all experts in VRAM, by rows an expert has: by GEMVs and cuBLAS, and with rows in 8 bits. DSRS_EXPERTS: how many experts, DSRS_FMT: only one of the three kinds.
#[test]
#[ignore = "a measurement"]
fn times_of_rows_in_8_bits() {
    use WFmt::{IQ1M, IQ2XS, IQ2XXS};
    let n = std::env::var("DSRS_EXPERTS").map_or(48, |v| v.parse().unwrap());
    let only = std::env::var("DSRS_FMT").map_or(9, |v| v.parse().unwrap());
    for (i, fmt) in [[IQ1M; 3], [IQ2XXS, IQ2XXS, IQ1M], [IQ2XS, IQ2XS, IQ1M]].into_iter().enumerate() {
        if only != 9 && only != i {
            continue;
        }
        let mut experts = synthetic(fmt, n);
        let vram: Vec<Vec<DevBuf>> = experts.iter_mut().map(|e| (0..3).map(|i| DevBuf::from_slice(e.as_mut().unwrap().part(i)).unwrap()).collect()).collect();
        let res: Vec<ExpertPtrs> = vram.iter().map(|b| ExpertPtrs { gate: b[0].ptr() as *const u8, up: b[1].ptr() as *const u8, down: b[2].ptr() as *const u8 }).collect();
        let sizes = std::env::var("DSRS_ROWS").map_or(vec![2, 8, 16, 32, 64, 128, 256, 512], |v| v.split(',').map(|n| n.parse().unwrap()).collect::<Vec<usize>>());
        for each in sizes {
            let s = each * n / PICKS;
            let mut r = synth::Rng::new(5);
            let picks: Vec<u16> = (0..s).flat_map(|r| (0..PICKS).map(move |k| ((r * PICKS + k) % n) as u16)).collect();
            let rows = Rows { s, x: (0..s * D).map(|_| r.unit() * 0.3).collect(), picks, w: vec![0.2; s * PICKS] };
            let f = |b: &[u8]| DevBuf::from_slice(b).unwrap();
            let raw = |v: &[f32]| v.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>();
            let (x, w, y) = (f(&raw(&rows.x)), f(&raw(&rows.w)), f(&vec![0u8; s * D * 4]));
            let picks = f(&rows.picks.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>());
            let io = MoeIo { x: x.ptr() as *const f32, picks: picks.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s, stream: std::ptr::null_mut() };
            let mut line = format!("{fmt:?} {each:4} rows an expert, {n} experts: us an expert");
            for (name, q8, gemv) in [("as now", 0, 32), ("8 bits", 1, 0)] {
                let mut cfg = MoeCfg::new(fmt[0].id() as u32, fmt[1].id() as u32, fmt[2].id() as u32, s);
                (cfg.n_experts, cfg.q8, cfg.gemv_max_rows, cfg.slots) = (n as i32, q8, gemv, 2);
                let mut moe = ReadMoe::new(&cfg).unwrap();
                let none = vec![ExpertPtrs::NONE; n];
                let mut t: Vec<f64> = (0..12)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        // SAFETY: the buffers above have the sizes of `rows` and live until sync.
                        unsafe { moe.run(&io, &none, &res) }.unwrap();
                        sync().unwrap();
                        t0.elapsed().as_secs_f64() * 1e6 / n as f64
                    })
                    .collect();
                t.sort_by(f64::total_cmp);
                line += &format!(", {name} {:.1}", t[4]);
            }
            println!("{line}");
        }
    }
}

#[test]
fn a_nan_row_stays_nan_and_the_others_do_not() {
    let mut experts = synthetic([WFmt::IQ2XXS; 3], 6);
    let mut r = synth::Rng::new(9);
    let mut x: Vec<f32> = (0..2 * D).map(|_| r.unit() * 0.3).collect();
    x[D + 7] = f32::NAN;
    let rows = Rows { s: 2, x, picks: [0u16, 1, 2, 3, 4, 5].repeat(2), w: vec![0.25; 2 * PICKS] };
    for run in [Run { gemv_max: i32::MAX, ..RUN }, Run { gemv_max: 0, ..RUN }, Run { gemv_max: 0, q8: true, ..RUN }] {
        let (y, _) = gpu(&rows, &mut experts, run, &vec![0.0; 2 * D]);
        assert!(y[..D].iter().all(|v| v.is_finite()));
        assert!(y[D..].iter().all(|v| v.is_nan()), "gemv_max {}: {} of {D} NaN", run.gemv_max, y[D..].iter().filter(|v| v.is_nan()).count());
    }
}

/// Computes the experts that at most `most` rows want, with ds-ref's products.
struct Other<'a> {
    experts: &'a mut [Option<Expert>],
    most: i32,
    /// The step that goes wrong.
    fail: &'static str,
    /// What it was asked, what it took, and how often it was waited for.
    copy: Vec<u8>,
    taken: Vec<usize>,
    waits: usize,
}

impl Other<'_> {
    fn step(&self, name: &str) -> Result<(), String> {
        assert!(self.fail != "panic" || name != "start", "as it was told to");
        if self.fail == name { Err(format!("{name} went wrong")) } else { Ok(()) }
    }
}

impl Help for Other<'_> {
    fn choose(&mut self, rows: &[i32], copy: &[u8], take: &mut [u8]) -> Result<(), String> {
        assert!(rows.iter().zip(copy).all(|(&r, &c)| r > 0 || c == 0) && take.iter().all(|&t| t == 0));
        // it wants more than it may have
        (0..rows.len()).filter(|&e| rows[e] <= self.most).for_each(|e| take[e] = 1);
        self.copy = copy.to_vec();
        self.taken = (0..rows.len()).filter(|&e| rows[e] <= self.most && copy[e] == 1).collect();
        self.step("choose")
    }

    fn start(&mut self, x: *const f32, y: *mut f32, n: usize, entries: &[Entry]) -> Result<(), String> {
        self.step("start")?;
        // SAFETY: `n` rows each.
        let (x, y) = unsafe { (std::slice::from_raw_parts(x, n * D), std::slice::from_raw_parts_mut(y, n * D)) };
        let groups: Vec<&[Entry]> = entries.chunk_by(|a, b| a.expert == b.expert).collect();
        assert_eq!(groups.iter().map(|g| g[0].expert).collect::<Vec<_>>(), self.taken);
        let mut sum = vec![0.0f64; n * D];
        for g in groups {
            let picks = g.iter().flat_map(|e| (0..PICKS).map(move |k| if k == 0 { e.expert as u16 } else { u16::MAX })).collect();
            let w = g.iter().flat_map(|e| (0..PICKS).map(move |_| e.w)).collect();
            let rows = Rows { s: g.len(), x: g.iter().flat_map(|e| x[e.row * D..][..D].to_vec()).collect(), picks, w };
            for (e, v) in g.iter().zip(reference(&rows, self.experts).chunks(D)) {
                sum[e.row * D..][..D].iter_mut().zip(v).for_each(|(a, b)| *a += b);
            }
        }
        y.iter_mut().zip(sum).for_each(|(a, b)| *a = b as f32);
        Ok(())
    }

    fn wait(&mut self) -> Result<(), String> {
        self.waits += 1;
        self.step("wait")
    }
}

#[test]
fn somebody_else_computes_the_experts_of_few_rows() {
    let fmt = [WFmt::IQ1M, WFmt::IQ1M, WFmt::IQ2XXS];
    let (n, s) = (14, 24);
    let mut experts = synthetic(fmt, n);
    let mut r = synth::Rng::new(21);
    let (picks, w) = skewed_picks(s, n, 23);
    let rows = Rows { s, x: (0..s * D).map(|_| r.unit() * 0.3).collect(), picks, w };
    let want = reference(&rows, &mut experts);
    let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
    // expert 5 is in VRAM
    let five = DevBuf::from_slice(experts[5].as_mut().unwrap().blob.as_mut_slice()).unwrap();
    let mut res = vec![ExpertPtrs::NONE; n];
    let (g, u) = (experts[5].as_ref().unwrap().len[0], experts[5].as_ref().unwrap().len[1]);
    // SAFETY: offsets inside the blob.
    res[5] = unsafe { ExpertPtrs { gate: five.ptr() as *const u8, up: (five.ptr() as *const u8).add(g), down: (five.ptr() as *const u8).add(g + u) } };

    let mut cfg = MoeCfg::new(29, 29, 16, s);
    (cfg.n_experts, cfg.slots) = (n as i32, 4);
    let mut moe = ReadMoe::new(&cfg).unwrap();
    let (x, p, w) = (DevBuf::from_slice(&rows.x).unwrap(), DevBuf::from_slice(&rows.picks).unwrap(), DevBuf::from_slice(&rows.w).unwrap());
    let y = DevBuf::from_slice(&vec![0.0f32; s * D]).unwrap();
    let mut call = |next: Option<&Next>, help: Option<Helped>| -> (Result<MoeStats, String>, Vec<f32>) {
        y.upload(0, &vec![0.0f32; s * D]).unwrap();
        let io = MoeIo { x: x.ptr() as *const f32, picks: p.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s, stream: std::ptr::null_mut() };
        // SAFETY: as in `gpu`.
        let st = unsafe { moe.run_on(&io, &host, &res, next, None, help) }.map_err(|e| e.text);
        sync().unwrap();
        let mut out = vec![0.0f32; s * D];
        y.download(0, &mut out).unwrap();
        (st, out)
    };
    let (st, plain) = call(None, None);
    let st = st.unwrap();
    assert_eq!((st.streamed, st.helped), (st.experts - 1, 0));

    let room = HelpRoom::new(s).unwrap();
    let mut other = Other { experts: &mut experts, most: 8, fail: "", copy: Vec::new(), taken: Vec::new(), waits: 0 };
    let (sh, y1) = call(None, Some(Helped { help: &mut other, room: Some(&room) }));
    let sh = sh.unwrap();
    assert!(other.copy[5] == 0 && !other.taken.contains(&5) && other.taken.len() > 4, "{:?}", other.taken);
    assert_eq!((sh.helped as usize, sh.streamed + sh.helped, other.waits), (other.taken.len(), st.streamed, 1));
    let (l2, el) = errors(&y1, &want);
    println!("{} of {} experts by somebody else: worst row rel L2 {l2:.2e}, worst element/row max {el:.2e}", sh.helped, st.experts);
    assert!(l2 < 2e-3);
    assert_ne!(bits(&y1), bits(&plain), "it has not computed anything");
    let (_, again) = call(None, Some(Helped { help: &mut other, room: Some(&room) }));
    assert_eq!(bits(&again), bits(&y1), "the same help, the same bits");

    // the other card's call leaves them out
    let taken = other.taken.clone();
    let (sh, y2) = call(None, Some(Helped { help: &mut other, room: None }));
    assert_eq!((sh.unwrap().helped as usize, other.waits), (taken.len(), 2));
    let only = Rows { s, x: rows.x.clone(), picks: rows.picks.iter().map(|e| if taken.contains(&(*e as usize)) { u16::MAX } else { *e }).collect(), w: rows.w.clone() };
    let (l2, _) = errors(&y2, &reference(&only, other.experts));
    assert!(l2 < 2e-3, "without them: {l2:.2e}");

    // experts that the call before has asked for ahead stay with the bus, whether they have come or not
    let count = DevBuf::from_slice(&(0..n as u32).map(|e| if e == 6 || e == 9 { 40 } else { 0 }).collect::<Vec<u32>>()).unwrap();
    let next = Next { host: &host, resident: &res, count: count.ptr() as *const u32, format: [29, 29, 16], units: FF, most: 8 };
    call(Some(&next), None).0.unwrap();
    let (sh, y3) = call(None, Some(Helped { help: &mut other, room: Some(&room) }));
    assert_eq!((sh.unwrap().ahead, other.copy[6], other.copy[9]), (2, 2, 2));
    assert!(!other.taken.contains(&6) && !other.taken.contains(&9) && errors(&y3, &want).0 < 2e-3);

    // what goes wrong is told, and the next call is as good as ever
    for fail in ["choose", "start", "wait", "panic"] {
        let mut bad = Other { experts: &mut *other.experts, most: 8, fail, copy: Vec::new(), taken: Vec::new(), waits: 0 };
        let e = call(None, Some(Helped { help: &mut bad, room: Some(&room) })).0.unwrap_err();
        assert!(e == format!("{fail} went wrong") || (fail == "panic" && e.contains("panicked")), "{fail}: {e}");
        assert_eq!(bad.waits, (fail != "choose") as usize, "{fail}");
        assert_eq!(bits(&call(None, None).1), bits(&plain), "after {fail}");
    }
    let small = HelpRoom::new(3).unwrap();
    let e = call(None, Some(Helped { help: &mut other, room: Some(&small) })).0.unwrap_err();
    assert!(e.contains("too many rows for the helper"), "{e}");
    assert_eq!(bits(&call(None, None).1), bits(&plain));
}

/// The shortcut of [`Few`], written down once more: the picks (u16::MAX: left out) and weights of the rows, and how many picks went to another expert.
/// `behind`, `scores`: as [`Few`] has them.
fn without_few(rows: &Rows, behind: &[u16], scores: &[f32], n: usize, here: &[bool], (rho, skip, share): (f32, f32, f32)) -> (Vec<u16>, Vec<f32>, usize) {
    let want = |e: usize| rows.picks.iter().filter(|&&p| p as usize == e).count();
    let mut away: Vec<usize> = (0..n).filter(|&e| !here[e] && (1..=32).contains(&want(e))).collect();
    away.sort_by_key(|&e| (want(e), e));
    let most = (share as f64 * rows.picks.len() as f64) as usize;
    let mut sum = 0;
    let few: Vec<usize> = away.into_iter().take_while(|&e| { sum += want(e); sum <= most }).collect();
    let comes = |e: usize| here[e] || (want(e) > 0 && !few.contains(&e));
    let (mut picks, mut w, mut replaced) = (rows.picks.clone(), rows.w.clone(), 0);
    for r in 0..rows.s {
        let (p, score) = (&mut picks[r * PICKS..][..PICKS], &scores[r * (PICKS + BEHIND)..][..PICKS + BEHIND]);
        if !p.iter().any(|&e| few.contains(&(e as usize))) {
            continue;
        }
        let mut v = score[..PICKS].to_vec();
        let mut others = (0..BEHIND).filter(|&j| comes(behind[r * BEHIND + j] as usize));
        for k in (0..PICKS).rev().filter(|&k| few.contains(&(rows.picks[r * PICKS + k] as usize))) {
            match others.next() {
                Some(j) if score[PICKS + j] >= rho * score[k] => (p[k], v[k], replaced) = (behind[r * BEHIND + j], score[PICKS + j], replaced + 1),
                _ => break,
            }
        }
        let (all, sum) = (rows.w[r * PICKS..][..PICKS].iter().sum::<f32>(), v.iter().sum::<f32>());
        for k in 0..PICKS {
            w[r * PICKS + k] = v[k] / sum * all;
            if few.contains(&(p[k] as usize)) && v[k] / sum < skip {
                p[k] = u16::MAX;
            }
        }
    }
    (picks, w, replaced)
}

#[test]
fn picks_of_few_rows_give_way_or_are_left_out() {
    let fmt = [WFmt::IQ1M, WFmt::IQ1M, WFmt::IQ2XXS];
    let (n, s, ranks) = (24, 40, PICKS + BEHIND);
    let mut experts = synthetic(fmt, n);
    let mut r = synth::Rng::new(31);
    // each row ranks 16 experts, the first four of them more often high up; the scores fall by 0 to 12 % from one to the next
    let (mut rank, mut scores) = (Vec::new(), Vec::new());
    for _ in 0..s {
        let mut p: Vec<u16> = Vec::new();
        let mut v = 1.0f32;
        while p.len() < ranks {
            let x = r.next_u64();
            let e = if p.len() < 3 { x % 4 } else { x % n as u64 } as u16;
            if !p.contains(&e) {
                p.push(e);
                scores.push(v);
                v *= 0.94 + 0.06 * r.unit();
            }
        }
        rank.extend(p);
    }
    let picks: Vec<u16> = rank.chunks(ranks).flat_map(|p| p[..PICKS].to_vec()).collect();
    let behind: Vec<u16> = rank.chunks(ranks).flat_map(|p| p[PICKS..].to_vec()).collect();
    let w = scores.chunks(ranks).flat_map(|v| v[..PICKS].iter().map(|x| x / v[..PICKS].iter().sum::<f32>() * 1.7).collect::<Vec<_>>()).collect();
    let rows = Rows { s, x: (0..s * D).map(|_| r.unit() * 0.3).collect(), picks, w };

    let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
    let here: Vec<bool> = (0..n).map(|e| e % 3 == 1).collect();
    let vram: Vec<Option<Vec<DevBuf>>> = experts.iter_mut().enumerate().map(|(e, x)| here[e].then(|| (0..3).map(|i| DevBuf::from_slice(x.as_mut().unwrap().part(i)).unwrap()).collect())).collect();
    let at = |b: &DevBuf| b.ptr() as *const u8;
    let res: Vec<ExpertPtrs> = vram.iter().map(|b| b.as_ref().map_or(ExpertPtrs::NONE, |b| ExpertPtrs { gate: at(&b[0]), up: at(&b[1]), down: at(&b[2]) })).collect();
    let mut cfg = MoeCfg::new(29, 29, 16, s);
    (cfg.n_experts, cfg.slots) = (n as i32, 4);
    let mut moe = ReadMoe::new(&cfg).unwrap();
    let (x, p, w, b, sc) = (DevBuf::from_slice(&rows.x).unwrap(), DevBuf::from_slice(&rows.picks).unwrap(), DevBuf::from_slice(&rows.w).unwrap(), DevBuf::from_slice(&behind).unwrap(), DevBuf::from_slice(&scores).unwrap());
    let y = DevBuf::from_slice(&vec![0.0f32; s * D]).unwrap();
    let mut call = |set: Option<(f32, f32, f32)>| {
        y.upload(0, &vec![0.0f32; s * D]).unwrap();
        let io = MoeIo { x: x.ptr() as *const f32, picks: p.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s, stream: std::ptr::null_mut() };
        let few = set.map(|(rho, skip, share)| Few { behind: b.ptr() as *const u16, scores: sc.ptr() as *const f32, rho, skip, share });
        // SAFETY: as in `gpu`.
        let st = unsafe { moe.run_on(&io, &host, &res, None, few.as_ref(), None) }.unwrap();
        sync().unwrap();
        let mut out = vec![0.0f32; s * D];
        y.download(0, &mut out).unwrap();
        (st, out, moe.rows.clone())
    };
    let (plain, y0, wanted) = call(None);
    assert_eq!((plain.replaced, plain.left_out), (0, 0));
    assert_eq!(bits(&call(Some((0.8, 0.25, 0.0))).1), bits(&y0), "for no picks at all");
    let mut seen = [0; 4];
    for set in [(0.8, 0.15, 0.15), (0.8, 0.15, 0.4), (0.9, 0.0, 0.3), (2.0, 0.25, 0.3), (0.5, 0.0, 1.0)] {
        let (picks, w, replaced) = without_few(&rows, &behind, &scores, n, &here, set);
        let left_out = picks.iter().filter(|&&p| p == u16::MAX).count();
        let (st, y1, rows_of) = call(Some(set));
        println!("{set:?}: {replaced} picks replaced, {left_out} left out, {} instead of {} experts copied", st.streamed, plain.streamed);
        assert_eq!((st.replaced as usize, st.left_out as usize), (replaced, left_out), "{set:?}");
        assert_eq!(rows_of, wanted, "the rows are told as they wanted the experts");
        let (l2, _) = errors(&y1, &reference(&Rows { s, x: rows.x.clone(), picks, w }, &mut experts));
        assert!(l2 < 2e-3, "{set:?}: {l2:.2e}");
        assert_eq!(bits(&call(Some(set)).1), bits(&y1), "the same call, the same bits");
        seen.iter_mut().zip([replaced > 0, left_out > 0, st.streamed < plain.streamed, bits(&y1) != bits(&y0)]).for_each(|(n, x)| *n += x as usize);
    }
    assert!(seen.iter().all(|&n| n >= 3), "{seen:?}");
}

#[test]
fn bad_picks_are_refused() {
    let mut experts = synthetic([WFmt::IQ1M; 3], 6);
    let mut cfg = MoeCfg::new(29, 29, 29, 4);
    cfg.n_experts = 6;
    let mut moe = ReadMoe::new(&cfg).unwrap();
    let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
    let res = vec![ExpertPtrs::NONE; 6];
    let x = DevBuf::from_slice(&vec![0.0f32; D]).unwrap();
    let y = DevBuf::from_slice(&vec![0.0f32; D]).unwrap();
    let w = DevBuf::from_slice(&[0.1f32; PICKS]).unwrap();
    for bad in [[0u16, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 6]] {
        let picks = DevBuf::from_slice(&bad).unwrap();
        let io = MoeIo { x: x.ptr() as *const f32, picks: picks.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s: 1, stream: std::ptr::null_mut() };
        // SAFETY: buffers of one row; the call must fail before any kernel.
        assert!(unsafe { moe.run(&io, &host, &res) }.is_err(), "{bad:?}");
    }
}

// ---- edge cases ----

/// `s` rows that repeat the rows of `base` in turn, and the reference of those rows repeated the same way.
fn tiled(base: &Rows, want: &[f64], s: usize) -> (Rows, Vec<f64>) {
    let at = |r: usize| r % base.s;
    let x = (0..s).flat_map(|r| base.x[at(r) * D..(at(r) + 1) * D].iter().copied()).collect();
    let picks = (0..s).flat_map(|r| base.picks[at(r) * PICKS..(at(r) + 1) * PICKS].iter().copied()).collect();
    let w = (0..s).flat_map(|r| base.w[at(r) * PICKS..(at(r) + 1) * PICKS].iter().copied()).collect();
    let y = (0..s).flat_map(|r| want[at(r) * D..(at(r) + 1) * D].iter().copied()).collect();
    (Rows { s, x, picks, w }, y)
}

/// Every row picks experts 0..6 (each expert has all S rows); with many rows the products outlast the copies, so a
/// landing half overwritten too early or read too early shows. Also S = 1 and S that are multiples of nothing.
#[test]
fn an_expert_picked_by_every_row_and_odd_row_counts() {
    let mut experts = synthetic([WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ1M], 7);
    let mut r = synth::Rng::new(21);
    let base = Rows {
        s: 3,
        x: (0..3 * D).map(|_| r.unit() * 0.3).collect(),
        // the last row alone picks expert 6
        picks: vec![0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 6],
        w: (0..3 * PICKS).map(|_| 0.3 + 0.2 * r.unit()).collect(),
    };
    let want = reference(&base, &mut experts);
    for s in [1, 17, 67, 4095, 4096] {
        let (rows, want) = tiled(&base, &want, s);
        let zero = vec![0.0f32; s * D];
        for (gemv_max, full_f32, group) in [(16, false, 1), (16, false, 2), (0, true, 1), (16, false, 64)] {
            if full_f32 && s > 100 {
                continue;
            }
            let run = Run { gemv_max, full_f32, group, ..RUN };
            let (y, st) = gpu(&rows, &mut experts, run, &zero);
            let (l2, _) = errors(&y, &want);
            eprintln!("S {s} group {group} gemv_max {gemv_max} f32 {full_f32}: {l2:.2e} (GEMV {}, cuBLAS {})", st.gemv_experts, st.gemm_experts);
            assert!(l2 < if gemv_max == 0 || s <= 16 { 1e-4 } else { 2e-3 }, "S {s}: {l2:.2e}");
            let all = |e| Run { resident: e, ..run };
            assert_eq!(bits(&gpu(&rows, &mut experts, all(|_| true), &zero).0), bits(&y), "S {s} resident");
            assert_eq!(bits(&gpu(&rows, &mut experts, all(|e| e % 2 == 0), &zero).0), bits(&y), "S {s} half resident");
        }
    }
}

/// As a bulk read uses it: one object in lent memory for layers of several formats, experts with more rows than one product takes.
#[test]
fn one_object_for_all_formats_in_lent_memory_with_products_in_parts() {
    let kinds = [[WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ1M], [WFmt::IQ1M; 3], [WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ2XS]];
    let (n, s) = (8, 700);
    let mut cfg = MoeCfg::new(16, 16, 17, s);
    (cfg.n_experts, cfg.part_max, cfg.slots) = (n as i32, 100, 2);
    let need = ReadMoe::need(&cfg);
    let mem = DevBuf::from_slice(&vec![0x5au8; need + 4096]).unwrap();
    assert!(unsafe { ReadMoe::at(mem.ptr(), need - 256, &cfg) }.is_err(), "too little memory");
    // SAFETY: nothing else uses the buffer, and it outlives the object.
    let mut moe = unsafe { ReadMoe::at(mem.ptr(), need, &cfg) }.unwrap();
    for (i, fmt) in kinds.into_iter().enumerate() {
        let mut experts = synthetic(fmt, n);
        let f = fmt.map(|f| f.id() as u32);
        assert_eq!(ds_cuda::read_moe::expert_bytes(f[0], f[1], f[2]), (0..3).map(|i| experts[0].as_mut().unwrap().part(i).len()).sum::<usize>());
        moe.format([f[0], f[1], f[2]], 2304).unwrap();
        let mut r = synth::Rng::new(60 + i as u64);
        let (picks, w) = skewed_picks(6, n, 61);
        let base = Rows { s: 6, x: (0..6 * D).map(|_| r.unit() * 0.3).collect(), picks, w };
        let (rows, want) = tiled(&base, &reference(&base, &mut experts), s);
        let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
        let vram: Vec<Vec<DevBuf>> = experts.iter_mut().map(|e| (0..3).map(|i| DevBuf::from_slice(e.as_mut().unwrap().part(i)).unwrap()).collect()).collect();
        let res: Vec<ExpertPtrs> = vram.iter().map(|b| ExpertPtrs { gate: b[0].ptr() as *const u8, up: b[1].ptr() as *const u8, down: b[2].ptr() as *const u8 }).collect();
        let zero = vec![0.0f32; s * D];
        let (st, y) = call(&mut moe, &rows, &host, &[ExpertPtrs::NONE; 8], &zero, std::ptr::null_mut());
        let st = st.unwrap();
        let (l2, _) = errors(&y, &want);
        eprintln!("formats {f:?}: {l2:.2e} ({} experts, {} by GEMV)", st.experts, st.gemv_experts);
        assert!(l2 < 2e-3 && st.streamed == st.experts, "formats {f:?}: {l2:.2e}");
        let (st, z) = call(&mut moe, &rows, &host, &res, &zero, std::ptr::null_mut());
        assert_eq!(st.unwrap().streamed, 0);
        assert_eq!(bits(&y), bits(&z), "formats {f:?}: resident");
    }
    let mut small = cfg;
    small.slot_bytes = ds_cuda::read_moe::expert_bytes(29, 29, 29) as u64;
    (small.fmt_gate, small.fmt_up, small.fmt_down) = (29, 29, 29);
    assert!(ReadMoe::new(&small).unwrap().format([16; 3], 2304).is_err(), "a format larger than the landing slots");
    drop(moe);
    let mut all = vec![0u8; mem.len()];
    mem.download(0, &mut all).unwrap();
    assert!(all[need..].iter().all(|&v| v == 0x5a), "wrote behind the lent memory");
}

/// Two cards that each compute a part of the hidden units of every expert: their sums add up to the experts'.
#[test]
fn parts_of_the_experts_add_up_to_them() {
    let (n, s) = (8, 30);
    for (i, fmt) in [[WFmt::IQ1M; 3], [WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ2XS], [WFmt::IQ2XS; 3]].into_iter().enumerate() {
        let mut experts = synthetic(fmt, n);
        let f = fmt.map(|f| f.id() as u32);
        let mut r = synth::Rng::new(70 + i as u64);
        let (picks, w) = skewed_picks(6, n, 71);
        let base = Rows { s: 6, x: (0..6 * D).map(|_| r.unit() * 0.3).collect(), picks, w };
        let (rows, want) = tiled(&base, &reference(&base, &mut experts), s);
        let zero = vec![0.0f32; s * D];
        let whole = gpu(&rows, &mut experts, Run { gemv_max: 16, ..RUN }, &zero).0; // as the parts below: some experts by cuBLAS
        for l in 0..2 {
            let mut sum = zero.clone();
            for share in Share::halves(l) {
                let units = share.units.len();
                let mut parts: Vec<Expert> = experts
                    .iter_mut()
                    .map(|e| {
                        let e = e.as_mut().unwrap();
                        let m: [Vec<u8>; 3] = std::array::from_fn(|i| e.part(i).to_vec());
                        let len = share.expert_bytes(e.len);
                        let mut b = vec![0u8; len.iter().sum()];
                        share.expert(f[2], [&m[0], &m[1], &m[2]], &mut b).unwrap();
                        let (g, b) = b.split_at(len[0]);
                        let (u, d) = b.split_at(len[1]);
                        Expert::new([g.to_vec(), u.to_vec(), d.to_vec()], f)
                    })
                    .collect();
                // as a read uses it: made for the larger part, then set to this one
                let mut cfg = MoeCfg::new(f[0], f[1], f[2], s);
                let most = parts[0].len.iter().sum::<usize>() / units * 1280;
                (cfg.n_experts, cfg.units, cfg.slot_bytes, cfg.slots, cfg.gemv_max_rows) = (n as i32, 1280, most as u64, 3, 16);
                let mut moe = ReadMoe::new(&cfg).unwrap();
                moe.format(f, units).unwrap();
                let host: Vec<ExpertPtrs> = parts.iter_mut().map(|e| e.ptrs()).collect();
                let vram: Vec<Vec<DevBuf>> = parts.iter_mut().map(|e| (0..3).map(|i| DevBuf::from_slice(e.part(i)).unwrap()).collect()).collect();
                let res: Vec<ExpertPtrs> = vram.iter().map(|b| ExpertPtrs { gate: b[0].ptr() as *const u8, up: b[1].ptr() as *const u8, down: b[2].ptr() as *const u8 }).collect();
                let (st, y) = call(&mut moe, &rows, &host, &[ExpertPtrs::NONE; 8], &zero, std::ptr::null_mut());
                let st = st.unwrap();
                assert!(st.streamed == st.experts && st.gemv_experts > 0 && st.gemm_experts > 0, "{st:?}");
                let (st, z) = call(&mut moe, &rows, &host, &res, &zero, std::ptr::null_mut());
                assert_eq!(st.unwrap().streamed, 0);
                assert_eq!(bits(&y), bits(&z), "{f:?}, {units} units: resident");
                sum.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            }
            let (l2, _) = errors(&sum, &want);
            let (to, _) = errors(&sum, &whole.iter().map(|&v| v as f64).collect::<Vec<_>>());
            eprintln!("formats {f:?}, layer {l}: {l2:.2e} from the reference, {to:.2e} from the experts in one piece");
            // a value of the hidden layer on the border of two fp16 values may be rounded to the other one (7e-5 on the worker's cards, where cuBLAS has other kernels)
            assert!(l2 < 2e-3 && to < 2e-4);
        }
    }
    let cfg = MoeCfg { units: 1024, ..MoeCfg::new(16, 16, 16, 4) };
    let mut moe = ReadMoe::new(&cfg).unwrap();
    assert!(moe.format([16; 3], 1280).is_err() && moe.format([16; 3], 1000).is_err() && moe.format([16; 3], 1024).is_ok());
}

/// The same with rows in 8 bits, and experts of up to 200 rows.
#[test]
fn parts_of_the_experts_add_up_to_them_in_8_bits() {
    let (n, s) = (8, 200);
    for (i, fmt) in [[WFmt::IQ1M; 3], [WFmt::IQ2XXS, WFmt::IQ2XXS, WFmt::IQ2XS], [WFmt::IQ2XS, WFmt::IQ2XS, WFmt::IQ2XXS]].into_iter().enumerate() {
        let mut experts = synthetic(fmt, n);
        let f = fmt.map(|f| f.id() as u32);
        let mut r = synth::Rng::new(90 + i as u64);
        let (picks, w) = skewed_picks(6, n, 91);
        let base = Rows { s: 6, x: (0..6 * D).map(|_| r.unit() * 0.3).collect(), picks, w };
        let (rows, _) = tiled(&base, &vec![0.0; 6 * D], s);
        let zero = vec![0.0f32; s * D];
        let whole = gpu(&rows, &mut experts, Run { gemv_max: 0, q8: true, ..RUN }, &zero).0;
        let mut sum = zero.clone();
        for share in Share::halves(i) {
            let units = share.units.len();
            let mut parts: Vec<Expert> = experts
                .iter_mut()
                .map(|e| {
                    let e = e.as_mut().unwrap();
                    let m: [Vec<u8>; 3] = std::array::from_fn(|i| e.part(i).to_vec());
                    let len = share.expert_bytes(e.len);
                    let mut b = vec![0u8; len.iter().sum()];
                    share.expert(f[2], [&m[0], &m[1], &m[2]], &mut b).unwrap();
                    let (g, b) = b.split_at(len[0]);
                    let (u, d) = b.split_at(len[1]);
                    Expert::new([g.to_vec(), u.to_vec(), d.to_vec()], f)
                })
                .collect();
            let mut cfg = MoeCfg::new(f[0], f[1], f[2], s);
            let most = parts[0].len.iter().sum::<usize>() / units * 1280;
            (cfg.n_experts, cfg.units, cfg.slot_bytes, cfg.slots, cfg.gemv_max_rows, cfg.q8) = (n as i32, 1280, most as u64, 3, 0, 1);
            let mut moe = ReadMoe::new(&cfg).unwrap();
            moe.format(f, units).unwrap();
            let host: Vec<ExpertPtrs> = parts.iter_mut().map(|e| e.ptrs()).collect();
            let (st, y) = call(&mut moe, &rows, &host, &[ExpertPtrs::NONE; 8], &zero, std::ptr::null_mut());
            assert_eq!(st.unwrap().gemv_experts, 0);
            sum.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
        }
        let (to, _) = errors(&sum, &whole.iter().map(|&v| v as f64).collect::<Vec<_>>());
        eprintln!("formats {f:?}: {to:.2e} from the experts in one piece");
        assert!(to < 1e-5);
    }
}

/// Inputs large enough that both sides of the SwiGLU clamp act (they do not with the other synthetic rows).
#[test]
fn the_swiglu_clamp_acts_as_in_the_reference() {
    let mut experts = synthetic([WFmt::IQ2XXS; 3], 6);
    let mut r = synth::Rng::new(31);
    let rows = Rows { s: 2, x: (0..2 * D).map(|_| r.unit() * 6.0).collect(), picks: [0u16, 1, 2, 3, 4, 5].repeat(2), w: vec![0.25; 2 * PICKS] };
    let xs = vec![rows.x[..D].to_vec()];
    let ex = experts[0].as_mut().unwrap();
    let (g, u) = (matmul(&ex.mat(0), &xs), matmul(&ex.mat(1), &xs));
    let count = |v: &[f32], f: fn(f32) -> bool| v.iter().filter(|&&a| f(a)).count();
    let hit = [count(&g[0], |a| a > 10.0), count(&u[0], |a| a > 10.0), count(&u[0], |a| a < -10.0)];
    assert!(hit.iter().all(|&n| n > 20), "the clamp must act for this test to mean anything: {hit:?}");
    let want = reference(&rows, &mut experts);
    // fp16 loses more here than on the other rows: 3.1e-3, the same as rounding weights, rows and hidden layer to
    // fp16 on the CPU gives for these inputs
    for (run, limit) in [(Run { gemv_max: i32::MAX, ..RUN }, 1e-4), (Run { full_f32: true, gemv_max: 0, ..RUN }, 1e-4), (Run { gemv_max: 0, ..RUN }, 5e-3)] {
        let (l2, _) = errors(&gpu(&rows, &mut experts, run, &vec![0.0; 2 * D]).0, &want);
        assert!(l2 < limit, "gemv_max {} f32 {}: {l2:.2e}", run.gemv_max, run.full_f32);
    }
}

#[test]
fn zero_weights_leave_y_and_the_copy_of_split_pointers_is_right() {
    let mut experts = synthetic([WFmt::IQ1M; 3], 6);
    let mut r = synth::Rng::new(33);
    let rows = Rows { s: 2, x: (0..2 * D).map(|_| r.unit() * 0.3).collect(), picks: [0u16, 1, 2, 3, 4, 5].repeat(2), w: vec![0.0; 2 * PICKS] };
    let y0: Vec<f32> = (0..2 * D).map(|i| (i as f32 - 5000.0) * 0.37).collect();
    assert_eq!(bits(&gpu(&rows, &mut experts, RUN, &y0).0), bits(&y0));
    // gate | up in one block and down elsewhere (and the other way round): each must still be copied from its pointer
    let rows = Rows { w: vec![0.25; 2 * PICKS], ..rows };
    let zero = vec![0.0f32; 2 * D];
    let base = gpu(&rows, &mut experts, RUN, &zero).0;
    let parts: Vec<[Vec<u8>; 3]> = experts.iter_mut().map(|e| [0, 1, 2].map(|i| e.as_mut().unwrap().part(i).to_vec())).collect();
    for split in [2usize, 1] {
        let joined: Vec<Vec<u8>> = parts.iter().map(|p| if split == 2 { [&p[0][..], &p[1]].concat() } else { [&p[1][..], &p[2]].concat() }).collect();
        let host: Vec<ExpertPtrs> = parts
            .iter()
            .zip(&joined)
            .map(|(p, j)| {
                if split == 2 {
                    // SAFETY: gate | up are one block.
                    ExpertPtrs { gate: j.as_ptr(), up: unsafe { j.as_ptr().add(p[0].len()) }, down: p[2].as_ptr() }
                } else {
                    // SAFETY: up | down are one block.
                    ExpertPtrs { gate: p[0].as_ptr(), up: j.as_ptr(), down: unsafe { j.as_ptr().add(p[1].len()) } }
                }
            })
            .collect();
        let mut moe = ReadMoe::new(&small_cfg(29, 6, 2)).unwrap();
        let (st, y) = call(&mut moe, &rows, &host, &[ExpertPtrs::NONE; 6], &zero, std::ptr::null_mut());
        st.unwrap();
        assert_eq!(bits(&y), bits(&base), "split {split}");
    }
}

fn small_cfg(fmt: i32, n: usize, s_max: usize) -> MoeCfg {
    let mut c = MoeCfg::new(fmt as u32, fmt as u32, fmt as u32, s_max);
    c.n_experts = n as i32;
    c
}

/// One call on `stream` with the given tables.
fn call(moe: &mut ReadMoe, rows: &Rows, host: &[ExpertPtrs], res: &[ExpertPtrs], y0: &[f32], stream: *mut std::ffi::c_void) -> (Result<MoeStats, String>, Vec<f32>) {
    let x = DevBuf::from_slice(&rows.x).unwrap();
    let picks = DevBuf::from_slice(&rows.picks).unwrap();
    let w = DevBuf::from_slice(&rows.w).unwrap();
    let y = DevBuf::from_slice(y0).unwrap();
    let io = MoeIo { x: x.ptr() as *const f32, picks: picks.ptr() as *const u16, weights: w.ptr() as *const f32, y: y.ptr() as *mut f32, s: rows.s, stream };
    // SAFETY: the buffers above have the sizes of `rows`; the expert tables are the caller's.
    let st = unsafe { moe.run(&io, host, res) }.map_err(|e| e.text);
    sync().unwrap();
    let mut out = vec![0.0f32; y0.len()];
    y.download(0, &mut out).unwrap();
    (st, out)
}

/// The object is reused with changing S and alternating streams: the same bits as a new object each time.
#[test]
fn one_reader_over_many_calls_and_streams() {
    extern "C" {
        fn cudaStreamCreate(s: *mut *mut std::ffi::c_void) -> i32;
        fn cudaStreamDestroy(s: *mut std::ffi::c_void) -> i32;
    }
    let mut experts = synthetic([WFmt::IQ2XXS; 3], 10);
    let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
    let res = vec![ExpertPtrs::NONE; 10];
    let mut streams = [std::ptr::null_mut(); 2];
    for s in &mut streams {
        // SAFETY: plain CUDA call, destroyed below.
        assert_eq!(unsafe { cudaStreamCreate(s) }, 0);
    }
    let rows = |s: usize, seed: u64| {
        let mut r = synth::Rng::new(seed);
        let (picks, w) = skewed_picks(s, 10, seed);
        Rows { s, x: (0..s * D).map(|_| r.unit() * 0.3).collect(), picks, w }
    };
    let mut cfg = small_cfg(16, 10, 300);
    cfg.slots = 3;
    let mut moe = ReadMoe::new(&cfg).unwrap();
    for (i, s) in [300, 5, 1, 123, 300, 2].into_iter().enumerate() {
        let r = rows(s, 40 + i as u64);
        let zero = vec![0.0f32; s * D];
        let want = gpu(&r, &mut experts, Run { group: 3, ..RUN }, &zero).0;
        let (st, y) = call(&mut moe, &r, &host, &res, &zero, streams[i % 2]);
        st.unwrap();
        assert_eq!(bits(&y), bits(&want), "call {i}, S {s}");
    }
    // two calls queued back to back on different streams: the second must not overwrite buffers the first still uses
    let (a, b) = (rows(300, 50), rows(300, 51));
    let zero = vec![0.0f32; 300 * D];
    let dev = |r: &Rows| (DevBuf::from_slice(&r.x).unwrap(), DevBuf::from_slice(&r.picks).unwrap(), DevBuf::from_slice(&r.w).unwrap(), DevBuf::from_slice(&zero).unwrap());
    let (da, db) = (dev(&a), dev(&b));
    for (d, st) in [(&da, streams[0]), (&db, streams[1])] {
        let io = MoeIo { x: d.0.ptr() as *const f32, picks: d.1.ptr() as *const u16, weights: d.2.ptr() as *const f32, y: d.3.ptr() as *mut f32, s: 300, stream: st };
        // SAFETY: buffers of 300 rows that live past the sync below.
        unsafe { moe.run(&io, &host, &res) }.unwrap();
    }
    sync().unwrap();
    for (r, d) in [(&a, &da), (&b, &db)] {
        let mut y = vec![0.0f32; 300 * D];
        d.3.download(0, &mut y).unwrap();
        assert_eq!(bits(&y), bits(&gpu(r, &mut experts, Run { group: 3, ..RUN }, &zero).0));
    }
    for s in streams {
        // SAFETY: created above, idle.
        assert_eq!(unsafe { cudaStreamDestroy(s) }, 0);
    }
}

#[test]
fn bad_calls_are_refused_and_leave_y() {
    let mut experts = synthetic([WFmt::IQ1M; 3], 6);
    let host: Vec<ExpertPtrs> = experts.iter_mut().map(|e| e.as_mut().unwrap().ptrs()).collect();
    let res = vec![ExpertPtrs::NONE; 6];
    let rows = |s: usize| Rows { s, x: vec![0.1; s * D], picks: [0u16, 1, 2, 3, 4, 5].repeat(s), w: vec![0.25; s * PICKS] };
    let mut moe = ReadMoe::new(&small_cfg(29, 6, 4)).unwrap();
    let refused = |moe: &mut ReadMoe, s: usize, host: &[ExpertPtrs], res: &[ExpertPtrs], what: &str| -> String {
        let y0 = vec![1.5f32; s.max(1) * D];
        let mut r = rows(s.max(1));
        r.s = s;
        let (st, y) = call(moe, &r, host, res, &y0, std::ptr::null_mut());
        let e = st.expect_err(what);
        assert_eq!(bits(&y), bits(&y0), "{what}: y was touched");
        eprintln!("{what}: {e}");
        e
    };
    refused(&mut moe, 0, &host, &res, "no rows");
    refused(&mut moe, 5, &host, &res, "more rows than s_max");
    let mut h = host.clone();
    h[3].down = std::ptr::null();
    refused(&mut moe, 1, &h, &res, "host expert without down");
    // gate only in VRAM: up and down would be read through null
    let gate = DevBuf::from_slice(experts[2].as_mut().unwrap().part(0)).unwrap();
    let mut r = res.clone();
    r[2].gate = gate.ptr() as *const u8;
    let mut cfg = small_cfg(29, 6, 4);
    cfg.gemv_max_rows = 0; // the cuBLAS path would decode from the null pointer
    let e = refused(&mut ReadMoe::new(&cfg).unwrap(), 1, &host, &r, "resident expert without up and down");
    assert!(e.contains("resident"), "{e}");
    // not permutations: a repeated id (0 and 1 have the same row count, so the totals still add up), an id out of range
    for order in [[0u16, 0, 2, 3, 4, 5], [1, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6]] {
        moe.order = Some(order.to_vec());
        refused(&mut moe, 2, &host, &res, "order is not a permutation");
    }
    moe.order = None;
    let zero = vec![0.0f32; 4 * D];
    let (st, y) = call(&mut moe, &rows(4), &host, &res, &zero, std::ptr::null_mut());
    st.unwrap();
    assert_eq!(bits(&y), bits(&gpu(&rows(4), &mut experts, RUN, &zero).0), "the reader still works after refusals");
}

/// A sum past the fixed-point range must give NaN or the float sum, never a wrapped number.
#[test]
fn huge_weights_do_not_wrap_around() {
    let mut one = synthetic([WFmt::IQ2XXS; 3], 1).pop().unwrap().unwrap();
    let mut experts: Vec<Option<Expert>> = (0..6).map(|_| Some(Expert::new([0, 1, 2].map(|i| one.part(i).to_vec()), one.fmt))).collect();
    let mut r = synth::Rng::new(35);
    let mut rows = Rows { s: 1, x: (0..D).map(|_| r.unit() * 0.3).collect(), picks: vec![0, 1, 2, 3, 4, 5], w: vec![1.0; PICKS] };
    let zero = vec![0.0f32; D];
    let unit = gpu(&rows, &mut experts, RUN, &zero).0;
    let top = unit.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 6.0;
    for reach in [0.9f32, 0.2] {
        let w = reach * 1_073_741_824.0 / top;
        rows.w = vec![w; PICKS];
        let y = gpu(&rows, &mut experts, RUN, &zero).0;
        for (i, (&got, &u)) in y.iter().zip(&unit).enumerate() {
            let want = u as f64 * w as f64;
            assert!(got.is_nan() || (got as f64 - want).abs() <= want.abs() * 1e-5 + 1e3, "reach {reach}: element {i}: {got:e}, float sum {want:e}");
        }
    }
}

// ---- the real model ----

fn env_dir(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var} to the folder it names")))
}

fn model() -> GgufSet {
    let dir = env_dir("DSRS_MODEL");
    let mut shards: Vec<(String, PathBuf)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| {
            let p = e.unwrap().path();
            let name = p.file_name()?.to_str()?.to_string();
            let i = name.strip_suffix(".gguf")?.rfind("-of-")?;
            Some((name[..i].rsplit('-').next()?.to_string(), p))
        })
        .collect();
    shards.sort();
    assert!(!shards.is_empty(), "no shards in {}", dir.display());
    GgufSet::open_paths(&shards.into_iter().map(|s| s.1).collect::<Vec<_>>()).unwrap()
}

fn read<T>(p: &Path, f: fn([u8; 4]) -> T) -> Vec<T> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4).map(|c| f([c[0], c[1], c[2], c[3]])).collect()
}

/// Real rows of layer l as (x, picks, weights) per position. Layer 0: the reference's own FFN inputs (27 positions, the
/// first 6 used). Other layers: no FFN input was dumped, so the RMS-normalised mean of the four streams after block l-1
/// (3 positions) stands in, with the picks and weights the reference took at layer l.
fn real_positions(l: usize) -> Vec<(Vec<f32>, Vec<u16>, Vec<f32>)> {
    let runs = env_dir("DSRS_REF_RUNS");
    if l == 0 {
        let d = runs.join("layer").join("dump").join("L0");
        let x = read(&d.join("x_ffn.f32"), f32::from_le_bytes);
        let p = read(&d.join("picks.f32"), f32::from_le_bytes);
        let w = read(&d.join("rw.f32"), f32::from_le_bytes);
        return (0..6).map(|t| (x[t * D..(t + 1) * D].to_vec(), p[t * PICKS..(t + 1) * PICKS].iter().map(|&v| v as u16).collect(), w[t * PICKS..(t + 1) * PICKS].to_vec())).collect();
    }
    let d = runs.join("dump1");
    [0, 10, 12]
        .iter()
        .map(|t| {
            let h = read(&d.join(format!("hidden_p{t}.f32")), f32::from_le_bytes);
            let at = (l - 1) * 4 * D;
            let mut x: Vec<f32> = (0..D).map(|i| (0..4).map(|s| h[at + s * D + i]).sum::<f32>() / 4.0).collect();
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / D as f32).sqrt();
            x.iter_mut().for_each(|v| *v /= rms);
            let route = std::fs::read(d.join(format!("route_p{t}.i16"))).unwrap();
            let p = (l * PICKS..(l + 1) * PICKS).map(|i| u16::from_le_bytes([route[2 * i], route[2 * i + 1]])).collect();
            let w = read(&d.join(format!("routew_p{t}.f32")), f32::from_le_bytes)[l * PICKS..(l + 1) * PICKS].to_vec();
            (x, p, w)
        })
        .collect()
}

#[test]
#[ignore = "needs the model and the reference dumps"]
fn real_layers_match_the_reference() {
    let set = model();
    let layers = std::env::var("DSRS_MOE_LAYERS").unwrap_or_else(|_| "0,7,17,23".to_string());
    for l in layers.split(',').map(|v| v.parse::<usize>().unwrap()) {
        let pos = real_positions(l);
        let tensors: Vec<_> = ["gate", "up", "down"].iter().map(|r| set.require_tensor(&format!("blk.{l}.ffn_{r}_exps.weight")).unwrap().clone()).collect();
        let fmt = [tensors[0].ty.id(), tensors[1].ty.id(), tensors[2].ty.id()];
        let mut experts: Vec<Option<Expert>> = (0..384).map(|_| None).collect();
        for &e in pos.iter().flat_map(|p| &p.1) {
            if experts[e as usize].is_none() {
                let parts = [0, 1, 2].map(|i| {
                    let mut b = vec![0u8; tensors[i].expert_len().unwrap() as usize];
                    set.read_expert_into(&tensors[i], e as u64, &mut b).unwrap();
                    b
                });
                experts[e as usize] = Some(Expert::new(parts, fmt));
            }
        }
        // 24 rows: the positions repeated; for the real-looking set each repeat is scaled by a few percent per element
        let s = 24;
        let mut r = synth::Rng::new(l as u64 + 1);
        let picks: Vec<u16> = (0..s).flat_map(|i| pos[i % pos.len()].1.clone()).collect();
        let w: Vec<f32> = (0..s).flat_map(|i| pos[i % pos.len()].2.clone()).collect();
        let real: Vec<f32> = (0..s).flat_map(|i| pos[i % pos.len()].0.iter().map(|&v| if i < pos.len() { v } else { v * (1.0 + 0.05 * r.unit()) }).collect::<Vec<_>>()).collect();
        let random: Vec<f32> = (0..s * D).map(|_| r.unit() * 1.732).collect();
        for (kind, x) in [("real-looking", real), ("random", random)] {
            let rows = Rows { s, x, picks: picks.clone(), w: w.clone() };
            let label = format!("layer {l} ({}/{}/{}) {kind} rows", tensors[0].ty.name(), tensors[1].ty.name(), tensors[2].ty.name());
            check_accuracy(&label, &rows, &mut experts);
            check_identity(&label, &rows, &mut experts);
        }
        // many rows per expert on the real weights: every row picks the first position's six, S = 4096
        let base = Rows { s: 2, x: [&pos[0].0[..], &pos[1].0[..]].concat(), picks: pos[0].1.repeat(2), w: [&pos[0].2[..], &pos[1].2[..]].concat() };
        let want = reference(&base, &mut experts);
        let (rows, want) = tiled(&base, &want, 4096);
        let zero = vec![0.0f32; rows.s * D];
        for resident in [(|_| false) as fn(usize) -> bool, |_| true] {
            let (y, st) = gpu(&rows, &mut experts, Run { resident, group: 1, ..RUN }, &zero);
            let (l2, el) = errors(&y, &want);
            eprintln!("layer {l} S 4096, 6 experts with every row, {} streamed: worst row rel L2 {l2:.2e}, worst element/row max {el:.2e}", st.streamed);
            assert!(st.gemm_experts == 6 && l2 < 2e-3, "layer {l}: {l2:.2e}");
        }
    }
}
