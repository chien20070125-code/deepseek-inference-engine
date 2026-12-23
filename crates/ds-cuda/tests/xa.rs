//! The "xa" expert kernels (int8 tensor-core products from the GGUF bytes) against the CPU ground truth (ds-quant): real fixture slices,
//! random valid blocks, odd row counts, 1..64 jobs with their own matrices and inputs, T = 1, 2 (and 3 as 2 + 1), matrices at the alignments the
//! formats allow with the buffer ending exactly at the last matrix, whole real experts of the model file (gate, up, SwiGLU, down).
//!
//! Reference: every row decoded by ds-quant (bit-exact against gguf-py), products and sums in f64.
//! Tolerance of one dot product: |gpu - ref| <= 2e-5 * sum_i |w_i x_i| + 1e-30, the same as tests/gemv.rs. (The kernels convert x to 32-bit
//! fixed point per 256 values (error <= 2^-31 of the block maximum per value), multiply exactly in int8 / int32 and recombine in f32.)
//! SwiGLU output h = silu(g) * u with g, u from two such dot products: |h err| <= 2e-5 * (|silu(g)| * mag_u + 1.1 * |u| * mag_g) + 1e-5 * |h|
//! (the last term: __expf and the f32 division of the kernel).

use ds_cuda::xa::{self, XaDownJob, XaGuJob};
use ds_cuda::{synth, DevBuf, WFmt};
use ds_quant::QuantFormat;
use std::path::PathBuf;

const TOL: f64 = 2e-5;
const GUARD: usize = 16;
const SENT: f32 = 777.0;

fn qf(f: WFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// (dot, sum|w x|) of every row against x (f64).
fn dots(f: WFmt, w: &[u8], rows: usize, k: usize, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let rb = f.row_bytes(k);
    let mut dec = vec![0.0f32; k];
    let (mut d, mut m) = (vec![0.0; rows], vec![0.0; rows]);
    for r in 0..rows {
        ds_quant::decode_blocks(qf(f), &w[r * rb..(r + 1) * rb], &mut dec).unwrap();
        let (mut s, mut a) = (0.0f64, 0.0f64);
        for (wv, xv) in dec.iter().zip(x) {
            let p = *wv as f64 * *xv as f64;
            s += p;
            a += p.abs();
        }
        d[r] = s;
        m[r] = a;
    }
    (d, m)
}

fn silu(g: f64) -> f64 {
    g / (1.0 + (-g).exp())
}

/// (h reference, bound on |h err|) from the gate and up dot products.
fn swiglu_ref(g: &[f64], mg: &[f64], u: &[f64], mu: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let h: Vec<f64> = g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect();
    let b: Vec<f64> = (0..g.len()).map(|i| TOL * (silu(g[i]).abs() * mu[i] + 1.1 * u[i].abs() * mg[i]) + 1e-5 * h[i].abs() + 1e-30).collect();
    (h, b)
}

struct Case {
    f: WFmt,
    rows: usize,
    k: usize,
}

/// One gate+up launch with `nj` jobs, each with its OWN gate / up matrices and its OWN input rows (xr = j * nt), nt rows per job.
/// `base_off` bytes of garbage before the first matrix; `tight`: the buffer ends exactly at the last matrix. Returns the worst err / bound.
fn run_gu(c: &Case, gates: &[Vec<u8>], ups: &[Vec<u8>], nt: usize, base_off: usize, tight: bool, seed: u64) -> f64 {
    let Case { f, rows, k } = *c;
    let nj = gates.len();
    let mb = rows * f.row_bytes(k);
    let stride = (mb + 15) & !15;
    let total = base_off + 2 * nj * stride + if tight { 0 } else { 64 };
    let mut host = vec![0xA5u8; total];
    for j in 0..nj {
        host[base_off + 2 * j * stride..base_off + 2 * j * stride + mb].copy_from_slice(&gates[j]);
        host[base_off + (2 * j + 1) * stride..base_off + (2 * j + 1) * stride + mb].copy_from_slice(&ups[j]);
    }
    if tight {
        host.truncate(base_off + (2 * nj - 1) * stride + mb);
    }
    let dw = DevBuf::from_slice(&host).unwrap();
    let mut rng = synth::Rng::new(seed);
    let xs: Vec<f32> = (0..nj * nt * k).map(|_| rng.unit()).collect();
    let dx = DevBuf::from_slice(&xs).unwrap();
    let ystride = nt * rows + GUARD;
    let dh = DevBuf::from_slice(&vec![SENT; nj * ystride]).unwrap();
    let jobs: Vec<XaGuJob> = (0..nj)
        .map(|j| XaGuJob {
            gate: dw.at(base_off + 2 * j * stride) as *const _,
            up: dw.at(base_off + (2 * j + 1) * stride) as *const _,
            xr: (j * nt) as i32,
            pad: 0,
            h: dh.at(j * ystride * 4) as *mut f32,
            pf: std::ptr::null(),
            pf_bytes: 0,
        })
        .collect();
    xa::gu(f, &jobs, nt, rows, k, &dx, nj * nt).unwrap();
    let mut h = vec![0.0f32; nj * ystride];
    dh.download(0, &mut h).unwrap();
    let mut worst = 0.0f64;
    for j in 0..nj {
        for t in 0..nt {
            let x = &xs[(j * nt + t) * k..(j * nt + t + 1) * k];
            let (g, mg) = dots(f, &gates[j], rows, k, x);
            let (u, mu) = dots(f, &ups[j], rows, k, x);
            let (hr, hb) = swiglu_ref(&g, &mg, &u, &mu);
            for i in 0..rows {
                let got = h[j * ystride + t * rows + i] as f64;
                let e = (got - hr[i]).abs() / hb[i];
                assert!(e <= 1.0, "{} gu {rows}x{k} nt {nt} job {j}/{nj} row t{t} i{i} off {base_off}: gpu {got} ref {} bound {} ", f.name(), hr[i], hb[i]);
                worst = worst.max(e);
            }
        }
        for i in 0..GUARD {
            assert_eq!(h[j * ystride + nt * rows + i], SENT, "{} gu job {j}: wrote past the end of the output", f.name());
        }
    }
    worst
}

/// One down launch, `nj` jobs with their own matrix and h rows (hr = j * nt).
fn run_down(c: &Case, mats: &[Vec<u8>], nt: usize, base_off: usize, tight: bool, seed: u64) -> f64 {
    let Case { f, rows, k } = *c;
    let nj = mats.len();
    let mb = rows * f.row_bytes(k);
    let stride = (mb + 15) & !15;
    let total = base_off + nj * stride + if tight { 0 } else { 64 };
    let mut host = vec![0xA5u8; total];
    for (j, m) in mats.iter().enumerate() {
        host[base_off + j * stride..base_off + j * stride + mb].copy_from_slice(m);
    }
    if tight {
        host.truncate(base_off + (nj - 1) * stride + mb);
    }
    let dw = DevBuf::from_slice(&host).unwrap();
    let mut rng = synth::Rng::new(seed);
    let hs: Vec<f32> = (0..nj * nt * k).map(|_| rng.unit() * 3.0).collect();
    let dh = DevBuf::from_slice(&hs).unwrap();
    let ystride = nt * rows + GUARD;
    let dy = DevBuf::from_slice(&vec![SENT; nj * ystride]).unwrap();
    let jobs: Vec<XaDownJob> = (0..nj).map(|j| XaDownJob { w: dw.at(base_off + j * stride) as *const _, hr: (j * nt) as i32, pad: 0, y: dy.at(j * ystride * 4) as *mut f32 }).collect();
    xa::down(f, &jobs, nt, rows, k, &dh, nj * nt).unwrap();
    let mut y = vec![0.0f32; nj * ystride];
    dy.download(0, &mut y).unwrap();
    let mut worst = 0.0f64;
    for j in 0..nj {
        for t in 0..nt {
            let (d, m) = dots(f, &mats[j], rows, k, &hs[(j * nt + t) * k..(j * nt + t + 1) * k]);
            for i in 0..rows {
                let got = y[j * ystride + t * rows + i] as f64;
                let e = (got - d[i]).abs() / (m[i] + 1e-30);
                assert!(e <= TOL, "{} down {rows}x{k} nt {nt} job {j}/{nj} t{t} i{i} off {base_off}: gpu {got} ref {} sum|wx| {} rel {e:.3e}", f.name(), d[i], m[i]);
                worst = worst.max(e / TOL);
            }
        }
        for i in 0..GUARD {
            assert_eq!(y[j * ystride + nt * rows + i], SENT, "{} down job {j}: wrote past the end of the output", f.name());
        }
    }
    worst
}

const FMTS: [WFmt; 3] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS];

#[test]
fn xa_random_blocks_all_formats_both_shapes_nt_1_2() {
    for f in FMTS {
        let g: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 2304, 5120, 7 + j + f.id() as u64)).collect();
        let u: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 2304, 5120, 70 + j + f.id() as u64)).collect();
        for nt in [1usize, 2] {
            let w = run_gu(&Case { f, rows: 2304, k: 5120 }, &g, &u, nt, 0, false, 1 + nt as u64);
            println!("{} gu 2304x5120 nt {nt}: worst err / bound {w:.3}", f.name());
        }
        let d: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 5120, 2304, 700 + j + f.id() as u64)).collect();
        for nt in [1usize, 2] {
            let w = run_down(&Case { f, rows: 5120, k: 2304 }, &d, nt, 0, false, 11 + nt as u64);
            println!("{} down 5120x2304 nt {nt}: worst err / bound {w:.3}", f.name());
        }
    }
}

#[test]
fn xa_odd_row_counts_and_k() {
    // rows not a multiple of 8 / 16, K = 256 .. 1280: the tail rows are clamped and must not be written or skipped
    for f in FMTS {
        for &rows in &[1usize, 3, 7, 8, 9, 13, 15, 16, 17, 37] {
            for &k in &[256usize, 768, 1280] {
                let c = Case { f, rows, k };
                let g = vec![synth::matrix(f, rows, k, 31 + rows as u64)];
                let u = vec![synth::matrix(f, rows, k, 32 + rows as u64)];
                run_gu(&c, &g, &u, 2, 0, false, 5);
                run_gu(&c, &g, &u, 1, 0, false, 6);
                run_down(&c, &g, 2, 0, false, 7);
                run_down(&c, &g, 1, 0, false, 8);
            }
        }
    }
}

#[test]
fn xa_every_job_has_its_own_matrices_and_inputs() {
    // job counts at the launch limits; a different matrix and x per job, so a job-index mix-up shows
    for f in FMTS {
        for &nj in &[1usize, 2, 6, 12, 33, xa::XA_MAXJ] {
            let g: Vec<Vec<u8>> = (0..nj).map(|j| synth::matrix(f, 40, 512, 500 + j as u64)).collect();
            let u: Vec<Vec<u8>> = (0..nj).map(|j| synth::matrix(f, 40, 512, 900 + j as u64)).collect();
            let c = Case { f, rows: 40, k: 512 };
            run_gu(&c, &g, &u, 1, 0, false, 9 + nj as u64);
            run_gu(&c, &g, &u, 2, 0, false, 10 + nj as u64);
            run_down(&c, &g, 1, 0, false, 11 + nj as u64);
            run_down(&c, &g, 2, 0, false, 12 + nj as u64);
        }
    }
}

#[test]
fn xa_t3_as_two_launches_and_shared_rows() {
    // T = 3 rows of one expert = a launch with nt 2 (rows 0, 1) and one with nt 1 (row 2); jobs may point at overlapping x rows
    let f = WFmt::IQ1M;
    let (rows, k) = (64usize, 1024usize);
    let g = synth::matrix(f, rows, k, 1);
    let u = synth::matrix(f, rows, k, 2);
    let dg = DevBuf::from_slice(&g).unwrap();
    let du = DevBuf::from_slice(&u).unwrap();
    let mut rng = synth::Rng::new(3);
    let xs: Vec<f32> = (0..3 * k).map(|_| rng.unit()).collect();
    let dx = DevBuf::from_slice(&xs).unwrap();
    let dh = DevBuf::new(3 * rows * 4).unwrap();
    let mk = |xr: i32, off: usize| XaGuJob { gate: dg.ptr(), up: du.ptr(), xr, pad: 0, h: dh.at(off) as *mut f32, pf: std::ptr::null(), pf_bytes: 0 };
    xa::gu(f, &[mk(0, 0)], 2, rows, k, &dx, 3).unwrap();
    xa::gu(f, &[mk(2, 2 * rows * 4)], 1, rows, k, &dx, 3).unwrap();
    let mut h = vec![0.0f32; 3 * rows];
    dh.download(0, &mut h).unwrap();
    for t in 0..3 {
        let x = &xs[t * k..(t + 1) * k];
        let (gd, mg) = dots(f, &g, rows, k, x);
        let (ud, mu) = dots(f, &u, rows, k, x);
        let (hr, hb) = swiglu_ref(&gd, &mg, &ud, &mu);
        for i in 0..rows {
            assert!((h[t * rows + i] as f64 - hr[i]).abs() <= hb[i], "row t{t} i{i}");
        }
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ds-quant/tests/fixtures").join(format!("{name}.bin"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn xa_real_fixture_slices() {
    // slices of the real DeepSeek V4.1 Flash file (ds-quant/tests/fixtures/manifest.tsv): K = 5120 slices as gate and up (different slices
    // of the same format), the K = 2304 slice as a down matrix
    for (a, b, f) in [("iq1m_up_e0", "iq1m_up_e383", WFmt::IQ1M), ("iq2xxs_up_e0", "iq2xxs_up_e100", WFmt::IQ2XXS), ("iq2xs_up_e0", "iq2xs_up_e250", WFmt::IQ2XS)] {
        let (ga, gb) = (fixture(a), fixture(b));
        let rb = f.row_bytes(5120);
        let rows = (ga.len() / rb).min(gb.len() / rb);
        let c = Case { f, rows, k: 5120 };
        for nt in [1usize, 2] {
            let w = run_gu(&c, &[ga[..rows * rb].to_vec()], &[gb[..rows * rb].to_vec()], nt, 0, false, 31 + nt as u64);
            println!("{a}/{b}: {rows} rows nt {nt} worst err / bound {w:.3}");
        }
    }
    let f = WFmt::IQ1M;
    let d = fixture("iq1m_down_e5");
    let rows = d.len() / f.row_bytes(2304);
    for nt in [1usize, 2] {
        run_down(&Case { f, rows, k: 2304 }, &[d.clone()], nt, 0, false, 41);
    }
}

#[test]
fn xa_ds_quant_random_fixtures() {
    // the random-byte fixtures of ds-quant (golden from gguf-py), including subnormal / huge f16 scales, viewed as rows of K = 2048
    for (name, f) in [("rand_IQ1_M", WFmt::IQ1M), ("rand_IQ2_XXS", WFmt::IQ2XXS), ("rand_IQ2_XS", WFmt::IQ2XS)] {
        let w = fixture(name);
        let nb = w.len() / f.block_bytes();
        let bpr = if nb % 8 == 0 { 8 } else { 1 };
        let k = 256 * bpr;
        let rows = nb / bpr;
        let w = w[..rows * f.row_bytes(k)].to_vec();
        // huge scales make the products large but the bound is relative to sum|wx|, so it still holds; only finite values are compared
        let c = Case { f, rows, k };
        let mut rng = synth::Rng::new(77);
        let x: Vec<f32> = (0..2 * k).map(|_| rng.unit()).collect();
        let dw = DevBuf::from_slice(&w).unwrap();
        let dx = DevBuf::from_slice(&x).unwrap();
        let dy = DevBuf::new(2 * rows * 4).unwrap();
        xa::down(f, &[XaDownJob { w: dw.ptr(), hr: 0, pad: 0, y: dy.ptr() as *mut f32 }], 2, rows, k, &dx, 2).unwrap();
        let mut y = vec![0.0f32; 2 * rows];
        dy.download(0, &mut y).unwrap();
        for t in 0..2 {
            let (d, m) = dots(f, &w, rows, k, &x[t * k..(t + 1) * k]);
            for i in 0..rows {
                let got = y[t * rows + i] as f64;
                if !d[i].is_finite() || !got.is_finite() {
                    continue;
                }
                assert!((got - d[i]).abs() <= TOL * m[i] + 1e-30, "{name} t{t} row {i}: gpu {got} ref {} sum|wx| {}", d[i], m[i]);
            }
        }
        let _ = c;
    }
}

#[test]
fn xa_matrices_at_the_alignment_the_formats_allow_and_buffer_ends_exactly_there() {
    // IQ2_* rows are 2-byte aligned (594 / 666 byte rows); IQ1_M needs 8. tight = no padding after the data (compute-sanitizer: no read outside)
    for f in FMTS {
        let offs: &[usize] = if f == WFmt::IQ1M { &[0, 8] } else { &[0, 2, 6, 10, 14] };
        let g: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 37, 2304, 300 + j)).collect();
        let u: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 37, 2304, 400 + j)).collect();
        for &o in offs {
            run_gu(&Case { f, rows: 37, k: 2304 }, &g, &u, 2, o, true, 123 + o as u64);
            run_gu(&Case { f, rows: 37, k: 2304 }, &g, &u, 1, o, true, 124 + o as u64);
            run_down(&Case { f, rows: 37, k: 2304 }, &g, 2, o, true, 125 + o as u64);
            run_down(&Case { f, rows: 37, k: 2304 }, &g, 1, o, true, 126 + o as u64);
        }
    }
}

#[test]
fn xa_rejects_misaligned_and_bad_arguments() {
    let f = WFmt::IQ1M;
    let w = synth::matrix(f, 8, 256, 1);
    let dw = DevBuf::from_slice(&w).unwrap();
    let dx = DevBuf::from_slice(&vec![1.0f32; 2 * 256]).unwrap();
    let dh = DevBuf::new(2 * 8 * 4).unwrap();
    let ok = XaGuJob { gate: dw.ptr(), up: dw.ptr(), xr: 0, pad: 0, h: dh.ptr() as *mut f32, pf: std::ptr::null(), pf_bytes: 0 };
    xa::gu(f, &[ok], 1, 8, 256, &dx, 1).unwrap();
    assert!(xa::gu(f, &[XaGuJob { gate: dw.at(1) as *const _, ..ok }], 1, 8, 256, &dx, 1).is_err(), "weights one byte off");
    assert!(xa::gu(f, &[XaGuJob { xr: 1, ..ok }], 1, 8, 256, &dx, 1).is_err(), "x row out of range");
    assert!(xa::gu(f, &[XaGuJob { xr: 1, ..ok }], 2, 8, 256, &dx, 2).is_err(), "nt rows out of range");
    assert!(xa::gu(f, &[ok], 3, 8, 256, &dx, 3).is_err(), "nt 3");
    assert!(xa::gu(f, &[ok], 1, 8, 300, &dx, 1).is_err(), "K not a multiple of 256");
    assert!(xa::gu(f, &[], 1, 8, 256, &dx, 1).is_err(), "no jobs");
    assert!(xa::gu(WFmt::Q5K, &[ok], 1, 8, 256, &dx, 1).is_err(), "format not supported");
    // the error is recoverable
    xa::gu(f, &[ok], 1, 8, 256, &dx, 1).unwrap();
    ds_cuda::sync().unwrap();
}

/// First shard of the served model, or None when the files are not on this machine.
fn model_first_shard() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("DS_QUANT_MODELS")?);
    let dir = if dir.join("DeepSeek-V4.1-Flash").is_dir() {
        dir.join("DeepSeek-V4.1-Flash")
    } else {
        dir
    };
    let mut v: Vec<_> = std::fs::read_dir(&dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).map_or(false, |n| n.ends_with(".gguf") && n.contains("-00001-of-"))).collect();
    v.sort();
    v.into_iter().next()
}

#[test]
fn xa_whole_real_experts_gate_up_swiglu_down() {
    // Complete experts (2,304 x 5,120 and 5,120 x 2,304) straight from the model file through ds-gguf, one per (gate-up, down) format pair that
    // occurs. CPU reference of the whole chain in f64: g, u -> h = silu(g) u (f64, not rounded) -> y = down h. GPU: gu launch, then down launch on its h.
    // Bound on |y err|: sum_i |w_ki| * hb_i + 2e-5 * sum_i |w_ki h_i| (hb_i = the bound on |h err| of swiglu_ref).
    let Some(first) = model_first_shard() else {
        eprintln!("model files not found: test skipped (set DS_QUANT_MODELS)");
        return;
    };
    let set = ds_gguf::GgufSet::open(&first).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for l in 0..40usize {
        let g = set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().clone();
        let d = set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap().clone();
        let (fg, fd) = (WFmt::from_ggml(g.ty.id()).expect("gate format"), WFmt::from_ggml(d.ty.id()).expect("down format"));
        if !seen.insert((fg, fd)) {
            continue;
        }
        let u = set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight")).unwrap().clone();
        let e = (l as u64 * 37 + 5) % 384;
        let mut gb = vec![0u8; 2304 * fg.row_bytes(5120)];
        let mut ub = gb.clone();
        let mut db = vec![0u8; 5120 * fd.row_bytes(2304)];
        set.read_expert_into(&g, e, &mut gb).unwrap();
        set.read_expert_into(&u, e, &mut ub).unwrap();
        set.read_expert_into(&d, e, &mut db).unwrap();
        for nt in [1usize, 2] {
            let mut rng = synth::Rng::new(5 + l as u64);
            let xs: Vec<f32> = (0..nt * 5120).map(|_| rng.unit()).collect();
            let dgb = DevBuf::from_slice(&gb).unwrap();
            let dub = DevBuf::from_slice(&ub).unwrap();
            let ddb = DevBuf::from_slice(&db).unwrap();
            let dx = DevBuf::from_slice(&xs).unwrap();
            let dh = DevBuf::new(nt * 2304 * 4).unwrap();
            let dy = DevBuf::new(nt * 5120 * 4).unwrap();
            xa::gu(fg, &[XaGuJob { gate: dgb.ptr(), up: dub.ptr(), xr: 0, pad: 0, h: dh.ptr() as *mut f32, pf: ddb.ptr(), pf_bytes: db.len() as u64 }], nt, 2304, 5120, &dx, nt).unwrap();
            xa::down(fd, &[XaDownJob { w: ddb.ptr(), hr: 0, pad: 0, y: dy.ptr() as *mut f32 }], nt, 5120, 2304, &dh, nt).unwrap();
            let mut y = vec![0.0f32; nt * 5120];
            dy.download(0, &mut y).unwrap();
            let mut dec = vec![0.0f32; 2304];
            let rbd = fd.row_bytes(2304);
            let mut worst = 0.0f64;
            for t in 0..nt {
                let x = &xs[t * 5120..(t + 1) * 5120];
                let (gd, mg) = dots(fg, &gb, 2304, 5120, x);
                let (ud, mu) = dots(fg, &ub, 2304, 5120, x);
                let (hr, hb) = swiglu_ref(&gd, &mg, &ud, &mu);
                for r in 0..5120 {
                    ds_quant::decode_blocks(qf(fd), &db[r * rbd..(r + 1) * rbd], &mut dec).unwrap();
                    let (mut s, mut b, mut a) = (0.0f64, 1e-30f64, 0.0f64);
                    for i in 0..2304 {
                        let w = dec[i] as f64;
                        s += w * hr[i];
                        b += w.abs() * hb[i];
                        a += (w * hr[i]).abs();
                    }
                    let bound = b + TOL * a;
                    let err = (y[t * 5120 + r] as f64 - s).abs();
                    assert!(err <= bound, "layer {l} {}/{} nt {nt} row t{t} r{r}: gpu {} ref {s} bound {bound}", fg.name(), fd.name(), y[t * 5120 + r]);
                    worst = worst.max(err / bound);
                }
            }
            println!("layer {l} expert {e} {}/{} nt {nt}: whole expert worst err / bound {worst:.3}", fg.name(), fd.name());
        }
    }
    println!("{} format pairs covered: {:?}", seen.len(), seen.iter().map(|(a, b)| format!("{}/{}", a.name(), b.name())).collect::<Vec<_>>());
    assert!(seen.len() >= 2);
}
