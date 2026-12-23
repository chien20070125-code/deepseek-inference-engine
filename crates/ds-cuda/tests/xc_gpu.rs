//! GPU tests of the XC integer-dot kernels (work stream XC). They run code on the GPU: start them through gpulock.sh.
//!
//! Reference: ds-quant decode of the ORIGINAL GGUF bytes, f64 dot, tolerance |gpu - ref| <= 2e-5 * sum |w x| (as tests/gemv.rs)
//! for NS = 4 (the default). NS = 3 (fast mode) is checked against a looser bound and its worst error is printed.
//! Covered: random valid blocks (odd row counts, several jobs, guard floats after every output), real fixture slices,
//! whole real experts of the model file, T = 1, 2, 3 (and 4), every dispatched row mapping, the SwiGLU mode, and a whole
//! expert (gate, up, SwiGLU, XQ of h, down) against a CPU reference.

use ds_cuda::xc::{gemv_q, to_xc, xq, xq_row_bytes, XqJob};
use ds_cuda::{synth, DevBuf, WFmt};
use ds_quant::QuantFormat;
use std::path::PathBuf;

const TOL4: f64 = 2e-5;
const TOL3: f64 = 1e-4;
const SENT: f32 = -12345.678;

fn qf(f: WFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// decoded rows (f32, ds-quant) of a GGUF matrix
fn decode(f: WFmt, w: &[u8], rows: usize, k: usize) -> Vec<f32> {
    let rb = f.row_bytes(k);
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        ds_quant::decode_blocks(qf(f), &w[r * rb..(r + 1) * rb], &mut out[r * k..(r + 1) * k]).unwrap();
    }
    out
}

/// (dots, sum |w x|) in f64 for T rows of x
fn reference(dec: &[f32], rows: usize, k: usize, x: &[f32], t: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0; t * rows];
    let mut m = vec![0.0; t * rows];
    for tt in 0..t {
        for r in 0..rows {
            let (mut s, mut a) = (0.0f64, 0.0f64);
            for (w, xv) in dec[r * k..(r + 1) * k].iter().zip(&x[tt * k..(tt + 1) * k]) {
                let p = *w as f64 * *xv as f64;
                s += p;
                a += p.abs();
            }
            d[tt * rows + r] = s;
            m[tt * rows + r] = a;
        }
    }
    (d, m)
}

/// x with a wide spread of group magnitudes (exercises the per-16-value exponent of XQ)
fn make_x(k: usize, t: usize, seed: u64) -> Vec<f32> {
    let mut rng = synth::Rng::new(seed);
    let mut x = vec![0.0f32; t * k];
    for (i, v) in x.iter_mut().enumerate() {
        let g = (i / 16) as u64;
        let scale = [1.0f32, 0.01, 30.0, 1e-4, 3.0][((g * 7 + seed) % 5) as usize];
        let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        *v = (u * 2.0 - 1.0) * scale;
        if i % 97 == 5 {
            *v = 0.0;
        }
    }
    x
}

fn to_xc_vec(f: WFmt, w: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let mut o = vec![0u8; w.len()];
    to_xc(f, w, rows, k, &mut o);
    o
}

/// Runs `mats` (GGUF bytes, all rows x k) as one launch of jobs on the same x; returns the worst |gpu-ref| / sum|wx|.
fn run(f: WFmt, mats: &[Vec<u8>], rows: usize, k: usize, t: usize, r: usize, ns: usize, seed: u64) -> f64 {
    let x = make_x(k, t, seed);
    let mb = f.row_bytes(k) * rows;
    let stride = (mb + 255) & !255;
    let wbuf = DevBuf::new(stride * mats.len()).unwrap();
    for (j, m) in mats.iter().enumerate() {
        wbuf.upload(j * stride, &to_xc_vec(f, m, rows, k)).unwrap();
    }
    let xb = DevBuf::from_slice(&x).unwrap();
    let xqb = DevBuf::new(t * xq_row_bytes(k, ns)).unwrap();
    xq(xb.ptr() as *const f32, k, t, k, xqb.ptr(), ns).unwrap();
    let ystride = t * rows + 8; // 8 guard floats after each job's output
    let yb = DevBuf::from_slice(&vec![SENT; ystride * mats.len()]).unwrap();
    let jobs: Vec<XqJob> = (0..mats.len())
        .map(|j| XqJob { w: wbuf.at(j * stride), xq: xqb.ptr() as *const u8, y: unsafe { (yb.ptr() as *mut f32).add(j * ystride) } })
        .collect();
    gemv_q(f, r, ns, false, &jobs, rows, k, t).unwrap();
    let mut y = vec![0.0f32; ystride * mats.len()];
    yb.download(0, &mut y).unwrap();
    let tol = if ns == 4 { TOL4 } else { TOL3 };
    let mut worst = 0.0f64;
    for (j, m) in mats.iter().enumerate() {
        let (d, mg) = reference(&decode(f, m, rows, k), rows, k, &x, t);
        for i in 0..t * rows {
            let g = y[j * ystride + i] as f64;
            let e = (g - d[i]).abs() / mg[i].max(1e-30);
            assert!(e <= tol, "{} {rows}x{k} T{t} R{r} NS{ns} job {j}: out {i} gpu {g} ref {} sum|wx| {} rel {e:.3e}", f.name(), d[i], mg[i]);
            worst = worst.max(e);
        }
        for i in t * rows..ystride {
            assert_eq!(y[j * ystride + i], SENT, "{} T{t} R{r} job {j}: wrote past the end of its output", f.name());
        }
    }
    worst
}

const FMTS: [WFmt; 3] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS];

#[test]
fn xc_gpu_random_blocks_odd_rows_all_mappings_t123() {
    for f in FMTS {
        for (rows, k, nj) in [(37usize, 512usize, 3usize), (5, 2304, 2), (64, 5120, 1), (1, 256, 1)] {
            let mats: Vec<Vec<u8>> = (0..nj).map(|j| synth::matrix(f, rows, k, 1000 + j as u64 * 17 + rows as u64)).collect();
            for t in [1usize, 2, 3, 4] {
                let rs: &[usize] = if t == 3 { &[1, 2, 4] } else { &[1, 2, 4, 11, 12, 21, 22] };
                for &r in rs {
                    for ns in [4usize, 3] {
                        let w = run(f, &mats, rows, k, t, r, ns, 7 + t as u64);
                        if r == 1 {
                            println!("{} {rows}x{k} jobs {nj} T{t} R{r} NS{ns}: worst rel {w:.2e}", f.name());
                        }
                    }
                }
            }
        }
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ds-quant/tests/fixtures").join(format!("{name}.bin"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn xc_gpu_real_fixture_slices() {
    for (name, f, k) in [
        ("iq1m_up_e0", WFmt::IQ1M, 5120),
        ("iq1m_up_e383", WFmt::IQ1M, 5120),
        ("iq1m_down_e5", WFmt::IQ1M, 2304),
        ("iq2xxs_up_e0", WFmt::IQ2XXS, 5120),
        ("iq2xxs_up_e100", WFmt::IQ2XXS, 5120),
        ("iq2xs_up_e0", WFmt::IQ2XS, 5120),
        ("iq2xs_up_e250", WFmt::IQ2XS, 5120),
        ("rand_IQ1_M", WFmt::IQ1M, 256),
        ("rand_IQ2_XXS", WFmt::IQ2XXS, 256),
        ("rand_IQ2_XS", WFmt::IQ2XS, 256),
    ] {
        let w = fixture(name);
        let rows = w.len() / f.row_bytes(k);
        let w = w[..rows * f.row_bytes(k)].to_vec();
        for t in [1usize, 2, 3] {
            for ns in [4usize, 3] {
                let worst = run(f, std::slice::from_ref(&w), rows, k, t, 1, ns, 3);
                println!("{name}: {rows} rows T{t} NS{ns} worst rel {worst:.2e}");
            }
        }
    }
}

fn model_first_shard() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("DS_QUANT_MODELS")?);
    let dir = if dir.join("DeepSeek-V4.1-Flash").is_dir() { dir.join("DeepSeek-V4.1-Flash") } else { dir };
    let mut v: Vec<_> = std::fs::read_dir(&dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).map_or(false, |n| n.ends_with(".gguf") && n.contains("-00001-of-"))).collect();
    v.sort();
    v.into_iter().next()
}

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

/// One whole real expert per (gate-up, down) format pair: each matrix against the reference (T = 1, 2, 3), then the
/// chain gate + up (SwiGLU mode) -> XQ(h) -> down against a CPU reference.
#[test]
fn xc_gpu_whole_real_experts_and_swiglu_chain() {
    let Some(first) = model_first_shard() else {
        eprintln!("model files not found: test skipped (set DS_QUANT_MODELS)");
        return;
    };
    let set = ds_gguf::GgufSet::open(&first).unwrap();
    let (ii, dd) = (2304usize, 5120usize);
    let mut seen = std::collections::BTreeSet::new();
    for l in 0..40usize {
        let g = set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().clone();
        let u = set.require_tensor(&format!("blk.{l}.ffn_up_exps.weight")).unwrap().clone();
        let d = set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap().clone();
        let (fg, fd) = (WFmt::from_ggml(g.ty.id()).unwrap(), WFmt::from_ggml(d.ty.id()).unwrap());
        if !seen.insert((fg, fd)) {
            continue;
        }
        let e = (l as u64 * 53 + 11) % 384;
        let mut gw = vec![0u8; ii * fg.row_bytes(dd)];
        let mut uw = gw.clone();
        let mut dw = vec![0u8; dd * fd.row_bytes(ii)];
        set.read_expert_into(&g, e, &mut gw).unwrap();
        set.read_expert_into(&u, e, &mut uw).unwrap();
        set.read_expert_into(&d, e, &mut dw).unwrap();
        for t in [1usize, 2, 3] {
            let a = run(fg, &[gw.clone(), uw.clone()], ii, dd, t, 1, 4, 11);
            let b = run(fd, std::slice::from_ref(&dw), dd, ii, t, if t == 3 { 2 } else { 22 }, 4, 13);
            println!("layer {l} expert {e} {}/{} T{t}: gate+up worst {a:.2e}, down worst {b:.2e}", fg.name(), fd.name());
        }
        // the chain, T = 2, NS = 4
        let t = 2usize;
        let ns = 4usize;
        let x: Vec<f32> = make_x(dd, t, 21).iter().map(|v| v * 0.05).collect();
        let gb = DevBuf::new(2 * gw.len() + 256).unwrap();
        let off_u = (gw.len() + 255) & !255;
        gb.upload(0, &to_xc_vec(fg, &gw, ii, dd)).unwrap();
        gb.upload(off_u, &to_xc_vec(fg, &uw, ii, dd)).unwrap();
        let db = DevBuf::from_slice(&to_xc_vec(fd, &dw, dd, ii)).unwrap();
        let xb = DevBuf::from_slice(&x).unwrap();
        let xqb = DevBuf::new(t * xq_row_bytes(dd, ns)).unwrap();
        xq(xb.ptr() as *const f32, dd, t, dd, xqb.ptr(), ns).unwrap();
        let hb = DevBuf::from_slice(&vec![SENT; t * ii]).unwrap();
        let jobs = [
            XqJob { w: gb.at(0), xq: xqb.ptr() as *const u8, y: hb.ptr() as *mut f32 },
            XqJob { w: gb.at(off_u), xq: xqb.ptr() as *const u8, y: hb.ptr() as *mut f32 },
        ];
        gemv_q(fg, 1, ns, true, &jobs, ii, dd, t).unwrap();
        let hqb = DevBuf::new(t * xq_row_bytes(ii, ns)).unwrap();
        xq(hb.ptr() as *const f32, ii, t, ii, hqb.ptr(), ns).unwrap();
        let ob = DevBuf::new(t * dd * 4).unwrap();
        gemv_q(fd, 2, ns, false, &[XqJob { w: db.ptr(), xq: hqb.ptr() as *const u8, y: ob.ptr() as *mut f32 }], dd, ii, t).unwrap();
        let mut h = vec![0.0f32; t * ii];
        hb.download(0, &mut h).unwrap();
        let mut o = vec![0.0f32; t * dd];
        ob.download(0, &mut o).unwrap();
        // h against the CPU SwiGLU of the reference gate / up, with the error the gate / up tolerance allows
        let (rg, mg) = reference(&decode(fg, &gw, ii, dd), ii, dd, &x, t);
        let (ru, mu) = reference(&decode(fg, &uw, ii, dd), ii, dd, &x, t);
        let mut href = vec![0.0f64; t * ii];
        let mut worst_h = 0.0f64;
        for i in 0..t * ii {
            let (gv, uv) = (rg[i], ru[i]);
            href[i] = silu(gv) * uv;
            let sig = 1.0 / (1.0 + (-gv).exp());
            let dsilu = sig * (1.0 + gv * (1.0 - sig));
            let tol = TOL4 * (dsilu.abs() * uv.abs() * mg[i] + silu(gv).abs() * mu[i]) + 1e-6 * href[i].abs() + 1e-30;
            let err = (h[i] as f64 - href[i]).abs();
            assert!(err <= tol, "layer {l} SwiGLU out {i}: gpu {} ref {} tol {tol:.3e}", h[i], href[i]);
            worst_h = worst_h.max(err / tol);
        }
        // down on the GPU h against the f64 reference on that same h (the down GEMV's own tolerance) ...
        let (rd, md) = reference(&decode(fd, &dw, dd, ii), dd, ii, &h, t);
        let mut worst_d = 0.0f64;
        for i in 0..t * dd {
            let e = (o[i] as f64 - rd[i]).abs() / md[i].max(1e-30);
            assert!(e <= TOL4, "layer {l} down out {i}: gpu {} ref {} rel {e:.3e}", o[i], rd[i]);
            worst_d = worst_d.max(e);
        }
        // ... and the whole chain against the all-CPU chain (printed: relative to sum |w_down h_ref|)
        let hr32: Vec<f32> = href.iter().map(|v| *v as f32).collect();
        let (rc, mc) = reference(&decode(fd, &dw, dd, ii), dd, ii, &hr32, t);
        let worst_c = (0..t * dd).map(|i| (o[i] as f64 - rc[i]).abs() / mc[i].max(1e-30)).fold(0.0, f64::max);
        println!("layer {l} expert {e} chain T{t}: SwiGLU worst err/tol {worst_h:.3}, down worst {worst_d:.2e}, whole chain vs CPU chain worst {worst_c:.2e}");
    }
    assert!(seen.len() >= 2);
}
