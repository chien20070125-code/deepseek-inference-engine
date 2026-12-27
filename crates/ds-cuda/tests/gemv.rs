//! Fused decode GEMV against the CPU ground truth (ds-quant): real fixture slices of the model
//! files and random valid blocks, every format, both shapes, T = 1..16, every thread mapping.
//!
//! Reference: each row decoded by ds-quant (bit-exact against gguf-py), products and sum in f64.
//! Tolerance: |gpu - ref| <= 2e-5 * sum_i |w_i x_i| + 1e-30.
//! Why: the GPU forms each product in f32 (exact decode, one rounding) and sums with f32 FMAs in
//! per-lane chains of at most 160 terms (K = 5120 / 32 lanes) plus a 5-level shuffle tree, so the
//! classic bound is about (160 + 5 + 1) * 2^-24 ~= 1.0e-5 times sum |w x|; 2e-5 leaves a factor 2.
//! A wrong decode of even one 8-value group changes the result by far more than this on random data.

use ds_cuda::{gemv, gemv_variant_name, gemv_variants, synth, DevBuf, GemvJob, WFmt};
use ds_quant::QuantFormat;
use std::path::PathBuf;

const TOL: f64 = 2e-5;

fn qf(f: WFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// (ref dot, sum |w x|) for every t, row.
fn reference(f: WFmt, w: &[u8], rows: usize, k: usize, x: &[f32], t: usize) -> (Vec<f64>, Vec<f64>) {
    let rb = f.row_bytes(k);
    let mut dots = vec![0.0; t * rows];
    let mut mags = vec![0.0; t * rows];
    let mut dec = vec![0.0f32; k];
    for r in 0..rows {
        ds_quant::decode_blocks(qf(f), &w[r * rb..(r + 1) * rb], &mut dec).unwrap();
        for tt in 0..t {
            let xs = &x[tt * k..(tt + 1) * k];
            let (mut s, mut m) = (0.0f64, 0.0f64);
            for (a, b) in dec.iter().zip(xs) {
                let p = *a as f64 * *b as f64;
                s += p;
                m += p.abs();
            }
            dots[tt * rows + r] = s;
            mags[tt * rows + r] = m;
        }
    }
    // the fused-kernel reference of ds-quant must agree with the decode+dot above
    for tt in 0..t.min(1) {
        let d = ds_quant::decode_and_dot_f64(qf(f), &w[..rb], &x[tt * k..(tt + 1) * k]).unwrap();
        assert!((d - dots[tt * rows]).abs() <= 1e-9 * mags[tt * rows].max(1e-30));
    }
    (dots, mags)
}

/// Runs the kernel with 2 jobs (same matrix, two outputs) and returns the worst error / magnitude.
fn run_case(f: WFmt, w: &[u8], rows: usize, k: usize, t: usize, variant: usize, seed: u64, refs: Option<&(Vec<f32>, Vec<f64>, Vec<f64>)>) -> f64 {
    let mut rng = synth::Rng::new(seed);
    let owned;
    let (x, dots, mags) = match refs {
        Some((x, d, m)) => (x, d, m),
        None => {
            let x: Vec<f32> = (0..t * k).map(|_| rng.unit()).collect();
            let (d, m) = reference(f, w, rows, k, &x, t);
            owned = (x, d, m);
            (&owned.0, &owned.1, &owned.2)
        }
    };
    let dw = DevBuf::from_slice(w).unwrap();
    let dx = DevBuf::from_slice(x).unwrap();
    let dy = DevBuf::new(2 * t * rows * 4).unwrap();
    let jobs = [
        GemvJob { w: dw.ptr(), x: dx.ptr() as *const f32, y: dy.ptr() as *mut f32 },
        GemvJob { w: dw.ptr(), x: dx.ptr() as *const f32, y: dy.at(t * rows * 4) as *mut f32 },
    ];
    gemv(f, Some(variant), &jobs, rows, k, t).unwrap();
    let mut y = vec![0.0f32; 2 * t * rows];
    dy.download(0, &mut y).unwrap();
    let mut worst = 0.0f64;
    for i in 0..t * rows {
        for j in 0..2 {
            let g = y[j * t * rows + i] as f64;
            let e = (g - dots[i]).abs() / (mags[i] + 1e-30);
            assert!(e <= TOL, "{} {}x{} T{} {}: out {i} gpu {g} ref {} sum|wx| {} rel {e:.3e}", f.name(), rows, k, t, gemv_variant_name(f, variant), dots[i], mags[i]);
            worst = worst.max(e);
        }
    }
    worst
}

#[test]
fn gemv_random_blocks_all_formats_shapes_t_variants() {
    let mut report = Vec::new();
    for f in WFmt::ALL {
        for &(rows, k) in &[(2304usize, 5120usize), (5120, 2304)] {
            let w = synth::matrix(f, rows, k, 7 + rows as u64 + f.id() as u64);
            for &t in &[1usize, 2, 4, 8, 16] {
                let mut rng = synth::Rng::new(1000 + t as u64);
                let x: Vec<f32> = (0..t * k).map(|_| rng.unit()).collect();
                let (d, m) = reference(f, &w, rows, k, &x, t);
                let refs = (x, d, m);
                let mut worst = 0.0f64;
                for v in 0..gemv_variants(f).len() {
                    worst = worst.max(run_case(f, &w, rows, k, t, v, 0, Some(&refs)));
                }
                report.push(format!("{} {}x{} T{}: worst rel {:.2e}", f.name(), rows, k, t, worst));
            }
        }
    }
    for r in report {
        println!("{r}");
    }
}

#[test]
fn gemv_odd_row_counts() {
    // rows not a multiple of 8 * R: the tail warps must neither write past the end nor skip rows
    for f in WFmt::ALL {
        for &rows in &[1usize, 3, 13, 37] {
            let w = synth::matrix(f, rows, 2304, 99 + rows as u64);
            for v in 0..gemv_variants(f).len() {
                run_case(f, &w, rows, 2304, 4, v, 5, None);
            }
        }
    }
}

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ds-quant/tests/fixtures").join(format!("{name}.bin"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn gemv_real_fixture_slices() {
    // slices of the real DeepSeek V4.1 Flash file (ds-quant/tests/fixtures/manifest.tsv)
    let cases: [(&str, WFmt, usize); 9] = [
        ("iq1m_up_e0", WFmt::IQ1M, 5120),
        ("iq1m_up_e383", WFmt::IQ1M, 5120),
        ("iq1m_down_e5", WFmt::IQ1M, 2304),
        ("iq2xxs_up_e0", WFmt::IQ2XXS, 5120),
        ("iq2xxs_up_e100", WFmt::IQ2XXS, 5120),
        ("iq2xs_up_e0", WFmt::IQ2XS, 5120),
        ("iq2xs_up_e250", WFmt::IQ2XS, 5120),
        ("q5k_tokembd_r0", WFmt::Q5K, 5120),
        ("q5k_tokembd_r100000", WFmt::Q5K, 5120),
    ];
    for (name, f, k) in cases {
        let w = fixture(name);
        let rows = w.len() / f.row_bytes(k);
        assert_eq!(rows * f.row_bytes(k), w.len(), "{name}");
        for &t in &[1usize, 4, 16] {
            for v in 0..gemv_variants(f).len() {
                let e = run_case(f, &w, rows, k, t, v, 31 + t as u64, None);
                if v == 0 && t == 1 {
                    println!("{name}: {rows} rows, rel {e:.2e}");
                }
            }
        }
    }
}

#[test]
fn gemv_ds_quant_random_fixtures() {
    // the random-byte fixtures of ds-quant (golden from gguf-py), including subnormal / huge f16 scales
    for (name, f) in [("rand_IQ1_M", WFmt::IQ1M), ("rand_IQ2_XXS", WFmt::IQ2XXS), ("rand_IQ2_XS", WFmt::IQ2XS), ("rand_Q5_K", WFmt::Q5K)] {
        let w = fixture(name);
        let nb = w.len() / f.block_bytes();
        // view the blocks as rows of K = 256 * 8 (or fewer) values
        let bpr = if nb % 8 == 0 { 8 } else { 1 };
        let k = 256 * bpr;
        let rows = nb / bpr;
        for v in 0..gemv_variants(f).len() {
            run_case(f, &w[..rows * f.row_bytes(k)], rows, k, 2, v, 77, None);
        }
    }
}


// ---------------------------------------------------------------------------------------------
// Added in K1r: the cases the first suite did not reach.
// ---------------------------------------------------------------------------------------------

const GUARD: usize = 16; // sentinel floats after every job's output
const SENT: f32 = 777.0;

/// `mats.len()` jobs, each with its OWN matrix and its OWN x, placed `base_off` bytes into one buffer (padding and
/// the bytes after the last matrix are 0xA5 garbage; the buffer ends exactly at the last matrix when `tight`).
/// Checks every output against ds-quant and that nothing past a job's output (the guard floats) was written.
/// Returns the worst error / sum|wx|.
fn run_multi(f: WFmt, mats: &[Vec<u8>], rows: usize, k: usize, t: usize, variant: Option<usize>, base_off: usize, tight: bool, seed: u64) -> f64 {
    let mut rng = synth::Rng::new(seed);
    let mb = rows * f.row_bytes(k);
    let stride = (mb + 15) & !15;
    let total = base_off + mats.len() * stride + if tight { 0 } else { 64 };
    let mut host = vec![0xA5u8; total];
    for (j, m) in mats.iter().enumerate() {
        host[base_off + j * stride..base_off + j * stride + mb].copy_from_slice(m);
    }
    if tight {
        host.truncate(base_off + (mats.len() - 1) * stride + mb);
    }
    let dw = DevBuf::from_slice(&host).unwrap();
    let xs: Vec<Vec<f32>> = (0..mats.len()).map(|_| (0..t * k).map(|_| rng.unit()).collect()).collect();
    let xflat: Vec<f32> = xs.iter().flatten().copied().collect();
    let dx = DevBuf::from_slice(&xflat).unwrap();
    let ystride = t * rows + GUARD;
    let dy = DevBuf::from_slice(&vec![SENT; mats.len() * ystride]).unwrap();
    let jobs: Vec<GemvJob> = (0..mats.len())
        .map(|j| GemvJob { w: dw.at(base_off + j * stride) as *const _, x: dx.at(j * t * k * 4) as *const f32, y: dy.at(j * ystride * 4) as *mut f32 })
        .collect();
    gemv(f, variant, &jobs, rows, k, t).unwrap();
    let mut y = vec![0.0f32; mats.len() * ystride];
    dy.download(0, &mut y).unwrap();
    let mut worst = 0.0f64;
    for (j, m) in mats.iter().enumerate() {
        let (d, mg) = reference(f, m, rows, k, &xs[j], t);
        for i in 0..t * rows {
            let g = y[j * ystride + i] as f64;
            let e = (g - d[i]).abs() / (mg[i] + 1e-30);
            assert!(e <= TOL, "{} {}x{} T{} job {j}/{} variant {variant:?} off {base_off}: out {i} gpu {g} ref {} rel {e:.3e}", f.name(), rows, k, t, mats.len(), d[i]);
            worst = worst.max(e);
        }
        for i in 0..GUARD {
            assert_eq!(y[j * ystride + t * rows + i], SENT, "{} T{t} job {j}: wrote past the end of the output", f.name());
        }
    }
    worst
}

#[test]
fn gemv_every_job_has_its_own_matrix_and_input() {
    // job counts at the launch limits, a different matrix and x per job (a job index mix-up shows)
    for f in WFmt::ALL {
        for &nj in &[1usize, 2, 12, 32, 33, ds_cuda::MAX_JOBS] {
            let mats: Vec<Vec<u8>> = (0..nj).map(|j| synth::matrix(f, 40, 512, 500 + j as u64)).collect();
            run_multi(f, &mats, 40, 512, 3, None, 0, false, 9 + nj as u64);
            run_multi(f, &mats, 40, 512, 1, Some(8), 0, false, 10 + nj as u64);
        }
    }
}

#[test]
fn gemv_any_t_not_only_powers_of_two() {
    // T = 3, 5, 6, 7, 9, 11, 15, 17, 20, 31 with the automatic mapping and a forced one; odd row counts too
    for f in WFmt::ALL {
        for &rows in &[1usize, 13, 100] {
            let mats: Vec<Vec<u8>> = (0..3).map(|j| synth::matrix(f, rows, 768, 40 + j)).collect();
            for &t in &[3usize, 5, 6, 7, 9, 11, 15, 17, 20, 31] {
                run_multi(f, &mats, rows, 768, t, None, 0, false, 70 + t as u64);
                run_multi(f, &mats, rows, 768, t, Some(t % gemv_variants(f).len()), 0, false, 80 + t as u64);
            }
        }
    }
}

#[test]
fn gemv_matrices_at_the_alignment_the_formats_allow_and_buffer_ends_exactly_there() {
    // IQ2_* rows are 2-byte aligned (594 / 666 byte rows); IQ1_M needs 8 and Q5_K 16. The staged mapping rounds its copy
    // out to 16 bytes on both sides: it must not read or write outside the buffer (tight = no padding after the data).
    for f in WFmt::ALL {
        let offs: &[usize] = match f {
            WFmt::IQ1M => &[0, 8],
            WFmt::Q4K | WFmt::Q5K => &[0, 16],
            _ => &[0, 2, 6, 10, 14],
        };
        let mats: Vec<Vec<u8>> = (0..2).map(|j| synth::matrix(f, 37, 2304, 300 + j)).collect();
        for &o in offs {
            for v in 0..gemv_variants(f).len() {
                run_multi(f, &mats, 37, 2304, 2, Some(v), o, true, 123 + o as u64);
            }
        }
    }
}

#[test]
fn gemv_rejects_misaligned_and_bad_arguments() {
    let f = WFmt::IQ1M;
    let w = synth::matrix(f, 8, 256, 1);
    let dw = DevBuf::from_slice(&w).unwrap();
    let dx = DevBuf::from_slice(&vec![1.0f32; 256]).unwrap();
    let dy = DevBuf::new(8 * 4).unwrap();
    let ok = GemvJob { w: dw.ptr(), x: dx.ptr() as *const f32, y: dy.ptr() as *mut f32 };
    gemv(f, None, &[ok], 8, 256, 1).unwrap();
    // w one byte off (the IQ1_M kernel loads 8 bytes at a time: this must be an error, not a misaligned-address fault)
    let bad_w = GemvJob { w: dw.at(1) as *const _, ..ok };
    assert!(gemv(f, None, &[bad_w], 8, 256, 1).is_err());
    let bad_x = GemvJob { x: unsafe { (dx.ptr() as *const f32).add(1) }, ..ok };
    assert!(gemv(f, None, &[bad_x], 8, 256, 1).is_err());
    assert!(gemv(f, None, &[ok], 8, 300, 1).is_err(), "K not a multiple of 256");
    assert!(gemv(f, None, &[ok], 8, 256, 0).is_err(), "T = 0");
    assert!(gemv(f, None, &[], 8, 256, 1).is_err(), "no jobs");
    assert!(gemv(f, Some(9), &[ok], 8, 256, 1).is_err(), "variant out of range");
    // the error is recoverable: a good call still works afterwards
    gemv(f, None, &[ok], 8, 256, 1).unwrap();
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
fn gemv_whole_real_experts_of_the_model_file() {
    // Complete experts (2,304 x 5,120 and 5,120 x 2,304, ~2.5-3.4 MB each) straight from the model file through ds-gguf,
    // layers chosen to cover every (gate-up, down) format pair that occurs; T = 1 and 3 (not a power of two).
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
        for &t in &[1usize, 3] {
            let w1 = run_multi(fg, &[gb.clone(), ub.clone()], 2304, 5120, t, None, 0, false, 5 + l as u64);
            let w2 = run_multi(fd, &[db.clone()], 5120, 2304, t, None, 0, false, 6 + l as u64);
            println!("layer {l} expert {e} {}/{} T{t}: worst rel {w1:.2e} / {w2:.2e}", fg.name(), fd.name());
        }
    }
    println!("{} format pairs covered: {:?}", seen.len(), seen.iter().map(|(a, b)| format!("{}/{}", a.name(), b.name())).collect::<Vec<_>>());
    assert!(seen.len() >= 2);
}

#[test]
fn gemv_tensor_a_row_does_not_see_the_others() {
    // the bits of a row of x are the same whether it is alone, in any place among up to eight, or in a second launch
    for f in [WFmt::Q4K, WFmt::Q5K] {
        for &(rows, k) in &[(1100usize, 1280usize), (300, 4096), (300, 8192), (130, 2304), (3, 256)] {
            let w = synth::matrix(f, rows, k, 21 + k as u64);
            let mut rng = synth::Rng::new(4 + k as u64);
            // rows of very different size, one of zeros
            let x: Vec<f32> = (0..11 * k).map(|i| if i / k == 5 { 0.0 } else { rng.unit() * [1.0, 1e-20, 3e7, 0.1][i / k % 4] }).collect();
            let dw = DevBuf::from_slice(&w).unwrap();
            let run = |t0: usize, t: usize| {
                let dx = DevBuf::from_slice(&x[t0 * k..(t0 + t) * k]).unwrap();
                let dy = DevBuf::new(t * rows * 4).unwrap();
                gemv(f, None, &[GemvJob { w: dw.ptr(), x: dx.ptr() as *const f32, y: dy.ptr() as *mut f32 }], rows, k, t).unwrap();
                let mut y = vec![0f32; t * rows];
                dy.download(0, &mut y).unwrap();
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let alone: Vec<Vec<u32>> = (0..11).map(|t| run(t, 1)).collect();
            assert!(alone[5].iter().all(|&b| f32::from_bits(b) == 0.0));
            for t in 2..=11 {
                for t0 in [0, 11 - t] {
                    let y = run(t0, t);
                    for i in 0..t {
                        assert_eq!(y[i * rows..(i + 1) * rows], alone[t0 + i], "{} {rows}x{k}: row {} of a window of {t}", f.name(), i);
                    }
                }
            }
        }
    }
}
