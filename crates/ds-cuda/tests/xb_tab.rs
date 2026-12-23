//! Table kernels against the CPU ground truth (ds-quant), same tolerance as tests/gemv.rs:
//! |gpu - ref| <= 2e-5 * sum_i |w_i x_i|. The table kernels re-order the sums (half-pattern sums of 4 products,
//! then per-group scale), so results differ from the direct kernel in the last bits; the bound is the same.

use ds_cuda::{synth, xb, DevBuf, WFmt};
use ds_quant::QuantFormat;
use std::ffi::c_void;
use std::path::PathBuf;

const TOL: f64 = 2e-5;

fn qf(f: WFmt) -> QuantFormat {
    QuantFormat::from_ggml_type(f.id() as u32).unwrap()
}

/// (ref dot, sum |w x|) for every t, row of one matrix.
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
    (dots, mags)
}

/// groups[g] = (matrices, x of T rows). Runs xb::gemv once over all groups, sums the chunk partials on the host,
/// checks every output; returns the worst relative error.
fn run_groups(f: WFmt, variant: usize, groups: &[(Vec<Vec<u8>>, Vec<f32>)], rows: usize, k: usize, t: usize) -> f64 {
    let nch = xb::nch(f, k, t, variant);
    let mut keep = Vec::new();
    let mut gs = Vec::new();
    let mut outs = Vec::new();
    for (mats, x) in groups {
        let dx = DevBuf::from_slice(x).unwrap();
        let ws: Vec<DevBuf> = mats.iter().map(|m| DevBuf::from_slice(m).unwrap()).collect();
        // one extra guard float after the outputs: nothing may be written there
        let n = nch * t * mats.len() * rows;
        let dy = DevBuf::from_slice(&vec![f32::from_bits(0x7fc0_1234); n + 1]).unwrap();
        let ptrs: Vec<*const c_void> = ws.iter().map(|b| b.ptr() as *const c_void).collect();
        gs.push(xb::XbGroup::new(dx.ptr() as *const f32, dy.ptr() as *mut f32, &ptrs));
        outs.push((dy, n));
        keep.push((dx, ws));
    }
    xb::gemv(f, variant, &gs, rows, k, t).unwrap();
    let mut worst = 0.0f64;
    for (gi, (mats, x)) in groups.iter().enumerate() {
        let (dy, n) = &outs[gi];
        let mut y = vec![0.0f32; n + 1];
        dy.download(0, &mut y).unwrap();
        assert_eq!(y[*n].to_bits(), 0x7fc0_1234, "guard float overwritten");
        let nw = mats.len();
        for (j, m) in mats.iter().enumerate() {
            let (dots, mags) = reference(f, m, rows, k, x, t);
            for tt in 0..t {
                for r in 0..rows {
                    let mut g = 0.0f64;
                    for c in 0..nch {
                        g += y[((c * nw + j) * t + tt) * rows + r] as f64;
                    }
                    let i = tt * rows + r;
                    let e = (g - dots[i]).abs() / (mags[i] + 1e-30);
                    assert!(e <= TOL, "{} {}x{} T{} v{variant} group {gi} mat {j} t {tt} row {r}: gpu {g} ref {} sum|wx| {} rel {e:.3e}", f.name(), rows, k, t, dots[i], mags[i]);
                    worst = worst.max(e);
                }
            }
        }
    }
    worst
}

fn rand_x(t: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = synth::Rng::new(seed);
    (0..t * k).map(|_| rng.unit()).collect()
}

/// Every variant the bench and the engine path use, per format.
fn variants(f: WFmt) -> Vec<usize> {
    xb::test_variants(f)
}

#[test]
fn xb_random_blocks_both_shapes_t1_t2_every_variant() {
    for f in xb::FORMATS {
        for &(rows, k, nw) in &[(2304usize, 5120usize, 3usize), (5120, 2304, 1)] {
            let mats: Vec<Vec<u8>> = (0..nw).map(|i| synth::matrix(f, rows, k, 31 + i as u64 + rows as u64)).collect();
            for &t in &[1usize, 2] {
                let x = rand_x(t, k, 77 + t as u64);
                for v in variants(f) {
                    let w = run_groups(f, v, &[(mats.clone(), x.clone())], rows, k, t);
                    println!("{} {rows}x{k} T{t} v{v} ({}): worst rel {w:.2e}", f.name(), xb::variant_name(v));
                }
            }
        }
    }
}

/// What the two cards of a pair have of an expert's down matrix: 5 and 4 of the 9 blocks of a row.
#[test]
fn xb_halves_of_down() {
    for f in xb::FORMATS {
        for k in [1280usize, 1024] {
            if (f.name(), k) == (xb::FORMATS[0].name(), 1280) {
                continue; // IQ1_M: no table kernel for this many columns
            }
            assert_eq!(xb::nch(f, k, 1, 64), 1);
            for v in [64 + 16 + 32, 64 + 16 + 32 + 2] {
                for rows in [5120usize, 1001, 3] {
                    let groups: Vec<(Vec<Vec<u8>>, Vec<f32>)> = (0..6).map(|g| (vec![synth::matrix(f, rows, k, 300 + g)], rand_x(1, k, 40 + g))).collect();
                    let w = run_groups(f, v, &groups, rows, k, 1);
                    println!("{} {rows}x{k} v{v}: worst rel {w:.2e}", f.name());
                }
            }
        }
    }
}

#[test]
fn xb_several_groups_each_its_own_x_and_matrices() {
    // a group-index or job-index mix-up must show: every group has its own x and its own matrices
    for f in xb::FORMATS {
        for &(rows, k) in &[(2304usize, 5120usize), (5120, 2304)] {
            for &(ng, nw) in &[(2usize, 12usize), (6, 1), (3, 5)] {
                let groups: Vec<(Vec<Vec<u8>>, Vec<f32>)> = (0..ng)
                    .map(|g| ((0..nw).map(|j| synth::matrix(f, rows, k, (1000 * g + j) as u64 + 3)).collect(), rand_x(1, k, 500 + g as u64)))
                    .collect();
                let v = xb::default_variant(f, k, 1);
                run_groups(f, v, &groups, rows, k, 1);
            }
        }
    }
}

#[test]
fn xb_odd_row_counts() {
    for f in xb::FORMATS {
        for &k in &[2304usize, 5120] {
            for &rows in &[1usize, 3, 13, 37, 1001] {
                let mats: Vec<Vec<u8>> = (0..2).map(|i| synth::matrix(f, rows, k, 99 + rows as u64 + i)).collect();
                for &t in &[1usize, 2] {
                    for v in variants(f) {
                        run_groups(f, v, &[(mats.clone(), rand_x(t, k, 5 + rows as u64))], rows, k, t);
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
fn xb_real_fixture_slices() {
    let cases: [(&str, WFmt, usize); 7] = [
        ("iq1m_up_e0", WFmt::IQ1M, 5120),
        ("iq1m_up_e383", WFmt::IQ1M, 5120),
        ("iq1m_down_e5", WFmt::IQ1M, 2304),
        ("iq2xxs_up_e0", WFmt::IQ2XXS, 5120),
        ("iq2xxs_up_e100", WFmt::IQ2XXS, 5120),
        ("iq2xs_up_e0", WFmt::IQ2XS, 5120),
        ("iq2xs_up_e250", WFmt::IQ2XS, 5120),
    ];
    for (name, f, k) in cases {
        if !xb::FORMATS.contains(&f) {
            continue;
        }
        let w = fixture(name);
        let rows = w.len() / f.row_bytes(k);
        assert!(rows >= 1, "{name}");
        let w = w[..rows * f.row_bytes(k)].to_vec();
        for &t in &[1usize, 2] {
            for v in variants(f) {
                let e = run_groups(f, v, &[(vec![w.clone()], rand_x(t, k, 9))], rows, k, t);
                println!("{name} ({rows} rows) T{t} v{v}: worst rel {e:.2e}");
            }
        }
    }
}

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
fn xb_whole_real_experts_gemv_and_expert_vs_cpu() {
    // Whole experts from the model file: gate and up (2,304 x 5,120) sharing x, down (5,120 x 2,304); every format pair
    // whose formats the table kernels cover; T = 1 and 2. Then the whole expert (gate, up, SwiGLU, down) through the
    // engine path of xb (xb::expert_forward) against a CPU f64 reference.
    let Some(first) = model_first_shard() else {
        eprintln!("model files not found: test skipped (set DS_QUANT_MODELS)");
        return;
    };
    let set = ds_gguf::GgufSet::open(&first).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for l in 0..40usize {
        let g = set.require_tensor(&format!("blk.{l}.ffn_gate_exps.weight")).unwrap().clone();
        let d = set.require_tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap().clone();
        let (fg, fd) = (WFmt::from_ggml(g.ty.id()).unwrap(), WFmt::from_ggml(d.ty.id()).unwrap());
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
        // T = 3: the table kernels take T <= 2 per call, so xb_layer runs T = 3 through the direct kernels; checked here end to end
        for &t in &[1usize, 2, 3] {
            if xb::FORMATS.contains(&fg) && t <= 2 {
                let w1 = run_groups(fg, xb::default_variant(fg, 5120, t), &[(vec![gb.clone(), ub.clone()], rand_x(t, 5120, 5 + l as u64))], 2304, 5120, t);
                println!("layer {l} expert {e} {} gate+up T{t}: worst rel {w1:.2e}", fg.name());
            }
            if xb::FORMATS.contains(&fd) && t <= 2 {
                let w2 = run_groups(fd, xb::default_variant(fd, 2304, t), &[(vec![db.clone()], rand_x(t, 2304, 6 + l as u64))], 5120, 2304, t);
                println!("layer {l} expert {e} {} down T{t}: worst rel {w2:.2e}", fd.name());
            }
            // whole expert through the engine path
            let x = rand_x(t, 5120, 40 + l as u64);
            let out = xb::expert_forward_host(fg, fd, &gb, &ub, &db, &x, t).unwrap();
            let (r, m) = expert_ref(fg, fd, &gb, &ub, &db, &x, t);
            let mut worst = 0.0f64;
            for i in 0..t * 5120 {
                let e = (out[i] as f64 - r[i]).abs() / (m[i] + 1e-30);
                assert!(e <= 1.0, "layer {l} expert T{t} out {i}: gpu {} ref {} bound {} err/bound {e:.3e}", out[i], r[i], m[i]);
                worst = worst.max(e);
            }
            println!("layer {l} expert {e} {}/{} whole expert T{t}: worst error / bound {worst:.2e}", fg.name(), fd.name());
        }
    }
    assert!(seen.len() >= 2);
}

/// CPU reference of one expert: h = silu(G x) * (U x) in f64 from ds-quant decoded weights, y = D h (f64), and an error bound per
/// output: 2e-5 * sum_j |D_ij h_j| (down GEMV) + sum_j |D_ij| * eh_j, where eh_j bounds the error of h_j coming from the gate / up
/// GEMVs (each within 2e-5 * sum |w x|): eh = |silu'(g)| * 2e-5 * Mg * |u| + |silu(g)| * 2e-5 * Mu, plus f32 rounding of h.
fn expert_ref(fg: WFmt, fd: WFmt, g: &[u8], u: &[u8], d: &[u8], x: &[f32], t: usize) -> (Vec<f64>, Vec<f64>) {
    let (gd, gm) = reference(fg, g, 2304, 5120, x, t);
    let (ud, um) = reference(fg, u, 2304, 5120, x, t);
    let mut h = vec![0f32; t * 2304];
    let mut eh = vec![0f32; t * 2304];
    for i in 0..t * 2304 {
        let gv = gd[i];
        let sg = 1.0 / (1.0 + (-gv).exp());
        let silu = gv * sg;
        let dsilu = sg * (1.0 + gv * (1.0 - sg));
        let hv = silu * ud[i];
        h[i] = hv as f32;
        eh[i] = (dsilu.abs() * TOL * gm[i] * ud[i].abs() + silu.abs() * TOL * um[i] + hv.abs() * 1.2e-7) as f32;
    }
    let (y, ym) = reference(fd, d, 5120, 2304, &h, t);
    let (_, em) = reference(fd, d, 5120, 2304, &eh, t);
    let bound: Vec<f64> = (0..t * 5120).map(|i| TOL * ym[i] + em[i]).collect();
    (y, bound)
}
