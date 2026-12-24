//! bench-chain: CPU checks of the small kernels that are cheap to check, plus shape, byte, launch and
//! determinism pins of the synthetic stage. The kernels are TIMING STAND-INS for the whole layer (no CPU reference of
//! a whole layer exists yet); these tests pin the steps that are exact.
//!
//! GPU tests: run them with nothing else on the GPU (cargo test -p ds-cuda --release --test chain).

use ds_cuda::chain::{expert_formats, test_api, ChainMode, ChainStage};
use ds_cuda::WFmt;

const D: usize = 5120;
const EPS: f64 = 1e-20;
const HC_EPS: f64 = 1e-6;

// ---- deterministic random numbers (splitmix64) ----
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    /// uniform in [-1, 1)
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * amp).collect()
    }
}

fn close(a: f32, b: f64, abs: f64, rel: f64) -> bool {
    ((a as f64) - b).abs() <= abs + rel * b.abs()
}

// ---- RMS norm ----
#[test]
fn rms_matches_cpu() {
    let mut r = Rng(1);
    for &n in &[512usize, 1280, 5120] {
        let v = r.vec(n, 3.0);
        let w = r.vec(n, 1.0);
        let g = test_api::rms(&v, &w).unwrap();
        let ss: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rs = 1.0 / (ss / n as f64 + EPS).sqrt();
        for i in 0..n {
            let want = v[i] as f64 * rs * w[i] as f64;
            assert!(close(g[i], want, 1e-6, 2e-6), "rms n {n} i {i}: {} vs {want}", g[i]);
        }
    }
}

// ---- SwiGLU with clamp 10 ----
#[test]
fn swiglu_matches_cpu() {
    let mut r = Rng(2);
    let mut g = r.vec(4096, 14.0);
    let mut u = r.vec(4096, 14.0);
    // the clamp edges exactly
    g[0] = 10.0; g[1] = 10.5; g[2] = -30.0; u[3] = 10.0; u[4] = -10.0; u[5] = 11.0; u[6] = -11.0;
    let h = test_api::swiglu(&g, &u).unwrap();
    for i in 0..g.len() {
        let z = (g[i] as f64).min(10.0);
        let want = z / (1.0 + (-z).exp()) * (u[i] as f64).clamp(-10.0, 10.0);
        assert!(close(h[i], want, 1e-6, 1e-5), "swiglu i {i}: {} vs {want}", h[i]);
    }
}

// ---- top-k (indexer selection) ----
fn topk_cpu(v: &[f32], k: usize) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap().then(a.cmp(&b)));
    let mut p: Vec<i32> = idx[..k.min(v.len())].iter().map(|&i| i as i32).collect();
    p.sort();
    p
}

#[test]
fn topk_matches_cpu_including_ties() {
    let mut r = Rng(3);
    // distinct values, long memory
    let v = r.vec(100_000, 50.0);
    let (p, of) = test_api::topk(&v, 512).unwrap();
    assert_eq!(of, 0);
    assert_eq!(p, topk_cpu(&v, 512));
    // heavy ties: 40 distinct levels (~500 rows each), so the 512th place falls inside a block of equal values
    // (lower index wins)
    let v: Vec<f32> = (0..20_000).map(|_| ((r.next() % 40) as f32) * 0.25 - 1.0).collect();
    let (p, of) = test_api::topk(&v, 512).unwrap();
    assert_eq!(of, 0);
    assert_eq!(p, topk_cpu(&v, 512));
    // documented limit: more than 2048 rows equal to the value at the cut raise the overflow flag
    let v: Vec<f32> = (0..20_000).map(|_| ((r.next() % 9) as f32) * 0.25 - 1.0).collect();
    let (_, of) = test_api::topk(&v, 512).unwrap();
    assert_eq!(of, 1);
    // negative and positive values with the same top bits, k = 2048 (the block candidates)
    let v: Vec<f32> = (0..16_384).map(|i| if i % 2 == 0 { 1.0 + r.f() * 1e-3 } else { -1.0 - r.f() * 1e-3 }).collect();
    let (p, _) = test_api::topk(&v, 2048).unwrap();
    assert_eq!(p, topk_cpu(&v, 2048));
}

// ---- quantisers (FP8 ring row, FP4 compressed row, fp4p index key): bit-exact against CPU ----
fn e4m3_dec(c: u8) -> f32 {
    let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((c >> 3) & 15) as i32;
    let m = (c & 7) as f32;
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}
/// round to nearest, ties to the even code, saturate at 448
fn e4m3_enc(x: f32) -> u8 {
    let sign = if x < 0.0 { 0x80u8 } else { 0 };
    let a = x.abs().min(448.0);
    let mut best = 0u8;
    let mut bd = f32::INFINITY;
    for c in 0u8..=126 {
        let d = (e4m3_dec(c) - a).abs();
        if d < bd || (d == bd && c % 2 == 0) {
            bd = d;
            best = c;
        }
    }
    sign | best
}
fn pow2ceil(x: f32) -> f32 {
    let mut p = 2f32.powi(-149);
    while p < x {
        p *= 2.0;
    }
    p
}
fn e2m1_code(v: f32) -> u32 {
    let s = if v < 0.0 { 8 } else { 0 };
    let a = v.abs();
    let c = if a <= 0.25 { 0 } else if a < 0.75 { 1 } else if a <= 1.25 { 2 } else if a < 1.75 { 3 } else if a <= 2.5 { 4 } else if a < 3.5 { 5 } else if a <= 5.0 { 6 } else { 7 };
    s | c
}
fn e2m1_val(c: u32) -> f32 {
    let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
    if c & 8 != 0 { -m } else { m }
}
fn quant_cpu(kind: i32, v: &[f32]) -> Vec<f32> {
    let g = if kind == 2 { 16 } else { 32 };
    let mut out = vec![0f32; v.len()];
    for (gi, grp) in v.chunks(g).enumerate() {
        let am = grp.iter().fold(0f32, |m, &x| m.max(x.abs()));
        for (i, &x) in grp.iter().enumerate() {
            out[gi * g + i] = match kind {
                1 => {
                    let s = pow2ceil(am.max(1e-4) / 448.0);
                    e4m3_dec(e4m3_enc((x / s).clamp(-448.0, 448.0))) * s
                }
                2 => {
                    let s = e4m3_dec(e4m3_enc(am.max(6.0 * 0.001953125) / 6.0));
                    e2m1_val(e2m1_code((x / s).clamp(-6.0, 6.0))) * s
                }
                _ => {
                    let s = pow2ceil(am.max(6.0 * f32::MIN_POSITIVE) / 6.0);
                    e2m1_val(e2m1_code(x / s)) * s
                }
            };
        }
    }
    out
}

#[test]
fn quantisers_bit_exact() {
    let mut r = Rng(4);
    let mut v = r.vec(32 * 256, 1.0);
    // groups at very different scales, an all-zero group and exact grid points / midpoints
    for (gi, grp) in v.chunks_mut(32).enumerate() {
        let sc = 2f32.powi((gi as i32 % 24) - 12);
        for x in grp.iter_mut() {
            *x *= sc;
        }
    }
    for x in v[64..96].iter_mut() {
        *x = 0.0;
    }
    let mids = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -2.5];
    for (i, &m) in mids.iter().enumerate() {
        v[128 + i] = m;
    }
    for kind in 1..=3 {
        let g = test_api::quant(kind, &v).unwrap();
        let c = quant_cpu(kind, &v);
        for i in 0..v.len() {
            assert_eq!(g[i].to_bits(), c[i].to_bits(), "quant kind {kind} i {i}: in {} gpu {} cpu {}", v[i], g[i], c[i]);
        }
    }
}

// ---- router: sqrt(softplus) + bias, top-6, weights normalised x 1.5 ----
#[test]
fn router_matches_cpu() {
    let mut r = Rng(5);
    for t in 1..=2usize {
        let xm = r.vec(t * D, 2.0);
        let rx: Vec<f32> = (0..t).map(|_| 0.5 + r.f().abs()).collect();
        let norm = r.vec(D, 1.0);
        let wg = r.vec(384 * D, 0.05);
        let bias = r.vec(384, 0.3);
        let (xn, picks, w) = test_api::router(t, &xm, &rx, &norm, &wg, &bias).unwrap();
        for tt in 0..t {
            let x: Vec<f64> = (0..D).map(|k| xm[tt * D + k] as f64 * rx[tt] as f64 * norm[k] as f64).collect();
            for k in 0..D {
                assert!(close(xn[tt * D + k], x[k], 1e-6, 1e-6), "xn t {tt} k {k}");
            }
            let sv: Vec<f64> = (0..384)
                .map(|e| {
                    let l: f64 = (0..D).map(|k| wg[e * D + k] as f64 * x[k]).sum();
                    let sp = if l > 20.0 { l } else { l.exp().ln_1p() };
                    sp.sqrt()
                })
                .collect();
            let sel: Vec<f64> = (0..384).map(|e| sv[e] + bias[e] as f64).collect();
            let mut idx: Vec<usize> = (0..384).collect();
            idx.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap().then(a.cmp(&b)));
            // only compare when the 6th / 7th gap is clear of f32 rounding
            assert!(sel[idx[5]] - sel[idx[6]] > 1e-5, "test data too close at the 6th place");
            let want: Vec<i32> = idx[..6].iter().map(|&i| i as i32).collect();
            assert_eq!(&picks[tt * 6..tt * 6 + 6], &want[..], "router picks t {tt}");
            let ssum: f64 = idx[..6].iter().map(|&i| sv[i]).sum();
            for j in 0..6 {
                let ww = sv[idx[j]] / ssum * 1.5;
                assert!(close(w[tt * 6 + j], ww, 1e-6, 1e-4), "router weight t {tt} j {j}: {} vs {ww}", w[tt * 6 + j]);
            }
        }
    }
}

// ---- HC: post (y = ao) + mix (rms, 24 dots, sigmoid, Sinkhorn 20) + lagged pre-mix ----
#[test]
fn hc_matches_cpu() {
    let mut r = Rng(6);
    for t in 1..=2usize {
        let h = r.vec(t * 4 * D, 1.0);
        let y = r.vec(t * D, 1.0);
        let mut pmix = vec![0f32; t * 24];
        for tt in 0..t {
            for k in 0..4 {
                pmix[tt * 24 + k] = 0.2 + 0.3 * r.f().abs();
                pmix[tt * 24 + 4 + k] = 1.0 + 0.5 * r.f();
            }
            for i in 0..16 {
                pmix[tt * 24 + 8 + i] = 0.25 + 0.1 * r.f();
            }
        }
        let fn_ = r.vec(24 * 4 * D, 0.02);
        let scale = [0.7f32, 0.9, 1.1];
        let mut base = [0f32; 24];
        for b in base.iter_mut() {
            *b = 0.3 * r.f();
        }
        let o = test_api::hc(t, &h, &y, &pmix, &fn_, &scale, &base).unwrap();
        for tt in 0..t {
            let pm = &pmix[tt * 24..tt * 24 + 24];
            // post
            let mut hn = vec![0f64; 4 * D];
            for e in 0..D {
                for k in 0..4 {
                    let mut v = pm[4 + k] as f64 * y[tt * D + e] as f64;
                    for j in 0..4 {
                        v += pm[8 + 4 * j + k] as f64 * h[tt * 4 * D + j * D + e] as f64;
                    }
                    hn[k * D + e] = v;
                }
            }
            for i in 0..4 * D {
                assert!(close(o.h[tt * 4 * D + i], hn[i], 1e-5, 1e-5), "hc post t {tt} i {i}");
            }
            // lagged pre-mix (pre of the previous mix)
            let mut sx = 0f64;
            for e in 0..D {
                let xv: f64 = (0..4).map(|k| pm[k] as f64 * hn[k * D + e]).sum();
                sx += xv * xv;
                assert!(close(o.xm[tt * D + e], xv, 1e-5, 1e-5), "hc xm t {tt} e {e}");
            }
            let rx = 1.0 / (sx / D as f64 + EPS).sqrt();
            assert!(close(o.rx[tt], rx, 0.0, 1e-5), "hc rx t {tt}: {} vs {rx}", o.rx[tt]);
            // mix
            let ss: f64 = hn.iter().map(|v| v * v).sum();
            let rr = 1.0 / (ss / (4 * D) as f64 + EPS).sqrt();
            let dot = |m: usize| -> f64 { (0..4 * D).map(|i| fn_[m * 4 * D + i] as f64 * hn[i]).sum::<f64>() * rr };
            let mut want = [0f64; 24];
            for k in 0..4 {
                want[k] = 1.0 / (1.0 + (-(dot(k) * scale[0] as f64 + base[k] as f64)).exp()) + HC_EPS;
                want[4 + k] = 2.0 / (1.0 + (-(dot(4 + k) * scale[1] as f64 + base[4 + k] as f64)).exp());
            }
            let mut c = [[0f64; 4]; 4];
            for j in 0..4 {
                let row: Vec<f64> = (0..4).map(|k| dot(8 + 4 * j + k) * scale[2] as f64 + base[8 + 4 * j + k] as f64).collect();
                let mx = row.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = row.iter().map(|v| (v - mx).exp()).collect();
                let s: f64 = ex.iter().sum();
                for k in 0..4 {
                    c[j][k] = ex[k] / s + HC_EPS;
                }
            }
            let colnorm = |c: &mut [[f64; 4]; 4]| {
                for k in 0..4 {
                    let s: f64 = (0..4).map(|j| c[j][k]).sum();
                    for j in 0..4 {
                        c[j][k] /= s + HC_EPS;
                    }
                }
            };
            colnorm(&mut c);
            for _ in 1..20 {
                for j in 0..4 {
                    let s: f64 = c[j].iter().sum();
                    for k in 0..4 {
                        c[j][k] /= s + HC_EPS;
                    }
                }
                colnorm(&mut c);
            }
            for j in 0..4 {
                for k in 0..4 {
                    want[8 + 4 * j + k] = c[j][k];
                }
            }
            for m in 0..24 {
                assert!(close(o.mix[tt * 24 + m], want[m], 2e-5, 1e-4), "hc mix t {tt} m {m}: {} vs {}", o.mix[tt * 24 + m], want[m]);
            }
        }
    }
}

// ---- stage pins: formats, launches, bytes, determinism ----
#[test]
fn expert_format_table() {
    // the 1214 40-block set
    assert_eq!(expert_formats(0), (WFmt::IQ1M, WFmt::IQ1M));
    assert_eq!(expert_formats(7), (WFmt::IQ1M, WFmt::IQ2XXS));
    assert_eq!(expert_formats(10), (WFmt::IQ2XXS, WFmt::IQ2XXS));
    assert_eq!(expert_formats(17), (WFmt::IQ2XS, WFmt::IQ1M));
    assert_eq!(expert_formats(23), (WFmt::IQ2XXS, WFmt::IQ2XS));
    assert_eq!(expert_formats(39), (WFmt::IQ2XS, WFmt::IQ2XS));
    let n_xxs = (0..40).filter(|&l| expert_formats(l).0 == WFmt::IQ2XXS).count();
    let n_xs = (0..40).filter(|&l| expert_formats(l).0 == WFmt::IQ2XS).count();
    assert_eq!((n_xxs, n_xs), (17, 7));
}

#[test]
fn stage_bytes_and_launches_one_layer() {
    // layer 3: not a KV / index source, no Engram, ratio 2, IQ1_M experts, T = 1
    let st = ChainStage::new(1, 3, 1, 1500, true, None, 11).unwrap();
    let i = st.info().unwrap();
    let q8 = |rows: usize, k: usize| rows * (k / 32) * 34;
    let q5 = |rows: usize, k: usize| rows * (k / 256) * 176;
    let iq1m = |rows: usize, k: usize| rows * (k / 256) * 56;
    let want = q8(1280, D) + q8(512, D)          // q_a, kv (in the x-projection kernel)
        + q5(32768, 1280)                          // q_b: 28,835,840 B
        + 8 * q5(1024, 4096)                       // wo_a, 8 groups
        + q5(D, 8192)                              // wo_b
        + 2 * q5(2304, D)                          // shared gate, up
        + 12 * iq1m(2304, D)                       // 6 experts gate, up
        + 6 * iq1m(D, 2304)                        // 6 experts down
        + q5(D, 2304); // shared down
    assert_eq!(q5(32768, 1280), 28_835_840);
    assert_eq!(i.bytes_products, want as f64, "products bytes");
    // 14 launches in the layer + the closing FFN-post HC kernel; 7 weight products (gemv.cu)
    assert_eq!(i.launches_layer[0], 15);
    assert_eq!(i.launches_total, 15);
    assert_eq!(i.launches_products, 7);
    assert_eq!(i.topk_overflow, 0);
}

#[test]
fn stage_launch_counts_twenty_layers() {
    let st = ChainStage::new(20, 0, 1, 1500, true, None, 11).unwrap();
    let i = st.info().unwrap();
    let want = [14, 17, 17, 14, 14, 14, 14, 14, 17, 14, 14, 14, 14, 14, 20, 14, 14, 14, 14, 15];
    assert_eq!(&i.launches_layer[..20], &want[..]);
    assert_eq!(i.launches_total, 296);
    assert_eq!(i.n_comp[..3], [751, 751, 751]);
}

#[test]
fn stage_is_deterministic_graph_and_stream() {
    for &(t, kv) in &[(1usize, 1500usize), (2, 1500), (1, 100_000)] {
        let st = ChainStage::new(3, 0, t, kv, true, None, 21).unwrap();
        let (h1, mut p1) = st.run_once(ChainMode::Graph).unwrap();
        let (h2, p2) = st.run_once(ChainMode::Graph).unwrap();
        let (h3, p3) = st.run_once(ChainMode::Stream).unwrap();
        assert_eq!(h1.len(), t * 4 * D);
        assert!(h1.iter().all(|v| v.is_finite()), "h not finite (t {t}, kv {kv})");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&h1), bits(&h2), "graph run twice (t {t}, kv {kv})");
        assert_eq!(bits(&h1), bits(&h3), "graph vs stream (t {t}, kv {kv})");
        assert_eq!(p1, p2);
        assert_eq!(p1, p3);
        // layer 2 is the only index source in layers 0..2: 512 picks per row, increasing, inside the compressed rows
        assert!(p1[t * 512..].iter().all(|&x| x == -1));
        p1.truncate(t * 512);
        let ncomp = (kv + 2) / 2;
        for row in p1.chunks(512) {
            assert!(row.windows(2).all(|w| w[0] < w[1]), "picks not increasing");
            assert!(row.iter().all(|&x| x >= 0 && (x as usize) < ncomp + 2), "pick out of range");
        }
    }
}

/// Reviewer diagnostic (run with --ignored --nocapture): how often does a repeated graph run of a small stage differ,
/// where in the hidden state, for 1..3 layers.
#[test]
#[ignore]
fn race_probe() {
    for &(t, kv) in &[(1usize, 1500usize), (2, 1500), (1, 100_000)] {
        for nl in [1usize, 3, 8, 20] {
            let st = ChainStage::new(nl, 0, t, kv, true, None, 21).unwrap();
            let (h0, p0) = st.run_once(ChainMode::Graph).unwrap();
            let mut bad = 0;
            let mut first_diff: Vec<usize> = vec![];
            let mut pbad = 0;
            for _ in 0..60 {
                let (h, p) = st.run_once(ChainMode::Graph).unwrap();
                let d: Vec<usize> = (0..h.len()).filter(|&i| h[i].to_bits() != h0[i].to_bits()).collect();
                if !d.is_empty() {
                    bad += 1;
                    if first_diff.is_empty() {
                        first_diff = d;
                    }
                }
                if p != p0 {
                    pbad += 1;
                }
            }
            let fd = &first_diff;
            println!(
                "t {t} kv {kv} layers {nl}: {bad}/60 runs differ (picks differ {pbad}); first differing run: {} values, rows/streams {:?}, first idx {:?}",
                fd.len(),
                fd.iter().map(|i| (i / (4 * D), (i % (4 * D)) / D)).collect::<std::collections::BTreeSet<_>>(),
                fd.iter().take(4).collect::<Vec<_>>()
            );
        }
    }
}
