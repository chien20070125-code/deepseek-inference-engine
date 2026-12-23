//! The head in 2 bits (kernels/short.h) against the exact one, on the real output matrix. Run with:
//! cargo test --release -p ds-cuda --test short -- --ignored --nocapture --test-threads 1

use ds_cuda::layer::whole::Head;
use ds_cuda::short::{ShortHead, Top, TopHead, LIST};
use ds_gguf::GgufSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const D: usize = 5120;

fn shards() -> Vec<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("DSRS_GGUF").unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder")));
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().contains("-of-")).collect();
    v.sort();
    v
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * (1.0 - self.next()).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()) as f32
    }
}

/// Rows that lean to some tokens, a little or much, so that there are many likely ones or a clear best one; `w`: rows of the matrix.
fn rows(w: &[Vec<f32>], n: usize) -> Vec<f32> {
    let mut r = Rng(11);
    let mut v = Vec::with_capacity(n * D);
    for i in 0..n {
        let mut x: Vec<f32> = (0..D).map(|_| r.normal()).collect();
        for k in 0..1 + i % 3 {
            let (t, a) = (&w[(i * 7 + k) % w.len()], (0.08 + 0.01 * (i % 13) as f32) / (1 + k) as f32);
            let s = (t.iter().map(|v| v * v).sum::<f32>() / D as f32).sqrt();
            x.iter_mut().zip(t).for_each(|(x, t)| *x += a * t / s);
        }
        v.extend(x);
    }
    v
}

#[test]
#[ignore = "needs the model (DSRS_GGUF) and a GPU; run with -- --ignored"]
fn the_best_tokens_are_exact() {
    let set = GgufSet::open_paths(&shards()).unwrap();
    let t = set.require_tensor("output.weight").unwrap();
    let (bytes, vocab, ty) = (set.read_tensor(t).unwrap(), t.n_rows() as usize, t.ty.id());
    let norm = vec![0.33; D]; // so that the logits are spread as in the model, by 4
    let mut head = Head::new(&bytes, ty, vocab, &norm, 1e-6).unwrap();
    let near = 13.0;
    let t0 = Instant::now();
    let mut short = TopHead::new(Arc::new(ShortHead::new(head.matrix(), vocab).unwrap()), &norm, 1e-6, near).unwrap();
    println!("the matrix in 2 bits: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let row = bytes.len() / vocab;
    let w: Vec<Vec<f32>> = (0..40).map(|i| ds_quant::decode_to_vec(ds_quant::QuantFormat::from_ggml_type(ty).unwrap(), &bytes[(i * 3001 + 17) * row..][..row]).unwrap()).collect();
    let n = 120;
    let v = rows(&w, n);
    let mut want: Vec<Vec<f32>> = Vec::new();
    v.chunks(4 * D).for_each(|c| want.extend(head.run(c).unwrap().chunks(vocab).map(|l| l.to_vec())));

    let mut first: Vec<Option<Top>> = Vec::new();
    let mut rests = Vec::new();
    let (mut worst, mut listed, mut full) = (0f32, 0usize, 0);
    for t in [1usize, 2, 3, 4, 5, 6, 7, 8, 1] {
        for p in (0..n).step_by(t) {
            let t = t.min(n - p);
            let got = short.top(&v[p * D..(p + t) * D]).unwrap();
            for (k, g) in got.into_iter().enumerate() {
                let i = p + k;
                if first.len() <= i {
                    let l = &want[i];
                    let top = l.iter().copied().fold(f32::MIN, f32::max);
                    let mean = l.iter().sum::<f32>() / vocab as f32;
                    let spread = (l.iter().map(|x| ((x - mean) as f64).powi(2)).sum::<f64>() / vocab as f64).sqrt();
                    if let Some(g) = &g {
                        for &(id, y) in &g.best {
                            worst = worst.max((y - l[id as usize]).abs() / top.abs().max(1.0));
                        }
                        listed += g.best.len();
                        assert_eq!(l[g.best[0].0 as usize], top, "row {i}: the best token");
                        assert!(g.best.windows(2).all(|w| w[0].1 >= w[1].1), "row {i}: in order");
                        // the approximate logits are off by a quarter of the spread: nothing far above the limit may be missing
                        let ids: std::collections::HashSet<u32> = g.best.iter().map(|b| b.0).collect();
                        let gone = (0..vocab).filter(|&j| !ids.contains(&(j as u32))).map(|j| l[j]).fold(f32::MIN, f32::max);
                        assert!(top - gone > near - 2.0 * spread as f32, "row {i}: a token {:.1} below the best is missing (spread {spread:.2})", top - gone);
                        let rest: f64 = (0..vocab).filter(|&j| !ids.contains(&(j as u32))).map(|j| ((l[j] - g.best[0].1) as f64).exp()).sum();
                        assert!(rest < 1e-3 && g.rest < 1e-3 || g.rest > 0.3 * rest && g.rest < 3.0 * rest, "row {i}: the rest weighs {:.2e}, not {rest:.2e}", g.rest);
                        rests.push((g.rest, rest));
                    } else {
                        full += 1;
                        assert!(l.iter().filter(|&&x| x > top - near - spread as f32).count() > LIST / 2, "row {i}: a full list");
                    }
                    let y = short.all(k).unwrap();
                    worst = l.iter().zip(&y).fold(worst, |m, (a, b)| m.max((a - b).abs() / top.abs().max(1.0)));
                    let same = |g: &Top| g.best.iter().all(|&(id, v)| y[id as usize].to_bits() == v.to_bits());
                    assert!(g.as_ref().is_none_or(same), "row {i}: the likely tokens have other logits than all");
                    first.push(g);
                } else {
                    assert!(first[i] == g, "row {i} in a call of {t} rows: another result");
                }
            }
        }
    }
    rests.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("the heaviest rests (found, exact): {}", rests.iter().take(6).map(|r| format!("{:.1e} {:.1e}", r.0, r.1)).collect::<Vec<_>>().join(", "));
    println!("{n} rows: {:.0} likely tokens a row, exact logits at most {worst:.1e} off; {full} rows with more of them than there is room for", listed as f64 / n as f64);
    assert!(worst < 1e-5 && full > 0 && full < n / 4);
    for t in 1..=8 {
        let x = &v[..t * D];
        let time = |f: &mut dyn FnMut()| {
            let mut v: Vec<f64> = (0..60).map(|_| { let t0 = Instant::now(); f(); t0.elapsed().as_secs_f64() * 1e6 }).collect();
            v.sort_by(f64::total_cmp);
            v[30]
        };
        let (a, b) = (time(&mut || assert!(head.run(x).is_ok())), time(&mut || assert!(short.top(x).is_ok())));
        let c = time(&mut || assert!(short.all(t - 1).is_ok()));
        println!("{t} rows: all exact {a:.0} us, short {b:.0} us; then all logits of a row {c:.0} us");
    }
}
