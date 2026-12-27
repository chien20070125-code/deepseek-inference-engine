//! The output head for many rows (kernels/likely.cu) against sums in f64. Needs a GPU, no model: cargo test --release -p ds-cuda --test likely -- --test-threads 1

use ds_cuda::likely::{LikelyHead, TOP};
use ds_cuda::{DevBuf, DqFmt};
use ds_quant::fp::f16_to_f32;

const D: usize = 5120;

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

/// Nearest fp16, ties to even, of a value that is not too large.
fn f32_to_f16(v: f32) -> u16 {
    let (sign, a) = ((v.to_bits() >> 16) as u16 & 0x8000, v.abs() as f64);
    let e = if a < 6.103515625e-5 { -14 } else { a.log2().floor() as i32 };
    let m = (a * 2f64.powi(10 - e)).round_ties_even() as u16; // with the leading one, which the next line adds to the exponent
    sign | (((e + 14) as u16) << 10) + m
}

#[test]
fn the_likeliest_tokens_and_the_sum_over_all() {
    const VOCAB: usize = 3001;
    let mut r = Rng(5);
    let eps = 1e-6f32;
    // logits spread by 4 as in the model; rows 7 and 2,000 of the matrix are the same
    let mut w: Vec<u16> = (0..VOCAB * D).map(|_| f32_to_f16(0.056 * r.normal())).collect();
    w.copy_within(7 * D..8 * D, 2000 * D);
    let norm: Vec<f32> = (0..D).map(|_| 0.7 + 0.6 * r.next() as f32).collect();
    // one product and a part of a second one; row 3 has values that need the scale, row 5 leans to the two equal tokens, and row 1 is all one token: the 64th is far below the first
    let n = 530;
    let mut v: Vec<u16> = (0..n * D).map(|_| f32_to_f16(2.0 * r.normal())).collect();
    let mut scale = vec![1f32; n];
    scale[3] = 4.0;
    v[3 * D + 17] = f32_to_f16(57_000.0);
    (0..D).for_each(|i| v[5 * D + i] = f32_to_f16(f16_to_f32(v[5 * D + i]) + 20.0 * f16_to_f32(w[7 * D + i])));
    (0..D).for_each(|i| v[D + i] = f32_to_f16(f16_to_f32(v[D + i]) + 100.0 * f16_to_f32(w[40 * D + i])));
    let mut h = LikelyHead::new(&DevBuf::from_slice(&w).unwrap(), DqFmt::F16, VOCAB, &norm, eps).unwrap();
    let got = h.run(&v, &scale).unwrap();
    assert_eq!((got.id.len(), got.logit.len(), got.all.len()), (n * TOP, n * TOP, n));
    for t in [0, 1, 3, 5, 511, 512, 529] {
        let x: Vec<f64> = v[t * D..(t + 1) * D].iter().map(|&a| f16_to_f32(a) as f64 * scale[t] as f64).collect();
        let k = 1.0 / (x.iter().map(|a| a * a).sum::<f64>() / D as f64 + eps as f64).sqrt();
        let x: Vec<f64> = x.iter().zip(&norm).map(|(a, b)| f16_to_f32(f32_to_f16((a * k) as f32 * b)) as f64).collect();
        let l: Vec<f64> = w.chunks(D).map(|w| w.iter().zip(&x).map(|(a, b)| f16_to_f32(*a) as f64 * b).sum()).collect();
        let mut best: Vec<usize> = (0..VOCAB).collect();
        best.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
        let (id, logit) = (&got.id[t * TOP..][..TOP], &got.logit[t * TOP..][..TOP]);
        // the products add up in fp32
        let room = 2e-4 + 5e-6 * l[best[0]].abs();
        let mut worst = 0f64;
        assert!(logit.windows(2).all(|a| a[0] >= a[1]), "row {t}: not in order");
        for (i, (&id, &x)) in id.iter().zip(logit).enumerate() {
            worst = worst.max((x as f64 - l[id as usize]).abs());
            assert!((l[id as usize] - l[best[i]]).abs() < 2.0 * room, "row {t}, place {i}: token {id} with {x}, not {} with {}", best[i], l[best[i]]);
        }
        let mut each = id.to_vec();
        each.sort_unstable();
        each.dedup();
        assert_eq!(each.len(), TOP, "row {t}: a token twice");
        let top = l[best[0]];
        let far = (got.all[t] as f64 - top - l.iter().map(|x| (x - top).exp()).sum::<f64>().ln()).abs();
        println!("row {t}: the best logit is {top:.2}, the 64th {:.2}; logits off by {worst:.1e} at most, the logarithm of the sum by {far:.1e}", l[best[TOP - 1]]);
        assert!(worst < room && far < room);
        if t == 5 {
            assert_eq!(id[..2], [7, 2000], "of equal ones the lower id comes first");
        }
    }
    // logits that are all the same have no 64 best
    let zero = LikelyHead::new(&DevBuf::from_slice(&vec![0u16; VOCAB * D]).unwrap(), DqFmt::F16, VOCAB, &norm, eps).unwrap().run(&v[..D], &[1.0]);
    assert!(zero.is_err());
}
