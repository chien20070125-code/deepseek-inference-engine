//! The small numeric operations of the forward pass, each a plain function with unit tests.
//!
//! Formulas follow the model's definition; where they cite the Strata engine (MIT, see `NOTICE.md`) the source
//! line is given next to the function.

/// Review harness (feature `mutants`): the number of the deliberate bug switched on by the environment variable
/// `DSREF_MUTANT`, 0 = none. Without the feature this is the constant 0 and every `mutant() == n` branch is removed.
#[inline]
pub fn mutant() -> u32 {
    #[cfg(feature = "mutants")]
    {
        static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *M.get_or_init(|| std::env::var("DSREF_MUTANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
    }
    #[cfg(not(feature = "mutants"))]
    {
        0
    }
}

/// `v * rsqrt(mean(v^2) + eps) * w` (`ref.py:82-85`). Sum of squares in f64.
pub fn rms(v: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    rms_into(v, w, eps, &mut out);
    out
}

/// [`rms`] into a given slice.
pub fn rms_into(v: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(v.len(), w.len());
    let ss: f64 = v.iter().map(|&x| x as f64 * x as f64).sum();
    let eps = match mutant() { 5 => 1e-6f32, 6 => 1e-1f32, _ => eps };
    let r = 1.0 / ((ss / v.len() as f64) + eps as f64).sqrt();
    for ((o, &x), &g) in out.iter_mut().zip(v).zip(w) {
        *o = ((x as f64 * r) as f32) * g;
    }
}

/// `rsqrt(mean(v^2) + eps)` in f64.
pub fn rstd(v: &[f32], eps: f32) -> f64 {
    let ss: f64 = v.iter().map(|&x| x as f64 * x as f64).sum();
    1.0 / ((ss / v.len() as f64) + eps as f64).sqrt()
}

/// Round an f32 to bfloat16 (nearest, ties to even) and back (`impl_load.inc:1973-1975`).
pub fn bf16_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let mut u = x.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    f32::from_bits(u & 0xffff_0000)
}

/// Round half to even on f64.
fn round_half_even(x: f64) -> f64 {
    let r = x.round(); // half away from zero
    if (x - x.trunc()).abs() == 0.5 {
        // tie: pick the even neighbour
        let f = x.floor();
        if (f as i64) % 2 == 0 {
            f
        } else {
            f + 1.0
        }
    } else {
        r
    }
}

/// Round to the nearest float8 E4M3FN value (bias 7, 3 mantissa bits, subnormal step 2^-9, max 448), ties to even.
/// Values above 448 in magnitude saturate to 448 (inputs are clamped to +-448 before every use here).
pub fn e4m3_round(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let a = (x as f64).abs();
    if a == 0.0 {
        return 0.0f32.copysign(x);
    }
    let step = if a < 2f64.powi(-6) {
        2f64.powi(-9)
    } else {
        let e = a.log2().floor() as i32;
        // guard the floor against log2 rounding at exact powers of two
        let e = if 2f64.powi(e) > a { e - 1 } else if 2f64.powi(e + 1) <= a { e + 1 } else { e };
        2f64.powi(e - 3)
    };
    let q = (round_half_even(a / step) * step).min(448.0);
    (q as f32).copysign(x)
}

/// The smallest power of two `>= v` (v > 0), i.e. `2^ceil(log2 v)` computed exactly.
pub fn pow2_ceil(v: f32) -> f32 {
    debug_assert!(v > 0.0 && v.is_finite());
    let (m, e) = frexp(v as f64); // v = m * 2^e, m in [0.5, 1)
    if m == 0.5 {
        (2f64.powi(e - 1)) as f32
    } else {
        (2f64.powi(e)) as f32
    }
}

fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let mut e = x.abs().log2().floor() as i32 + 1;
    let mut m = x / 2f64.powi(e);
    while m.abs() >= 1.0 {
        m /= 2.0;
        e += 1;
    }
    while m.abs() < 0.5 {
        m *= 2.0;
        e -= 1;
    }
    (m, e)
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Round a value already in [-6, 6] to the E2M1 grid, nearest, ties to the even mantissa (`ref.py:51-64`).
pub fn e2m1_round(v: f32) -> f32 {
    let a = v.abs();
    let mut best = 0usize;
    let mut bd = f32::INFINITY;
    for (i, &g) in E2M1.iter().enumerate() {
        let d = (a - g).abs();
        if d < bd {
            bd = d;
            best = i;
        }
    }
    let lo = best;
    let hi = (best + 1).min(7);
    let tie = hi != lo && (a - E2M1[lo]).abs() == (a - E2M1[hi]).abs();
    let idx = if tie && (lo & 1) == 1 { hi } else { lo };
    E2M1[idx].copysign(v)
}

/// "quant 1": FP8 activation rounding per 32 values, scale `2^ceil(log2(max(amax,1e-4)/448))`, E4M3 values
/// (`ref.py:38-45`, `ds4_kernels.cu:187-189`). In place.
pub fn fp8_round(x: &mut [f32]) {
    for blk in x.chunks_mut(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let s = pow2_ceil(amax / 448.0);
        for v in blk.iter_mut() {
            *v = e4m3_round((*v / s).clamp(-448.0, 448.0)) * s;
        }
    }
}

/// "quant 2": FP4 per 16 values with an E4M3 scale `e4m3(max(amax, 6*2^-9)/6)` (`ref.py:67-79`, compressed KV rows).
pub fn fp4_round_e4m3(x: &mut [f32]) {
    for blk in x.chunks_mut(16) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(6.0 * 2f32.powi(-9));
        let s = e4m3_round(amax / 6.0);
        for v in blk.iter_mut() {
            *v = e2m1_round((*v / s).clamp(-6.0, 6.0)) * s;
        }
    }
}

/// "quant 3" (fp4p): FP4 per 32 values with a power-of-two scale `2^ceil(log2(max(amax, 6*2^-126)/6))` (index keys
/// and index queries).
pub fn fp4_round_pow2(x: &mut [f32]) {
    for blk in x.chunks_mut(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(6.0 * 2f32.powi(-126));
        let s = pow2_ceil(amax / 6.0);
        for v in blk.iter_mut() {
            *v = e2m1_round((*v / s).clamp(-6.0, 6.0)) * s;
        }
    }
}

/// Rotary frequency table (`ds4_model.cu:555-576`, f32 as the engine): `dim` rotary dims -> `dim/2` frequencies,
/// with YaRN when `original > 0`.
pub fn rope_freqs(dim: usize, original: u64, base: f64, factor: f64, beta_fast: f64, beta_slow: f64) -> Vec<f32> {
    let mut f: Vec<f32> = (0..dim / 2)
        .map(|i| {
            let e = (2 * i) as f32 / dim as f32;
            1.0f32 / (base as f32).powf(e)
        })
        .collect();
    if original > 0 {
        let corr = |rot: f64| dim as f64 * (original as f64 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min(dim as f64 - 1.0);
        let den = (high - low).max(1e-3) as f32;
        for (i, fi) in f.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *fi = *fi / factor as f32 * (1.0 - smooth) + *fi * smooth;
        }
    }
    f
}

/// Rotate the LAST `2*freqs.len()` values of `x` at position `pos`, adjacent pairs `(x[2i], x[2i+1])`
/// (`ds4_kernels.cu:160-177`, `ref.py:100-109`). `inverse` rotates by `-angle`.
pub fn rope_tail(x: &mut [f32], freqs: &[f32], pos: usize, inverse: bool) {
    let rd = freqs.len() * 2;
    let r0 = x.len() - rd;
    for (i, &f) in freqs.iter().enumerate() {
        let ang = (pos as f32) * f;
        let (s, c) = (ang as f64).sin_cos();
        let s = if inverse != (mutant() == 1) { -s } else { s };
        let (ia, ib) = if mutant() == 2 { (r0 + i, r0 + i + rd / 2) } else { (r0 + 2 * i, r0 + 2 * i + 1) };
        let a = x[ia] as f64;
        let b = x[ib] as f64;
        x[ia] = (a * c - b * s) as f32;
        x[ib] = (a * s + b * c) as f32;
    }
}

/// Output of [`hc_split`]: `pre[4]`, `post[4]`, `comb[j][k]` (source j, destination k).
#[derive(Clone, Debug, PartialEq)]
pub struct HcMix {
    /// Weights that mix the streams into the block input.
    pub pre: Vec<f32>,
    /// Weight of the block output in each stream.
    pub post: Vec<f32>,
    /// `comb[j * hc + k]`: weight of old stream j in new stream k.
    pub comb: Vec<f32>,
}

/// Turn the 24 mixes into pre / post / comb (`ds4_kernels.cu:280-349`, `ref.py:147-161`).
pub fn hc_split(mix: &[f32], scale: &[f32], base: &[f32], hc: usize, iters: usize, eps: f32) -> HcMix {
    let sig = |z: f32| 1.0 / (1.0 + (-z).exp());
    let pre: Vec<f32> = (0..hc).map(|s| sig(mix[s] * scale[0] + base[s]) + eps).collect();
    let post: Vec<f32> = (0..hc).map(|s| 2.0 * sig(mix[hc + s] * scale[1] + base[hc + s])).collect();
    let mut c = vec![0.0f32; hc * hc];
    for j in 0..hc {
        let row: Vec<f32> = (0..hc).map(|k| mix[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k]).collect();
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
        let s: f32 = e.iter().sum();
        for k in 0..hc {
            c[j * hc + k] = e[k] / s + eps;
        }
    }
    let col_norm = |c: &mut Vec<f32>| {
        for k in 0..hc {
            let s: f32 = (0..hc).map(|j| c[j * hc + k]).sum();
            for j in 0..hc {
                c[j * hc + k] /= s + eps;
            }
        }
    };
    let row_norm = |c: &mut Vec<f32>| {
        for j in 0..hc {
            let s: f32 = (0..hc).map(|k| c[j * hc + k]).sum();
            for k in 0..hc {
                c[j * hc + k] /= s + eps;
            }
        }
    };
    col_norm(&mut c);
    for _ in 1..iters {
        row_norm(&mut c);
        col_norm(&mut c);
    }
    HcMix { pre, post, comb: c }
}

/// `sum_s w[s] * h[s]` over the streams (`h` is `hc` rows of `d`).
pub fn hc_pre(h: &[f32], w: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    for e in 0..d {
        let mut acc = 0.0f64;
        for (s, &ws) in w.iter().enumerate() {
            acc += ws as f64 * h[s * d + e] as f64;
        }
        out[e] = acc as f32;
    }
    out
}

/// `out[k] = post[k] * y + sum_j comb[j][k] * res[j]` (`ds4_kernels.cu:453-463`).
pub fn hc_post(y: &[f32], res: &[f32], mix: &HcMix, d: usize) -> Vec<f32> {
    let hc = mix.post.len();
    let mut out = vec![0.0f32; hc * d];
    for k in 0..hc {
        for e in 0..d {
            let mut acc = mix.post[k] as f64 * y[e] as f64;
            for j in 0..hc {
                acc += mix.comb[if mutant() == 17 { k * hc + j } else { j * hc + k }] as f64 * res[j * d + e] as f64;
            }
            out[k * d + e] = acc as f32;
        }
    }
    out
}

/// Router score `sqrt(softplus(l))`, softplus = l above 20 (`ds4_route_core.cuh:28-31`).
pub fn route_score(l: f32) -> f32 {
    let sp = if l > 20.0 { l } else { (l.exp()).ln_1p() };
    sp.sqrt()
}

/// Top-`k` of `score + bias`, larger first, lower index on a tie; a non-finite value is never preferred over a finite
/// one (`ds4_kernels.cu:552-607`: a non-finite input picks the lowest unpicked index).
pub fn route_pick(score: &[f32], bias: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    let key = |i: usize| {
        let v = score[i] + bias[i];
        if v.is_finite() {
            v
        } else {
            f32::NEG_INFINITY
        }
    };
    idx.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// `w_r = s[pick_r] / (sum s[picks] + 1e-20) * scale` (`ds4_route_core.cuh:34-39`).
pub fn route_weights(score: &[f32], pick: &[usize], scale: f32) -> Vec<f32> {
    let sum: f32 = pick.iter().map(|&p| score[p]).sum();
    pick.iter().map(|&p| score[p] / (sum + 1e-20) * if mutant() == 13 { 1.0 } else { scale }).collect()
}

/// `silu(min(g, lim)) * clamp(u, -lim, lim)` (`ds4_kernels.cu:611-621`).
pub fn swiglu(g: f32, u: f32, lim: f32) -> f32 {
    let lim = if mutant() == 23 { f32::INFINITY } else { lim };
    let g = g.min(lim);
    let u = u.clamp(-lim, lim);
    g / (1.0 + (-g).exp()) * u
}

/// Attention of one head over `rows` (each `d` values) with a sink (`ref.py:197-213`, `ds4_kernels.cu:895-1025`):
/// `o = sum softmax(q.row * scale) * row`, denominator `sum exp(s - m) + exp(sink - m)`, `m = max(max s, sink)`.
/// Returns the output and the attention weights (for diagnostics).
pub fn attend(q: &[f32], rows: &[&[f32]], sink: f32, scale: f32) -> (Vec<f32>, Vec<f32>) {
    let d = q.len();
    let s: Vec<f64> = rows
        .iter()
        .map(|r| {
            let mut acc = 0.0f64;
            for i in 0..d {
                acc += q[i] as f64 * r[i] as f64;
            }
            acc * scale as f64
        })
        .collect();
    let m = s.iter().cloned().fold(sink as f64, f64::max).max(-1e30);
    let p: Vec<f64> = s.iter().map(|&v| (v - m).exp()).collect();
    let den: f64 = p.iter().sum::<f64>() + (sink as f64 - m).exp();
    let mut o = vec![0.0f64; d];
    for (pi, r) in p.iter().zip(rows) {
        for i in 0..d {
            o[i] += pi * r[i] as f64;
        }
    }
    (o.iter().map(|&v| (v / den) as f32).collect(), p.iter().map(|&v| (v / den) as f32).collect())
}

/// Indices of the `k` largest scores (ties: lower index first), returned in increasing order (`ds4_kernels.cu:771-870`).
/// `-inf` scores are never returned.
pub fn topk_sorted(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).filter(|&i| score[i] > f32::NEG_INFINITY).collect();
    idx.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

/// Candidate blocks (`ref.py:215-225`): block maximum over `block` rows, the block of the last row gets +inf, the top
/// `topk_blocks` blocks are kept. Returns a keep flag per row (length `score.len()`).
pub fn candidate_rows(score: &[f32], n: usize, topk_blocks: usize, block: usize) -> Vec<bool> {
    let nb = (score.len() + block - 1) / block;
    let mut bmax = vec![f32::NEG_INFINITY; nb];
    for (i, &s) in score.iter().enumerate() {
        bmax[i / block] = bmax[i / block].max(s);
    }
    if n > 0 {
        bmax[(n - 1) / block] = f32::INFINITY;
    }
    let keep_blocks = {
        let mut idx: Vec<usize> = (0..nb).collect();
        idx.sort_by(|&a, &b| bmax[b].partial_cmp(&bmax[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        idx.truncate(topk_blocks.min(nb));
        let mut kb = vec![false; nb];
        for b in idx {
            if bmax[b] > f32::NEG_INFINITY {
                kb[b] = true;
            }
        }
        kb
    };
    (0..score.len()).map(|i| keep_blocks[i / block]).collect()
}

/// Log-softmax of logits (f64 internally).
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = logits.iter().map(|&v| (v as f64 - m).exp()).sum();
    let ls = s.ln() + m;
    logits.iter().map(|&v| (v as f64 - ls) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_hand() {
        // v = [3, 4]: mean square 12.5, rsqrt = 0.282843
        let y = rms(&[3.0, 4.0], &[1.0, 2.0], 0.0);
        assert!((y[0] - 0.848528).abs() < 1e-5 && (y[1] - 2.262742).abs() < 1e-5, "{y:?}");
    }

    #[test]
    fn bf16_hand() {
        assert_eq!(bf16_round(1.0), 1.0);
        // 1 + 2^-8 is exactly half way between 1 and 1+2^-7: ties to even -> 1
        assert_eq!(bf16_round(1.0 + 2f32.powi(-8)), 1.0);
        assert_eq!(bf16_round(1.0 + 3.0 * 2f32.powi(-8)), 1.0 + 2f32.powi(-6));
    }

    #[test]
    fn e4m3_hand() {
        assert_eq!(e4m3_round(1.0), 1.0);
        assert_eq!(e4m3_round(1.0625), 1.0); // tie between 1 and 1.125 -> even mantissa 1.0
        assert_eq!(e4m3_round(1.1875), 1.25); // tie between 1.125 (odd) and 1.25 -> 1.25
        assert_eq!(e4m3_round(448.0), 448.0);
        assert_eq!(e4m3_round(-300.0), -288.0); // step 32 at 256..512: 288 is nearest
        assert_eq!(e4m3_round(2f32.powi(-10)), 0.0); // half of the smallest subnormal: tie to even (0)
        assert_eq!(e4m3_round(3.0 * 2f32.powi(-10)), 2f32.powi(-8)); // 1.5 steps -> 2 steps
        assert_eq!(e4m3_round(0.017), 0.017578125); // subnormal range, step 2^-9: 8.7 -> 9 steps
    }

    #[test]
    fn pow2_hand() {
        assert_eq!(pow2_ceil(1.0), 1.0);
        assert_eq!(pow2_ceil(1.5), 2.0);
        assert_eq!(pow2_ceil(0.25), 0.25);
        assert_eq!(pow2_ceil(0.3), 0.5);
    }

    #[test]
    fn e2m1_hand() {
        assert_eq!(e2m1_round(0.25), 0.0); // tie 0 / 0.5 -> 0 (lo index 0 even)
        assert_eq!(e2m1_round(0.75), 1.0); // tie 0.5 (idx 1, odd) / 1.0 -> 1.0
        assert_eq!(e2m1_round(2.5), 2.0); // tie 2 (idx 4) / 3 -> 2
        assert_eq!(e2m1_round(3.5), 4.0); // tie 3 (idx 5, odd) / 4 -> 4
        assert_eq!(e2m1_round(5.0), 4.0); // tie 4 (idx 6) / 6 -> 4
        assert_eq!(e2m1_round(-1.3), -1.5);
    }

    #[test]
    fn fp8_block() {
        // amax 1 -> scale 2^ceil(log2(1/448)) = 2^-8; 1/2^-8 = 256 exactly representable
        let mut v = vec![0.0f32; 32];
        v[0] = 1.0;
        v[1] = 0.3;
        fp8_round(&mut v);
        assert_eq!(v[0], 1.0);
        // 0.3 * 256 = 76.8 -> step 8 at 64..128 -> 80 -> 0.3125
        assert_eq!(v[1], 0.3125);
    }

    #[test]
    fn fp4_blocks() {
        // e4m3 scale: amax 6 -> s = 1; 2.6 -> 3 (nearest), -0.2 -> 0
        let mut v = vec![0.0f32; 16];
        v[0] = 6.0;
        v[1] = 2.6;
        v[2] = -0.2;
        fp4_round_e4m3(&mut v);
        assert_eq!(&v[..3], &[6.0, 3.0, -0.0]);
        // pow2 scale: amax 3 -> s = 2^ceil(log2 0.5) = 0.5; 3/0.5 = 6; 1.1/0.5 = 2.2 -> 2 -> 1.0
        let mut w = vec![0.0f32; 32];
        w[0] = 3.0;
        w[1] = 1.1;
        fp4_round_pow2(&mut w);
        assert_eq!(&w[..2], &[3.0, 1.0]);
    }

    #[test]
    fn rope_hand() {
        // plain rope, base 10000, dim 4: f = [1, 0.01]
        let f = rope_freqs(4, 0, 10000.0, 1.0, 32.0, 1.0);
        assert!((f[0] - 1.0).abs() < 1e-7 && (f[1] - 0.01).abs() < 1e-7);
        let mut x = vec![9.0, 1.0, 0.0, 1.0, 0.0];
        rope_tail(&mut x, &f, 1, false);
        // pair (1, 0) rotated by 1 rad
        assert!((x[1] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(x[0], 9.0);
        rope_tail(&mut x, &f, 1, true);
        assert!((x[1] - 1.0).abs() < 1e-6 && x[2].abs() < 1e-6 && (x[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn yarn_ramp() {
        // comp table: low 15, high 25 (ARCH 3.2); below low the frequency is divided by 16, above high unchanged
        let plain = rope_freqs(64, 0, 160000.0, 16.0, 32.0, 1.0);
        let y = rope_freqs(64, 65536, 160000.0, 16.0, 32.0, 1.0);
        assert!((y[0] - plain[0]).abs() < 1e-9); // i = 0 < low: ramp 0 -> unchanged? see below
        // ramp_i = (i - low)/(high - low) clamped; f = f/16*ramp + f*(1-ramp): i <= 15 -> unchanged, i >= 25 -> /16
        assert!((y[15] - plain[15]).abs() < 1e-12);
        assert!((y[25] - plain[25] / 16.0).abs() < 1e-12);
        assert!((y[31] - plain[31] / 16.0).abs() < 1e-12);
        let r = 5.0 / 10.0;
        assert!((y[20] - (plain[20] / 16.0 * r + plain[20] * (1.0 - r))).abs() < 1e-9);
    }

    #[test]
    fn hc_split_doubly_stochastic() {
        let mix: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        let m = hc_split(&mix, &[1.0, 1.0, 1.0], &[0.0; 24], 4, 20, 1e-6);
        for j in 0..4 {
            let r: f32 = (0..4).map(|k| m.comb[j * 4 + k]).sum();
            let c: f32 = (0..4).map(|k| m.comb[k * 4 + j]).sum();
            assert!((r - 1.0).abs() < 1e-3 && (c - 1.0).abs() < 1e-5, "{r} {c}");
        }
        // pre = sigmoid(mix) + eps; post = 2 sigmoid
        assert!((m.pre[0] - (0.5 + 1e-6)).abs() < 1e-7);
        assert!((m.post[0] - 2.0 / (1.0 + (-(4f32 * 0.37).sin()).exp())).abs() < 1e-6);
    }

    #[test]
    fn hc_post_hand() {
        let mix = HcMix { pre: vec![0.0; 2], post: vec![1.0, 2.0], comb: vec![1.0, 0.0, 0.5, 0.5] };
        // d = 1; y = 3; res = [10, 20]: out0 = 3 + 10*1 + 20*0.5 = 23; out1 = 6 + 0 + 10 = 16
        let o = hc_post(&[3.0], &[10.0, 20.0], &mix, 1);
        assert_eq!(o, vec![23.0, 16.0]);
        assert_eq!(hc_pre(&[1.0, 2.0, 3.0, 4.0], &[0.5, 2.0], 2), vec![6.5, 9.0]);
    }

    #[test]
    fn router_hand() {
        assert!((route_score(0.0) - (2f32.ln()).sqrt()).abs() < 1e-6);
        assert_eq!(route_score(25.0), 5.0);
        let s = [1.0, 3.0, 2.0, 3.0, f32::NAN];
        let b = [0.0, 0.0, 1.5, 0.0, 0.0];
        assert_eq!(route_pick(&s, &b, 3), vec![2, 1, 3]); // 3.5, then the 3.0 tie -> lower index first
        let w = route_weights(&s, &[1, 3], 1.5);
        assert!((w[0] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn swiglu_hand() {
        assert!((swiglu(1.0, 2.0, 10.0) - 2.0 / (1.0 + (-1f32).exp())).abs() < 1e-6);
        assert!((swiglu(50.0, -50.0, 10.0) - (10.0 / (1.0 + (-10f32).exp()) * -10.0)).abs() < 1e-4);
    }

    #[test]
    fn attend_hand() {
        // two rows, scores 0 and ln 3 (scale 1): weights 1:3, sink -inf-like -> o = 0.25 r0 + 0.75 r1
        let q = [1.0f32, 0.0];
        let r0 = [0.0f32, 4.0];
        let r1 = [3f32.ln(), 8.0];
        let (o, p) = attend(&q, &[&r0, &r1], -1e9, 1.0);
        assert!((p[0] - 0.25).abs() < 1e-6 && (p[1] - 0.75).abs() < 1e-6);
        assert!((o[1] - 7.0).abs() < 1e-5);
        // with sink 0 the mass splits over 1 + 1 + 3
        let (_, p) = attend(&q, &[&r0, &r1], 0.0, 1.0);
        assert!((p[0] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn topk_hand() {
        let s = [0.5, 2.0, f32::NEG_INFINITY, 2.0, 1.0];
        assert_eq!(topk_sorted(&s, 3), vec![1, 3, 4]);
        assert_eq!(topk_sorted(&s, 10), vec![0, 1, 3, 4]);
    }

    #[test]
    fn candidates_hand() {
        // 6 rows in blocks of 2: maxima [1, 5, 0]; last row block (2) gets +inf; keep 2 blocks -> blocks 1, 2
        let s = [1.0, 0.0, 5.0, 4.0, 0.0, -1.0];
        assert_eq!(candidate_rows(&s, 6, 2, 2), vec![false, false, true, true, true, true]);
    }

    #[test]
    fn log_softmax_hand() {
        let l = log_softmax(&[0.0, 0.0]);
        assert!((l[0] + 2f32.ln()).abs() < 1e-6);
    }
}
