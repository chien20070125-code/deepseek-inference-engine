//! Matrices of Q5_K in fewer bits: Q4_K, or a coarser grid in blocks of Q5_K (which hold it exactly, to see what it does before there are kernels for it).
//!
//! A row w of a matrix is used as w x. What counts is the error of that product, d x with d = w - w', whose mean square is d H d^T for inputs with the second
//! moments H = E[x x^T]. With H = U^T U (U upper triangular) this is the sum over the columns j of (U_jj d_j + sum_{i > j} U_ji d_i)^2. So the columns are
//! rounded from the last one to the first, each towards the value that makes up for the errors behind it ([`Moments`]); without H every column counts the same
//! and none makes up for another.

use crate::fp::f16_to_f32;
use crate::{decode_blocks, QuantFormat};

/// Values of a block, and of a group with a scale and an offset of its own.
const BLOCK: usize = 256;
const GROUP: usize = 32;
/// Rows that are rounded side by side.
const ROWS: usize = 32;

/// The factor U of the second moments of the inputs of a matrix with `k` columns.
pub struct Moments {
    k: usize,
    /// Row by row, k x k; below the diagonal it is not used.
    u: Vec<f32>,
}

impl Moments {
    /// `h`: the k x k second moments, any multiple of them. `damp`: this share of the mean of the diagonal is added to it, which keeps columns that hardly move from
    /// taking all errors.
    pub fn new(mut h: Vec<f32>, k: usize, damp: f32) -> Result<Moments, String> {
        if h.len() != k * k || k % BLOCK != 0 {
            return Err(format!("{} second moments for {k} columns", h.len()));
        }
        let mean = (0..k).map(|i| h[i * k + i] as f64).sum::<f64>() / k as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err("the inputs of a matrix are all zero, or not finite".into());
        }
        for i in 0..k {
            for v in &mut h[i * k + i..(i + 1) * k] {
                *v = (*v as f64 / mean) as f32;
            }
            h[i * k + i] += damp;
        }
        // SAFETY: AVX2 and FMA were looked for
        if !fast() {
            return Err("this needs a CPU with AVX2 and FMA".into());
        }
        unsafe { factor(&mut h, k)? };
        Ok(Moments { k, u: h })
    }

    /// The mean square error of the products if `new` stands for the Q5_K rows `old`, as a share of the products' mean square; from every `step`-th row.
    pub fn error(&self, old: &[u8], new: &[u8], to: QuantFormat, step: usize) -> f64 {
        let k = self.k;
        let (rb, wb) = (k / BLOCK * QuantFormat::Q5K.block_bytes(), k / BLOCK * to.block_bytes());
        let rows: Vec<_> = old.chunks_exact(rb).zip(new.chunks_exact(wb)).step_by(step.max(1)).collect();
        let part = rows.len().div_ceil(threads()).max(1);
        let sums = std::thread::scope(|s| {
            let some = |rows: &[(&[u8], &[u8])]| {
                let (mut w, mut d, mut e) = (vec![0f32; k], vec![0f32; k], [0f64; 2]);
                for (a, b) in rows {
                    decode_blocks(QuantFormat::Q5K, a, &mut w).unwrap();
                    decode_blocks(to, b, &mut d).unwrap();
                    d.iter_mut().zip(&w).for_each(|(d, w)| *d -= w);
                    for j in 0..k {
                        let u = &self.u[j * k + j..(j + 1) * k];
                        for (e, v) in e.iter_mut().zip([&d, &w]) {
                            let mut a = [0f32; 16];
                            for (u, v) in u.chunks(16).zip(v[j..].chunks(16)) {
                                a.iter_mut().zip(u.iter().zip(v)).for_each(|(a, (u, v))| *a += u * v);
                            }
                            *e += (a.iter().sum::<f32>() as f64).powi(2);
                        }
                    }
                }
                e
            };
            let t: Vec<_> = rows.chunks(part).map(|r| s.spawn(move || some(r))).collect();
            t.into_iter().map(|t| t.join().unwrap()).fold([0f64; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
        });
        sums[0] / sums[1].max(f64::MIN_POSITIVE)
    }
}

fn fast() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get())
}

/// H = U^T U in place, in the upper triangle; blocks of rows, the rows behind a block on all threads.
#[target_feature(enable = "avx2,fma")]
unsafe fn factor(h: &mut [f32], k: usize) -> Result<(), String> {
    const NB: usize = 64;
    for b in (0..k).step_by(NB) {
        let e = (b + NB).min(k);
        let (head, rest) = h[b * k..].split_at_mut((e - b) * k);
        for j in b..e {
            let (above, row) = head.split_at_mut((j - b) * k);
            let row = &mut row[..k];
            for p in 0..j - b {
                let a = &above[p * k..][..k];
                let f = a[j];
                axpy(-f, &a[j..], &mut row[j..]);
            }
            let d = row[j];
            if d <= 0.0 || !d.is_finite() {
                return Err(format!("the second moments are not positive at column {j}"));
            }
            let inv = 1.0 / d.sqrt();
            row[j..].iter_mut().for_each(|v| *v *= inv);
        }
        let (head, next) = (&*head, std::sync::atomic::AtomicUsize::new(e));
        let rest = Shared(rest.as_mut_ptr());
        std::thread::scope(|s| {
            for _ in 0..threads().min((k - e).div_ceil(16)) {
                s.spawn(|| loop {
                    let rest = &rest;
                    let i0 = next.fetch_add(16, std::sync::atomic::Ordering::Relaxed);
                    if i0 >= k {
                        return;
                    }
                    for i in i0..(i0 + 16).min(k) {
                        // SAFETY: every row is taken by one thread
                        let row = unsafe { std::slice::from_raw_parts_mut(rest.0.add((i - e) * k), k) };
                        for p in 0..e - b {
                            let a = &head[p * k..][..k];
                            // SAFETY: the caller has seen that the CPU can
                            unsafe { axpy(-a[i], &a[i..], &mut row[i..]) };
                        }
                    }
                });
            }
        });
    }
    Ok(())
}

struct Shared<T>(*mut T);
// SAFETY: the threads write to different rows.
unsafe impl<T> Sync for Shared<T> {}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy(f: f32, x: &[f32], y: &mut [f32]) {
    for (x, y) in x.iter().zip(y) {
        *y = f.mul_add(*x, *y);
    }
}

/// Rows of `k` values of Q5_K with codes of `bits` (1 to 4) bits, in the format `to`: Q4_K (4 bits only) or Q5_K.
pub fn refit(bits: u32, rows: &[u8], k: usize, to: QuantFormat, h: Option<&Moments>) -> Result<Vec<u8>, String> {
    let (rb, wb) = (k / BLOCK * QuantFormat::Q5K.block_bytes(), k / BLOCK * to.block_bytes());
    if k == 0 || k % BLOCK != 0 || rows.len() % rb != 0 || h.is_some_and(|h| h.k != k) || !(1..5).contains(&bits) {
        return Err(format!("{} bytes in rows of {k} values, {bits} bits", rows.len()));
    }
    if to != QuantFormat::Q5K && (to, bits) != (QuantFormat::Q4K, 4) {
        return Err(format!("{bits} bits do not go into {to}"));
    }
    if !fast() {
        return Err("this needs a CPU with AVX2 and FMA".into());
    }
    let mut out = vec![0u8; rows.len() / rb * wb];
    let work: Vec<_> = rows.chunks(ROWS * rb).zip(out.chunks_mut(ROWS * wb)).collect();
    let work = std::sync::Mutex::new(work.into_iter());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| {
                let mut room = Room { w: vec![0.0; k * ROWS], d: vec![0.0; k * ROWS] };
                loop {
                    let Some((i, o)) = work.lock().unwrap().next() else { return };
                    // SAFETY: looked for above
                    unsafe { some_rows(bits, i, o, k, to, h, &mut room) };
                }
            });
        }
    });
    Ok(out)
}

/// Column by column, `ROWS` values each: the weights, and by how much what was chosen is less.
struct Room {
    w: Vec<f32>,
    d: Vec<f32>,
}

type Row = [f32; ROWS];

#[target_feature(enable = "avx2,fma")]
unsafe fn some_rows(bits: u32, rows: &[u8], out: &mut [u8], k: usize, to: QuantFormat, h: Option<&Moments>, room: &mut Room) {
    let (rb, wb, five) = (k / BLOCK * QuantFormat::Q5K.block_bytes(), k / BLOCK * to.block_bytes(), to == QuantFormat::Q5K);
    let n = rows.len() / rb;
    let (top, fine) = (((1 << bits) - 1) as f32, if five { (32 >> bits) as f32 } else { 1.0 });
    let (w, d) = (as_rows(&mut room.w), as_rows(&mut room.d));
    let mut line = vec![0f32; k];
    for (r, row) in rows.chunks_exact(rb).enumerate() {
        decode_blocks(QuantFormat::Q5K, row, &mut line).unwrap();
        line.iter().zip(w.iter_mut()).for_each(|(x, w)| w[r] = *x);
    }
    let mut aim = vec![[0f32; ROWS]; BLOCK];
    for b in (0..k / BLOCK).rev() {
        let (at, end) = (b * BLOCK, (b + 1) * BLOCK);
        // what the columns behind this block ask of it
        let mut weight = [1f32; BLOCK];
        for (j, aim) in aim.iter_mut().enumerate() {
            *aim = [0.0; ROWS];
            if let Some(h) = h {
                let u = &h.u[(at + j) * k..][..k];
                sum(&u[end..], &d[end..], aim);
                weight[j] = u[at + j];
            }
        }
        // scales and offsets, then the codes from the last column to the first
        let (mut s, mut m) = ([[0f32; ROWS]; BLOCK / GROUP], [[0f32; ROWS]; BLOCK / GROUP]);
        for r in 0..n {
            let mut f = [(0f32, 0f32); BLOCK / GROUP];
            for (g, f) in f.iter_mut().enumerate() {
                let x: [f32; GROUP] = std::array::from_fn(|i| w[at + g * GROUP + i][r] + aim[g * GROUP + i][r] / weight[g * GROUP + i]);
                *f = fit(&x, weight[g * GROUP..][..GROUP].try_into().unwrap(), top);
            }
            let o = &mut out[r * wb + b * to.block_bytes()..][..to.block_bytes()];
            let head = steps(&f, fine);
            o[..16].copy_from_slice(&head.0);
            for g in 0..BLOCK / GROUP {
                (s[g][r], m[g][r]) = head.1[g];
            }
        }
        for j in (0..BLOCK).rev() {
            let (g, col) = (j / GROUP, at + j);
            let mut a = aim[j];
            if let Some(h) = h {
                sum(&h.u[col * k..][..k][col + 1..end], &d[col + 1..end], &mut a);
            }
            for r in 0..n {
                let x = w[col][r] + a[r] / weight[j];
                let q = code(x, s[g][r], m[g][r], top);
                d[col][r] = w[col][r] - (s[g][r] * q - m[g][r]);
                let (c, o) = ((q * fine) as u8, &mut out[r * wb + b * to.block_bytes()..][..to.block_bytes()]);
                let l = j % GROUP;
                o[to.block_bytes() - 128 + GROUP * (g / 2) + l] |= (c & 15) << (4 * (g % 2));
                if five {
                    o[16 + l] |= (c >> 4) << g;
                }
            }
        }
    }
}

fn as_rows(v: &mut [f32]) -> &mut [Row] {
    // SAFETY: an array of floats is as aligned as they are
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len() / ROWS) }
}

/// out += sum_i u[i] d[i]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum(u: &[f32], d: &[Row], out: &mut Row) {
    let mut a = *out;
    for (u, d) in u.iter().zip(d) {
        for (a, d) in a.iter_mut().zip(d) {
            *a = u.mul_add(*d, *a);
        }
    }
    *out = a;
}

/// The first 16 bytes of a block, and the scale and offset of each group as they are in it. The codes are written `fine` times as large.
fn steps(f: &[(f32, f32); BLOCK / GROUP], fine: f32) -> ([u8; 16], [(f32, f32); BLOCK / GROUP]) {
    let most = |v: &dyn Fn(&(f32, f32)) -> f32| f.iter().map(v).fold(0f32, f32::max) / 63.0;
    let (hs, hm) = (to_f16(most(&|f| f.0) / fine), to_f16(most(&|f| f.1)));
    let (ds, dm) = (f16_to_f32(hs) * fine, f16_to_f32(hm));
    let step = |v: f32, d: f32| if d > 0.0 { (v / d).round().clamp(0.0, 63.0) } else { 0.0 };
    let mut o = [0u8; 16];
    o[..2].copy_from_slice(&hs.to_le_bytes());
    o[2..4].copy_from_slice(&hm.to_le_bytes());
    let mut got = [(0f32, 0f32); BLOCK / GROUP];
    for (j, &(s, m)) in f.iter().enumerate() {
        let (ls, lm) = (step(s, ds) as u8, step(m, dm) as u8);
        got[j] = (ds * ls as f32, dm * lm as f32);
        if j < 4 {
            o[4 + j] |= ls;
            o[8 + j] |= lm;
        } else {
            o[8 + j] = (ls & 15) | (lm & 15) << 4;
            o[j] |= (ls >> 4) << 6;
            o[4 + j] |= (lm >> 4) << 6;
        }
    }
    (o, got)
}

/// The nearest f16 to `x` >= 0, by its bits.
fn to_f16(x: f32) -> u16 {
    if x < f32::exp2(-14.0) {
        return (x * f32::exp2(24.0)).round_ties_even() as u16; // 1,024 of these steps are the first normal number
    }
    let u = x.to_bits();
    let (h, rest) = (((u >> 13) - (112 << 10)) as u16, u & 0x1fff);
    h + (rest > 0x1000 || rest == 0x1000 && h & 1 == 1) as u16
}

/// The code 0..=top for which s q - m is nearest to x.
#[inline(always)]
fn code(x: f32, s: f32, m: f32, top: f32) -> f32 {
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    // SAFETY: the value is within 0 and top + 1/2
    (unsafe { (((x + m) * inv).max(0.0).min(top) + 0.5).to_int_unchecked::<i32>() }) as f32
}

/// The scale s and offset m, both >= 0, for which the values s q - m with q = 0..=top are nearest to x, the error of x[i] counting w[i]^2: from several
/// ranges, each fitted by least squares.
#[inline(always)]
fn fit(x: &[f32; GROUP], w: &[f32; GROUP], top: f32) -> (f32, f32) {
    let (lo, hi) = x.iter().fold((0f32, 0f32), |(l, h), &x| (l.min(x), h.max(x)));
    let mut best = (f32::MAX, 0.0, 0.0);
    if hi <= lo {
        return (0.0, 0.0);
    }
    for a in [1.0, 0.88, 0.76, 0.64] {
        for b in [1.0, 0.88, 0.76, 0.64] {
            let (mut s, mut m) = ((hi * b - lo * a) / top, -lo * a);
            for _ in 0..4 {
                let inv = 1.0 / s;
                let mut n = [[0f32; 8]; 6];
                for i in 0..GROUP / 8 {
                    for j in 0..8 {
                        let (x, h) = (x[8 * i + j], w[8 * i + j] * w[8 * i + j]);
                        // SAFETY: as in `code`
                        let q = (unsafe { (((x + m) * inv).max(0.0).min(top) + 0.5).to_int_unchecked::<i32>() }) as f32;
                        let e = s * q - m - x;
                        n[0][j] += h * e * e;
                        n[1][j] += h;
                        n[2][j] += h * q;
                        n[3][j] += h * q * q;
                        n[4][j] += h * x;
                        n[5][j] += h * q * x;
                    }
                }
                let [e, h, q1, q2, x1, qx] = n.map(|v| v.iter().sum::<f32>());
                if e < best.0 {
                    best = (e, s, m);
                }
                let det = h * q2 - q1 * q1;
                if det <= 0.0 {
                    break;
                }
                s = (h * qx - q1 * x1) / det;
                m = (s * q1 - x1) / h;
                if m < 0.0 {
                    (s, m) = (qx / q2, 0.0);
                }
                if s <= 0.0 || !s.is_finite() {
                    break;
                }
            }
        }
    }
    (best.1, best.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lot(u64);
    impl Lot {
        fn unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn normal(&mut self) -> f32 {
            (0..12).map(|_| self.unit()).sum::<f32>() - 6.0
        }
    }

    /// Rows of Q5_K with values like a normal distribution's.
    fn matrix(rows: usize, k: usize, lot: &mut Lot) -> Vec<u8> {
        let mut m = vec![0u8; rows * k / 256 * 176];
        for b in m.chunks_exact_mut(176) {
            b[..2].copy_from_slice(&to_f16(0.01 / 40.0).to_le_bytes());
            b[2..4].copy_from_slice(&to_f16(0.16 / 40.0).to_le_bytes());
            b[4..12].fill(40);
            b[12..16].fill(0x88); // 8 of 63 for the last four groups
            for i in 0..256 {
                let c = (16.0 + 5.0 * lot.normal()).round().clamp(0.0, 31.0) as u8;
                let (p, l) = (i / 64, i % 64);
                b[48 + 32 * p + l % 32] |= (c & 15) << (4 * (l / 32));
                b[16 + l % 32] |= (c >> 4) << (2 * p + l / 32);
            }
        }
        m
    }

    fn decode(f: QuantFormat, m: &[u8]) -> Vec<f32> {
        let mut x = vec![0f32; f.values_in(m.len()).unwrap()];
        decode_blocks(f, m, &mut x).unwrap();
        x
    }

    #[test]
    fn half_floats() {
        for x in [0f32, 1e-7, 2.03e-5, 6.1e-5, 6.2e-5, 0.0013, 0.37, 1.0, 1234.5] {
            let y = f16_to_f32(to_f16(x));
            assert!((y - x).abs() <= x * 0.0005 + 3e-8, "{x} {y}");
        }
    }

    /// Codes that are multiples, and an error as that of the best uniform steps.
    #[test]
    fn blocks_in_fewer_bits() {
        let m = matrix(64, 512, &mut Lot(7));
        let x = decode(QuantFormat::Q5K, &m);
        for (bits, most) in [(4, 0.008), (3, 0.035), (2, 0.14)] {
            let r = refit(bits, &m, 512, QuantFormat::Q5K, None).unwrap();
            let y = decode(QuantFormat::Q5K, &r);
            if bits == 4 {
                let real = decode(QuantFormat::Q4K, &refit(4, &m, 512, QuantFormat::Q4K, None).unwrap());
                let far = y.iter().zip(&real).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(far < 2e-3, "Q4_K and the same as Q5_K differ by {far}"); // only the rounding of the step to f16
            }
            let e = x.iter().zip(&y).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / x.iter().map(|x| x * x).sum::<f32>();
            println!("{bits} bits: error {e:.5} of the square of the weights");
            assert!(e < most, "{bits} bits: {e}");
            let fine = 32u8 >> bits;
            assert!(r.chunks(176).all(|b| b[48..].iter().all(|c| fine >= 16 || (c & 15) % fine == 0 && (c >> 4) % fine == 0)), "codes of {bits} bits");
        }
        assert!(refit(3, &m, 512, QuantFormat::Q4K, None).is_err() && refit(4, &m[1..], 512, QuantFormat::Q4K, None).is_err());
    }

    /// Inputs that hang together: rounding with their second moments gives products with a much smaller error; and U^T U is H.
    #[test]
    fn errors_make_up_for_each_other() {
        const K: usize = 512;
        let mut lot = Lot(11);
        // x = A z with 96 hidden values, and some noise
        let a: Vec<f32> = (0..K * 96).map(|_| lot.normal()).collect();
        let mut inputs = |n: usize| -> Vec<f32> {
            let mut x = Vec::with_capacity(n * K);
            for _ in 0..n {
                let z: Vec<f32> = (0..96).map(|_| lot.normal()).collect();
                x.extend((0..K).map(|i| a[i * 96..][..96].iter().zip(&z).map(|(a, z)| a * z).sum::<f32>() + 2.0 * lot.normal()));
            }
            x
        };
        let (learn, test) = (inputs(2000), inputs(300));
        let mut h = vec![0f32; K * K];
        for x in learn.chunks(K) {
            for i in 0..K {
                for j in i..K {
                    h[i * K + j] += x[i] * x[j];
                }
            }
        }
        let mean = (0..K).map(|i| h[i * K + i]).sum::<f32>() / K as f32;
        let f = Moments::new(h.clone(), K, 0.01).unwrap();
        for (i, j) in [(0, 0), (3, 77), (200, 200), (130, 511), (511, 511)] {
            let got: f32 = (0..=i).map(|p| f.u[p * K + i] * f.u[p * K + j]).sum();
            let want = h[i * K + j] / mean + if i == j { 0.01 } else { 0.0 };
            assert!((got - want).abs() < 1e-3, "{i} {j}: {got} {want}");
        }
        let m = matrix(40, K, &mut Lot(3));
        let w = decode(QuantFormat::Q5K, &m);
        let error = |h: Option<&Moments>, bits: u32| {
            let y = decode(QuantFormat::Q5K, &refit(bits, &m, K, QuantFormat::Q5K, h).unwrap());
            let mut e = 0f64;
            for x in test.chunks(K) {
                for (w, y) in w.chunks(K).zip(y.chunks(K)) {
                    e += (w.iter().zip(y).zip(x).map(|((w, y), x)| (w - y) * x).sum::<f32>() as f64).powi(2);
                }
            }
            e
        };
        for bits in [4, 3] {
            let (plain, aware) = (error(None, bits), error(Some(&f), bits));
            println!("{bits} bits: the products' error with the second moments is {:.3} of that without", aware / plain);
            assert!(aware < 0.4 * plain, "{bits} bits: {aware} against {plain}");
        }
        assert!(Moments::new(vec![0.0; K * K], K, 0.01).is_err());
    }
}
