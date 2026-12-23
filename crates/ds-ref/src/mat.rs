//! Quantised matrices held as their GGUF bytes, and a threaded mat-vec that decodes row by row with ds-quant.

use ds_quant::{decode_blocks, QuantFormat};
use std::sync::Arc;

/// A matrix of `rows` rows of `k` values, stored as the GGUF blocks (row-major, row r = bytes r*row_bytes..).
#[derive(Clone)]
pub struct Mat {
    /// Weight format.
    pub fmt: QuantFormat,
    /// Values per row (GGUF ne0).
    pub k: usize,
    /// Number of rows.
    pub rows: usize,
    /// The bytes (exactly `rows * row_bytes`), possibly a slice of a shared buffer.
    pub data: Arc<Vec<u8>>,
    /// Start of this matrix inside `data`.
    pub off: usize,
}

impl Mat {
    /// Bytes of one row.
    pub fn row_bytes(&self) -> usize {
        self.fmt.row_bytes(self.k).expect("row length is whole blocks")
    }

    /// The bytes of row `r`.
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.row_bytes();
        &self.data[self.off + r * rb..self.off + (r + 1) * rb]
    }

    /// Rows `first .. first + n` as a new matrix sharing the bytes.
    pub fn slice_rows(&self, first: usize, n: usize) -> Mat {
        assert!(first + n <= self.rows);
        Mat { fmt: self.fmt, k: self.k, rows: n, data: self.data.clone(), off: self.off + first * self.row_bytes() }
    }

    /// Decode row `r` into `out` (length `k`).
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        decode_row_into(self.fmt, self.row(r), out);
    }

    /// Whole matrix as f32 (small matrices only).
    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0.0f32; self.rows * self.k];
        for r in 0..self.rows {
            self.decode_row(r, &mut v[r * self.k..(r + 1) * self.k]);
        }
        v
    }
}

/// Decode one row of whole blocks (fast paths for F32 / BF16).
pub fn decode_row_into(fmt: QuantFormat, bytes: &[u8], out: &mut [f32]) {
    match fmt {
        QuantFormat::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        QuantFormat::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        _ => decode_blocks(fmt, bytes, out).expect("row decode"),
    }
}

/// Dot of a decoded row with x: f32 products summed per 64 values, the partial sums added in f64.
#[inline]
pub fn dot(w: &[f32], x: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (wc, xc) in w.chunks(64).zip(x.chunks(64)) {
        let mut p = [0.0f32; 8];
        let mut i = 0;
        while i + 8 <= wc.len() {
            for l in 0..8 {
                p[l] += wc[i + l] * xc[i + l];
            }
            i += 8;
        }
        let mut s: f32 = p.iter().sum();
        while i < wc.len() {
            s += wc[i] * xc[i];
            i += 1;
        }
        acc += s as f64;
    }
    acc
}

/// Number of worker threads for the big products (set once by the caller).
static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8);

/// Set the thread count used by [`matvec`] and [`par_for`].
pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// The thread count.
pub fn threads() -> usize {
    THREADS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Run `f(i)` for every i in 0..n on the worker threads (contiguous chunks; results must be written through
/// interior state owned by the caller, e.g. per-index output slots).
pub fn par_chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], chunk_min: usize, f: F) {
    let n = out.len();
    let t = threads().min((n + chunk_min - 1) / chunk_min.max(1)).max(1);
    if t <= 1 {
        f(0, out);
        return;
    }
    let per = (n + t - 1) / t;
    std::thread::scope(|s| {
        for (ci, ch) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || f(ci * per, ch));
        }
    });
}

static ACT_INT8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static EXPERT_F32: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sensitivity switch (off = the reference as specified): round the F32 input of every quantised mat-vec (not F32 /
/// BF16 matrices) to int8 per 32 values with scale `max|x| / 127`, as the Strata engine does (`ds4_gguf.cu:188-205`).
pub fn set_act_int8(on: bool) {
    ACT_INT8.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Sensitivity switch: the products of the shared and routed experts accumulate in plain f32 (8 lanes over the whole
/// row) instead of f32 per 64 values summed in f64.
pub fn set_expert_f32(on: bool) {
    EXPERT_F32.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Int8 rounding of an activation vector per 32 values (`q = rint(x / (amax / 127))`, value `q * scale`).
pub fn act_int8_round(x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    for blk in out.chunks_mut(32) {
        let am = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = am / 127.0;
        for v in blk.iter_mut() {
            *v = if am > 0.0 { (*v / sc).round_ties_even() * sc } else { 0.0 };
        }
    }
    out
}

/// Dot with plain f32 accumulation: 8 lanes over the whole row, reduced in f32.
#[inline]
pub fn dot_f32(w: &[f32], x: &[f32]) -> f64 {
    let mut p = [0.0f32; 8];
    let mut i = 0;
    while i + 8 <= w.len() {
        for l in 0..8 {
            p[l] += w[i + l] * x[i + l];
        }
        i += 8;
    }
    let mut s: f32 = p.iter().sum();
    while i < w.len() {
        s += w[i] * x[i];
        i += 1;
    }
    s as f64
}

/// `y = W x` for each matrix of a list against its own input (all rows of all matrices spread over the threads).
/// Every row is computed by exactly one thread in a fixed order, so the result does not depend on the thread count.
pub fn matvec_many(jobs: &[(&Mat, &[f32])]) -> Vec<Vec<f32>> {
    matvec_many_x(jobs, false)
}

/// [`matvec_many`]; `expert` marks the products of the (shared and routed) experts, for the sensitivity switches.
pub fn matvec_many_x(jobs: &[(&Mat, &[f32])], expert: bool) -> Vec<Vec<f32>> {
    let int8 = ACT_INT8.load(std::sync::atomic::Ordering::Relaxed);
    let f32acc = expert && EXPERT_F32.load(std::sync::atomic::Ordering::Relaxed);
    let rounded: Vec<Option<Vec<f32>>> = jobs
        .iter()
        .map(|(m, x)| if int8 && !matches!(m.fmt, QuantFormat::F32 | QuantFormat::BF16) { Some(act_int8_round(x)) } else { None })
        .collect();
    let jobs: Vec<(&Mat, &[f32])> = jobs.iter().zip(&rounded).map(|(&(m, x), r)| (m, r.as_deref().unwrap_or(x))).collect();
    let jobs = &jobs[..];
    // flatten (job, row) pairs
    let mut starts = Vec::with_capacity(jobs.len() + 1);
    let mut total = 0usize;
    for (m, x) in jobs {
        assert_eq!(m.k, x.len(), "mat-vec input length");
        starts.push(total);
        total += m.rows;
    }
    starts.push(total);
    let mut flat = vec![0.0f32; total];
    par_chunks(&mut flat, 64, |first, ch| {
        let mut buf: Vec<f32> = Vec::new();
        let mut j = match starts.binary_search(&first) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        for (o, gi) in ch.iter_mut().zip(first..) {
            while gi >= starts[j + 1] {
                j += 1;
            }
            let (m, x) = jobs[j];
            buf.resize(m.k, 0.0);
            m.decode_row(gi - starts[j], &mut buf);
            *o = if f32acc { dot_f32(&buf, x) } else { dot(&buf, x) } as f32;
        }
    });
    let mut out = Vec::with_capacity(jobs.len());
    for j in 0..jobs.len() {
        out.push(flat[starts[j]..starts[j + 1]].to_vec());
    }
    out
}

/// `y = W x`.
pub fn matvec(m: &Mat, x: &[f32]) -> Vec<f32> {
    matvec_many(&[(m, x)]).pop().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_mat(rows: usize, k: usize, v: &[f32]) -> Mat {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        Mat { fmt: QuantFormat::F32, k, rows, data: Arc::new(bytes), off: 0 }
    }

    #[test]
    fn matvec_hand() {
        let m = f32_mat(3, 2, &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5]);
        set_threads(2);
        assert_eq!(matvec(&m, &[1.0, 1.0]), vec![3.0, 7.0, -0.5]);
        let s = m.slice_rows(1, 2);
        let r = matvec_many(&[(&m, &[1.0, 0.0]), (&s, &[0.0, 2.0])]);
        assert_eq!(r, vec![vec![1.0, 3.0, -1.0], vec![8.0, 1.0]]);
    }

    #[test]
    fn matvec_threads_identical() {
        let k = 256;
        let rows = 300;
        let v: Vec<f32> = (0..rows * k).map(|i| ((i * 7919) % 1000) as f32 / 997.0 - 0.5).collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.013).sin()).collect();
        let m = f32_mat(rows, k, &v);
        set_threads(1);
        let a = matvec(&m, &x);
        set_threads(7);
        let b = matvec(&m, &x);
        assert_eq!(a, b);
    }

    #[test]
    fn q8_0_row() {
        // one Q8_0 block: f16 scale 0.5 (0x3800), values 0..31 -> 0, 0.5, 1, ...
        let mut b = vec![0x00u8, 0x38];
        b.extend((0..32).map(|i| i as u8));
        let m = Mat { fmt: QuantFormat::Q8_0, k: 32, rows: 1, data: Arc::new(b), off: 0 };
        let x = vec![1.0f32; 32];
        assert_eq!(matvec(&m, &x), vec![0.5 * (31.0 * 32.0 / 2.0)]);
    }
}
