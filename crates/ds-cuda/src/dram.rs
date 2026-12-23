//! `dsrs bench-dram`: page-locked arena, CPU reader threads, upload loop.

use crate::k1::{synth, HostBuf, WFmt};
use crate::CudaError;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

extern "C" {
    fn dram_upload(dev: i32, piece_ptrs: *const u64, n_pieces: i32, piece_bytes: u64, chunk: u64, nslots: i32, nstreams: i32, stop: *mut i32, counter: *mut u64) -> i32;
}

pub const K: usize = 5120; // K of an expert's gate / up matrix
pub const ROW_BYTES_IQ1M: usize = 1120; // 5120 / 256 * 56
pub const READ_CHUNK_ROWS: usize = 896;
/// Bytes a reader handles between two counter updates (whole IQ1_M rows, about 1 MB).
pub const READ_CHUNK: usize = ROW_BYTES_IQ1M * READ_CHUNK_ROWS;

/// Page-locked memory in pieces (1 GiB each by default), filled with valid IQ1_M rows.
pub struct Arena {
    pieces: Vec<HostBuf>,
    ptrs: Vec<u64>,
    pub piece_bytes: usize,
}

impl Arena {
    pub fn new(total_bytes: usize, piece_bytes: usize) -> Result<Arena, CudaError> {
        let n = total_bytes / piece_bytes;
        let mut pieces = Vec::new();
        for _ in 0..n {
            pieces.push(HostBuf::new(piece_bytes)?);
        }
        let ptrs = pieces.iter_mut().map(|p| p.as_mut_slice().as_mut_ptr() as u64).collect();
        let mut a = Arena { pieces, ptrs, piece_bytes };
        a.fill();
        Ok(a)
    }
    fn fill(&mut self) {
        let tmpl = synth::matrix(WFmt::IQ1M, 2304, K, 7); // 2.58 MB of valid blocks, whole rows
        assert_eq!(tmpl.len() % ROW_BYTES_IQ1M, 0);
        let ptrs: Vec<usize> = self.ptrs().iter().map(|&p| p as usize).collect();
        let pb = self.piece_bytes;
        let next = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                    if i >= ptrs.len() {
                        break;
                    }
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[i] as *mut u8, pb) };
                    let mut o = 0;
                    while o < pb {
                        let n = tmpl.len().min(pb - o);
                        dst[o..o + n].copy_from_slice(&tmpl[..n]);
                        o += n;
                    }
                });
            }
        });
    }
    pub fn ptrs(&self) -> Vec<u64> {
        self.ptrs.clone()
    }
    pub fn n_pieces(&self) -> usize {
        self.pieces.len()
    }
    pub fn total_bytes(&self) -> usize {
        self.pieces.len() * self.piece_bytes
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ReadMode {
    /// plain streaming read, XOR-folded with AVX2 loads
    Sum,
    /// decode-and-dot of IQ1_M rows with ds-quant (one x vector, T = 1)
    Lane,
    /// the same work with a hand-written AVX2 + FMA f32 kernel (draft of the real CPU lane; defined by the caller)
    LaneFast,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_avx2(p: *const u8, n: usize) -> u64 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut i = 0;
    while i + 128 <= n {
        let q = p.add(i) as *const __m256i;
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(q));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(q.add(1)));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(q.add(2)));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(q.add(3)));
        i += 128;
    }
    let s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let mut t = [0u64; 4];
    _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, s);
    t[0].wrapping_add(t[1]).wrapping_add(t[2]).wrapping_add(t[3])
}

fn fold_plain(p: *const u8, n: usize) -> u64 {
    let s = unsafe { std::slice::from_raw_parts(p as *const u64, n / 8) };
    s.iter().fold(0u64, |a, &v| a.wrapping_add(v))
}

pub fn fold(p: *const u8, n: usize) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { fold_avx2(p, n) };
        }
    }
    fold_plain(p, n)
}

/// One reader thread body: loops over its share of the arena chunks until `stop`, adds bytes read to `counter`.
/// `cap` > 0 limits the thread to that many bytes per second. `mode` Lane calls `lane` for each row (decode-and-dot).
pub fn reader_loop(ptrs: &[u64], piece_bytes: usize, t: usize, n: usize, mode: ReadMode, cap: f64, lane: &(dyn Fn(&[u8]) -> f64 + Sync), stop: &AtomicI32, counter: &AtomicU64) -> u64 {
    let cpp = piece_bytes / READ_CHUNK;
    let total = cpp * ptrs.len();
    let (lo, hi) = (total * t / n, total * (t + 1) / n);
    let mut sink = 0u64;
    let t0 = std::time::Instant::now();
    let mut done = 0u64;
    while stop.load(Ordering::Relaxed) == 0 {
        for c in lo..hi {
            let p = (ptrs[c / cpp] as usize + (c % cpp) * READ_CHUNK) as *const u8;
            match mode {
                ReadMode::Sum => sink = sink.wrapping_add(fold(p, READ_CHUNK)),
                ReadMode::Lane | ReadMode::LaneFast => {
                    let mut acc = 0.0f64;
                    for r in 0..READ_CHUNK_ROWS {
                        let row = unsafe { std::slice::from_raw_parts(p.add(r * ROW_BYTES_IQ1M), ROW_BYTES_IQ1M) };
                        acc += lane(row);
                    }
                    sink = sink.wrapping_add(acc.to_bits());
                }
            }
            counter.fetch_add(READ_CHUNK as u64, Ordering::Relaxed);
            done += READ_CHUNK as u64;
            if cap > 0.0 {
                // pace this thread to `cap` bytes per second (spin: the core stays busy, the memory does not)
                let due = done as f64 / cap;
                while t0.elapsed().as_secs_f64() < due && stop.load(Ordering::Relaxed) == 0 {
                    std::hint::spin_loop();
                }
            }
            if stop.load(Ordering::Relaxed) != 0 {
                break;
            }
        }
    }
    sink
}

/// Upload loop for one card until `stop` (blocking; run it in its own thread).
#[allow(clippy::too_many_arguments)]
pub fn upload_loop(dev: i32, ptrs: &[u64], piece_bytes: usize, chunk: usize, nslots: usize, nstreams: usize, stop: &AtomicI32, counter: &AtomicU64) -> Result<(), CudaError> {
    let rc = unsafe { dram_upload(dev, ptrs.as_ptr(), ptrs.len() as i32, piece_bytes as u64, chunk as u64, nslots as i32, nstreams as i32, stop.as_ptr(), counter.as_ptr()) };
    crate::check(rc)
}
