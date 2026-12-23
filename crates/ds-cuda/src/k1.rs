//! Decode-path kernels: device / page-locked buffers, the fused decode GEMV, and the
//! benchmark entry points (memory floor, GEMV, token equivalent, expert misses).

use crate::{check, CudaError};
use std::ffi::c_void;

extern "C" {
    fn dsc_malloc(out: *mut *mut c_void, bytes: u64) -> i32;
    fn dsc_free(p: *mut c_void) -> i32;
    fn dsc_h2d(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
    fn dsc_d2h(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
    fn dsc_sync() -> i32;
    fn dsc_host_alloc(out: *mut *mut c_void, bytes: u64) -> i32;
    fn dsc_host_free(p: *mut c_void) -> i32;
    fn dsc_host_device_ptr(host: *mut c_void, out: *mut *mut c_void, ok: *mut i32) -> i32;
    fn dsc_bench_membw(bytes: u64, variant: i32, blocks_per_sm: i32, iters: i32, out_ms: *mut f64) -> i32;
    fn dsc_gemv(fmt: i32, variant: i32, jobs: *const GemvJob, njobs: i32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
    fn dsc_gemv_pick(fmt: i32, rows: i32, k: i32, t: i32) -> i32;
    fn dsc_bench_gemv(fmt: i32, variant: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, t: i32, jpl: i32, n_launch: i32, x: *const f32, y: *mut f32, out_ms: *mut f64) -> i32;
    fn dsc_bench_token(layers: *const TokLayer, n_layers: i32, n_var: i32, t: i32, mode: i32, period_ms: f64, iters: i32, distinct: i32, out: *mut f64) -> i32;
    fn dsc_bench_miss(tmpl: *const c_void, gu_bytes: u64, down_bytes: u64, fmt_gu: i32, fmt_down: i32, way: i32, m: i32, t: i32, pool_n: i32, iters: i32, out_ms: *mut f64, supported: *mut i32) -> i32;
}

/// Weight formats of the fused GEMV (values = ggml type ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WFmt {
    Q4K = 12,
    Q5K = 13,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ1M = 29,
}

impl WFmt {
    pub const ALL: [WFmt; 5] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS, WFmt::Q4K, WFmt::Q5K];
    pub fn id(self) -> i32 {
        self as i32
    }
    pub fn from_ggml(id: u32) -> Option<WFmt> {
        Self::ALL.iter().copied().find(|f| f.id() as u32 == id)
    }
    pub fn name(self) -> &'static str {
        match self {
            WFmt::Q4K => "Q4_K",
            WFmt::Q5K => "Q5_K",
            WFmt::IQ2XXS => "IQ2_XXS",
            WFmt::IQ2XS => "IQ2_XS",
            WFmt::IQ1M => "IQ1_M",
        }
    }
    pub fn from_name(s: &str) -> Option<WFmt> {
        Self::ALL.iter().copied().find(|f| f.name().eq_ignore_ascii_case(s))
    }
    /// Bytes per 256-value block.
    pub fn block_bytes(self) -> usize {
        match self {
            WFmt::Q4K => 144,
            WFmt::Q5K => 176,
            WFmt::IQ2XXS => 66,
            WFmt::IQ2XS => 74,
            WFmt::IQ1M => 56,
        }
    }
    pub fn row_bytes(self, k: usize) -> usize {
        k / 256 * self.block_bytes()
    }
}

/// Most jobs one `gemv` call takes (DSC_MAX_JOBS).
pub const MAX_JOBS: usize = 64;

/// Names of the GEMV thread mappings (index = variant id).
pub const GEMV_VARIANTS: [&str; 9] = ["lane8 R1", "lane8 R2", "lane8 R4", "lane16 R1", "lane16 R2", "lane16 R4", "staged R1", "staged R2", "staged R4"];
/// The same for Q5_K and Q4_K, which have no staged one.
const QK_VARIANTS: [&str; 9] = ["lane8 R1", "lane8 R2", "lane8 R4", "lane16 R1", "lane16 R2", "lane16 R4", "ahead R1", "ahead R2", "ahead R4"];

pub fn gemv_variant_name(f: WFmt, v: usize) -> &'static str {
    if matches!(f, WFmt::Q4K | WFmt::Q5K) { QK_VARIANTS[v] } else { GEMV_VARIANTS[v] }
}

/// VRAM buffer (freed on drop).
pub struct DevBuf {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: a device address and its length; CUDA calls may come from any thread that uses the same device.
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn new(len: usize) -> Result<DevBuf, CudaError> {
        let mut p = std::ptr::null_mut();
        check(unsafe { dsc_malloc(&mut p, len.max(1) as u64) })?;
        Ok(DevBuf { ptr: p, len })
    }
    pub fn from_slice<T: Copy>(data: &[T]) -> Result<DevBuf, CudaError> {
        let b = DevBuf::new(std::mem::size_of_val(data))?;
        b.upload(0, data)?;
        Ok(b)
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    /// Device address `off` bytes into the buffer.
    pub fn at(&self, off: usize) -> *mut c_void {
        assert!(off <= self.len);
        unsafe { (self.ptr as *mut u8).add(off) as *mut c_void }
    }
    pub fn upload<T: Copy>(&self, off: usize, data: &[T]) -> Result<(), CudaError> {
        let n = std::mem::size_of_val(data);
        assert!(off + n <= self.len, "upload past the end");
        check(unsafe { dsc_h2d(self.at(off), data.as_ptr() as *const c_void, n as u64) })
    }
    pub fn download<T: Copy>(&self, off: usize, out: &mut [T]) -> Result<(), CudaError> {
        let n = std::mem::size_of_val(out);
        assert!(off + n <= self.len, "download past the end");
        check(unsafe { dsc_d2h(out.as_mut_ptr() as *mut c_void, self.at(off), n as u64) })
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { dsc_free(self.ptr) };
    }
}

/// Page-locked host buffer, mapped into the device address space (freed on drop).
pub struct HostBuf {
    ptr: *mut c_void,
    len: usize,
}

impl HostBuf {
    pub fn new(len: usize) -> Result<HostBuf, CudaError> {
        let mut p = std::ptr::null_mut();
        check(unsafe { dsc_host_alloc(&mut p, len.max(1) as u64) })?;
        Ok(HostBuf { ptr: p, len })
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
    pub fn ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Device pointer of this host memory, `None` when the card cannot map host memory.
    pub fn device_ptr(&self) -> Result<Option<*mut c_void>, CudaError> {
        let mut p = std::ptr::null_mut();
        let mut ok = 0;
        check(unsafe { dsc_host_device_ptr(self.ptr, &mut p, &mut ok) })?;
        Ok(if ok != 0 { Some(p) } else { None })
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe { dsc_host_free(self.ptr) };
    }
}

pub fn sync() -> Result<(), CudaError> {
    check(unsafe { dsc_sync() })
}

/// One matrix-vector job (device pointers): y[t][row] = W[row] . x[t].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GemvJob {
    pub w: *const c_void,
    pub x: *const f32,
    pub y: *mut f32,
}

/// Fused decode GEMV for up to 32 jobs of one format and shape, on the default stream.
/// `variant` None = the measured best mapping.
pub fn gemv(fmt: WFmt, variant: Option<usize>, jobs: &[GemvJob], rows: usize, k: usize, t: usize) -> Result<(), CudaError> {
    let v = variant.map(|v| v as i32).unwrap_or(-1);
    check(unsafe { dsc_gemv(fmt.id(), v, jobs.as_ptr(), jobs.len() as i32, rows as i32, k as i32, t as i32, std::ptr::null_mut()) })
}

/// The mapping `gemv` uses when no variant is given.
pub fn gemv_pick(fmt: WFmt, rows: usize, k: usize, t: usize) -> usize {
    unsafe { dsc_gemv_pick(fmt.id(), rows as i32, k as i32, t as i32) as usize }
}

/// Memory floor: ms per pass over `bytes` of VRAM. variant 0 grid-stride read, 1 chunked read, 2 device-to-device copy.
pub fn bench_membw(bytes: u64, variant: i32, blocks_per_sm: i32, iters: i32) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { dsc_bench_membw(bytes, variant, blocks_per_sm, iters, &mut ms) })?;
    Ok(ms)
}

/// ms per launch of `jpl` matrices taken in turn from `pool` (n_mats x mat_bytes).
#[allow(clippy::too_many_arguments)]
pub fn bench_gemv(fmt: WFmt, variant: usize, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, t: usize, jpl: usize, n_launch: usize, x: &DevBuf, y: &DevBuf) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe {
        dsc_bench_gemv(fmt.id(), variant as i32, pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, t as i32, jpl as i32, n_launch as i32, x.ptr() as *const f32, y.ptr() as *mut f32, &mut ms)
    })?;
    Ok(ms)
}

/// One layer of the token-equivalent benchmark (device pointers of 6 experts).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TokLayer {
    pub gate: [*const c_void; 6],
    pub up: [*const c_void; 6],
    pub down: [*const c_void; 6],
    pub fmt_gu: i32,
    pub fmt_down: i32,
}

/// Sustained: ms per token equivalent. `layers` = n_var * n_layers.
pub fn bench_token_sustained(layers: &[TokLayer], n_layers: usize, t: usize, iters: usize, distinct: bool) -> Result<f64, CudaError> {
    let n_var = layers.len() / n_layers;
    let mut out = [0.0f64];
    check(unsafe { dsc_bench_token(layers.as_ptr(), n_layers as i32, n_var as i32, t as i32, 0, 0.0, iters as i32, distinct as i32, out.as_mut_ptr()) })?;
    Ok(out[0])
}

/// Bursty: GPU ms of each of `iters` bursts, one every `period_ms`.
pub fn bench_token_bursty(layers: &[TokLayer], n_layers: usize, t: usize, period_ms: f64, iters: usize, distinct: bool) -> Result<Vec<f64>, CudaError> {
    let n_var = layers.len() / n_layers;
    let mut out = vec![0.0f64; iters];
    check(unsafe { dsc_bench_token(layers.as_ptr(), n_layers as i32, n_var as i32, t as i32, 1, period_ms, iters as i32, distinct as i32, out.as_mut_ptr()) })?;
    Ok(out)
}

/// ms for `m` experts of one layer; None when the way is not supported (mapped host memory).
#[allow(clippy::too_many_arguments)]
pub fn bench_miss(tmpl: &[u8], gu_bytes: usize, down_bytes: usize, fmt_gu: WFmt, fmt_down: WFmt, way: i32, m: usize, t: usize, pool_n: usize, iters: usize) -> Result<Option<f64>, CudaError> {
    assert_eq!(tmpl.len(), 2 * gu_bytes + down_bytes);
    let mut ms = 0.0;
    let mut sup = 0;
    check(unsafe {
        dsc_bench_miss(tmpl.as_ptr() as *const c_void, gu_bytes as u64, down_bytes as u64, fmt_gu.id(), fmt_down.id(), way, m as i32, t as i32, pool_n as i32, iters as i32, &mut ms, &mut sup)
    })?;
    Ok(if sup != 0 { Some(ms) } else { None })
}

/// Random but valid blocks (finite scales of moderate size), for tests and synthetic benchmarks.
pub mod synth {
    use super::WFmt;

    /// xorshift64* generator.
    pub struct Rng(u64);
    impl Rng {
        pub fn new(seed: u64) -> Rng {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Uniform in [-1, 1).
        pub fn unit(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    /// An f16 bit pattern with random sign, exponent in 2^-10 .. 2^-4 (normal, finite) and random mantissa.
    fn scale16(r: &mut Rng) -> u16 {
        let v = r.next_u64();
        let sign = ((v & 1) as u16) << 15;
        let exp = 5 + ((v >> 1) % 7) as u16; // 5..11 -> 2^-10 .. 2^-4
        let man = ((v >> 8) & 0x3ff) as u16;
        sign | (exp << 10) | man
    }

    /// `n_blocks` random valid blocks of `fmt`.
    pub fn blocks(fmt: WFmt, n_blocks: usize, seed: u64) -> Vec<u8> {
        let bb = fmt.block_bytes();
        let mut r = Rng::new(seed);
        let mut out = vec![0u8; n_blocks * bb];
        for c in out.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        for b in out.chunks_exact_mut(bb) {
            match fmt {
                WFmt::IQ2XXS | WFmt::IQ2XS => b[0..2].copy_from_slice(&scale16(&mut r).to_le_bytes()),
                WFmt::Q4K | WFmt::Q5K => {
                    b[0..2].copy_from_slice(&scale16(&mut r).to_le_bytes());
                    b[2..4].copy_from_slice(&scale16(&mut r).to_le_bytes());
                }
                WFmt::IQ1M => {
                    let d = scale16(&mut r);
                    for i in 0..4 {
                        let o = 48 + 2 * i;
                        let s = u16::from_le_bytes([b[o], b[o + 1]]);
                        let s = (s & 0x0fff) | (((d >> (4 * i)) & 0xf) << 12);
                        b[o..o + 2].copy_from_slice(&s.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    /// A random rows x k matrix (GGUF layout).
    pub fn matrix(fmt: WFmt, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        blocks(fmt, rows * (k / 256), seed)
    }
}
