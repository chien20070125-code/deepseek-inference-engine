//! GPU dequantisation of weight blocks to f32 / f16, plus the page-lock and cuBLAS prefill benchmarks.

use crate::{check, CudaError, DevBuf};
use std::ffi::c_void;

extern "C" {
    fn dsc_dequant(fmt: i32, src: *const c_void, src_bytes: u64, out32: *mut f32, out16: *mut u16, stream: *mut c_void) -> i32;
    fn dsc_dequant_info(fmt: i32, bv: *mut i32, bb: *mut i32) -> i32;
    fn dsc_bench_dequant(fmt: i32, src: *const c_void, nblocks: u64, out: *mut c_void, out_f16: i32, iters: i32, out_ms: *mut f64) -> i32;
    fn dsc_bench_pin_chunks(chunk: u64, count: i32, flags: u32, n_ok: *mut i32, a: *mut f64, t: *mut f64, f: *mut f64, err: *mut u8, err_len: i32) -> i32;
}

/// Every format the GPU dequantiser (and ds-quant) decodes. Values = ggml type ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DqFmt {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ4NL = 20,
    IQ1M = 29,
    BF16 = 30,
    MXFP4 = 39,
}

impl DqFmt {
    pub const ALL: [DqFmt; 12] = [DqFmt::F32, DqFmt::F16, DqFmt::BF16, DqFmt::Q8_0, DqFmt::Q4K, DqFmt::Q5K, DqFmt::Q6K, DqFmt::IQ4NL, DqFmt::IQ2XXS, DqFmt::IQ2XS, DqFmt::IQ1M, DqFmt::MXFP4];
    pub fn id(self) -> i32 {
        self as i32
    }
    pub fn from_ggml(id: u32) -> Option<DqFmt> {
        Self::ALL.iter().copied().find(|f| f.id() as u32 == id)
    }
    pub fn name(self) -> &'static str {
        match self {
            DqFmt::F32 => "F32",
            DqFmt::F16 => "F16",
            DqFmt::BF16 => "BF16",
            DqFmt::Q8_0 => "Q8_0",
            DqFmt::Q4K => "Q4_K",
            DqFmt::Q5K => "Q5_K",
            DqFmt::Q6K => "Q6_K",
            DqFmt::IQ4NL => "IQ4_NL",
            DqFmt::IQ2XXS => "IQ2_XXS",
            DqFmt::IQ2XS => "IQ2_XS",
            DqFmt::IQ1M => "IQ1_M",
            DqFmt::MXFP4 => "MXFP4",
        }
    }
    pub fn from_name(s: &str) -> Option<DqFmt> {
        Self::ALL.iter().copied().find(|f| f.name().eq_ignore_ascii_case(s))
    }
    /// (values per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        let (mut bv, mut bb) = (0, 0);
        check(unsafe { dsc_dequant_info(self.id(), &mut bv, &mut bb) }).expect("known format");
        (bv as usize, bb as usize)
    }
}

/// Decodes `src_bytes` of blocks at device address `src` into device buffers (either output may be null).
///
/// # Safety
/// The pointers must be valid device memory holding `src_bytes` of input and room for every output value
/// (f32: 32-byte aligned, f16: 16-byte aligned); the call is asynchronous on the default stream.
pub unsafe fn dequant_raw(fmt: DqFmt, src: *const c_void, src_bytes: usize, out32: *mut f32, out16: *mut u16) -> Result<(), CudaError> {
    check(dsc_dequant(fmt.id(), src, src_bytes as u64, out32, out16, std::ptr::null_mut()))
}

/// Decodes a host byte buffer on the GPU (upload, decode, download). Returns the f32 values and the f16 bit patterns.
/// A length that is not a whole number of blocks is an `Err` (nothing is launched).
pub fn dequant_host(fmt: DqFmt, bytes: &[u8]) -> Result<(Vec<f32>, Vec<u16>), CudaError> {
    let (bv, bb) = fmt.block();
    let n = bytes.len() / bb * bv;
    let src = DevBuf::from_slice(bytes)?;
    let d32 = DevBuf::new(n * 4 + 32)?;
    let d16 = DevBuf::new(n * 2 + 16)?;
    unsafe { dequant_raw(fmt, src.ptr(), bytes.len(), d32.ptr() as *mut f32, d16.ptr() as *mut u16)? };
    let mut o32 = vec![0f32; n];
    let mut o16 = vec![0u16; n];
    d32.download(0, &mut o32)?;
    d16.download(0, &mut o16)?;
    Ok((o32, o16))
}

/// Milliseconds per decode of `nblocks` blocks already in VRAM (`src` holds them; `out` has room for f32 or f16 values).
pub fn bench_dequant(fmt: DqFmt, src: &DevBuf, nblocks: usize, out: &DevBuf, out_f16: bool, iters: usize) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { dsc_bench_dequant(fmt.id(), src.ptr(), nblocks as u64, out.ptr(), out_f16 as i32, iters as i32, &mut ms) })?;
    Ok(ms)
}

/// Result of holding several page-locked allocations in one process.
#[derive(Debug, Clone)]
pub struct PinChunks {
    pub ok: usize,
    pub alloc_sec: f64,
    pub touch_sec: f64,
    pub free_sec: f64,
    pub first_error: String,
}

/// Page-locks `count` allocations of `chunk_bytes` each (flags as cudaHostAlloc: 0 default, 1 portable, 2 mapped, 4 write-combined),
/// touches every page, holds them all, frees them.
pub fn bench_pin_chunks(chunk_bytes: u64, count: usize, flags: u32) -> Result<PinChunks, CudaError> {
    let (mut ok, mut a, mut t, mut f) = (0i32, 0.0, 0.0, 0.0);
    let mut err = [0u8; 256];
    check(unsafe { dsc_bench_pin_chunks(chunk_bytes, count as i32, flags, &mut ok, &mut a, &mut t, &mut f, err.as_mut_ptr(), err.len() as i32) })?;
    let n = err.iter().position(|&c| c == 0).unwrap_or(err.len());
    Ok(PinChunks { ok: ok as usize, alloc_sec: a, touch_sec: t, free_sec: f, first_error: String::from_utf8_lossy(&err[..n]).into_owned() })
}

#[cfg(feature = "cublas")]
pub use prefill::*;

#[cfg(feature = "cublas")]
mod prefill {
    use super::*;
    extern "C" {
        fn dsc_bench_prefill(experts: *const c_void, gu: u64, dn: u64, fg: i32, fd: i32, n: i32, m: i32, mode: i32, contend: i32, acc16: i32, iters: i32, out: *mut f64) -> i32;
    }
    /// Measurements of one prefill configuration (see dsc.h).
    #[derive(Debug, Clone, Copy, Default)]
    pub struct Prefill {
        pub decode_ms: f64,
        pub gemm_ms: f64,
        pub gemm_tflops: f64,
        pub e2e_ms: f64,
        pub copy_gbps: f64,
        pub max_rel_err: f64,
        pub swiglu_ms: f64,
    }
    /// `experts`: n_experts x (gate | up | down) quantised bytes. gate / up are 2304 x 5120, down 5120 x 2304.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_prefill(experts: &[u8], gu_bytes: usize, down_bytes: usize, fmt_gu: DqFmt, fmt_down: DqFmt, n_experts: usize, m: usize, overlap: bool, contend: bool, acc16: bool, iters: usize) -> Result<Prefill, CudaError> {
        assert_eq!(experts.len(), n_experts * (2 * gu_bytes + down_bytes));
        let mut o = [0f64; 8];
        check(unsafe { dsc_bench_prefill(experts.as_ptr() as *const c_void, gu_bytes as u64, down_bytes as u64, fmt_gu.id(), fmt_down.id(), n_experts as i32, m as i32, overlap as i32, contend as i32, acc16 as i32, iters as i32, o.as_mut_ptr()) })?;
        Ok(Prefill { decode_ms: o[0], gemm_ms: o[1], gemm_tflops: o[2], e2e_ms: o[3], copy_gbps: o[4], max_rel_err: o[5], swiglu_ms: o[6] })
    }
}
