//! "xa" expert kernels: GGUF bytes in place, direct decode, int8 tensor-core products (kernels/xa_expert.cu).

use crate::k1::{DevBuf, WFmt};
use crate::{check, CudaError};
use std::ffi::c_void;

/// One gate+up job (device pointers): h[t][i] = silu(gate_i . x[xr + t]) * (up_i . x[xr + t]).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XaGuJob {
    pub gate: *const c_void,
    pub up: *const c_void,
    pub xr: i32,
    pub pad: i32,
    pub h: *mut f32,
    pub pf: *const c_void,
    pub pf_bytes: u64,
}

/// One down job: y[t][i] = w_i . hin[hr + t].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XaDownJob {
    pub w: *const c_void,
    pub hr: i32,
    pub pad: i32,
    pub y: *mut f32,
}

pub const XA_MAXJ: usize = 64;

extern "C" {
    fn xa_bench_probe(variant: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, jpl: i32, per_graph: i32, reps: i32, out_ms: *mut f64) -> i32;
    fn xa_init() -> i32;
    fn xa_gu(fmt: i32, jobs: *const XaGuJob, njobs: i32, nt: i32, rows: i32, k: i32, x: *const f32, nx: i32, stream: *mut c_void) -> i32;
    fn xa_down(fmt: i32, jobs: *const XaDownJob, njobs: i32, nt: i32, rows: i32, k: i32, hin: *const f32, nh: i32, stream: *mut c_void) -> i32;
}

pub fn init() -> Result<(), CudaError> {
    check(unsafe { xa_init() })
}

/// Gate + up + SwiGLU of `jobs.len()` experts (same format `fmt` for gate and up), `nt` (1 or 2) input rows each.
pub fn gu(fmt: WFmt, jobs: &[XaGuJob], nt: usize, rows: usize, k: usize, x: &DevBuf, nx: usize) -> Result<(), CudaError> {
    check(unsafe { xa_gu(fmt.id(), jobs.as_ptr(), jobs.len() as i32, nt as i32, rows as i32, k as i32, x.ptr() as *const f32, nx as i32, std::ptr::null_mut()) })
}

/// Down projection of `jobs.len()` experts.
pub fn down(fmt: WFmt, jobs: &[XaDownJob], nt: usize, rows: usize, k: usize, hin: &DevBuf, nh: usize) -> Result<(), CudaError> {
    check(unsafe { xa_down(fmt.id(), jobs.as_ptr(), jobs.len() as i32, nt as i32, rows as i32, k as i32, hin.ptr() as *const f32, nh as i32, std::ptr::null_mut()) })
}

use crate::k1::TokLayer;

extern "C" {
    fn xa_bench_token(layers: *const TokLayer, n_layers: i32, n_var: i32, t: i32, iters: i32, distinct: i32, out_ms: *mut f64) -> i32;
}

/// Sustained ms per token equivalent (20 layers x 6 experts, CUDA graph per variant), same definition as `bench_token_sustained`.
pub fn bench_token(layers: &[TokLayer], n_layers: usize, t: usize, iters: usize, distinct: bool) -> Result<f64, CudaError> {
    let n_var = layers.len() / n_layers;
    let mut ms = 0.0;
    check(unsafe { xa_bench_token(layers.as_ptr(), n_layers as i32, n_var as i32, t as i32, iters as i32, distinct as i32, &mut ms) })?;
    Ok(ms)
}

extern "C" {
    fn xa_bench_pool(kind: i32, fmt: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, nt: i32, jpl: i32, per_graph: i32, reps: i32, x: *const f32, out: *mut f32, out_ms: *mut f64) -> i32;
}

/// Graph-timed ms per launch. kind 0: xa gate+up+SwiGLU of `jpl` experts (pool = 2*jpl matrices in turn); 1: xa down of `jpl` experts;
/// 2: the K1 fused GEMV over the same bytes as kind 0; 3: the K1 GEMV over the bytes of kind 1.
#[allow(clippy::too_many_arguments)]
pub fn bench_pool(kind: i32, fmt: WFmt, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, nt: usize, jpl: usize, x: &DevBuf, out: &DevBuf) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { xa_bench_pool(kind, fmt.id(), pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, nt as i32, jpl as i32, 20, 10, x.ptr() as *const f32, out.ptr() as *mut f32, &mut ms) })?;
    Ok(ms)
}

/// Loads-only probe of two access patterns over gate/up pairs (variant 0: the kernel's per-row pieces, 1: contiguous 16-byte lanes).
pub fn bench_probe(variant: i32, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, jpl: usize) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { xa_bench_probe(variant, pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, jpl as i32, 20, 10, &mut ms) })?;
    Ok(ms)
}
