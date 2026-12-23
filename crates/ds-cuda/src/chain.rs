//! The small kernels of a decode window (kernels/chain.cu), as a synthetic stage of L layers with the real
//! shapes of DeepSeek V4.1 Flash, random valid weights and a synthetic KV memory.
//!
//! TIMING STAND-INS: the kernels do the real amount of work on the real sizes, but there is no CPU reference of the
//! whole layer yet. tests/chain.rs checks the steps that are cheap to check against CPU code (RMS norm, HC mix +
//! Sinkhorn + post, router top-6, SwiGLU, top-k, quantisers); some steps are exact and some
//! approximate. Not for model output.

use crate::{check, CudaError, WFmt};
use std::ffi::c_void;

pub const MAX_LAYERS: usize = 40;
const ABI: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct RawCfg {
    abi: u32,
    n_layers: i32,
    first_layer: i32,
    t: i32,
    n_ctx: i32,
    engram: i32,
    fmt_gu: [i32; MAX_LAYERS],
    fmt_down: [i32; MAX_LAYERS],
    seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ChainInfo {
    pub launches_total: i32,
    pub launches_products: i32,
    pub launches_small: i32,
    pub launches_layer: [i32; MAX_LAYERS],
    pub bytes_products: f64,
    pub bytes_small_weights: f64,
    pub bytes_kv: f64,
    pub bytes_expert: f64,
    pub n_comp: [i32; 4],
    pub topk_overflow: i32,
}

extern "C" {
    fn dsc_chain_create(cfg: *const RawCfg, out: *mut *mut c_void) -> i32;
    fn dsc_chain_destroy(st: *mut c_void) -> i32;
    fn dsc_chain_info(st: *mut c_void, out: *mut ChainInfo) -> i32;
    fn dsc_chain_bench(st: *mut c_void, what: i32, mode: i32, period_ms: f64, iters: i32, out: *mut f64) -> i32;
    fn dsc_chain_run_once(st: *mut c_void, mode: i32, h_out: *mut f32, picks_out: *mut i32) -> i32;
    fn dsc_chain_probe(st: *mut c_void, out4: *mut f64) -> i32;
    fn dsc_chain_launch_cost(n: i32, mode: i32, iters: i32, out_ms: *mut f64) -> i32;
    fn dsc_chain_test_hc(t: i32, h: *mut f32, y: *const f32, pmix: *const f32, fn_: *const f32, scale: *const f32, base: *const f32, mix_out: *mut f32, xm: *mut f32, rx: *mut f32) -> i32;
    fn dsc_chain_test_router(t: i32, xm: *const f32, rx: *const f32, norm: *const f32, wg: *const f32, bias: *const f32, xn: *mut f32, picks: *mut i32, w: *mut f32) -> i32;
    fn dsc_chain_test_swiglu(n: i32, g: *const f32, u: *const f32, h: *mut f32) -> i32;
    fn dsc_chain_test_topk(n: i32, k: i32, v: *const f32, picks: *mut i32, overflow: *mut i32) -> i32;
    fn dsc_chain_test_quant(kind: i32, n: i32, inp: *const f32, out: *mut f32) -> i32;
    fn dsc_chain_test_rms(n: i32, v: *const f32, w: *const f32, out: *mut f32) -> i32;
}

/// Expert formats of layer `l` of the 1214 40-block set: (gate/up, down).
pub fn expert_formats(l: usize) -> (WFmt, WFmt) {
    const GU_XXS: [usize; 17] = [10, 11, 12, 15, 18, 22, 23, 24, 25, 26, 28, 29, 31, 32, 33, 36, 37];
    const GU_XS: [usize; 7] = [17, 19, 27, 34, 35, 38, 39];
    const DN_XXS: [usize; 8] = [7, 8, 10, 18, 22, 25, 28, 38];
    const DN_XS: [usize; 4] = [23, 26, 33, 39];
    let gu = if GU_XXS.contains(&l) { WFmt::IQ2XXS } else if GU_XS.contains(&l) { WFmt::IQ2XS } else { WFmt::IQ1M };
    let dn = if DN_XXS.contains(&l) { WFmt::IQ2XXS } else if DN_XS.contains(&l) { WFmt::IQ2XS } else { WFmt::IQ1M };
    (gu, dn)
}

/// What a benchmark run records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainPart {
    Whole = 0,
    Products = 1,
    Small = 2,
}

/// How the window is launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainMode {
    Graph = 0,
    Stream = 1,
}

/// A synthetic stage: L layers starting at `first_layer`, T rows, KV memory of `n_ctx` tokens, all in VRAM.
pub struct ChainStage {
    ptr: *mut c_void,
    pub t: usize,
    pub n_layers: usize,
}

impl ChainStage {
    /// `formats`: per layer (gate/up, down); None = the real mix of `expert_formats`.
    pub fn new(n_layers: usize, first_layer: usize, t: usize, n_ctx: usize, engram: bool, formats: Option<&[(WFmt, WFmt)]>, seed: u64) -> Result<ChainStage, CudaError> {
        assert!(n_layers >= 1 && first_layer + n_layers <= MAX_LAYERS);
        let mut cfg = RawCfg { abi: ABI, n_layers: n_layers as i32, first_layer: first_layer as i32, t: t as i32, n_ctx: n_ctx as i32, engram: engram as i32, fmt_gu: [0; MAX_LAYERS], fmt_down: [0; MAX_LAYERS], seed };
        for i in 0..n_layers {
            let (g, d) = formats.map(|f| f[i]).unwrap_or_else(|| expert_formats(first_layer + i));
            cfg.fmt_gu[i] = g.id();
            cfg.fmt_down[i] = d.id();
        }
        let mut p = std::ptr::null_mut();
        check(unsafe { dsc_chain_create(&cfg, &mut p) })?;
        Ok(ChainStage { ptr: p, t, n_layers })
    }
    pub fn info(&self) -> Result<ChainInfo, CudaError> {
        let mut out = std::mem::MaybeUninit::<ChainInfo>::zeroed();
        check(unsafe { dsc_chain_info(self.ptr, out.as_mut_ptr()) })?;
        Ok(unsafe { out.assume_init() })
    }
    /// Sustained: ms per window, `iters` windows back to back.
    pub fn bench_sustained(&self, part: ChainPart, mode: ChainMode, iters: usize) -> Result<f64, CudaError> {
        let mut out = [0.0f64];
        check(unsafe { dsc_chain_bench(self.ptr, part as i32, mode as i32, 0.0, iters as i32, out.as_mut_ptr()) })?;
        Ok(out[0])
    }
    /// One window every `period_ms`: GPU ms of each window.
    pub fn bench_bursty(&self, part: ChainPart, mode: ChainMode, period_ms: f64, iters: usize) -> Result<Vec<f64>, CudaError> {
        let mut out = vec![0.0f64; iters];
        check(unsafe { dsc_chain_bench(self.ptr, part as i32, mode as i32, period_ms, iters as i32, out.as_mut_ptr()) })?;
        Ok(out)
    }
    /// Current hidden state without a reset: (non-finite count, max |h|, rms h, top-k overflow flag).
    pub fn probe(&self) -> Result<[f64; 8], CudaError> {
        let mut o = [0f64; 8];
        check(unsafe { dsc_chain_probe(self.ptr, o.as_mut_ptr()) })?;
        Ok(o)
    }
    /// Runs one window from the initial state: (hidden state t x 4 x 5120, picks of the in-stage index sources).
    pub fn run_once(&self, mode: ChainMode) -> Result<(Vec<f32>, Vec<i32>), CudaError> {
        let mut h = vec![0f32; self.t * 4 * 5120];
        let mut p = vec![-1i32; 8 * self.t * 512];
        check(unsafe { dsc_chain_run_once(self.ptr, mode as i32, h.as_mut_ptr(), p.as_mut_ptr()) })?;
        Ok((h, p))
    }
}

impl Drop for ChainStage {
    fn drop(&mut self) {
        unsafe { dsc_chain_destroy(self.ptr) };
    }
}

/// ms per launch of an empty kernel, `n` dependent launches, graph or stream.
pub fn launch_cost(n: usize, mode: ChainMode, iters: usize) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    check(unsafe { dsc_chain_launch_cost(n as i32, mode as i32, iters as i32, &mut ms) })?;
    Ok(ms)
}

/// Single-step test entry points (GPU), compared against CPU code in tests/chain.rs.
pub mod test_api {
    use super::*;
    pub struct HcOut {
        pub h: Vec<f32>,
        pub mix: Vec<f32>,
        pub xm: Vec<f32>,
        pub rx: Vec<f32>,
    }
    pub fn hc(t: usize, h: &[f32], y: &[f32], pmix: &[f32], fn_: &[f32], scale: &[f32; 3], base: &[f32; 24]) -> Result<HcOut, CudaError> {
        let mut o = HcOut { h: h.to_vec(), mix: vec![0.0; t * 24], xm: vec![0.0; t * 5120], rx: vec![0.0; t] };
        check(unsafe { dsc_chain_test_hc(t as i32, o.h.as_mut_ptr(), y.as_ptr(), pmix.as_ptr(), fn_.as_ptr(), scale.as_ptr(), base.as_ptr(), o.mix.as_mut_ptr(), o.xm.as_mut_ptr(), o.rx.as_mut_ptr()) })?;
        Ok(o)
    }
    pub fn router(t: usize, xm: &[f32], rx: &[f32], norm: &[f32], wg: &[f32], bias: &[f32]) -> Result<(Vec<f32>, Vec<i32>, Vec<f32>), CudaError> {
        let (mut xn, mut p, mut w) = (vec![0f32; t * 5120], vec![0i32; t * 6], vec![0f32; t * 6]);
        check(unsafe { dsc_chain_test_router(t as i32, xm.as_ptr(), rx.as_ptr(), norm.as_ptr(), wg.as_ptr(), bias.as_ptr(), xn.as_mut_ptr(), p.as_mut_ptr(), w.as_mut_ptr()) })?;
        Ok((xn, p, w))
    }
    pub fn swiglu(g: &[f32], u: &[f32]) -> Result<Vec<f32>, CudaError> {
        let mut h = vec![0f32; g.len()];
        check(unsafe { dsc_chain_test_swiglu(g.len() as i32, g.as_ptr(), u.as_ptr(), h.as_mut_ptr()) })?;
        Ok(h)
    }
    pub fn topk(v: &[f32], k: usize) -> Result<(Vec<i32>, i32), CudaError> {
        let mut p = vec![0i32; k.min(v.len())];
        let mut of = 0;
        check(unsafe { dsc_chain_test_topk(v.len() as i32, k as i32, v.as_ptr(), p.as_mut_ptr(), &mut of) })?;
        Ok((p, of))
    }
    pub fn quant(kind: i32, v: &[f32]) -> Result<Vec<f32>, CudaError> {
        let mut o = vec![0f32; v.len()];
        check(unsafe { dsc_chain_test_quant(kind, v.len() as i32, v.as_ptr(), o.as_mut_ptr()) })?;
        Ok(o)
    }
    pub fn rms(v: &[f32], w: &[f32]) -> Result<Vec<f32>, CudaError> {
        let mut o = vec![0f32; v.len()];
        check(unsafe { dsc_chain_test_rms(v.len() as i32, v.as_ptr(), w.as_ptr(), o.as_mut_ptr()) })?;
        Ok(o)
    }
}
