//! expert GEMV from the GGUF bytes in place with partial-sum tables (kernels/xb_tab.cu, xb.h).
//! Outputs are partial sums per column chunk: y[((c * nw + j) * T + t) * rows + row], c < `nch(...)`.

use crate::{check, k1::WFmt, CudaError, DevBuf};
use std::ffi::c_void;

pub const MAX_W: usize = 16;
pub const MAX_GROUPS: usize = 24;

/// Matrices that read the same input x (device pointers).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XbGroup {
    pub x: *const f32,
    pub y: *mut f32,
    pub nw: i32,
    pub xnch: i32,
    pub w: [*const c_void; MAX_W],
    pub xpart: *const f32,
    pub xnw: i32,
    pub xj: i32,
}

impl XbGroup {
    pub fn new(x: *const f32, y: *mut f32, w: &[*const c_void]) -> XbGroup {
        assert!(!w.is_empty() && w.len() <= MAX_W);
        let mut a = [std::ptr::null(); MAX_W];
        a[..w.len()].copy_from_slice(w);
        XbGroup { x, y, nw: w.len() as i32, xnch: 0, w: a, xpart: std::ptr::null(), xnw: 0, xj: 0 }
    }
}

extern "C" {
    fn xb_nch(fmt: i32, k: i32, t: i32, variant: i32) -> i32;
    fn xb_gemv(fmt: i32, variant: i32, groups: *const XbGroup, ngroups: i32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
    fn xb_sum_parts(part: *const f32, out: *mut f32, nch: i32, n: i32, stream: *mut c_void) -> i32;
    fn xb_bench_gemv(fmt: i32, variant: i32, pool: *const c_void, n_mats: i32, mat_bytes: u64, rows: i32, k: i32, t: i32, ng: i32, nw: i32, n_launch: i32, x: *const f32, y: *mut f32, out_ms: *mut f64) -> i32;
}

/// Number of column chunks (partial sums per output) for this shape.
pub fn nch(fmt: WFmt, k: usize, t: usize, variant: usize) -> usize {
    unsafe { xb_nch(fmt.id(), k as i32, t as i32, variant as i32) as usize }
}

pub fn gemv(fmt: WFmt, variant: usize, groups: &[XbGroup], rows: usize, k: usize, t: usize) -> Result<(), CudaError> {
    check(unsafe { xb_gemv(fmt.id(), variant as i32, groups.as_ptr(), groups.len() as i32, rows as i32, k as i32, t as i32, std::ptr::null_mut()) })
}

pub fn sum_parts(part: *const f32, out: *mut f32, nch: usize, n: usize) -> Result<(), CudaError> {
    check(unsafe { xb_sum_parts(part, out, nch as i32, n as i32, std::ptr::null_mut()) })
}

/// ms per launch of `ng` groups x `nw` matrices taken in turn from `pool`; variant None = the direct kernel on the same jobs.
#[allow(clippy::too_many_arguments)]
pub fn bench_gemv(fmt: WFmt, variant: Option<usize>, pool: &DevBuf, n_mats: usize, mat_bytes: usize, rows: usize, k: usize, t: usize, ng: usize, nw: usize, n_launch: usize, x: &DevBuf, y: &DevBuf) -> Result<f64, CudaError> {
    let mut ms = 0.0;
    let v = variant.map(|v| v as i32).unwrap_or(-1);
    check(unsafe { xb_bench_gemv(fmt.id(), v, pool.ptr(), n_mats as i32, mat_bytes as u64, rows as i32, k as i32, t as i32, ng as i32, nw as i32, n_launch as i32, x.ptr() as *const f32, y.ptr() as *mut f32, &mut ms) })?;
    Ok(ms)
}

extern "C" {
    fn xb_has_table(fmt: i32) -> i32;
    fn xb_pick(fmt: i32, k: i32, t: i32) -> i32;
    fn xb_layer_ws(n_exp: i32, t: i32, pgu: *mut u64, h: *mut u64, pd: *mut u64);
    fn xb_layer(lr: *const *const crate::TokLayer, n_exp: i32, t: i32, distinct: i32, x: *const f32, pgu: *mut f32, h: *mut f32, pd: *mut f32, out: *mut f32, vgu: i32, vd: i32, stream: *mut c_void) -> i32;
    fn xb_bench_token(layers: *const crate::TokLayer, n_layers: i32, n_var: i32, t: i32, distinct: i32, vgu: i32, vd: i32, iters: i32, out: *mut f64) -> i32;
}

/// Formats with a table kernel.
pub const FORMATS: [WFmt; 3] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS];

pub fn has_table(f: WFmt) -> bool {
    unsafe { xb_has_table(f.id()) != 0 }
}

/// Variant bits (IQ1_M): bit 0 = direct-decode control (same skeleton), bits 1-2 = rows per warp step (1, 2, 4),
/// bits 3-4 = threads (512, 256, 1024), bit 5 = prefetch of the next step, bit 6 = pair kernel (two groups per lane; 512 / 1024 threads).
pub fn variant_name(v: usize) -> String {
    format!(
        "{} RB{} {}thr{}",
        if v & 64 != 0 { "pair-table" } else if v & 1 == 0 { "table" } else { "direct-ctl" },
        [1, 2, 4, 4][(v >> 1) & 3],
        [512, 256, 1024, 512][(v >> 3) & 3],
        if v & 32 != 0 { " PF" } else { "" }
    ) + if v & 128 != 0 { " PDL" } else { "" }
}

/// The variant the layer uses for (format, K, T per call) (xb_pick: measured); None = direct kernel.
pub fn pick(f: WFmt, k: usize, t: usize) -> Option<usize> {
    let v = unsafe { xb_pick(f.id(), k as i32, t as i32) };
    if v >= 0 { Some(v as usize) } else { None }
}

/// A table variant for tests: the pick, or the best table variant where the direct kernel is picked.
pub fn default_variant(f: WFmt, k: usize, t: usize) -> usize {
    pick(f, k, t).unwrap_or(64 + 16 + 32 + 128)
}

/// Variants the tests cover.
pub fn test_variants(f: WFmt) -> Vec<usize> {
    if f == WFmt::IQ1M {
        vec![0, 1, 34, 64 + 34, 64 + 18, 64 + 16 + 32, 64 + 16 + 32 + 128, 64 + 4 + 128]
    } else {
        vec![64, 64 + 2, 64 + 16 + 32, 64 + 16 + 32 + 128, 64 + 2 + 32 + 128]
    }
}

/// One whole expert (gate, up, SwiGLU, down) through `xb_layer` with n_exp = 1 (host buffers in and out).
/// Returns y = D h, t x 5120.
pub fn expert_forward_host(fg: WFmt, fd: WFmt, g: &[u8], u: &[u8], d: &[u8], x: &[f32], t: usize) -> Result<Vec<f32>, CudaError> {
    let (mut ngu, mut nh, mut npd) = (0u64, 0u64, 0u64);
    unsafe { xb_layer_ws(1, t as i32, &mut ngu, &mut nh, &mut npd) };
    let dg = DevBuf::from_slice(g)?;
    let du = DevBuf::from_slice(u)?;
    let dd = DevBuf::from_slice(d)?;
    let dx = DevBuf::from_slice(x)?;
    let pgu = DevBuf::new(ngu as usize * 4)?;
    let h = DevBuf::new(nh as usize * 4)?;
    let pd = DevBuf::new(npd as usize * 4)?;
    let out = DevBuf::new(t * 5120 * 4)?;
    let mut l = crate::TokLayer { gate: [std::ptr::null(); 6], up: [std::ptr::null(); 6], down: [std::ptr::null(); 6], fmt_gu: fg.id(), fmt_down: fd.id() };
    l.gate[0] = dg.ptr();
    l.up[0] = du.ptr();
    l.down[0] = dd.ptr();
    let lp: *const crate::TokLayer = &l;
    let (vgu, vd) = (-2, -2);
    check(unsafe { xb_layer(&lp, 1, t as i32, 0, dx.ptr() as *const f32, pgu.ptr() as *mut f32, h.ptr() as *mut f32, pd.ptr() as *mut f32, out.ptr() as *mut f32, vgu, vd, std::ptr::null_mut()) })?;
    let mut y = vec![0f32; t * 5120];
    out.download(0, &mut y)?;
    Ok(y)
}

/// Sustained token benchmark through xb_layer: (ms per token equivalent, checksum of the outputs).
/// vgu / vd < 0 = direct kernel for that part.
pub fn bench_token(layers: &[crate::TokLayer], n_layers: usize, t: usize, distinct: bool, vgu: i32, vd: i32, iters: usize) -> Result<(f64, f64), CudaError> {
    let n_var = layers.len() / n_layers;
    let mut out = [0.0f64; 2];
    check(unsafe { xb_bench_token(layers.as_ptr(), n_layers as i32, n_var as i32, t as i32, distinct as i32, vgu, vd, iters as i32, out.as_mut_ptr()) })?;
    Ok((out[0], out[1]))
}
