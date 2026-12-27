//! The routed experts of a window, each read once however many of its rows want it (kernels/xs.cu).

use crate::{check, CudaError, WFmt};
use std::ffi::c_void;

/// Rows a launch can take.
pub const ROWS: usize = 4;

/// XsArgs of kernels/xs.h: all addresses are in VRAM.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Args {
    pub blob: *const *const c_void,
    pub up_off: u32,
    pub down_off: u32,
    pub x: *const f32,
    pub act: *mut f32,
    pub out: *mut f32,
    pub t: i32,
    pub fe: i32,
    pub lim: f32,
    pub turn: *mut u32,
}

/// The hidden values `act` of the experts `a.blob`, whose gate and up have the format `fmt`.
///
/// # Safety
/// The addresses of `a`, and those that lie at `a.blob`, are as kernels/xs.h wants them until the work is done.
pub unsafe fn gu(fmt: WFmt, a: &Args) -> Result<(), CudaError> {
    check(xs_gu(fmt.id(), a, std::ptr::null_mut()))
}

/// Their results `out` from these.
///
/// # Safety
/// As for [`gu`].
pub unsafe fn down(fmt: WFmt, a: &Args) -> Result<(), CudaError> {
    check(xs_down(fmt.id(), a, std::ptr::null_mut()))
}

/// The experts of one layer for [`bench`]: `blob[t][k]` = the k-th of row t (gate at 0), null = not in VRAM.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step {
    pub fmt_gu: i32,
    pub fmt_down: i32,
    pub fe: i32,
    pub up_off: u32,
    pub down_off: u32,
    pub pad: u32,
    pub blob: [[*const c_void; 6]; 8],
}

/// How [`bench`] computes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    /// A group of matrices for every row.
    Rows = 0,
    /// Every expert once.
    Once = 1,
    /// As `Once`, but the weights are only brought, not used.
    Copies = 2,
}

extern "C" {
    fn xs_gu(fmt: i32, a: *const Args, stream: *mut c_void) -> i32;
    fn xs_down(fmt: i32, a: *const Args, stream: *mut c_void) -> i32;
    fn xs_bench(steps: *const Step, n: i32, t: i32, what: i32, how: i32, reps: i32, x: *const f32, ms: *mut f64, out: *mut f32) -> i32;
}

/// GPU ms for the experts of `steps`, one after another, `reps` times (0: only their values), for `t` rows `x` (t x 5120). `what`: 1 = gate and up, 2 = the hidden values
/// (of `How::Rows`), 4 = down, or a sum of these. `out`: the experts' results of the last step (t x 6 x 5120; those that are not in VRAM have no meaning).
pub fn bench(steps: &[Step], t: usize, what: i32, how: How, reps: usize, x: &[f32], out: Option<&mut [f32]>) -> Result<f64, CudaError> {
    assert!(x.len() >= t * 5120 && out.as_ref().is_none_or(|o| o.len() >= t * 6 * 5120));
    let mut ms = 0.0;
    // SAFETY: lengths checked above; the blobs are the caller's.
    check(unsafe { xs_bench(steps.as_ptr(), steps.len() as i32, t as i32, what, how as i32, reps as i32, x.as_ptr(), &mut ms, out.map_or(std::ptr::null_mut(), |o| o.as_mut_ptr())) })?;
    Ok(ms)
}
