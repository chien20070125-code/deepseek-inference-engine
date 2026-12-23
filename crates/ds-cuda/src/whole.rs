//! The end of the trunk on the GPU: the final norm and the output matrix (kernels/whole.cu). A child module of layer.rs.

use super::TMAX;
use crate::{check, DevBuf, HostBuf, WFmt};
use std::ffi::c_void;
use std::sync::Arc;

extern "C" {
    fn dse_head(v: *const f32, t: i32, norm: *const f32, w: *const c_void, fmt: i32, rows: i32, eps: f32, x: *mut f32, logits: *mut f32) -> i32;
}

const D: usize = 5120;

/// The final norm and the output matrix.
pub struct Head {
    w: Arc<DevBuf>,
    norm: DevBuf,
    v: DevBuf,
    x: DevBuf,
    logits: DevBuf,
    out: HostBuf,
    fmt: i32,
    rows: usize,
    eps: f32,
}

impl Head {
    /// `w`: GGUF bytes of output.weight (`rows` x 5120, ggml type `fmt`, one of the dsc_gemv formats); `norm`: output_norm.
    pub fn new(w: &[u8], fmt: u32, rows: usize, norm: &[f32], eps: f32) -> Result<Head, String> {
        let wf = WFmt::from_ggml(fmt).ok_or_else(|| format!("output.weight: ggml type {fmt} has no GEMV kernel"))?;
        if norm.len() != D || w.len() != rows * wf.row_bytes(D) {
            return Err(format!("output.weight / output_norm: unexpected size ({} bytes for {rows} rows, {} norm values)", w.len(), norm.len()));
        }
        let e = |e: crate::CudaError| e.to_string();
        Ok(Head {
            w: Arc::new(DevBuf::from_slice(w).map_err(e)?),
            norm: DevBuf::from_slice(norm).map_err(e)?,
            v: DevBuf::new(TMAX * D * 4).map_err(e)?,
            x: DevBuf::new(TMAX * D * 4).map_err(e)?,
            logits: DevBuf::new(TMAX * rows * 4).map_err(e)?,
            out: HostBuf::new(TMAX * rows * 4).map_err(e)?,
            fmt: fmt as i32,
            rows,
            eps,
        })
    }

    /// The output matrix on the GPU (the drafter reads it too).
    pub fn matrix(&self) -> Arc<DevBuf> {
        self.w.clone()
    }

    /// Logits per row.
    pub fn vocab(&self) -> usize {
        self.rows
    }

    /// Logits (t x vocab) of the rows `v` (t x 5120, t <= 8) that leave the trunk.
    pub fn run(&mut self, v: &[f32]) -> Result<&[f32], String> {
        let t = v.len() / D;
        if t == 0 || t > TMAX || v.len() % D != 0 {
            return Err(format!("head: {} values", v.len()));
        }
        let e = |e: crate::CudaError| e.to_string();
        self.v.upload(0, v).map_err(e)?;
        // SAFETY: every buffer has room for TMAX rows.
        check(unsafe { dse_head(self.v.ptr() as _, t as i32, self.norm.ptr() as _, self.w.ptr(), self.fmt, self.rows as i32, self.eps, self.x.ptr() as _, self.logits.ptr() as _) }).map_err(e)?;
        let n = t * self.rows;
        self.logits.download(0, &mut self.out.as_mut_slice()[..n * 4]).map_err(e)?;
        // SAFETY: page-locked memory is page-aligned and holds n floats.
        Ok(unsafe { std::slice::from_raw_parts(self.out.as_mut_slice().as_ptr() as *const f32, n) })
    }
}
