//! Thin FFI layer over the CUDA kernels in `kernels/` (compiled by build.rs with nvcc).

use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
struct RawDeviceInfo {
    name: [c_char; 128],
    total_bytes: u64,
    free_bytes: u64,
    cc_major: i32,
    cc_minor: i32,
}

extern "C" {
    fn dsc_last_error() -> *const c_char;
    fn dsc_device_count(out: *mut i32) -> i32;
    fn dsc_device_info(device: i32, out: *mut RawDeviceInfo) -> i32;
    fn dsc_selftest_saxpy(device: i32, n: i32, a: f32, x: *const f32, y: *mut f32) -> i32;
    fn dsc_bench_copy(device: i32, total_bytes: u64, block_bytes: u64, pinned: i32, streams: i32, iters: i32, dir: i32, out_gbps: *mut f64) -> i32;
    fn dsc_bench_pin(device: i32, total_bytes: u64, alloc_sec: *mut f64, touch_sec: *mut f64, free_sec: *mut f64) -> i32;
}

/// A CUDA call that failed: the code and the text from the kernel library.
#[derive(Debug, Clone)]
pub struct CudaError {
    pub code: i32,
    pub text: String,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA error {}: {}", self.code, self.text)
    }
}
impl std::error::Error for CudaError {}

fn check(code: i32) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    let text = unsafe { CStr::from_ptr(dsc_last_error()) }.to_string_lossy().into_owned();
    Err(CudaError { code, text })
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
    pub cc_major: i32,
    pub cc_minor: i32,
}

pub fn device_count() -> Result<i32, CudaError> {
    let mut n = 0;
    check(unsafe { dsc_device_count(&mut n) })?;
    Ok(n)
}

pub fn device_info(device: i32) -> Result<DeviceInfo, CudaError> {
    let mut raw = std::mem::MaybeUninit::<RawDeviceInfo>::zeroed();
    check(unsafe { dsc_device_info(device, raw.as_mut_ptr()) })?;
    let raw = unsafe { raw.assume_init() };
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }.to_string_lossy().into_owned();
    Ok(DeviceInfo { name, total_mib: raw.total_bytes >> 20, free_mib: raw.free_bytes >> 20, cc_major: raw.cc_major, cc_minor: raw.cc_minor })
}

/// y = a * x + y computed on the GPU. Only proves that Rust -> nvcc -> GPU works end to end.
pub fn selftest_saxpy(device: i32, a: f32, x: &[f32], y: &mut [f32]) -> Result<(), CudaError> {
    assert_eq!(x.len(), y.len());
    check(unsafe { dsc_selftest_saxpy(device, x.len() as i32, a, x.as_ptr(), y.as_mut_ptr()) })
}

/// Direction of a host/device copy measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyDir {
    HostToDevice,
    DeviceToHost,
}

/// Measures the copy rate between host RAM and the GPU in GB/s (1e9 bytes), best of `iters` passes.
pub fn bench_copy(device: i32, total_bytes: u64, block_bytes: u64, pinned: bool, streams: i32, iters: i32, dir: CopyDir) -> Result<f64, CudaError> {
    let mut gbps = 0.0f64;
    let d = if dir == CopyDir::HostToDevice { 0 } else { 1 };
    check(unsafe { dsc_bench_copy(device, total_bytes, block_bytes, pinned as i32, streams, iters, d, &mut gbps) })?;
    Ok(gbps)
}

/// Page-locks `total_bytes` of RAM, touches it and frees it; returns (alloc, touch, free) seconds.
pub fn bench_pin(device: i32, total_bytes: u64) -> Result<(f64, f64, f64), CudaError> {
    let (mut a, mut t, mut f) = (0.0f64, 0.0f64, 0.0f64);
    check(unsafe { dsc_bench_pin(device, total_bytes, &mut a, &mut t, &mut f) })?;
    Ok((a, t, f))
}

pub mod dequant;
pub mod k1;
pub use dequant::*;
pub use k1::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saxpy_runs_on_gpu() {
        let n = 100_003;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let mut y: Vec<f32> = (0..n).map(|i| 1.0 - i as f32).collect();
        let want: Vec<f32> = x.iter().zip(&y).map(|(x, y)| 3.0 * x + y).collect();
        selftest_saxpy(0, 3.0, &x, &mut y).unwrap();
        assert_eq!(y, want);
    }

    #[test]
    fn device_is_visible() {
        assert!(device_count().unwrap() >= 1);
        let d = device_info(0).unwrap();
        assert!(d.total_mib > 1000, "{d:?}");
    }
}

pub mod xa; // expert kernels, direct decode, GGUF bytes in place
pub mod xb; // expert kernels, partial-sum tables, GGUF bytes in place
pub mod xc; // expert kernels on a re-laid-out (lossless) copy of the weights
pub mod xs; // the experts of a window, each read once (kernels/xs.cu)
pub mod chain; // the small kernels of a decode window (attention, indexer, router, ...)
pub mod dram; // D4: page-locked arena, CPU readers and uploads together
pub mod layer; // one real trunk layer on the GPU (kernels/layer.cu)

// Packed KV memory rows (kernels/pack.h, pack.cu): pack / unpack and accessors.
pub mod pack;

// The picture encoder (kernels/vision.cu).
pub mod vision;
pub mod dspark; // the DSpark drafter (kernels/dspark.cu)
pub mod read; // bulk reader, dense half: a block without its routed experts for many prompt rows (kernels/read_attn.cu)
pub mod read_moe; // bulk reader, expert half: the routed experts of a layer over many rows (kernels/read_moe.cu)
pub mod stage; // a stage of the trunk as one CUDA graph (kernels/stage.cu)
pub mod short; // the output head in 2 bits beside the exact one (kernels/short.cu)
pub mod likely; // the exact one for many rows at a time (kernels/likely.cu)
pub mod comp; // compressor and indexer of that layer (kernels/comp.cu)
