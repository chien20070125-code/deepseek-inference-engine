//! cuBLAS prefill benchmark sanity (only with `--features cublas`; needs cublas64_13.dll on PATH).
#![cfg(feature = "cublas")]
use ds_cuda::{synth, DqFmt, WFmt};

#[test]
fn prefill_gemm_matches_an_f64_dot_of_the_decoded_weights() {
    let (gu, dn) = (2304 * WFmt::IQ2XXS.row_bytes(5120), 5120 * WFmt::IQ2XXS.row_bytes(2304));
    let mut experts = Vec::new();
    for e in 0..2u64 {
        experts.extend(synth::matrix(WFmt::IQ2XXS, 2304, 5120, 10 + e));
        experts.extend(synth::matrix(WFmt::IQ2XXS, 2304, 5120, 20 + e));
        experts.extend(synth::matrix(WFmt::IQ2XXS, 5120, 2304, 30 + e));
    }
    for overlap in [false, true] {
        let r = ds_cuda::bench_prefill(&experts, gu, dn, DqFmt::IQ2XXS, DqFmt::IQ2XXS, 2, 64, overlap, false, false, 2).unwrap();
        assert!(r.max_rel_err < 1e-3, "{r:?}");
        assert!(r.decode_ms > 0.0 && r.gemm_ms > 0.0 && r.e2e_ms > 0.0, "{r:?}");
    }
}
