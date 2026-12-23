// Work stream XC (re-laid-out expert weights): C ABI used by crates/ds-cuda/src/xc.rs.
#pragma once
#include "dsc.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t dsc_xc_init(void);
int32_t dsc_xc_diag(int32_t variant, const DscGemvJob* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream);
int32_t dsc_xc_gemv_gguf(int32_t fmt, int32_t r, const DscGemvJob* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream);
int32_t dsc_xc_xq(const float* x, int32_t k, int32_t t, uint64_t ldx, void* xq, int32_t ns, void* stream);
uint64_t dsc_xc_xq_row_bytes(int32_t k, int32_t ns);
int32_t dsc_xc_gemv_q(int32_t fmt, int32_t r, int32_t ns, int32_t mode, const void* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream);
int32_t dsc_xc_bench_q(int32_t fmt, int32_t r, int32_t ns, int32_t mode, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                       int32_t rows, int32_t k, int32_t t, int32_t jpl, int32_t n_launch, const void* xq, float* y, double* out_ms);
int32_t dsc_xc_bench_diag(int32_t fn, int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                          int32_t rows, int32_t k, int32_t t, int32_t jpl, int32_t n_launch, const float* x, float* y, double* out_ms);

#ifdef __cplusplus
}
#endif
