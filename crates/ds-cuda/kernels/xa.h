// C ABI of the "xa" expert kernels: GGUF bytes in place, direct decode on the tensor cores.
// Weights (IQ1_M / IQ2_XXS / IQ2_XS) are decoded to int8 codes through small tables in shared memory and multiplied with the input
// vector in int8 mma.sync; the input vector is turned into 4 signed base-256 digit planes (32-bit fixed point per 256 values).
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define XA_MAXJ 64
typedef struct XaGuJob {
    const void* gate;  // gate matrix, rows x K (GGUF layout)
    const void* up;    // up matrix
    int32_t xr;        // first input row (NT consecutive rows xr .. xr+NT-1 of x are used)
    int32_t pad;
    float* h;          // output: NT x rows floats, h[t][i] = silu(gate_i . x_t) * (up_i . x_t)
    const void* pf;    // optional: a region (the expert's down matrix) the kernel asks the L2 cache to load while it works; NULL = none
    uint64_t pf_bytes;
} XaGuJob;

typedef struct XaDownJob {
    const void* w;     // down matrix, rows x K
    int32_t hr;        // first input row of h (NT consecutive rows)
    int32_t pad;
    float* y;          // output: NT x rows floats
} XaDownJob;

int32_t xa_init(void);
// Gate+up+SwiGLU of njobs experts. fmt = ggml type id of gate and up. nt = 1 or 2 input rows per job (shared experts).
// x: nx x K floats (16-byte aligned). K multiple of 256, rows any.
int32_t xa_gu(int32_t fmt, const XaGuJob* jobs, int32_t njobs, int32_t nt, int32_t rows, int32_t k, const float* x, int32_t nx, void* stream);
// Down projection of njobs experts: y[t][i] = w_i . hin[hr + t].
int32_t xa_down(int32_t fmt, const XaDownJob* jobs, int32_t njobs, int32_t nt, int32_t rows, int32_t k, const float* hin, int32_t nh, void* stream);

// Pool benchmark: ms per launch of xa_gu over jobs_per_launch jobs taken in turn from n_mats pairs of matrices (pool: pair i at i*2*mat_bytes).

#ifdef __cplusplus
}
#endif
