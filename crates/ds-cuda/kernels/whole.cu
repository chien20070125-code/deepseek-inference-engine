// The end of the trunk: final norm and output matrix, eager calls on the default stream.
#include "dsc.h"
#include <cuda_runtime.h>
#include <cmath>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
constexpr int D = 5120;

// x = v / rms(v) * norm, one row per block (1024 threads, 5 values each), as ds-ref: f64 sum of squares, fixed reduction order.
__global__ void k_head_norm(const float* __restrict__ v, const float* __restrict__ norm, float* __restrict__ x, float eps) {
    __shared__ double sm[32];
    v += (size_t) blockIdx.x * D;
    x += (size_t) blockIdx.x * D;
    double q = 0.0;
    for (int i = threadIdx.x; i < D; i += 1024) q += (double) v[i] * v[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = q;
    __syncthreads();
    double t = 0.0;
    for (int i = 0; i < 32; ++i) t += sm[i];
    const double r = 1.0 / sqrt(t / D + (double) eps);
    for (int i = threadIdx.x; i < D; i += 1024) x[i] = (float) ((double) v[i] * r) * norm[i];
}
}  // namespace

// v: t x 5120 rows leaving the trunk; w: output.weight (rows x 5120, a dsc_gemv format). x and logits: room for 4 rows when t = 3
// (four rows in one pass over the matrix are faster than two and one).
extern "C" int32_t dse_head(const float* v, int32_t t, const float* norm, const void* w, int32_t fmt, int32_t rows, float eps, float* x, float* logits) {
    k_head_norm<<<t, 1024>>>(v, norm, x, eps);
    CK(cudaGetLastError());
    DscGemvJob j = {w, x, logits};
    return dsc_gemv(fmt, -1, &j, 1, rows, D, t, nullptr);
}
