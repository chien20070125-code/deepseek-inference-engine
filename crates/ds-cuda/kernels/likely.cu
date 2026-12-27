// The end of the trunk for many rows at a time: the final norm, the output matrix in fp16 on the tensor cores (blas.h), and of every row's logits the largest ones and the logarithm of the sum of all exponentials.
#include "blas.h"
#include "dsc.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = 5120, TOP = 64;

// x = v / rms(v) * norm, the sum of squares as in k_head_norm (whole.cu); v is fp16 times the row's scale. Grid rows, block 1024.
__global__ void k_norm_half(const __half* __restrict__ v, const float* __restrict__ scale, const float* __restrict__ norm, __half* __restrict__ x, float eps) {
    __shared__ double sm[32];
    v += (size_t) blockIdx.x * D;
    x += (size_t) blockIdx.x * D;
    const float s = scale[blockIdx.x];
    float a[D / 1024];
    double q = 0.0;
#pragma unroll
    for (int j = 0; j < D / 1024; ++j) {
        a[j] = __half2float(v[threadIdx.x + j * 1024]) * s;
        q += (double) a[j] * a[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = q;
    __syncthreads();
    double t = 0.0;
    for (int i = 0; i < 32; ++i) t += sm[i];
    const double r = 1.0 / sqrt(t / D + (double) eps);
#pragma unroll
    for (int j = 0; j < D / 1024; ++j) x[threadIdx.x + j * 1024] = __float2half_rn((float) ((double) a[j] * r) * norm[threadIdx.x + j * 1024]);
}

constexpr int TH = 512, BINS = 2048, ROOM = 1024;

// The TOP largest of the n logits of a row, the largest first (of equal ones the one with the lower id), and all = ln(sum exp(logit)). The values are counted by their distance from the largest, in BINS equal
// steps down to the least one; then those in the bins down to the one of the TOP-th are ranked. all is NaN if these are more than ROOM. Grid rows, block TH.
__global__ void k_likely(const float* __restrict__ logits, int n, uint32_t* __restrict__ id, float* __restrict__ val, float* __restrict__ all) {
    __shared__ int hist[BINS], count, last;
    __shared__ float v[ROOM], fm[2][TH / 32];
    __shared__ int at[ROOM];
    __shared__ double dm[TH / 32];
    const float* l = logits + (size_t) blockIdx.x * n;
    const int tid = threadIdx.x;
    float m = -INFINITY, least = INFINITY;
    for (int i = tid; i < n; i += TH) {
        m = fmaxf(m, l[i]);
        least = fminf(least, l[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        least = fminf(least, __shfl_xor_sync(0xffffffffu, least, o));
    }
    if ((tid & 31) == 0) {
        fm[0][tid >> 5] = m;
        fm[1][tid >> 5] = least;
    }
    for (int b = tid; b < BINS; b += TH) hist[b] = 0;
    count = 0;
    __syncthreads();
    for (int i = 0; i < TH / 32; ++i) {
        m = fmaxf(m, fm[0][i]);
        least = fminf(least, fm[1][i]);
    }
    const float steps = m > least ? (BINS - 1) / (m - least) : 0.f;
    const auto bin = [=](float x) { return min((int) ((m - x) * steps), BINS - 1); };
    double s = 0.0;
    for (int i = tid; i < n; i += TH) {
        s += (double) expf(l[i] - m);
        atomicAdd(&hist[bin(l[i])], 1);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) dm[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        int b = 0;
        for (int c = hist[0]; c < TOP && b < BINS - 1; c += hist[b]) ++b;
        last = b;
    }
    __syncthreads();
    for (int i = tid; i < n; i += TH)
        if (bin(l[i]) <= last) {
            const int k = atomicAdd(&count, 1);
            if (k < ROOM) {
                v[k] = l[i];
                at[k] = i;
            }
        }
    __syncthreads();
    const int c = min(count, ROOM);
    for (int j = tid; j < c; j += TH) {
        int rank = 0;
        for (int k = 0; k < c; ++k) rank += v[k] > v[j] || (v[k] == v[j] && at[k] < at[j]);
        if (rank >= TOP) continue;
        id[(size_t) blockIdx.x * TOP + rank] = at[j];
        val[(size_t) blockIdx.x * TOP + rank] = v[j];
    }
    if (tid) return;
    s = 0.0;
    for (int i = 0; i < TH / 32; ++i) s += dm[i];
    all[blockIdx.x] = count > ROOM ? NAN : (float) ((double) m + log(s));
}
}  // namespace

// v: t rows of 5120 that leave the trunk, fp16 with a scale each; w: the output matrix, n x 5120 fp16. Room for t rows: x (fp16), logits, id and val (64 a row), all.
extern "C" int32_t dsk_likely(const uint16_t* v, const float* scale, int32_t t, const float* norm, const uint16_t* w, int32_t n, float eps, uint16_t* x, float* logits, uint32_t* id, float* val, float* all) {
    k_norm_half<<<t, 1024>>>((const __half*) v, scale, norm, (__half*) x, eps);
    CK(cudaGetLastError());
    CKD(dsc_gemm({n, D, t, w, x, D, logits, n, 1, 0, 0, 0, false, true}, nullptr));
    k_likely<<<t, TH>>>(logits, n, id, val, all);
    CK(cudaGetLastError());
    return 0;
}
