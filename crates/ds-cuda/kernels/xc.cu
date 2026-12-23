// Work stream XC: expert kernels on a re-laid-out (lossless) copy of the weights.
// This file: diagnostics on the GGUF layout (what limits the IQ1_M lane8 kernel).
#include "dsc.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "dsq_tables.inc"
#include "xc.h"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

// ---------------------------------------------------------------------------------------------
// Tables derived from ds-quant's grids (built once on the GPU by xc_init).
//  xct_iq1m_b[i]  : IQ1S grid entry i with every byte g (-1/0/1) replaced by 8g + 128 (120/128/136)
// ---------------------------------------------------------------------------------------------
__device__ unsigned long long xct_iq1m_b[2048];
//  xct_iq1m_c[code]: code = idx11 | delta << 11 (the 12 bits GGUF keeps in qs + the qh nibble); byte j = c_j + 9 with
//                    c_j = 8 g_j + (delta ? -1 : +1), i.e. w_j = (dl / 8) * c_j exactly as ds-quant's dl * (g_j +- 1/8)
__device__ unsigned long long xct_iq1m_c[4096];
//  xct_sgn[i]: ksigns_iq2xs[i] expanded to byte masks (bit j set -> byte j = 0xFF)
__device__ unsigned long long xct_sgn[128];

__global__ void k_xc_init() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048) {
        unsigned long long g = dsq_iq1s_grid[i], o = 0;
        for (int j = 0; j < 8; ++j) {
            const int v = (int) (signed char) ((g >> (8 * j)) & 0xff);
            o |= (unsigned long long) (uint8_t) (8 * v + 128) << (8 * j);
        }
        xct_iq1m_b[i] = o;
    }
    if (i < 4096) {
        unsigned long long g = dsq_iq1s_grid[i & 2047], o = 0;
        const int s = (i >> 11) ? -1 : 1;
        for (int j = 0; j < 8; ++j) {
            const int v = (int) (signed char) ((g >> (8 * j)) & 0xff);
            o |= (unsigned long long) (uint8_t) (8 * v + s + 9) << (8 * j);
        }
        xct_iq1m_c[i] = o;
    }
    if (i < 128) {
        const unsigned s = dsq_ksigns[i];
        unsigned long long o = 0;
        for (int j = 0; j < 8; ++j)
            if ((s >> j) & 1) o |= 0xffull << (8 * j);
        xct_sgn[i] = o;
    }
}

__global__ void k_xc_init_q();
static bool g_init = false;
extern "C" int32_t dsc_xc_init(void) {
    if (g_init) return 0;
    k_xc_init<<<16, 256>>>();
    k_xc_init_q<<<16, 256>>>();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    g_init = true;
    return 0;
}

static __device__ __forceinline__ float xh2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }
static __device__ __forceinline__ int xsext(uint32_t x, int k) {
    const uint32_t sel = (uint32_t) k | (((uint32_t) k | 8) * 0x1110);
    int r;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(x), "r"(sel));
    return r;
}
// float(8388608 + byte k of x), exact
static __device__ __forceinline__ float xmagic(uint32_t x, int k) { return __int_as_float(__byte_perm(x, 0x4B000000u, 0x7650u | (uint32_t) k)); }

struct XJobs {
    DscGemvJob j[DSC_MAX_JOBS];
};

static __device__ __forceinline__ float xwarp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------------------------------------
// Diagnostic: K1's lane8 IQ1_M kernel with switches. SMT = grid table in shared memory (per CTA),
// MAGIC = byte -> float by the 2^23 trick (PRMT + FADD) instead of I2F.
// ---------------------------------------------------------------------------------------------
template <int T, int R, bool SMT, bool MAGIC>
__global__ void __launch_bounds__(256) k_diag_iq1m(XJobs jobs, int rows, int K) {
    __shared__ unsigned long long st[SMT ? 2048 : 1];
    if (SMT) {
        for (int i = threadIdx.x; i < 2048; i += 256) st[i] = MAGIC ? xct_iq1m_b[i] : dsq_iq1s_grid[i];
        __syncthreads();
    }
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * 56;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    const int g = lane, ib = g >> 2, l = g & 3;
    for (int b = 0; b < nb; ++b) {
        float w[R][8], sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < rows ? row0 + r : rows - 1;
            const uint8_t* bp = W + row * rb + (size_t) b * 56;
            const uint2 s4 = __ldg((const uint2*) (bp + 48));
            const uint32_t qs = __ldg(bp + 4 * ib + l), qh = __ldg(bp + 32 + 2 * ib + (l >> 1));
            const uint32_t s0 = s4.x & 0xffff, s1 = s4.x >> 16, s2 = s4.y & 0xffff, s3 = s4.y >> 16;
            const uint32_t d16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
            const float d = xh2f(d16);
            const uint32_t idx = qs | ((l & 1) ? ((qh << 4) & 0x700) : ((qh << 8) & 0x700));
            const bool neg = (l & 1) ? (qh & 0x80) : (qh & 0x08);
            const uint32_t scw = (ib >> 1) == 0 ? s0 : (ib >> 1) == 1 ? s1 : (ib >> 1) == 2 ? s2 : s3;
            const int sh = 6 * (ib & 1) + ((l >> 1) ? 3 : 0);
            const float dl = d * (float) (2 * (int) ((scw >> sh) & 7) + 1);
            unsigned long long grid;
            if (SMT) grid = st[idx];
            else grid = __ldg((MAGIC ? xct_iq1m_b : dsq_iq1s_grid) + idx);
            const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
            if (MAGIC) {
                const float kc = neg ? 8388737.f : 8388735.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) w[r][j] = xmagic(j < 4 ? glo : ghi, j & 3) - kc;
            } else {
                const int one = neg ? -1 : 1;
#pragma unroll
                for (int j = 0; j < 8; ++j) w[r][j] = (float) (xsext(j < 4 ? glo : ghi, j & 3) * 8 + one);
            }
            sc[r] = dl * 0.125f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = (const float4*) (jb.x + (size_t) t * K + b * 256 + lane * 8);
            const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = 0.f;
                a = fmaf(w[r][0], x0.x, a); a = fmaf(w[r][1], x0.y, a); a = fmaf(w[r][2], x0.z, a); a = fmaf(w[r][3], x0.w, a);
                a = fmaf(w[r][4], x1.x, a); a = fmaf(w[r][5], x1.y, a); a = fmaf(w[r][6], x1.z, a); a = fmaf(w[r][7], x1.w, a);
                acc[t][r] = fmaf(sc[r], a, acc[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = xwarp_sum(acc[t][r]);
            if (lane == 0 && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v;
        }
}


// Diagnostic 2: same decode (global table, magic), but the raw bytes of U blocks x R rows are loaded before any decode.
template <int T, int R, int U>
__global__ void __launch_bounds__(256) k_diag_iq1m_u(XJobs jobs, int rows, int K) {
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * 56;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    const int g = lane, ib = g >> 2, l = g & 3;
    for (int b0 = 0; b0 < nb; b0 += U) {
        uint2 s4[U][R];
        uint32_t qs[U][R], qh[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r < rows ? row0 + r : rows - 1;
                const int b = b0 + u < nb ? b0 + u : nb - 1;
                const uint8_t* bp = W + row * rb + (size_t) b * 56;
                s4[u][r] = __ldg((const uint2*) (bp + 48));
                qs[u][r] = __ldg(bp + 4 * ib + l);
                qh[u][r] = __ldg(bp + 32 + 2 * ib + (l >> 1));
            }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b0 + u >= nb) break;
            float w[R][8], sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t s0 = s4[u][r].x & 0xffff, s1 = s4[u][r].x >> 16, s2 = s4[u][r].y & 0xffff, s3 = s4[u][r].y >> 16;
                const uint32_t d16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
                const float d = xh2f(d16);
                const uint32_t q = qh[u][r];
                const uint32_t idx = qs[u][r] | ((l & 1) ? ((q << 4) & 0x700) : ((q << 8) & 0x700));
                const bool neg = (l & 1) ? (q & 0x80) : (q & 0x08);
                const uint32_t scw = (ib >> 1) == 0 ? s0 : (ib >> 1) == 1 ? s1 : (ib >> 1) == 2 ? s2 : s3;
                const int sh = 6 * (ib & 1) + ((l >> 1) ? 3 : 0);
                const float dl = d * (float) (2 * (int) ((scw >> sh) & 7) + 1);
                const unsigned long long grid = __ldg(xct_iq1m_b + idx);
                const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
                const float kc = neg ? 8388737.f : 8388735.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) w[r][j] = xmagic(j < 4 ? glo : ghi, j & 3) - kc;
                sc[r] = dl * 0.125f;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* xp = (const float4*) (jb.x + (size_t) t * K + (b0 + u) * 256 + lane * 8);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float a = 0.f;
                    a = fmaf(w[r][0], x0.x, a); a = fmaf(w[r][1], x0.y, a); a = fmaf(w[r][2], x0.z, a); a = fmaf(w[r][3], x0.w, a);
                    a = fmaf(w[r][4], x1.x, a); a = fmaf(w[r][5], x1.y, a); a = fmaf(w[r][6], x1.z, a); a = fmaf(w[r][7], x1.w, a);
                    acc[t][r] = fmaf(sc[r], a, acc[t][r]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = xwarp_sum(acc[t][r]);
            if (lane == 0 && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v;
        }
}


// Diagnostic 3 (ablations of the lane8 R2 magic kernel): NOTAB = grid entry faked from the index (no gather),
// NOX = x from registers (no x loads), LOADONLY = weight loads + an integer xor only.
template <int T, bool NOTAB, bool NOX, bool LOADONLY>
__global__ void __launch_bounds__(256) k_diag_abl(XJobs jobs, int rows, int K) {
    constexpr int R = 2;
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * 56;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
    uint32_t xr = 0;
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    const int g = lane, ib = g >> 2, l = g & 3;
    const float xc0 = 0.001f * lane, xc1 = 0.002f * lane;
    for (int b = 0; b < nb; ++b) {
        float w[R][8], sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < rows ? row0 + r : rows - 1;
            const uint8_t* bp = W + row * rb + (size_t) b * 56;
            const uint2 s4 = __ldg((const uint2*) (bp + 48));
            const uint32_t qs = __ldg(bp + 4 * ib + l), qh = __ldg(bp + 32 + 2 * ib + (l >> 1));
            if (LOADONLY) { xr ^= s4.x ^ s4.y ^ qs ^ (qh << 8); continue; }
            const uint32_t s0 = s4.x & 0xffff, s1 = s4.x >> 16, s2 = s4.y & 0xffff, s3 = s4.y >> 16;
            const uint32_t d16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
            const float d = xh2f(d16);
            const uint32_t idx = qs | ((l & 1) ? ((qh << 4) & 0x700) : ((qh << 8) & 0x700));
            const bool neg = (l & 1) ? (qh & 0x80) : (qh & 0x08);
            const uint32_t scw = (ib >> 1) == 0 ? s0 : (ib >> 1) == 1 ? s1 : (ib >> 1) == 2 ? s2 : s3;
            const int sh = 6 * (ib & 1) + ((l >> 1) ? 3 : 0);
            const float dl = d * (float) (2 * (int) ((scw >> sh) & 7) + 1);
            unsigned long long grid;
            if (NOTAB) grid = (unsigned long long) idx * 0x0001000100010001ull;
            else grid = __ldg(xct_iq1m_b + idx);
            const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
            const float kc = neg ? 8388737.f : 8388735.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) w[r][j] = xmagic(j < 4 ? glo : ghi, j & 3) - kc;
            sc[r] = dl * 0.125f;
        }
        if (LOADONLY) continue;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 x0, x1;
            if (NOX) { x0 = make_float4(xc0, xc1, xc0 + t, xc1); x1 = make_float4(xc1, xc0, xc1 * t, xc0); }
            else {
                const float4* xp = (const float4*) (jb.x + (size_t) t * K + b * 256 + lane * 8);
                x0 = __ldg(xp); x1 = __ldg(xp + 1);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = 0.f;
                a = fmaf(w[r][0], x0.x, a); a = fmaf(w[r][1], x0.y, a); a = fmaf(w[r][2], x0.z, a); a = fmaf(w[r][3], x0.w, a);
                a = fmaf(w[r][4], x1.x, a); a = fmaf(w[r][5], x1.y, a); a = fmaf(w[r][6], x1.z, a); a = fmaf(w[r][7], x1.w, a);
                acc[t][r] = fmaf(sc[r], a, acc[t][r]);
            }
        }
    }
    if (LOADONLY) acc[0][0] = (float) xr;
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = xwarp_sum(acc[t][r]);
            if (lane == 0 && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v;
        }
}

template <int T>
static cudaError_t diag_launch(int v, const XJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    dim3 grid((rows + 15) / 16, nj);
    switch (v) {
        case 0: k_diag_iq1m<T, 2, false, false><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 1: k_diag_iq1m<T, 2, false, true><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 2: k_diag_iq1m<T, 2, true, false><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 3: k_diag_iq1m<T, 2, true, true><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 4: k_diag_iq1m_u<T, 2, 2><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 5: k_diag_iq1m_u<T, 2, 4><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 6: k_diag_iq1m_u<T, 1, 4><<<dim3((rows + 7) / 8, nj), 256, 0, s>>>(ja, rows, k); break;
        case 7: k_diag_iq1m_u<T, 4, 2><<<dim3((rows + 31) / 32, nj), 256, 0, s>>>(ja, rows, k); break;
        case 8: k_diag_abl<T, true, false, false><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 9: k_diag_abl<T, false, true, false><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 10: k_diag_abl<T, true, true, false><<<grid, 256, 0, s>>>(ja, rows, k); break;
        case 11: k_diag_abl<T, false, false, true><<<grid, 256, 0, s>>>(ja, rows, k); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" int32_t dsc_xc_diag(int32_t variant, const DscGemvJob* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream) {
    CK(cudaError_t(dsc_xc_init()));
    XJobs ja;
    for (int i = 0; i < nj; ++i) ja.j[i] = jobs[i];
    cudaError_t e;
    if (t == 1) e = diag_launch<1>(variant, ja, nj, rows, k, (cudaStream_t) stream);
    else if (t == 2) e = diag_launch<2>(variant, ja, nj, rows, k, (cudaStream_t) stream);
    else if (t == 4) e = diag_launch<4>(variant, ja, nj, rows, k, (cudaStream_t) stream);
    else e = cudaErrorInvalidValue;
    if (e != cudaSuccess) return dsc_fail_(e, "dsc_xc_diag");
    return 0;
}

// ms per launch of `jpl` matrices taken in turn from a pool; fn 0 = diag(variant), 1 = K1 dsc_gemv(variant).
extern "C" int32_t dsc_xc_bench_diag(int32_t fn, int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                                     int32_t rows, int32_t k, int32_t t, int32_t jpl, int32_t n_launch, const float* x, float* y,
                                     double* out_ms) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    DscGemvJob jobs[DSC_MAX_JOBS];
    long long next = 0;
    int32_t rc = 0;
    auto one = [&]() -> int32_t {
        for (int j = 0; j < jpl; ++j) {
            jobs[j].w = (const unsigned char*) pool + (uint64_t) (next % n_mats) * mat_bytes;
            jobs[j].x = x;
            jobs[j].y = y + (size_t) j * t * rows;
            ++next;
        }
        return fn == 0 ? dsc_xc_diag(variant, jobs, jpl, rows, k, t, nullptr) : fn == 1 ? dsc_gemv(fmt, variant, jobs, jpl, rows, k, t, nullptr) : dsc_xc_gemv_gguf(fmt, variant, jobs, jpl, rows, k, t, nullptr);
    };
    for (int i = 0; i < 20 && rc == 0; ++i) rc = one();
    if (rc == 0) {
        cudaEventRecord(a);
        for (int i = 0; i < n_launch && rc == 0; ++i) rc = one();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        *out_ms = ms / n_launch;
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return rc;
}

// Instruction throughput probe: 8 independent chains x n iterations of op (0 FFMA, 1 IDP4A s32.u32, 2 IDP2A, 3 I2FP, 4 PRMT, 5 IMAD)
template <int OP>
__global__ void k_xc_probe(int n, float* out) {
    float f[8];
    int a[8];
    const int seed = threadIdx.x;
    for (int i = 0; i < 8; ++i) { f[i] = seed * 0.001f + i; a[i] = seed * 77 + i; }
    const int b = seed * 0x01020304 + 5;
    for (int it = 0; it < n; ++it) {
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (OP == 0) f[i] = fmaf(f[i], 1.0001f, 0.5f);
                else if (OP == 1) asm volatile("dp4a.s32.u32 %0, %1, %2, %0;" : "+r"(a[i]) : "r"(b ^ i), "r"(a[(i + 1) & 7]));
                else if (OP == 2) asm volatile("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(a[i]) : "r"(b ^ i), "r"(a[(i + 1) & 7]));
                else if (OP == 3) { f[i] = __uint_as_float(__float_as_uint(f[i]) ^ (uint32_t) __float2int_rz(f[i])); }
                else if (OP == 4) a[i] = __byte_perm(a[i], b, 0x7650 | (i & 3));
                else if (OP == 5) a[i] = a[i] * b + i;
                else if (OP == 6) { if (i & 1) asm volatile("dp4a.s32.u32 %0, %1, %2, %0;" : "+r"(a[i]) : "r"(b ^ i), "r"(a[(i + 2) & 7])); else a[i] = __byte_perm(a[i], b, 0x7650 | (i & 3)); }
                else if (OP == 7) { if (i & 1) asm volatile("dp4a.s32.u32 %0, %1, %2, %0;" : "+r"(a[i]) : "r"(b ^ i), "r"(a[(i + 2) & 7])); else f[i] = fmaf(f[i], 1.0001f, 0.5f); }
                else if (OP == 8) { if (i & 1) a[i] = __byte_perm(a[i], b, 0x7650 | (i & 3)); else f[i] = fmaf(f[i], 1.0001f, 0.5f); }
                else if (OP == 9) { if (i & 1) a[i] = a[i] * b + i; else a[i] = __byte_perm(a[i], b, 0x7650 | (i & 3)); }
                else if (OP == 10) { if (i & 1) a[i] = a[i] ^ (b + i) ^ (a[i] >> 3); else f[i] = fmaf(f[i], 1.0001f, 0.5f); }
                else if (OP == 11) { f[i] = __int_as_float(a[i]) ; a[i] = (int) __uint_as_float(a[i] + 1); }
            }
    }
    float s = 0;
    for (int i = 0; i < 8; ++i) s += f[i] + (float) a[i];
    if (s == 1234.5f) out[0] = s;
}

extern "C" int32_t dsc_xc_probe(int32_t op, int32_t n, double* gops) {
    float* out;
    CK(cudaMalloc(&out, 4));
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const dim3 grid(sms * 8), blk(256);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int rep = 0; rep < 2; ++rep) {
        cudaEventRecord(a);
        switch (op) {
            case 0: k_xc_probe<0><<<grid, blk>>>(n, out); break;
            case 1: k_xc_probe<1><<<grid, blk>>>(n, out); break;
            case 2: k_xc_probe<2><<<grid, blk>>>(n, out); break;
            case 3: k_xc_probe<3><<<grid, blk>>>(n, out); break;
            case 4: k_xc_probe<4><<<grid, blk>>>(n, out); break;
            case 5: k_xc_probe<5><<<grid, blk>>>(n, out); break;
            case 6: k_xc_probe<6><<<grid, blk>>>(n, out); break;
            case 7: k_xc_probe<7><<<grid, blk>>>(n, out); break;
            case 8: k_xc_probe<8><<<grid, blk>>>(n, out); break;
            case 9: k_xc_probe<9><<<grid, blk>>>(n, out); break;
            case 10: k_xc_probe<10><<<grid, blk>>>(n, out); break;
        }
        cudaEventRecord(b);
        cudaEventSynchronize(b);
    }
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    *gops = (double) grid.x * blk.x * n * 32 / (ms * 1e-3) / 1e9;
    cudaFree(out);
    CK(cudaGetLastError());
    return 0;
}

#include "xc_h16.h"
#include "xc_q.h"
#include "xc_tok.h"
