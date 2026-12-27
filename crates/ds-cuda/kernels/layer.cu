// One real trunk block on the GPU (see layer.h for what is covered). Written for correctness first:
// simple kernels, f32 arithmetic, fixed reduction order (results are the same from run to run). The weight products use
// the existing kernels: dsc_gemv (gemv.cu) for Q5_K / IQ, xb_gemv (xb_tab.cu, partial-sum tables) for the routed experts
// where xb_pick chooses a table kernel; Q8_0, F32 and BF16 products are small kernels here.
#include "dsc.h"
#include "xb.h"
#include "layer.h"
#include "comp.h"
#include "trunk.h"
#include "xs.h"
#include "pdl.h"
#include "stage.h"
#include "await.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = 5120, HC = 4, HD = 512, NH = 64, QL = 1280, QB = NH * HD, OL = 1024, OG = 8, OGIN = QB / OG;
constexpr int NE = 384, KE = 6, FF = 2304, WIN = 128, MIX = 24, RD = 64, NF = RD / 2;
constexpr int EG_ROWS = 24, EG_DIM = 256, EG_IN = EG_ROWS * EG_DIM, EG_OUT = (HC + 1) * D;
constexpr int MIX_SPLIT = 16, MIX_CH = HC * D / MIX_SPLIT;  // 1280 values per block
constexpr int NCH_MAX = 20;                                  // most partial chunks of an xb table kernel (xb_layer_ws)
constexpr int TM = DSL_TMAX;

constexpr int F_F32 = 0, F_Q8_0 = 8, F_BF16 = 30, F_IQ4_NL = 20;
#include "dsq_tables.inc"  // dsq_kv_iq4nl

// Storage of the window KV rows: one block of `rows` rows (PK_FP8 of pack.h) per seat, position p in row p & mask.
struct WinLayout {
    int rows, mask;
};
static_assert(DSL_TMAX == DSP_TMAX && DSP_MAX_TOPK == 512, "layer.h and comp.h disagree");
__device__ __forceinline__ uint8_t* win_row(uint8_t* win, WinLayout wl, int seat, int pos) { return win + ((size_t) seat * wl.rows + (pos & wl.mask)) * PK_FP8_ROW; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Sum over the block (blockDim multiple of 32), fixed order; every thread gets the result.
__device__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sm[i];
    __syncthreads();
    return r;
}
__device__ double block_sum_d(double v, double* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    double r = 0.0;
    for (int i = 0; i < nw; ++i) r += sm[i];
    __syncthreads();
    return r;
}

// 2^ceil(log2 v) for v > 0, exact (ops.rs pow2_ceil).
__device__ __forceinline__ float pow2_ceil(float v) {
    int e;
    const float m = frexpf(v, &e);  // v = m 2^e, m in [0.5, 1)
    return m == 0.5f ? ldexpf(1.f, e - 1) : ldexpf(1.f, e);
}
// E4M3 round to nearest even with saturation at 448 (ops.rs e4m3_round; inputs already clamped).
__device__ __forceinline__ float e4m3(float x) {
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(h));
}
// Rotate pair (a, b) by pos * f (f32 angle as ds-ref, sin / cos in f64).
__device__ __forceinline__ void rope_pair(float& a, float& b, int pos, float f, bool inverse) {
    const float ang = (float) pos * f;
    double s, c;
    sincos((double) ang, &s, &c);
    if (inverse) s = -s;
    const double x = a, y = b;
    a = (float) (x * c - y * s);
    b = (float) (x * s + y * c);
}

// ---------------------------------------------------------------- small products (Q8_0 / F32 / BF16), warp per row
// y[t][row] = W[row] . x[t], W rows x k.
template <int FMT>
__global__ void k_mv(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int T) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= rows) return;
    float acc[TM] = {};
    if (FMT == F_Q8_0) {
        const uint8_t* row = (const uint8_t*) w + (size_t) warp * (k / 32) * 34;
        for (int b = lane; b < k / 32; b += 32) {
            const uint8_t* blk = row + (size_t) b * 34;
            const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
            for (int tt = 0; tt < T; ++tt) {
                const float* xv = x + (size_t) tt * k + b * 32;
                float s = 0.f;
#pragma unroll 8
                for (int i = 0; i < 32; ++i) s += (d * (float) (int8_t) blk[2 + i]) * xv[i];
                acc[tt] += s;
            }
        }
    } else if (FMT == F_F32) {
        const float4* row = (const float4*) ((const float*) w + (size_t) warp * k);
        for (int i = lane; i < k / 4; i += 32) {
            const float4 v = row[i];
            for (int tt = 0; tt < T; ++tt) {
                const float4 xv = ((const float4*) (x + (size_t) tt * k))[i];
                acc[tt] += v.x * xv.x + v.y * xv.y + v.z * xv.z + v.w * xv.w;
            }
        }
    } else {  // BF16
        const __nv_bfloat162* row = (const __nv_bfloat162*) ((const __nv_bfloat16*) w + (size_t) warp * k);
        for (int i = lane; i < k / 2; i += 32) {
            const float2 v = __bfloat1622float2(row[i]);
            for (int tt = 0; tt < T; ++tt) {
                const float2 xv = ((const float2*) (x + (size_t) tt * k))[i];
                acc[tt] += v.x * xv.x + v.y * xv.y;
            }
        }
    }
    for (int tt = 0; tt < T; ++tt) {
        const float s = warp_sum(acc[tt]);
        if (lane == 0) y[(size_t) tt * rows + warp] = s;
    }
}

// Any supported format: Q5_K / IQ through dsc_gemv, the rest here.
int32_t matvec(int fmt, const void* w, const float* x, float* y, int rows, int k, int T, cudaStream_t s) {
    if (fmt == DSC_Q5_K || fmt == DSC_Q4_K || fmt == DSC_IQ2_XXS || fmt == DSC_IQ2_XS || fmt == DSC_IQ1_M) {
        DscGemvJob j = {w, x, y};
        return dsc_gemv(fmt, -1, &j, 1, rows, k, T, s);
    }
    const int threads = 256, grid = (rows * 32 + threads - 1) / threads;
    if (fmt == F_Q8_0) k_mv<F_Q8_0><<<grid, threads, 0, s>>>(w, x, y, rows, k, T);
    else if (fmt == F_F32) k_mv<F_F32><<<grid, threads, 0, s>>>(w, x, y, rows, k, T);
    else if (fmt == F_BF16) k_mv<F_BF16><<<grid, threads, 0, s>>>(w, x, y, rows, k, T);
    else return dsc_fail_(cudaErrorInvalidValue, "layer matvec: weight format not supported");
    CK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- hyper-connections
// Partial dots of the 24 mix rows with the 20480 streams, and the partial sum of squares.
// grid (24, MIX_SPLIT), block 256; part[t][m][split], sq[t][split] (written by m == 0).
template <int FMT>
__global__ void k_hc_dots(const void* __restrict__ fn, const float* __restrict__ h, float* __restrict__ part, float* __restrict__ sq, int T) {
    __shared__ float sm[32];
    const int m = blockIdx.x, sp = blockIdx.y;
    const int i0 = sp * MIX_CH;
    for (int tt = 0; tt < T; ++tt) {
        const float* hv = h + (size_t) tt * HC * D;
        float a = 0.f, q = 0.f;
        for (int i = i0 + threadIdx.x; i < i0 + MIX_CH; i += blockDim.x) {
            const float wv = FMT == F_F32 ? ((const float*) fn)[(size_t) m * HC * D + i]
                                          : __bfloat162float(((const __nv_bfloat16*) fn)[(size_t) m * HC * D + i]);
            a += wv * hv[i];
            q += hv[i] * hv[i];
        }
        a = block_sum(a, sm);
        if (m == 0) q = block_sum(q, sm);
        if (threadIdx.x == 0) {
            part[((size_t) tt * MIX + m) * MIX_SPLIT + sp] = a;
            if (m == 0) sq[tt * MIX_SPLIT + sp] = q;
        }
    }
}

// pre / post / comb from the 24 mixes (ops.rs hc_split), one thread per row.
__global__ void k_hc_split(const float* __restrict__ part, const float* __restrict__ sq, const float* __restrict__ scale,
                           const float* __restrict__ base, float* __restrict__ mix_out, int T, float eps, float hc_eps, int iters) {
    const int tt = threadIdx.x;
    if (tt >= T) return;
    float ss = 0.f;
    for (int i = 0; i < MIX_SPLIT; ++i) ss += sq[tt * MIX_SPLIT + i];
    const double r = 1.0 / sqrt((double) ss / (HC * D) + (double) eps);
    float mix[MIX];
    for (int m = 0; m < MIX; ++m) {
        float a = 0.f;
        for (int i = 0; i < MIX_SPLIT; ++i) a += part[((size_t) tt * MIX + m) * MIX_SPLIT + i];
        mix[m] = (float) ((double) a * r);
    }
    float* o = mix_out + tt * MIX;
    for (int s = 0; s < HC; ++s) {
        o[s] = 1.f / (1.f + expf(-(mix[s] * scale[0] + base[s]))) + hc_eps;
        o[HC + s] = 2.f / (1.f + expf(-(mix[HC + s] * scale[1] + base[HC + s])));
    }
    float c[HC * HC];
    for (int j = 0; j < HC; ++j) {
        float row[HC], m = -INFINITY;
        for (int k = 0; k < HC; ++k) {
            row[k] = mix[2 * HC + j * HC + k] * scale[2] + base[2 * HC + j * HC + k];
            m = fmaxf(m, row[k]);
        }
        float e[HC], s = 0.f;
        for (int k = 0; k < HC; ++k) { e[k] = expf(row[k] - m); s += e[k]; }
        for (int k = 0; k < HC; ++k) c[j * HC + k] = e[k] / s + hc_eps;
    }
    auto col_norm = [&]() {
        for (int k = 0; k < HC; ++k) {
            float s = 0.f;
            for (int j = 0; j < HC; ++j) s += c[j * HC + k];
            for (int j = 0; j < HC; ++j) c[j * HC + k] /= s + hc_eps;
        }
    };
    auto row_norm = [&]() {
        for (int j = 0; j < HC; ++j) {
            float s = 0.f;
            for (int k = 0; k < HC; ++k) s += c[j * HC + k];
            for (int k = 0; k < HC; ++k) c[j * HC + k] /= s + hc_eps;
        }
    };
    col_norm();
    for (int it = 1; it < iters; ++it) { row_norm(); col_norm(); }
    for (int i = 0; i < HC * HC; ++i) o[2 * HC + i] = c[i];
}

// x[t] = rms(sum_s w[t][s] h[t][s], norm); w = pre (stride wstride per row). grid T, block 1024. xh: NULL, or page-locked host
// memory that gets the same values (for the experts the CPU computes); the fence makes them visible to the host before anything a
// later kernel writes.
__global__ void k_premix_norm(const float* __restrict__ h, const float* __restrict__ w, int wstride, const float* __restrict__ norm,
                              float* __restrict__ x, float* __restrict__ xh, float eps) {
    __shared__ double smd[32];
    const int tt = blockIdx.x;
    const float* hv = h + (size_t) tt * HC * D;
    const float* wv = w + tt * wstride;
    float v[5];
    double q = 0.0;
    for (int j = 0; j < 5; ++j) {
        const int i = threadIdx.x + j * 1024;
        float a = 0.f;
        for (int s = 0; s < HC; ++s) a += wv[s] * hv[s * D + i];
        v[j] = a;
        q += (double) a * a;
    }
    q = block_sum_d(q, smd);
    const double r = 1.0 / sqrt(q / D + (double) eps);
    for (int j = 0; j < 5; ++j) {
        const int i = threadIdx.x + j * 1024;
        x[(size_t) tt * D + i] = (float) ((double) v[j] * r) * norm[i];
        if (xh) xh[(size_t) tt * D + i] = (float) ((double) v[j] * r) * norm[i];
    }
    if (xh) __threadfence_system();
}

// out[t][k][e] = post[k] y[t][e] + sum_j comb[j][k] res[t][j][e]. grid (D/256, T), block 256.
__global__ void k_hc_post(const float* __restrict__ y, const float* __restrict__ res, const float* __restrict__ mix, float* __restrict__ out) {
    const int tt = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    const float* m = mix + tt * MIX;
    const float yv = y[(size_t) tt * D + e];
    float r[HC];
    for (int j = 0; j < HC; ++j) r[j] = res[((size_t) tt * HC + j) * D + e];
    for (int k = 0; k < HC; ++k) {
        float a = m[HC + k] * yv;
        for (int j = 0; j < HC; ++j) a += m[2 * HC + j * HC + k] * r[j];
        out[((size_t) tt * HC + k) * D + e] = a;
    }
}

// IQ4_NL rows (EG_ROWS per token, 1024 bytes apart) to f32: a block per row, a thread per value. If they come while the graph runs, every block
// waits for the last one.
__global__ void k_engram_rows(const uint8_t* rows, DslAwait come, float* __restrict__ e) {
    constexpr int BLOCK = 18;  // bytes of 32 values
    __shared__ uint4 row[EG_DIM / 32 * BLOCK / 16];
    const int j = threadIdx.x, k = j & 31;
    if (come.there) await_host(come);
    if (j < (int) (sizeof(row) / 16)) row[j] = ((const uint4*) (rows + (size_t) blockIdx.x * 1024))[j];
    __syncthreads();
    const uint8_t* q = (const uint8_t*) row + (j >> 5) * BLOCK;
    const float d = __half2float(*(const __half*) q);
    const uint8_t v = q[2 + (k & 15)];
    e[blockIdx.x * EG_DIM + j] = d * (float) dsq_kv_iq4nl[k < 16 ? v & 15 : v >> 4];
}

// ---------------------------------------------------------------- Engram apply: grid (4 streams, T), block 1024.
__global__ void k_engram(const float* __restrict__ h, const float* __restrict__ kv, const float* __restrict__ gw, float* __restrict__ out,
                         float* __restrict__ gates, float eps) {
    __shared__ double smd[32];
    const int k = blockIdx.x, tt = blockIdx.y;
    const float* hk = h + ((size_t) tt * HC + k) * D;
    const float* key = kv + (size_t) tt * EG_OUT + (size_t) k * D;
    const float* val = kv + (size_t) tt * EG_OUT + (size_t) HC * D;
    const float* wk = gw + (size_t) k * D;
    double sd = 0.0, sh = 0.0, sk = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sd += (double) hk[i] * wk[i] * key[i];
        sh += (double) hk[i] * hk[i];
        sk += (double) key[i] * key[i];
    }
    sd = block_sum_d(sd, smd);
    sh = block_sum_d(sh, smd);
    sk = block_sum_d(sk, smd);
    const double dot = sd * (1.0 / sqrt(sh / D + eps)) * (1.0 / sqrt(sk / D + eps)) / sqrt((double) D);
    const double sq = copysign(sqrt(fmax(fabs(dot), 1e-6)), dot);
    const float g = (float) (1.0 / (1.0 + exp(-sq)));
    if (threadIdx.x == 0) gates[tt * HC + k] = g;
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[((size_t) tt * HC + k) * D + i] = hk[i] + g * val[i];
}

// ---------------------------------------------------------------- attention
// q_a norm (block 0) and the window KV row (block 1) of row t; grid (2, T), block 512.
__global__ void k_qkv_norm(const float* __restrict__ qa, const float* __restrict__ qnorm, float* __restrict__ qr, const float* __restrict__ kvr,
                           const float* __restrict__ kvnorm, const float* __restrict__ freqs, uint8_t* __restrict__ win, WinLayout wl, float* __restrict__ kv_new,
                           const DslStep* __restrict__ st, float eps) {
    __shared__ double smd[32];
    __shared__ float row[HD];
    const int tt = blockIdx.y;
    if (blockIdx.x == 0) {
        const float* v = qa + (size_t) tt * QL;
        double q = 0.0;
        for (int i = threadIdx.x; i < QL; i += blockDim.x) q += (double) v[i] * v[i];
        q = block_sum_d(q, smd);
        const double r = 1.0 / sqrt(q / QL + eps);
        for (int i = threadIdx.x; i < QL; i += blockDim.x) qr[(size_t) tt * QL + i] = (float) ((double) v[i] * r) * qnorm[i];
        return;
    }
    const float* v = kvr + (size_t) tt * HD;
    const int i = threadIdx.x;
    double q = (double) v[i] * v[i];
    q = block_sum_d(q, smd);
    const double r = 1.0 / sqrt(q / HD + eps);
    row[i] = (float) ((double) v[i] * r) * kvnorm[i];
    __syncthreads();
    const int pos = st->row[tt].pos;
    if (i < NF) {
        float a = row[HD - RD + 2 * i], b = row[HD - RD + 2 * i + 1];
        rope_pair(a, b, pos, freqs[i], false);
        row[HD - RD + 2 * i] = a;
        row[HD - RD + 2 * i + 1] = b;
    }
    __syncthreads();
    kv_new[(size_t) tt * HD + i] = pk_fp8_store(row[i], i, win_row(win, wl, st->row[tt].seat, pos));
}

// rope on the last 64 values of each of the 64 heads of q, at the row's position. grid (2, T), block 32 heads * 32.
__global__ void k_rope_q(float* __restrict__ q, const float* __restrict__ freqs, const DslStep* __restrict__ st) {
    const int tt = blockIdx.y, h = blockIdx.x * 32 + (threadIdx.x >> 5), i = threadIdx.x & 31;
    float* v = q + (size_t) tt * QB + (size_t) h * HD + HD - RD;
    float a = v[2 * i], b = v[2 * i + 1];
    rope_pair(a, b, st->row[tt].pos, freqs[i], false);
    v[2 * i] = a;
    v[2 * i + 1] = b;
}

// Softmax with sink over the window rows (lo .. pos) and the chosen compressed rows, inverse rope, FP8, in two
// kernels. The rows of a query row t have fixed places in chunks of 32: the window's in the first 4 chunks, the compressed ones behind them.
// k_attn leaves per chunk and head the largest score m, sum exp(score - m) and sum exp(score - m) row; k_attn_out adds these up. What is
// added in which order depends on the query row alone.
constexpr int ATT_HG = 8, ATT_CH = 32, ATT_WCH = WIN / ATT_CH, ATT_NCH = ATT_WCH + DSP_MAX_TOPK / ATT_CH, ATT_PART = 4 + HD;
struct RowCounts {
    int n[TM];
};
struct AttArgs {
    const float* q;         // [T][QB], roped
    uint8_t* win;
    WinLayout wl;
    const uint8_t* comp;    // compressed rows, comp_rows per seat
    int comp_rows;
    const int* cidx;        // [T][512] the chosen ones
    RowCounts nch;          // how many: ncd[t] (device memory) when it is given, else nch.n[t]
    const int* ncd;
    const float *sinks, *freqs;
    const float2* rope;     // trk_rope of freqs, then q is not roped yet and the kernels start early (pdl.h); NULL = plain
    const DslStep* st;
    int T;
    float* part;            // [T][ATT_NCH][NH][ATT_PART]
    float* o;               // [T][QB]
    int chunks;             // of which a row has some, at most ATT_NCH
    int per;                // chunks a block takes, one after the other
};
struct AttRows {
    int pos, seat, lo, nw, nc;  // nw rows of the window from position lo on, nc compressed ones
    __device__ __forceinline__ bool has(int c) const { return c < ATT_WCH ? c * ATT_CH < nw : (c - ATT_WCH) * ATT_CH < nc; }
};
__device__ __forceinline__ AttRows att_rows(const AttArgs& a, int t) {
    AttRows r;
    r.pos = a.st->row[t].pos;
    r.seat = a.st->row[t].seat;
    r.lo = r.pos + 1 > WIN ? r.pos + 1 - WIN : 0;
    r.nw = r.pos + 1 - r.lo;
    r.nc = a.ncd ? a.ncd[t] : a.nch.n[t];
    return r;
}
// The byte permutation with its sign mode: a selector nibble of 8 and more gives the sign of the byte eight times.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// Four E2M1 codes (16 bits) times s = half / 2, exact: a table makes 64 + twice the value of each, and with 0x42 on top such a byte is the
// float 48 + value / 2.
__device__ __forceinline__ float4 e2m1_times(uint32_t u, float half) {
    const uint32_t i = u & 0x7777u, neg = prmt(0x80808080u, 0x80808080u, u);
    const uint32_t b = (prmt(0x43424140u, 0x4c484644u, i) & ~neg) | (prmt(0x3d3e3f40u, 0x34383a3cu, i) & neg);
    const float c = -48.f * half;
    const auto f = [=](uint32_t k) { return fmaf(half, __uint_as_float(__byte_perm(b, 0x42000000u, 0x7044u | (k << 8))), c); };
    return {f(0), f(1), f(2), f(3)};
}
// Four E4M3 codes times s = big / 2^120, exact: a code in the place of a float's exponent is its value / 2^120, the denormal ones too.
__device__ __forceinline__ float4 e4m3_times(uint32_t u, float big) {
    const auto f = [=](int up) { return __uint_as_float((uint32_t) ((int32_t) (u << up) >> 4) & 0x87f00000u) * big; };
    return {f(24), f(16), f(8), f(0)};
}
__device__ __forceinline__ float dot4(const float4& a, const float4& b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }
__device__ __forceinline__ void axpy4(float f, const float4& x, float4& y) {
    y.x = fmaf(f, x.x, y.x); y.y = fmaf(f, x.y, y.y); y.z = fmaf(f, x.z, y.z); y.w = fmaf(f, x.w, y.w);
}

// grid (blocks of `per` chunks, NH / ATT_HG, T). A warp has 8 rows of a chunk and a quarter of their 512 values, a lane 4 of these values: it
// unpacks them once for the 8 heads and keeps them for both passes. A lane names the heads so that its number h is head h ^ (lane / 4): then
// 28 of the 31 exchanges that add up 32 sums over the warp, one for every lane, need no choice of what to send. The rows of the next chunk are
// on their way while a chunk is computed.
__global__ void __launch_bounds__(512, 1) k_attn(AttArgs a) {
    constexpr int ROWS = 8;
    __shared__ __align__(16) float ss[4][32][8];             // [quarter][head * 4 + row % 4][row / 4]
    __shared__ __align__(16) float se[ATT_CH][ATT_HG];
    __shared__ float4 so[2][ATT_HG][128];
    const int t = blockIdx.z, lane = threadIdx.x & 31, w = threadIdx.x >> 5, qu = w & 3, rg = w >> 2, h0 = blockIdx.y * ATT_HG, d = 128 * qu + 4 * lane;
    const int first = blockIdx.x * a.per, end = min(first + a.per, a.chunks);
    let_next_start();
    after_previous();
    int4 g0 = {}, g1 = {};  // the compressed rows of the next chunk
    const auto choice = [&](int c) {
        if (c < ATT_WCH || c >= end) return;
        const int4* p = (const int4*) (a.cidx + t * DSP_MAX_TOPK + (c - ATT_WCH) * ATT_CH + ROWS * rg);
        g0 = p[0];
        g1 = p[1];
    };
    choice(first);
    const AttRows R = att_rows(a, t);
    const uint8_t* const win = a.win + (size_t) R.seat * a.wl.rows * PK_FP8_ROW;
    const uint8_t* const comp = a.comp + (size_t) R.seat * a.comp_rows * PK_FP4_ROW;
    uint32_t code[ROWS], scale[ROWS];
    // a row past the end of the list gets the weight 0 below, so it only has to be a row
    const auto load = [&](int c) {
        if (c < ATT_WCH) {
            const int r = R.lo + c * ATT_CH + ROWS * rg;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const uint8_t* p = win + (size_t) (uint32_t) (min(r + i, R.pos) & a.wl.mask) * PK_FP8_ROW;
                code[i] = *(const uint32_t*) (p + d);
                scale[i] = p[PK_KV_D + (d >> 5)];
            }
        } else {
            const int left = R.nc - (c - ATT_WCH) * ATT_CH - ROWS * rg;
            const int g[ROWS] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const uint8_t* p = comp + (size_t) (uint32_t) (i < left ? g[i] : 0) * PK_FP4_ROW;
                code[i] = *(const uint16_t*) (p + (d >> 1));
                scale[i] = p[PK_KV_D / 2 + (d >> 4)];
            }
        }
    };
    load(first);
    choice(first + 1);
    float4 q[ATT_HG];
    const uint8_t* const qp = (const uint8_t*) (a.q + (size_t) t * QB + (size_t) h0 * HD);
#pragma unroll
    for (int h = 0; h < ATT_HG; ++h) q[h] = *(const float4*) (qp + (uint32_t) (((h ^ (lane >> 2)) * HD + d) * 4));
    if (a.rope && qu == 3) {
        float2 cs0 = {1.f, 0.f}, cs1 = {1.f, 0.f};
        if (d >= HD - RD) {
            const float2* p = a.rope + t * (RD / 2) + (d - (HD - RD)) / 2;
            cs0 = p[0];
            cs1 = p[1];
        }
#pragma unroll
        for (int h = 0; h < ATT_HG; ++h) {
            const float4 v = q[h];
            q[h] = {v.x * cs0.x - v.y * cs0.y, v.x * cs0.y + v.y * cs0.x, v.z * cs1.x - v.w * cs1.y, v.z * cs1.y + v.w * cs1.x};
        }
    }
    for (int c = first; c < end; ++c) {
        float4 v[ROWS];
        if (c < ATT_WCH)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) v[i] = e4m3_times(code[i], __uint_as_float((scale[i] + 120) << 23));  // (a normalised row has no scale near 2^8)
        else
#pragma unroll
            for (int i = 0; i < ROWS; ++i) v[i] = e2m1_times(code[i], __uint_as_float(scale[i] << 20) * 0x1p121f);
        if (c + 1 < end) {
            load(c + 1);
            choice(c + 2);
        }
        if (!R.has(c)) continue;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float z[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) z[j] = dot4(q[j >> 2], v[4 * b + (j & 3)]);
#pragma unroll
            for (int n = 16; n > 2; n >>= 1)
#pragma unroll
                for (int j = 0; j < n; ++j) z[j] += __shfl_xor_sync(~0u, z[j + n], n);
#pragma unroll
            for (int n = 2; n > 0; n >>= 1)
#pragma unroll
                for (int j = 0; j < n; ++j) {  // the rows: lanes with bit n go on with the later ones
                    const bool up = lane & n;
                    const float send = up ? z[j] : z[j + n];
                    z[j] = (up ? z[j + n] : z[j]) + __shfl_xor_sync(~0u, send, n);
                }
            ss[qu][lane][2 * rg + b] = z[0];
        }
        __syncthreads();
        float* const out = a.part + (size_t) ((t * ATT_NCH + c) * NH + h0) * ATT_PART;
        if (w < ATT_HG) {  // a warp per head, a lane per row
            float s = -INFINITY;
            if (c < ATT_WCH ? c * ATT_CH + lane < R.nw : (c - ATT_WCH) * ATT_CH + lane < R.nc) {
                const int j = w * 4 + (lane & 3), p = lane >> 2;
                s = ((ss[0][j][p] + ss[1][j][p]) + (ss[2][j][p] + ss[3][j][p])) * 0.044194173824159216f;  // 1 / sqrt(512)
            }
            const float m = warp_max(s), e = s == -INFINITY ? 0.f : expf(s - m), l = warp_sum(e);
            se[lane][w] = e;
            if (lane == 0) *(float2*) (out + w * ATT_PART) = {m, l};
        }
        __syncthreads();
        float4 o[ATT_HG];
#pragma unroll
        for (int h = 0; h < ATT_HG; ++h) o[h] = {};
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            const float4* e = (const float4*) se[ROWS * rg + i];
            const float4 x = e[0], y = e[1];
            axpy4(x.x, v[i], o[0]); axpy4(x.y, v[i], o[1]); axpy4(x.z, v[i], o[2]); axpy4(x.w, v[i], o[3]);
            axpy4(y.x, v[i], o[4]); axpy4(y.y, v[i], o[5]); axpy4(y.z, v[i], o[6]); axpy4(y.w, v[i], o[7]);
        }
        const int at = 32 * qu + lane;
#pragma unroll
        for (int n = 1; n < 4; n <<= 1) {  // the warps with the later rows hand theirs over
            if ((rg & (2 * n - 1)) == n)
#pragma unroll
                for (int h = 0; h < ATT_HG; ++h) so[rg / (2 * n)][h][at] = o[h];
            __syncthreads();
            if ((rg & (2 * n - 1)) == 0)
#pragma unroll
                for (int h = 0; h < ATT_HG; ++h) axpy4(1.f, so[rg / (2 * n)][h][at], o[h]);
            __syncthreads();
        }
        if (rg == 0)
#pragma unroll
            for (int h = 0; h < ATT_HG; ++h) *(float4*) (out + h * ATT_PART + 4 + d) = o[h];
    }
}
// grid (NH, T). Warp w adds up the chunks w, w + 8, ...: everything is read at once. Then the warps are added, 4 values a thread.
__global__ void __launch_bounds__(256) k_attn_out(AttArgs a) {
    constexpr int W = 8, PER = (ATT_NCH + W - 1) / W, V = HD / 128;
    __shared__ float sm[W], sl[W];
    __shared__ float4 so[W][HD / 4];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, w = i >> 5, lane = i & 31;
    let_next_start();
    const float sink = __ldg(a.sinks + h);
    after_previous();
    const float* p = a.part + ((size_t) (t * ATT_NCH + w) * NH + h) * ATT_PART;
    float2 ml[PER];
    float4 x[PER][V];
#pragma unroll
    for (int c = 0; c < PER; ++c)
        if (w + c * W < a.chunks) {
            const float* q = p + (size_t) c * W * NH * ATT_PART;
            ml[c] = *(const float2*) q;
#pragma unroll
            for (int j = 0; j < V; ++j) x[c][j] = ((const float4*) q)[1 + lane + 32 * j];
        }
    const int k = 2 * i - (HD - RD) / 2;
    float2 r0 = {}, r1 = {};
    if (i < HD / 4 && k >= 0 && a.rope) { r0 = a.rope[t * (RD / 2) + k]; r1 = a.rope[t * (RD / 2) + k + 1]; }
    const AttRows R = att_rows(a, t);
    float m = -INFINITY;
#pragma unroll
    for (int c = 0; c < PER; ++c)
        if (w + c * W < a.chunks && R.has(w + c * W)) m = fmaxf(m, ml[c].x);
    if (lane == 0) sm[w] = m;
    __syncthreads();
    m = fmaxf(sink, -1e30f);
#pragma unroll
    for (int j = 0; j < W; ++j) m = fmaxf(m, sm[j]);
    float l = 0.f;
    float4 u[V] = {};
#pragma unroll
    for (int c = 0; c < PER; ++c)
        if (w + c * W < a.chunks && R.has(w + c * W)) {
            const float f = expf(ml[c].x - m);
            l = fmaf(f, ml[c].y, l);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                u[j].x = fmaf(f, x[c][j].x, u[j].x); u[j].y = fmaf(f, x[c][j].y, u[j].y);
                u[j].z = fmaf(f, x[c][j].z, u[j].z); u[j].w = fmaf(f, x[c][j].w, u[j].w);
            }
        }
    if (lane == 0) sl[w] = l;
#pragma unroll
    for (int j = 0; j < V; ++j) so[w][lane + 32 * j] = u[j];
    __syncthreads();
    if (i >= HD / 4) return;
    float den = expf(sink - m);
    float4 v = {};
#pragma unroll
    for (int j = 0; j < W; ++j) {
        const float4 q = so[j][i];
        den += sl[j];
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
    }
    v = float4{v.x / den, v.y / den, v.z / den, v.w / den};
    if (k >= 0 && a.rope) {
        v = float4{v.x * r0.x + v.y * r0.y, v.y * r0.x - v.x * r0.y, v.z * r1.x + v.w * r1.y, v.w * r1.x - v.z * r1.y};
    } else if (k >= 0) {
        rope_pair(v.x, v.y, R.pos, a.freqs[k], true);
        rope_pair(v.z, v.w, R.pos, a.freqs[k + 1], true);
    }
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));  // 8 threads = 32 values = one FP8 block
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
    const float s = pow2_ceil(fmaxf(am, 1e-4f) / 448.f);
    const auto r = [s](float x) { return e4m3(fminf(fmaxf(x / s, -448.f), 448.f)) * s; };
    v = float4{r(v.x), r(v.y), r(v.z), r(v.w)};
    ((float4*) (a.o + (size_t) t * QB + (size_t) h * HD))[i] = v;
}

// ---------------------------------------------------------------- router: grid T, block 384.
struct Best {
    float v[32];
    int i[32], ok[32];
};
// Expert with the largest key among the threads with `ok` (the lower index on a tie), -1 = there is none. All threads of the block.
__device__ __forceinline__ int route_best(Best& s, float v, int ok) {
    const int e = threadIdx.x;
    int idx = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        const int ok2 = __shfl_xor_sync(0xffffffffu, ok, o);
        if (ok2 && (!ok || v2 > v || (v2 == v && i2 < idx))) { v = v2; idx = i2; ok = ok2; }
    }
    if ((e & 31) == 0) { s.v[e >> 5] = v; s.i[e >> 5] = idx; s.ok[e >> 5] = ok; }
    __syncthreads();
    float best = s.v[0];
    int b = s.i[0], bok = s.ok[0];
    for (int w = 1; w < NE / 32; ++w)
        if (s.ok[w] && (!bok || s.v[w] > best || (s.v[w] == best && s.i[w] < b))) { best = s.v[w]; b = s.i[w]; bok = 1; }
    __syncthreads();
    return bok ? b : -1;
}
__global__ void k_route(const float* __restrict__ logits, const float* __restrict__ bias, float* __restrict__ score, int* __restrict__ picks,
                        float* __restrict__ rw, float scale, int* __restrict__ own, const DslSub* __restrict__ sub, const void* const* __restrict__ table) {
    __shared__ float sv[NE];
    __shared__ bool in[NE];
    __shared__ Best sh;
    const int tt = blockIdx.x, e = threadIdx.x;
    const float l = logits[(size_t) tt * NE + e];
    const float sp = l > 20.f ? l : log1pf(expf(l));
    const float s = sqrtf(sp);
    sv[e] = s;
    score[(size_t) tt * NE + e] = s;
    const float k0 = s + bias[e];
    const float key = isfinite(k0) ? k0 : -INFINITY;  // ops.rs route_pick: a non-finite key ranks as -inf
    bool taken = false;
    const float rho = sub ? sub->rho : 0.f;
    const bool here = rho > 0.f && table[e];
    in[e] = here;
    __syncthreads();
    int pk[KE];
    for (int r = 0; r < KE; ++r) {
        pk[r] = route_best(sh, key, !taken);
        taken |= e == pk[r];
    }
    if (e == 0)
        for (int r = 0; r < KE; ++r) own[tt * KE + r] = pk[r];
    if (rho > 0.f) {
        for (int r = KE - 1; r >= 0; --r) {
            if (in[pk[r]]) continue;
            const int c = route_best(sh, key, here && !taken);
            if (c < 0 || !(sv[c] >= rho * sv[pk[r]])) break;
            pk[r] = c;
            taken |= e == c;
        }
    }
    if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < KE; ++r) sum += sv[pk[r]];
        for (int r = 0; r < KE; ++r) {
            picks[tt * KE + r] = pk[r];
            rw[tt * KE + r] = sv[pk[r]] / (sum + 1e-20f) * scale;
        }
    }
}

// ---------------------------------------------------------------- experts
// act[e][t][i] for e < 6 routed (gate / up partials: part[t] + ((c * 12 + 2e(+1)) * rows + i), c < nch), e = 6 shared
// (shgu[(j * T + t) * FF + i], j = 0 gate, 1 up). silu(min(g, lim)) * clamp(u, -lim, lim).
__global__ void k_swiglu(const float* __restrict__ part, size_t pstride, int nch, const float* __restrict__ shgu, float* __restrict__ act,
                         int T, int fe, int fs, float lim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, routed = KE * T * fe;
    if (i >= routed + T * fs) return;
    float g, u;
    if (i < routed) {
        const int e = i / (T * fe), r = i - e * T * fe, tt = r / fe, j = r - tt * fe;
        const float* p = part + (size_t) tt * pstride;
        g = 0.f;
        u = 0.f;
        for (int c = 0; c < nch; ++c) {
            g += p[(size_t) (c * 2 * KE + 2 * e) * fe + j];
            u += p[(size_t) (c * 2 * KE + 2 * e + 1) * fe + j];
        }
    } else {
        g = shgu[i - routed];
        u = shgu[T * fs + i - routed];
    }
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
    act[i] = g / (1.f + expf(-g)) * u;
}

// moe[t][i] = sum_e w[t][e] * (sum_c dpart[(t * 6 + e) * nch * D + c * D + i]) + shd[t][i]; yh: what the host computed for the rows with n_miss[t]
__global__ void k_combine(const float* __restrict__ dpart, int nch, const float* __restrict__ rw, const float* __restrict__ shd,
                          float* __restrict__ moe, int T, const float* __restrict__ yh, const uint32_t* __restrict__ n_miss) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int tt = i / D, j = i - tt * D;
    float y = 0.f;
    for (int e = 0; e < KE; ++e) {
        float s = 0.f;
        for (int c = 0; c < nch; ++c) s += dpart[((size_t) (tt * KE + e) * nch + c) * D + j];
        y += rw[tt * KE + e] * s;
    }
    if (yh && n_miss[tt]) y += yh[i];
    moe[i] = y + shd[i];
}

// ---------------------------------------------------------------- workspace
struct Ws {
    void* buf[DSL_NBUF] = {};
    uint64_t bytes[DSL_NBUF] = {};
    // internal
    float *mixpart, *mixsq, *e32, *ekv, *qa, *kvr, *att, *oa, *logits, *shgu, *gu_part, *act, *dpart, *shd;
    int max_pos, max_comp, seats, sms = 0;
    WinLayout wl;
    DslStep* step;        // rows of the current call, for the entry points that get them from the host
    const float *h_in, *pre;  // see dsl_ws_link
    int pre_stride;
    float *h_out, *x_host;
    const void* eng;      // Engram table rows, and when they are there
    DslAwait eng_come;
    const DslSub* sub;    // see dsl_ws_sub
    const void* const* table;
    DspLayer sp;          // compressor / indexer of the layer, valid when has_sp
    bool has_sp = false;
    DslFast fast = {};
    float *hc_part, *xr, *xsq, *xpart, *rope;  // work memory of trunk.cu
    const void** blob;    // [TM][KE] XsArgs.blob for experts that the host names
    uint32_t* turn;       // XsArgs.turn
    uint32_t* counter;
    std::vector<void*> all;  // buffers this workspace owns
};

int32_t alloc(Ws* w, void** p, uint64_t bytes) {
    CK(cudaMalloc(p, bytes ? bytes : 16));
    CK(cudaMemset(*p, 0, bytes ? bytes : 16));
    w->all.push_back(*p);
    return 0;
}
template <typename T> int32_t allocf(Ws* w, T** p, uint64_t n) { return alloc(w, (void**) p, n * sizeof(T)); }

int32_t fmt_mv_ok(int fmt) {
    return fmt == DSC_Q5_K || fmt == DSC_Q4_K || fmt == DSC_IQ2_XXS || fmt == DSC_IQ2_XS || fmt == DSC_IQ1_M || fmt == F_Q8_0 || fmt == F_F32 || fmt == F_BF16;
}

// The same with row t of x at x + t * xs and row t of y at y + t * ys. early: the weights are asked for while the kernel before, which makes x, still runs (pdl.h).
int32_t matvec_at(int fmt, const void* w, const float* x, int xs, float* y, int ys, int rows, int k, int T, bool early, cudaStream_t s) {
    const bool qk = fmt == DSC_Q5_K || fmt == DSC_Q4_K;
    if (xs == k && ys == rows && !(early && qk)) return matvec(fmt, w, x, y, rows, k, T, s);
    const DscGemvJob j = {w, x, y};
    return dsc_gemv_next(fmt, -1, &j, 1, rows, k, T, xs, ys, early, s);
}
// A product of the shared expert, beside the routed ones: with the kernels that need no shared memory and few registers, so that the others' blocks find room.
int32_t beside(int fmt, const DscGemvJob* jobs, int n, int rows, int k, int T, cudaStream_t s) { return dsc_gemv(fmt, dsc_gemv_lanes(fmt, rows, k, T), jobs, n, rows, k, T, s); }

int32_t hc_mix(const void* fn, int fmt, const float* scale, const float* base, const float* h, Ws* ws, float* out, int T, const DslWeights* w,
               cudaStream_t s) {
    if (fmt == F_F32) k_hc_dots<F_F32><<<dim3(MIX, MIX_SPLIT), 256, 0, s>>>(fn, h, ws->mixpart, ws->mixsq, T);
    else if (fmt == F_BF16) k_hc_dots<F_BF16><<<dim3(MIX, MIX_SPLIT), 256, 0, s>>>(fn, h, ws->mixpart, ws->mixsq, T);
    else return dsc_fail_(cudaErrorInvalidValue, "hc fn format (F32 / BF16 expected)");
    CK(cudaGetLastError());
    k_hc_split<<<1, 32, 0, s>>>(ws->mixpart, ws->mixsq, scale, base, out, T, w->eps, w->hc_eps, w->hc_iters);
    CK(cudaGetLastError());
    return 0;
}

// Side branches (see DslSide) begin at the last fork(), and join() makes the main stream wait for those that run.
int32_t fork(const Ws* ws, cudaStream_t s) {
    if (const DslSide* d = ws->fast.side) CK(cudaEventRecord((cudaEvent_t) d->event[0], s));
    return 0;
}
int32_t join(const Ws* ws, cudaStream_t s) {
    DslSide* d = ws->fast.side;
    for (int i = 0; d && i < 2; ++i) {
        if (!(d->busy >> i & 1)) continue;
        CK(cudaEventRecord((cudaEvent_t) d->event[i], (cudaStream_t) d->stream[i]));
        CK(cudaStreamWaitEvent(s, (cudaEvent_t) d->event[i], 0));
        d->busy ^= 1 << i;
    }
    return 0;
}
// *o = the stream of branch i.
int32_t side(const Ws* ws, int i, cudaStream_t s, cudaStream_t* o) {
    DslSide* d = ws->fast.side;
    *o = d ? (cudaStream_t) d->stream[i] : s;
    if (!d) return 0;
    CK(cudaStreamWaitEvent(*o, (cudaEvent_t) d->event[0], 0));
    d->busy |= 1 << i;
    return 0;
}

// The next part of DslSide.later, beside what comes next on the main stream.
int32_t later_part(const Ws* ws, int T, cudaStream_t s) {
    DslSide* d = ws->fast.side;
    if (!d || !d->later.w || d->later.done == EG_OUT) return 0;
    DslLater& l = d->later;
    const cudaStream_t q = (cudaStream_t) d->stream[2];
    CK(cudaEventRecord((cudaEvent_t) d->event[2], s));
    CK(cudaStreamWaitEvent(q, (cudaEvent_t) d->event[2], 0));
    int32_t bv = 0, bb = 0;
    CKD(dsc_dequant_info(l.w->fmt_engram_kv, &bv, &bb));
    const int n = l.part < EG_OUT - l.done ? l.part : EG_OUT - l.done;
    const DscGemvJob j = {(const uint8_t*) l.w->engram_kv + (size_t) l.done * (EG_IN / bv * bb), l.e, l.kv + l.done};
    CKD(dsc_gemv_at(l.w->fmt_engram_kv, -1, &j, 1, n, EG_IN, T, EG_IN, EG_OUT, q));
    l.done += n;
    return 0;
}

// A step between two half layers with trunk.cu, behind all branches. If fn is given, x is made for the next half (its norm weights: norm),
// and the branches begin, one of them with the mix.
int32_t hc(const DslWeights* w, Ws* ws, int T, TrkHc a, const void* fn, int fmt, const float* scale, const float* base, const float* norm, float* mix, const float* pre, int stride, cudaStream_t s) {
    if (fn && fmt != F_F32) return dsc_fail_(cudaErrorInvalidValue, "hc fn format (F32 expected)");
    CKD(join(ws, s));
    a.fn = fn; a.norm = norm;
    a.pre = pre; a.pre_stride = stride;
    if (!a.x) a.x = ws->xr;
    a.sq = ws->xsq; a.part = ws->hc_part;
    a.t = T;
    CKD(trk_hc(&a, s));
    if (!fn) return 0;
    CKD(fork(ws, s));
    cudaStream_t q;
    CKD(side(ws, 1, s, &q));
    const TrkMix m = {ws->hc_part, scale, base, mix, T, w->hc_iters, w->eps, w->hc_eps};
    return trk_mix(&m, q);
}
// What the FFN half of a layer computed, to be added to the streams in DSL_MID.
TrkHc ffn_out(const Ws* ws, int nch, const float* y_host, const uint32_t* n_miss, const uint32_t* here, const TrkSwap* swap) {
    TrkHc a = {};
    a.src = (const float*) ws->buf[DSL_MID];
    a.y = ws->shd;
    a.pmix = (const float*) ws->buf[DSL_F_MIX];
    a.dpart = ws->dpart; a.nch = nch; a.rw = (const float*) ws->buf[DSL_RW];
    a.y_host = y_host; a.n_miss = n_miss; a.here = here;
    if (swap) a.swap = *swap;
    return a;
}

int32_t gu_variant(int fmt) { return xb_has_table(fmt) ? xb_pick(fmt, D, 1) : -1; }
int32_t down_variant(int fmt, int fe) { return xb_has_table(fmt) ? xb_pick(fmt, fe, 1) : -1; }
}  // namespace

extern "C" int32_t dsl_ws_create2(int32_t max_pos, int32_t win_rows, int32_t ring, int32_t seats, int32_t max_comp, void* shared, void** out) {
    CKD(xb_init());  // one-time setup of the table kernels, outside any capture
    if (max_pos < 1 || seats < 1 || win_rows < 1 || (!ring && win_rows < max_pos) || (ring && (win_rows < WIN + TM || (win_rows & (win_rows - 1)))))
        return dsc_fail_(cudaErrorInvalidValue, "dsl_ws_create2: KV rows");
    Ws* w = new Ws();
    const Ws* sh = (const Ws*) shared;
    if (sh) {
        *w = *sh;
        w->all.clear();
        w->has_sp = false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&w->sms, cudaDevAttrMultiProcessorCount, dev);
    w->max_pos = max_pos;
    w->max_comp = max_comp;
    w->seats = seats;
    w->wl = {win_rows, ring ? win_rows - 1 : 0x7fffffff};
    const uint64_t sizes[DSL_NBUF] = {
        (uint64_t) TM * HC * D * 4, TM * HC * 4, (uint64_t) TM * EG_ROWS * 1024, (uint64_t) TM * HC * D * 4, TM * HC * 4, TM * MIX * 4,
        (uint64_t) TM * D * 4, TM * QL * 4, (uint64_t) TM * QB * 4, TM * HD * 4, (uint64_t) TM * QB * 4, (uint64_t) TM * D * 4,
        (uint64_t) TM * HC * D * 4, TM * MIX * 4, (uint64_t) TM * D * 4, TM * NE * 4, TM * KE * 4, TM * KE * 4, (uint64_t) TM * D * 4,
        (uint64_t) TM * HC * D * 4, (uint64_t) win_rows * seats * PK_FP8_ROW, (uint64_t) (max_comp > 0 ? max_comp : 1) * seats * PK_FP4_ROW, TM * 512 * 4,
        TM * KE * 4};
    for (int i = 0; i < DSL_NBUF; ++i) {
        if (sh && i != DSL_WIN && i != DSL_COMP) continue;
        if (int32_t r = alloc(w, &w->buf[i], sizes[i])) { dsl_ws_destroy(w); return r; }
        w->bytes[i] = sizes[i];
    }
    if (!sh) {
        int32_t r = 0;
        r = r ? r : allocf(w, &w->mixpart, (uint64_t) TM * MIX * MIX_SPLIT);
        r = r ? r : allocf(w, &w->mixsq, (uint64_t) TM * MIX_SPLIT);
        r = r ? r : allocf(w, &w->e32, (uint64_t) TM * EG_IN);
        r = r ? r : allocf(w, &w->ekv, (uint64_t) TM * EG_OUT);
        r = r ? r : allocf(w, &w->qa, (uint64_t) TM * QL);
        r = r ? r : allocf(w, &w->kvr, (uint64_t) TM * HD);
        r = r ? r : allocf(w, &w->att, (uint64_t) TM * ATT_NCH * NH * ATT_PART);
        r = r ? r : allocf(w, &w->oa, (uint64_t) TM * OG * OL);
        r = r ? r : allocf(w, &w->logits, (uint64_t) TM * NE);
        r = r ? r : allocf(w, &w->shgu, (uint64_t) 2 * TM * FF);
        r = r ? r : allocf(w, &w->gu_part, (uint64_t) TM * NCH_MAX * 2 * KE * FF);
        r = r ? r : allocf(w, &w->act, (uint64_t) 7 * TM * FF);
        r = r ? r : allocf(w, &w->dpart, (uint64_t) TM * KE * NCH_MAX * D);
        r = r ? r : allocf(w, &w->shd, (uint64_t) TM * D);
        r = r ? r : allocf(w, &w->hc_part, TRK_PART);
        r = r ? r : allocf(w, &w->xr, (uint64_t) TM * D);
        r = r ? r : allocf(w, &w->xsq, (uint64_t) TM * TRK_BLOCKS);
        r = r ? r : allocf(w, &w->xpart, (uint64_t) TM * 4 * (QL + 3 * HD + 32));  // q_a, kv; compressor kv and gate, head weights of the indexer
        r = r ? r : allocf(w, &w->rope, TRK_ROPE);
        r = r ? r : allocf(w, &w->blob, (uint64_t) TM * KE);
        r = r ? r : allocf(w, &w->turn, 1);
        r = r ? r : allocf(w, &w->counter, 1);
        r = r ? r : alloc(w, (void**) &w->step, sizeof(DslStep));
        if (r) { dsl_ws_destroy(w); return r; }
    }
    dsl_ws_link(w, nullptr, nullptr, 0, nullptr, nullptr);
    dsl_ws_sub(w, nullptr, nullptr);
    *out = w;
    return 0;
}

extern "C" int32_t dsl_ws_create(int32_t max_pos, int32_t max_comp, void** out) { return dsl_ws_create2(max_pos, max_pos, 0, 1, max_comp, nullptr, out); }

extern "C" int32_t dsl_ws_link(void* p, const float* h_in, const float* pre, int32_t pre_stride, float* h_out, float* x_host) {
    Ws* w = (Ws*) p;
    w->h_in = h_in ? h_in : (const float*) w->buf[DSL_H_IN];
    w->pre = pre ? pre : (const float*) w->buf[DSL_PRE_IN];
    w->pre_stride = pre ? pre_stride : HC;
    w->h_out = h_out ? h_out : (float*) w->buf[DSL_H_OUT];
    w->x_host = x_host;
    return dsl_ws_engram_src(p, nullptr, nullptr);
}

extern "C" int32_t dsl_ws_fast(void* p, const DslFast* f) {
    ((Ws*) p)->fast = *f;
    return 0;
}

extern "C" int32_t dsl_ws_engram_src(void* p, const void* rows, const DslAwait* come) {
    Ws* w = (Ws*) p;
    w->eng = rows ? rows : w->buf[DSL_ENG_BYTES];
    w->eng_come = come ? *come : DslAwait{};
    return 0;
}

extern "C" int32_t dsl_engram_rows(const void* rows, float* e, int32_t t, void* stream) {
    if (t < 1 || t > TM) return dsc_fail_(cudaErrorInvalidValue, "dsl_engram_rows: rows");
    k_engram_rows<<<t * EG_ROWS, EG_DIM, 0, (cudaStream_t) stream>>>((const uint8_t*) rows, DslAwait{}, e);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsl_ws_sub(void* p, const DslSub* sub, const void* const* table) {
    Ws* w = (Ws*) p;
    w->sub = table ? sub : nullptr;
    w->table = table;
    return 0;
}

extern "C" int32_t dsl_ws_destroy(void* p) {
    Ws* w = (Ws*) p;
    if (!w) return 0;
    for (void* q : w->all) cudaFree(q);
    delete w;
    return 0;
}

extern "C" int32_t dsl_ws_buf(void* p, int32_t id, void** ptr, uint64_t* bytes) {
    Ws* w = (Ws*) p;
    if (id < 0 || id >= DSL_NBUF) return dsc_fail_(cudaErrorInvalidValue, "dsl_ws_buf: id");
    *ptr = w->buf[id];
    *bytes = w->bytes[id];
    return 0;
}

//
extern "C" int32_t dsl_ws_set_comp(void* p, const DspLayer* comp) {
    Ws* w = (Ws*) p;
    w->has_sp = comp != nullptr;
    if (comp) w->sp = *comp;
    return 0;
}

#define B(id) ((float*) ws->buf[id])

namespace {
__global__ void k_set_step(DslStep* __restrict__ dst, DslStep v) { *dst = v; }  // one thread

int32_t part_a(const DslWeights* w, Ws* ws, int T, const DslStep* st, const RowCounts& nch, int n_score, int nb_cand, cudaStream_t s);
}  // namespace

extern "C" int32_t dsl_set_step(DslStep* dst, const DslRow* rows, int32_t T, void* stream) {
    if (T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsl_set_step: rows");
    DslStep v = {};
    for (int t = 0; t < T; ++t) v.row[t] = rows[t];
    k_set_step<<<1, 1, 0, (cudaStream_t) stream>>>(dst, v);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsl_part_a_rows(const DslWeights* w, void* wsp, int32_t T, const DslRow* rows, const int32_t* ncomp, void* stream) {
    Ws* ws = (Ws*) wsp;
    if (T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: rows");
    RowCounts nch = {};
    for (int t = 0; t < T; ++t) {
        const DslRow& r = rows[t];
        if (r.pos < 0 || r.pos >= ws->max_pos || r.seat < 0 || r.seat >= ws->seats) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: position / seat of a row");
        const bool run = t > 0 && rows[t - 1].seat == r.seat;
        if (r.first != (run ? rows[t - 1].first : t) || (run && r.pos != rows[t - 1].pos + 1)) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: the rows of a seat must be consecutive");
        for (int u = 0; u < r.first; ++u)
            if (rows[u].seat == r.seat) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: a seat has two runs of rows");
        nch.n[t] = ncomp ? ncomp[t] : 0;
        if (nch.n[t] < 0 || nch.n[t] > 512 || (nch.n[t] > 0 && nch.n[t] > ws->max_comp)) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: ncomp");
    }
    int32_t n_score = 0, nb_cand = 0;
    if (ws->has_sp) CKD(dsp_need(&ws->sp, rows, T, &n_score, &nb_cand));
    CKD(dsl_set_step(ws->step, rows, T, stream));
    return part_a(w, ws, T, ws->step, nch, n_score, nb_cand, (cudaStream_t) stream);
}

extern "C" int32_t dsl_part_a(const DslWeights* w, void* wsp, int32_t T, int32_t p0, const int32_t* ncomp, void* stream) {
    if (T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: rows");
    DslRow rows[TM] = {};
    for (int t = 0; t < T; ++t) rows[t].pos = p0 + t;
    return dsl_part_a_rows(w, wsp, T, rows, ncomp, stream);
}

extern "C" int32_t dsl_part_a_step(const DslWeights* w, void* wsp, int32_t T, const DslStep* step, int32_t n_score, int32_t nb_cand, void* stream) {
    if (T < 1 || T > TM || !step) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a_step: rows");
    return part_a(w, (Ws*) wsp, T, step, RowCounts{}, n_score, nb_cand, (cudaStream_t) stream);
}

namespace {
int32_t part_a(const DslWeights* w, Ws* ws, int T, const DslStep* st, const RowCounts& nch, int n_score, int nb_cand, cudaStream_t s) {
    const int fmts[] = {w->fmt_q_a, w->fmt_q_b, w->fmt_kv, w->fmt_out_a, w->fmt_out_b, w->fmt_gate_inp, w->fmt_sh_gu, w->fmt_sh_down};
    for (int f : fmts)
        if (!fmt_mv_ok(f)) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: weight format not supported");
    // 0. Engram
    const float* h = ws->h_in;
    const DslFast& f = ws->fast;
    const int nh = w->nh, og = nh / (NH / OG);  // heads and output groups of this card
    if (nh < 1 || nh > NH || nh % (NH / OG) || (w->fs | w->fe) % 256 || w->fs < 256 || w->fs > FF || w->fe < 256 || w->fe > FF)
        return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: heads or hidden units");
    if ((nh != NH || w->fs != FF || w->fe != FF) && !(f.on && f.swap)) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: a part of a layer needs the other card");
    const float* rope = f.rope ? f.rope : ws->rope;
    TrkHc first = {};
    if (f.on) {
        if (!f.rope) CKD(trk_rope(w->freqs, st, ws->rope, T, s));
        if (f.left_nch) {
            first = ffn_out(ws, f.left_nch, f.y_host, f.n_miss, f.here, f.swap ? f.swap + 2 : nullptr);
            first.dst = (float*) h;
        } else first.src = h;
        first.tap = f.tap;
        if (w->engram_kv && !f.left_nch && f.tap) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_a: a chain that starts with an Engram layer");
        if (w->engram_kv && f.left_nch) CKD(hc(w, ws, T, first, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, s));
    }
    if (w->engram_kv) {
        if (w->fmt_engram_rows != F_IQ4_NL) return dsc_fail_(cudaErrorInvalidValue, "Engram table rows: IQ4_NL expected");
        const float* ekv = ws->ekv;
        if (f.side && f.side->later.w == w) {
            while (f.side->later.done < EG_OUT) CKD(later_part(ws, T, s));  // if there were not enough layers
            CK(cudaEventRecord((cudaEvent_t) f.side->event[2], (cudaStream_t) f.side->stream[2]));
            CK(cudaStreamWaitEvent(s, (cudaEvent_t) f.side->event[2], 0));
            ekv = f.side->later.kv;
        } else {
            k_engram_rows<<<T * EG_ROWS, EG_DIM, 0, s>>>((const uint8_t*) ws->eng, ws->eng_come, ws->e32);
            CK(cudaGetLastError());
            CKD(matvec(w->fmt_engram_kv, w->engram_kv, ws->e32, ws->ekv, EG_OUT, EG_IN, T, s));
        }
        if (f.on) {
            CKD(trk_gates(h, ekv, w->engram_gate, B(DSL_ENG_GATES), w->eps, T, ws->hc_part, ws->counter, s));
            first = {};
            first.src = h;
            first.dst = B(DSL_ENG_IN);
            first.eg_kv = ekv;
            first.eg_gate = B(DSL_ENG_GATES);
        } else {
            k_engram<<<dim3(HC, T), 1024, 0, s>>>(h, ws->ekv, w->engram_gate, B(DSL_ENG_IN), B(DSL_ENG_GATES), w->eps);
            CK(cudaGetLastError());
        }
        h = B(DSL_ENG_IN);
    }
    const bool sparse_step = ws->has_sp && (ws->sp.is_source || ws->sp.is_index);
    // 1-2. HC mix, lagged pre-mix + norm
    if (f.on) {
        CKD(hc(w, ws, T, first, w->hc_attn_fn, w->fmt_hc_attn_fn, w->hc_attn_scale, w->hc_attn_base, w->attn_norm, B(DSL_A_MIX), ws->pre, ws->pre_stride, s));
        // 3, 5. q down, kv row
        TrkProj p = {};
        p.seg[0] = {w->q_a, w->fmt_q_a, QL};
        p.seg[1] = {w->kv, w->fmt_kv, HD};
        p.rows = QL + HD; p.t = T;
        p.x = ws->xr; p.sq = ws->xsq; p.eps = w->eps;
        p.x_out = B(DSL_X_ATTN); p.part = ws->xpart;
        DspParts sparse = {};
        sparse.rope = rope;
        if (ws->has_sp) dsp_parts(&ws->sp, &p, &sparse);
        CKD(trk_proj(&p, s));
        const TrkQkv q = {ws->xpart, ws->xsq, w->q_a_norm, w->kv_norm, rope, st, B(DSL_QR), B(DSL_KV_NEW), (uint8_t*) ws->buf[DSL_WIN], ws->wl.rows, ws->wl.mask, T, w->eps, p.rows};
        CKD(trk_qkv(&q, s));
        if (sparse_step) {  // 6, beside 4
            cudaStream_t r;
            CKD(fork(ws, s));
            CKD(side(ws, 0, s, &r));
            CKD(dsp_step_fast(&ws->sp, &sparse, B(DSL_QR), T, st, n_score, nb_cand, r));
        }
    } else {
        CKD(hc_mix(w->hc_attn_fn, w->fmt_hc_attn_fn, w->hc_attn_scale, w->hc_attn_base, h, ws, B(DSL_A_MIX), T, w, s));
        k_premix_norm<<<T, 1024, 0, s>>>(h, ws->pre, ws->pre_stride, w->attn_norm, B(DSL_X_ATTN), nullptr, w->eps);
        CK(cudaGetLastError());
        // 3, 5. q down, kv row
        CKD(matvec(w->fmt_q_a, w->q_a, B(DSL_X_ATTN), ws->qa, QL, D, T, s));
        CKD(matvec(w->fmt_kv, w->kv, B(DSL_X_ATTN), ws->kvr, HD, D, T, s));
        k_qkv_norm<<<dim3(2, T), 512, 0, s>>>(ws->qa, w->q_a_norm, B(DSL_QR), ws->kvr, w->kv_norm, w->freqs, (uint8_t*) ws->buf[DSL_WIN], ws->wl, B(DSL_KV_NEW), st, w->eps);
        CK(cudaGetLastError());
    }
    // 4. q up + rope
    CKD(matvec_at(w->fmt_q_b, w->q_b, B(DSL_QR), QL, B(DSL_Q), QB, nh * HD, QL, T, f.on, s));
    if (!f.on) {
        k_rope_q<<<dim3(2, T), 1024, 0, s>>>(B(DSL_Q), w->freqs, st);
        CK(cudaGetLastError());
    }
    // 6. compressor, index keys and the choice of compressed rows, all on the device
    if (f.on && sparse_step) CKD(join(ws, s));
    if (!f.on && sparse_step) CKD(dsp_step(&ws->sp, B(DSL_X_ATTN), B(DSL_QR), T, st, n_score, nb_cand, s));
    // 7-8. attention, inverse rope, FP8
    const DspLayer* sp = ws->has_sp ? &ws->sp : nullptr;
    const int most = sp ? sp->store.max_rows : ws->max_comp;  // compressed rows a row may see
    AttArgs at = {B(DSL_Q), (uint8_t*) ws->buf[DSL_WIN], ws->wl, sp ? sp->store.rows : (const uint8_t*) ws->buf[DSL_COMP], most,
                  sp ? sp->picks.idx : (const int*) ws->buf[DSL_COMP_IDX], nch, sp ? sp->picks.cnt : nullptr, w->sinks, w->freqs,
                  f.on ? (const float2*) rope : nullptr, st, T, ws->att, B(DSL_O)};
    at.chunks = ATT_WCH + ((most < DSP_MAX_TOPK ? most : DSP_MAX_TOPK) + ATT_CH - 1) / ATT_CH;
    // a block fills an SM: as many chunks in one as it takes for all blocks to run at the same time
    for (at.per = 1; at.per < at.chunks && (at.chunks + at.per - 1) / at.per * (nh / ATT_HG) * T > ws->sms; ++at.per) {}
    const dim3 ga((at.chunks + at.per - 1) / at.per, nh / ATT_HG, T), go(nh, T);
    if (f.on) {
        CKD(later_part(ws, T, s));
        CK(pdl_launch(k_attn, ga, 512, s, at));
        CK(pdl_launch(k_attn_out, go, 256, s, at));
    } else {
        k_attn<<<ga, 512, 0, s>>>(at);
        CK(cudaGetLastError());
        k_attn_out<<<go, 256, 0, s>>>(at);
        CK(cudaGetLastError());
    }
    // 9. grouped output LoRA: every group has its own part of the rows of x and y
    {
        int32_t bv = 0, bb = 0;
        CKD(dsc_dequant_info(w->fmt_out_a, &bv, &bb));
        const size_t rowb = (size_t) OGIN / bv * bb;
        DscGemvJob jobs[OG];
        for (int g = 0; g < og; ++g) jobs[g] = {(const uint8_t*) w->out_a + (size_t) g * OL * rowb, B(DSL_O) + g * OGIN, ws->oa + g * OL};
        CKD(dsc_gemv_next(w->fmt_out_a, -1, jobs, og, OL, OGIN, T, QB, OG * OL, f.on, s));
    }
    // 10. output
    CKD(matvec_at(w->fmt_out_b, w->out_b, ws->oa, OG * OL, B(DSL_ATTN_OUT), D, D, og * OL, T, f.on, s));
    // 11. HC post; 12-13. FFN HC mix, pre-mix with this layer's a_pre + norm
    if (f.on) {
        TrkHc a = {};
        a.src = h;
        a.dst = B(DSL_MID);
        a.y = B(DSL_ATTN_OUT);
        a.pmix = B(DSL_A_MIX);
        if (f.swap) a.swap = f.swap[0];
        CKD(hc(w, ws, T, a, w->hc_ffn_fn, w->fmt_hc_ffn_fn, w->hc_ffn_scale, w->hc_ffn_base, w->ffn_norm, B(DSL_F_MIX), B(DSL_A_MIX), MIX, s));
        // 14. router
        TrkProj r = {};
        r.seg[0] = {w->gate_inp, w->fmt_gate_inp, NE};
        r.rows = NE; r.t = T;
        if (f.jobs && f.jobs->ahead.guess) {  // of a later layer, for the same x
            r.seg[1] = {f.jobs->ahead.gate, f.jobs->ahead.fmt, NE};
            r.rows += NE;
        }
        r.x = ws->xr; r.sq = ws->xsq; r.eps = w->eps;
        r.x_out = B(DSL_X_FFN); r.part = ws->xpart;
        CKD(trk_proj(&r, s));
        const TrkPick p = {ws->xpart, ws->xsq, w->probs_b, ws->sub, ws->table, B(DSL_SCORE), (int32_t*) ws->buf[DSL_PICKS], (int32_t*) ws->buf[DSL_OWN], B(DSL_RW), w->route_scale, w->eps, T, r.rows};
        CKD(trk_pick(&p, f.jobs, s));
    } else {
        k_hc_post<<<dim3(D / 256, T), 256, 0, s>>>(B(DSL_ATTN_OUT), h, B(DSL_A_MIX), B(DSL_MID));
        CK(cudaGetLastError());
        CKD(hc_mix(w->hc_ffn_fn, w->fmt_hc_ffn_fn, w->hc_ffn_scale, w->hc_ffn_base, B(DSL_MID), ws, B(DSL_F_MIX), T, w, s));
        k_premix_norm<<<T, 1024, 0, s>>>(B(DSL_MID), B(DSL_A_MIX), MIX, w->ffn_norm, B(DSL_X_FFN), ws->x_host, w->eps);
        CK(cudaGetLastError());
        // 14. router
        CKD(matvec(w->fmt_gate_inp, w->gate_inp, B(DSL_X_FFN), ws->logits, NE, D, T, s));
        k_route<<<T, NE, 0, s>>>(ws->logits, w->probs_b, B(DSL_SCORE), (int*) ws->buf[DSL_PICKS], B(DSL_RW), w->route_scale, (int*) ws->buf[DSL_OWN], ws->sub, ws->table);
        CK(cudaGetLastError());
    }
    return 0;
}
}  // namespace

namespace {
struct PartBShape {
    int vgu, vd, nch_gu, nch_d;
    size_t pstride;
};
int32_t part_b_shape(const DslWeights* w, bool once, PartBShape* o) {
    if (once) {
        *o = {-1, -1, 1, 1, 0};
        return 0;
    }
    o->vgu = gu_variant(w->fmt_exp_gu);
    o->vd = down_variant(w->fmt_exp_down, w->fe);
    o->nch_gu = o->vgu >= 0 ? xb_nch(w->fmt_exp_gu, D, 1, o->vgu) : 1;
    o->nch_d = o->vd >= 0 ? xb_nch(w->fmt_exp_down, w->fe, 1, o->vd) : 1;
    o->pstride = (size_t) NCH_MAX * 2 * KE * FF;
    if (o->nch_gu > NCH_MAX || o->nch_d > NCH_MAX) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_b: too many partial chunks");
    return 0;
}

struct Blobs { const void* p[TM * KE]; };
__global__ void k_set_blobs(const void** __restrict__ dst, Blobs v) {  // one thread
    for (int i = 0; i < TM * KE; ++i) dst[i] = v.p[i];
}

// Part B up to the combine step. The experts come from `ex` (host pointers) or, when b is given, from job arrays in device memory.
int32_t part_b_products(const DslWeights* w, Ws* ws, int T, const DslExperts* ex, const DslPartB* b, cudaStream_t s) {
    if (T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_b: T");
    const float* x = B(DSL_X_FFN);
    const int fs = w->fs, fe = w->fe;
    float* sh_act = ws->act + (size_t) KE * T * fe;  // the shared expert's activations lie behind the routed ones'
    // 15. shared expert gate / up (both rows in one call); in the fast version on a branch, from x before its scaling, and all the way
    {
        cudaStream_t q;
        CKD(side(ws, 0, s, &q));
        const float* xs = ws->fast.on ? ws->xr : x;
        DscGemvJob jobs[2] = {{w->sh_gate, xs, ws->shgu}, {w->sh_up, xs, ws->shgu + (size_t) T * fs}};
        if (w->fmt_sh_gu == DSC_Q5_K || w->fmt_sh_gu == DSC_Q4_K || w->fmt_sh_gu == DSC_IQ2_XXS || w->fmt_sh_gu == DSC_IQ2_XS || w->fmt_sh_gu == DSC_IQ1_M) CKD(beside(w->fmt_sh_gu, jobs, 2, fs, D, T, q));
        else {
            CKD(matvec(w->fmt_sh_gu, w->sh_gate, xs, ws->shgu, fs, D, T, q));
            CKD(matvec(w->fmt_sh_gu, w->sh_up, xs, ws->shgu + (size_t) T * fs, fs, D, T, q));
        }
        if (ws->fast.on) {
            CKD(trk_act(ws->shgu, ws->xsq, sh_act, fs, T, w->eps, w->swiglu_limit, q));
            const DscGemvJob j = {w->sh_down, sh_act, ws->shd};
            CKD(w->fmt_sh_down == DSC_Q5_K || w->fmt_sh_down == DSC_Q4_K ? beside(w->fmt_sh_down, &j, 1, D, fs, T, q) : matvec(w->fmt_sh_down, w->sh_down, sh_act, ws->shd, D, fs, T, q));
        }
    }
    // 16. routed experts, each read once for all rows; or gate / up: one group per row (its own 6 experts); partials gu_part[t] + ((c * 12 + j) * fe + i)
    const bool once = ws->fast.on & DSL_ONCE;
    if (once) {
        XsArgs a = {b ? b->blob : ws->blob, 0, 0, x, ws->act, ws->dpart, 0, fe, w->swiglu_limit, ws->turn};
        if (b) { a.up_off = b->up_off; a.down_off = b->down_off; }
        else {
            Blobs v = {};
            const auto at = [](const void* p) { return (const uint8_t*) p; };
            a.up_off = (uint32_t) (at(ex->up[0][0]) - at(ex->gate[0][0]));
            a.down_off = (uint32_t) (at(ex->down[0][0]) - at(ex->gate[0][0]));
            for (int i = 0; i < T * KE; ++i) {
                v.p[i] = ex->gate[i / KE][i % KE];
                if (at(ex->up[i / KE][i % KE]) != at(v.p[i]) + a.up_off || at(ex->down[i / KE][i % KE]) != at(v.p[i]) + a.down_off) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_b: the matrices of an expert must lie as those of the others");
            }
            k_set_blobs<<<1, 1, 0, s>>>(ws->blob, v);
            CK(cudaGetLastError());
        }
        for (int t = 0; t < T; t += XS_ROWS) {
            XsArgs r = a;
            r.blob += t * KE; r.x += (size_t) t * D; r.act += (size_t) t * KE * fe; r.out += (size_t) t * KE * D;
            r.t = T - t < XS_ROWS ? T - t : XS_ROWS;
            CKD(xs_gu(w->fmt_exp_gu, &r, s));
            CKD(xs_down(w->fmt_exp_down, &r, s));
        }
        return 0;
    }
    PartBShape sh;
    CKD(part_b_shape(w, false, &sh));
    const int vgu = sh.vgu, vd = sh.vd, nch_gu = sh.nch_gu, nch_d = sh.nch_d;
    const size_t pstride = sh.pstride;
    if (b && vgu >= 0) {
        CKD(xb_gemv_dev(w->fmt_exp_gu, vgu, (const XbGroup*) b->gu_groups, T, fe, D, 1, s));
    } else if (b) {
        CKD(dsc_gemv_dev(w->fmt_exp_gu, -1, (const DscGemvJob*) b->gu_jobs, T * 2 * KE, fe, D, 1, s));
    } else if (vgu >= 0) {
        XbGroup gs[TM];
        for (int t = 0; t < T; ++t) {
            gs[t] = XbGroup{};
            gs[t].x = x + (size_t) t * D;
            gs[t].y = ws->gu_part + t * pstride;
            gs[t].nw = 2 * KE;
            for (int e = 0; e < KE; ++e) { gs[t].w[2 * e] = ex->gate[t][e]; gs[t].w[2 * e + 1] = ex->up[t][e]; }
        }
        for (int i = 0; i < T; i += XB_MAX_GROUPS) CKD(xb_gemv(w->fmt_exp_gu, vgu, gs + i, T - i < XB_MAX_GROUPS ? T - i : XB_MAX_GROUPS, fe, D, 1, s));
    } else {
        DscGemvJob jobs[TM * 2 * KE];
        int n = 0;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < KE; ++e) {
                jobs[n++] = {ex->gate[t][e], x + (size_t) t * D, ws->gu_part + t * pstride + (size_t) (2 * e) * fe};
                jobs[n++] = {ex->up[t][e], x + (size_t) t * D, ws->gu_part + t * pstride + (size_t) (2 * e + 1) * fe};
            }
        for (int i = 0; i < n; i += DSC_MAX_JOBS) CKD(dsc_gemv(w->fmt_exp_gu, -1, jobs + i, n - i < DSC_MAX_JOBS ? n - i : DSC_MAX_JOBS, fe, D, 1, s));
    }
    k_swiglu<<<T * (KE * fe + (ws->fast.on ? 0 : fs)) / 256, 256, 0, s>>>(ws->gu_part, pstride, nch_gu, ws->shgu, ws->act, T, fe, fs, w->swiglu_limit);
    CK(cudaGetLastError());
    if (!ws->fast.on) {
        const DscGemvJob j = {w->sh_down, sh_act, ws->shd};
        CKD(w->fmt_sh_down == DSC_Q5_K || w->fmt_sh_down == DSC_Q4_K ? beside(w->fmt_sh_down, &j, 1, D, fs, T, s) : matvec(w->fmt_sh_down, w->sh_down, sh_act, ws->shd, D, fs, T, s));
    }
    // routed down: group (t, e) reads act[e][t]
    if (b && vd >= 0) {
        CKD(xb_gemv_dev(w->fmt_exp_down, vd, (const XbGroup*) b->down_groups, T * KE, D, fe, 1, s));
    } else if (b) {
        CKD(dsc_gemv_dev(w->fmt_exp_down, -1, (const DscGemvJob*) b->down_jobs, T * KE, D, fe, 1, s));
    } else if (vd >= 0) {
        XbGroup gs[TM * KE];
        int n = 0;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < KE; ++e) {
                gs[n] = XbGroup{};
                gs[n].x = ws->act + ((size_t) e * T + t) * fe;
                gs[n].y = ws->dpart + (size_t) (t * KE + e) * nch_d * D;
                gs[n].nw = 1;
                gs[n].w[0] = ex->down[t][e];
                ++n;
            }
        for (int i = 0; i < n; i += XB_MAX_GROUPS) CKD(xb_gemv(w->fmt_exp_down, vd, gs + i, n - i < XB_MAX_GROUPS ? n - i : XB_MAX_GROUPS, D, fe, 1, s));
    } else {
        DscGemvJob jobs[TM * KE];
        int n = 0;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < KE; ++e) {
                jobs[n] = {ex->down[t][e], ws->act + ((size_t) e * T + t) * fe, ws->dpart + (size_t) (t * KE + e) * nch_d * D};
                ++n;
            }
        for (int i = 0; i < n; i += DSC_MAX_JOBS) CKD(dsc_gemv(w->fmt_exp_down, -1, jobs + i, n - i < DSC_MAX_JOBS ? n - i : DSC_MAX_JOBS, D, fe, 1, s));
    }
    return 0;
}

// 17. combine, 18. HC post
int32_t part_b_finish(const DslWeights* w, Ws* ws, int T, const DslPartB* b, cudaStream_t s) {
    PartBShape sh;
    CKD(part_b_shape(w, ws->fast.on & DSL_ONCE, &sh));
    if (ws->fast.on) {
        TrkHc a = ffn_out(ws, sh.nch_d, b ? b->y_host : nullptr, b ? b->n_miss : nullptr, b ? b->here : nullptr, ws->fast.swap ? ws->fast.swap + 1 : nullptr);
        a.dst = ws->h_out;
        a.x = ws->fast.x_out;
        return hc(w, ws, T, a, nullptr, 0, nullptr, nullptr, nullptr, nullptr, ws->fast.x_out ? B(DSL_F_MIX) : nullptr, MIX, s);
    }
    k_combine<<<(T * D + 255) / 256, 256, 0, s>>>(ws->dpart, sh.nch_d, B(DSL_RW), ws->shd, B(DSL_MOE), T, b ? b->y_host : nullptr, b ? b->n_miss : nullptr);
    CK(cudaGetLastError());
    k_hc_post<<<dim3(D / 256, T), 256, 0, s>>>(B(DSL_MOE), B(DSL_MID), B(DSL_F_MIX), ws->h_out);
    CK(cudaGetLastError());
    return 0;
}
}  // namespace

extern "C" int32_t dsl_part_b(const DslWeights* w, void* wsp, int32_t T, const DslExperts* ex, void* stream) {
    CKD(part_b_products(w, (Ws*) wsp, T, ex, nullptr, (cudaStream_t) stream));
    return part_b_finish(w, (Ws*) wsp, T, nullptr, (cudaStream_t) stream);
}
extern "C" int32_t dsl_part_b_products(const DslWeights* w, void* wsp, int32_t T, const DslPartB* b, void* stream) {
    if (!b) return dsc_fail_(cudaErrorInvalidValue, "dsl_part_b_products: no jobs");
    return part_b_products(w, (Ws*) wsp, T, nullptr, b, (cudaStream_t) stream);
}
extern "C" int32_t dsl_part_b_finish(const DslWeights* w, void* wsp, int32_t T, const DslPartB* b, void* stream) {
    return part_b_finish(w, (Ws*) wsp, T, b, (cudaStream_t) stream);
}
extern "C" int32_t dsl_part_b_bufs(const DslWeights* w, void* wsp, DslPartBufs* o) {
    const Ws* ws = (const Ws*) wsp;
    PartBShape sh;
    CKD(part_b_shape(w, false, &sh));
    *o = {B(DSL_X_FFN), ws->gu_part, ws->act, ws->dpart, sh.pstride, sh.nch_d, sh.vgu >= 0, sh.vd >= 0, w->fe, (const int32_t*) ws->buf[DSL_PICKS], (const int32_t*) ws->buf[DSL_OWN], B(DSL_RW),
          B(DSL_H_IN), B(DSL_H_OUT), B(DSL_F_MIX)};
    return 0;
}

extern "C" int32_t dsl_time(const DslWeights* w, void* wsp, int32_t T, int32_t p0, const int32_t* ncomp, const DslExperts* ex,
                            int32_t repeats, double* out_ms) {
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    int32_t rc = 0;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    rc = dsl_part_a(w, wsp, T, p0, ncomp, s);
    if (rc == 0) rc = dsl_part_b(w, wsp, T, ex, s);
    cudaError_t ce = cudaStreamEndCapture(s, &g);
    if (rc) { if (g) cudaGraphDestroy(g); cudaStreamDestroy(s); return rc; }
    CK(ce);
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < repeats; ++i) CK(cudaGraphLaunch(ge, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    *out_ms = ms / repeats;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ge);
    cudaStreamDestroy(s);
    return 0;
}
