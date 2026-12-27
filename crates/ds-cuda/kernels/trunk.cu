// See trunk.h. The shape of the kernels comes from the timing layer in chain.cu.
#include "dsc.h"
#include "trunk.h"
#include "pack.h"
#include "pdl.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
constexpr int D = 5120, HC = 4, MIX = 24, KE = 6, TM = DSL_TMAX, NB = TRK_BLOCKS, NCH = 3;  // NCH: most partial products of an expert
constexpr int QL = 1280, HD = 512, RD = 64, NE = 384;
constexpr int PARTS = 4, PK = D / PARTS;  // the products of the small matrices are made a quarter of the columns at a time
constexpr int F_F32 = 0, F_Q8_0 = 8, F_BF16 = 30;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
// Sum over the block in a fixed order; every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < HD / 32; ++i) r += sm[i];
    return r;
}
// Rotation of the pair that lanes 2 j and 2 j + 1 hold, by the angle whose cos and sin are in cs. All lanes of a warp.
__device__ __forceinline__ float turn(float v, float2 cs, bool odd) {
    const float o = __shfl_xor_sync(~0u, v, 1);
    return odd ? o * cs.y + v * cs.x : v * cs.x - o * cs.y;
}
// Lane i gets the sum of v[i] over the warp (31 shuffles for 32 sums).
__device__ __forceinline__ float warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float keep = up ? v[i + o] : v[i], give = up ? v[i] : v[i + o];
            v[i] = keep + __shfl_xor_sync(~0u, give, o);
        }
    }
    return v[0];
}
// True in one block of the kernel, when the writes of all blocks can be seen. That block must set the counter back to 0.
__device__ __forceinline__ bool last_block(uint32_t* counter) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last) __threadfence();
    return last;
}
// Totals of up to 32 numbers per row over all blocks, from part[t][block][32]: warp w does the rows w, w + 4, ..., lane i returns number i in
// tot[t][i]. N = how many of them are used (a multiple of 4).
template <int N>
__device__ __forceinline__ void totals(const float* part, int T, float (&tot)[TM][32]) {
    const int lane = threadIdx.x & 31;
    for (int t = threadIdx.x >> 5; t < T; t += HC) {
        float4 p[NB / 32][N / 4];
#pragma unroll
        for (int q = 0; q < NB / 32; ++q)
#pragma unroll
            for (int j = 0; j < N / 4; ++j) p[q][j] = __ldcg((const float4*) (part + (size_t) (t * NB + 32 * q + lane) * 32) + j);
        float v[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 s = {};
            if (j < N / 4) {
                s = p[0][j];
#pragma unroll
                for (int q = 1; q < NB / 32; ++q) { s.x += p[q][j].x; s.y += p[q][j].y; s.z += p[q][j].z; s.w += p[q][j].w; }
            }
            v[4 * j] = s.x; v[4 * j + 1] = s.y; v[4 * j + 2] = s.z; v[4 * j + 3] = s.w;
        }
        tot[t][lane] = warp_sums(v);
    }
    __syncthreads();
}

// 1 / rms of row t of x from the partial sums of trk_hc. For all lanes of a warp; the same bits wherever it is computed.
__device__ __forceinline__ float row_scale(const float* sq, int t, float eps) {
    float p[NB / 32];
#pragma unroll
    for (int q = 0; q < NB / 32; ++q) p[q] = sq[t * NB + 32 * q + (threadIdx.x & 31)];
    float s = p[0];
#pragma unroll
    for (int q = 1; q < NB / 32; ++q) s += p[q];
    return 1.f / sqrtf(warp_sum(s) / D + eps);
}

// The sums ys[t][lane] of this warp's rows (first, first + HC, ...) go to the other card, and the other card's are added.
__device__ __forceinline__ void swap_sums(const TrkSwap& a, float (&ys)[TM][32], int first, int T) {
    constexpr int N = TM / HC;
    const int lane = threadIdx.x & 31;
    const size_t at = (size_t) blockIdx.x * TRK_SWAP_REC + lane;
    volatile uint32_t *mine = (volatile uint32_t*) a.mine + at, *theirs = (volatile uint32_t*) a.theirs + at;
    if (first >= T) return;
#pragma unroll
    for (int k = 0; k < N; ++k)
        if (first + k * HC < T) mine[(first + k * HC) * 32] = __float_as_uint(ys[first + k * HC][lane]);
    uint32_t got[N];
    const long long t0 = clock64();
    for (uint32_t n = 1;; ++n) {
#pragma unroll
        for (int k = 0; k < N; ++k) got[k] = first + k * HC < T ? theirs[(first + k * HC) * 32] : 0u;
        bool here = true;
#pragma unroll
        for (int k = 0; k < N; ++k) here = here && got[k] != TRK_SWAP_NONE;
        if (__all_sync(~0u, here)) break;
        if (n % 64 == 0) {
            int stop = 0;
            if (lane == 0) {
                stop = *(volatile uint32_t*) a.err != 0;
                if (!stop && clock64() - t0 > TRK_SWAP_WAIT) {
                    *(volatile uint32_t*) a.err = a.code;
                    stop = 1;
                }
            }
            if (__shfl_sync(~0u, stop, 0)) break;
        }
    }
#pragma unroll
    for (int k = 0; k < N; ++k)
        if (first + k * HC < T) {
            ys[first + k * HC][lane] += __uint_as_float(got[k]);
            theirs[(first + k * HC) * 32] = TRK_SWAP_NONE;
        }
}

// One thread tells the other card how many copies of experts have come here (the low 16 bits, with a bit that makes them differ from
// TRK_SWAP_NONE), and later takes the other's count: both go on with the smaller one.
__device__ __forceinline__ uint32_t count_out(const TrkSwap& a) {
    const uint32_t n = *(const volatile uint32_t*) a.arrived;
    ((volatile uint32_t*) a.mine)[NB * TRK_SWAP_REC] = 0x10000u | (n & 0xffffu);
    return n;
}
__device__ __forceinline__ void count_in(const TrkSwap& a, uint32_t n) {
    volatile uint32_t* p = (volatile uint32_t*) a.theirs + NB * TRK_SWAP_REC;
    const long long t0 = clock64();
    uint32_t v;
    while ((v = *p) == TRK_SWAP_NONE) {
        if (*(volatile uint32_t*) a.err) return;
        if (clock64() - t0 > TRK_SWAP_WAIT) {
            *(volatile uint32_t*) a.err = a.code;
            return;
        }
    }
    *p = TRK_SWAP_NONE;
    const int d = (int16_t) (uint16_t) (v - n);
    *a.agreed = d < 0 ? n + d : n;
}

// Thread = element e of stream s. ADD: y goes into the streams (with the experts when a.dpart is given); MAKE: the partial sums of the
// next mix are made; SWAP: y is this card's part of the sums.
template <bool ADD, bool MAKE, bool SWAP>
__global__ void __launch_bounds__(HC * 32) k_trk_hc(TrkHc a) {
    __shared__ float hs[TM][HC][32], ys[TM][32], egs[TM][32], pm[TM * MIX], pl[TM * HC], gs[TM * HC];
    __shared__ float red[TM][HC][32];
    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5, e = blockIdx.x * 32 + lane, T = a.t;
    let_next_start();
    float f[MIX], nrm = 1.f;
    if (MAKE) {
#pragma unroll
        for (int m = 0; m < MIX; ++m) f[m] = __ldg((const float*) a.fn + (size_t) (m * HC + s) * D + e);
        nrm = __ldg(a.norm + e);
    }
    after_previous();
    // every value is read by one warp: a stream of all rows each, and one row in four of the rest
    float hv[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t)
        if (t < T) hv[t] = a.src[(size_t) (t * HC + s) * D + e];
#pragma unroll
    for (int t = 0; t < TM; ++t)
        if (t < T) hs[t][s][lane] = hv[t];
    for (int t = s; t < T; t += HC) {
        if (ADD) {
            float y = a.y[(size_t) t * D + e];
            if (a.dpart) {
                const uint32_t here = a.here ? a.here[t] : ~0u;
                float p[KE][NCH];
#pragma unroll
                for (int k = 0; k < KE; ++k)
#pragma unroll
                    for (int c = 0; c < NCH; ++c) p[k][c] = c < a.nch && (here >> k & 1) ? a.dpart[(size_t) ((t * KE + k) * a.nch + c) * D + e] : 0.f;
                float moe = 0.f;
#pragma unroll
                for (int k = 0; k < KE; ++k) moe = fmaf(a.rw[t * KE + k], (p[k][0] + p[k][1]) + p[k][2], moe);
                if (a.y_host && a.n_miss[t]) moe += a.y_host[(size_t) t * D + e];
                y = moe + y;
            }
            ys[t][lane] = y;
        }
        if (a.eg_kv) egs[t][lane] = a.eg_kv[(size_t) (t * (HC + 1) + HC) * D + e];
    }
    if (SWAP) {
        const bool count = a.swap.agreed && blockIdx.x == 0 && tid == 0;
        const uint32_t n = count ? count_out(a.swap) : 0u;
        swap_sums(a.swap, ys, s, T);
        if (count) count_in(a.swap, n);
    }
    if (ADD)
        for (int i = tid; i < T * MIX; i += HC * 32) pm[i] = a.pmix[i];
    for (int i = tid; i < T * HC; i += HC * 32) {
        if (a.pre) pl[i] = a.pre[(i / HC) * a.pre_stride + i % HC];
        if (a.eg_kv) gs[i] = a.eg_gate[i];
    }
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        float h[HC];
#pragma unroll
        for (int k = 0; k < HC; ++k) h[k] = hs[t][k][lane];
        if (ADD) {
            const float y = ys[t][lane];
            const float* m = pm + t * MIX;
            float n[HC];
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                n[k] = m[HC + k] * y;
#pragma unroll
                for (int j = 0; j < HC; ++j) n[k] = fmaf(m[2 * HC + j * HC + k], h[j], n[k]);
            }
#pragma unroll
            for (int k = 0; k < HC; ++k) h[k] = n[k];
        }
        if (a.eg_kv)
#pragma unroll
            for (int k = 0; k < HC; ++k) h[k] = fmaf(gs[t * HC + k], egs[t][lane], h[k]);
        const float own = h[s];
        if (a.dst) a.dst[(size_t) (t * HC + s) * D + e] = own;
        float x = 0.f;
        if (s == 0) {
            if (a.tap) a.tap[(size_t) t * D + e] = (float) (0.25 * ((((double) h[0] + h[1]) + h[2]) + h[3]));
            if (a.pre) {
                const float* w = pl + t * HC;
                x = w[0] * h[0];
#pragma unroll
                for (int k = 1; k < HC; ++k) x = fmaf(w[k], h[k], x);
                a.x[(size_t) t * D + e] = MAKE ? x * nrm : x;
            }
        }
        if (MAKE) {
            float v[32];
#pragma unroll
            for (int m = 0; m < MIX; ++m) v[m] = f[m] * own;
            v[MIX] = own * own;
            v[MIX + 1] = x * x;
#pragma unroll
            for (int m = MIX + 2; m < 32; ++m) v[m] = 0.f;
            red[t][s][lane] = warp_sums(v);
        }
    }
    if (!MAKE) return;
    __syncthreads();
    for (int i = tid; i < T * 32; i += HC * 32) {
        const int t = i >> 5, j = i & 31;
        a.part[(size_t) (t * NB + blockIdx.x) * 32 + j] = ((red[t][0][j] + red[t][1][j]) + red[t][2][j]) + red[t][3][j];
        if (j == MIX + 1) a.sq[t * NB + blockIdx.x] = red[t][0][j];
    }
}

// One warp per row, one block. Lane m gets the total of sum m; then lane 4 j + k works on comb[j][k].
__global__ void __launch_bounds__(TM * 32) k_trk_mix(TrkMix a) {
    constexpr int N = MIX / 4 + 1;  // 16-byte loads that hold the products and the sum of the squares behind them
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= a.t) return;
    float4 p[NB / 32][N];
#pragma unroll
    for (int q = 0; q < NB / 32; ++q)
#pragma unroll
        for (int j = 0; j < N; ++j) p[q][j] = __ldg((const float4*) (a.part + (size_t) (t * NB + 32 * q + lane) * 32) + j);
    const int g = lane < HC ? 0 : lane < 2 * HC ? 1 : 2;
    const float scale = __ldg(a.scale + g), base = lane < MIX ? __ldg(a.base + lane) : 0.f;
    float v[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float4 s = {};
        if (j < N) {
            s = p[0][j];
#pragma unroll
            for (int q = 1; q < NB / 32; ++q) { s.x += p[q][j].x; s.y += p[q][j].y; s.z += p[q][j].z; s.w += p[q][j].w; }
        }
        v[4 * j] = s.x; v[4 * j + 1] = s.y; v[4 * j + 2] = s.z; v[4 * j + 3] = s.w;
    }
    const float tot = warp_sums(v);
    const double r = 1.0 / sqrt((double) __shfl_sync(~0u, tot, MIX) / (HC * D) + (double) a.eps);
    float c = fmaf((float) ((double) tot * r), scale, base);
    float* o = a.mix + t * MIX;
    if (lane < HC) o[lane] = 1.f / (1.f + expf(-c)) + a.hc_eps;
    else if (lane < 2 * HC) o[lane] = 2.f / (1.f + expf(-c));
    c = __shfl_sync(~0u, c, (lane + 2 * HC) & 31);  // what lanes 16 and up hold from here on is not used
    const auto sum = [](float v, int o1, int o2) {
        v += __shfl_xor_sync(~0u, v, o1);
        return v + __shfl_xor_sync(~0u, v, o2);
    };
    float m = fmaxf(c, __shfl_xor_sync(~0u, c, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    c = expf(c - m);
    c = c / sum(c, 1, 2) + a.hc_eps;
    c /= sum(c, 4, 8) + a.hc_eps;
    for (int it = 1; it < a.iters; ++it) {
        c /= sum(c, 1, 2) + a.hc_eps;
        c /= sum(c, 4, 8) + a.hc_eps;
    }
    if (lane < HC * HC) o[2 * HC + lane] = c;
}

// Columns k0 .. k0 + PK - 1 of all rows of x in shared memory, by 256 threads. All reads are on their way before the first is awaited.
template <int TT>
__device__ __forceinline__ void stage_x(float (&xs)[TT][PK], const float* x, int T, int k0) {
    constexpr int N = (TT * PK / 4 + 255) / 256;
    float4 v[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = threadIdx.x + 256 * j, t = i / (PK / 4), k = 4 * (i - t * (PK / 4));
        if (t < T) v[j] = *(const float4*) (x + (size_t) t * D + k0 + k);
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int i = threadIdx.x + 256 * j, t = i / (PK / 4), k = 4 * (i - t * (PK / 4));
        if (t < T) *(float4*) (xs[t] + k) = v[j];
    }
    __syncthreads();
}
// The same divided by the rms of its row, for those who need it whole.
template <int TT>
__device__ __forceinline__ void store_x(const float (&xs)[TT][PK], const float* sq, float eps, int T, int k0, float* out) {
    __shared__ float rs[TM];
    for (int t = threadIdx.x >> 5; t < T; t += blockDim.x >> 5) {
        const float r = row_scale(sq, t, eps);
        if ((threadIdx.x & 31) == 0) rs[t] = r;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * PK / 4; i += blockDim.x) {
        const int t = i / (PK / 4), k = 4 * (i - t * (PK / 4));
        const float4 v = *(const float4*) (xs[t] + k);
        const float r = rs[t];
        *(float4*) (out + (size_t) t * D + k0 + k) = float4{v.x * r, v.y * r, v.z * r, v.w * r};
    }
}
// The product of 8 weights, held by one lane, with their places in every row of x.
template <int TT>
__device__ __forceinline__ void add8(float (&acc)[TT], const float (&w)[8], const float (&xs)[TT][PK], int k) {
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float4 a = *(const float4*) (xs[t] + k), b = *(const float4*) (xs[t] + k + 4);
        float s = acc[t];
        s = fmaf(w[0], a.x, s); s = fmaf(w[1], a.y, s); s = fmaf(w[2], a.z, s); s = fmaf(w[3], a.w, s);
        s = fmaf(w[4], b.x, s); s = fmaf(w[5], b.y, s); s = fmaf(w[6], b.z, s); s = fmaf(w[7], b.w, s);
        acc[t] = s;
    }
}
__device__ __forceinline__ void bf16_8(const uint4& u, float (&w)[8]) {
    w[0] = __uint_as_float(u.x << 16); w[1] = __uint_as_float(u.x & 0xffff0000u);
    w[2] = __uint_as_float(u.y << 16); w[3] = __uint_as_float(u.y & 0xffff0000u);
    w[4] = __uint_as_float(u.z << 16); w[5] = __uint_as_float(u.z & 0xffff0000u);
    w[6] = __uint_as_float(u.w << 16); w[7] = __uint_as_float(u.w & 0xffff0000u);
}
// Values 8 c .. 8 c + 7 of Q8_0 blocks (f16 scale, 32 int8: 34 bytes, so they start at any even address): the bytes in x and y, the
// scale in w.
__device__ __forceinline__ uint4 q8_load(const uint8_t* blocks, int c) {
    const uint8_t* b = blocks + (c >> 2) * 34;
    const uintptr_t p = (uintptr_t) b + 2 + 8 * (c & 3);
    const uint32_t* q = (const uint32_t*) (p & ~(uintptr_t) 3);
    const uint32_t sh = (uint32_t) (p & 3) * 8;
    const uint32_t u0 = __ldg(q), u1 = __ldg(q + 1), u2 = sh ? __ldg(q + 2) : 0u;
    return uint4{__funnelshift_r(u0, u1, sh), __funnelshift_r(u1, u2, sh), 0u, __ldg((const unsigned short*) b)};
}
__device__ __forceinline__ void q8_8(const uint4& u, float (&w)[8]) {
    const float d = __half2float(__ushort_as_half((unsigned short) u.w));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = d * (float) ((int) (u.x << (24 - 8 * i)) >> 24);  // exact: 11 + 8 bits
        w[4 + i] = d * (float) ((int) (u.y << (24 - 8 * i)) >> 24);
    }
}

// Block = 8 rows of one matrix x a quarter of the columns, warp = row. WIDE: the matrix is F32.
template <int TT, bool WIDE>
__global__ void __launch_bounds__(256) k_trk_proj(TrkProj a) {
    __shared__ __align__(16) float xs[TT][PK];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), q = blockIdx.y;
    let_next_start();
    // no loop with a.seg[m]: the compiler would copy a parameter that is indexed at run time to the stack of every thread
    int r = row, fmt = a.seg[0].fmt;
    const void* mat = a.seg[0].w;
#pragma unroll
    for (int m = 1, at = a.seg[0].rows; m < TRK_SEGS; at += a.seg[m++].rows)
        if (row >= at && a.seg[m].rows) {
            r = row - at;
            fmt = a.seg[m].fmt;
            mat = a.seg[m].w;
        }
    const bool q8 = fmt == F_Q8_0;
    const uint8_t* w = (const uint8_t*) mat + (q8 ? ((size_t) r * PARTS + q) * (PK / 32) * 34 : ((size_t) r * PARTS + q) * PK * (WIDE ? 4 : 2));
    uint4 u[PK / 256], u2[WIDE ? PK / 256 : 1];
#pragma unroll
    for (int j = 0; j < PK / 256; ++j) {
        const int c = lane + 32 * j;  // 8 values
        if (WIDE) { u[j] = __ldg((const uint4*) w + 2 * c); u2[WIDE ? j : 0] = __ldg((const uint4*) w + 2 * c + 1); }
        else u[j] = q8 ? q8_load(w, c) : __ldg((const uint4*) w + c);
    }
    after_previous();
    stage_x<TT>(xs, a.x, a.t, q * PK);
    if (blockIdx.x == 0) store_x<TT>(xs, a.sq, a.eps, a.t, q * PK, a.x_out);
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
#pragma unroll
    for (int j = 0; j < PK / 256; ++j) {
        float v[8];
        if (WIDE) {
            const uint4 a = u[j], b = u2[WIDE ? j : 0];
            v[0] = __uint_as_float(a.x); v[1] = __uint_as_float(a.y); v[2] = __uint_as_float(a.z); v[3] = __uint_as_float(a.w);
            v[4] = __uint_as_float(b.x); v[5] = __uint_as_float(b.y); v[6] = __uint_as_float(b.z); v[7] = __uint_as_float(b.w);
        } else if (q8) q8_8(u[j], v);
        else bf16_8(u[j], v);
        add8<TT>(acc, v, xs, 8 * (lane + 32 * j));
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && t < a.t) a.part[(size_t) (t * PARTS + q) * a.rows + row] = s;
    }
}

// Block 0 of a row: q (four values a thread), block 1: kv (one value a thread).
__global__ void __launch_bounds__(HD) k_trk_qkv(TrkQkv a) {
    __shared__ float sm[HD / 32];
    const int t = blockIdx.y, i = threadIdx.x;
    const int rows = a.rows;
    const float* p = a.part + (size_t) t * PARTS * rows;
    let_next_start();
    if (blockIdx.x == 0) {
        const bool live = i < QL / 4;
        float4 n = {}, v = {};
        if (live) n = __ldg((const float4*) a.q_norm + i);
        after_previous();
        const float x = row_scale(a.sq, t, a.eps);
        if (live) {
#pragma unroll
            for (int q = 0; q < PARTS; ++q) {
                const float4 u = *(const float4*) (p + (size_t) q * rows + 4 * i);
                v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
            }
            v = float4{v.x * x, v.y * x, v.z * x, v.w * x};
        }
        const float r = 1.f / sqrtf(block_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w), sm) / QL + a.eps);
        if (live) *(float4*) (a.qr + (size_t) t * QL + 4 * i) = float4{v.x * r * n.x, v.y * r * n.y, v.z * r * n.z, v.w * r * n.w};
        return;
    }
    const float n = __ldg(a.kv_norm + i);
    after_previous();
    const float x = row_scale(a.sq, t, a.eps);
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < PARTS; ++q) v += p[(size_t) q * rows + QL + i];
    v *= x;
    const float r = 1.f / sqrtf(block_sum(v * v, sm) / HD + a.eps);
    v = v * r * n;
    const DslRow at = a.step->row[t];
    if (i >= HD - RD) v = turn(v, ((const float2*) a.rope)[t * (RD / 2) + ((i - (HD - RD)) >> 1)], i & 1);
    a.kv_new[(size_t) t * HD + i] = pk_fp8_store(v, i, a.win + ((size_t) at.seat * a.win_rows + (at.pos & a.win_mask)) * PK_FP8_ROW);
}

// One block per row: the angle as a float product, sin and cos in f64, as ds-ref.
__global__ void __launch_bounds__(32) k_trk_rope(const float* freqs, const DslStep* step, float* out) {
    const int t = blockIdx.x, k = threadIdx.x;
    let_next_start();
    const float f = __ldg(freqs + k);
    after_previous();
    double s, c;
    sincos((double) ((float) step->row[t].pos * f), &s, &c);
    ((float2*) out)[t * 32 + k] = float2{(float) c, (float) s};
}

// The KE largest keys, in order, a lower expert first on a tie; NaN = not there. sk[NE] holds the keys and lk[] NaN; thread i has key sk[i].
// First every warp ranks its 32, then the first of every warp are ranked among each other. out[] is written where there is one.
__device__ __forceinline__ void first_six(const float* sk, float* lk, int* li, int* out) {
    constexpr int NL = NE / 32 * KE;
    static_assert(NL % 4 == 0, "read four at a time");
    const int i = threadIdx.x, lane = i & 31, w = i >> 5;
    const auto rank = [](const float4* k, int n, float me, int at) {
        int r = 0;
#pragma unroll
        for (int q = 0; q < n; ++q) {
            const float4 v = k[q];
            r += (v.x > me || (v.x == me && 4 * q < at)) + (v.y > me || (v.y == me && 4 * q + 1 < at)) + (v.z > me || (v.z == me && 4 * q + 2 < at)) + (v.w > me || (v.w == me && 4 * q + 3 < at));
        }
        return r;
    };
    const float me = sk[i];
    const int r = rank((const float4*) sk + 8 * w, 8, me, lane);
    if (me == me && r < KE) {
        lk[w * KE + r] = me;
        li[w * KE + r] = i;
    }
    __syncthreads();
    if (i < NL && lk[i] == lk[i]) {
        const int r = rank((const float4*) lk, NL / 4, lk[i], i);
        if (r < KE) out[r] = li[i];
    }
    __syncthreads();
}

// One block per row, one thread per expert. With o.ahead.guess as many blocks more, which only rank the experts of the later layer.
__global__ void __launch_bounds__(NE) k_trk_pick(TrkPick a, TrkJobs o) {
    __shared__ __align__(16) float sk[NE], lk[NE / 32 * KE];
    __shared__ float ss[NE];
    __shared__ unsigned long long sb[NE];
    __shared__ int li[NE / 32 * KE], six[KE];
    const int i = threadIdx.x, T = a.t;
    const bool later = (int) blockIdx.x >= T;
    const int t = later ? blockIdx.x - T : blockIdx.x;
    let_next_start();
    const void* const* const table = o.table ? o.table : a.table;
    const float bias = __ldg((later ? o.ahead.bias : a.bias) + i), rho = a.sub ? a.sub->rho : 0.f, skip = a.sub ? a.sub->skip : 0.f;
    unsigned long long blob = table ? (unsigned long long) table[i] : 0ull;
    const uint32_t seq = o.seq ? *o.seq : 0u, first = o.ahead.came ? *o.ahead.first : 0u;
    after_previous();
    float part[PARTS];
#pragma unroll
    for (int q = 0; q < PARTS; ++q) part[q] = a.part[(size_t) (t * PARTS + q) * a.rows + (later ? NE : 0) + i];
    uint32_t came = 0;
    if (o.ahead.came && !later) {
        // written while this graph runs: each expert's entry is read once, by its thread and in one piece, and holds for the whole block
        came = *(const volatile uint32_t*) o.ahead.agreed;
        const uint4 c = __ldcg((const uint4*) o.ahead.came + i);
        if ((int) (came - c.z) >= 0 && (int) (c.z - first) >= 0) blob = (unsigned long long) c.y << 32 | c.x;
    }
    const float x = row_scale(a.sq, t, a.eps);
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < PARTS; ++q) s += part[q];
    s *= x;
    s = sqrtf(s > 20.f ? s : log1pf(expf(s)));
    if (!later) a.score[t * NE + i] = s;
    const float k = s + bias, key = isfinite(k) ? k : -INFINITY;  // ops.rs route_pick: a non-finite key ranks as -inf
    sk[i] = key;
    ss[i] = s;
    sb[i] = blob;
    if (i < NE / 32 * KE) lk[i] = NAN;
    __syncthreads();
    first_six(sk, lk, li, six);
    if (later) {
        if (i < KE) dss_tell(&o.ahead.guess->row[t][i], seq, six[i], __float_as_uint(sk[six[i]]));
        return;
    }
    int pk[KE];
    float sp[KE];
    bool here = true, mine = false;
#pragma unroll
    for (int r = 0; r < KE; ++r) {
        pk[r] = six[r];
        sp[r] = ss[pk[r]];
        here = here && sb[pk[r]];
        mine = mine || pk[r] == i;
    }
    int own = -1;  // (arrays in registers are indexed by constants only: anything else would put them on the stack)
#pragma unroll
    for (int r = 0; r < KE; ++r)
        if (i == r) own = pk[r];
    if (i < KE) a.own[t * KE + i] = own;
    if (rho > 0.f && !here) {
        // the best of the others that are in VRAM take the places of picks that are not, the weakest pick first
        __syncthreads();
        sk[i] = blob && !mine ? key : NAN;
        if (i < NE / 32 * KE) lk[i] = NAN;
        if (i < KE) six[i] = -1;
        __syncthreads();
        first_six(sk, lk, li, six);
        int n = 0;
        bool more = true;
#pragma unroll
        for (int r = KE - 1; r >= 0; --r) {
            if (!more || sb[pk[r]]) continue;
            const int c = six[n++];
            more = c >= 0 && ss[c] >= rho * sp[r];
            if (more) {
                pk[r] = c;
                sp[r] = ss[c];
            }
        }
    }
    float rw[KE], sum = 0.f, all = 0.f;
#pragma unroll
    for (int r = 0; r < KE; ++r) sum += sp[r];
#pragma unroll
    for (int r = 0; r < KE; ++r) {
        rw[r] = sp[r] / (sum + 1e-20f) * a.scale;
        all += rw[r];
        if (i == r) { a.picks[t * KE + r] = pk[r]; a.rw[t * KE + r] = rw[r]; }
    }
    if (!o.req) return;
    // the jobs of the product kernels: an expert that is not in VRAM gets zeros, and the host computes it (state 1), or nobody does (2)
    uint32_t n = 0, there = 0;
    int state = 0, e = 0;
    float weight = 0.f;
#pragma unroll
    for (int r = 0; r < KE; ++r) {
        const int is = sb[pk[r]] ? 0 : rw[r] < skip * all ? 2 : 1;
        n += is == 1;
        there |= (uint32_t) (is == 0) << r;
        if (i == r) { state = is; e = pk[r]; weight = rw[r]; }
    }
    if (i < KE && o.blob) o.blob[t * KE + i] = state ? nullptr : (const void*) sb[e];
    else if (i < KE) {
        const int r = i, at = t * KE + r;
        const uint8_t* base = (const uint8_t*) sb[e];
        const void *gate = base ? base : o.zero, *up = base ? base + o.up_off : o.zero, *down = base ? base + o.down_off : o.zero;
        const float* x = o.b.x + (size_t) t * D;
        float* gu = o.b.gu_part + (size_t) t * o.b.pstride;
        const float* act = o.b.act + (size_t) (r * T + t) * o.b.fe;
        float* dp = o.b.dpart + (size_t) at * o.b.nch_down * D;
        if (o.b.gu_table) {
            XbGroup& g = o.gu_groups[t];
            g.w[2 * r] = gate;
            g.w[2 * r + 1] = up;
            if (r == 0) { g.x = x; g.y = gu; g.nw = 2 * KE; g.xpart = nullptr; g.xnch = g.xnw = g.xj = 0; }
        } else {
            o.gu_jobs[2 * at] = {gate, x, gu + (size_t) (2 * r) * o.b.fe};
            o.gu_jobs[2 * at + 1] = {up, x, gu + (size_t) (2 * r + 1) * o.b.fe};
        }
        if (o.b.down_table) {
            XbGroup& g = o.down_groups[at];
            g.x = act; g.y = dp; g.nw = 1; g.w[0] = down; g.xpart = nullptr; g.xnch = g.xnw = g.xj = 0;
        } else {
            o.down_jobs[at] = {down, act, dp};
        }
    }
    if (i <= KE) dss_tell(&o.req->row[t][i], seq, i < KE ? state << 18 | own << 9 | e : 0, i < KE ? __float_as_uint(weight) : came);
    if (i == 0) {
        o.n_miss[t] = n;
        if (o.here) o.here[t] = there;
    }
    if (n && o.x_host) {
        float4 v[(D / 4 + NE - 1) / NE];
#pragma unroll
        for (int j = 0; j < (D / 4 + NE - 1) / NE; ++j)
            if (i + j * NE < D / 4) v[j] = ((const float4*) o.b.x)[t * (D / 4) + i + j * NE];
#pragma unroll
        for (int j = 0; j < (D / 4 + NE - 1) / NE; ++j)
            if (i + j * NE < D / 4) ((float4*) o.x_host)[t * (D / 4) + i + j * NE] = v[j];
        __syncthreads();
        if (i == 0) {
            __threadfence_system();
            dss_tell(&o.req->row[t][KE + 1], seq, 0, 0);
        }
    }
}

// grid (fs / 256, T).
__global__ void __launch_bounds__(256) k_trk_act(const float* gu, const float* sq, float* act, int fs, int T, float eps, float lim) {
    const int t = blockIdx.y, i = t * fs + blockIdx.x * 256 + threadIdx.x;
    const float r = row_scale(sq, t, eps), g = fminf(gu[i] * r, lim), u = fminf(fmaxf(gu[T * fs + i] * r, -lim), lim);
    act[i] = g / (1.f + expf(-g)) * u;
}

// Thread = element e of stream s. Three sums per stream and row: h w key, h h, key key.
__global__ void __launch_bounds__(HC * 32) k_trk_gates(const float* h, const float* kv, const float* gw, float* gate, float eps, int T, float* part, uint32_t* counter) {
    __shared__ float tot[TM][32];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, e = blockIdx.x * 32 + lane;
    let_next_start();
    const float w = __ldg(gw + s * D + e);
    after_previous();
    for (int t = 0; t < T; ++t) {
        const float a = h[(size_t) (t * HC + s) * D + e], k = kv[(size_t) (t * (HC + 1) + s) * D + e];
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = 0.f;
        v[0] = a * w * k;
        v[1] = a * a;
        v[2] = k * k;
        const float r = warp_sums(v);
        if (lane < 4) part[(size_t) (t * NB + blockIdx.x) * 32 + s * 4 + lane] = r;
    }
    if (!last_block(counter)) return;
    totals<16>(part, T, tot);
    if (threadIdx.x < T * HC) {
        const int t = threadIdx.x / HC, k = threadIdx.x % HC;
        const float* q = tot[t] + 4 * k;
        const double dot = (double) q[0] * (1.0 / sqrt((double) q[1] / D + (double) eps)) * (1.0 / sqrt((double) q[2] / D + (double) eps)) / sqrt((double) D);
        gate[threadIdx.x] = (float) (1.0 / (1.0 + exp(-copysign(sqrt(fmax(fabs(dot), 1e-6)), dot))));
    }
    if (threadIdx.x == 0) *counter = 0;
}
}  // namespace

extern "C" int32_t trk_hc(const TrkHc* a, void* stream) {
    if (a->t < 1 || a->t > TM || (a->dpart && (a->nch < 1 || a->nch > NCH)) || (a->y && (!a->dst || !a->pmix)) || (a->eg_kv && !a->dst) || a->dst == a->src || (a->pre && !a->x) || (a->fn && !a->pre) || !a->fn != !a->norm)
        return dsc_fail_(cudaErrorInvalidValue, "trk_hc: arguments");
    const dim3 g(NB);
    const bool swap = a->swap.mine;
    if (swap && (!a->y || !a->swap.theirs || !a->swap.err)) return dsc_fail_(cudaErrorInvalidValue, "trk_hc: a swap of what");
    if (swap) CK(a->fn ? pdl_launch(k_trk_hc<true, true, true>, g, HC * 32, stream, *a) : pdl_launch(k_trk_hc<true, false, true>, g, HC * 32, stream, *a));
    else if (a->fn) CK(a->y ? pdl_launch(k_trk_hc<true, true, false>, g, HC * 32, stream, *a) : pdl_launch(k_trk_hc<false, true, false>, g, HC * 32, stream, *a));
    else CK(pdl_launch(k_trk_hc<true, false, false>, g, HC * 32, stream, *a));
    return 0;
}

extern "C" int32_t trk_mix(const TrkMix* a, void* stream) {
    if (a->t < 1 || a->t > TM || a->iters < 1) return dsc_fail_(cudaErrorInvalidValue, "trk_mix: arguments");
    k_trk_mix<<<1, TM * 32, 0, (cudaStream_t) stream>>>(*a);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t trk_act(const float* gu, const float* sq, float* act, int32_t fs, int32_t t, float eps, float lim, void* stream) {
    if (t < 1 || t > TM || fs < 256 || fs % 256) return dsc_fail_(cudaErrorInvalidValue, "trk_act: rows or units");
    k_trk_act<<<dim3(fs / 256, t), 256, 0, (cudaStream_t) stream>>>(gu, sq, act, fs, t, eps, lim);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t trk_rope(const float* freqs, const DslStep* step, float* out, int32_t t, void* stream) {
    if (t < 1 || t > TM) return dsc_fail_(cudaErrorInvalidValue, "trk_rope: rows");
    CK(pdl_launch(k_trk_rope, dim3(t), 32, stream, freqs, step, out));
    return 0;
}

extern "C" int32_t trk_proj(const TrkProj* a, void* stream) {
    int rows = 0;
    for (const auto& g : a->seg) {
        if (g.rows % 8 || (g.rows && ((g.fmt != F_Q8_0 && g.fmt != F_BF16 && g.fmt != F_F32) || (uintptr_t) g.w % 16))) return dsc_fail_(cudaErrorInvalidValue, "trk_proj: a matrix");
        rows += g.rows;
    }
    const bool wide = a->seg[0].fmt == F_F32;  // then it is the only one
    if (a->t < 1 || a->t > TM || rows != a->rows || (wide && rows != a->seg[0].rows)) return dsc_fail_(cudaErrorInvalidValue, "trk_proj: rows");
    const auto go = [&](auto narrow, auto f32) { return pdl_launch(wide ? f32 : narrow, dim3(rows / 8, PARTS), 256, stream, *a); };
    CK(a->t == 1   ? go(k_trk_proj<1, false>, k_trk_proj<1, true>)
       : a->t == 2 ? go(k_trk_proj<2, false>, k_trk_proj<2, true>)
       : a->t <= 4 ? go(k_trk_proj<4, false>, k_trk_proj<4, true>)
                   : go(k_trk_proj<TM, false>, k_trk_proj<TM, true>));
    return 0;
}

extern "C" int32_t trk_qkv(const TrkQkv* a, void* stream) {
    if (a->t < 1 || a->t > TM) return dsc_fail_(cudaErrorInvalidValue, "trk_qkv: rows");
    CK(pdl_launch(k_trk_qkv, dim3(2, a->t), HD, stream, *a));
    return 0;
}

extern "C" int32_t trk_pick(const TrkPick* a, const TrkJobs* jobs, void* stream) {
    const bool guess = jobs && jobs->ahead.guess;
    if (a->t < 1 || a->t > TM || (jobs && !a->sub) || a->rows < (guess ? 2 : 1) * NE) return dsc_fail_(cudaErrorInvalidValue, "trk_pick: arguments");
    CK(pdl_launch(k_trk_pick, dim3(guess ? 2 * a->t : a->t), NE, stream, *a, jobs ? *jobs : TrkJobs{}));
    return 0;
}

extern "C" int32_t trk_gates(const float* h, const float* kv, const float* gw, float* gate, float eps, int32_t t, float* part, uint32_t* counter, void* stream) {
    CK(pdl_launch(k_trk_gates, dim3(NB), HC * 32, stream, h, kv, gw, gate, eps, t, part, counter));
    return 0;
}
