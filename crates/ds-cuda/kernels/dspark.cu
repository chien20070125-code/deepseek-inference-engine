// The DSpark drafter, see dspark.h. Written for speed: f32 sums, one launch wherever no weight product separates two steps. Every
// reduction runs in a fixed order, so runs are bit-identical. A draft cannot change the text (the trunk checks it), so it has to
// give ds-ref's drafts on nearly every step, not its bits.
//
// Two tricks keep whole-vector steps out of the way: a kernel's last block adds the partial sums of all blocks (last_block), and a
// normalised vector is passed on as (x, r): r = 1 / rms is known only at the end, so the next product multiplies its sums by r.
#include "dspark.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <climits>
#include <cmath>
#include <cstring>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = DSD_DIM, HC = 4, HD = 512, NH = 64, QL = 1280, QB = NH * HD, OL = 1024, OG = 8, OGIN = QB / OG;
constexpr int NE = 128, KE = 3, FF = 2304, WIN = 128, SLOTS = 256, MIX = 24, RD = 64, MK = 256;
constexpr int TD = DSD_ROWS, NB = DSD_BLOCKS, QKV = QL + HD, GATES = 2 * FF + NE;
constexpr int HCB = D / 128;                 // blocks of k_hc
constexpr int ATT_CH = 16, ATT_HG = 8;       // KV rows and heads of a block of k_attn
constexpr int ATT_NCH = (WIN + TD + ATT_CH - 1) / ATT_CH, ATT_PART = 4 + HD;
constexpr int TOP = DSD_TOP, CAND = 512, CHB = 512;  // chain_draw: tokens drawn from, room for candidates; most blocks of k_chain

// Device copy of what the host sets for a step.
struct Step {
    int p0, seat;
    float stop, temp;
    uint32_t seq;
    double u[TD];
    int spos, sseat, srows;
};
struct MxJob {
    int expert, n, pick[TD], pad;            // the picks (row * KE + rank) that use this expert
};
struct MxJobs {
    int n, pad[3];
    MxJob j[TD * KE];
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ void bf8(const uint4& u, float (&f)[8]) {
    f[0] = bf_lo(u.x); f[1] = bf_hi(u.x); f[2] = bf_lo(u.y); f[3] = bf_hi(u.y);
    f[4] = bf_lo(u.z); f[5] = bf_hi(u.z); f[6] = bf_lo(u.w); f[7] = bf_hi(u.w);
}
__device__ __forceinline__ float dot4(const float4& a, const float4& b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }
__device__ __forceinline__ void axpy4(float a, const float4& x, float4& y) {
    y.x = fmaf(a, x.x, y.x); y.y = fmaf(a, x.y, y.y); y.z = fmaf(a, x.z, y.z); y.w = fmaf(a, x.w, y.w);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    return v;
}
// Afterwards lane l holds the warp's sum of v[l] (31 shuffles instead of 32 x 5).
__device__ __forceinline__ float warp_scatter(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float keep = hi ? v[i + o] : v[i], give = hi ? v[i] : v[i + o];
            v[i] = keep + __shfl_xor_sync(~0u, give, o);
        }
    }
    return v[0];
}
// The block's sum in every thread; sm: one float per warp.
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < (int) blockDim.x >> 5; ++i) r += sm[i];
    return r;
}
// The larger value wins, on a tie the lower index.
__device__ __forceinline__ void best_of(float& v, int& i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}
__device__ __forceinline__ void block_best(float& v, int& i, float* sv, int* si) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(~0u, v, o);
        const int i2 = __shfl_xor_sync(~0u, i, o);
        best_of(v, i, v2, i2);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    for (int w = 0; w < (int) blockDim.x >> 5; ++w) best_of(v, i, sv[w], si[w]);
}
// True in one block of the grid, after every block's writes are visible. The last block sets the counter back to 0.
__device__ __forceinline__ bool last_block(unsigned* count) {
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(count, 1u) == gridDim.x * gridDim.y - 1;
        if (last) { *count = 0; __threadfence(); }
    }
    __syncthreads();
    return last;
}
// v rounded to FP8 (E4M3) with a power-of-two scale; amax: the largest |v| of the 32 values that share the scale.
__device__ __forceinline__ float fp8_scale(float amax) {
    int e;
    const float m = frexpf(fmaxf(amax, 1e-4f) / 448.f, &e);
    return ldexpf(1.f, m == 0.5f ? e - 1 : e);
}
__device__ __forceinline__ float fp8(float v, float s) {
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(fminf(fmaxf(v / s, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3))) * s;
}
__device__ __forceinline__ void rope(float& a, float& b, int pos, float f, bool inverse) {
    float x = (float) pos * f, s, c;
    x -= 6.28318530717958648f * rintf(x * 0.159154943091895336f);
    sincosf(x, &s, &c);
    if (inverse) s = -s;
    const float re = a * c - b * s, im = a * s + b * c;
    a = re;
    b = im;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------- products
// Everything is multiplied in integers (dp4a: four products of 8 bits and their sum in one instruction). The input of a product is an X8: a
// code of -127 .. 127 per value and, for 32 values, a scale and scale * sum of the codes. The codes of 32 values lie as `nib` says, the
// order in which the values of an MXFP4 block come out of its nibbles; the dense matrices are stored to fit it (dspark.rs, b4), and
// only the output head, in Q5_K, wants its input `plain`, one after another. What this rounds away costs a draft now and then, not the text.
struct X8 {
    uint8_t* q;
    float2* m;
};
__device__ __forceinline__ int nib(int v) { return (v & 12) * 2 + (v & 3) * 2 + ((v >> 4) & 1); }
// A warp holds the values 32 g .. 32 g + 31 of the vector.
__device__ __forceinline__ void to_x8(const X8& x, size_t g, float v) {
    const int lane = threadIdx.x & 31;
    const float am = warp_max(fabsf(v));
    const int c = am > 0.f ? (int) rintf(v * (127.f / am)) : 0;
    int sum = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    x.q[g * 32 + nib(lane)] = (uint8_t) c;
    const float s = am * (1.f / 127.f);
    if (lane == 0) x.m[g] = float2{s, s * (float) sum};
}
// The same for lanes of 4 values: a lane holds the values 4 at .. 4 at + 3, eight lanes in a row 32 of them.
__device__ __forceinline__ void to_x8(const X8& x, size_t at, const float4& v, bool plain) {
    const float f[4] = {v.x, v.y, v.z, v.w};
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
    const float up = am > 0.f ? 127.f / am : 0.f, s = am * (1.f / 127.f);
    const int first = (int) (at & 7) * 4;
    uint8_t* q = x.q + (at >> 3) * 32;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = (int) rintf(f[k] * up);
        sum += c;
        q[plain ? first + k : nib(first + k)] = (uint8_t) c;
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if (first == 0) x.m[at >> 3] = float2{s, s * (float) sum};
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// c + the products of the four bytes, x signed
__device__ __forceinline__ int dot_s(uint32_t w, uint32_t x, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(x), "r"(c));
    return r;
}
__device__ __forceinline__ int dot_u(uint32_t w, uint32_t x, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(x), "r"(c));
    return r;
}

// y[t][row] = r[t] * sum_i W[row][i] x[t][i] for the matrices w[j] (j = blockIdx.y); y: rows of ys. W in 4 bits: signed codes, one scale for
// 32 columns of a row. A code that is moved to the upper half of its byte is a signed byte, 16 times as large. A warp takes R rows, a lane 16 values of each a step: the lanes 0 .. 15 one group of 256 columns, the others the next
// one. OUT8 (R = 4, so that a block has 32 rows): the results become the input of the next product.
struct DenseArgs {
    const uint8_t* w[OG];
    const uint16_t* s[OG];
    X8 x[OG];
    float* y[OG];
    X8 y8;           // [t][j * rows + row]
    const float* r;  // null: 1
    int rows, k, ys;
};
template <int T, int R, bool OUT8>
__global__ void __launch_bounds__(256) k_dense(DenseArgs a) {
    static_assert(!OUT8 || (R == 4 && T <= 8));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row0 = (blockIdx.x * 8 + warp) * R, j = blockIdx.y, half = lane >> 4;
    if (row0 >= a.rows) return;
    const int w16 = a.k / 16, n = a.k / 256;
    const uint2* w = (const uint2*) a.w[j] + (size_t) row0 * w16 + lane;
    const uint16_t* s = a.s[j] + (size_t) row0 * n * 8 + (lane >> 1);
    const uint4* x = (const uint4*) a.x[j].q + lane;
    const float2* m = a.x[j].m + (lane >> 1);
    float acc[T * R];
#pragma unroll
    for (int i = 0; i < T * R; ++i) acc[i] = 0.f;
    for (int g = 0; g + half < n; g += 2) {
        uint4 u[R];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 c = __ldg(w + r * w16 + g * 16);
            const uint32_t m = 0xf0f0f0f0u;
            u[r] = make_uint4(c.x << 4 & m, c.x & m, c.y << 4 & m, c.y & m);
            d[r] = bf_lo(__ldg(s + (r * n + g) * 8));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 p = __ldg(x + t * w16 + g * 16);
            const float q = __ldg(&m[t * (a.k / 32) + g * 8].x);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int v = dot_s(u[r].w, p.w, dot_s(u[r].z, p.z, dot_s(u[r].y, p.y, dot_s(u[r].x, p.x, 0))));
                acc[t * R + r] = fmaf(d[r] * q, (float) v, acc[t * R + r]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < T * R; ++i) {
        acc[i] = warp_sum(acc[i]);
        if (a.r) acc[i] *= a.r[i / R];
    }
    if (OUT8) {
        __shared__ float res[T][32];
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < T * R; ++i) res[i / R][warp * R + i % R] = acc[i];
        __syncthreads();
        if (warp < T) to_x8(a.y8, ((size_t) warp * a.ys + j * a.rows) / 32 + blockIdx.x, res[warp][lane]);
    } else if (lane == 0) {
#pragma unroll
        for (int i = 0; i < T * R; ++i) a.y[j][(size_t) (i / R) * a.ys + row0 + i % R] = acc[i];
    }
}
// `t` rows of x.
int32_t dense(const DenseArgs& a, int njobs, int t, cudaStream_t s) {
    const bool out8 = a.y8.q;
    const dim3 g((a.rows + (out8 ? 31 : 7)) / (out8 ? 32 : 8), njobs);
    switch (t) {
#define DENSE(T) case T: if (out8) k_dense<T, 4, true><<<g, 256, 0, s>>>(a); else k_dense<T, 1, false><<<g, 256, 0, s>>>(a); break;
        DENSE(1) DENSE(2) DENSE(3) DENSE(4) DENSE(5) DENSE(8)
#undef DENSE
        default: return dsc_fail_(cudaErrorInvalidValue, "dense: rows of x");
    }
    CK(cudaGetLastError());
    return 0;
}
// The codes of row `at` of a matrix `w` of rows0 x k, and its scales, which lie behind all codes.
const uint8_t* codes(const void* w, size_t at, int k) { return (const uint8_t*) w + at * k / 2; }
const uint16_t* scales(const void* w, size_t rows0, size_t at, int k) { return (const uint16_t*) codes(w, rows0, k) + at * k / 32; }
// The product with one matrix of `rows` x k.
int32_t dense1(const void* w, const X8& x, const float* r, float* y, int rows, int k, int t, cudaStream_t s) {
    return dense(DenseArgs{{codes(w, 0, k)}, {scales(w, rows, 0, k)}, {x}, {y}, {}, r, rows, k, rows}, 1, t, s);
}

// Routed experts, each read once for all rows that picked it (blockIdx.y = job): y[pick][row] = r * sum_i W[row][i] x[.][i], x by
// pick, or by the row of the pick (r != null: gate and up, which see the block's input). A warp takes R rows, a lane one 32-value block of
// each a step.
struct MxArgs {
    const uint4* q;
    const uint8_t* e;
    X8 x;
    const float* r;
    float* y;
    const MxJobs* jobs;
    int rows, k;
};
template <int R>
__global__ void __launch_bounds__(256) k_mx(MxArgs a) {
    if ((int) blockIdx.y >= a.jobs->n) return;
    const MxJob jb = a.jobs->j[blockIdx.y];
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, nb = a.k / 32;
    const size_t at = ((size_t) jb.expert * a.rows + row0) * nb;
    const uint4* xp[TD];
    const float2* mp[TD];
    float acc[TD * R];
#pragma unroll
    for (int i = 0; i < TD * R; ++i) acc[i] = 0.f;
#pragma unroll
    for (int u = 0; u < TD; ++u) {
        const size_t p = a.r ? jb.pick[u] / KE : jb.pick[u];
        xp[u] = (const uint4*) a.x.q + p * nb * 2;
        mp[u] = a.x.m + p * nb;
    }
    for (int b = lane; b < nb; b += 32) {
        uint32_t w[R][8];
        float sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 v = __ldg(a.q + at + r * nb + b);
            const uint32_t ex = __ldg(a.e + at + r * nb + b), q[4] = {v.x, v.y, v.z, v.w};
            // A code is a sign bit and 0 .5 1 1.5 2 3 4 6. As a byte: 12 + twice its value, out of tables of 8 bytes for either sign; so the
            // block's scale is halved. s: 0xff where the sign bit is set, else 0x80, and bit 7 of the tables is 0.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t h = i & 1 ? q[i >> 1] >> 16 : q[i >> 1], c = h & 0x7777u, s = prmt(0x80808080u, 0x80808080u, h);
                w[r][i] = (prmt(0x0f0e0d0cu, 0x18141210u, c) & ~s) | (prmt(0x090a0b0cu, 0x00040608u, c) & s);
            }
            sc[r] = __uint_as_float(ex < 2 ? 0x00200000u << ex : (ex - 1) << 23);
        }
#pragma unroll
        for (int u = 0; u < TD; ++u) {
            if (u >= jb.n) break;
            const uint4 x0 = __ldg(xp[u] + 2 * b), x1 = __ldg(xp[u] + 2 * b + 1);
            const float2 m = __ldg(mp[u] + b);
            const float off = -12.f * m.y;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* v = w[r];
                const int d0 = dot_u(v[3], x0.w, dot_u(v[2], x0.z, dot_u(v[1], x0.y, dot_u(v[0], x0.x, 0))));
                const int d1 = dot_u(v[7], x1.w, dot_u(v[6], x1.z, dot_u(v[5], x1.y, dot_u(v[4], x1.x, 0))));
                acc[u * R + r] = fmaf(sc[r], fmaf(m.x, (float) (d0 + d1), off), acc[u * R + r]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TD * R; ++i) {
        const int u = i / R;
        if (u >= jb.n) break;
        const float v = warp_sum(acc[i]);
        if (lane == 0) a.y[(size_t) jb.pick[u] * a.rows + row0 + i % R] = a.r ? v * a.r[jb.pick[u] / KE] : v;
    }
}
int32_t mx(const MxArgs& a, int picks, cudaStream_t s) {
    k_mx<2><<<dim3(a.rows / 16, picks), 256, 0, s>>>(a);
    CK(cudaGetLastError());
    return 0;
}

// The trunk's output head, y[t][row] = sum_i W[row][i] x[t][i]. Q5_K: 176 bytes for 256 values: d and dmin (f16), eight scales and eight mins
// of 6 bits, the high bits of the codes, their low nibbles. A warp takes two rows; a step is four of these blocks, a lane has 2 x 16 values of
// one: 16 h .. 16 h + 15 of the 32 values that share a scale, for the scales 2 p and 2 p + 1.
template <int T>
__global__ void __launch_bounds__(256) k_head(const uint8_t* __restrict__ w, X8 x, float* __restrict__ y, int rows, int k) {
    constexpr int R = 2;
    const int lane = threadIdx.x & 31, p = lane & 3, h = (lane >> 2) & 1, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, nb = k >> 8;
    if (row0 >= rows) return;
    float acc[T * R];
#pragma unroll
    for (int i = 0; i < T * R; ++i) acc[i] = 0.f;
    for (int b = lane >> 3; b < nb; b += 4) {
        uint32_t q[R][2][4];
        float d1[R][2], c[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* at = w + ((size_t) (row0 + r) * nb + b) * 176;
            const uint4 H = __ldg((const uint4*) at), hi = __ldg((const uint4*) (at + 16 + 16 * h)), lo = __ldg((const uint4*) (at + 48 + 32 * p + 16 * h));
            const uint32_t s4 = p < 2 ? H.y & 0x3f3f3f3f : (H.w & 0x0f0f0f0f) | ((H.y >> 2) & 0x30303030);
            const uint32_t m4 = p < 2 ? H.z & 0x3f3f3f3f : ((H.w >> 4) & 0x0f0f0f0f) | ((H.z >> 2) & 0x30303030);
            const float d = __half2float(__ushort_as_half((unsigned short) (H.x & 0xffff))), dm = __half2float(__ushort_as_half((unsigned short) (H.x >> 16)));
            const uint32_t L[4] = {lo.x, lo.y, lo.z, lo.w}, U[4] = {hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int bit = 8 * (2 * (p & 1) + s);
                d1[r][s] = d * (float) ((s4 >> bit) & 0xff);
                c[r][s] = h ? 0.f : -dm * (float) ((m4 >> bit) & 0xff);
#pragma unroll
                for (int i = 0; i < 4; ++i) q[r][s][i] = ((L[i] >> (4 * s)) & 0x0f0f0f0fu) | (((U[i] >> (2 * p + s)) & 0x01010101u) << 4);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int g = t * (k / 32) + b * 8 + 2 * p + s;
                const uint4 v = __ldg((const uint4*) x.q + 2 * g + h);
                const float2 m = __ldg(x.m + g);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int e = dot_u(q[r][s][3], v.w, dot_u(q[r][s][2], v.z, dot_u(q[r][s][1], v.y, dot_u(q[r][s][0], v.x, 0))));
                    acc[t * R + r] = fmaf(c[r][s], m.y, fmaf(d1[r][s] * m.x, (float) e, acc[t * R + r]));
                }
            }
    }
#pragma unroll
    for (int i = 0; i < T * R; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0) y[(size_t) (i / R) * rows + row0 + i % R] = v;
    }
}
int32_t head(const void* w, const X8& x, float* y, int rows, int t, cudaStream_t s) {
    const uint8_t* q = (const uint8_t*) w;
    switch (t) {
#define HEAD(T) case T: k_head<T><<<rows / 16, 256, 0, s>>>(q, x, y, rows, D); break;
        HEAD(1) HEAD(2) HEAD(3) HEAD(4) HEAD(5)
#undef HEAD
        default: return dsc_fail_(cudaErrorInvalidValue, "head: rows");
    }
    CK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- hyper-connections
struct HcArgs {
    const float* h;                         // [TD][4][D]
    const float *y, *dn, *rw;               // apply y [TD][D] (+ sum_e rw[t][e] dn[t * KE + e]); y null: h stays as it is
    const float* pm;                        // [TD][24], the mix to apply: pre, post, comb
    float* hout;
    const float *fn, *scale, *base;         // the next mix, from the new streams (fn null: none)
    float* mix;
    const float* norm;                      // x = pre-mix * norm, rx = 1 / rms(pre-mix)
    X8 x;
    float* rx;
    bool plain;                             // the order of x's codes
    const float* confw;                     // confa[t] = confw . pre-mix (null: not wanted)
    float* confa;
    float eps, hc_eps;
    int iters;
    float* part;                            // [HCB][TD][32]
    unsigned* count;
};
// A block takes 128 elements of the 4 streams: warp = stream, lane = 4 elements.
__global__ void __launch_bounds__(128) k_hc(HcArgs a) {
    constexpr int D4 = D / 4;
    __shared__ float red[HC][TD][32];
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5, e = blockIdx.x * 32 + lane;
    float4 f[MIX];
    if (a.fn)
#pragma unroll
        for (int m = 0; m < MIX; ++m) f[m] = __ldg((const float4*) a.fn + (m * HC + s) * D4 + e);
    const float4 nw = __ldg((const float4*) a.norm + e), cw = a.confw ? __ldg((const float4*) a.confw + e) : float4{};
#pragma unroll
    for (int t = 0; t < TD; ++t) {
        const float* m = a.pm + t * MIX;
        const float4* hp = (const float4*) a.h + (size_t) t * D + e;  // a stream is D / 4 of them, a row D
        float4 hv[HC];
#pragma unroll
        for (int k = 0; k < HC; ++k) hv[k] = hp[k * D4];
        if (a.y) {
            float4 y = ((const float4*) a.y)[t * D4 + e], nh[HC];
            if (a.dn)
#pragma unroll
                for (int r = 0; r < KE; ++r) axpy4(a.rw[t * KE + r], ((const float4*) a.dn)[(t * KE + r) * D4 + e], y);
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                nh[k] = float4{};
                axpy4(m[HC + k], y, nh[k]);
#pragma unroll
                for (int j = 0; j < HC; ++j) axpy4(m[2 * HC + j * HC + k], hv[j], nh[k]);
            }
#pragma unroll
            for (int k = 0; k < HC; ++k) hv[k] = nh[k];
        }
        const float4 own = s == 0 ? hv[0] : s == 1 ? hv[1] : s == 2 ? hv[2] : hv[3];
        if (a.y) ((float4*) a.hout)[(size_t) t * D + s * D4 + e] = own;
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = i < MIX && a.fn ? dot4(f[i], own) : 0.f;
        v[24] = dot4(own, own);
        if (s == 0) {
            float4 p = {};
#pragma unroll
            for (int k = 0; k < HC; ++k) axpy4(m[k], hv[k], p);
            to_x8(a.x, t * D4 + e, float4{p.x * nw.x, p.y * nw.y, p.z * nw.z, p.w * nw.w}, a.plain);
            v[25] = dot4(p, p);
            v[26] = dot4(cw, p);
        }
        red[s][t][lane] = warp_scatter(v);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TD * 32; i += 128) {
        const int t = i >> 5, l = i & 31;
        a.part[blockIdx.x * TD * 32 + i] = red[0][t][l] + red[1][t][l] + red[2][t][l] + red[3][t][l];
    }
    if (!last_block(a.count)) return;
    __shared__ float tot[TD][32];
    for (int i = threadIdx.x; i < TD * 32; i += 128) {
        float v = 0.f;
#pragma unroll 8
        for (int b = 0; b < HCB; ++b) v += __ldcg(a.part + b * TD * 32 + i);
        tot[i >> 5][i & 31] = v;
    }
    __syncthreads();
    // half a warp finishes a row: lane = 4 j + k of comb
    const int row = 2 * s + (lane >> 4), i = lane & 15, t = row < TD ? row : TD - 1;
    if (2 * s >= TD) return;
    if (i == 0 && row < TD) {
        a.rx[t] = rsqrtf(tot[t][25] / D + a.eps);
        if (a.confw) a.confa[t] = tot[t][26];
    }
    if (!a.fn) return;
    const float r = rsqrtf(tot[t][24] / (HC * D) + a.eps);
    float* o = a.mix + t * MIX;
    if (i < 2 * HC && row < TD) {
        const float z = sigmoid(tot[t][i] * r * a.scale[i < HC ? 0 : 1] + a.base[i]);
        o[i] = i < HC ? z + a.hc_eps : 2.f * z;
    }
    float c = tot[t][2 * HC + i] * r * a.scale[2] + a.base[2 * HC + i];
    auto sum2 = [](float v, int o1, int o2) {
        v += __shfl_xor_sync(~0u, v, o1);
        return v + __shfl_xor_sync(~0u, v, o2);
    };
    float top = fmaxf(c, __shfl_xor_sync(~0u, c, 1));
    top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
    c = expf(c - top);
    c = c / sum2(c, 1, 2) + a.hc_eps;
    c /= sum2(c, 4, 8) + a.hc_eps;
    for (int it = 1; it < a.iters; ++it) {
        c /= sum2(c, 1, 2) + a.hc_eps;
        c /= sum2(c, 4, 8) + a.hc_eps;
    }
    if (row < TD) o[2 * HC + i] = c;
}

// ---------------------------------------------------------------- attention
// Row t of x (v * norm) and r = 1 / rms(v), of n values (a multiple of 256). block 256.
__device__ __forceinline__ void norm_split(const float* v, const float* norm, const X8& x, int t, float* r, int n, float eps, float* sm) {
    float q = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) {
        q = fmaf(v[i], v[i], q);
        to_x8(x, ((size_t) t * n + i) >> 5, v[i] * norm[i]);
    }
    q = block_sum(q, sm);
    if (threadIdx.x == 0) *r = rsqrtf(q / n + eps);
}
// The KV row of a position: norm, rope on the last 64 values, FP8; stored as BF16 (exact). block 256.
__device__ __forceinline__ void kv_row(const float* v, const float* norm, const float* freqs, int pos, float eps, uint16_t* out, float* sm) {
    const int i = threadIdx.x;
    float a[2] = {v[i], v[256 + i]};
    const float r = rsqrtf(block_sum(a[0] * a[0] + a[1] * a[1], sm) / HD + eps);
    a[0] *= r * norm[i];
    a[1] *= r * norm[256 + i];
    if (i >= 256 - RD) {  // whole warps
        const float b = __shfl_xor_sync(~0u, a[1], 1);
        float re = i & 1 ? b : a[1], im = i & 1 ? a[1] : b;
        rope(re, im, pos, freqs[(i - (256 - RD)) >> 1], false);
        a[1] = i & 1 ? im : re;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) out[256 * k + i] = (uint16_t) (__float_as_uint(fp8(a[k], fp8_scale(warp_max(fabsf(a[k]))))) >> 16);
}
// After the q_a | kv product: the query's norm (blockIdx.y = 0) and the KV rows of the block itself (1). grid (TD, 2).
__global__ void __launch_bounds__(256) k_qkv(const float* __restrict__ v, const float* __restrict__ qnorm, const float* __restrict__ kvnorm,
                                             const float* __restrict__ freqs, const Step* __restrict__ st, float eps, X8 qx, float* __restrict__ qr,
                                             uint16_t* __restrict__ kv) {
    __shared__ float sm[8];
    const int t = blockIdx.x;
    if (blockIdx.y == 0) norm_split(v + t * QKV, qnorm, qx, t, qr + t, QL, eps, sm);
    else kv_row(v + t * QKV + QL, kvnorm, freqs, st->p0 + t, eps, kv + t * HD, sm);
}
// Attention: every row sees the window rows of the last 128 seeded positions, then all rows of the block. Softmax with a sink, inverse
// rope, FP8, in two kernels as in the trunk (layer.cu): k_attn takes 16 KV rows for 8 heads of a row and leaves per head the largest
// score m, sum exp(score - m) and sum exp(score - m) row; k_attn_out adds these up.
struct AttArgs {
    const float* q;                     // [TD][QB]
    const uint16_t *ring, *cur;         // BF16
    const float *sinks, *freqs;
    const Step* st;
    float* part;                        // [TD][ATT_NCH][NH][ATT_PART]
    X8 o;                               // [group][TD][head of the group][512]
};
// grid (ATT_NCH, NH / ATT_HG, TD), a warp per head.
__global__ void __launch_bounds__(256) k_attn(AttArgs a) {
    __shared__ float kv[ATT_CH][HD];
    const int c = blockIdx.x, t = blockIdx.z, tid = threadIdx.x, lane = tid & 31, h = blockIdx.y * ATT_HG + (tid >> 5), r0 = c * ATT_CH;
    const int p0 = a.st->p0, nw = p0 < WIN ? p0 : WIN, n = nw + TD;
    if (r0 >= n) return;
    float qv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qv[i] = a.q[(size_t) t * QB + h * HD + lane + 32 * i];
#pragma unroll
    for (int i = 0; i < RD / 32; ++i) {  // the last RD values: lanes 2 j and 2 j + 1 hold a pair
        float& v = qv[(HD - RD) / 32 + i];
        const float w = __shfl_xor_sync(~0u, v, 1);
        float re = lane & 1 ? w : v, im = lane & 1 ? v : w;
        rope(re, im, p0 + t, a.freqs[16 * i + (lane >> 1)], false);
        v = lane & 1 ? im : re;
    }
    {
        // 16 threads unpack a row, each every 16th word of 16 bytes
        const int rr = tid >> 4, part = tid & 15, row = r0 + rr;
        float4* dst = (float4*) kv[rr];
        const uint16_t* src = row < nw ? a.ring + ((size_t) a.st->seat * NB * SLOTS + ((p0 - nw + row) & (SLOTS - 1))) * HD : a.cur + (row - nw) * HD;
#pragma unroll
        for (int k = 0; k < HD / 8 / 16; ++k) {
            const int i = part + 16 * k;
            float f[8] = {};
            if (row < n) bf8(((const uint4*) src)[i], f);
            dst[2 * i] = float4{f[0], f[1], f[2], f[3]};
            dst[2 * i + 1] = float4{f[4], f[5], f[6], f[7]};
        }
    }
    __syncthreads();
    float v[ATT_CH];
#pragma unroll
    for (int r = 0; r < ATT_CH; ++r) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) s = fmaf(qv[i], kv[r][lane + 32 * i], s);
        v[r] = s;
    }
    // 16 sums over the warp at once: afterwards lanes 2 r' and 2 r' + 1 hold row r'
#pragma unroll
    for (int o = 16, n = 16; o >= 2; o >>= 1, n >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int j = 0; j < n / 2; ++j) {
            const float send = up ? v[j] : v[j + n / 2];
            v[j] = (up ? v[j + n / 2] : v[j]) + __shfl_xor_sync(~0u, send, o);
        }
    }
    float sc = (v[0] + __shfl_xor_sync(~0u, v[0], 1)) * 0.044194173824159216f;  // 1 / sqrt(512)
    if (r0 + (lane >> 1) >= n) sc = -INFINITY;
    const float m = warp_max(sc), e = sc == -INFINITY ? 0.f : expf(sc - m);
    const float l = warp_sum(lane & 1 ? 0.f : e);
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < ATT_CH; ++r) {
        const float p = __shfl_sync(~0u, e, 2 * r);
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = fmaf(p, kv[r][lane + 32 * i], o[i]);
    }
    float* out = a.part + ((size_t) (t * ATT_NCH + c) * NH + h) * ATT_PART;
    if (lane == 0) { out[0] = m; out[1] = l; }
#pragma unroll
    for (int i = 0; i < 16; ++i) out[4 + lane + 32 * i] = o[i];
}
// grid (NH, TD), 4 values a thread.
__global__ void __launch_bounds__(128) k_attn_out(AttArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, p0 = a.st->p0, nch = ((p0 < WIN ? p0 : WIN) + TD + ATT_CH - 1) / ATT_CH;
    const float* p = a.part + ((size_t) t * ATT_NCH * NH + h) * ATT_PART;
    constexpr size_t next = (size_t) NH * ATT_PART;
    float m = fmaxf(a.sinks[h], -1e30f);
#pragma unroll
    for (int c = 0; c < ATT_NCH; ++c) if (c < nch) m = fmaxf(m, p[c * next]);
    float den = expf(a.sinks[h] - m);
    float4 v = {};
#pragma unroll
    for (int c = 0; c < ATT_NCH; ++c) {
        if (c >= nch) break;
        const float f = expf(p[c * next] - m);
        den += p[c * next + 1] * f;
        axpy4(f, ((const float4*) (p + c * next))[1 + i], v);
    }
    v = float4{v.x / den, v.y / den, v.z / den, v.w / den};
    const int k = 2 * i - (HD - RD) / 2;
    if (k >= 0) {
        rope(v.x, v.y, p0 + t, a.freqs[k], true);
        rope(v.z, v.w, p0 + t, a.freqs[k + 1], true);
    }
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));  // 8 threads = 32 values = one FP8 block
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
    const float s = fp8_scale(am);
    to_x8(a.o, (((size_t) (h / 8) * TD + t) * OGIN + (h % 8) * HD) / 4 + i, float4{fp8(v.x, s), fp8(v.y, s), fp8(v.z, s), fp8(v.w, s)}, false);
}

// ---------------------------------------------------------------- MoE
// Top 3 of 128 by sqrt(softplus(l)) + bias (the lower index on a tie), their weights, and the jobs: every expert that one of the first
// `rows` rows picked, once. One warp per row.
__global__ void __launch_bounds__(TD * 32) k_route(const float* __restrict__ logits, const float* __restrict__ bias, float scale, int rows, int* __restrict__ picks,
                                                   float* __restrict__ rw, MxJobs* __restrict__ jobs) {
    __shared__ int pk[TD * KE], first[TD * KE];
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float sc[4], key[4], s[KE], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float l = logits[t * GATES + 2 * FF + 32 * i + lane];
        sc[i] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        key[i] = sc[i] + bias[32 * i + lane];
        if (!isfinite(key[i])) key[i] = -INFINITY;
    }
#pragma unroll
    for (int r = 0; r < KE; ++r) {
        float v = -INFINITY;
        int e = INT_MAX;
#pragma unroll
        for (int i = 0; i < 4; ++i) best_of(v, e, key[i], 32 * i + lane);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(~0u, v, o);
            const int e2 = __shfl_xor_sync(~0u, e, o);
            best_of(v, e, v2, e2);
        }
        const float own = (e & 31) == lane ? sc[(e >> 5) & 3] : 0.f;
        s[r] = __shfl_sync(~0u, own, e & 31);
        if ((e & 31) == lane) key[(e >> 5) & 3] = -INFINITY;
        sum += s[r];
        if (lane == 0) { pk[t * KE + r] = e; picks[t * KE + r] = e; }
    }
    if (lane < KE) {
        const float w = lane == 0 ? s[0] : lane == 1 ? s[1] : s[2];
        rw[t * KE + lane] = w / (sum + 1e-20f) * scale;
    }
    __syncthreads();
    const int p = threadIdx.x;
    if (p < TD * KE) {
        int f = p < rows * KE;
        for (int q = 0; q < p; ++q) f &= pk[q] != pk[p];
        first[p] = f;
    }
    __syncthreads();
    if (p == 0) {
        int n = 0;
        for (int q = 0; q < TD * KE; ++q) n += first[q];
        jobs->n = n;
    }
    if (p < TD * KE && first[p]) {
        int at = 0;
        for (int q = 0; q < p; ++q) at += first[q];
        MxJob j = {pk[p], 0, {}, 0};
        for (int q = p; q < rows * KE; ++q)
            if (pk[q] == pk[p]) jobs->j[at].pick[j.n++] = q;
        for (int q = j.n; q < TD; ++q) jobs->j[at].pick[q] = p;
        jobs->j[at].expert = j.expert;
        jobs->j[at].n = j.n;
    }
}
// act[pick][i] of the routed experts, then sh[t][i] of the shared one, for the first `rows` rows. block 256.
__global__ void k_swiglu(const float* __restrict__ gu, const float* __restrict__ gates, X8 act, X8 sh, float lim, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / FF, j = i - r * FF, t = r - TD * KE;  // t < 0: a routed one
    if (t < 0 ? r >= rows * KE : t >= rows) return;
    const float* p = t < 0 ? gu + (size_t) r * 2 * FF : gates + (size_t) t * GATES;
    const float g = fminf(p[j], lim), u = fminf(fmaxf(p[FF + j], -lim), lim);
    to_x8(t < 0 ? act : sh, (t < 0 ? i : i - TD * KE * FF) >> 5, g * sigmoid(g) * u);
}

// ---------------------------------------------------------------- start, Markov chain, result
__global__ void k_draft_in(const DsdHost* __restrict__ in, const float* __restrict__ noise, float* __restrict__ h, Step* __restrict__ st, int* __restrict__ tok) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const float4 v = t ? ((const float4*) noise)[e] : ((const float4*) in->draft.emb)[e];
#pragma unroll
    for (int s = 0; s < HC; ++s) ((float4*) h)[(size_t) t * D + s * (D / 4) + e] = v;
    if (t == 0 && e == 0) {
        st->p0 = in->draft.p0;
        st->seat = in->draft.seat;
        st->stop = in->draft.stop;
        st->temp = in->draft.temp;
        st->seq = in->draft.seq;
        for (int i = 0; i < TD; ++i) st->u[i] = in->draft.u[i];
        tok[0] = in->draft.y;
        for (int i = 1; i <= TD; ++i) tok[i] = -1;
        tok[TD + 1] = 0;
    }
}
struct ChainArgs {
    const uint16_t* w1;  // embedding of the token before, vocab x 256
    const void* w2;      // its bias on the next one, vocab x 256, in 8 bits
    float* logits;       // a draft that is drawn leaves them with the bias
    const float *rx, *confa, *confw;
    X8 e;                // the embedding
    float *conf, *cv, *cw;
    int *tok, *ci;       // tok: y, the drafts, then 1 when the chain has stopped
    int* top;            // what the drafts were drawn from: DsdHost.out.id, then .w
    unsigned* count;
    const Step* st;
    int vocab, rows, t;
};
// Row t's embedding of the token before it and its confidence; below `stop` the chain ends here. By one block of 256.
__device__ __forceinline__ void chain_next(const ChainArgs& a, int t, int id, float* sm) {
    const float v = __uint_as_float((uint32_t) a.w1[(size_t) id * MK + threadIdx.x] << 16);
    to_x8(a.e, threadIdx.x >> 5, v);
    const float c = sigmoid(a.confa[t] + block_sum(v * a.confw[D + threadIdx.x], sm));
    if (threadIdx.x == 0) {
        a.conf[t] = c;
        if (!(c >= a.st->stop)) a.tok[TD + 1] = 1;
    }
}
__global__ void __launch_bounds__(256) k_chain0(ChainArgs a) {
    __shared__ float sm[8];
    if (threadIdx.x < TD) a.conf[threadIdx.x] = 0.f;
    __syncthreads();
    chain_next(a, 0, a.tok[0], sm);
}
// Larger for the larger value, on a tie for the lower token.
__device__ __forceinline__ uint64_t rank_key(float v, int id) {
    const uint32_t u = __float_as_uint(v + 0.f);  // no -0
    return (uint64_t) (u >> 31 ? ~u : u | 0x80000000u) << 32 | (uint32_t) ~id;
}
// The draft of row t, drawn from the TOP best tokens: by one block of 256, when every block of k_chain has left its values in `logits`, the best one of
// every 32 in `cw` and the best of all in `cv`. Nothing here depends on the order in which blocks or threads run.
__device__ __forceinline__ int chain_draw(const ChainArgs& a) {
    constexpr int M = CHB / 32;
    __shared__ uint64_t key[CAND], top[TOP];
    __shared__ uint32_t weight[TOP];
    __shared__ uint16_t from[CHB * 8];
    __shared__ float best, least;
    __shared__ int nw, n, pick;
    const int i = threadIdx.x, lane = i & 31;
    const float temp = a.st->temp;
    const double u = a.st->u[a.t];
    float w[M], m[M];  // of 32 tokens, of a block; NAN is not >= anything, and fminf and fmaxf pass over it
#pragma unroll
    for (int k = 0; k < M; ++k) {
        w[k] = 256 * k + i < a.vocab / 32 ? __ldcg(a.cw + 256 * k + i) : NAN;
        m[k] = i < 32 && 32 * k + i < a.vocab / 256 ? __ldcg(a.cv + 32 * k + i) : NAN;
    }
    if (i < 32) {
        // TOP blocks have a token that is at least `lo`, so all we look for are: the largest such number, by halves
        float lo = INFINITY, hi = -INFINITY;
#pragma unroll
        for (int k = 0; k < M; ++k) { lo = fminf(lo, m[k]); hi = fmaxf(hi, m[k]); }
        lo = -warp_max(-lo);
        hi = warp_max(hi);
        if (lane == 0) { best = hi; nw = n = pick = 0; }
        for (int s = 0; s < 8; ++s) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
#pragma unroll
            for (int k = 0; k < M; ++k) c += __popc(__ballot_sync(~0u, m[k] >= mid));
            if (c >= TOP) lo = mid; else hi = mid;
        }
        if (lane == 0) least = lo;
    }
    __syncthreads();
    const float lo = least, first = best;
#pragma unroll
    for (int k = 0; k < M; ++k)
        if (w[k] >= lo) from[atomicAdd(&nw, 1)] = (uint16_t) (256 * k + i);
    __syncthreads();
    const int nf = nw;
    for (uint64_t bound = 0;;) {
        for (int k = i >> 5; k < nf; k += 8 * M) {
            int id[M];
            float v[M];
#pragma unroll
            for (int j = 0; j < M; ++j) {
                id[j] = k + 8 * j < nf ? 32 * from[k + 8 * j] + lane : -1;
                v[j] = id[j] >= 0 ? __ldcg(a.logits + (size_t) a.t * a.vocab + id[j]) : NAN;
            }
#pragma unroll
            for (int j = 0; j < M; ++j) {
                if (!(v[j] >= lo)) continue;
                const uint64_t q = rank_key(v[j], id[j]);
                if (q < bound) continue;
                const int at = atomicAdd(&n, 1);
                if (at < CAND) key[at] = q;
            }
        }
        if (i < TOP) { top[i] = 0; weight[i] = 0; }
        __syncthreads();
        const int nk = n < CAND ? n : CAND;
        for (int c = i; c < nk; c += 256) {
            const uint64_t own = key[c];
            int r = 0;
#pragma unroll 8
            for (int o = 0; o < nk; ++o) r += key[o] > own;
            if (r >= TOP) continue;
            const uint32_t h = (uint32_t) (own >> 32);
            top[r] = own;
            weight[r] = (uint32_t) rintf(expf((__uint_as_float(h >> 31 ? h ^ 0x80000000u : ~h) - first) / temp) * 0x1p24f);
        }
        __syncthreads();
        if (n <= CAND) break;
        // some had no place: once more, for those that are not behind the last one of these
        bound = top[TOP - 1];
        __syncthreads();
        if (i == 0) n = 0;
        __syncthreads();
    }
    // Whole numbers: their sum has no order, and the host knows exactly what was drawn from. By rising tokens, as ds_spec::Dist has them. Four threads
    // for a token.
    const uint32_t own = ~(uint32_t) top[i >> 2], x = weight[i >> 2];
    uint32_t all = 0, below = 0, at = 0;
#pragma unroll
    for (int o = 0; o < TOP; o += 4) {
        const uint32_t y = weight[o + (i & 3)];
        const bool lower = ~(uint32_t) top[o + (i & 3)] < own;
        all += y;
        below += lower ? y : 0;
        at += lower;
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        all += __shfl_xor_sync(~0u, all, o);
        below += __shfl_xor_sync(~0u, below, o);
        at += __shfl_xor_sync(~0u, at, o);
    }
    if ((i & 3) == 0) {
        const uint32_t d = (uint32_t) (u * all);
        if (d >= below && d - below < x) pick = (int) own;
        a.top[a.t * TOP + at] = (int) own;
        ((float*) a.top)[(TD + a.t) * TOP + at] = (float) x;
    }
    __syncthreads();
    return u < 1. ? pick : (int) (u - 1.);  // or the one that was given
}
// The draft of row t: head logits + the bias of the token before, and the best token, or one drawn from the best ones. A warp takes 32 rows of w2.
template <bool DRAW>
__global__ void __launch_bounds__(256) k_chain(ChainArgs a) {
    if (a.tok[TD + 1]) return;
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31, row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 32;
    const uint2* w = (const uint2*) a.w2 + (size_t) row * (MK / 8) + lane;
    const float* s = (const float*) ((const uint8_t*) a.w2 + (size_t) a.vocab * MK);
    const uint2 e = ((const uint2*) a.e.q)[lane];
    const float m = a.e.m[lane >> 2].x;
    float v[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const uint2 c = __ldg(w + r * (MK / 8));
        v[r] = m * (float) dot_s(c.y, e.y, dot_s(c.x, e.x, 0));
    }
    float best = fmaf(a.logits[(size_t) a.t * a.vocab + row + lane], a.rx[a.t], warp_scatter(v) * __ldg(s + row + lane));
    int id = row + lane;
    if (DRAW) a.logits[(size_t) a.t * a.vocab + id] = best;
    block_best(best, id, sv, si);
    if (DRAW && lane == 0) a.cw[row / 32] = sv[threadIdx.x >> 5];
    if (threadIdx.x == 0) { a.cv[blockIdx.x] = best; a.ci[blockIdx.x] = id; }
    if (!last_block(a.count)) return;
    if (DRAW) id = chain_draw(a);
    else {
        best = -INFINITY;
        id = INT_MAX;
        for (int b = threadIdx.x; b < (int) gridDim.x; b += 256) best_of(best, id, __ldcg(a.cv + b), __ldcg(a.ci + b));
        block_best(best, id, sv, si);
    }
    if (threadIdx.x == 0) a.tok[a.t + 1] = id;
    if (a.t + 1 < a.rows) chain_next(a, a.t + 1, id, sv);
}
__global__ void k_draft_out(const int* __restrict__ tok, const float* __restrict__ conf, const uint4* __restrict__ top, const Step* __restrict__ st,
                            DsdHost* __restrict__ o) {
    const int i = threadIdx.x;
    if (i < TD) {
        o->out.tok[i] = tok[i + 1];
        o->out.conf[i] = conf[i];
    }
    if (st->temp > 0.f) ((uint4*) o->out.id)[i] = top[i];  // and w, which lies behind
    __threadfence_system();
    __syncthreads();
    if (i == 0) o->out.seq = st->seq;
}

// ---------------------------------------------------------------- seed
// Eight threads need 32 values at once: whole warps.
__global__ void k_seed_in(const DsdHost* __restrict__ in, X8 taps, Step* __restrict__ st) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    to_x8(taps, i, ((const float4*) in->seed.taps)[i], false);
    if (i == 0) { st->spos = in->seed.pos; st->sseat = in->seed.seat; st->srows = in->seed.n; }
}
__global__ void __launch_bounds__(256) k_seed_norm(const float* __restrict__ v, const float* __restrict__ norm, X8 x, float* __restrict__ r, float eps) {
    __shared__ float sm[8];
    norm_split(v + blockIdx.x * D, norm, x, blockIdx.x, r + blockIdx.x, D, eps, sm);
}
// grid (rows, blocks of the drafter)
__global__ void __launch_bounds__(256) k_seed_kv(const float* __restrict__ v, const float* const norm0, const float* const norm1, const float* const norm2,
                                                 const float* __restrict__ freqs, const Step* __restrict__ st, float eps, uint16_t* __restrict__ ring) {
    __shared__ float sm[8];
    const int t = blockIdx.x, b = blockIdx.y, pos = st->spos + t;
    if (t >= st->srows) return;  // the graph has room for more rows than there are
    uint16_t* out = ring + (((size_t) st->sseat * NB + b) * SLOTS + (pos & (SLOTS - 1))) * HD;
    kv_row(v + (b * gridDim.x + t) * HD, b == 0 ? norm0 : b == 1 ? norm1 : norm2, freqs, pos, eps, out, sm);
}

// ---------------------------------------------------------------- the two steps
struct Drafter {
    DsdWeights w;
    DsdHost* host = nullptr;
    cudaStream_t s = nullptr;
    cudaGraphExec_t draft[4] = {}, seed[4] = {};  // draft: up to DSD_FEW best tokens, or w.drafts, the same drawn; seed: 1, 2, 4, 8 rows
    void* buf[DSD_NBUF] = {};
    uint64_t bytes[DSD_NBUF] = {};
    std::vector<void*> all;
    Step* st = nullptr;
    unsigned* count = nullptr;
    MxJobs* jobs = nullptr;
    uint16_t* kvcur = nullptr;
    int *tok = nullptr, *ci = nullptr, *top = nullptr;
    DshWork* work = nullptr;
    float *mix0, *one, *mix[2], *rx, *qkv, *qr, *q, *att, *ao, *gates, *rw, *gu, *dn, *shd, *part, *logits, *confa, *conf, *cv, *cw, *sraw, *sr, *skv;
    X8 x, qx, o, oa, act, acts, e, taps, sx;
};

template <typename T> int32_t alloc(Drafter* d, T** p, uint64_t n) {
    CK(cudaMalloc((void**) p, n * sizeof(T)));
    CK(cudaMemset(*p, 0, n * sizeof(T)));
    d->all.push_back(*p);
    return 0;
}

X8 from(const X8& x, size_t at) { return {x.q + at, x.m + at / 32}; }

// The graph for `drafts` drafts.
template <bool FEW, bool DRAW> int32_t record_draft(Drafter* d) {
    DsdWeights w = d->w;
    if (FEW && w.drafts > DSD_FEW) w.drafts = DSD_FEW;
    cudaStream_t s = d->s;
    const size_t HS = (size_t) TD * HC * D;
    float *H = (float*) d->buf[DSD_H], *mid = H + (NB + 1) * HS;  // mid: the streams between attention and FFN
    auto hc = [&](HcArgs a) -> int32_t {
        a.x = d->x; a.rx = d->rx; a.eps = w.eps; a.hc_eps = w.hc_eps; a.iters = w.hc_iters; a.part = d->part; a.count = d->count;
        k_hc<<<HCB, 128, 0, s>>>(a);
        CK(cudaGetLastError());
        return 0;
    };
    k_draft_in<<<dim3(D / 4 / 256, TD), 256, 0, s>>>(d->host, w.noise, H, d->st, d->tok);
    CK(cudaGetLastError());
    for (int b = 0; b < NB; ++b) {
        const DsdBlock& B = w.blk[b];
        // rows somebody reads: behind the attention of the last block (its keys and values come from all rows) those with a draft
        const int R = b + 1 < NB ? TD : w.drafts;
        // the FFN output of the block before goes in, the attention's mix and input come out
        HcArgs a = {};
        a.h = b ? mid : H;
        if (b) { a.y = d->shd; a.dn = d->dn; a.rw = d->rw; }
        a.pm = b ? d->mix[1] : d->mix0;
        a.hout = H + b * HS;
        a.fn = B.hc_fn[0]; a.scale = B.hc_scale[0]; a.base = B.hc_base[0]; a.mix = d->mix[0]; a.norm = B.attn_norm;
        CKD(hc(a));
        CKD(dense1(B.q_kv, d->x, d->rx, d->qkv, QKV, D, TD, s));
        k_qkv<<<dim3(TD, 2), 256, 0, s>>>(d->qkv, B.q_norm, B.kv_norm, w.freqs, d->st, w.eps, d->qx, d->qr, d->kvcur);
        CK(cudaGetLastError());
        CKD(dense1(B.q_b, d->qx, d->qr, d->q, QB, QL, R, s));
        const AttArgs at = {d->q, (const uint16_t*) d->buf[DSD_RING] + (size_t) b * SLOTS * HD, d->kvcur, B.sinks, w.freqs, d->st, d->att, d->o};
        k_attn<<<dim3(ATT_NCH, NH / ATT_HG, R), ATT_HG * 32, 0, s>>>(at);
        CK(cudaGetLastError());
        k_attn_out<<<dim3(NH, R), HD / 4, 0, s>>>(at);
        CK(cudaGetLastError());
        DenseArgs oa = {};
        for (int g = 0; g < OG; ++g) {
            oa.w[g] = codes(B.out_a, (size_t) g * OL, OGIN);
            oa.s[g] = scales(B.out_a, OG * OL, (size_t) g * OL, OGIN);
            oa.x[g] = from(d->o, (size_t) g * TD * OGIN);
        }
        oa.y8 = d->oa; oa.rows = OL; oa.k = OGIN; oa.ys = OG * OL;
        CKD(dense(oa, OG, R, s));
        CKD(dense1(B.out_b, d->oa, nullptr, d->ao, D, OG * OL, R, s));
        a = {};
        a.h = H + b * HS;
        a.y = d->ao;
        a.pm = d->mix[0];
        a.hout = mid;
        a.fn = B.hc_fn[1]; a.scale = B.hc_scale[1]; a.base = B.hc_base[1]; a.mix = d->mix[1]; a.norm = B.ffn_norm;
        CKD(hc(a));
        CKD(dense1(B.gates, d->x, d->rx, d->gates, GATES, D, R, s));
        k_route<<<1, TD * 32, 0, s>>>(d->gates, B.probs_b, w.route_scale, R, (int*) d->buf[DSD_PICKS] + b * TD * KE, d->rw, d->jobs);
        CK(cudaGetLastError());
        CKD(mx({(const uint4*) B.gu_q, B.gu_e, d->x, d->rx, d->gu, d->jobs, 2 * FF, D}, R * KE, s));
        k_swiglu<<<TD * (KE + 1) * FF / 256, 256, 0, s>>>(d->gu, d->gates, d->act, d->acts, w.swiglu_limit, R);
        CK(cudaGetLastError());
        CKD(dense1(B.sh_down, d->acts, nullptr, d->shd, D, FF, R, s));
        CKD(mx({(const uint4*) B.dn_q, B.dn_e, d->act, nullptr, d->dn, d->jobs, D, FF}, R * KE, s));
    }
    HcArgs a = {};
    a.h = mid;
    a.y = d->shd; a.dn = d->dn; a.rw = d->rw;
    a.pm = d->mix[1];
    a.hout = H + NB * HS;
    a.norm = w.norm; a.confw = w.conf_w; a.confa = d->confa;
    a.plain = true;
    CKD(hc(a));
    const int V = w.head.vocab;
    if (w.near_ > 0.f) {
        const DshRun r = {d->x.q, (const float*) d->x.m, nullptr, d->rx, w.near_, w.drafts, d->logits, d->work, nullptr};
        CKD(dsh_run(&w.head, &r, s));
    } else CKD(head(w.head.exact, d->x, d->logits, V, w.drafts, s));
    ChainArgs c = {(const uint16_t*) w.mk_embed, w.mk_head, d->logits, w.near_ > 0.f ? d->one : d->rx, d->confa, w.conf_w, d->e, d->conf, d->cv, d->cw, d->tok, d->ci, d->top, d->count, d->st, V, w.drafts, 0};
    k_chain0<<<1, 256, 0, s>>>(c);
    CK(cudaGetLastError());
    for (c.t = 0; c.t < w.drafts; ++c.t) {
        k_chain<DRAW><<<V / 256, 256, 0, s>>>(c);
        CK(cudaGetLastError());
    }
    k_draft_out<<<1, 2 * TD * TOP / 4, 0, s>>>(d->tok, d->conf, (const uint4*) d->top, d->st, d->host);
    CK(cudaGetLastError());
    return 0;
}

template <int T> int32_t record_seed(Drafter* d) {
    const DsdWeights& w = d->w;
    cudaStream_t s = d->s;
    k_seed_in<<<T * DSD_TAPS / 4 / 256, 256, 0, s>>>(d->host, d->taps, d->st);
    CK(cudaGetLastError());
    CKD(dense1(w.fc, d->taps, nullptr, d->sraw, D, DSD_TAPS, T, s));
    k_seed_norm<<<T, 256, 0, s>>>(d->sraw, w.main_norm, d->sx, d->sr, w.eps);
    CK(cudaGetLastError());
    DenseArgs a = {};
    for (int b = 0; b < NB; ++b) {
        a.w[b] = codes(w.blk[b].q_kv, QL, D);
        a.s[b] = scales(w.blk[b].q_kv, QKV, QL, D);
        a.x[b] = d->sx;
        a.y[b] = d->skv + b * T * HD;
    }
    a.r = d->sr; a.rows = HD; a.k = D; a.ys = HD;
    CKD(dense(a, NB, T, s));
    k_seed_kv<<<dim3(T, NB), 256, 0, s>>>(d->skv, w.blk[0].kv_norm, w.blk[1].kv_norm, w.blk[2].kv_norm, w.freqs, d->st, w.eps, (uint16_t*) d->buf[DSD_RING]);
    CK(cudaGetLastError());
    return 0;
}

int32_t capture(Drafter* d, int32_t (*record)(Drafter*), cudaGraphExec_t* out) {
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeThreadLocal));
    const int32_t rc = record(d);
    const cudaError_t e = cudaStreamEndCapture(d->s, &g);
    if (rc) { if (g) cudaGraphDestroy(g); return rc; }
    CK(e);
    CK(cudaGraphInstantiate(out, g, 0));
    CK(cudaGraphDestroy(g));
    return 0;
}

int32_t build(Drafter* d) {
    const uint64_t V = d->w.head.vocab;
    CK(cudaHostAlloc((void**) &d->host, sizeof(DsdHost), cudaHostAllocMapped | cudaHostAllocPortable));
    memset(d->host, 0, sizeof(DsdHost));
    CK(cudaStreamCreateWithFlags(&d->s, cudaStreamNonBlocking));
    uint16_t* ring;
    float* h;
    int* picks;
    const uint64_t HS = (uint64_t) TD * HC * D, nring = (uint64_t) d->w.seats * NB * SLOTS * HD;
    CKD(alloc(d, &ring, nring));
    CKD(alloc(d, &h, (NB + 2) * HS));
    CKD(alloc(d, &picks, NB * TD * KE));
    d->buf[DSD_RING] = ring; d->bytes[DSD_RING] = nring * 2;
    d->buf[DSD_H] = h; d->bytes[DSD_H] = (NB + 1) * HS * 4;
    d->buf[DSD_PICKS] = picks; d->bytes[DSD_PICKS] = NB * TD * KE * 4;
    CKD(alloc(d, &d->work, 1));
    CKD(alloc(d, &d->st, 1)); CKD(alloc(d, &d->count, 1)); CKD(alloc(d, &d->jobs, 1)); CKD(alloc(d, &d->kvcur, TD * HD)); CKD(alloc(d, &d->tok, TD + 2)); CKD(alloc(d, &d->ci, V / 256));
    CKD(alloc(d, &d->top, 2 * TD * TOP));
    const uint64_t S = DSD_SEED_MAX;
    struct { float** p; uint64_t n; } f[] = {
        {&d->mix0, TD * MIX}, {&d->one, TD}, {&d->mix[0], TD * MIX}, {&d->mix[1], TD * MIX}, {&d->rx, TD}, {&d->qkv, TD * QKV}, {&d->qr, TD}, {&d->q, TD * QB},
        {&d->att, (uint64_t) TD * ATT_NCH * NH * ATT_PART}, {&d->ao, TD * D}, {&d->gates, TD * GATES}, {&d->rw, TD * KE}, {&d->gu, TD * KE * 2 * FF},
        {&d->dn, TD * KE * D}, {&d->shd, TD * D}, {&d->part, HCB * TD * 32}, {&d->logits, TD * V}, {&d->confa, TD}, {&d->conf, TD}, {&d->cv, V / 256}, {&d->cw, V / 32},
        {&d->sraw, S * D}, {&d->sr, S}, {&d->skv, NB * S * HD}};
    for (auto& x : f) CKD(alloc(d, x.p, x.n));
    d->buf[DSD_LOGITS] = d->logits; d->bytes[DSD_LOGITS] = TD * V * 4;
    struct { X8* p; uint64_t n; } g[] = {{&d->x, TD * D}, {&d->qx, TD * QL}, {&d->o, TD * QB}, {&d->oa, TD * OG * OL}, {&d->act, TD * KE * FF}, {&d->acts, TD * FF},
                                         {&d->e, MK}, {&d->taps, S * DSD_TAPS}, {&d->sx, S * D}};
    for (auto& x : g) { CKD(alloc(d, &x.p->q, x.n)); CKD(alloc(d, &x.p->m, x.n / 32)); }
    float pre[TD * MIX] = {};
    for (int t = 0; t < TD; ++t) pre[t * MIX] = 1.f;  // the first pre-mix takes stream 0
    CK(cudaMemcpy(d->mix0, pre, sizeof(pre), cudaMemcpyHostToDevice));
    float one[TD];
    for (float& v : one) v = 1.f;
    CK(cudaMemcpy(d->one, one, sizeof(one), cudaMemcpyHostToDevice));
    CKD(capture(d, record_draft<true, false>, &d->draft[0]));
    CKD(capture(d, record_draft<false, false>, &d->draft[1]));
    CKD(capture(d, record_draft<true, true>, &d->draft[2]));
    CKD(capture(d, record_draft<false, true>, &d->draft[3]));
    CKD(capture(d, record_seed<1>, &d->seed[0]));
    CKD(capture(d, record_seed<2>, &d->seed[1]));
    CKD(capture(d, record_seed<4>, &d->seed[2]));
    CKD(capture(d, record_seed<8>, &d->seed[3]));
    return 0;
}
// n > 0: seeds for n rows; else drafts, at least -n or as many as there can be
cudaGraphExec_t graph(Drafter* d, int n) {
    return n <= 0 ? d->draft[(d->host->draft.temp > 0.f ? 2 : 0) + (n == 0 || -n > DSD_FEW)] : d->seed[n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3];
}
}  // namespace

extern "C" int32_t dsd_destroy(void* p) {
    Drafter* d = (Drafter*) p;
    if (!d) return 0;
    if (d->s) cudaStreamSynchronize(d->s);
    for (auto g : d->draft) if (g) cudaGraphExecDestroy(g);
    for (auto g : d->seed) if (g) cudaGraphExecDestroy(g);
    if (d->s) cudaStreamDestroy(d->s);
    for (void* q : d->all) cudaFree(q);
    if (d->host) cudaFreeHost(d->host);
    delete d;
    return 0;
}

extern "C" int32_t dsd_create(const DsdWeights* w, void** out) {
    const int V = w->head.vocab;
    if (V < 256 * TOP || V > 256 * CHB || V % 256 || w->seats < 1 || w->drafts < 1 || w->drafts > TD) return dsc_fail_(cudaErrorInvalidValue, "dsd_create: vocab / seats / drafts");
    Drafter* d = new Drafter();
    d->w = *w;
    const int32_t r = build(d);
    if (r) { dsd_destroy(d); return r; }
    *out = d;
    return 0;
}

extern "C" int32_t dsd_host(void* p, DsdHost** out, uint64_t* bytes) {
    *out = ((Drafter*) p)->host;
    *bytes = sizeof(DsdHost);
    return 0;
}

extern "C" int32_t dsd_buf(void* p, int32_t id, void** ptr, uint64_t* bytes) {
    Drafter* d = (Drafter*) p;
    if (id < 0 || id >= DSD_NBUF) return dsc_fail_(cudaErrorInvalidValue, "dsd_buf: id");
    *ptr = d->buf[id];
    *bytes = d->bytes[id];
    return 0;
}

extern "C" int32_t dsd_seed(void* p, int32_t n) {
    Drafter* d = (Drafter*) p;
    const auto& i = d->host->seed;
    if (n < 1 || n > DSD_SEED_MAX || i.pos < 0 || i.seat < 0 || i.seat >= d->w.seats) return dsc_fail_(cudaErrorInvalidValue, "dsd_seed: rows / position / seat");
    d->host->seed.n = n;
    CK(cudaGraphLaunch(graph(d, n), d->s));
    return 0;
}

extern "C" int32_t dsd_draft(void* p, int32_t drafts) {
    Drafter* d = (Drafter*) p;
    const auto& i = d->host->draft;
    if (drafts < 1) return dsc_fail_(cudaErrorInvalidValue, "dsd_draft: drafts");
    if (i.p0 < 0 || i.y < 0 || i.y >= d->w.head.vocab || i.seat < 0 || i.seat >= d->w.seats) return dsc_fail_(cudaErrorInvalidValue, "dsd_draft: position / token / seat");
    CK(cudaGraphLaunch(graph(d, -drafts), d->s));
    return 0;
}

extern "C" int32_t dsd_sync(void* p) {
    CK(cudaStreamSynchronize(((Drafter*) p)->s));
    return 0;
}

extern "C" int32_t dsd_time(void* p, int32_t n, int32_t repeats, double* out_ms) {
    Drafter* d = (Drafter*) p;
    cudaGraphExec_t g = graph(d, n);
    if (n > 0) d->host->seed.n = n;
    cudaEvent_t a, b;
    float ms = 0.f;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(g, d->s));
    CK(cudaStreamSynchronize(d->s));
    CK(cudaEventRecord(a, d->s));
    for (int i = 0; i < repeats; ++i) CK(cudaGraphLaunch(g, d->s));
    CK(cudaEventRecord(b, d->s));
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    *out_ms = ms / repeats;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}
