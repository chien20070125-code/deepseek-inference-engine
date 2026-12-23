// Experts for rows in 8 bits: products on the tensor cores straight from the quantised weights, many experts and up to 64 rows of each in a launch. Used by read_moe.cu.
//
// x: every 64 values of a row are bytes with a scale of their own, such that the largest one is 127 (ggml's CPU code, and ds-lane, have one scale for 256).
// The weights are exact. A grid value of IQ2_XXS is a byte, and its scale goes for 32 weights. In IQ1_M a scale goes for 16 weights, but scale times grid value is
// always 2 v + 1 with v in a byte, so the sum is twice that of the v x and that of the x. The scales of IQ2_XS go for 16 weights too; scale times grid value is
// 32 hi + lo there, two bytes.
//
// mma.sync adds up 32 products of bytes exactly. The sums start with the bits of 1.5 * 2^23 (TOP): an integer added to these is the same integer added to the float.
//
// Every value of the result comes from the same float operations in the same order, whatever other rows and experts are in the launch.
#include "dsc.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
void dsc_set_err_(const char* msg);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
constexpr int D = 5120, SPAN = 64, ROWS = 8;   // values of a scale; rows of x in an mma
constexpr float TOP = 12582912.f;
constexpr uint32_t TOP_BITS = 0x4B400000u;

// Up to 64 rows for an expert: entries off .. off + n - 1 of the lists of rows and weights.
struct Piece { const uint8_t *gate, *up, *down; int off, n; };
constexpr int PIECES = 96;
struct Pieces { Piece v[PIECES]; };

// mma.sync.m16n8k32: lane l has rows l / 4 and l / 4 + 8 of the weights, row l / 4 of x, and for these two the sums with rows 2 q and 2 q + 1 of x (q = l % 4). Of the 32 columns it has
// 4 q .. 4 q + 3 and 16 + 4 q .. 19 + 4 q. The sum does not care which columns these are as long as both sides agree: here they are the eight from 8 q on, one entry of the grids.
__device__ __forceinline__ void mma_first(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 x) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x.x), "r"(x.y), "r"(TOP_BITS));
}
__device__ __forceinline__ void mma_more(uint32_t (&c)[4], const uint32_t (&a)[4], uint2 x) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x.x), "r"(x.y));
}

// ---- weights as bytes. A pattern has a nibble for each of eight weights, which says to __byte_perm where in (plus, minus) its byte is: the low two bits are the grid
// value's number, the third one is the sign.
__device__ __forceinline__ uint32_t nibbles(uint64_t g) {  // the low nibbles of eight bytes
    g &= 0x0F0F0F0F0F0F0F0Full;
    g = (g | (g >> 4)) & 0x00FF00FF00FF00FFull;
    g = (g | (g >> 8)) & 0x0000FFFF0000FFFFull;
    return (uint32_t) (g | (g >> 16));
}
__device__ __forceinline__ uint32_t sign_pattern(uint32_t s) {  // seven signs; the eighth makes their number even
    uint32_t t = s | ((__popc(s) & 1) << 7);
    t = (t | (t << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    t = (t | (t << 3)) & 0x11111111u;
    return t << 2;
}
__device__ __forceinline__ uint32_t pack3(int a, int b, int c) { return (a & 255) | ((b & 255) << 8) | ((c & 255) << 16); }
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(*(const unsigned short*) p)); }

// Per format: Tab, tables in shared memory; Span, what a lane has of 64 columns of rows r and r + 8; load; scale, an eighth of the block's; add, the span's products with
// two rows of x (b: their bytes of the two steps of 32 columns; z: scales and offsets of both, see offsets()).
template <int F> struct Fmt;

template <> struct Fmt<DSC_IQ2_XXS> {
    static constexpr int BYTES = 66;
    struct Tab { uint32_t grid[256], sign[128]; };
    struct Span { uint32_t a[2][4]; float s[2][2]; };
    __device__ static void table(Tab& t, int i) {
        if (i < 256) t.grid[i] = nibbles(dsq_iq2xxs_grid[i] >> 4);  // 8, 25, 43
        if (i < 128) t.sign[i] = sign_pattern(i);
    }
    __device__ __forceinline__ static float scale(const uint8_t* p) { return half_at(p) * 0.125f; }
    __device__ __forceinline__ static void load(Span& w, const uint8_t* const (&p)[2], const float (&d)[2], int sp, int q, const Tab& t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uintptr_t at = (uintptr_t) (p[i] + 2 + 16 * sp);  // even
            const uint32_t* const u = (const uint32_t*) (at & ~(uintptr_t) 3);
            const uint32_t sh = (uint32_t) (at & 2) * 8;
            const uint32_t u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3], u4 = u[3 + (sh >> 4)];
            const uint32_t v[4] = {__funnelshift_r(u0, u1, sh), __funnelshift_r(u1, u2, sh), __funnelshift_r(u2, u3, sh), __funnelshift_r(u3, u4, sh)};
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                const uint32_t lo = v[2 * st], hi = v[2 * st + 1];
                const uint32_t pat = t.grid[(lo >> (8 * q)) & 255] | t.sign[(hi >> (7 * q)) & 127];
                w.a[st][i] = __byte_perm(0x002B1908u, 0x00D5E7F8u, pat);
                w.a[st][i + 2] = __byte_perm(0x002B1908u, 0x00D5E7F8u, pat >> 16);
                w.s[st][i] = (float) (2 * (hi >> 28) + 1) * d[i];
            }
        }
    }
    __device__ __forceinline__ static void add(float (&y)[4], const Span& w, const float (&d)[2], const uint2 (&b)[2], float4 z) {
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            uint32_t c[4];
            mma_first(c, w.a[st], b[st]);
            y[0] = fmaf(fmaf(__uint_as_float(c[0]), z.x, z.z), w.s[st][0], y[0]);
            y[1] = fmaf(fmaf(__uint_as_float(c[1]), z.y, z.w), w.s[st][0], y[1]);
            y[2] = fmaf(fmaf(__uint_as_float(c[2]), z.x, z.z), w.s[st][1], y[2]);
            y[3] = fmaf(fmaf(__uint_as_float(c[3]), z.y, z.w), w.s[st][1], y[3]);
        }
    }
};

template <> struct Fmt<DSC_IQ1_M> {
    static constexpr int BYTES = 56;
    struct Tab { uint32_t grid[2048]; uint2 times[8]; };
    struct Span { uint32_t a[2][4]; };
    __device__ static void table(Tab& t, int i) {
        for (; i < 2048; i += 256) t.grid[i] = nibbles(((dsq_iq1s_grid[i] & 0x0303030303030303ull) + 0x0101010101010101ull) & 0x0303030303030303ull);  // -1, 0, 1
    }
    __device__ static void table2(Tab& t, int s) {  // v of (2 s + 1) (8 g + 1), and of (2 s + 1) (8 g - 1)
        t.times[s] = make_uint2(pack3(-7 * s - 4, s, 9 * s + 4), pack3(-9 * s - 5, -s - 1, 7 * s + 3));
    }
    __device__ __forceinline__ static float scale(const uint8_t* p) {
        const uint2 s = *(const uint2*) (p + 48);
        const uint32_t h = ((s.x >> 12) & 0xF) | ((s.x >> 24) & 0xF0) | ((s.y >> 4) & 0xF00) | ((s.y >> 16) & 0xF000);
        return __half2float(__ushort_as_half((unsigned short) h)) * 0.125f;
    }
    __device__ __forceinline__ static void load(Span& w, const uint8_t* const (&p)[2], const float (&)[2], int sp, int q, const Tab& t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint2 lo = *(const uint2*) (p[i] + 8 * sp);
            const uint32_t hi = *(const uint32_t*) (p[i] + 32 + 4 * sp) >> (4 * q), sc = (uint32_t) *(const unsigned short*) (p[i] + 48 + 2 * sp) >> (3 * (q >> 1));
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                const uint32_t h = hi >> (16 * st);
                const uint32_t pat = t.grid[(((st ? lo.y : lo.x) >> (8 * q)) & 255) | ((h & 7) << 8)] | ((h & 8) ? 0x44444444u : 0u);
                const uint2 u = t.times[(sc >> (6 * st)) & 7];
                w.a[st][i] = __byte_perm(u.x, u.y, pat);
                w.a[st][i + 2] = __byte_perm(u.x, u.y, pat >> 16);
            }
        }
    }
    __device__ __forceinline__ static void add(float (&y)[4], const Span& w, const float (&d)[2], const uint2 (&b)[2], float4 z) {
        uint32_t c[4];
        mma_first(c, w.a[0], b[0]);
        mma_more(c, w.a[1], b[1]);
        y[0] = fmaf(fmaf(__uint_as_float(c[0]), z.x, z.z), d[0], y[0]);
        y[1] = fmaf(fmaf(__uint_as_float(c[1]), z.y, z.w), d[0], y[1]);
        y[2] = fmaf(fmaf(__uint_as_float(c[2]), z.x, z.z), d[1], y[2]);
        y[3] = fmaf(fmaf(__uint_as_float(c[3]), z.y, z.w), d[1], y[3]);
    }
};

template <> struct Fmt<DSC_IQ2_XS> {
    static constexpr int BYTES = 74;
    struct Tab { uint32_t grid[512], sign[128]; uint4 times[16]; };
    struct Span { uint32_t h[2][4], l[2][4]; };
    __device__ static void table(Tab& t, int i) {
        t.grid[i] = nibbles(dsq_iq2xs_grid[i] >> 4);
        t.grid[i + 256] = nibbles(dsq_iq2xs_grid[i + 256] >> 4);
        if (i < 128) t.sign[i] = sign_pattern(i);
    }
    __device__ static void table2(Tab& t, int s) {  // (2 s + 1) (8, 25, 43) = 32 hi + lo
        const int w[3] = {8 * (2 * s + 1), 25 * (2 * s + 1), 43 * (2 * s + 1)};
        int h[3], l[3];
        for (int i = 0; i < 3; ++i) { h[i] = (w[i] + 16) >> 5; l[i] = w[i] - 32 * h[i]; }
        t.times[s] = make_uint4(pack3(h[0], h[1], h[2]), pack3(-h[0], -h[1], -h[2]), pack3(l[0], l[1], l[2]), pack3(-l[0], -l[1], -l[2]));
    }
    __device__ __forceinline__ static float scale(const uint8_t* p) { return half_at(p) * 0.125f; }
    __device__ __forceinline__ static void load(Span& w, const uint8_t* const (&p)[2], const float (&)[2], int sp, int q, const Tab& t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t sc = (uint32_t) *(const unsigned short*) (p[i] + 66 + 2 * sp) >> (4 * (q >> 1));
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                const uint32_t v = *(const unsigned short*) (p[i] + 2 + 16 * sp + 8 * st + 2 * q);
                const uint32_t pat = t.grid[v & 511] | t.sign[v >> 9];
                const uint4 u = t.times[(sc >> (8 * st)) & 15];
                w.h[st][i] = __byte_perm(u.x, u.y, pat);
                w.h[st][i + 2] = __byte_perm(u.x, u.y, pat >> 16);
                w.l[st][i] = __byte_perm(u.z, u.w, pat);
                w.l[st][i + 2] = __byte_perm(u.z, u.w, pat >> 16);
            }
        }
    }
    __device__ __forceinline__ static void add(float (&y)[4], const Span& w, const float (&d)[2], const uint2 (&b)[2], float4 z) {
        uint32_t h[4], l[4];
        mma_first(h, w.h[0], b[0]);
        mma_first(l, w.l[0], b[0]);
        mma_more(h, w.h[1], b[1]);
        mma_more(l, w.l[1], b[1]);
        const float s[2] = {z.x * 0.03125f, z.y * 0.03125f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float t = fmaf(__uint_as_float(h[i]), i & 1 ? z.y : z.x, i & 1 ? z.w : z.z);
            y[i] = fmaf(fmaf(__uint_as_float(l[i]) - TOP, s[i & 1], t), d[i >> 1], y[i]);
        }
    }
};

template <int F> __device__ __forceinline__ void tables(typename Fmt<F>::Tab& t) {
    Fmt<F>::table(t, threadIdx.x);
    if constexpr (F == DSC_IQ1_M) { if (threadIdx.x < 8) Fmt<F>::table2(t, threadIdx.x); }
    if constexpr (F == DSC_IQ2_XS) { if (threadIdx.x < 16) Fmt<F>::table2(t, threadIdx.x); }
    __syncthreads();
}

// ---- rows as bytes. A group of 8 rows has for every step of 32 columns 32 bytes of each of its rows, one row after the other, so that a warp loads what an mma takes in one piece; and for
// every span four float4 (q = 0 .. 3): scales of rows 2 q and 2 q + 1, offsets of both.
// t = c * scale + offset, c with TOP in it, is x's share of a sum: that of 1 (IQ2_XXS), of (2 v + 1) (IQ1_M), of 32 hi (IQ2_XS).
__device__ __forceinline__ void to_bytes(const float4 (&v)[16], int fmt, uint2* x, float4* z, int row) {
    float top = 0.f, bad = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        top = fmaxf(fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))), top);
        bad += (v[i].x + v[i].y + v[i].z + v[i].w) * 0.f;
    }
    const bool some = top > 1e-30f;
    const float s = (some ? top / 127.f : 0.f) + bad, inv = some ? 127.f / top : 0.f;  // a NaN or an infinity makes the scale a NaN, and so what comes of the row
    uint32_t b[16];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q[4] = {__float2int_rn(v[i].x * inv), __float2int_rn(v[i].y * inv), __float2int_rn(v[i].z * inv), __float2int_rn(v[i].w * inv)};
        sum += q[0] + q[1] + q[2] + q[3];
        b[i] = (q[0] & 255) | ((q[1] & 255) << 8) | ((q[2] & 255) << 16) | ((uint32_t) q[3] << 24);
    }
    uint4* const to = (uint4*) (x + 4 * row);
    to[0] = make_uint4(b[0], b[1], b[2], b[3]);
    to[1] = make_uint4(b[4], b[5], b[6], b[7]);
    to[16] = make_uint4(b[8], b[9], b[10], b[11]);
    to[17] = make_uint4(b[12], b[13], b[14], b[15]);
    float scale = s, off = -TOP * s;
    if (fmt == DSC_IQ1_M) { scale = 2.f * s; off = fmaf((float) sum, s, -2.f * TOP * s); }
    if (fmt == DSC_IQ2_XS) { scale = 32.f * s; off = -32.f * TOP * s; }
    float* const o = (float*) (z + (row >> 1));
    o[row & 1] = scale;
    o[2 + (row & 1)] = off;
}

// The rows of X that the pieces want. One thread: a span of a row.
__global__ void k_q8_rows(const __grid_constant__ Pieces P, int np, int groups, int fmt, const float* __restrict__ x, const unsigned* __restrict__ rows, uint2* __restrict__ out, float4* __restrict__ z) {
    constexpr int SPANS = D / SPAN;
    const int t = blockIdx.x * blockDim.x + threadIdx.x, sp = t % SPANS, row = t / SPANS, pc = row / (ROWS * groups), r = row % (ROWS * groups);
    if (pc >= np || r >= P.v[pc].n) return;
    const float4* const from = (const float4*) (x + (size_t) rows[P.v[pc].off + r] * D + sp * SPAN);
    float4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = from[i];
    const size_t g = (size_t) pc * groups + r / ROWS;
    to_bytes(v, fmt, out + (g * SPANS + sp) * SPAN, z + (g * SPANS + sp) * 4, r % ROWS);
}

// The rows of a piece for the block's warps, which all need the same ones: two spans at a time, the next two on their way from global memory while these are used.
template <int J> struct Stage {
    static constexpr int CHUNKS = SPAN / 2 + 4, ALL = J * 2 * CHUNKS, EACH = (ALL + 255) / 256;   // chunks of 16 bytes: of a span, of two spans, for a thread
    uint4 v[2][J][2][CHUNKS];
    struct Held { uint4 r[EACH]; };
    // `spans`: of a group; `at`: the first of the two
    __device__ __forceinline__ static void fetch(Held& h, const uint2* x, const float4* z, int spans, int at) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int c = threadIdx.x + 256 * i, k = c % CHUNKS, s = c / CHUNKS;
            if (c >= ALL) break;
            const size_t span = (size_t) (s >> 1) * spans + at + (s & 1);
            h.r[i] = *(k < SPAN / 2 ? (const uint4*) (x + span * SPAN) + k : (const uint4*) (z + span * 4) + (k - SPAN / 2));
        }
    }
    __device__ __forceinline__ void put(const Held& h, int side) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int c = threadIdx.x + 256 * i;
            if (c < ALL) (&v[side][0][0][0])[c] = h.r[i];
        }
    }
};

// y[j][k]: rows r and r + 8 of the weights from w[k] on (rows `stride` bytes apart, `blocks` blocks of 256 columns each) times rows 2 q and 2 q + 1 of group j of x.
template <int F, int J>
__device__ __forceinline__ void products(float (&y)[J][2][4], const uint8_t* const (&w)[2], int stride, int blocks, const uint2* x, const float4* z, Stage<J>& stage, const typename Fmt<F>::Tab& tab) {
    const int lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3;
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) y[j][k][i] = 0.f;
    const uint8_t* p[2][2] = {{w[0] + r * stride, w[0] + (r + 8) * stride}, {w[1] + r * stride, w[1] + (r + 8) * stride}};
    const int spans = blocks * (256 / SPAN);
    typename Stage<J>::Held held;
    Stage<J>::fetch(held, x, z, spans, 0);
    stage.put(held, 0);
    __syncthreads();
    float d[2][2];
#pragma unroll 1
    for (int at = 0; at < spans; at += 2) {
        const bool more = at + 2 < spans;
        if (more) Stage<J>::fetch(held, x, z, spans, at + 2);
        if (!(at & 2)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i >> 1][i & 1] = Fmt<F>::scale(p[i >> 1][i & 1]);
        }
        const int side = (at >> 1) & 1;
#pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            typename Fmt<F>::Span s[2];
            Fmt<F>::load(s[0], p[0], d[0], (at & 2) + sp, q, tab);
            Fmt<F>::load(s[1], p[1], d[1], (at & 2) + sp, q, tab);
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const uint4* const from = stage.v[side][j][sp];
                const uint2 v[2] = {((const uint2*) from)[lane], ((const uint2*) from)[32 + lane]};
                const float4 c = *(const float4*) (from + SPAN / 2 + q);
                Fmt<F>::add(y[j][0], s[0], d[0], v, c);
                Fmt<F>::add(y[j][1], s[1], d[1], v, c);
            }
        }
        if (at & 2)
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i >> 1][i & 1] += Fmt<F>::BYTES;
        if (more) stage.put(held, side ^ 1);
        __syncthreads();
    }
}

// silu(gate x) * (up x), limited as in ds-ref, as bytes for the third product. A block: 128 hidden units of a piece.
template <int F, int J>
__global__ void __launch_bounds__(256) k_q8_hidden(const __grid_constant__ Pieces P, int units, int fmt_down, float lim, const uint2* __restrict__ x, const float4* __restrict__ z, uint2* __restrict__ h,
                                                  float4* __restrict__ hz) {
    __shared__ typename Fmt<F>::Tab tab;
    __shared__ __align__(16) union { Stage<J> stage; float h[ROWS * J][128]; } room;
    tables<F>(tab);
    const int per = units / 128, pc = blockIdx.x / per, m0 = blockIdx.x % per * 128, n = P.v[pc].n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3, stride = D / 256 * Fmt<F>::BYTES;
    const uint8_t* const w[2] = {P.v[pc].gate + (m0 + 16 * warp) * stride, P.v[pc].up + (m0 + 16 * warp) * stride};
    float y[J][2][4];
    products<F, J>(y, w, stride, D / 256, x + (size_t) pc * J * (D / SPAN) * SPAN, z + (size_t) pc * J * (D / SPAN) * 4, room.stage, tab);
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = fminf(y[j][0][i], lim), u0 = y[j][1][i], u = u0 > lim ? lim : u0 < -lim ? -lim : u0;  // a NaN passes through
            room.h[ROWS * j + 2 * q + (i & 1)][16 * warp + r + 8 * (i >> 1)] = g / (1.0f + expf(-g)) * u;
        }
    __syncthreads();
    const int row = threadIdx.x >> 1, half = threadIdx.x & 1;
    if (row >= n) return;  // (n <= 8 J <= 64)
    float4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = *(const float4*) &room.h[row][SPAN * half + 4 * i];
    const size_t at = ((size_t) pc * J + row / ROWS) * (units / SPAN) + m0 / SPAN + half;
    to_bytes(v, fmt_down, h + at * SPAN, hz + at * 4, row % ROWS);
}

__device__ __forceinline__ bool fixed(float p, long long& a) {  // as in read_moe.cu
    if (!(fabsf(p) < 268435456.0f)) return false;
    a = __float2ll_rn(p * 4294967296.0f);
    return true;
}

// acc[row] += w * (down h) in fixed point. A block: 256 values of the rows of a piece.
template <int F, int J>
__global__ void __launch_bounds__(256) k_q8_down(const __grid_constant__ Pieces P, int units, const uint2* __restrict__ h, const float4* __restrict__ hz, const unsigned* __restrict__ rows,
                                                 const float* __restrict__ weights, unsigned long long* __restrict__ acc, float* __restrict__ out) {
    __shared__ typename Fmt<F>::Tab tab;
    __shared__ __align__(16) Stage<J> stage;
    tables<F>(tab);
    constexpr int PER = D / 256;
    const int pc = blockIdx.x / PER, n = P.v[pc].n, off = P.v[pc].off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3, stride = units / 256 * Fmt<F>::BYTES, m0 = blockIdx.x % PER * 256 + 32 * warp;
    const uint8_t* const w[2] = {P.v[pc].down + (size_t) m0 * stride, P.v[pc].down + (size_t) (m0 + 16) * stride};
    float y[J][2][4];
    products<F, J>(y, w, stride, units / 256, h + (size_t) pc * J * (units / SPAN) * SPAN, hz + (size_t) pc * J * (units / SPAN) * 4, stage, tab);
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int row = ROWS * j + 2 * q + c;
            if (row >= n) continue;
            const size_t to = (size_t) rows[off + row] * D + m0 + r;
            const float a = weights[off + row];
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const size_t at = to + 16 * k + 8 * i;
                    long long v;
                    if (fixed(a * y[j][k][2 * i + c], v)) atomicAdd(acc + at, (unsigned long long) v);
                    else out[at] = __int_as_float(0x7fc00000);
                }
        }
}

template <int F>
void hidden(int groups, unsigned blocks, cudaStream_t s, const Pieces& P, int units, int fmt_down, float lim, const uint2* x, const float4* z, uint2* h, float4* hz) {
    switch (groups) {
        case 1: k_q8_hidden<F, 1><<<blocks, 256, 0, s>>>(P, units, fmt_down, lim, x, z, h, hz); break;
        case 2: k_q8_hidden<F, 2><<<blocks, 256, 0, s>>>(P, units, fmt_down, lim, x, z, h, hz); break;
        case 4: k_q8_hidden<F, 4><<<blocks, 256, 0, s>>>(P, units, fmt_down, lim, x, z, h, hz); break;
        case 8: k_q8_hidden<F, 8><<<blocks, 256, 0, s>>>(P, units, fmt_down, lim, x, z, h, hz); break;
    }
}
template <int F>
void down(int groups, unsigned blocks, cudaStream_t s, const Pieces& P, int units, const uint2* h, const float4* hz, const unsigned* rows, const float* w, unsigned long long* acc, float* out) {
    switch (groups) {
        case 1: k_q8_down<F, 1><<<blocks, 256, 0, s>>>(P, units, h, hz, rows, w, acc, out); break;
        case 2: k_q8_down<F, 2><<<blocks, 256, 0, s>>>(P, units, h, hz, rows, w, acc, out); break;
        case 4: k_q8_down<F, 4><<<blocks, 256, 0, s>>>(P, units, h, hz, rows, w, acc, out); break;
        case 8: k_q8_down<F, 8><<<blocks, 256, 0, s>>>(P, units, h, hz, rows, w, acc, out); break;
    }
}
}  // namespace

// Most pieces of a launch, and the bytes that rows take for the products: `groups` (1, 2, 4 or 8) times 8 rows of `k` values, scales and all.
int32_t dsq8_pieces() { return PIECES; }
size_t dsq8_bytes(int groups, int k) { return (size_t) groups * (k / SPAN) * (SPAN * sizeof(uint2) + 4 * sizeof(float4)); }

// acc[rows[i]] += w[i] * expert(x[rows[i]]) in fixed point for the entries i of the pieces: experts (gate, up, down), lists' offsets, numbers of rows, each at most 8 `groups`. gate and up have the
// same format. xb and hb: device memory for np * dsq8_bytes(groups, 5120) and np * dsq8_bytes(groups, units) bytes, aligned to 256.
int32_t dsq8_run(const uint8_t* const (*w)[3], const int* off, const int* n, int np, int groups, const int fmt[3], int units, float lim, const float* x, const unsigned* rows, const float* weights,
                 uint8_t* xb, uint8_t* hb, long long* acc, float* out, cudaStream_t s) {
    if (np < 1 || np > PIECES || (groups != 1 && groups != 2 && groups != 4 && groups != 8) || fmt[0] != fmt[1] || units % 256) { dsc_set_err_("dsq8_run: arguments"); return (int32_t) cudaErrorInvalidValue; }
    Pieces P;
    for (int i = 0; i < np; ++i) P.v[i] = {w[i][0], w[i][1], w[i][2], off[i], n[i]};
    const size_t xs = (size_t) np * groups * (D / SPAN), hs = (size_t) np * groups * (units / SPAN);
    uint2 *const xq = (uint2*) xb, *const hq = (uint2*) hb;
    float4 *const xz = (float4*) (xq + xs * SPAN), *const hz = (float4*) (hq + hs * SPAN);
    const size_t threads = xs * ROWS;
    k_q8_rows<<<(unsigned) ((threads + 255) / 256), 256, 0, s>>>(P, np, groups, fmt[0], x, rows, xq, xz);
    const unsigned hb_n = np * (units / 128), db_n = np * (D / 256);
    switch (fmt[0]) {
        case DSC_IQ1_M: hidden<DSC_IQ1_M>(groups, hb_n, s, P, units, fmt[2], lim, xq, xz, hq, hz); break;
        case DSC_IQ2_XXS: hidden<DSC_IQ2_XXS>(groups, hb_n, s, P, units, fmt[2], lim, xq, xz, hq, hz); break;
        case DSC_IQ2_XS: hidden<DSC_IQ2_XS>(groups, hb_n, s, P, units, fmt[2], lim, xq, xz, hq, hz); break;
        default: dsc_set_err_("dsq8_run: format"); return (int32_t) cudaErrorInvalidValue;
    }
    switch (fmt[2]) {
        case DSC_IQ1_M: down<DSC_IQ1_M>(groups, db_n, s, P, units, hq, hz, rows, weights, (unsigned long long*) acc, out); break;
        case DSC_IQ2_XXS: down<DSC_IQ2_XXS>(groups, db_n, s, P, units, hq, hz, rows, weights, (unsigned long long*) acc, out); break;
        case DSC_IQ2_XS: down<DSC_IQ2_XS>(groups, db_n, s, P, units, hq, hz, rows, weights, (unsigned long long*) acc, out); break;
        default: dsc_set_err_("dsq8_run: format"); return (int32_t) cudaErrorInvalidValue;
    }
    CK(cudaGetLastError());
    return 0;
}
