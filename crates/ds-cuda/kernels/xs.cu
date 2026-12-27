// See xs.h.
//
// Weights: sixteen whole rows come into shared memory while the ones before them are used. No register waits for VRAM, and VRAM is read in long runs.
// Products: mma.sync on bytes, exact. A lane turns an entry of the grids (eight weights) into bytes; the scales of IQ1_M and IQ2_XS go into them (read_q8.cu), that of
// IQ2_XXS multiplies the sum. Rows of x are 16-bit integers, 256 values with one scale, in two bytes: so the eight columns of an mma are four rows, and up to four cost
// what one costs.
// A block of 256 columns gives an exact integer, and these are added up in the order of the columns. So a row has the same bits whichever experts, rows and cards share a launch.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include "dsc.h"
#include "pdl.h"
#include "xb.h"
#include "xs.h"
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
constexpr int D = 5120, KE = 6;
constexpr float TOP = 12582912.f;            // 1.5 * 2^23: an integer added to its bits is the same integer added to it
constexpr uint32_t TOP_BITS = 0x4B400000u;
constexpr float XMAX = 32639.f;              // 127 * 256 + 127

// ---- copies from VRAM to shared memory that nobody waits for: 16 bytes a thread, and a barrier through which nobody gets until all of them are there
// (cp.async.bulk would be one instruction for all of it, but at the first one the driver takes 17.9 MiB of VRAM for each SM: 1.25 GB on an RTX 5070 Ti, driver of December 2026.)
__device__ __forceinline__ uint32_t at(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(uint64_t* b, int threads) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(at(b)), "r"(threads) : "memory"); }
__device__ __forceinline__ void bar_wait(const uint64_t* b, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(ok) : "r"(at(b)), "r"(parity) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void copy16(void* to, const void* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(at(to)), "l"(from) : "memory"); }
// This thread arrives at the barrier when its copies so far are there. Every thread of the block does so once in each phase.
__device__ __forceinline__ void bar_copied(uint64_t* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(at(b)) : "memory"); }

// ---- products. mma.sync.m16n8k32: lane l has rows l / 4 and l / 4 + 8 of the weights, column l / 4 of x, and the sums of its two rows with columns 2 q and 2 q + 1 (q = l % 4),
// which are the low and the high byte of row q of x. Of the 32 columns of the weights it has eight, one entry of the grids; which ones, both sides must agree on.
__device__ __forceinline__ void mma_first(int (&c)[4], const uint32_t (&a)[4], uint2 x, uint32_t from) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x.x), "r"(x.y), "r"(from));
}
__device__ __forceinline__ void mma_more(int (&c)[4], const uint32_t (&a)[4], uint2 x) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x.x), "r"(x.y));
}
__device__ __forceinline__ float untop(int c) { return __int_as_float(c) - TOP; }

// A pattern has a nibble for each of eight weights, which says to prmt where in (plus, minus) its byte is: the low two bits are the grid value's number, the third one is the sign.
__device__ __forceinline__ uint32_t nibbles(uint64_t g) {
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
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// Per format: Tab, tables in shared memory; step, where column group g (eight columns) of a block goes: step of 32 columns, and q of the lane there;
// block: y[i] += a block of 256 columns of the lane's two rows p[i] times x, whose integers have the scale s and the sum `sum`.
template <int F> struct Dec;

template <> struct Dec<DSC_IQ1_M> {
    static constexpr int BYTES = 56;
    struct Tab { uint32_t grid[2048]; uint2 times[8]; };
    __device__ static void table(Tab& t) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) t.grid[i] = nibbles(((dsq_iq1s_grid[i] & 0x0303030303030303ull) + 0x0101010101010101ull) & 0x0303030303030303ull);  // -1, 0, 1
        const int s = threadIdx.x;  // v of (2 s + 1) (8 g + 1) = 2 v + 1, and of (2 s + 1) (8 g - 1)
        if (s < 8) t.times[s] = make_uint2(pack3(-7 * s - 4, s, 9 * s + 4), pack3(-9 * s - 5, -s - 1, 7 * s + 3));
    }
    __device__ __forceinline__ static int step(int g) { return g & 7; }
    __device__ __forceinline__ static int place(int g) { return g >> 3; }
    __device__ __forceinline__ static void block(const uint8_t* const (&p)[2], const Tab& t, const uint2 (&x)[8][32], float s, float sum, int q, float (&y)[2]) {
        const int lane = threadIdx.x & 31;
        uint2 qs[2];
        uint32_t lo[2], hi[2], sl[2], sh[2], sc[2];
        float d[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            qs[i] = *(const uint2*) (p[i] + 8 * q);
            const uint32_t h = *(const uint32_t*) (p[i] + 32 + 4 * q);
            const uint2 e = *(const uint2*) (p[i] + 48);
            lo[i] = h & 0x07070707u; hi[i] = (h >> 4) & 0x07070707u;
            sl[i] = h << 4; sh[i] = h;
            sc[i] = (q & 2 ? e.y : e.x) >> (16 * (q & 1));
            const uint32_t f = ((e.x >> 12) & 0xF) | ((e.x >> 24) & 0xF0) | ((e.y >> 4) & 0xF00) | ((e.y >> 16) & 0xF000);
            d[i] = __half2float(__ushort_as_half((unsigned short) f)) * 0.125f;
        }
        int c[4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t a[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t j = k >> 1, w = k < 4 ? qs[i].x : qs[i].y, o = k & 1 ? hi[i] : lo[i];
                const uint32_t idx = prmt(w, o, (k & 3) | (4 + j) << 4 | (12 + j) << 8 | (12 + j) << 12);                          // byte k of w, byte j of o, and two zeros (its sign)
                const uint32_t neg = prmt(k & 1 ? sh[i] : sl[i], 0, 0x1111u * (8 + j));                                              // the sign of byte j, four times
                const uint32_t pat = t.grid[idx] | (neg & 0x44444444u);
                const uint2 u = t.times[(sc[i] >> (3 * j)) & 7];
                a[i] = prmt(u.x, u.y, pat);
                a[i + 2] = prmt(u.x, u.y, pat >> 16);
            }
            if (k == 0) mma_first(c, a, x[k][lane], TOP_BITS);
            else mma_more(c, a, x[k][lane]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) y[i] = fmaf(fmaf(fmaf(untop(c[2 * i + 1]), 256.f, untop(c[2 * i])), 2.f, sum), s * d[i], y[i]);
    }
};

template <> struct Dec<DSC_IQ2_XXS> {
    static constexpr int BYTES = 66;
    struct Tab { uint32_t grid[256], sign[128]; };
    __device__ static void table(Tab& t) {
        const int i = threadIdx.x;
        if (i < 256) t.grid[i] = nibbles(dsq_iq2xxs_grid[i] >> 4);  // 8, 25, 43
        if (i < 128) t.sign[i] = sign_pattern(i);
    }
    __device__ __forceinline__ static int step(int g) { return g >> 2; }
    __device__ __forceinline__ static int place(int g) { return g & 3; }
    __device__ __forceinline__ static void block(const uint8_t* const (&p)[2], const Tab& t, const uint2 (&x)[8][32], float s, float, int q, float (&y)[2]) {
        const int lane = threadIdx.x & 31;
        int sum[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t a[4];
            int w[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t* const e = p[i] + 2 + 8 * k;
                const uint32_t h = *(const unsigned short*) (e + 4) | (uint32_t) *(const unsigned short*) (e + 6) << 16;
                const uint32_t pat = t.grid[e[q]] | t.sign[(h >> (7 * q)) & 127];
                a[i] = prmt(0x002B1908u, 0x00D5E7F8u, pat);
                a[i + 2] = prmt(0x002B1908u, 0x00D5E7F8u, pat >> 16);
                w[i] = (int) (((h >> 27) & 30) | 1);
            }
            int c[4];
            mma_first(c, a, x[k][lane], 0u);
#pragma unroll
            for (int j = 0; j < 4; ++j) sum[j] += c[j] * w[j >> 1];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) y[i] = fmaf(fmaf((float) sum[2 * i + 1], 256.f, (float) sum[2 * i]), s * (half_at(p[i]) * 0.125f), y[i]);
    }
};

template <> struct Dec<DSC_IQ2_XS> {
    static constexpr int BYTES = 74;
    struct Tab { uint32_t grid[512], sign[128]; uint4 times[16]; };
    __device__ static void table(Tab& t) {
        const int i = threadIdx.x;
        if (i < 512) t.grid[i] = nibbles(dsq_iq2xs_grid[i] >> 4);
        if (i < 128) t.sign[i] = sign_pattern(i);
        if (i < 16) {  // (2 i + 1) (8, 25, 43) = 32 h + l
            const int w[3] = {8 * (2 * i + 1), 25 * (2 * i + 1), 43 * (2 * i + 1)};
            int h[3], l[3];
            for (int j = 0; j < 3; ++j) { h[j] = (w[j] + 16) >> 5; l[j] = w[j] - 32 * h[j]; }
            t.times[i] = make_uint4(pack3(h[0], h[1], h[2]), pack3(-h[0], -h[1], -h[2]), pack3(l[0], l[1], l[2]), pack3(-l[0], -l[1], -l[2]));
        }
    }
    __device__ __forceinline__ static int step(int g) { return g >> 2; }
    __device__ __forceinline__ static int place(int g) { return g & 3; }
    __device__ __forceinline__ static void block(const uint8_t* const (&p)[2], const Tab& t, const uint2 (&x)[8][32], float s, float, int q, float (&y)[2]) {
        const int lane = threadIdx.x & 31;
        int h[4], l[4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t ah[4], al[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t v = *(const unsigned short*) (p[i] + 2 + 8 * k + 2 * q);
                const uint32_t pat = t.grid[v & 511] | t.sign[v >> 9];
                const uint4 u = t.times[(p[i][66 + k] >> (4 * (q >> 1))) & 15];
                ah[i] = prmt(u.x, u.y, pat);
                ah[i + 2] = prmt(u.x, u.y, pat >> 16);
                al[i] = prmt(u.z, u.w, pat);
                al[i + 2] = prmt(u.z, u.w, pat >> 16);
            }
            const uint2 v = x[k][lane];
            if (k == 0) { mma_first(h, ah, v, TOP_BITS); mma_first(l, al, v, TOP_BITS); }
            else { mma_more(h, ah, v); mma_more(l, al, v); }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float a = fmaf(untop(h[2 * i]), 32.f, untop(l[2 * i])), b = fmaf(untop(h[2 * i + 1]), 32.f, untop(l[2 * i + 1]));
            y[i] = fmaf(fmaf(b, 256.f, a), s * (half_at(p[i]) * 0.125f), y[i]);
        }
    }
};

// 256 values of row j, of which this lane of a warp has eight: integers in two planes of bytes. A NaN or an infinity makes the scale one, and so what comes of the row.
template <int F>
__device__ __forceinline__ void to_planes(const float4 a, const float4 b, uint2 (&x)[8][32], float& scale, float& sum, int j) {
    const int lane = threadIdx.x & 31;
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t top = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = max(top, __shfl_xor_sync(~0u, top, o));
    const bool none = top < __float_as_uint(1e-30f);
    const float inv = none ? 0.f : XMAX / __uint_as_float(top);
    uint32_t w[2][2] = {{0u, 0u}, {0u, 0u}};
    int all = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = __float2int_rn(v[i] * inv), h = (n + 128) >> 8, l = n - (h << 8);
        w[0][i >> 2] |= (uint32_t) (l & 255) << (8 * (i & 3));
        w[1][i >> 2] |= (uint32_t) (h & 255) << (8 * (i & 3));
        all += n;
    }
    if (F == DSC_IQ1_M)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) all += __shfl_xor_sync(~0u, all, o);
    const int k = Dec<F>::step(lane), q = Dec<F>::place(lane);
    x[k][8 * j + q] = make_uint2(w[0][0], w[0][1]);
    x[k][8 * j + 4 + q] = make_uint2(w[1][0], w[1][1]);
    if (lane == 0) {
        scale = none ? 0.f : __uint_as_float(top) / XMAX;
        sum = (float) all;
    }
}

// The different experts of a launch, in the order of their first places, and who wants them.
struct Wanted {
    static constexpr int MOST = XS_ROWS * KE;
    int n, pad;
    const uint8_t* blob[MOST];
    int8_t slot[MOST][XS_ROWS];  // the expert's place among the six of each row, -1 = the row does not want it
};
// By one warp.
__device__ __forceinline__ void different(Wanted& w, const void* const* blob, int T) {
    const int lane = threadIdx.x & 31;
    const uint8_t* const e = lane < T * KE ? (const uint8_t*) blob[lane] : nullptr;
    if (lane < Wanted::MOST) *(uint32_t*) w.slot[lane] = ~0u;
    const int first = __ffs(__match_any_sync(~0u, (unsigned long long) e)) - 1;
    const uint32_t firsts = __ballot_sync(~0u, e && first == lane);
    if (e) {
        const int i = __popc(firsts & ((1u << first) - 1));
        if (first == lane) w.blob[i] = e;
        w.slot[i][lane / KE] = (int8_t) (lane % KE);
    }
    if (lane == 0) w.n = __popc(firsts);
    __syncwarp();
}

// Of `all` tiles, this block has count(all) from mine(all) on.
__device__ __forceinline__ int mine(int all) { return (int) ((long long) blockIdx.x * all / gridDim.x); }
__device__ __forceinline__ int count(int all) { return (int) ((long long) (blockIdx.x + 1) * all / gridDim.x) - mine(all); }
// A block has room for two tiles: number i goes to place i & 1, and has come when that place's barrier is through its phase i >> 1.

// ---- gate and up. A tile: rows 8 i .. 8 i + 7 of both matrices of an expert, the first ones in rows 0 to 7 of the mma, the others in 8 to 15. Warp b does its columns 256 b on.
template <int F> struct GuRoom {
    static constexpr int NB = D / 256, ROW = NB * Dec<F>::BYTES, HALF = 8 * ROW, PARTS = F == DSC_IQ2_XS ? 1 : 2;
    uint8_t w[2][2 * HALF];
    uint2 x[NB][8][32];
    float2 part[PARTS][NB][32];
    float scale[NB][XS_ROWS], sum[NB][XS_ROWS];
    typename Dec<F>::Tab tab;
    Wanted want;
    uint64_t bar[2];
    int at[8];  // which tile number i of the block is: at[i & 7], -1 = there is no more
};

template <int F, bool LOADS>
__global__ void __launch_bounds__(D / 256 * 32, 1) k_xs_gu(XsArgs a) {
    using R = GuRoom<F>;
    constexpr int NB = R::NB, HALF = R::HALF, PARTS = R::PARTS;
    extern __shared__ __align__(16) uint8_t room[];
    R& s = *(R*) room;
    const int tid = threadIdx.x, b = tid >> 5, lane = tid & 31, q = lane & 3, r = lane >> 2, T = a.t, per = a.fe / 8;
    let_next_start();
    float4 v[XS_ROWS][2];
#pragma unroll
    for (int t = 0; t < XS_ROWS; ++t)
        if (t < T) {
            const float4* const p = (const float4*) (a.x + t * D + 256 * b + 8 * lane);
            v[t][0] = p[0]; v[t][1] = p[1];
        }
    // tile i of this block: gate and up of its eight rows come together
    const auto ask = [&](int i) {
        const int at = s.at[i & 7], e = at / per;
        const uint8_t* const from = s.want.blob[e] + (size_t) (at - e * per) * HALF;
#pragma unroll
        for (int c = 0; c < 2 * HALF; c += NB * 32 * 16) {
            const int to = c + tid * 16;
            if (to < 2 * HALF) copy16(s.w[i & 1] + to, from + to + (to < HALF ? 0 : a.up_off - HALF));
        }
        bar_copied(&s.bar[i & 1]);
    };
    if (b == 0) {
        different(s.want, a.blob, T);
        if (tid < 2) bar_init(&s.bar[tid], NB * 32);
    }
    __syncthreads();
    const int all = s.want.n * per, g = gridDim.x, n = count(all);
    // The first three tiles of a block are its own, the others go to who comes first: VRAM serves some SMs faster than others, and the last one would end 6 us after the first.
    const bool turns = all >= 4 * g;
    if (tid < 8) s.at[tid] = turns ? (tid < 3 ? 3 * (int) blockIdx.x + tid : -1) : tid < n ? mine(all) + tid : -1;
    __syncthreads();
    if (s.at[0] >= 0) ask(0);
    if (s.at[1] >= 0) ask(1);
    Dec<F>::table(s.tab);
#pragma unroll
    for (int t = 0; t < XS_ROWS; ++t)
        if (t < T) to_planes<F>(v[t][0], v[t][1], s.x[b], s.scale[b][t], s.sum[b][t], t);
    __syncthreads();
    const float xs = s.scale[b][q], sum = s.sum[b][q];
    // all parts of tile i are there: one warp adds them up
    const auto finish = [&](int i) {
        if (b != i % NB) return;
        float g = 0.f, h = 0.f;
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            const float2 y = s.part[i & (PARTS - 1)][c][lane];
            g += y.x; h += y.y;
        }
        const int at = s.at[i & 7], e = at / per, place = q < T ? s.want.slot[e][q] : -1;
        if (place < 0) return;
        g = fminf(g, a.lim);
        h = fminf(fmaxf(h, -a.lim), a.lim);
        a.act[(size_t) (q * KE + place) * a.fe + 8 * (at - e * per) + r] = g / (1.f + expf(-g)) * h;
    };
    int i = 0;
    for (; s.at[i & 7] >= 0; ++i) {
        int next = -1;
        if (tid == 0) next = turns ? 3 * g + (int) atomicAdd(a.turn, 1u) : i + 3 < n ? mine(all) + i + 3 : all;
        bar_wait(&s.bar[i & 1], (i >> 1) & 1);
        const uint8_t* const w = s.w[i & 1] + r * R::ROW + b * Dec<F>::BYTES;
        const uint8_t* const p[2] = {w, w + HALF};
        float y[2] = {0.f, 0.f};
        if (LOADS) y[0] = *(const unsigned short*) p[0];
        else Dec<F>::block(p, s.tab, s.x[b], xs, sum, q, y);
        s.part[i & (PARTS - 1)][b][lane] = make_float2(y[0], y[1]);
        if (PARTS == 2 && i > 0) finish(i - 1);
        if (tid == 0) s.at[(i + 3) & 7] = next < all ? next : -1;
        __syncthreads();
        if (s.at[(i + 2) & 7] >= 0) ask(i + 2);
        if (PARTS == 1) {
            finish(i);
            __syncthreads();
        }
    }
    if (PARTS == 2 && i > 0) finish(i - 1);
}

// ---- down. A tile: 16 rows of an expert's matrix with all its NB blocks of columns, a warp for each. Up to TT tiles of an expert that follow each other come together.
template <int F, int NB> struct DownRoom {
    static constexpr int TT = NB == 9 ? 2 : NB == 5 ? 4 : 5, ROW = NB * Dec<F>::BYTES, TILE = 16 * ROW;
    uint8_t w[2][TT * TILE];
    uint2 x[NB][8][32];
    float2 part[2][TT * NB][32];
    float scale[NB][XS_ROWS], sum[NB][XS_ROWS];
    typename Dec<F>::Tab tab;
    Wanted want;
    uint64_t bar[2];
};

template <int F, int NB, bool LOADS>
__global__ void __launch_bounds__(DownRoom<F, NB>::TT * NB * 32, 1) k_xs_down(XsArgs a) {
    using R = DownRoom<F, NB>;
    constexpr int TT = R::TT, W = TT * NB, PER = D / 16, FE = NB * 256;
    extern __shared__ __align__(16) uint8_t room[];
    R& s = *(R*) room;
    const int tid = threadIdx.x, warp = tid >> 5, tt = warp / NB, b = warp - tt * NB, lane = tid & 31, q = lane & 3, r = lane >> 2, T = a.t;
    int end = 0, asked = 0;
    const auto together = [&](int at) { return min(min(TT, PER - at % PER), end - at); };  // the tiles that come with tile `at`
    const auto ask = [&](int i) {
        const int m = together(asked);
        if (m <= 0) return;
        const uint8_t* const from = s.want.blob[asked / PER] + a.down_off + (size_t) (asked % PER) * R::TILE;
#pragma unroll
        for (int c = 0; c < TT * R::TILE; c += W * 32 * 16)
            if (c + tid * 16 < m * R::TILE) copy16(s.w[i & 1] + c + tid * 16, from + c + tid * 16);
        bar_copied(&s.bar[i & 1]);
        asked += m;
    };
    if (warp == 0) {
        different(s.want, a.blob, T);
        if (tid < 2) bar_init(&s.bar[tid], W * 32);
    }
    Dec<F>::table(s.tab);
    __syncthreads();
    const int first = mine(s.want.n * PER);
    end = first + count(s.want.n * PER);
    if (first == end) return;
    asked = first;
    ask(0);
    ask(1);
    after_previous();  // which experts there are is known since the kernel before that one: their weights are on the way
    if (blockIdx.x == 0 && tid == 0) *(volatile uint32_t*) a.turn = 0;  // for the next k_xs_gu, which starts when this kernel has ended
    // row j of the products: the j-th row t of the window that wants expert e, which is the k-th of that row's six; k < 0: there is none
    const auto wants = [&](int e, int j, int& t, int& k) {
        for (t = 0; t < T; ++t) {
            k = s.want.slot[e][t];
            if (k >= 0 && j-- == 0) return;
        }
        k = -1;
    };
    // all parts of the n tiles from `at` on, number i, are there: a warp of each tile adds them up
    const auto finish = [&](int i, int at, int n) {
        if (b != i % NB || tt >= n) return;
        float g = 0.f, h = 0.f;
#pragma unroll
        for (int c = 0; c < NB; ++c) {
            const float2 y = s.part[i & 1][tt * NB + c][lane];
            g += y.x; h += y.y;
        }
        int t, k;
        wants(at / PER, q, t, k);
        if (k < 0) return;
        float* const o = a.out + (size_t) (t * KE + k) * D + 16 * (at % PER + tt) + r;
        o[0] = g;
        o[8] = h;
    };
    int e = -1, before = 0, n = 0, i = 0;
    float xs = 0.f, sum = 0.f;
    for (int at = first; at < end; at += n, ++i) {
        if (at / PER != e) {  // another expert: its hidden values
            e = at / PER;
            for (int c = warp; c < XS_ROWS * NB; c += W) {
                int t, k;
                wants(e, c / NB, t, k);
                if (k < 0) break;
                const float4* const p = (const float4*) (a.act + (size_t) (t * KE + k) * FE + 256 * (c % NB) + 8 * lane);
                to_planes<F>(p[0], p[1], s.x[c % NB], s.scale[c % NB][c / NB], s.sum[c % NB][c / NB], c / NB);
            }
            __syncthreads();
            xs = s.scale[b][q]; sum = s.sum[b][q];
        }
        const int had = n;
        n = together(at);
        bar_wait(&s.bar[i & 1], (i >> 1) & 1);
        if (tt < n) {
            const uint8_t* const w = s.w[i & 1] + (16 * tt + r) * R::ROW + b * Dec<F>::BYTES;
            const uint8_t* const p[2] = {w, w + 8 * R::ROW};
            float y[2] = {0.f, 0.f};
            if (LOADS) y[0] = *(const unsigned short*) p[0];
            else Dec<F>::block(p, s.tab, s.x[b], xs, sum, q, y);
            s.part[i & 1][warp][lane] = make_float2(y[0], y[1]);
        }
        if (i > 0) finish(i - 1, before, had);
        __syncthreads();
        ask(i + 2);
        before = at;
    }
    finish(i - 1, before, n);
}

int blocks_here() {
    static std::atomic<int> of[32];
    int d = 0;
    cudaGetDevice(&d);
    if (d < 0 || d >= 32) d = 0;
    int n = of[d];
    if (!n) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
        of[d] = n;
    }
    return n;
}

// The limit of shared memory belongs to a kernel and a device.
template <class K> cudaError_t allow(K k, size_t bytes, std::atomic<uint32_t>& done) {
    int d = 0;
    cudaGetDevice(&d);
    const uint32_t me = 1u << (d & 31);
    if (done & me) return cudaSuccess;
    const cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
    if (e == cudaSuccess) done |= me;
    return e;
}

template <int F, bool LOADS> cudaError_t gu(const XsArgs& a, cudaStream_t s) {
    static std::atomic<uint32_t> done(0);
    if (cudaError_t e = allow(k_xs_gu<F, LOADS>, sizeof(GuRoom<F>), done)) return e;
    k_xs_gu<F, LOADS><<<blocks_here(), D / 256 * 32, sizeof(GuRoom<F>), s>>>(a);
    return cudaGetLastError();
}
template <int F, int NB, bool LOADS> cudaError_t down(const XsArgs& a, cudaStream_t s) {
    static std::atomic<uint32_t> done(0);
    if (cudaError_t e = allow(k_xs_down<F, NB, LOADS>, sizeof(DownRoom<F, NB>), done)) return e;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(blocks_here());
    c.blockDim = dim3(DownRoom<F, NB>::TT * NB * 32);
    c.dynamicSmemBytes = sizeof(DownRoom<F, NB>);
    c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    return cudaLaunchKernelEx(&c, k_xs_down<F, NB, LOADS>, a);
}
template <bool LOADS> cudaError_t gu_of(int fmt, const XsArgs& a, cudaStream_t s) {
    return fmt == DSC_IQ1_M ? gu<DSC_IQ1_M, LOADS>(a, s) : fmt == DSC_IQ2_XXS ? gu<DSC_IQ2_XXS, LOADS>(a, s) : gu<DSC_IQ2_XS, LOADS>(a, s);
}
template <int F, bool LOADS> cudaError_t down_nb(const XsArgs& a, cudaStream_t s) { return a.fe == 2304 ? down<F, 9, LOADS>(a, s) : a.fe == 1280 ? down<F, 5, LOADS>(a, s) : down<F, 4, LOADS>(a, s); }
template <bool LOADS> cudaError_t down_of(int fmt, const XsArgs& a, cudaStream_t s) {
    return fmt == DSC_IQ1_M ? down_nb<DSC_IQ1_M, LOADS>(a, s) : fmt == DSC_IQ2_XXS ? down_nb<DSC_IQ2_XXS, LOADS>(a, s) : down_nb<DSC_IQ2_XS, LOADS>(a, s);
}
bool fmt_ok(int f) { return f == DSC_IQ1_M || f == DSC_IQ2_XXS || f == DSC_IQ2_XS; }
bool args_ok(int f, const XsArgs* a) {
    return fmt_ok(f) && a->blob && a->act && a->turn && a->t >= 1 && a->t <= XS_ROWS && (a->fe == 2304 || a->fe == 1280 || a->fe == 1024) && a->up_off % 16 == 0 && a->down_off % 16 == 0;
}
}  // namespace

extern "C" int32_t xs_ok(int32_t fmt_gu, int32_t fmt_down, int32_t fe) { return fmt_ok(fmt_gu) && fmt_ok(fmt_down) && (fe == 2304 || fe == 1280 || fe == 1024); }

extern "C" int32_t xs_gu(int32_t fmt, const XsArgs* a, void* stream) {
    if (!args_ok(fmt, a) || !a->x) return dsc_fail_(cudaErrorInvalidValue, "xs_gu: arguments");
    CK(gu_of<false>(fmt, *a, (cudaStream_t) stream));
    return 0;
}
extern "C" int32_t xs_down(int32_t fmt, const XsArgs* a, void* stream) {
    if (!args_ok(fmt, a) || !a->out) return dsc_fail_(cudaErrorInvalidValue, "xs_down: arguments");
    CK(down_of<false>(fmt, *a, (cudaStream_t) stream));
    return 0;
}

// ---- bench: the experts' steps of many layers, one after another in one graph, with given picks
namespace {
__global__ void k_swiglu(const float* __restrict__ part, size_t pstride, int nch, float* __restrict__ act, int T, int fe, float lim) {  // as in layer.cu
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KE * T * fe) return;
    const int e = i / (T * fe), r = i - e * T * fe, tt = r / fe, j = r - tt * fe;
    const float* p = part + (size_t) tt * pstride;
    float g = 0.f, u = 0.f;
    for (int c = 0; c < nch; ++c) {
        g += p[(size_t) (c * 2 * KE + 2 * e) * fe + j];
        u += p[(size_t) (c * 2 * KE + 2 * e + 1) * fe + j];
    }
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
    act[i] = g / (1.f + expf(-g)) * u;
}
constexpr int BT = 8;
struct Bufs {
    float *x, *part, *act, *dpart;
    XbGroup *gu, *down;
    DscGemvJob *jgu, *jdown;
    const void** blob;
    void* zero;
};
}  // namespace

// The experts' step of a layer: blob[t][k] = expert k of row t (gate at 0), NULL = not in VRAM.
struct XsStep {
    int32_t fmt_gu, fmt_down, fe;
    uint32_t up_off, down_off, pad;
    const void* blob[BT][KE];
};
// what: 1 = gate and up, 2 = hidden values (only `how` 0), 4 = down. how: 0 = one group of matrices a row, as the graph has it; 1 = xs.cu; 2 = its bulk copies alone.
// ms for all steps, from `reps` graphs behind each other. out: the experts' sums of the last step [t][6][5120] if not NULL (host).
extern "C" int32_t xs_bench(const XsStep* steps, int32_t n, int32_t t, int32_t what, int32_t how, int32_t reps, const float* x, double* ms, float* out) {
    if (n < 1 || t < 1 || t > BT || (how && t > XS_ROWS)) return dsc_fail_(cudaErrorInvalidValue, "xs_bench: arguments");
    if (int32_t r = xb_init()) return r;
    constexpr int FF = 2304, NCH = 5;
    const size_t pstride = (size_t) NCH * 2 * KE * FF;
    Bufs b = {};
    void* all[16];
    int na = 0;
    const auto get = [&](size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) == cudaSuccess) { cudaMemset(p, 0, bytes); all[na++] = p; }
        return p;
    };
    b.x = (float*) get((size_t) t * D * 4);
    b.part = (float*) get(t * pstride * 4);
    b.act = (float*) get((size_t) t * KE * FF * 4);
    b.dpart = (float*) get((size_t) t * KE * NCH * D * 4);
    b.gu = (XbGroup*) get((size_t) n * t * sizeof(XbGroup));
    b.down = (XbGroup*) get((size_t) n * t * KE * sizeof(XbGroup));
    b.jgu = (DscGemvJob*) get((size_t) n * t * 2 * KE * sizeof(DscGemvJob));
    b.jdown = (DscGemvJob*) get((size_t) n * t * KE * sizeof(DscGemvJob));
    b.blob = (const void**) get((size_t) n * BT * KE * sizeof(void*));
    b.zero = get(16 << 20);
    uint32_t* const turn = (uint32_t*) get(4);
    cudaStream_t s = nullptr;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    const auto body = [&]() -> int32_t {
        if (na < 11) return dsc_fail_(cudaErrorMemoryAllocation, "xs_bench");
        CK(cudaMemcpy(b.x, x, (size_t) t * D * 4, cudaMemcpyHostToDevice));
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        for (int i = 0; i < n; ++i) {
            const XsStep& p = steps[i];
            XbGroup gu[BT] = {}, dn[BT * KE] = {};
            DscGemvJob jg[BT * 2 * KE], jd[BT * KE];
            const int nd = xb_pick(p.fmt_down, p.fe, 1) >= 0 ? xb_nch(p.fmt_down, p.fe, 1, 0) : 1;
            for (int r = 0; r < t; ++r)
                for (int k = 0; k < KE; ++k) {
                    const uint8_t* const e = (const uint8_t*) p.blob[r][k];
                    const void *gate = e ? e : b.zero, *up = e ? e + p.up_off : b.zero, *down = e ? e + p.down_off : b.zero;
                    const float* const h = b.act + (size_t) (k * t + r) * p.fe;
                    float *const y = b.part + r * pstride, *const o = b.dpart + (size_t) (r * KE + k) * nd * D;
                    gu[r].x = b.x + r * D; gu[r].y = y; gu[r].nw = 2 * KE; gu[r].w[2 * k] = gate; gu[r].w[2 * k + 1] = up;
                    jg[2 * (r * KE + k)] = {gate, b.x + r * D, y + 2 * k * p.fe};
                    jg[2 * (r * KE + k) + 1] = {up, b.x + r * D, y + (2 * k + 1) * p.fe};
                    dn[r * KE + k].x = h; dn[r * KE + k].y = o; dn[r * KE + k].nw = 1; dn[r * KE + k].w[0] = down;
                    jd[r * KE + k] = {down, h, o};
                }
            CK(cudaMemcpy(b.gu + i * t, gu, t * sizeof(XbGroup), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.down + i * t * KE, dn, t * KE * sizeof(XbGroup), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.jgu + i * t * 2 * KE, jg, t * 2 * KE * sizeof(DscGemvJob), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.jdown + i * t * KE, jd, t * KE * sizeof(DscGemvJob), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.blob + i * BT * KE, p.blob, sizeof(p.blob), cudaMemcpyHostToDevice));
        }
        const float lim = 1e30f;
        const auto one = [&](int i) -> int32_t {
            const XsStep& p = steps[i];
            const int vg = xb_pick(p.fmt_gu, D, 1), vd = xb_pick(p.fmt_down, p.fe, 1);
            int32_t r = 0;
            if (how) {
                const XsArgs a = {b.blob + i * BT * KE, p.up_off, p.down_off, b.x, b.act, b.dpart, t, p.fe, lim, turn};
                if (!(what & 4)) CK(cudaMemsetAsync(turn, 0, 4, s));  // what xs_down does
                if (what & 1) CK(how == 2 ? gu_of<true>(p.fmt_gu, a, s) : gu_of<false>(p.fmt_gu, a, s));
                if (what & 4) CK(how == 2 ? down_of<true>(p.fmt_down, a, s) : down_of<false>(p.fmt_down, a, s));
                return 0;
            }
            if (what & 1) r = vg >= 0 ? xb_gemv_dev(p.fmt_gu, vg, b.gu + i * t, t, p.fe, D, 1, s) : dsc_gemv_dev(p.fmt_gu, -1, b.jgu + i * t * 2 * KE, t * 2 * KE, p.fe, D, 1, s);
            if (r) return r;
            if (what & 2) {
                k_swiglu<<<t * KE * p.fe / 256, 256, 0, s>>>(b.part, pstride, vg >= 0 ? xb_nch(p.fmt_gu, D, 1, vg) : 1, b.act, t, p.fe, lim);
                CK(cudaGetLastError());
            }
            if (what & 4) r = vd >= 0 ? xb_gemv_dev(p.fmt_down, vd, b.down + i * t * KE, t * KE, D, p.fe, 1, s) : dsc_gemv_dev(p.fmt_down, -1, b.jdown + i * t * KE, t * KE, D, p.fe, 1, s);
            return r;
        };
        for (int i = 0; i < n; ++i)  // first outside a capture: attributes of the kernels, and the values
            if (int32_t r = one(i)) return r;
        CK(cudaStreamSynchronize(s));
        if (out) {
            const XsStep& p = steps[n - 1];
            const int nd = !how && xb_pick(p.fmt_down, p.fe, 1) >= 0 ? xb_nch(p.fmt_down, p.fe, 1, 0) : 1;
            float* h = new float[(size_t) t * KE * nd * D];
            const cudaError_t e = cudaMemcpy(h, b.dpart, (size_t) t * KE * nd * D * 4, cudaMemcpyDeviceToHost);
            for (int k = 0; k < t * KE; ++k)
                for (int j = 0; j < D; ++j) {
                    float v = 0.f;
                    for (int c = 0; c < nd; ++c) v += h[(size_t) (k * nd + c) * D + j];
                    out[(size_t) k * D + j] = v;
                }
            delete[] h;
            CK(e);
        }
        if (reps < 1) return 0;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        int32_t r = 0;
        for (int i = 0; i < n && !r; ++i) r = one(i);
        const cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (r) return r;
        CK(ce);
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float f = 0.f;
        CK(cudaEventElapsedTime(&f, e0, e1));
        *ms = f / reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return 0;
    };
    const int32_t rc = body();
    if (ge) cudaGraphExecDestroy(ge);
    if (g) cudaGraphDestroy(g);
    if (s) cudaStreamDestroy(s);
    for (int i = 0; i < na; ++i) cudaFree(all[i]);
    return rc;
}
