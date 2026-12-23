// "xa" expert kernels: GGUF bytes in place, direct decode, int8 tensor-core products.
//
// Idea: a weight is  w = d * (2s+1)/8 * code  with a small integer code (IQ1_M: 8g +- 1, IQ2: +-{8,25,43}) and a small integer scale (2s+1).
// The input vector x is cut into 256-value blocks; each block is turned into 32-bit fixed point (one power-of-two scale per block)
// and into 4 signed base-256 digit planes (int8). mma.sync m16n8k32 s8 then computes exact integer dot products of 16 weight rows
// with the 4 digit planes of 2 half-blocks at once (8 columns = 2 scale halves x 4 planes); the per-row integer scale is applied to the
// int32 results (IMAD) and the planes are recombined in float once per 256-block. No weight is ever converted to float one by one.
#include <mutex>
#include <map>
#include <atomic>
#include "xa.h"
#include "dsc.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {

constexpr int TAB_BYTES = 32768;  // 4096 x u64
#ifndef XA_NTHR
#define XA_NTHR 512
#endif
#ifndef XA_EXP
#define XA_EXP 0
#endif
constexpr int NTHR = XA_NTHR;
constexpr int NWARP = NTHR / 32;

__device__ uint64_t g_xa_iq1m[4096];  // index (nib << 8) | qs : bytes 8 g +- 1

__global__ void k_init_iq1m() {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    const unsigned long long grid = dsq_iq1s_grid[i & 2047];
    const int neg = i >> 11;  // bit 3 of the nibble
    unsigned long long r = 0;
    for (int j = 0; j < 8; ++j) {
        int gv = (int) (signed char) ((grid >> (8 * j)) & 0xff);
        int c = gv * 8 + (neg ? -1 : 1);
        r |= (unsigned long long) (c & 0xff) << (8 * j);
    }
    g_xa_iq1m[i] = r;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }

template <typename T> __device__ __forceinline__ T ldg_nc(const T* p) { return __ldg(p); }

// ---------------------------------------------------------------- IQ1_M
// Thread (h, u) of a row handles entries 16h + 2j + u (j = 0..7) of a 256-block: qs bytes 16h.., qh bytes 8h.. (one nibble each), scales of pairs 8h + j.
struct FmtIQ1M {
    static constexpr int BYTES = 56;
    static constexpr int PD = 2;
    static constexpr int TABB = TAB_BYTES;
    struct Raw { uint2 q0, q1, qh, sc; };
    struct Ctx { uint32_t qs[4], qh[2], sc32; float d8; };
    __device__ __forceinline__ static Raw load(const uint8_t* blk, int h) {
        Raw r;
        r.q0 = ldg_nc((const uint2*) (blk) + 2 * h);
        r.q1 = ldg_nc((const uint2*) (blk) + 2 * h + 1);
        r.qh = ldg_nc((const uint2*) (blk + 32) + h);
        r.sc = ldg_nc((const uint2*) (blk + 48));
        return r;
    }
    __device__ __forceinline__ static Ctx prep(const Raw& r, int h, int u) {
        Ctx c;
        c.qs[0] = r.q0.x; c.qs[1] = r.q0.y; c.qs[2] = r.q1.x; c.qs[3] = r.q1.y;
        c.qh[0] = r.qh.x >> (4 * u);
        c.qh[1] = r.qh.y >> (4 * u);
        c.sc32 = h ? r.sc.y : r.sc.x;
        const uint32_t d16 = ((r.sc.x >> 12) & 0xf) | ((r.sc.x >> 24) & 0xf0) | ((r.sc.y >> 4) & 0xf00) | ((r.sc.y >> 16) & 0xf000);
        c.d8 = h2f(d16) * 0.125f;
        return c;
    }
    template <int J>
    __device__ __forceinline__ static void entry(const Ctx& c, int u, const uint2* tab, uint2& code, int& isc) {
        const uint32_t qb = prmt(c.qs[J >> 1], 0, 0x4440u | (uint32_t) (2 * (J & 1) + u));
        const uint32_t nib = (J < 4 ? c.qh[0] : c.qh[1]) >> (8 * (J & 3));
        const uint32_t idx = qb | ((nib & 0xf) << 8);
        code = tab[idx];
        constexpr int SH = 16 * (J >> 2) + 3 * (J & 3);
        isc = (int) (((SH >= 1 ? (c.sc32 >> (SH - 1)) : (c.sc32 << 1)) & 0xe) | 1);
    }
};

template <class F> struct TabInit;
template <> struct TabInit<FmtIQ1M> {
    __device__ static void fill(uint8_t* smem, int tid) {
        for (int i = tid; i < TAB_BYTES / 16; i += NTHR) ((uint4*) smem)[i] = ((const uint4*) g_xa_iq1m)[i];
    }
};


// ---------------------------------------------------------------- IQ2_XXS / IQ2_XS
// Rows are only 2-byte aligned: the 32-byte segment [B + 2 + 32h, +32) of a block is read as 8 aligned words plus a 16-bit tail and
// re-assembled with funnel shifts (shift 0 or 16 from the block address). Sign patterns come from a 128-entry byte-mask table (0xFF = negative);
// code = (grid ^ m) + (m & 0x01010101) negates the bytes (grid bytes are 8, 25, 43: never 0, so no carry between bytes).
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return (uint32_t) __ldg((const unsigned short*) p); }

// Sign patterns: 16-entry table of u32 (nibble -> 0x01 in byte j when bit j is set). 16 distinct words sit in 16 different banks, so the
// lookups never conflict. The 8 sign bits of an entry are the 7 stored bits plus their parity (ggml ksigns).
__device__ __forceinline__ void fill_masks(uint2* dst, int tid) {
    if (tid < 16) {
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j) v |= ((tid >> j) & 1u) << (8 * j);
        ((uint32_t*) dst)[tid] = v;
    }
}

__device__ __forceinline__ uint2 neg_code(uint2 grid, uint32_t sg7, const uint32_t* tm) {
    const uint32_t n0 = sg7 & 15u, n1 = (sg7 >> 4) | ((__popc(sg7) & 1u) << 3);
    const uint32_t m0 = tm[n0], m1 = tm[n1];
    return make_uint2((grid.x ^ (m0 * 255u)) + m0, (grid.y ^ (m1 * 255u)) + m1);
}

struct FmtIQ2XXS {
    static constexpr int BYTES = 66;
    static constexpr int TABB = 256 * 8 + 64;
    static constexpr int MASKOFF = 256;
    static constexpr int PD = 2;
    struct Raw { uint32_t w[8], tail, d16, sh; };
    struct Ctx { uint32_t v[8]; float d8; };
    __device__ __forceinline__ static Raw load(const uint8_t* blk, int h) {
        Raw r;
        const uintptr_t q = (uintptr_t) (blk + 2 + 32 * h);
        const uint32_t* p = (const uint32_t*) (q & ~(uintptr_t) 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.w[i] = __ldg(p + i);
        r.tail = ld16(blk + 2 + 32 * h + 30);
        r.d16 = ld16(blk);
        r.sh = (uint32_t) (q & 2) * 8;
        return r;
    }
    __device__ __forceinline__ static Ctx prep(const Raw& r, int h, int u) {
        (void) h; (void) u;
        Ctx c;
#pragma unroll
        for (int i = 0; i < 8; ++i) c.v[i] = __funnelshift_r(r.w[i], i < 7 ? r.w[i + 1] : r.tail, r.sh);
        c.d8 = h2f(r.d16) * 0.125f;
        return c;
    }
    template <int J>
    __device__ __forceinline__ static void entry(const Ctx& c, int u, const uint2* tab, uint2& code, int& isc) {
        constexpr int G = J >> 1;
        const uint32_t a1 = c.v[2 * G + 1];
        const uint32_t idx = prmt(c.v[2 * G], 0, 0x4440u | (uint32_t) (2 * (J & 1) + u));
        const uint32_t sg = (a1 >> (14 * (J & 1) + 7 * u)) & 127u;
#if XA_EXP == 4
        { uint2 gg = tab[idx]; code = make_uint2(gg.x ^ sg, gg.y); }
#elif XA_EXP == 5
        code = neg_code(make_uint2(idx * 0x01010101u, idx * 0x03030303u), sg, (const uint32_t*) (tab + MASKOFF));
#elif XA_EXP == 1
        code = make_uint2(idx * 0x01010101u, sg * 0x01010101u); (void) tab;
#else
        code = neg_code(tab[idx], sg, (const uint32_t*) (tab + MASKOFF));
#endif
        isc = (int) (((a1 >> 27) & 0x1eu) | 1u);
    }
};

struct FmtIQ2XS {
    static constexpr int BYTES = 74;
    static constexpr int TABB = 512 * 8 + 64;
    static constexpr int MASKOFF = 512;
    static constexpr int PD = 2;
    struct Raw { uint32_t w[8], tail, d16, sh, s0, s1; };
    struct Ctx { uint32_t v[8]; uint32_t sc; float d8; };
    __device__ __forceinline__ static Raw load(const uint8_t* blk, int h) {
        Raw r;
        const uintptr_t q = (uintptr_t) (blk + 2 + 32 * h);
        const uint32_t* p = (const uint32_t*) (q & ~(uintptr_t) 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.w[i] = __ldg(p + i);
        r.tail = ld16(blk + 2 + 32 * h + 30);
        r.d16 = ld16(blk);
        r.sh = (uint32_t) (q & 2) * 8;
        // 4 scale bytes of this half: [B + 66 + 4h, +4), same alignment class as q (66 + 4h = 2 + 32h + 64 - 28h ... both == 2 mod 4 relative to B)
        const uintptr_t sq = (uintptr_t) (blk + 66 + 4 * h);
        r.s0 = ld16((const uint8_t*) sq);
        r.s1 = ld16((const uint8_t*) sq + 2);
        return r;
    }
    __device__ __forceinline__ static Ctx prep(const Raw& r, int h, int u) {
        (void) h; (void) u;
        Ctx c;
#pragma unroll
        for (int i = 0; i < 8; ++i) c.v[i] = __funnelshift_r(r.w[i], i < 7 ? r.w[i + 1] : r.tail, r.sh);
        c.sc = r.s0 | (r.s1 << 16);
        c.d8 = h2f(r.d16) * 0.125f;
        return c;
    }
    template <int J>
    __device__ __forceinline__ static void entry(const Ctx& c, int u, const uint2* tab, uint2& code, int& isc) {
        const uint32_t e = prmt(c.v[J], 0, 0x4410u + 0x22u * (uint32_t) u);
        code = neg_code(tab[e & 511u], e >> 9, (const uint32_t*) (tab + MASKOFF));
        constexpr int SH = 4 * J;
        isc = (int) (((SH >= 1 ? (c.sc >> (SH - 1)) : (c.sc << 1)) & 0x1eu) | 1u);
    }
};

template <> struct TabInit<FmtIQ2XXS> {
    __device__ static void fill(uint8_t* smem, int tid) {
        uint2* t = (uint2*) smem;
        for (int i = tid; i < 256; i += NTHR) { const unsigned long long v = dsq_iq2xxs_grid[i]; t[i] = make_uint2((uint32_t) v, (uint32_t) (v >> 32)); }
        fill_masks(t + FmtIQ2XXS::MASKOFF, tid);
    }
};
template <> struct TabInit<FmtIQ2XS> {
    __device__ static void fill(uint8_t* smem, int tid) {
        uint2* t = (uint2*) smem;
        for (int i = tid; i < 512; i += NTHR) { const unsigned long long v = dsq_iq2xs_grid[i]; t[i] = make_uint2((uint32_t) v, (uint32_t) (v >> 32)); }
        fill_masks(t + FmtIQ2XS::MASKOFF, tid);
    }
};

// ---------------------------------------------------------------- x -> digit planes
// planes layout per row, per 256-block b (1024 bytes): [j][h][u][p] x 8 bytes, entry E = 16h + 2j + u, p = digit plane.
__device__ __forceinline__ void xprep_row(const float* __restrict__ x, int K, uint8_t* planes, float* xs, int warp, int lane) {
    const int nb = K >> 8;
    for (int b = warp; b < nb; b += NWARP) {
        const float4* xp = (const float4*) (x + (size_t) b * 256 + lane * 8);
        const float4 a = __ldg(xp), c = __ldg(xp + 1);
        float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        int e = ((__float_as_int(m) >> 23) & 0xff) - 126;  // m < 2^e
        e = max(e, -96);
        const float sf = __int_as_float((127 + 30 - e) << 23);
        uint32_t w[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = __float2int_rn(v[i] * sf);
            int d0 = (int) (signed char) q;
            int q1 = (q - d0) >> 8;
            int d1 = (int) (signed char) q1;
            int q2 = (q1 - d1) >> 8;
            int d2 = (int) (signed char) q2;
            int d3 = (q2 - d2) >> 8;
            const int sh = 8 * (i & 3);
            w[0][i >> 2] |= ((uint32_t) d0 & 0xff) << sh;
            w[1][i >> 2] |= ((uint32_t) d1 & 0xff) << sh;
            w[2][i >> 2] |= ((uint32_t) d2 & 0xff) << sh;
            w[3][i >> 2] |= ((uint32_t) d3 & 0xff) << sh;
        }
        const int hh = lane >> 4, j = (lane >> 1) & 7, u = lane & 1;
        uint8_t* dst = planes + b * 1024 + j * 128 + hh * 64 + u * 32;
#pragma unroll
        for (int p = 0; p < 4; ++p) *(uint2*) (dst + p * 8) = make_uint2(w[p][0], w[p][1]);
        if (lane == 0) xs[b] = __int_as_float((127 + e - 30) << 23);
    }
}

// ---------------------------------------------------------------- tile: 16 weight rows (A rows g, B rows g+8 of the mma) x NT input rows
// pa, pb: this lane's row pointers (row g and row g+8 of the tile). Returns, in every lane, the full dot products y[nt][0] (row A), y[nt][1] (row B).
template <class F, int NT, int PD>
__device__ __forceinline__ void tile_dot(const uint8_t* pa, const uint8_t* pb, int nb, const uint8_t* xpl, int pstride, const float* xsp, int xstride,
                                         const uint2* tab, float (&y)[NT][2], int lane) {
    const int g = lane >> 2, t = lane & 3, h = t >> 1, u = t & 1, p = g & 3;
    const bool bact = (g >> 2) == h;
    const uint8_t* xb = xpl + h * 64 + u * 32 + p * 8;
    typename F::Raw ra[PD], rb[PD];
#pragma unroll
    for (int i = 0; i < PD; ++i)
        if (i < nb) { ra[i] = F::load(pa + (size_t) i * F::BYTES, h); rb[i] = F::load(pb + (size_t) i * F::BYTES, h); }
#pragma unroll
    for (int n = 0; n < NT; ++n) y[n][0] = y[n][1] = 0.f;
    const float pu = u ? 65536.f : 1.f;
    for (int b0 = 0; b0 < nb; b0 += PD) {
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int b = b0 + i;
            if (b < nb) {
                const typename F::Ctx ca = F::prep(ra[i], h, u), cb = F::prep(rb[i], h, u);
                if (XA_EXP != 2 && b + PD < nb) {
                    ra[i] = F::load(pa + (size_t) (b + PD) * F::BYTES, h);
                    rb[i] = F::load(pb + (size_t) (b + PD) * F::BYTES, h);
                }
                int acc[NT][4];
#pragma unroll
                for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;
                const uint8_t* xbb = xb + b * 1024;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint2 ea, eb;
                    int sa, sb;
                    switch (j) {  // template index must be a constant: the loop is unrolled, the switch folds away
#define XA_CASE(J) case J: F::template entry<J>(ca, u, tab, ea, sa); F::template entry<J>(cb, u, tab, eb, sb); break;
                        XA_CASE(0) XA_CASE(1) XA_CASE(2) XA_CASE(3) XA_CASE(4) XA_CASE(5) XA_CASE(6) XA_CASE(7)
#undef XA_CASE
                    }
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        uint32_t b0r = 0, b1r = 0;
                        if (bact) {
                            const uint2 bv = *(const uint2*) (xbb + n * pstride + j * 128);
                            b0r = bv.x; b1r = bv.y;
                        }
                        int c0, c1, c2, c3;
#if XA_EXP == 3
                        c0 = ea.x ^ b0r; c1 = ea.y ^ b1r; c2 = eb.x; c3 = eb.y;
#else
                        mma_s8(c0, c1, c2, c3, ea.x, eb.x, ea.y, eb.y, b0r, b1r);
#endif
                        acc[n][0] += sa * c0; acc[n][1] += sa * c1; acc[n][2] += sb * c2; acc[n][3] += sb * c3;
                    }
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float xsb = xsp[n * xstride + b];
                    const float fa = fmaf((float) acc[n][1], 256.f * pu, (float) acc[n][0] * pu);
                    const float fb = fmaf((float) acc[n][3], 256.f * pu, (float) acc[n][2] * pu);
                    y[n][0] = fmaf(fa, ca.d8 * xsb, y[n][0]);
                    y[n][1] = fmaf(fb, cb.d8 * xsb, y[n][1]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            y[n][r] += __shfl_xor_sync(0xffffffffu, y[n][r], 1);
            y[n][r] += __shfl_xor_sync(0xffffffffu, y[n][r], 2);
        }
}

// Asks the L2 cache to load [p, p + n) (rounded inwards to 16 bytes); one thread issues it. No effect on results.
__device__ __forceinline__ void prefetch_l2(const void* p, size_t n) {
    const uintptr_t a = ((uintptr_t) p + 15) & ~(uintptr_t) 15;
    const uintptr_t e = ((uintptr_t) p + n) & ~(uintptr_t) 15;
    if (e > a) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((uint32_t) (e - a)) : "memory");
}

#ifndef XA_KS
#define XA_KS 1
#endif

// Processes tiles [s, se) of one segment (one set of input rows in shared memory). A tile is split over KS warps along K; the partial sums are added
// through shared memory (red). ptrs(tl, lane, pa, pb): row pointers of the tile; epi(tl, lane, y): stores the finished tile.
template <class F, int NT, int PD, class PtrFn, class EpiFn>
__device__ __forceinline__ void run_tiles(long long s, long long se, int nb, const uint8_t* planes, int pstride, const float* xs, int xstride, const uint2* tab, float* red, int warp,
                                          int lane, PtrFn ptrs, EpiFn epi) {
    constexpr int KS = XA_KS;
    constexpr int RW = (NWARP / KS) * KS;
    const int nunits = (int) (se - s) * KS;
    const int nbp = (nb + KS - 1) / KS;
    for (int ub = 0; ub < nunits; ub += RW) {
        const int u = ub + warp;
        const bool act = warp < RW && u < nunits;
        const int ti = u / KS, part = u - ti * KS;
        float y[NT][2];
#pragma unroll
        for (int n = 0; n < NT; ++n) y[n][0] = y[n][1] = 0.f;
        if (act) {
            const uint8_t *pa, *pb;
            ptrs(s + ti, lane, pa, pb);
            const int b0 = part * nbp, b1 = min(nb, b0 + nbp);
            tile_dot<F, NT, PD>(pa + (size_t) b0 * F::BYTES, pb + (size_t) b0 * F::BYTES, max(b1 - b0, 0), planes + b0 * 1024, pstride, xs + b0, xstride, tab, y, lane);
            if (KS > 1 && (lane & 3) == 0) {
#pragma unroll
                for (int n = 0; n < NT; ++n) { red[((warp * 8 + (lane >> 2)) * NT + n) * 2] = y[n][0]; red[((warp * 8 + (lane >> 2)) * NT + n) * 2 + 1] = y[n][1]; }
            }
        }
        if (KS > 1) __syncthreads();
        if (act && part == 0) {
            if (KS > 1) {
#pragma unroll
                for (int q = 1; q < KS; ++q)
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        y[n][0] += red[(((warp + q) * 8 + (lane >> 2)) * NT + n) * 2];
                        y[n][1] += red[(((warp + q) * 8 + (lane >> 2)) * NT + n) * 2 + 1];
                    }
            }
            epi(s + ti, lane, y);
        }
        if (KS > 1) __syncthreads();
    }
}

struct GuArgs {
    const uint8_t* gate[XA_MAXJ];
    const uint8_t* up[XA_MAXJ];
    float* h[XA_MAXJ];
    int xr[XA_MAXJ];
    const uint8_t* pf[XA_MAXJ];
    uint64_t pfb[XA_MAXJ];
};
struct DownArgs {
    const uint8_t* w[XA_MAXJ];
    float* y[XA_MAXJ];
    int hr[XA_MAXJ];
};

template <class F, int NT, int PD>
__global__ void __launch_bounds__(NTHR, 1) k_gu(GuArgs A, int njobs, int rows, int K, const float* __restrict__ x, int mode) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * F::BYTES;
    const int pstride = K * 4;
    const int xstride = 32;  // floats between xs of consecutive rows (>= nb)
    const uint2* tab = (const uint2*) smem;
    float* xs = (float*) (smem + F::TABB);
    uint8_t* planes = smem + F::TABB + NT * xstride * 4;
    float* red = (float*) (planes + (size_t) NT * pstride);
    const int tpj = (rows + 7) >> 3;
    const long long N = (long long) njobs * tpj;
    long long s = (long long) blockIdx.x * N / gridDim.x;
    const long long e = (long long) (blockIdx.x + 1) * N / gridDim.x;
    if (!(mode & 16) && lane == 0) {  // L2 prefetch: this CTA's tiles first, then its share of the hint regions (the experts' down matrices)
        for (long long tl = s + warp; tl < e; tl += NWARP) {
            const int jb = (int) (tl / tpj), rt = (int) (tl - (long long) jb * tpj);
            const size_t o = (size_t) rt * 8 * rb;
            const size_t n = (size_t) min(8, rows - rt * 8) * rb;
            prefetch_l2(A.gate[jb] + o, n);
            prefetch_l2(A.up[jb] + o, n);
        }
        for (int j = warp; j < njobs; j += NWARP)
            if (A.pf[j]) {
                const uint64_t per = (A.pfb[j] / gridDim.x + 15) & ~(uint64_t) 15;
                const uint64_t o = per * blockIdx.x;
                if (o < A.pfb[j]) prefetch_l2(A.pf[j] + o, min(per, A.pfb[j] - o));
            }
    }
    if (!(mode & 4)) TabInit<F>::fill(smem, tid);
    while (s < e) {
        const int job = (int) (s / tpj);
        int j1 = job + 1;
        while (j1 < njobs && A.xr[j1] == A.xr[job] && (long long) j1 * tpj < e) ++j1;
        const long long se = min((long long) j1 * tpj, e);
        __syncthreads();
        if (!(mode & 8)) { _Pragma("unroll") for (int n = 0; n < NT; ++n) xprep_row(x + (size_t) (A.xr[job] + n) * K, K, planes + n * pstride, xs + n * xstride, warp, lane); }
        __syncthreads();
        run_tiles<F, NT, PD>(
            s, se, nb, planes, pstride, xs, xstride, tab, red, warp, lane,
            [&](long long tl, int ln, const uint8_t*& pa, const uint8_t*& pb) {
                const int jb = (int) (tl / tpj), rt = (int) (tl - (long long) jb * tpj);
                const int rowc = min(rt * 8 + (ln >> 2), rows - 1);
                pa = A.gate[jb] + rowc * rb;
                pb = A.up[jb] + rowc * rb;
            },
            [&](long long tl, int ln, float (&y)[NT][2]) {
                const int jb = (int) (tl / tpj), rt = (int) (tl - (long long) jb * tpj);
                const int row = rt * 8 + (ln >> 2);
                if ((ln & 3) == 0 && row < rows) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const float gv = y[n][0], uv = y[n][1];
                        A.h[jb][(size_t) n * rows + row] = gv / (1.f + __expf(-gv)) * uv;
                    }
                }
            });
        s = se;
    }
}

template <class F, int NT, int PD>
__global__ void __launch_bounds__(NTHR, 1) k_down(DownArgs A, int njobs, int rows, int K, const float* __restrict__ hin) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * F::BYTES;
    const int pstride = K * 4;
    const int xstride = 32;
    const uint2* tab = (const uint2*) smem;
    float* xs = (float*) (smem + F::TABB);
    uint8_t* planes = smem + F::TABB + NT * xstride * 4;
    float* red = (float*) (planes + (size_t) NT * pstride);
    TabInit<F>::fill(smem, tid);
    const int tpj = (rows + 15) >> 4;
    const long long N = (long long) njobs * tpj;
    long long s = (long long) blockIdx.x * N / gridDim.x;
    const long long e = (long long) (blockIdx.x + 1) * N / gridDim.x;
    while (s < e) {
        const int job = (int) (s / tpj);
        const long long se = min((long long) (job + 1) * tpj, e);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NT; ++n) xprep_row(hin + (size_t) (A.hr[job] + n) * K, K, planes + n * pstride, xs + n * xstride, warp, lane);
        __syncthreads();
        run_tiles<F, NT, PD>(
            s, se, nb, planes, pstride, xs, xstride, tab, red, warp, lane,
            [&](long long tl, int ln, const uint8_t*& pa, const uint8_t*& pb) {
                const int rt = (int) (tl - (long long) job * tpj);
                const int ra = rt * 16 + (ln >> 2);
                pa = A.w[job] + min(ra, rows - 1) * rb;
                pb = A.w[job] + min(ra + 8, rows - 1) * rb;
            },
            [&](long long tl, int ln, float (&y)[NT][2]) {
                const int rt = (int) (tl - (long long) job * tpj);
                const int ra = rt * 16 + (ln >> 2), rbb = ra + 8;
                if ((ln & 3) == 0) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (ra < rows) A.y[job][(size_t) n * rows + ra] = y[n][0];
                        if (rbb < rows) A.y[job][(size_t) n * rows + rbb] = y[n][1];
                    }
                }
            });
        s = se;
    }
}

int g_mode = getenv("DSRS_XA_MODE") ? atoi(getenv("DSRS_XA_MODE")) : 0;
int g_sms = 0;
int sm_count() {
    if (!g_sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return g_sms;
}

// The dynamic-smem limit is a per-function global. Setting it per launch races across host threads
// (thread A sets 40 KB, thread B sets 20 KB, A launches with 40 KB -> "invalid argument" / "too many resources").
// Only ever raise it, under a lock, so a launch with smem <= the stored value is always valid.
template <class K>
cudaError_t xa_raise_smem(K kern, size_t smem) {
    static std::mutex mu;
    static std::map<const void*, int> cur_by_fn;
    int& cur = cur_by_fn[(const void*) kern];
    std::lock_guard<std::mutex> lk(mu);
    if ((int) smem <= cur) return cudaSuccess;
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (e == cudaSuccess) cur = (int) smem;
    return e;
}

template <class F, int NT, int PD>
cudaError_t launch_gu(const XaGuJob* jobs, int njobs, int rows, int k, const float* x, cudaStream_t s) {
    GuArgs a;
    for (int i = 0; i < njobs; ++i) { a.gate[i] = (const uint8_t*) jobs[i].gate; a.up[i] = (const uint8_t*) jobs[i].up; a.h[i] = jobs[i].h; a.xr[i] = jobs[i].xr; a.pf[i] = (const uint8_t*) jobs[i].pf; a.pfb[i] = jobs[i].pf_bytes; }
    const size_t smem = F::TABB + NT * 32 * 4 + (size_t) NT * k * 4 + (size_t) NWARP * 8 * NT * 2 * 4;
    cudaError_t e = xa_raise_smem(k_gu<F, NT, PD>, smem);
    if (e != cudaSuccess) return e;
    k_gu<F, NT, PD><<<sm_count(), NTHR, smem, s>>>(a, njobs, rows, k, x, g_mode);
    return cudaGetLastError();
}

template <class F, int NT, int PD>
cudaError_t launch_down(const XaDownJob* jobs, int njobs, int rows, int k, const float* hin, cudaStream_t s) {
    DownArgs a;
    for (int i = 0; i < njobs; ++i) { a.w[i] = (const uint8_t*) jobs[i].w; a.y[i] = jobs[i].y; a.hr[i] = jobs[i].hr; }
    const size_t smem = F::TABB + NT * 32 * 4 + (size_t) NT * k * 4 + (size_t) NWARP * 8 * NT * 2 * 4;
    cudaError_t e = xa_raise_smem(k_down<F, NT, PD>, smem);
    if (e != cudaSuccess) return e;
    k_down<F, NT, PD><<<sm_count(), NTHR, smem, s>>>(a, njobs, rows, k, hin);
    return cudaGetLastError();
}

std::atomic<bool> g_inited(false);
}  // namespace

extern "C" int32_t xa_init(void) {
    if (g_inited) return 0;
    k_init_iq1m<<<16, 256>>>();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    g_inited = true;
    return 0;
}
template <class F>
static cudaError_t dispatch_gu(int nt, const XaGuJob* jobs, int njobs, int rows, int k, const float* x, cudaStream_t s) {
    if (nt == 1) return launch_gu<F, 1, F::PD>(jobs, njobs, rows, k, x, s);
    if (nt == 2) return launch_gu<F, 2, F::PD>(jobs, njobs, rows, k, x, s);
    return cudaErrorInvalidValue;
}
template <class F>
static cudaError_t dispatch_down(int nt, const XaDownJob* jobs, int njobs, int rows, int k, const float* x, cudaStream_t s) {
    if (nt == 1) return launch_down<F, 1, F::PD>(jobs, njobs, rows, k, x, s);
    if (nt == 2) return launch_down<F, 2, F::PD>(jobs, njobs, rows, k, x, s);
    return cudaErrorInvalidValue;
}

static int w_align(int fmt) { return fmt == DSC_IQ1_M ? 8 : 2; }
static bool fmt_ok(int fmt) { return fmt == DSC_IQ1_M || fmt == DSC_IQ2_XXS || fmt == DSC_IQ2_XS; }

extern "C" int32_t xa_gu(int32_t fmt, const XaGuJob* jobs, int32_t njobs, int32_t nt, int32_t rows, int32_t k, const float* x, int32_t nx, void* stream) {
    if (!fmt_ok(fmt) || (nt != 1 && nt != 2)) return dsc_fail_(cudaErrorInvalidValue, "xa_gu: format or nt");
    if (njobs < 1 || njobs > XA_MAXJ || (k & 255) || k < 256 || rows < 1) return dsc_fail_(cudaErrorInvalidValue, "xa_gu: shape");
    if (((uintptr_t) x & 15) || !x) return dsc_fail_(cudaErrorInvalidValue, "xa_gu: x must be 16-byte aligned");
    for (int i = 0; i < njobs; ++i) {
        const XaGuJob& j = jobs[i];
        if (!j.gate || !j.up || !j.h || ((uintptr_t) j.gate & (w_align(fmt) - 1)) || ((uintptr_t) j.up & (w_align(fmt) - 1)) || ((uintptr_t) j.h & 3) || j.xr < 0 || j.xr + nt > nx)
            return dsc_fail_(cudaErrorInvalidValue, "xa_gu: null or misaligned pointer (weights 2 bytes IQ2_*, 8 bytes IQ1_M), or x rows out of range");
    }
    if (xa_init()) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e = cudaErrorInvalidValue;
    if (fmt == DSC_IQ1_M) e = dispatch_gu<FmtIQ1M>(nt, jobs, njobs, rows, k, x, s);
    else if (fmt == DSC_IQ2_XXS) e = dispatch_gu<FmtIQ2XXS>(nt, jobs, njobs, rows, k, x, s);
    else if (fmt == DSC_IQ2_XS) e = dispatch_gu<FmtIQ2XS>(nt, jobs, njobs, rows, k, x, s);
    if (e != cudaSuccess) return dsc_fail_(e, "xa_gu");
    return 0;
}

extern "C" int32_t xa_down(int32_t fmt, const XaDownJob* jobs, int32_t njobs, int32_t nt, int32_t rows, int32_t k, const float* hin, int32_t nh, void* stream) {
    if (!fmt_ok(fmt) || (nt != 1 && nt != 2)) return dsc_fail_(cudaErrorInvalidValue, "xa_down: format or nt");
    if (njobs < 1 || njobs > XA_MAXJ || (k & 255) || k < 256 || rows < 1) return dsc_fail_(cudaErrorInvalidValue, "xa_down: shape");
    if (((uintptr_t) hin & 15) || !hin) return dsc_fail_(cudaErrorInvalidValue, "xa_down: h must be 16-byte aligned");
    for (int i = 0; i < njobs; ++i) {
        const XaDownJob& j = jobs[i];
        if (!j.w || !j.y || ((uintptr_t) j.w & (w_align(fmt) - 1)) || ((uintptr_t) j.y & 3) || j.hr < 0 || j.hr + nt > nh)
            return dsc_fail_(cudaErrorInvalidValue, "xa_down: null or misaligned pointer, or h rows out of range");
    }
    if (xa_init()) return 1;
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e = cudaErrorInvalidValue;
    if (fmt == DSC_IQ1_M) e = dispatch_down<FmtIQ1M>(nt, jobs, njobs, rows, k, hin, s);
    else if (fmt == DSC_IQ2_XXS) e = dispatch_down<FmtIQ2XXS>(nt, jobs, njobs, rows, k, hin, s);
    else if (fmt == DSC_IQ2_XS) e = dispatch_down<FmtIQ2XS>(nt, jobs, njobs, rows, k, hin, s);
    if (e != cudaSuccess) return dsc_fail_(e, "xa_down");
    return 0;
}
// Graph timing: `body(stream)` is captured `per_graph` times into one graph, the graph is launched `reps` times; returns ms per body.
template <class Fn>
static int32_t time_graph(Fn body, int per_graph, int reps, double* out_ms) {
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t g;
    cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    int32_t rc = 0;
    for (int i = 0; i < per_graph && rc == 0; ++i) rc = body(s);
    cudaError_t ce = cudaStreamEndCapture(s, &g);
    if (rc) return rc;
    CK(ce);
    CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphDestroy(g));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ex, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ex, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    *out_ms = ms / ((double) reps * per_graph);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ex);
    cudaStreamDestroy(s);
    return 0;
}

// kind 0: xa gate+up+SwiGLU (pool = pairs of matrices, jpl experts per launch); 1: xa down (pool = matrices, jpl per launch);
// 2: K1 fused GEMV for the same bytes as kind 0 (2*jpl matrices per launch, same T); 3: K1 GEMV for the bytes of kind 1.
extern "C" int32_t xa_bench_pool(int32_t kind, int32_t fmt, const void* pool, int32_t n_mats, uint64_t mat_bytes, int32_t rows, int32_t k, int32_t nt,
                                 int32_t jpl, int32_t per_graph, int32_t reps, const float* x, float* out, double* out_ms) {
    if (xa_init()) return 1;
    long long next = 0;
    auto body = [&](cudaStream_t s) -> int32_t {
        const unsigned char* base = (const unsigned char*) pool;
        if (kind == 0) {
            XaGuJob jobs[XA_MAXJ];
            for (int j = 0; j < jpl; ++j) {
                const unsigned char* g = base + (uint64_t) (next++ % n_mats) * mat_bytes;
                const unsigned char* u = base + (uint64_t) (next++ % n_mats) * mat_bytes;
                jobs[j] = {g, u, 0, 0, out + (size_t) j * nt * rows, nullptr, 0};
            }
            return xa_gu(fmt, jobs, jpl, nt, rows, k, x, nt, s);
        } else if (kind == 1) {
            XaDownJob jobs[XA_MAXJ];
            for (int j = 0; j < jpl; ++j) jobs[j] = {base + (uint64_t) (next++ % n_mats) * mat_bytes, j * nt, 0, out + (size_t) j * nt * rows};
            return xa_down(fmt, jobs, jpl, nt, rows, k, x, jpl * nt, s);
        } else {
            DscGemvJob jobs[DSC_MAX_JOBS];
            const int n = kind == 2 ? 2 * jpl : jpl;
            for (int j = 0; j < n; ++j) jobs[j] = {base + (uint64_t) (next++ % n_mats) * mat_bytes, x, out + (size_t) j * nt * rows};
            return dsc_gemv(fmt, -1, jobs, n, rows, k, nt, s);
        }
    };
    return time_graph(body, per_graph, reps, out_ms);
}

// ---------------------------------------------------------------- token-equivalent benchmark (same definition as dsc_bench_token, sustained)
namespace {
struct DevMemX {
    std::vector<void*> p;
    ~DevMemX() { for (void* q : p) cudaFree(q); }
    void* add(void* q) { p.push_back(q); return q; }
};

// One layer: gate+up+SwiGLU of the 6 experts, down, combine. shared: the t rows use the experts of Lr[0]; distinct: row r uses Lr[r].
static const bool pf_on = getenv("DSRS_XA_DOWNHINT") != nullptr;  // off by default: the down-matrix L2 hint measured slower (1.046 -> 1.07 ms)
static uint64_t dn_bytes(int fmt) { return (uint64_t) 5120 * 9 * (fmt == DSC_IQ1_M ? 56 : fmt == DSC_IQ2_XXS ? 66 : 74); }
int32_t layer_xa(const DscTokLayer* const* Lr, int t, bool distinct, const float* x, float* h, float* y, float* out, cudaStream_t s) {
    const int I = 2304, D = 5120;
    XaGuJob gj[XA_MAXJ];
    XaDownJob dj[XA_MAXJ];
    int ng = 0, nd = 0;
    if (!distinct) {
        const int step = t >= 2 ? 2 : 1;
        for (int r = 0; r < t; r += step)
            for (int e = 0; e < 6; ++e) {
                gj[ng++] = {Lr[0]->gate[e], Lr[0]->up[e], r, 0, h + (size_t) (e * t + r) * I, pf_on ? Lr[0]->down[e] : nullptr, dn_bytes(Lr[0]->fmt_down)};
                dj[nd++] = {Lr[0]->down[e], e * t + r, 0, y + (size_t) (e * t + r) * D};
            }
        const int nt = step;
        if (int32_t r = xa_gu(Lr[0]->fmt_gu, gj, ng, nt, I, D, x, t, s)) return r;
        if (int32_t r = xa_down(Lr[0]->fmt_down, dj, nd, nt, D, I, h, 6 * t, s)) return r;
    } else {
        for (int r = 0; r < t; ++r)
            for (int e = 0; e < 6; ++e) {
                gj[ng++] = {Lr[r]->gate[e], Lr[r]->up[e], r, 0, h + (size_t) (e * t + r) * I, pf_on ? Lr[r]->down[e] : nullptr, dn_bytes(Lr[r]->fmt_down)};
                dj[nd++] = {Lr[r]->down[e], e * t + r, 0, y + (size_t) (e * t + r) * D};
            }
        // all rows of a distinct window have the formats of the same layer index
        if (int32_t r = xa_gu(Lr[0]->fmt_gu, gj, ng, 1, I, D, x, t, s)) return r;
        if (int32_t r = xa_down(Lr[0]->fmt_down, dj, nd, 1, D, I, h, 6 * t, s)) return r;
    }
    return dsc_combine(y, out, 6, t * D, s);
}
}  // namespace

extern "C" int32_t xa_bench_token(const DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t iters, int32_t distinct, double* out_ms) {
    const int I = 2304, D = 5120;
    if (t < 1 || t > 5 || n_var < 1 || (distinct && n_var < t)) return dsc_fail_(cudaErrorInvalidValue, "xa_bench_token: args");
    if (xa_init()) return 1;
    DevMemX m;
    float *x, *h, *y, *o;
    CK(cudaMalloc(&x, (size_t) t * D * 4)); m.add(x);
    CK(cudaMalloc(&h, (size_t) 6 * t * I * 4)); m.add(h);
    CK(cudaMalloc(&y, (size_t) 6 * t * D * 4)); m.add(y);
    CK(cudaMalloc(&o, (size_t) t * D * 4)); m.add(o);
    {
        std::vector<float> hx((size_t) t * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float) ((i * 2654435761u) % 2001) / 1000.f - 1.f;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<cudaGraphExec_t> ex(n_var, nullptr);
    int32_t rc = 0;
    for (int v = 0; v < n_var && rc == 0; ++v) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < n_layers && rc == 0; ++l) {
            const DscTokLayer* Lr[8];
            for (int r = 0; r < (distinct ? t : 1); ++r) Lr[r] = &layers[(((distinct ? v + r : v)) % n_var) * n_layers + l];
            rc = layer_xa(Lr, t, distinct != 0, x, h, y, o, s);
        }
        cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (rc) break;
        CK(ce);
        CK(cudaGraphInstantiate(&ex[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    if (rc == 0) {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        for (int i = 0; i < 2 * n_var + 4; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
        CK(cudaStreamSynchronize(s));
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        *out_ms = ms / iters;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    for (auto e : ex) if (e) cudaGraphExecDestroy(e);
    cudaStreamDestroy(s);
    return rc;
}

// ---------------------------------------------------------------- probe: loads only, two access patterns (to see what the memory system gives)
namespace {
template <int V>
__global__ void __launch_bounds__(NTHR, 1) k_probe(const uint8_t* const* gate, const uint8_t* const* up, int njobs, int rows, int nb, uint32_t* out) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t rb = (size_t) nb * 56;
    const int tpj = rows / 8;
    const long long N = (long long) njobs * tpj;
    uint32_t acc = 0;
    for (long long tl = (long long) warp * gridDim.x + blockIdx.x; tl < N; tl += (long long) NWARP * gridDim.x) {
        const int jb = (int) (tl / tpj), rt = (int) (tl % tpj);
        if (V == 2 && lane == 0) {
            const uintptr_t a0 = ((uintptr_t) gate[jb] + (size_t) rt * 8 * rb + 15) & ~(uintptr_t) 15, a1 = ((uintptr_t) up[jb] + (size_t) rt * 8 * rb + 15) & ~(uintptr_t) 15;
            const uint32_t sz = (uint32_t) (8 * rb) & ~15u;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a0), "r"(sz) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a1), "r"(sz) : "memory");
        }
        if (V == 0 || V == 2) {
            const int g = lane >> 2, h = (lane >> 1) & 1;
            const uint8_t* pg = gate[jb] + (size_t) (rt * 8 + g) * rb;
            const uint8_t* pu = up[jb] + (size_t) (rt * 8 + g) * rb;
#pragma unroll 4
            for (int b = 0; b < nb; ++b) {
                const uint8_t* a = pg + b * 56; const uint8_t* c = pu + b * 56;
                uint2 x0 = __ldg((const uint2*) a + 2 * h), x1 = __ldg((const uint2*) a + 2 * h + 1), x2 = __ldg((const uint2*) (a + 32) + h), x3 = __ldg((const uint2*) (a + 48));
                uint2 y0 = __ldg((const uint2*) c + 2 * h), y1 = __ldg((const uint2*) c + 2 * h + 1), y2 = __ldg((const uint2*) (c + 32) + h), y3 = __ldg((const uint2*) (c + 48));
                acc ^= x0.x ^ x1.y ^ x2.x ^ x3.y ^ y0.x ^ y1.y ^ y2.x ^ y3.y;
            }
        } else {
            const uint4* pg = (const uint4*) (gate[jb] + (size_t) rt * 8 * rb);
            const uint4* pu = (const uint4*) (up[jb] + (size_t) rt * 8 * rb);
            const int n = (int) (8 * rb / 16);
#pragma unroll 4
            for (int i = lane; i < n; i += 32) { uint4 a = __ldg(pg + i), c = __ldg(pu + i); acc ^= a.x ^ a.w ^ c.y ^ c.z; }
        }
    }
    if (acc == 0x12345678u) out[tid] = acc;
}
}  // namespace

extern "C" int32_t xa_bench_probe(int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes, int32_t rows, int32_t k, int32_t jpl, int32_t per_graph, int32_t reps, double* out_ms) {
    long long next = 0;
    const unsigned char* base = (const unsigned char*) pool;
    const uint8_t** dptr;
    uint32_t* dout;
    CK(cudaMalloc(&dptr, 2 * XA_MAXJ * sizeof(void*) * 64));
    CK(cudaMalloc(&dout, NTHR * 4));
    int slot = 0;
    auto body = [&](cudaStream_t s) -> int32_t {
        const uint8_t* hg[XA_MAXJ]; const uint8_t* hu[XA_MAXJ];
        for (int j = 0; j < jpl; ++j) { hg[j] = base + (uint64_t) (next++ % n_mats) * mat_bytes; hu[j] = base + (uint64_t) (next++ % n_mats) * mat_bytes; }
        const uint8_t** dg = dptr + 2 * XA_MAXJ * slot; const uint8_t** du = dg + XA_MAXJ; ++slot;
        CK(cudaMemcpy(dg, hg, jpl * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, hu, jpl * sizeof(void*), cudaMemcpyHostToDevice));
        if (variant == 0) k_probe<0><<<sm_count(), NTHR, 0, s>>>(dg, du, jpl, rows, k >> 8, dout);
        else if (variant == 2) k_probe<2><<<sm_count(), NTHR, 0, s>>>(dg, du, jpl, rows, k >> 8, dout);
        else k_probe<1><<<sm_count(), NTHR, 0, s>>>(dg, du, jpl, rows, k >> 8, dout);
        return 0;
    };
    int32_t rc = time_graph(body, per_graph, reps, out_ms);
    cudaFree(dptr);
    cudaFree(dout);
    return rc;
}
