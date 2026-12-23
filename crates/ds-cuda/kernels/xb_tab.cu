// expert GEMV from the GGUF bytes in place, with partial-sum TABLES instead of weight-by-weight
// multiplication (codebook formats). For a fixed input x, a group of 8 columns contributes
//   IQ1_M:   dl * (sum_j grid[idx][j] * x[j] + delta * sum_j x[j]),   grid values in {-1, 0, +1}
// The 8-value ternary pattern is split into two halves of 4 values (81 patterns each); for every column group the
// CTA tabulates the 81 + 81 half sums (and S8 / 8) in shared memory once, and then every row of every matrix that
// reads the same x costs 1 map lookup + 2 table lookups + 2 adds per 8 weights.
// Layout of a table chunk: tab[t][entry][group] (group fastest, G groups, G a multiple of 32): lane l of a warp
// always works on group 32b + l, so the 32 lanes of a table read hit 32 different banks (no conflicts).
// Work split: CTA = (x group, column chunk, rank); every CTA writes a PARTIAL sum per row for its chunk:
//   part[((c * nw + j) * T + t) * rows + row], c < nch; the consumer (xb_swiglu / xb_combine or the host) adds the nch parts.
#include <atomic>
#include "dsc.h"
#include "xb.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {

__device__ uint32_t xb_iq1m_map[2048];  // half codes of iq1s_grid[i]: lo (values 0..3) | hi (values 4..7) << 16, code = sum (v_j + 1) 3^j
__device__ int xb_map_bad;              // set when a grid value is not in {-1, 0, 1} (IQ1_M) or {8, 25, 43} (IQ2)
// IQ2_XXS (256) / IQ2_XS (512) grids: byte p (pair p = values 2p, 2p+1) = 4 * (m(2p) + 3 m(2p+1)), m = 0, 1, 2 for 8, 25, 43
__device__ uint32_t xb_iq2xxs_map[256];
__device__ uint32_t xb_iq2xs_map[512];

__device__ __forceinline__ int mag_code(int v) {
    if (v == 8) return 0;
    if (v == 25) return 1;
    if (v == 43) return 2;
    xb_map_bad = 1;
    return 0;
}
__global__ void k_xb_init_iq2() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    for (int which = 0; which < 2; ++which) {
        if (which == 0 && i >= 256) continue;
        const unsigned long long g = which == 0 ? dsq_iq2xxs_grid[i] : dsq_iq2xs_grid[i];
        uint32_t m = 0;
        for (int p = 0; p < 4; ++p) {
            const int a = mag_code((int) ((g >> (16 * p)) & 255)), b = mag_code((int) ((g >> (16 * p + 8)) & 255));
            m |= (uint32_t) (4 * (a + 3 * b)) << (8 * p);
        }
        if (which == 0) xb_iq2xxs_map[i] = m;
        else xb_iq2xs_map[i] = m;
    }
}

__global__ void k_xb_init_iq1m() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    const unsigned long long g = dsq_iq1s_grid[i];
    uint32_t lo = 0, hi = 0, p = 1;
    for (int j = 0; j < 4; ++j) {
        const int a = (int) (signed char) (g >> (8 * j)), b = (int) (signed char) (g >> (8 * (j + 4)));
        if (a < -1 || a > 1 || b < -1 || b > 1) xb_map_bad = 1;
        lo += (uint32_t) (a + 1) * p;
        hi += (uint32_t) (b + 1) * p;
        p *= 3;
    }
    xb_iq1m_map[i] = lo | (hi << 16);
}

__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// (float) i for 0 <= i < 2^23 without I2F: 2^23 + i as float bits, minus 2^23.
__device__ __forceinline__ float small_i2f(uint32_t i) { return __int_as_float(0x4B000000 | i) - 8388608.f; }
__device__ __forceinline__ int sext_byte(uint32_t x, int k) {
    const uint32_t sel = (uint32_t) k | (((uint32_t) k | 8) * 0x1110);
    int r;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(x), "r"(sel));
    return r;
}

constexpr int E1 = 163;  // IQ1_M table entries per group: 81 lo, 81 hi, S8/8

struct GroupsArg {
    XbGroup g[XB_MAX_GROUPS];
};
// the same groups read from DEVICE memory (written by a kernel earlier in the stream / graph). The pair kernels are
// templates on the group source; with the default GroupsArg they are the code they were before.
struct GroupsDev {
    const XbGroup* g;
};

// IQ1_M, rows x K matrices (K = 5120 or 2304), T input rows per x group. NB blocks (256 values) per column chunk.
// MODE 0 = tables, MODE 1 = direct decode in the same skeleton (control: same loads, same work split, x from shared memory).
// RB rows per warp step; PF = 1: the loads of the next step are issued before the current step is computed.
// rmagic = ceil(2^32 / rows) (64-bit: rows = 1 gives 2^32): j = (r * rmagic) >> 32 is r / rows for every r < 2^32 / rows (host checks).
template <int T, int NB, int RB, int MODE, int THR, int PF>
__global__ void __launch_bounds__(THR, 1) k_xb_iq1m(GroupsArg ga, int rows, unsigned long long rmagic, int K, int nch, int nrank) {
    constexpr int G = NB * 32;
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    const int rank = blockIdx.x % nrank;
    const int c = (blockIdx.x / nrank) % nch;
    const int gi = blockIdx.x / (nrank * nch);
    const XbGroup& grp = ga.g[gi];
    const int k0 = c * NB * 256;
    float* tab = sm;                                                   // MODE 0: [T][E1][G]; MODE 1: x chunk [T][NB*256]
    uint32_t* map = (uint32_t*) (sm + (MODE == 0 ? T * E1 * G : T * NB * 256));

    const int warp = tid >> 5, lane = tid & 31;
    constexpr int NWARP = THR / 32;
    const int total = grp.nw * rows;
    const int per = (total + nrank - 1) / nrank;
    const int r_begin = rank * per, r_end = min(total, r_begin + per);
    const size_t rb = (size_t) (K >> 8) * 56;
    const size_t coff = (size_t) c * NB * 56;

    uint32_t qs[RB][NB], qh[RB][NB];
    uint2 sc[RB][NB];
    auto load = [&](int r0) {
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = min(r0 + rr, r_end - 1);
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
            const uint8_t* p = (const uint8_t*) grp.w[j] + row * rb + coff;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                qs[rr][b] = __ldg(p + 56 * b + lane);
                qh[rr][b] = __ldg(p + 56 * b + 32 + (lane >> 1));
                sc[rr][b] = __ldg((const uint2*) (p + 56 * b + 48));
            }
        }
    };
    int r0 = r_begin + warp * RB;
    if (r0 < r_end) load(r0);  // the first weights are in flight while the tables are built

    if (MODE == 0) {
        for (int i = tid; i < 2048; i += THR) {
            const uint32_t m = xb_iq1m_map[i];
            map[i] = ((m & 0xffff) * G * 4) | (((m >> 16) * G * 4) << 16);  // byte offsets: lo from the lo table, hi from the hi table
        }
        for (int it = tid; it < T * 2 * G * 9; it += THR) {
            const int jj = it % 9, q = it / 9;
            const int t = q / (2 * G), rem = q - t * 2 * G, half = rem / G, g = rem - half * G;
            const float* xp = grp.x + (size_t) t * K + k0 + 8 * g + 4 * half;
            const float4 xh = *(const float4*) xp;
            const float a2 = (jj % 3 == 0) ? -xh.z : (jj % 3 == 1) ? 0.f : xh.z;
            const float a3 = (jj / 3 == 0) ? -xh.w : (jj / 3 == 1) ? 0.f : xh.w;
            const float p23 = a2 + a3;
            float* tb = tab + ((size_t) t * E1 + 81 * half + 9 * jj) * G + g;
#pragma unroll
            for (int i1 = 0; i1 < 3; ++i1)
#pragma unroll
                for (int i0 = 0; i0 < 3; ++i0) {
                    const float p01 = (i0 == 0 ? -xh.x : i0 == 1 ? 0.f : xh.x) + (i1 == 0 ? -xh.y : i1 == 1 ? 0.f : xh.y);
                    tb[(i0 + 3 * i1) * G] = p01 + p23;
                }
            if (half == 0 && jj == 0) {
                const float4 xa = xh, xb = *(const float4*) (xp + 4);
                tab[((size_t) t * E1 + 162) * G + g] = (((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))) * 0.125f;
            }
        }
    } else {
        for (int i = tid; i < T * NB * 64; i += THR) {
            const int t = i / (NB * 64), q = i - t * NB * 64;
            ((float4*) tab)[i] = *(const float4*) (grp.x + (size_t) t * K + k0 + 4 * q);
        }
    }
    __syncthreads();

    const int lq = lane & 3, ib = lane >> 2;
    const int qsh = (lq & 1) ? 4 : 8;
    const uint32_t nmask = (lq & 1) ? 0x80 : 0x08;
    const int ssh = 16 * (ib >> 1) + 6 * (ib & 1) + 3 * (lq >> 1);
    float S[T][NB];
    if (MODE == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int b = 0; b < NB; ++b) S[t][b] = tab[((size_t) t * E1 + 162) * G + 32 * b + lane];
    }
    const char* tlane = (const char*) (tab + lane);
    for (; r0 < r_end; r0 += NWARP * RB) {
        uint32_t cqs[RB][NB], cqh[RB][NB];
        uint2 csc[RB][NB];
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int b = 0; b < NB; ++b) { cqs[rr][b] = qs[rr][b]; cqh[rr][b] = qh[rr][b]; csc[rr][b] = sc[rr][b]; }
        if (PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
        float acc[T][RB];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int rr = 0; rr < RB; ++rr) acc[t][rr] = 0.f;
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const uint32_t lo = csc[rr][b].x, hi = csc[rr][b].y;
                const uint32_t d16 = ((lo >> 12) & 0xf) | ((lo >> 24) & 0xf0) | ((hi >> 4) & 0xf00) | ((hi >> 16) & 0xf000);
                const float d = h2f(d16);
                const unsigned long long s64 = ((unsigned long long) hi << 32) | lo;
                const uint32_t s = (uint32_t) (s64 >> ssh) & 7;
                const float dl = d * small_i2f(2 * s + 1);
                const uint32_t idx = cqs[rr][b] | ((cqh[rr][b] << qsh) & 0x700);
                const bool neg = cqh[rr][b] & nmask;
                if (MODE == 0) {
                    const uint32_t m = map[idx];
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const char* tb = tlane + ((size_t) t * E1 * G + 32 * b) * 4;
                        float v = *(const float*) (tb + (m & 0xffff)) + *(const float*) (tb + 81 * G * 4 + (m >> 16));
                        v += neg ? -S[t][b] : S[t][b];
                        acc[t][rr] = fmaf(dl, v, acc[t][rr]);
                    }
                } else {
                    const unsigned long long gr = __ldg(dsq_iq1s_grid + idx);
                    const uint32_t glo = (uint32_t) gr, ghi = (uint32_t) (gr >> 32);
                    const int one = neg ? -1 : 1;
                    float w[8];
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) w[jj] = (float) (sext_byte(jj < 4 ? glo : ghi, jj & 3) * 8 + one);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float4* xp = (const float4*) (tab + t * NB * 256 + b * 256 + 8 * lane);
                        const float4 x0 = xp[0], x1 = xp[1];
                        float a = 0.f;
                        a = fmaf(w[0], x0.x, a); a = fmaf(w[1], x0.y, a); a = fmaf(w[2], x0.z, a); a = fmaf(w[3], x0.w, a);
                        a = fmaf(w[4], x1.x, a); a = fmaf(w[5], x1.y, a); a = fmaf(w[6], x1.z, a); a = fmaf(w[7], x1.w, a);
                        acc[t][rr] = fmaf(dl * 0.125f, a, acc[t][rr]);
                    }
                }
            }
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = r0 + rr;
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = warp_sum(acc[t][rr]);
                if (lane == 0 && r < r_end) grp.y[((size_t) (c * grp.nw + j) * T + t) * rows + row] = v;
            }
        }
        if (!PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
    }
}

// Stage 0 of the pair kernel: the T x KC input values of this chunk into shared memory xs (copied from x, or SwiGLU of the
// gate / up partials when grp.xpart is set).
template <int T, int KC, int THR>
__device__ __forceinline__ void stage_x(float* xs, const XbGroup& grp, int K, int k0, int tid) {
    if (grp.xpart == nullptr) {
        for (int i = tid; i < T * KC / 4; i += THR) {
            const int t = i / (KC / 4), q = i - t * (KC / 4);
            ((float4*) xs)[i] = *(const float4*) (grp.x + (size_t) t * K + k0 + 4 * q);
        }
    } else {
        for (int i = tid; i < T * KC; i += THR) {
            const int t = i / KC, q = i - t * KC;
            float gs = 0.f, us = 0.f;
            for (int c = 0; c < grp.xnch; ++c) {
                gs += grp.xpart[((size_t) (c * grp.xnw + grp.xj) * T + t) * K + k0 + q];
                us += grp.xpart[((size_t) (c * grp.xnw + grp.xj + 1) * T + t) * K + k0 + q];
            }
            xs[i] = gs / (1.f + __expf(-gs)) * us;  // the same expression as k_swiglu (gemv.cu)
        }
    }
}

// Builds the IQ1_M tables of one column chunk from xs: tab[t][E1][G]. SWAP: group g of the chunk is stored at position
// g ^ ((g >> 5) & 1) (odd blocks swap neighbours; used by the pair kernel to avoid bank conflicts).
template <int T, int G, int THR, bool SWAP>
__device__ __forceinline__ void build_iq1m(float* tab, const float* xs, int tid) {
    for (int it = tid; it < T * 2 * G * 9; it += THR) {
        const int jj = it % 9, q = it / 9;
        const int t = q / (2 * G), rem = q - t * 2 * G, half = rem / G, g = rem - half * G;
        const int pos = SWAP ? (g ^ ((g >> 5) & 1)) : g;
        const float* xp = xs + t * G * 8 + 8 * g + 4 * half;
        const float4 xh = *(const float4*) xp;
        const float a2 = (jj % 3 == 0) ? -xh.z : (jj % 3 == 1) ? 0.f : xh.z;
        const float a3 = (jj / 3 == 0) ? -xh.w : (jj / 3 == 1) ? 0.f : xh.w;
        const float p23 = a2 + a3;
        float* tb = tab + ((size_t) t * E1 + 81 * half + 9 * jj) * G + pos;
#pragma unroll
        for (int i1 = 0; i1 < 3; ++i1)
#pragma unroll
            for (int i0 = 0; i0 < 3; ++i0) {
                const float p01 = (i0 == 0 ? -xh.x : i0 == 1 ? 0.f : xh.x) + (i1 == 0 ? -xh.y : i1 == 1 ? 0.f : xh.y);
                tb[(i0 + 3 * i1) * G] = p01 + p23;
            }
        if (half == 0 && jj == 0) {
            const float4 xa = xh, xb = *(const float4*) (xp + 4);
            tab[((size_t) t * E1 + 162) * G + pos] = (((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))) * 0.125f;
        }
    }
}

// "Pair" mapping: a half-warp per block, lane i (0..15) of the half takes groups 2i and 2i+1 of its block (they share the qh byte,
// the super-scale and the 3-bit scale, so the scale work is done once per 16 weights). Lower half: block 2s, upper half: block 2s+1
// of step s. Bank conflicts: with the SWAP layout the 32 lanes always read 32 different banks (lower lanes even positions first,
// upper lanes odd positions first). NB odd: the upper half idles in the last step.
// PDL: launched with programmatic stream serialization; the weight loads and the map set-up run before griddepcontrol.wait
// (they do not depend on the previous kernel), the inputs are read after it; dependents may launch as soon as we start.
template <int T, int NB, int RB, int THR, int PF, int PDL, class Src = GroupsArg>
__global__ void __launch_bounds__(THR, 1) k_xb_iq1m_p(Src ga, int rows, unsigned long long rmagic, int K, int nch, int nrank) {
    constexpr int G = NB * 32;
    constexpr int NS = (NB + 1) / 2;  // steps
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    const int rank = blockIdx.x % nrank;
    const int c = (blockIdx.x / nrank) % nch;
    const int gi = blockIdx.x / (nrank * nch);
    const XbGroup& grp = ga.g[gi];
    const int k0 = c * NB * 256;
    float* tab = sm;
    uint32_t* map = (uint32_t*) (sm + T * E1 * G);
    float* xs = sm + T * E1 * G + 2048;
    if (PDL) asm volatile("griddepcontrol.launch_dependents;");
    const int warp = tid >> 5, lane = tid & 31, li = lane & 15, hv = lane >> 4;
    constexpr int NWARP = THR / 32;
    const int total = grp.nw * rows;
    const int per = (total + nrank - 1) / nrank;
    const int r_begin = rank * per, r_end = min(total, r_begin + per);
    const size_t rb = (size_t) (K >> 8) * 56;
    const size_t coff = (size_t) c * NB * 56 + (size_t) hv * 56;
    const bool idle_last = (NB & 1) && hv;  // upper half has no block in the last step

    uint32_t qs[RB][NS], qh[RB][NS];
    uint2 sc[RB][NS];
    auto load = [&](int r0) {
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = min(r0 + rr, r_end - 1);
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
            const uint8_t* p = (const uint8_t*) grp.w[j] + row * rb + coff;
#pragma unroll
            for (int st = 0; st < NS; ++st) {
                if (st == NS - 1 && idle_last) {
                    qs[rr][st] = 0; qh[rr][st] = 0; sc[rr][st] = make_uint2(0, 0);
                } else {
                    const uint8_t* pb = p + 112 * st;
                    qs[rr][st] = __ldg((const unsigned short*) (pb + 2 * li));
                    qh[rr][st] = __ldg(pb + 32 + li);
                    sc[rr][st] = __ldg((const uint2*) (pb + 48));
                }
            }
        }
    };
    int r0 = r_begin + warp * RB;
    if (r0 < r_end) load(r0);
    for (int i = tid; i < 2048; i += THR) {
        const uint32_t m = xb_iq1m_map[i];
        map[i] = ((m & 0xffff) * G * 4) | (((m >> 16) * G * 4) << 16);  // byte offsets: lo in the lo table, hi in the hi table
    }
    if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
    stage_x<T, NB * 256, THR>(xs, grp, K, k0, tid);
    __syncthreads();
    build_iq1m<T, G, THR, true>(tab, xs, tid);
    __syncthreads();

    const int ib = li >> 1;
    const int ssh = 16 * (ib >> 1) + 6 * (ib & 1) + 3 * (li & 1);
    // table positions of group 2i (first) and 2i+1 (second) of this half's block in step 0
    const int posA = 32 * hv + 2 * li + hv, posB = 32 * hv + 2 * li + 1 - hv;
    float SA[T][NS], SB[T][NS];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int st = 0; st < NS; ++st) {
            const bool live = !(st == NS - 1 && idle_last);
            SA[t][st] = live ? tab[((size_t) t * E1 + 162) * G + 64 * st + posA] : 0.f;
            SB[t][st] = live ? tab[((size_t) t * E1 + 162) * G + 64 * st + posB] : 0.f;
        }
    const char* tA = (const char*) (tab + posA);
    const char* tB = (const char*) (tab + posB);
    for (; r0 < r_end; r0 += NWARP * RB) {
        uint32_t cqs[RB][NS], cqh[RB][NS];
        uint2 csc[RB][NS];
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int st = 0; st < NS; ++st) { cqs[rr][st] = qs[rr][st]; cqh[rr][st] = qh[rr][st]; csc[rr][st] = sc[rr][st]; }
        if (PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
        float acc[T][RB];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int rr = 0; rr < RB; ++rr) acc[t][rr] = 0.f;
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int st = 0; st < NS; ++st) {
                const uint32_t lo = csc[rr][st].x, hi = csc[rr][st].y;
                const uint32_t d16 = ((lo >> 12) & 0xf) | ((lo >> 24) & 0xf0) | ((hi >> 4) & 0xf00) | ((hi >> 16) & 0xf000);
                const float d = h2f(d16);
                const unsigned long long s64 = ((unsigned long long) hi << 32) | lo;
                const uint32_t sv = (uint32_t) (s64 >> ssh) & 7;
                const float dl = d * small_i2f(2 * sv + 1);  // 0 for the idle half (all bytes 0: d = 0)
                const uint32_t q = cqs[rr][st], h = cqh[rr][st];
                const uint32_t idxA = (q & 0xff) | ((h << 8) & 0x700);
                const uint32_t idxB = (q >> 8) | ((h << 4) & 0x700);
                const uint32_t mA = map[idxA], mB = map[idxB];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int to = (t * E1 * G + 64 * st) * 4;
                    float vA = *(const float*) (tA + to + (mA & 0xffff)) + *(const float*) (tA + to + 81 * G * 4 + (mA >> 16));
                    float vB = *(const float*) (tB + to + (mB & 0xffff)) + *(const float*) (tB + to + 81 * G * 4 + (mB >> 16));
                    vA += (h & 0x08) ? -SA[t][st] : SA[t][st];
                    vB += (h & 0x80) ? -SB[t][st] : SB[t][st];
                    acc[t][rr] = fmaf(dl, vA + vB, acc[t][rr]);
                }
            }
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = r0 + rr;
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = warp_sum(acc[t][rr]);
                if (lane == 0 && r < r_end) grp.y[((size_t) (c * grp.nw + j) * T + t) * rows + row] = v;
            }
        }
        if (!PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
    }
}

// ---- IQ2_XXS / IQ2_XS: pair tables ----
// Value j of a group = db * mag(grid[idx] byte j) * (sign bit j ? -1 : 1), mag in {8, 25, 43}. For a pair of values (2p, 2p+1) the
// product sum is one of 9 magnitude pairs x 4 sign pairs = 36 numbers, tabulated per column group: tab[t][p][36][G] (entry
// e = 4 * (m0 + 3 m1) + s0 + 2 s1). A group = 4 lookups; the map turns the grid index into the 4 magnitude codes.
constexpr int E2 = 4 * 36;

template <int T, int G, int THR, bool SWAP>
__device__ __forceinline__ void build_iq2(float* tab, const float* xs, int tid) {
    for (int it = tid; it < T * 4 * G; it += THR) {
        const int g = it % G, q = it / G, p = q % 4, t = q / 4;
        const int pos = SWAP ? (g ^ ((g >> 5) & 1)) : g;
        const float x0 = xs[t * G * 8 + 8 * g + 2 * p], x1 = xs[t * G * 8 + 8 * g + 2 * p + 1];
        const float a[3] = {8.f * x0, 25.f * x0, 43.f * x0}, b[3] = {8.f * x1, 25.f * x1, 43.f * x1};
        float* tb = tab + ((size_t) t * E2 + 36 * p) * G + pos;
#pragma unroll
        for (int m1 = 0; m1 < 3; ++m1)
#pragma unroll
            for (int m0 = 0; m0 < 3; ++m0)
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) tb[(4 * (m0 + 3 * m1) + sg) * G] = ((sg & 1) ? -a[m0] : a[m0]) + ((sg & 2) ? -b[m1] : b[m1]);
    }
}

template <int F> struct Iq2;
template <> struct Iq2<DSC_IQ2_XXS> { static constexpr int BYTES = 66; static constexpr int NMAP = 256; };
template <> struct Iq2<DSC_IQ2_XS> { static constexpr int BYTES = 74; static constexpr int NMAP = 512; };

__device__ __forceinline__ uint32_t ld16g(const uint8_t* p) { return __ldg((const unsigned short*) p); }
__device__ __forceinline__ uint32_t sign8(uint32_t s7) { return s7 | ((__popc(s7) & 1) << 7); }

// Pair mapping as k_xb_iq1m_p: half-warp per block, lane i takes groups 2i, 2i+1 (same scale), SWAP positions.
template <int F, int T, int NB, int RB, int THR, int PF, int PDL, class Src = GroupsArg>
__global__ void __launch_bounds__(THR, 1) k_xb_iq2_p(Src ga, int rows, unsigned long long rmagic, int K, int nch, int nrank) {
    constexpr int G = NB * 32;
    constexpr int NS = (NB + 1) / 2;
    constexpr int BB = Iq2<F>::BYTES;
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    const int rank = blockIdx.x % nrank;
    const int c = (blockIdx.x / nrank) % nch;
    const int gi = blockIdx.x / (nrank * nch);
    const XbGroup& grp = ga.g[gi];
    const int k0 = c * NB * 256;
    float* tab = sm;
    uint32_t* map = (uint32_t*) (sm + T * E2 * G);
    float* xs = sm + T * E2 * G + Iq2<F>::NMAP;
    if (PDL) asm volatile("griddepcontrol.launch_dependents;");
    const int warp = tid >> 5, lane = tid & 31, li = lane & 15, hv = lane >> 4;
    constexpr int NWARP = THR / 32;
    const int total = grp.nw * rows;
    const int per = (total + nrank - 1) / nrank;
    const int r_begin = rank * per, r_end = min(total, r_begin + per);
    const size_t rb = (size_t) (K >> 8) * BB;
    const size_t coff = (size_t) c * NB * BB + (size_t) hv * BB;
    const bool idle_last = (NB & 1) && hv;
    const int ib = li >> 1, l0 = 2 * (li & 1);  // sub-block and first group of the pair

    // per (row, step): d16, the two groups' index/sign bits, the scale bits
    uint32_t rd[RB][NS], rq[RB][NS], rs[RB][NS];
    auto load = [&](int r0) {
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = min(r0 + rr, r_end - 1);
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
            const uint8_t* p = (const uint8_t*) grp.w[j] + row * rb + coff;
#pragma unroll
            for (int st = 0; st < NS; ++st) {
                if (st == NS - 1 && idle_last) {
                    rd[rr][st] = 0; rq[rr][st] = 0; rs[rr][st] = 0;
                } else {
                    const uint8_t* pb = p + 2 * BB * st;
                    rd[rr][st] = ld16g(pb);
                    if (F == DSC_IQ2_XXS) {
                        rq[rr][st] = ld16g(pb + 2 + 8 * ib + l0);                                  // grid bytes of groups l0, l0 + 1
                        rs[rr][st] = ld16g(pb + 2 + 8 * ib + 4) | (ld16g(pb + 2 + 8 * ib + 6) << 16);  // a1: signs, scale
                    } else {
                        rq[rr][st] = ld16g(pb + 2 + 4 * li) | (ld16g(pb + 4 + 4 * li) << 16);  // two u16: 9-bit grid + 7-bit signs
                        rs[rr][st] = __ldg(pb + 66 + ib);                                        // scale byte of the sub-block
                    }
                }
            }
        }
    };
    int r0 = r_begin + warp * RB;
    if (r0 < r_end) load(r0);
    for (int i = tid; i < Iq2<F>::NMAP; i += THR) map[i] = F == DSC_IQ2_XXS ? xb_iq2xxs_map[i] : xb_iq2xs_map[i];
    if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
    stage_x<T, NB * 256, THR>(xs, grp, K, k0, tid);
    __syncthreads();
    build_iq2<T, G, THR, true>(tab, xs, tid);
    __syncthreads();

    const int posA = 32 * hv + 2 * li + hv, posB = 32 * hv + 2 * li + 1 - hv;
    const char* tA = (const char*) (tab + posA);
    const char* tB = (const char*) (tab + posB);
    for (; r0 < r_end; r0 += NWARP * RB) {
        uint32_t cd[RB][NS], cq[RB][NS], cs[RB][NS];
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int st = 0; st < NS; ++st) { cd[rr][st] = rd[rr][st]; cq[rr][st] = rq[rr][st]; cs[rr][st] = rs[rr][st]; }
        if (PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
        float acc[T][RB];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int rr = 0; rr < RB; ++rr) acc[t][rr] = 0.f;
#pragma unroll
        for (int rr = 0; rr < RB; ++rr)
#pragma unroll
            for (int st = 0; st < NS; ++st) {
                uint32_t gA, gB, sA, sB, sc;
                if (F == DSC_IQ2_XXS) {
                    gA = cq[rr][st] & 0xff;
                    gB = cq[rr][st] >> 8;
                    const uint32_t a1 = cs[rr][st];
                    sA = sign8((a1 >> (7 * l0)) & 127);
                    sB = sign8((a1 >> (7 * l0 + 7)) & 127);
                    sc = a1 >> 28;
                } else {
                    const uint32_t q = cq[rr][st];
                    gA = q & 511;
                    gB = (q >> 16) & 511;
                    sA = sign8((q >> 9) & 127);
                    sB = sign8(q >> 25);
                    sc = (li & 1) ? (cs[rr][st] >> 4) : (cs[rr][st] & 15);
                }
                const float db = h2f(cd[rr][st]) * small_i2f(2 * sc + 1) * 0.125f;  // d * (0.5 + s) * 0.25; 0 for the idle half
                const uint32_t mA = map[gA], mB = map[gB];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int to = (t * E2 * G + 64 * st) * 4;
                    float vA = 0.f, vB = 0.f;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t eA = ((mA >> (8 * p)) & 0xff) | ((sA >> (2 * p)) & 3);
                        const uint32_t eB = ((mB >> (8 * p)) & 0xff) | ((sB >> (2 * p)) & 3);
                        vA += *(const float*) (tA + to + 36 * p * G * 4 + eA * (G * 4));
                        vB += *(const float*) (tB + to + 36 * p * G * 4 + eB * (G * 4));
                    }
                    acc[t][rr] = fmaf(db, vA + vB, acc[t][rr]);
                }
            }
#pragma unroll
        for (int rr = 0; rr < RB; ++rr) {
            const int r = r0 + rr;
            const int j = (int) (((unsigned long long) r * rmagic) >> 32), row = r - j * rows;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = warp_sum(acc[t][rr]);
                if (lane == 0 && r < r_end) grp.y[((size_t) (c * grp.nw + j) * T + t) * rows + row] = v;
            }
        }
        if (!PF && r0 + NWARP * RB < r_end) load(r0 + NWARP * RB);
    }
}

// What belongs to one CUDA device: its number of SMs, the tables above, and the shared-memory limit of every kernel. A process that
// drives two cards must set all three on both.
constexpr int MAX_DEV = 32;
int g_nsm_of[MAX_DEV] = {};
bool g_init_of[MAX_DEV] = {};
int this_dev() {
    int d = 0;
    cudaGetDevice(&d);
    return d < 0 || d >= MAX_DEV ? 0 : d;
}
int nsm() { return g_nsm_of[this_dev()]; }

int32_t ensure_init() {
    const int me = this_dev();
    if (g_init_of[me]) return 0;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_nsm_of[me], cudaDevAttrMultiProcessorCount, dev));
    k_xb_init_iq1m<<<8, 256>>>();
    CK(cudaGetLastError());
    k_xb_init_iq2<<<2, 256>>>();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int bad = 0;
    CK(cudaMemcpyFromSymbol(&bad, xb_map_bad, sizeof(int)));
    if (bad) return dsc_fail_(cudaErrorInvalidValue, "xb: grid value outside {-1, 0, 1} (IQ1_M) or {8, 25, 43} (IQ2)");
    g_init_of[me] = true;
    return 0;
}

template <int T, int NB, int RB, int MODE, int THR, int PF>
cudaError_t launch_iq1m(const GroupsArg& ga, int ngroups, int rows, int k, int ranks_hint, cudaStream_t s) {
    constexpr int G = NB * 32;
    const int nch = k / (NB * 256);
    const size_t smem = (MODE == 0 ? (size_t) T * E1 * G * 4 : (size_t) T * NB * 256 * 4) + 2048 * 4;
    static std::atomic<uint32_t> attr(0);  // one bit per device
    const uint32_t me = 1u << this_dev();
    if (!(attr & me)) {
        cudaError_t e = cudaFuncSetAttribute(k_xb_iq1m<T, NB, RB, MODE, THR, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) return e;
        attr |= me;
    }
    int nrank = ranks_hint > 0 ? ranks_hint : nsm() / (ngroups * nch);
    if (nrank < 1) nrank = 1;
    dim3 grid(ngroups * nch * nrank);
    k_xb_iq1m<T, NB, RB, MODE, THR, PF><<<grid, THR, smem, s>>>(ga, rows, (0x100000000ull + rows - 1) / rows, k, nch, nrank);
    return cudaGetLastError();
}

template <int T, int NB, int RB, int THR, int PF, int PDL, class Src = GroupsArg>
cudaError_t launch_iq1m_p(const Src& ga, int ngroups, int rows, int k, cudaStream_t s) {
    constexpr int G = NB * 32;
    const int nch = k / (NB * 256);
    const size_t smem = (size_t) T * E1 * G * 4 + 2048 * 4 + (size_t) T * NB * 256 * 4;
    static std::atomic<uint32_t> attr(0);  // one bit per device
    const uint32_t me = 1u << this_dev();
    if (!(attr & me)) {
        cudaError_t e = cudaFuncSetAttribute(k_xb_iq1m_p<T, NB, RB, THR, PF, PDL, Src>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) return e;
        attr |= me;
    }
    int nrank = nsm() / (ngroups * nch);
    if (nrank < 1) nrank = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ngroups * nch * nrank);
    cfg.blockDim = dim3(THR);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = PDL ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, k_xb_iq1m_p<T, NB, RB, THR, PF, PDL, Src>, ga, rows, (0x100000000ull + rows - 1) / rows, k, nch, nrank);
}

template <int F, int T, int NB, int RB, int THR, int PF, int PDL, class Src = GroupsArg>
cudaError_t launch_iq2_p(const Src& ga, int ngroups, int rows, int k, cudaStream_t s) {
    constexpr int G = NB * 32;
    const int nch = k / (NB * 256);
    const size_t smem = (size_t) T * E2 * G * 4 + Iq2<F>::NMAP * 4 + (size_t) T * NB * 256 * 4;
    static std::atomic<uint32_t> attr(0);  // one bit per device
    const uint32_t me = 1u << this_dev();
    if (!(attr & me)) {
        cudaError_t e = cudaFuncSetAttribute(k_xb_iq2_p<F, T, NB, RB, THR, PF, PDL, Src>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) return e;
        attr |= me;
    }
    int nrank = nsm() / (ngroups * nch);
    if (nrank < 1) nrank = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ngroups * nch * nrank);
    cfg.blockDim = dim3(THR);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = PDL ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, k_xb_iq2_p<F, T, NB, RB, THR, PF, PDL, Src>, ga, rows, (0x100000000ull + rows - 1) / rows, k, nch, nrank);
}

template <int F>
cudaError_t launch_iq2_v(int variant, const GroupsArg& ga, int ngroups, int rows, int k, int t, cudaStream_t s) {
    const int rbv = (variant >> 1) & 3, thrv = (variant >> 3) & 3, pf = (variant >> 5) & 1, pdl = (variant >> 7) & 1;
#define XB_2Q(T_, NB_, RB_, THR_, PF_) (pdl ? launch_iq2_p<F, T_, NB_, RB_, THR_, PF_, 1>(ga, ngroups, rows, k, s) : launch_iq2_p<F, T_, NB_, RB_, THR_, PF_, 0>(ga, ngroups, rows, k, s))
#define XB_2M(T_, NB_, RB_) (thrv == 2 ? (pf ? XB_2Q(T_, NB_, RB_, 1024, 1) : XB_2Q(T_, NB_, RB_, 1024, 0)) : (pf ? XB_2Q(T_, NB_, RB_, 512, 1) : XB_2Q(T_, NB_, RB_, 512, 0)))
#define XB_2R(T_, NB_) (rbv == 0 ? XB_2M(T_, NB_, 1) : XB_2M(T_, NB_, 2))
    if (t == 1) return (k == 5120) ? XB_2R(1, 4) : XB_2R(1, 3);
    if (t == 2) return (k == 5120) ? XB_2R(2, 2) : XB_2R(2, 1);
#undef XB_2R
#undef XB_2M
#undef XB_2Q
    return cudaErrorInvalidValue;
}

}  // namespace

// Blocks of 256 columns a kernel block does; 0 = no table kernel for this K. 1280 and 1024 are what the two cards of a pair have of an
// expert's down matrix (T = 1 only; the tables of IQ1_M for 1280 columns would need more shared memory than an SM has, 99 KB).
static int blocks_of(int fmt, int k, int t) {
    if (k == 5120) return t == 1 ? 4 : 2;
    if (k == 2304) return t == 1 ? 3 : 1;
    if (t != 1) return 0;
    return k == 1024 ? 4 : k == 1280 && fmt != DSC_IQ1_M ? 5 : 0;
}
template <class Src>
static cudaError_t launch_half(int fmt, int rbv, const Src& ga, int ngroups, int rows, int k, cudaStream_t s) {
    if (fmt == DSC_IQ1_M) return rbv ? launch_iq1m_p<1, 4, 2, 1024, 1, 0, Src>(ga, ngroups, rows, k, s) : launch_iq1m_p<1, 4, 1, 1024, 1, 0, Src>(ga, ngroups, rows, k, s);
#define XB_H(F_) (k == 1280 ? launch_iq2_p<F_, 1, 5, 1, 1024, 1, 0, Src>(ga, ngroups, rows, k, s) : launch_iq2_p<F_, 1, 4, 1, 1024, 1, 0, Src>(ga, ngroups, rows, k, s))
    return fmt == DSC_IQ2_XXS ? XB_H(DSC_IQ2_XXS) : XB_H(DSC_IQ2_XS);
#undef XB_H
}

// One-time setup (half-code map, SM count); must run outside stream capture. Called by every entry point.
extern "C" int32_t xb_init() { return ensure_init(); }

extern "C" int32_t xb_has_table(int32_t fmt) { return fmt == DSC_IQ1_M || fmt == DSC_IQ2_XXS || fmt == DSC_IQ2_XS; }

// The variant xb_layer uses for (format, K, T per call) when asked for "auto" (-2); -1 = the direct kernel is faster.
// Measured on the RTX 5090; override with XB_PICK_GU / XB_PICK_D (variant number, -1 = direct).
extern "C" int32_t xb_pick(int32_t fmt, int32_t k, int32_t t) {
    if (!xb_has_table(fmt) || !blocks_of(fmt, k, t)) return -1;
    const char* e = getenv(k == 5120 ? "XB_PICK_GU" : "XB_PICK_D");
    if (e) return atoi(e);
    constexpr int BEST = 64 + 16 + 32 + 128;  // pair, RB1, 1024 threads, prefetch, PDL
    if (fmt == DSC_IQ1_M) {
        if (t == 1) return BEST;
        if (t == 2) return k == 5120 ? BEST : -1;
        return -1;
    }
    // IQ2_XXS / IQ2_XS: tables win at T = 1 for gate/up, and for down on the cards that hold half of it (whole: equal to the direct
    // kernel or slower; T = 2: slower)
    const char* d2 = getenv("XB_IQ2_DOWN_TABLE");
    if (t == 1 && (k != 2304 || (d2 && atoi(d2)))) return BEST;
    return -1;
}

extern "C" int32_t xb_nch(int32_t fmt, int32_t k, int32_t t, int32_t variant) {
    (void) variant;
    const int nb = blocks_of(fmt, k, t);
    return nb ? k / (nb * 256) : 1;
}

extern "C" int32_t xb_gemv(int32_t fmt, int32_t variant, const XbGroup* groups, int32_t ngroups, int32_t rows, int32_t k,
                           int32_t t, void* stream) {
    if (int32_t r = ensure_init()) return r;
    if (ngroups < 1 || ngroups > XB_MAX_GROUPS || rows < 1) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: shape");
    if (!xb_has_table(fmt)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: format has no table kernel");
    if (!blocks_of(fmt, k, t)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: K must be 5120 or 2304 (at T = 1 also 1024, and 1280 but for IQ1_M)");
    GroupsArg ga;
    for (int i = 0; i < ngroups; ++i) {
        ga.g[i] = groups[i];
        if (groups[i].nw < 1 || groups[i].nw > XB_MAX_W || !groups[i].y) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: group");
        if (groups[i].xpart) {
            if (!(variant & 64) || groups[i].xnch < 1 || groups[i].xj < 0 || groups[i].xj + 1 >= groups[i].xnw)
                return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: SwiGLU input needs the pair kernel and xnch >= 1, xj + 1 < xnw");
        } else if (!groups[i].x || ((uintptr_t) groups[i].x & 15)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: x null or not 16-byte aligned");
        for (int j = 0; j < groups[i].nw; ++j)
            if (!groups[i].w[j] || ((uintptr_t) groups[i].w[j] & (fmt == DSC_IQ1_M ? 7 : 1)))
                return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: w null or misaligned (IQ1_M 8 bytes, IQ2 2 bytes)");
        if ((unsigned long long) groups[i].nw * rows * rows >= 0x100000000ull) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: rows too large for the row division");
    }
    cudaStream_t s = (cudaStream_t) stream;
    if (k < 2304) {
        if (!(variant & 64)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: this K has only the pair kernel (variant bit 64)");
        const cudaError_t e = launch_half(fmt, (variant >> 1) & 3, ga, ngroups, rows, k, s);
        if (e != cudaSuccess) return dsc_fail_(e, "xb_gemv launch");
        return 0;
    }
    if (fmt == DSC_IQ2_XXS || fmt == DSC_IQ2_XS) {
        if (!(variant & 64)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: IQ2 formats have only the pair kernel (variant bit 64)");
        if (t != 1 && t != 2) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: T must be 1 or 2");
        cudaError_t e = fmt == DSC_IQ2_XXS ? launch_iq2_v<DSC_IQ2_XXS>(variant, ga, ngroups, rows, k, t, s) : launch_iq2_v<DSC_IQ2_XS>(variant, ga, ngroups, rows, k, t, s);
        if (e != cudaSuccess) return dsc_fail_(e, "xb_gemv launch (IQ2)");
        return 0;
    }
    const int mode = variant & 1;          // 0 tables, 1 direct control
    const int rbv = (variant >> 1) & 3;    // rows per warp batch: 1, 2, 4
    const int thrv = (variant >> 3) & 3;   // threads: 512, 256, 1024
    const int pf = (variant >> 5) & 1;     // prefetch the next step
    cudaError_t e = cudaErrorInvalidValue;
    if (variant & 64) {  // pair kernel
        const bool pdl = (variant & 128) != 0;
#define XB_PQ(T_, NB_, RB_, THR_, PF_) (pdl ? launch_iq1m_p<T_, NB_, RB_, THR_, PF_, 1>(ga, ngroups, rows, k, s) : launch_iq1m_p<T_, NB_, RB_, THR_, PF_, 0>(ga, ngroups, rows, k, s))
#define XB_PM(T_, NB_, RB_) (thrv == 2 ? (pf ? XB_PQ(T_, NB_, RB_, 1024, 1) : XB_PQ(T_, NB_, RB_, 1024, 0)) \
                                       : (pf ? XB_PQ(T_, NB_, RB_, 512, 1) : XB_PQ(T_, NB_, RB_, 512, 0)))
#define XB_PR(T_, NB_) (rbv == 0 ? XB_PM(T_, NB_, 1) : rbv == 1 ? XB_PM(T_, NB_, 2) : XB_PM(T_, NB_, 4))
        if (t == 1) e = (k == 5120) ? XB_PR(1, 4) : XB_PR(1, 3);
        else if (t == 2) e = (k == 5120) ? XB_PR(2, 2) : XB_PR(2, 1);
        else return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: T must be 1 or 2");
#undef XB_PR
#undef XB_PM
#undef XB_PQ
        if (e != cudaSuccess) return dsc_fail_(e, "xb_gemv launch");
        return 0;
    }
#define XB_M(T_, NB_, RB_, THR_) \
    (mode == 0 ? (pf ? launch_iq1m<T_, NB_, RB_, 0, THR_, 1>(ga, ngroups, rows, k, 0, s) : launch_iq1m<T_, NB_, RB_, 0, THR_, 0>(ga, ngroups, rows, k, 0, s)) \
               : launch_iq1m<T_, NB_, RB_, 1, THR_, 0>(ga, ngroups, rows, k, 0, s))
#define XB_L(T_, NB_, RB_) (thrv == 1 ? XB_M(T_, NB_, RB_, 256) : thrv == 2 ? XB_M(T_, NB_, RB_, 1024) : XB_M(T_, NB_, RB_, 512))
#define XB_RB(T_, NB_) (rbv == 0 ? XB_L(T_, NB_, 1) : rbv == 1 ? XB_L(T_, NB_, 2) : XB_L(T_, NB_, 4))
    if (t == 1) e = (k == 5120) ? XB_RB(1, 4) : XB_RB(1, 3);
    else if (t == 2) e = (k == 5120) ? XB_RB(2, 2) : XB_RB(2, 1);
    else return dsc_fail_(cudaErrorInvalidValue, "xb_gemv: T must be 1 or 2");
#undef XB_RB
#undef XB_L
#undef XB_M
    if (e != cudaSuccess) return dsc_fail_(e, "xb_gemv launch");
    return 0;
}

// the pair kernel with the groups in device memory. Programmatic dependent launch is always OFF here (variant bit 128
// is ignored): the PDL kernels read the weight pointers and load weights before griddepcontrol.wait, and here those
// pointers are written by the previous kernel.
template <int T, int NB_GU, int NB_D>
static cudaError_t launch_dev_iq1m(int rbv, int thr1024, int pf, const GroupsDev& ga, int ngroups, int rows, int k, cudaStream_t s) {
#define XB_DQ(NB_, RB_, THR_, PF_) launch_iq1m_p<T, NB_, RB_, THR_, PF_, 0, GroupsDev>(ga, ngroups, rows, k, s)
#define XB_DM(NB_, RB_) (thr1024 ? (pf ? XB_DQ(NB_, RB_, 1024, 1) : XB_DQ(NB_, RB_, 1024, 0)) : (pf ? XB_DQ(NB_, RB_, 512, 1) : XB_DQ(NB_, RB_, 512, 0)))
#define XB_DR(NB_) (rbv == 0 ? XB_DM(NB_, 1) : rbv == 1 ? XB_DM(NB_, 2) : XB_DM(NB_, 4))
    return (k == 5120) ? XB_DR(NB_GU) : XB_DR(NB_D);
#undef XB_DR
#undef XB_DM
#undef XB_DQ
}
template <int F, int T, int NB_GU, int NB_D>
static cudaError_t launch_dev_iq2(int rbv, int thr1024, int pf, const GroupsDev& ga, int ngroups, int rows, int k, cudaStream_t s) {
#define XB_DQ(NB_, RB_, THR_, PF_) launch_iq2_p<F, T, NB_, RB_, THR_, PF_, 0, GroupsDev>(ga, ngroups, rows, k, s)
#define XB_DM(NB_, RB_) (thr1024 ? (pf ? XB_DQ(NB_, RB_, 1024, 1) : XB_DQ(NB_, RB_, 1024, 0)) : (pf ? XB_DQ(NB_, RB_, 512, 1) : XB_DQ(NB_, RB_, 512, 0)))
#define XB_DR(NB_) (rbv == 0 ? XB_DM(NB_, 1) : XB_DM(NB_, 2))
    return (k == 5120) ? XB_DR(NB_GU) : XB_DR(NB_D);
#undef XB_DR
#undef XB_DM
#undef XB_DQ
}

extern "C" int32_t xb_gemv_dev(int32_t fmt, int32_t variant, const XbGroup* dev_groups, int32_t ngroups, int32_t rows, int32_t k,
                               int32_t t, void* stream) {
    if (int32_t r = ensure_init()) return r;
    if (!dev_groups || ngroups < 1 || rows < 1) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv_dev: shape");  // no XB_MAX_GROUPS limit: the groups are not kernel arguments
    if (!xb_has_table(fmt) || !(variant & 64)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv_dev: table format and pair kernel (variant bit 64) only");
    if (t != 1 && t != 2) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv_dev: T must be 1 or 2");
    if (!blocks_of(fmt, k, t)) return dsc_fail_(cudaErrorInvalidValue, "xb_gemv_dev: K must be 5120 or 2304 (at T = 1 also 1024, and 1280 but for IQ1_M)");
    const GroupsDev ga = {dev_groups};
    cudaStream_t s = (cudaStream_t) stream;
    const int rbv = (variant >> 1) & 3, thr1024 = ((variant >> 3) & 3) == 2, pf = (variant >> 5) & 1;
    cudaError_t e;
    if (k < 2304) e = launch_half(fmt, rbv, ga, ngroups, rows, k, s);
    else if (fmt == DSC_IQ1_M) e = t == 1 ? launch_dev_iq1m<1, 4, 3>(rbv, thr1024, pf, ga, ngroups, rows, k, s) : launch_dev_iq1m<2, 2, 1>(rbv, thr1024, pf, ga, ngroups, rows, k, s);
    else if (fmt == DSC_IQ2_XXS) e = t == 1 ? launch_dev_iq2<DSC_IQ2_XXS, 1, 4, 3>(rbv, thr1024, pf, ga, ngroups, rows, k, s) : launch_dev_iq2<DSC_IQ2_XXS, 2, 2, 1>(rbv, thr1024, pf, ga, ngroups, rows, k, s);
    else e = t == 1 ? launch_dev_iq2<DSC_IQ2_XS, 1, 4, 3>(rbv, thr1024, pf, ga, ngroups, rows, k, s) : launch_dev_iq2<DSC_IQ2_XS, 2, 2, 1>(rbv, thr1024, pf, ga, ngroups, rows, k, s);
    if (e != cudaSuccess) return dsc_fail_(e, "xb_gemv_dev launch");
    return 0;
}

// out[i] = sum of the nch partial rows: part[(c * n + i)], i < n (n = T * nw * rows of one group).
__global__ void k_xb_sum(const float* __restrict__ part, float* __restrict__ out, int nch, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int c = 0; c < nch; ++c) s += part[(size_t) c * n + i];
    out[i] = s;
}

extern "C" int32_t xb_sum_parts(const float* part, float* out, int32_t nch, int32_t n, void* stream) {
    k_xb_sum<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(part, out, nch, n);
    CK(cudaGetLastError());
    return 0;
}

// Benchmark: n_launch launches of xb_gemv; each launch = ng x groups of nw matrices (taken in turn from a pool), group g reads
// x + g * T * K and writes y + g * nch * nw * T * rows. variant < 0 = the direct kernel (dsc_gemv, same jobs).
extern "C" int32_t xb_bench_gemv(int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes, int32_t rows,
                                 int32_t k, int32_t t, int32_t ng, int32_t nw, int32_t n_launch, const float* x, float* y, double* out_ms) {
    if (int32_t r = ensure_init()) return r;
    if (ng < 1 || ng > XB_MAX_GROUPS || nw < 1 || nw > XB_MAX_W || ng * nw > DSC_MAX_JOBS) return dsc_fail_(cudaErrorInvalidValue, "xb_bench_gemv: shape");
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    long long next = 0;
    const int nch = variant >= 0 ? xb_nch(fmt, k, t, variant) : 1;
    auto one = [&]() -> int32_t {
        XbGroup g[XB_MAX_GROUPS];
        DscGemvJob jobs[DSC_MAX_JOBS];
        int n = 0;
        for (int gi = 0; gi < ng; ++gi) {
            g[gi].xpart = nullptr;
            g[gi].x = x + (size_t) gi * t * k;
            g[gi].y = y + (size_t) gi * nch * nw * t * rows;
            g[gi].nw = nw;
            for (int j = 0; j < nw; ++j) {
                g[gi].w[j] = (const unsigned char*) pool + (uint64_t) (next++ % n_mats) * mat_bytes;
                jobs[n++] = {g[gi].w[j], g[gi].x, g[gi].y + (size_t) j * t * rows};
            }
        }
        if (variant < 0) return dsc_gemv(fmt, -1, jobs, n, rows, k, t, nullptr);
        return xb_gemv(fmt, variant, g, ng, rows, k, t, nullptr);
    };
    int32_t rc = 0;
    const char* ge = getenv("XB_BENCH_GRAPH");
    if (ge && atoi(ge)) {
        // the n_launch launches are captured into CUDA graphs (as the engine runs them) and replayed: no host launch gap
        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        cudaStream_t* sp = &st;
        auto one_s = [&]() -> int32_t {
            XbGroup g[XB_MAX_GROUPS];
            DscGemvJob jobs[DSC_MAX_JOBS];
            int n = 0;
            for (int gi = 0; gi < ng; ++gi) {
                g[gi].xpart = nullptr;
                g[gi].x = x + (size_t) gi * t * k;
                g[gi].y = y + (size_t) gi * nch * nw * t * rows;
                g[gi].nw = nw;
                for (int j = 0; j < nw; ++j) {
                    g[gi].w[j] = (const unsigned char*) pool + (uint64_t) (next++ % n_mats) * mat_bytes;
                    jobs[n++] = {g[gi].w[j], g[gi].x, g[gi].y + (size_t) j * t * rows};
                }
            }
            if (variant < 0) return dsc_gemv(fmt, -1, jobs, n, rows, k, t, *sp);
            return xb_gemv(fmt, variant, g, ng, rows, k, t, *sp);
        };
        rc = one_s();  // first call outside capture (one-time attribute setup)
        CK(cudaStreamSynchronize(st));
        cudaGraphExec_t ex[2] = {nullptr, nullptr};
        for (int gidx = 0; gidx < 2 && !rc; ++gidx) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < n_launch && !rc; ++i) rc = one_s();
            cudaError_t ce = cudaStreamEndCapture(st, &gr);
            if (rc) break;
            CK(ce);
            CK(cudaGraphInstantiate(&ex[gidx], gr, 0));
            cudaGraphDestroy(gr);
        }
        if (!rc) {
            CK(cudaGraphLaunch(ex[0], st));
            CK(cudaGraphLaunch(ex[1], st));
            CK(cudaStreamSynchronize(st));
            cudaEventRecord(a, st);
            for (int i = 0; i < 4; ++i) CK(cudaGraphLaunch(ex[i & 1], st));
            cudaEventRecord(b, st);
            cudaEventSynchronize(b);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            *out_ms = ms / (4 * n_launch);
        }
        for (auto e : ex) if (e) cudaGraphExecDestroy(e);
        cudaStreamDestroy(st);
    } else {
    for (int i = 0; i < 20 && !rc; ++i) rc = one();
    if (!rc) {
        cudaEventRecord(a);
        for (int i = 0; i < n_launch && !rc; ++i) rc = one();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        *out_ms = ms / n_launch;
    }
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return rc;
}
