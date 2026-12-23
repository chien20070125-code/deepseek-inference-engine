// XC kernels on the XC layout with integer dot products ("q" kernels). Included from xc.cu.
//
// x is first turned into XQ: per 16-value group (the values one lane handles in one 256-block) a power-of-two factor
// f = 2^(e - B) and integers X_j = rint(x_j / f), |X_j| <= 2^B (B = 30 for NS = 4 byte splits, 22 for NS = 3), stored as
// NS byte planes. A lane's 16 weights are 16 signed int8 codes c_j (w_j = S * c_j, exact), so
//   sum_j w_j x_j  ~=  S * f * sum_j c_j X_j,   sum_j c_j X_j = sum_s 256^s * dp4a(c, X byte plane s)   (integers, exact)
// The only rounding beyond the f32 accumulation is X_j: |x_j - f X_j| <= f / 2 = 2^-(B+1) * 2^e <= 2^-B * max|x| of the group.
//
// XQ layout of one input row (K values, nb = K / 256 blocks): [nb][NS][16 lanes][4 u32] bytes planes, then [nb][16] f32 factors.
#pragma once

// signed int8 codes of IQ1_M: xct_iq1m_i8[code] byte j = 8 g_j + (delta ? -1 : 1)
__device__ unsigned long long xct_iq1m_i8[4096];

__global__ void k_xc_init_q() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4096) {
        unsigned long long g = dsq_iq1s_grid[i & 2047], o = 0;
        const int s = (i >> 11) ? -1 : 1;
        for (int j = 0; j < 8; ++j) {
            const int v = (int) (signed char) ((g >> (8 * j)) & 0xff);
            o |= (unsigned long long) (uint8_t) (int8_t) (8 * v + s) << (8 * j);
        }
        xct_iq1m_i8[i] = o;
    }
}

// Weight loads: streaming, not kept in L1 (so the code tables and XQ stay there).
#ifndef XC_WNA
#define XC_WNA 1
#endif
static __device__ __forceinline__ uint32_t xw32(const void* p) {
#if XC_WNA
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg((const uint32_t*) p);
#endif
}
static __device__ __forceinline__ uint32_t xw16(const void* p) {
#if XC_WNA
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return __ldg((const unsigned short*) p);
#endif
}
static __device__ __forceinline__ uint32_t xw8(const void* p) {
#if XC_WNA
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg((const uint8_t*) p);
#endif
}

static __host__ __device__ __forceinline__ size_t xq_row_bytes(int K, int NS) { return (size_t) (K >> 8) * (NS * 256 + 64); }

// One thread per 16-value group. x: T rows of K floats (row stride ldx floats); xq: T rows of xq_row_bytes(K, NS).
template <int NS>
__global__ void k_xq(const float* __restrict__ x, int K, int T, size_t ldx, uint8_t* __restrict__ xq) {
    constexpr int B = NS == 4 ? 30 : 22;
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = K >> 4;
    if (gi >= ng * T) return;
    const int t = gi / ng, g = gi - t * ng;
    const int b = g >> 4, k = g & 15;
    const float* xp = x + (size_t) t * ldx + 16 * g;
    float v[16];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 q = ((const float4*) xp)[i];
        v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
    int e = 0;
    float fac = 0.f;
    int X[16];
    if (m > 0.f && m <= 3.4e38f) {
        frexpf(m, &e);  // m = mant * 2^e, mant in [0.5, 1)
#pragma unroll
        for (int i = 0; i < 16; ++i) X[i] = __float2int_rn(ldexpf(v[i], B - e));
        fac = ldexpf(1.f, e - B);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) X[i] = 0;
        fac = (m == 0.f) ? 0.f : __int_as_float(0x7fc00000);  // non-finite input: NaN result
    }
    uint8_t* row = xq + (size_t) t * xq_row_bytes(K, NS);
    uint32_t* pl = (uint32_t*) (row + (size_t) b * NS * 256);
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        uint4 w;
        uint32_t ww[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t o = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) o |= (((uint32_t) X[4 * q + j] >> (8 * s)) & 0xff) << (8 * j);
            ww[q] = o;
        }
        w.x = ww[0]; w.y = ww[1]; w.z = ww[2]; w.w = ww[3];
        ((uint4*) pl)[s * 16 + k] = w;
    }
    float* fp = (float*) (row + (size_t) (K >> 8) * NS * 256);
    fp[b * 16 + k] = fac;
}

static __device__ __forceinline__ int xdp4a_su(uint32_t c, uint32_t x, int acc) {
    int r;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(c), "r"(x), "r"(acc));
    return r;
}
static __device__ __forceinline__ int xdp4a_ss(uint32_t c, uint32_t x, int acc) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(c), "r"(x), "r"(acc));
    return r;
}
static __device__ __forceinline__ int xdot4(const uint32_t (&c)[4], uint4 x, int acc, bool sgn) {
    if (sgn) {
        acc = xdp4a_ss(c[0], x.x, acc); acc = xdp4a_ss(c[1], x.y, acc); acc = xdp4a_ss(c[2], x.z, acc); acc = xdp4a_ss(c[3], x.w, acc);
    } else {
        acc = xdp4a_su(c[0], x.x, acc); acc = xdp4a_su(c[1], x.y, acc); acc = xdp4a_su(c[2], x.z, acc); acc = xdp4a_su(c[3], x.w, acc);
    }
    return acc;
}
// sum_j c_j X_j as a float, X given as NS byte planes (plane NS-1 signed)
template <int NS>
static __device__ __forceinline__ float xdotq(const uint32_t (&c)[4], const uint4 (&xs)[NS]) {
    if constexpr (NS == 4) {
        const int a3 = xdot4(c, xs[3], 0, true);
        const int a23 = xdot4(c, xs[2], a3 << 8, false);
        const int a1 = xdot4(c, xs[1], 0, false);
        const int a01 = xdot4(c, xs[0], a1 << 8, false);
        return fmaf((float) a23, 65536.f, (float) a01);
    } else {
        const int a2 = xdot4(c, xs[2], 0, true);
        const int a12 = xdot4(c, xs[1], a2 << 8, false);
        const int a0 = xdot4(c, xs[0], 0, false);
        return fmaf((float) a12, 256.f, (float) a0);
    }
}

// Signed bytes from magnitude bytes g and byte masks m (0x00 / 0xFF): m ? -g : g (g <= 127, no carries).
static __device__ __forceinline__ uint32_t xneg(uint32_t g, uint32_t m) { return (g ^ m) + (m & 0x01010101u); }

template <int F> struct XQF;

// ---- IQ1_M, XC layout: per block 14 u32 holding 16 records of 28 bits ----
template <> struct XQF<DSC_IQ1_M> {
    struct Raw { uint32_t w0, w1; };
    __device__ __forceinline__ static Raw load(const uint8_t* W, int rows, int nb, int row, int b, int k) {
#if XC_ABL_TILE
        const uint32_t* blk = (const uint32_t*) (W + ((((size_t) (row >> 3)) * nb + b) * 8 + (row & 7)) * 56);
#else
        const uint32_t* blk = (const uint32_t*) (W + ((size_t) row * nb + b) * 56);
#endif
        const int wi = (28 * k) >> 5;
#if XC_ABL_NOW
        return Raw{(uint32_t) (row * 977 + b * 131 + k), (uint32_t) (row ^ (b << 7) ^ (k << 13))};
#else
        return Raw{xw32(blk + wi), xw32(blk + (wi < 13 ? wi + 1 : 13))};
#endif
    }
    // codes c[4] (16 int8) and the group scale S
    __device__ __forceinline__ static float decode(const Raw& r, int k, uint32_t (&c)[4]) {
        const uint32_t rec = __funnelshift_r(r.w0, r.w1, (28 * k) & 31);
#if XC_ABL_NOTAB
        const unsigned long long e0 = (rec & 0xfff) * 0x0001000100010001ull, e1 = ((rec >> 12) & 0xfff) * 0x0001000100010001ull;
#else
        const unsigned long long e0 = __ldg(xct_iq1m_i8 + (rec & 0xfff));
        const unsigned long long e1 = __ldg(xct_iq1m_i8 + ((rec >> 12) & 0xfff));
#endif
        c[0] = (uint32_t) e0; c[1] = (uint32_t) (e0 >> 32); c[2] = (uint32_t) e1; c[3] = (uint32_t) (e1 >> 32);
        const uint32_t bal = __ballot_sync(0xffffffffu, (rec >> 27) & 1);
        const uint32_t d16 = (threadIdx.x & 16) ? (bal >> 16) : (bal & 0xffff);
        const uint32_t s = (rec >> 24) & 7;
        return xh2f(d16) * (float) (2 * s + 1) * 0.125f;
    }
};

// ---- IQ2_XXS, XC layout: plane A [rows][nb][16] u32 records, plane B [rows][nb] u16 d ----
template <> struct XQF<DSC_IQ2_XXS> {
    struct Raw { uint32_t rec, d16; };
    __device__ __forceinline__ static Raw load(const uint8_t* W, int rows, int nb, int row, int b, int k) {
        const size_t bi = (size_t) row * nb + b;
        return Raw{xw32((const uint32_t*) W + bi * 16 + k), xw16(W + (size_t) rows * nb * 64 + 2 * bi)};
    }
    __device__ __forceinline__ static float decode(const Raw& r, int k, uint32_t (&c)[4]) {
        const uint32_t rec = r.rec;
        const uint32_t mate = __shfl_xor_sync(0xffffffffu, rec, 1);
        const uint32_t s4 = (k & 1) ? ((mate >> 30) | ((rec >> 30) << 2)) : ((rec >> 30) | ((mate >> 30) << 2));
        const unsigned long long g0 = __ldg(dsq_iq2xxs_grid + (rec & 255)), g1 = __ldg(dsq_iq2xxs_grid + ((rec >> 8) & 255));
        const unsigned long long m0 = __ldg(xct_sgn + ((rec >> 16) & 127)), m1 = __ldg(xct_sgn + ((rec >> 23) & 127));
        c[0] = xneg((uint32_t) g0, (uint32_t) m0); c[1] = xneg((uint32_t) (g0 >> 32), (uint32_t) (m0 >> 32));
        c[2] = xneg((uint32_t) g1, (uint32_t) m1); c[3] = xneg((uint32_t) (g1 >> 32), (uint32_t) (m1 >> 32));
        return xh2f(r.d16) * (0.5f + (float) s4) * 0.25f;
    }
};

// ---- IQ2_XS, XC layout: plane A [rows][nb][16] u32 (two GGUF qs words), plane B [rows][nb] 8 scale bytes, plane C [rows][nb] u16 d ----
template <> struct XQF<DSC_IQ2_XS> {
    struct Raw { uint32_t rec, sb, d16; };
    __device__ __forceinline__ static Raw load(const uint8_t* W, int rows, int nb, int row, int b, int k) {
        const size_t bi = (size_t) row * nb + b;
        const size_t nblk = (size_t) rows * nb;
        return Raw{xw32((const uint32_t*) W + bi * 16 + k), xw8(W + nblk * 64 + bi * 8 + (k >> 1)), xw16(W + nblk * 72 + 2 * bi)};
    }
    __device__ __forceinline__ static float decode(const Raw& r, int k, uint32_t (&c)[4]) {
        const uint32_t q0 = r.rec & 0xffff, q1 = r.rec >> 16;
        const unsigned long long g0 = __ldg(dsq_iq2xs_grid + (q0 & 511)), g1 = __ldg(dsq_iq2xs_grid + (q1 & 511));
        const unsigned long long m0 = __ldg(xct_sgn + (q0 >> 9)), m1 = __ldg(xct_sgn + (q1 >> 9));
        c[0] = xneg((uint32_t) g0, (uint32_t) m0); c[1] = xneg((uint32_t) (g0 >> 32), (uint32_t) (m0 >> 32));
        c[2] = xneg((uint32_t) g1, (uint32_t) m1); c[3] = xneg((uint32_t) (g1 >> 32), (uint32_t) (m1 >> 32));
        const uint32_t nib = (k & 1) ? (r.sb >> 4) : (r.sb & 15);
        return xh2f(r.d16) * (0.5f + (float) nib) * 0.25f;
    }
};

// Job of the q kernels: w = XC matrix, xq = quantised input (T rows), y = output (T x rows floats, row stride `rows`).
struct XQJob {
    const void* w;
    const uint8_t* xq;
    float* y;
};
struct XQJobs {
    XQJob j[DSC_MAX_JOBS];
};

// MODE 0: y of every job. MODE 1 (SwiGLU): halves of a warp run jobs 2p (gate) and 2p + 1 (up) on the same rows;
// h = silu(gate) * up goes to job 2p's y.
template <int F, int T, int R, int NS, int MODE, int PD>
__global__ void __launch_bounds__(256) k_xq_gemv(XQJobs jobs, int nj, int rows, int K) {
    using Fm = XQF<F>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane >> 4, k = lane & 15;
    const int jraw = 2 * blockIdx.y + half;
    const int ji = jraw < nj ? jraw : nj - 1;
    const XQJob& jb = jobs.j[ji];
    const int nb = K >> 8;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const uint8_t* W = (const uint8_t*) jb.w;
    const size_t xrb = xq_row_bytes(K, NS);
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    int rr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rr[r] = row0 + r < rows ? row0 + r : rows - 1;
    // ring of the raw words of the next PD blocks (loads issued PD blocks before use)
    constexpr int NR = PD > 0 ? PD : 1;
    typename Fm::Raw ring[NR][R];
    if (PD > 0) {
#pragma unroll
        for (int u = 0; u < NR; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r) ring[u][r] = Fm::load(W, rows, nb, rr[r], u < nb ? u : nb - 1, k);
    }
    for (int b0 = 0; b0 < nb; b0 += NR) {
#pragma unroll
        for (int u = 0; u < NR; ++u) {
            const int b = b0 + u;
            if (b >= nb) break;
            typename Fm::Raw raw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (PD > 0) {
                    raw[r] = ring[u][r];
                    const int bn = b + NR;
                    if (bn < nb) ring[u][r] = Fm::load(W, rows, nb, rr[r], bn, k);
                } else {
                    raw[r] = Fm::load(W, rows, nb, rr[r], b, k);
                }
            }
            uint4 xs[T][NS];
            float fac[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint8_t* xr = jb.xq + t * xrb;
#pragma unroll
                for (int s = 0; s < NS; ++s) {
#if XC_ABL_NOX
                    xs[t][s] = make_uint4(b * 7 + s, k * 3 + t, b ^ k, s + 11);
#else
                    xs[t][s] = __ldg((const uint4*) (xr + (size_t) b * NS * 256) + s * 16 + k);
#endif
                }
#if XC_ABL_NOX
                fac[t] = 1.f + b;
#else
                fac[t] = __ldg((const float*) (xr + (size_t) nb * NS * 256) + b * 16 + k);
#endif
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#if XC_ABL_NOCOMP
                acc[0][r] += __uint_as_float((*(const uint32_t*) &raw[r]) & 0x3fffffffu);
#else
                uint32_t c[4];
                const float S = Fm::decode(raw[r], k, c);
#pragma unroll
                for (int t = 0; t < T; ++t) acc[t][r] = fmaf(S * fac[t], xdotq<NS>(c, xs[t]), acc[t][r]);
#endif
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[t][r];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (MODE == 0) {
                if (k == 0 && jraw < nj && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v;
            } else {
                const float u = __shfl_down_sync(0xffffffffu, v, 16);
                if (lane == 0 && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v / (1.f + __expf(-v)) * u;
            }
        }
}

template <int F, int T, int NS, int MODE, int PD>
static cudaError_t xq_launch_rp(int r, const XQJobs& ja, int nj, int rows, int k, cudaStream_t s, int gxmax) {
    const int gy = (nj + 1) / 2;
    (void) gxmax;  // persistent CTAs were tried (2026-12-21) and were slower: removed
    auto gx = [&](int rr) { return (rows + 8 * rr - 1) / (8 * rr); };
    if (r == 1) k_xq_gemv<F, T, 1, NS, MODE, PD><<<dim3(gx(1), gy), 256, 0, s>>>(ja, nj, rows, k);
    else if (r == 2) k_xq_gemv<F, T, 2, NS, MODE, PD><<<dim3(gx(2), gy), 256, 0, s>>>(ja, nj, rows, k);
    else if (r == 4) k_xq_gemv<F, T, 4, NS, MODE, PD><<<dim3(gx(4), gy), 256, 0, s>>>(ja, nj, rows, k);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
// r = rows per half-warp (1, 2, 4) + 10 * prefetch distance (0..4)
template <int F, int T, int NS, int MODE, int R> static cudaError_t xqs_launch(const XQJobs& ja, int nj, int rows, int k, cudaStream_t s);
template <int F, int T, int NS, int MODE>
static cudaError_t xq_launch_r(int r, const XQJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    // r >= 100 (cp.async staged kernel, k_xqs_gemv) and prefetch distances 3, 4 were measured on 2026-12-21 and were
    // slower; they are no longer dispatched (the staged kernel stays below for the record).
    int gxmax = 0;
    switch (r / 10) {
        case 0: return xq_launch_rp<F, T, NS, MODE, 0>(r % 10, ja, nj, rows, k, s, gxmax);
        case 1: if (T != 3) return xq_launch_rp<F, T, NS, MODE, (T == 3 ? 0 : 1)>(r % 10, ja, nj, rows, k, s, gxmax); return cudaErrorInvalidValue;
        case 2: if (T != 3) return xq_launch_rp<F, T, NS, MODE, (T == 3 ? 0 : 2)>(r % 10, ja, nj, rows, k, s, gxmax); return cudaErrorInvalidValue;
        default: return cudaErrorInvalidValue;
    }
}
template <int F, int NS, int MODE>
static cudaError_t xq_launch_t(int r, int t, const XQJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    switch (t) {
        case 1: return xq_launch_r<F, 1, NS, MODE>(r, ja, nj, rows, k, s);
        case 2: return xq_launch_r<F, 2, NS, MODE>(r, ja, nj, rows, k, s);
        case 3: return xq_launch_r<F, 3, NS, MODE>(r, ja, nj, rows, k, s);
        case 4: return xq_launch_r<F, 4, NS, MODE>(r, ja, nj, rows, k, s);
        default: return cudaErrorInvalidValue;
    }
}
template <int F>
static cudaError_t xq_launch_f(int r, int ns, int mode, int t, const XQJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    if (ns == 4) return mode ? xq_launch_t<F, 4, 1>(r, t, ja, nj, rows, k, s) : xq_launch_t<F, 4, 0>(r, t, ja, nj, rows, k, s);
    if (ns == 3) return mode ? xq_launch_t<F, 3, 1>(r, t, ja, nj, rows, k, s) : xq_launch_t<F, 3, 0>(r, t, ja, nj, rows, k, s);
    return cudaErrorInvalidValue;
}

extern "C" int32_t dsc_xc_xq(const float* x, int32_t k, int32_t t, uint64_t ldx, void* xq, int32_t ns, void* stream) {
    { const int32_t e0 = dsc_xc_init(); if (e0) return e0; }
    if ((k & 255) || t < 1 || (ns != 3 && ns != 4) || ((uintptr_t) x & 15) || (ldx & 3) || ((uintptr_t) xq & 15)) return dsc_fail_(cudaErrorInvalidValue, "dsc_xc_xq: shape / alignment");
    const int n = (k >> 4) * t;
    if (ns == 4) k_xq<4><<<(n + 127) / 128, 128, 0, (cudaStream_t) stream>>>(x, k, t, ldx, (uint8_t*) xq);
    else k_xq<3><<<(n + 127) / 128, 128, 0, (cudaStream_t) stream>>>(x, k, t, ldx, (uint8_t*) xq);
    CK(cudaGetLastError());
    return 0;
}

extern "C" uint64_t dsc_xc_xq_row_bytes(int32_t k, int32_t ns) { return xq_row_bytes(k, ns); }

// jobs: host array of {w (XC matrix), xq (T rows of xq_row_bytes), y}; mode 0 plain, 1 SwiGLU pairs (gate, up).
extern "C" int32_t dsc_xc_gemv_q(int32_t fmt, int32_t r, int32_t ns, int32_t mode, const void* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream) {
    { const int32_t e0 = dsc_xc_init(); if (e0) return e0; }
    if (nj < 1 || nj > DSC_MAX_JOBS || (k & 255) || k < 256 || rows < 1 || (mode == 1 && (nj & 1))) return dsc_fail_(cudaErrorInvalidValue, "dsc_xc_gemv_q: shape");
    XQJobs ja;
    const XQJob* jp = (const XQJob*) jobs;
    for (int i = 0; i < nj; ++i) {
        ja.j[i] = jp[i];
        if (!jp[i].w || !jp[i].xq || !jp[i].y || ((uintptr_t) jp[i].w & 15) || ((uintptr_t) jp[i].xq & 15) || ((uintptr_t) jp[i].y & 3))
            return dsc_fail_(cudaErrorInvalidValue, "dsc_xc_gemv_q: null or misaligned pointer (w, xq: 16 bytes; y: 4)");
    }
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e;
    switch (fmt) {
        case DSC_IQ1_M: e = xq_launch_f<DSC_IQ1_M>(r, ns, mode, t, ja, nj, rows, k, s); break;
        case DSC_IQ2_XXS: e = xq_launch_f<DSC_IQ2_XXS>(r, ns, mode, t, ja, nj, rows, k, s); break;
        case DSC_IQ2_XS: e = xq_launch_f<DSC_IQ2_XS>(r, ns, mode, t, ja, nj, rows, k, s); break;
        default: e = cudaErrorInvalidValue;
    }
    if (e != cudaSuccess) return dsc_fail_(e, "dsc_xc_gemv_q");
    return 0;
}

// ms per launch of `jpl` XC matrices taken in turn from a pool (xq computed before; not timed).
extern "C" int32_t dsc_xc_bench_q(int32_t fmt, int32_t r, int32_t ns, int32_t mode, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                                  int32_t rows, int32_t k, int32_t t, int32_t jpl, int32_t n_launch, const void* xq, float* y, double* out_ms) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    XQJob jobs[DSC_MAX_JOBS];
    long long next = 0;
    int32_t rc = 0;
    auto one = [&]() -> int32_t {
        for (int j = 0; j < jpl; ++j) {
            jobs[j].w = (const unsigned char*) pool + (uint64_t) (next % n_mats) * mat_bytes;
            jobs[j].xq = (const uint8_t*) xq;
            jobs[j].y = y + (size_t) j * t * rows;
            ++next;
        }
        return dsc_xc_gemv_q(fmt, r, ns, mode, jobs, jpl, rows, k, t, nullptr);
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

// =============================================================================================
// Staged variant: the CTA copies the XC bytes of its rows (both matrices of the job pair) into shared memory with
// cp.async (no registers hold bytes in flight), then decodes from shared memory. Tile = 8R rows of each matrix.
// =============================================================================================
static __device__ __forceinline__ void xcp16(void* dst, const void* src) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
static __device__ __forceinline__ void xcp4(void* dst, const void* src) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src));
}
// copy n bytes (src, dst 16-byte aligned when n >= 16; n even) cooperatively by the CTA
static __device__ __forceinline__ void xcopy(uint8_t* dst, const uint8_t* src, int n) {
    const int n16 = n >> 4;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) xcp16(dst + 16 * i, src + 16 * i);
    const int r0 = n16 << 4;
    const int n4 = (n - r0) >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) xcp4(dst + r0 + 4 * i, src + r0 + 4 * i);
    const int r1 = r0 + (n4 << 2);
    if (r1 < n && threadIdx.x == 0) *(unsigned short*) (dst + r1) = *(const unsigned short*) (src + r1);
}

template <int F> struct XQS;
template <> struct XQS<DSC_IQ1_M> {
    // bytes of a tile of n rows in shared memory
    __host__ __device__ static int tile_bytes(int n, int nb) { return n * nb * 56; }
    __device__ static void copy(uint8_t* S, const uint8_t* W, int rows, int nb, int r0, int n) { xcopy(S, W + (size_t) r0 * nb * 56, n * nb * 56); }
    __device__ __forceinline__ static XQF<DSC_IQ1_M>::Raw load(const uint8_t* S, int n, int nb, int lr, int b, int k) {
        const uint32_t* blk = (const uint32_t*) (S + (lr * nb + b) * 56);
        const int wi = (28 * k) >> 5;
        return XQF<DSC_IQ1_M>::Raw{blk[wi], blk[wi < 13 ? wi + 1 : 13]};
    }
};
template <> struct XQS<DSC_IQ2_XXS> {
    __host__ __device__ static int tile_bytes(int n, int nb) { return n * nb * 64 + ((n * nb * 2 + 15) & ~15); }
    __device__ static void copy(uint8_t* S, const uint8_t* W, int rows, int nb, int r0, int n) {
        xcopy(S, W + (size_t) r0 * nb * 64, n * nb * 64);
        xcopy(S + n * nb * 64, W + (size_t) rows * nb * 64 + (size_t) r0 * nb * 2, n * nb * 2);
    }
    __device__ __forceinline__ static XQF<DSC_IQ2_XXS>::Raw load(const uint8_t* S, int n, int nb, int lr, int b, int k) {
        const int bi = lr * nb + b;
        return XQF<DSC_IQ2_XXS>::Raw{((const uint32_t*) S)[bi * 16 + k], *(const unsigned short*) (S + n * nb * 64 + 2 * bi)};
    }
};
template <> struct XQS<DSC_IQ2_XS> {
    __host__ __device__ static int tile_bytes(int n, int nb) { return n * nb * 72 + ((n * nb * 2 + 15) & ~15); }
    __device__ static void copy(uint8_t* S, const uint8_t* W, int rows, int nb, int r0, int n) {
        const size_t nblk = (size_t) rows * nb;
        xcopy(S, W + (size_t) r0 * nb * 64, n * nb * 64);
        xcopy(S + n * nb * 64, W + nblk * 64 + (size_t) r0 * nb * 8, n * nb * 8);
        xcopy(S + n * nb * 72, W + nblk * 72 + (size_t) r0 * nb * 2, n * nb * 2);
    }
    __device__ __forceinline__ static XQF<DSC_IQ2_XS>::Raw load(const uint8_t* S, int n, int nb, int lr, int b, int k) {
        const int bi = lr * nb + b;
        return XQF<DSC_IQ2_XS>::Raw{((const uint32_t*) S)[bi * 16 + k], S[n * nb * 64 + bi * 8 + (k >> 1)], *(const unsigned short*) (S + n * nb * 72 + 2 * bi)};
    }
};

template <int F, int T, int R, int NS, int MODE>
__global__ void __launch_bounds__(256) k_xqs_gemv(XQJobs jobs, int nj, int rows, int K) {
    extern __shared__ __align__(16) uint8_t xsm[];
    using Fm = XQF<F>;
    using Sm = XQS<F>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane >> 4, k = lane & 15;
    const int nb = K >> 8;
    const int r0 = blockIdx.x * 8 * R;
    const int n = rows - r0 < 8 * R ? rows - r0 : 8 * R;
    const int tb = (Sm::tile_bytes(8 * R, nb) + 15) & ~15;
    // copy both matrices' tiles
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int jr = 2 * blockIdx.y + h;
        const int jj = jr < nj ? jr : nj - 1;
        Sm::copy(xsm + h * tb, (const uint8_t*) jobs.j[jj].w, rows, nb, r0, n);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int jraw = 2 * blockIdx.y + half;
    const int ji = jraw < nj ? jraw : nj - 1;
    const XQJob& jb = jobs.j[ji];
    const int lr0 = warp * R;
    if (lr0 >= n) return;
    const uint8_t* S = xsm + half * tb;
    const size_t xrb = xq_row_bytes(K, NS);
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    for (int b = 0; b < nb; ++b) {
        typename Fm::Raw raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = Sm::load(S, n, nb, lr0 + r < n ? lr0 + r : n - 1, b, k);
        uint4 xs[T][NS];
        float fac[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint8_t* xr = jb.xq + t * xrb;
#pragma unroll
            for (int s = 0; s < NS; ++s) xs[t][s] = __ldg((const uint4*) (xr + (size_t) b * NS * 256) + s * 16 + k);
            fac[t] = __ldg((const float*) (xr + (size_t) nb * NS * 256) + b * 16 + k);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t c[4];
            const float Sc = Fm::decode(raw[r], k, c);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t][r] = fmaf(Sc * fac[t], xdotq<NS>(c, xs[t]), acc[t][r]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[t][r];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            const int row = r0 + lr0 + r;
            if (MODE == 0) {
                if (k == 0 && jraw < nj && lr0 + r < n) jb.y[(size_t) t * rows + row] = v;
            } else {
                const float u = __shfl_down_sync(0xffffffffu, v, 16);
                if (lane == 0 && lr0 + r < n) jb.y[(size_t) t * rows + row] = v / (1.f + __expf(-v)) * u;
            }
        }
}

template <int F, int T, int NS, int MODE, int R>
static cudaError_t xqs_launch(const XQJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    const int nb = k >> 8;
    const int tb = (XQS<F>::tile_bytes(8 * R, nb) + 15) & ~15;
    const size_t smem = 2 * (size_t) tb;
    if (smem > 99 * 1024) return cudaErrorInvalidValue;
    static bool attr = false;
    if (!attr) {
        cudaError_t e = cudaFuncSetAttribute(k_xqs_gemv<F, T, R, NS, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        if (e != cudaSuccess) return e;
        attr = true;
    }
    k_xqs_gemv<F, T, R, NS, MODE><<<dim3((rows + 8 * R - 1) / (8 * R), (nj + 1) / 2), 256, smem, s>>>(ja, nj, rows, k);
    return cudaGetLastError();
}
