// XC kernels, mapping "h16": a half-warp per row slot, lane k (0..15) of a half decodes values 16k .. 16k+15 of every
// 256-block of its row (the 16 values share one sub-scale in IQ1_M / IQ2_XS, two lanes share one in IQ2_XXS).
// Byte -> float through the 2^23 trick: float(2^23 + byte) - (2^23 + bias), exact.
// Included from xc.cu (one translation unit: the derived tables are __device__ globals there).
#pragma once

static __device__ __forceinline__ uint32_t xld16(const uint8_t* p) { return __ldg((const unsigned short*) p); }
static __device__ __forceinline__ uint32_t xld8(const uint8_t* p) { return __ldg(p); }

// Signed byte values from magnitude bytes g (< 128) and byte masks m (0x00 / 0xFF): byte = 128 + (m ? -g : g).
static __device__ __forceinline__ uint32_t xsignbias(uint32_t g, uint32_t m) { return (g ^ m ^ 0x80808080u) + (m & 0x01010101u); }

template <int F> struct H16;

// ---- IQ1_M on GGUF bytes: qs u8[32] @0, qh u8[16] @32, scales u16[4] @48 ----
template <> struct H16<DSC_IQ1_M> {
    static constexpr int BYTES = 56;
    struct Raw { uint32_t q16, qh; uint2 h; };
    __device__ __forceinline__ static Raw load(const uint8_t* bp, int k) {
        Raw r;
        r.q16 = xld16(bp + 2 * k);
        r.qh = xld8(bp + 32 + k);
        r.h = __ldg((const uint2*) (bp + 48));
        return r;
    }
    __device__ __forceinline__ static float scale(const Raw& r, int k) {
        const uint32_t x = r.h.x, y = r.h.y;
        const uint32_t d16 = ((x >> 12) & 0xf) | ((x >> 24) & 0xf0) | ((y >> 4) & 0xf00) | ((y >> 16) & 0xf000);
        const unsigned long long h64 = ((unsigned long long) y << 32) | x;
        const uint32_t s = (uint32_t) (h64 >> (16 * (k >> 2) + 3 * (k & 3))) & 7;
        return xh2f(d16) * (float) (2 * s + 1) * 0.125f;
    }
    static constexpr float BIAS = 8388617.f;  // 2^23 + 9
    __device__ __forceinline__ static void codes(const Raw& r, int k, int h, uint32_t& lo, uint32_t& hi) {
        const uint32_t code = h == 0 ? ((r.q16 & 0xff) | ((r.qh & 0xf) << 8)) : ((r.q16 >> 8) | ((r.qh >> 4) << 8));
        const unsigned long long e = __ldg(xct_iq1m_c + code);
        lo = (uint32_t) e;
        hi = (uint32_t) (e >> 32);
    }
};

// ---- IQ2_XXS on GGUF bytes: d f16 @0, per 32-value group ib: 4 grid bytes @2+8ib, u32 (4 x 7 sign bits, 4-bit scale) @6+8ib ----
template <> struct H16<DSC_IQ2_XXS> {
    static constexpr int BYTES = 66;
    struct Raw { uint32_t d16, i2, a1; };
    __device__ __forceinline__ static Raw load(const uint8_t* bp, int k) {
        const int ib = k >> 1;
        Raw r;
        r.d16 = xld16(bp);
        r.i2 = xld16(bp + 2 + 8 * ib + 2 * (k & 1));
        r.a1 = xld16(bp + 6 + 8 * ib) | (xld16(bp + 8 + 8 * ib) << 16);
        return r;
    }
    __device__ __forceinline__ static float scale(const Raw& r, int) { return xh2f(r.d16) * (0.5f + (float) (r.a1 >> 28)) * 0.25f; }
    static constexpr float BIAS = 8388736.f;  // 2^23 + 128
    __device__ __forceinline__ static void codes(const Raw& r, int k, int h, uint32_t& lo, uint32_t& hi) {
        const int l = 2 * (k & 1) + h;
        const unsigned long long g = __ldg(dsq_iq2xxs_grid + ((r.i2 >> (8 * h)) & 0xff));
        const unsigned long long m = __ldg(xct_sgn + ((r.a1 >> (7 * l)) & 127));
        lo = xsignbias((uint32_t) g, (uint32_t) m);
        hi = xsignbias((uint32_t) (g >> 32), (uint32_t) (m >> 32));
    }
};

// ---- IQ2_XS on GGUF bytes: d f16 @0, qs u16[32] @2 (9-bit grid index | 7-bit sign index), scales u8[8] @66 ----
template <> struct H16<DSC_IQ2_XS> {
    static constexpr int BYTES = 74;
    struct Raw { uint32_t d16, q0, q1, sb; };
    __device__ __forceinline__ static Raw load(const uint8_t* bp, int k) {
        const int ib = k >> 1;
        Raw r;
        r.d16 = xld16(bp);
        r.q0 = xld16(bp + 2 + 2 * (4 * ib + 2 * (k & 1)));
        r.q1 = xld16(bp + 4 + 2 * (4 * ib + 2 * (k & 1)));
        r.sb = xld8(bp + 66 + ib);
        return r;
    }
    __device__ __forceinline__ static float scale(const Raw& r, int k) {
        const uint32_t nib = (k & 1) ? (r.sb >> 4) : (r.sb & 15);
        return xh2f(r.d16) * (0.5f + (float) nib) * 0.25f;
    }
    static constexpr float BIAS = 8388736.f;
    __device__ __forceinline__ static void codes(const Raw& r, int, int h, uint32_t& lo, uint32_t& hi) {
        const uint32_t q = h ? r.q1 : r.q0;
        const unsigned long long g = __ldg(dsq_iq2xs_grid + (q & 511));
        const unsigned long long m = __ldg(xct_sgn + (q >> 9));
        lo = xsignbias((uint32_t) g, (uint32_t) m);
        hi = xsignbias((uint32_t) (g >> 32), (uint32_t) (m >> 32));
    }
};

// 8 weights from two code words: w_j = float(2^23 + byte j) - BIAS
template <int T>
static __device__ __forceinline__ void xdot8(float (&a)[T], uint32_t lo, uint32_t hi, float bias, const float4 (&xv)[T][4], int h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float w = xmagic(j < 4 ? lo : hi, j & 3) - bias;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 q = xv[t][2 * h + (j >> 2)];
            const float xx = (j & 3) == 0 ? q.x : (j & 3) == 1 ? q.y : (j & 3) == 2 ? q.z : q.w;
            a[t] = fmaf(w, xx, a[t]);
        }
    }
}

// Half-warp per row slot on GGUF bytes in place. blockIdx.y = job pair: half 0 runs job 2p, half 1 job 2p + 1.
template <int F, int T, int R>
__global__ void __launch_bounds__(256) k_h16_gguf(XJobs jobs, int nj, int rows, int K) {
    using Fm = H16<F>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane >> 4, k = lane & 15;
    const int jraw = 2 * blockIdx.y + half;
    const int ji = jraw < nj ? jraw : nj - 1;
    const DscGemvJob& jb = jobs.j[ji];
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * Fm::BYTES;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    for (int b = 0; b < nb; ++b) {
        float4 xv[T][4];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xp = (const float4*) (jb.x + (size_t) t * K + b * 256 + 16 * k);
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[t][i] = __ldg(xp + i);
        }
        typename Fm::Raw raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < rows ? row0 + r : rows - 1;
            raw[r] = Fm::load(W + row * rb + (size_t) b * Fm::BYTES, k);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a[T];
#pragma unroll
            for (int t = 0; t < T; ++t) a[t] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t lo, hi;
                Fm::codes(raw[r], k, h, lo, hi);
                xdot8<T>(a, lo, hi, Fm::BIAS, xv, h);
            }
            const float S = Fm::scale(raw[r], k);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t][r] = fmaf(S, a[t], acc[t][r]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[t][r];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (k == 0 && jraw < nj && row0 + r < rows) jb.y[(size_t) t * rows + row0 + r] = v;
        }
}

template <int F, int T>
static cudaError_t h16_launch_r(int r, const XJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    const int gy = (nj + 1) / 2;
    if (r == 1) k_h16_gguf<F, T, 1><<<dim3((rows + 7) / 8, gy), 256, 0, s>>>(ja, nj, rows, k);
    else if (r == 2) k_h16_gguf<F, T, 2><<<dim3((rows + 15) / 16, gy), 256, 0, s>>>(ja, nj, rows, k);
    else if (r == 4) k_h16_gguf<F, T, 4><<<dim3((rows + 31) / 32, gy), 256, 0, s>>>(ja, nj, rows, k);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

template <int F>
static cudaError_t h16_launch_t(int r, int t, const XJobs& ja, int nj, int rows, int k, cudaStream_t s) {
    switch (t) {
        case 1: return h16_launch_r<F, 1>(r, ja, nj, rows, k, s);
        case 2: return h16_launch_r<F, 2>(r, ja, nj, rows, k, s);
        case 4: return h16_launch_r<F, 4>(r, ja, nj, rows, k, s);
        default: return cudaErrorInvalidValue;
    }
}

// GEMV with the h16 mapping on GGUF bytes in place (same contract as dsc_gemv; T in {1, 2, 4}; r = rows per half-warp 1/2/4).
extern "C" int32_t dsc_xc_gemv_gguf(int32_t fmt, int32_t r, const DscGemvJob* jobs, int32_t nj, int32_t rows, int32_t k, int32_t t, void* stream) {
    { const int32_t e0 = dsc_xc_init(); if (e0) return e0; }
    if (nj < 1 || nj > DSC_MAX_JOBS || (k & 255) || rows < 1) return dsc_fail_(cudaErrorInvalidValue, "dsc_xc_gemv_gguf: shape");
    XJobs ja;
    for (int i = 0; i < nj; ++i) ja.j[i] = jobs[i];
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e;
    switch (fmt) {
        case DSC_IQ1_M: e = h16_launch_t<DSC_IQ1_M>(r, t, ja, nj, rows, k, s); break;
        case DSC_IQ2_XXS: e = h16_launch_t<DSC_IQ2_XXS>(r, t, ja, nj, rows, k, s); break;
        case DSC_IQ2_XS: e = h16_launch_t<DSC_IQ2_XS>(r, t, ja, nj, rows, k, s); break;
        default: e = cudaErrorInvalidValue;
    }
    if (e != cudaSuccess) return dsc_fail_(e, "dsc_xc_gemv_gguf");
    return 0;
}
