// Fused decode GEMV: y = W x straight from the quantised bytes in VRAM, for T input vectors at once.
// Formats: IQ1_M, IQ2_XXS, IQ2_XS, Q4_K, Q5_K (the per-value
// arithmetic follows ggml's dequantize_row_* in the same f32 operation order as ds-quant).
// Activations and accumulation are f32. Tables: OUT_DIR/dsq_tables.inc, generated from ds-quant.
#include "dsc.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

// Rows are only 2-byte aligned (e.g. IQ2_XXS down rows are 594 bytes), so the IQ decoders read u16.
// Weight byte loads. In the staged kernel the same code reads a shared-memory copy (SMEM = true).
template <bool SMEM = false>
__device__ __forceinline__ uint32_t ld8(const uint8_t* p) {
    if constexpr (SMEM) return *p;
    else return __ldg(p);
}
template <bool SMEM = false>
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
    if constexpr (SMEM) return *(const unsigned short*) p;
    else return __ldg((const unsigned short*) p);
}
template <bool SMEM = false>
__device__ __forceinline__ uint32_t ld32h(const uint8_t* p) { return ld16<SMEM>(p) | (ld16<SMEM>(p + 2) << 16); }
__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }

// ggml ksigns_iq2xs[i] = i | (parity(i) << 7): computed instead of a table load.
__device__ __forceinline__ uint32_t ksigns(uint32_t i) { return i | ((__popc(i) & 1) << 7); }
__device__ __forceinline__ unsigned long long tld(const unsigned long long* t, uint32_t i) { return __ldg(t + i); }

// Every format: load(b, g) reads the raw bytes lane-group g (8 values) of block b needs into
// registers; decode(raw, g, w) turns them into 8 weights. The split lets the kernels issue the
// loads of the next block before decoding the current one. Byte -> float conversions go through
// 32-bit integers: a u64 -> float conversion compiles to the slow I2F.U64 and an int8 cast to
// I2F.S8 (measured: IQ2_XXS kernel 2.3x slower, IQ1_M 1.3x slower).
// Byte k of x, sign-extended, in one PRMT (sign-replicate mode; __byte_perm ignores selector bit 3).
__device__ __forceinline__ int sext_byte(uint32_t x, int k) {
    const uint32_t sel = (uint32_t) k | (((uint32_t) k | 8) * 0x1110);
    int r;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(r) : "r"(x), "r"(sel));
    return r;
}

template <int F> struct Fmt;

// IQ2_XXS: d f16 @0, qs u16[32] @2. Group g (8 values) = sub-group l of 32-value group ib.
template <> struct Fmt<DSC_IQ2_XXS> {
    static constexpr int BYTES = 66;
    struct Raw { uint32_t d16, gi, a1; };
    template <bool SM = false>
    __device__ __forceinline__ static Raw load(const uint8_t* b, int g) {
        const uint8_t* q = b + 2 + 8 * (g >> 2);
        return Raw{ld16<SM>(b), ld8<SM>(q + (g & 3)), ld32h<SM>(q + 4)};
    }
    static constexpr bool SCALED = true;
    // w[j] = S * c[j] with c[j] = +-grid byte (an integer), S = db: the same single rounding as ggml's db*grid*sign.
    __device__ __forceinline__ static float decode(const Raw& r, int g, float (&c)[8]) {
        const int l = g & 3;
        const float db = h2f(r.d16) * (0.5f + (float) (r.a1 >> 28)) * 0.25f;
        const uint32_t signs = ksigns((r.a1 >> (7 * l)) & 127);
        const unsigned long long grid = tld(dsq_iq2xxs_grid, r.gi);
        const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = (float) __byte_perm(j < 4 ? glo : ghi, 0, 0x4440 | (j & 3));
            c[j] = __int_as_float(__float_as_int(v) ^ (((signs >> j) & 1) << 31));
        }
        return db;
    }
};

// IQ2_XS: d f16 @0, qs u16[32] @2 (9-bit grid index + 7-bit sign index), scales u8[8] @66.
template <> struct Fmt<DSC_IQ2_XS> {
    static constexpr int BYTES = 74;
    struct Raw { uint32_t d16, q, s; };
    template <bool SM = false>
    __device__ __forceinline__ static Raw load(const uint8_t* b, int g) {
        return Raw{ld16<SM>(b), ld16<SM>(b + 2 + 2 * g), ld8<SM>(b + 66 + (g >> 2))};
    }
    static constexpr bool SCALED = true;
    __device__ __forceinline__ static float decode(const Raw& r, int g, float (&c)[8]) {
        const int l = g & 3;
        const uint32_t nib = l < 2 ? (r.s & 15) : (r.s >> 4);
        const float db = h2f(r.d16) * (0.5f + (float) nib) * 0.25f;
        const uint32_t signs = ksigns(r.q >> 9);
        const unsigned long long grid = tld(dsq_iq2xs_grid, r.q & 511);
        const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = (float) __byte_perm(j < 4 ? glo : ghi, 0, 0x4440 | (j & 3));
            c[j] = __int_as_float(__float_as_int(v) ^ (((signs >> j) & 1) << 31));
        }
        return db;
    }
};

// IQ1_M: qs u8[32] @0, qh u8[16] @32, scales u16[4] @48 (f16 super-scale in the top nibbles).
template <> struct Fmt<DSC_IQ1_M> {
    static constexpr int BYTES = 56;
    struct Raw { uint32_t s01, s23, qs, qh; };
    template <bool SM = false>
    __device__ __forceinline__ static Raw load(const uint8_t* b, int g) {
        const int ib = g >> 2, l = g & 3;
        // one 8-byte load for the four scale words: IQ1_M blocks are 56 bytes, so they are 8-byte aligned
        // whenever the matrix is (rows are nb * 56 bytes); halves the load instructions per lane
        uint2 sc;
        if constexpr (SM) sc = *(const uint2*) (b + 48);
        else sc = __ldg((const uint2*) (b + 48));
        return Raw{sc.x, sc.y, ld8<SM>(b + 4 * ib + l), ld8<SM>(b + 32 + 2 * ib + (l >> 1))};
    }
    static constexpr bool SCALED = true;
    // w = dl * (g + delta) = (dl / 8) * (8g +- 1): integer codes, S = dl * 0.125 (exact), same single rounding.
    __device__ __forceinline__ static float decode(const Raw& r, int g, float (&c)[8]) {
        const uint32_t s0 = r.s01 & 0xffff, s1 = r.s01 >> 16, s2 = r.s23 & 0xffff, s3 = r.s23 >> 16;
        const uint32_t d16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        const float d = h2f(d16);
        const int ib = g >> 2, l = g & 3;
        const uint32_t idx = r.qs | ((l & 1) ? ((r.qh << 4) & 0x700) : ((r.qh << 8) & 0x700));
        const bool neg = (l & 1) ? (r.qh & 0x80) : (r.qh & 0x08);
        const int one = neg ? -1 : 1;
        const uint32_t sc = (ib >> 1) == 0 ? s0 : (ib >> 1) == 1 ? s1 : (ib >> 1) == 2 ? s2 : s3;
        const int sh = 6 * (ib & 1) + ((l >> 1) ? 3 : 0);
        const float dl = d * (float) (2 * (int) ((sc >> sh) & 7) + 1);
        const unsigned long long grid = tld(dsq_iq1s_grid, idx);
        const uint32_t glo = (uint32_t) grid, ghi = (uint32_t) (grid >> 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gv = sext_byte(j < 4 ? glo : ghi, j & 3);
            c[j] = (float) (gv * 8 + one);
        }
        return dl * 0.125f;
    }
};

// Decodes 8 values: weight j = return value * w[j] (formats with SCALED) or w[j] (others).
template <int F, bool SM = false>
__device__ __forceinline__ float dec8(const uint8_t* b, int g, float (&w)[8]) {
    return Fmt<F>::decode(Fmt<F>::template load<SM>(b, g), g, w);
}

struct JobsArg {
    DscGemvJob j[DSC_MAX_JOBS];
};
// the same jobs read from DEVICE memory (written by a kernel earlier in the stream / graph). The kernels below are
// templates on the job source; with the default JobsArg they are the code they were before.
struct JobsDev {
    const DscGemvJob* j;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// rows x k: the matrices. The first t of the kernel's T rows of x are used; row t of x starts at x + t * xs, row t of y at y + t * ys.
struct Shape {
    int rows, k, t, xs, ys;
};

// acc[t][r] += sum_j weight[r][j] * x[t][off + j]; weight = sc[r] * w[r][j] when SCALED. ALL: x has T rows; without that, picking a row that is there for
// each t costs a fifth of the time at T = 8 and 16.
template <int T, int R, bool SCALED, bool ALL = false>
__device__ __forceinline__ void dot8(float (&acc)[T][R], const float (&w)[R][8], const float (&sc)[R], const float* __restrict__ x, const Shape& S, int off) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* xp = (const float4*) (x + (size_t) (ALL || t < S.t ? t : 0) * S.xs + off);
        const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = SCALED ? 0.f : acc[t][r];
            a = fmaf(w[r][0], x0.x, a); a = fmaf(w[r][1], x0.y, a); a = fmaf(w[r][2], x0.z, a); a = fmaf(w[r][3], x0.w, a);
            a = fmaf(w[r][4], x1.x, a); a = fmaf(w[r][5], x1.y, a); a = fmaf(w[r][6], x1.z, a); a = fmaf(w[r][7], x1.w, a);
            acc[t][r] = SCALED ? fmaf(sc[r], a, acc[t][r]) : a;
        }
    }
}

template <int T, int R>
__device__ __forceinline__ void finish(float (&acc)[T][R], const DscGemvJob& jb, int row0, const Shape& S, int lane) {
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = warp_sum(acc[t][r]);
            if (lane == 0 && row0 + r < S.rows && t < S.t) jb.y[(size_t) t * S.ys + row0 + r] = v;
        }
}

// ---------------------------------------------------------------- Q5_K, Q4_K
// 256 values in 176 bytes (16-byte aligned): d, dmin (f16), 12 bytes of scales, 32 bytes of high bits, 128 bytes of nibbles; Q4_K is the
// same without the high bits, 144 bytes. A lane takes 8 values of a block (H = 1, "lane8") or these and the 8 that lie 128 further on
// (H = 2, "lane16": both need the same high-bit bytes, and the two halves of the warp take a block each). A weight is d1 (32 + q) + c, with
// 16 for 32 in Q4_K: 32 + q is a float whose upper bytes are the code's bits, so one byte permutation makes it and one multiply-add scales it.
template <int F> constexpr int QK_BYTES = F == DSC_Q5_K ? 176 : 144;
template <int F, int H> struct Qk { uint4 h; uint2 hi, lo[H]; };
template <int F, int H>
__device__ __forceinline__ Qk<F, H> qk_load(const uint8_t* b, int g) {
    Qk<F, H> r;
    r.h = __ldg((const uint4*) b);
    if constexpr (F == DSC_Q5_K) r.hi = __ldg((const uint2*) (b + 16 + (g & 3) * 8));
#pragma unroll
    for (int i = 0; i < H; ++i) r.lo[i] = __ldg((const uint2*) (b + QK_BYTES<F> - 128 + 32 * (g >> 3) + 64 * i + (g & 3) * 8));
    return r;
}
// s * v for v < 128, exact for a scale s of 11 bits.
__device__ __forceinline__ float times(float s, uint32_t v) { return fmaf(s, __uint_as_float(0x43000000u | (v << 16)), -128.f * s); }
// The 8 values of group g (values 8 g .. 8 g + 7), which lie in sub-block g / 4 with its own scale and offset.
template <int F>
__device__ __forceinline__ void qk_values(const uint4& h, const uint2& hi, const uint2& lo, int g, float (&w)[8]) {
    const int j = g >> 2;
    const uint32_t s = 8 * (j & 3), y = h.y >> s, z = h.z >> s, v = h.w >> s;
    const uint32_t sc = j < 4 ? y & 63 : (v & 15) | ((y >> 2) & 48), m = j < 4 ? z & 63 : ((v >> 4) & 15) | ((z >> 2) & 48);
    const float d1 = times(h2f(h.x & 0xffff), sc), c = -fmaf(F == DSC_Q5_K ? 32.f : 16.f, d1, times(h2f(h.x >> 16), m));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t l = i ? lo.y : lo.x;
        uint32_t q;
        if constexpr (F == DSC_Q5_K) {
            const uint32_t b = i ? hi.y : hi.x;
            q = ((j & 1 ? l >> 2 : l << 2) & 0x3c3c3c3cu) | (__funnelshift_l(b, b, (6 - j) & 31) & 0x40404040u);
        } else {
            q = ((j & 1 ? l >> 1 : l << 3) & 0x78787878u) | 0x80808080u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) w[4 * i + k] = fmaf(d1, __uint_as_float(__byte_perm(q, F == DSC_Q5_K ? 0x42000000u : 0x41000000u, 0x7044u | (k << 8))), c);
    }
}
// A warp takes R rows. AHEAD: the bytes of the next step are on their way while a step is computed.
template <int F, int T, int R, int H, bool AHEAD, class Jobs>
__global__ void __launch_bounds__(256) k_gemv_qk(Jobs jobs, Shape S) {
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= S.rows) return;
    const int nb = S.k >> 8, g0 = H == 1 ? lane : lane & 15, first = H == 1 ? 0 : lane >> 4;
    const size_t rb = (size_t) nb * QK_BYTES<F>;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    if (first < nb) {
        const uint8_t* p[R];
        Qk<F, H> now[R], next[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            p[r] = (const uint8_t*) jb.w + (row0 + r < S.rows ? row0 + r : S.rows - 1) * rb;  // a row past the end: the last one again, not stored
            now[r] = qk_load<F, H>(p[r] + first * QK_BYTES<F>, g0);
        }
        for (int b = first; b < nb; b += H) {
            const bool more = b + H < nb;
            if (AHEAD && more)
#pragma unroll
                for (int r = 0; r < R; ++r) next[r] = qk_load<F, H>(p[r] + (size_t) (b + H) * QK_BYTES<F>, g0);
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const int g = g0 + 16 * h;
                float w[R][8], sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) qk_values<F>(now[r].h, now[r].hi, now[r].lo[h], g, w[r]);
                dot8<T, R, false>(acc, w, sc, jb.x, S, b * 256 + g * 8);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (AHEAD) now[r] = next[r];
                else if (more) now[r] = qk_load<F, H>(p[r] + (size_t) (b + H) * QK_BYTES<F>, g0);
            }
        }
    }
    finish<T, R>(acc, jb, row0, S, lane);
}
template <int F, int T, class J>
static cudaError_t launch_qk(int variant, const J& ja, int njobs, const Shape& S, cudaStream_t s) {
    const dim3 grid((S.rows + (8 << variant % 3) - 1) / (8 << variant % 3), njobs);
    switch (variant) {
        case 0: k_gemv_qk<F, T, 1, 1, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 1: k_gemv_qk<F, T, 2, 1, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 2: k_gemv_qk<F, T, 4, 1, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 3: k_gemv_qk<F, T, 1, 2, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 4: k_gemv_qk<F, T, 2, 2, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 5: k_gemv_qk<F, T, 4, 2, false, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 6: k_gemv_qk<F, T, 1, 2, true, J><<<grid, 256, 0, s>>>(ja, S); break;
        case 7: k_gemv_qk<F, T, 2, 2, true, J><<<grid, 256, 0, s>>>(ja, S); break;
        default: k_gemv_qk<F, T, 4, 2, true, J><<<grid, 256, 0, s>>>(ja, S);
    }
    return cudaGetLastError();
}

// Mapping "lane8": warp = R rows; per step the warp covers one 256-value block of each row,
// lane l decodes values 8l .. 8l+7 of it.
template <int F, int T, int R, bool ALL, class Jobs = JobsArg>
__global__ void __launch_bounds__(256) k_gemv_lane8(Jobs jobs, Shape S) {
    const int rows = S.rows, K = S.k;
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * Fmt<F>::BYTES;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    for (int b = 0; b < nb; ++b) {
        float w[R][8], sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < rows ? row0 + r : rows - 1;  // duplicate a valid row; result not stored
            sc[r] = dec8<F>(W + row * rb + (size_t) b * Fmt<F>::BYTES, lane, w[r]);
        }
        dot8<T, R, Fmt<F>::SCALED, ALL>(acc, w, sc, jb.x, S, b * 256 + lane * 8);
    }
    finish<T, R>(acc, jb, row0, S, lane);
}

// Mapping "lane16": warp = R rows; per step the warp covers two blocks (one per half-warp); lane l
// of a half decodes groups l and l + 16 (values 8l .. 8l+7 and 128+8l .. 128+8l+7), so the per-block
// scale work is shared by 16 values and x reads stay contiguous across the half-warp.
template <int F, int T, int R, class Jobs = JobsArg>
__global__ void __launch_bounds__(256) k_gemv_lane16(Jobs jobs, Shape S) {
    const int rows = S.rows, K = S.k;
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * Fmt<F>::BYTES;
    const uint8_t* W = (const uint8_t*) jb.w;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    const int g0 = lane & 15;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        const int b = b0 + (lane >> 4);
        const bool live = b < nb;
        const int bb = live ? b : nb - 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = g0 + 16 * h;
            float w[R][8], sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r < rows ? row0 + r : rows - 1;
                sc[r] = dec8<F>(W + row * rb + (size_t) bb * Fmt<F>::BYTES, g, w[r]);
                if (!live) {
                    sc[r] = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[r][j] = 0.f;
                }
            }
            dot8<T, R, Fmt<F>::SCALED>(acc, w, sc, jb.x, S, bb * 256 + g * 8);
        }
    }
    finish<T, R>(acc, jb, row0, S, lane);
}

// Mapping "staged": the CTA's 8R rows are one contiguous byte range (rows are packed), copied to
// shared memory with 16-byte loads, then decoded as in lane8 from shared memory. The tiny per-lane
// u8/u16 loads of lane8 (1-2 bytes per load instruction) become 16 bytes per load instruction.
template <int F, int T, int R, bool ALL, class Jobs = JobsArg>
__global__ void __launch_bounds__(256) k_gemv_staged(Jobs jobs, Shape S) {
    const int rows = S.rows, K = S.k;
    extern __shared__ uint4 sbuf[];
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 8;
    const size_t rb = (size_t) nb * Fmt<F>::BYTES;
    const int crow0 = blockIdx.x * 8 * R;
    const int crows = rows - crow0 < 8 * R ? rows - crow0 : 8 * R;
    const uintptr_t g0 = (uintptr_t) jb.w + (size_t) crow0 * rb;
    const uintptr_t g1 = g0 + (size_t) crows * rb;
    const uintptr_t a0 = g0 & ~(uintptr_t) 15;
    // Copy exactly [g0, g1): the 16-byte aligned interior with uint4 loads, the (at most 15-byte) head and tail bytewise.
    // (Rounding the range out to 16 bytes read up to 15 bytes outside the matrix: compute-sanitizer flagged it when the
    // matrix ends at the end of its allocation.) The copy sits at the same offset modulo 16 as in global memory.
    uintptr_t lo = (g0 + 15) & ~(uintptr_t) 15, hi = g1 & ~(uintptr_t) 15;
    if (hi < lo) lo = hi = g1;  // the whole range lies inside one 16-byte line: all bytewise
    uint8_t* sb = (uint8_t*) sbuf;
    const int n_int = (int) ((hi - lo) >> 4);
    const uint4* src = (const uint4*) lo;
    uint4* dst = sbuf + ((lo - a0) >> 4);
    for (int i = threadIdx.x; i < n_int; i += 256) dst[i] = __ldg(src + i);
    for (int i = threadIdx.x; i < (int) (lo - g0); i += 256) sb[g0 - a0 + i] = __ldg((const uint8_t*) g0 + i);
    for (int i = threadIdx.x; i < (int) (g1 - hi); i += 256) sb[hi - a0 + i] = __ldg((const uint8_t*) hi + i);
    __syncthreads();
    const uint8_t* rowsp = (const uint8_t*) sbuf + (g0 - a0);
    const int lrow0 = warp * R;
    if (lrow0 >= crows) return;
    float acc[T][R];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    for (int b = 0; b < nb; ++b) {
        float w[R][8], sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int lr = lrow0 + r < crows ? lrow0 + r : crows - 1;
            sc[r] = dec8<F, true>(rowsp + lr * rb + (size_t) b * Fmt<F>::BYTES, lane, w[r]);
        }
        dot8<T, R, Fmt<F>::SCALED, ALL>(acc, w, sc, jb.x, S, b * 256 + lane * 8);
    }
    finish<T, R>(acc, jb, crow0 + lrow0, S, lane);
}

template <int F, int T, int R, class J = JobsArg, bool ALL = false>
static cudaError_t launch_r(int map, const J& ja, int njobs, const Shape& S, cudaStream_t s) {
    if constexpr (T >= 8 && !ALL)
        if (S.t == T) return launch_r<F, T, R, J, true>(map, ja, njobs, S, s);
    const int gx = (S.rows + 8 * R - 1) / (8 * R);
    dim3 grid(gx, njobs);
    if (map == 0) k_gemv_lane8<F, T, R, ALL, J><<<grid, 256, 0, s>>>(ja, S);
    else if (map == 1) k_gemv_lane16<F, T, R, J><<<grid, 256, 0, s>>>(ja, S);
    else {
        const size_t smem = (size_t) 8 * R * (S.k / 256) * Fmt<F>::BYTES + 32;
        if (smem > 96 * 1024) {  // too many rows for shared memory: plain lane8
            k_gemv_lane8<F, T, R, ALL, J><<<grid, 256, 0, s>>>(ja, S);
            return cudaGetLastError();
        }
        if (smem > 48 * 1024) {
            cudaError_t e = cudaFuncSetAttribute(k_gemv_staged<F, T, R, ALL, J>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            if (e != cudaSuccess) return e;
        }
        k_gemv_staged<F, T, R, ALL, J><<<grid, 256, smem, s>>>(ja, S);
    }
    return cudaGetLastError();
}

template <int F, int T, class J = JobsArg>
static cudaError_t launch_t(int variant, const J& ja, int njobs, const Shape& S, cudaStream_t s) {
    const int map = variant / 3, ri = variant % 3;
    if (ri == 0) return launch_r<F, T, 1, J>(map, ja, njobs, S, s);
    if (ri == 1) return launch_r<F, T, 2, J>(map, ja, njobs, S, s);
    return launch_r<F, T, 4, J>(map, ja, njobs, S, s);
}

template <int F>
static cudaError_t launch_f(int variant, int t, const JobsArg& ja, int njobs, const Shape& S, cudaStream_t s) {
    switch (t) {
        case 1: return launch_t<F, 1>(variant, ja, njobs, S, s);
        case 2: return launch_t<F, 2>(variant, ja, njobs, S, s);
        case 4: return launch_t<F, 4>(variant, ja, njobs, S, s);
        case 8: return launch_t<F, 8>(variant, ja, njobs, S, s);
        case 16: return launch_t<F, 16>(variant, ja, njobs, S, s);
        default: return cudaErrorInvalidValue;
    }
}
template <int F>
static cudaError_t launch_fk(int variant, int t, const JobsArg& ja, int njobs, const Shape& S, cudaStream_t s) {
    switch (t) {
        case 1: return launch_qk<F, 1>(variant, ja, njobs, S, s);
        case 2: return launch_qk<F, 2>(variant, ja, njobs, S, s);
        case 4: return launch_qk<F, 4>(variant, ja, njobs, S, s);
        case 5: return F == DSC_Q5_K ? launch_qk<DSC_Q5_K, 5>(variant, ja, njobs, S, s) : cudaErrorInvalidValue;  // the drafter's block over the output matrix
        case 8: return launch_qk<F, 8>(variant, ja, njobs, S, s);
        case 16: return launch_qk<F, 16>(variant, ja, njobs, S, s);
        default: return cudaErrorInvalidValue;
    }
}
template <>
cudaError_t launch_f<DSC_Q5_K>(int variant, int t, const JobsArg& ja, int njobs, const Shape& S, cudaStream_t s) { return launch_fk<DSC_Q5_K>(variant, t, ja, njobs, S, s); }
template <>
cudaError_t launch_f<DSC_Q4_K>(int variant, int t, const JobsArg& ja, int njobs, const Shape& S, cudaStream_t s) { return launch_fk<DSC_Q4_K>(variant, t, ja, njobs, S, s); }

// Best variant per (format, K, T), from `dsrs bench-gemv` on the RTX 5090 (whole matrices), 5080 and 5070 Ti (halves of them); 2026-12-22,
// (measured).
// Override with the environment variable DSRS_GEMV_VARIANT=<0..8>.
extern "C" int32_t dsc_gemv_pick(int32_t fmt, int32_t rows, int32_t k, int32_t t) {
    static int forced = -2;
    if (forced == -2) {
        const char* e = getenv("DSRS_GEMV_VARIANT");
        forced = e ? atoi(e) : -1;
        if (forced >= DSC_GEMV_VARIANTS) forced = -1;
    }
    if (forced >= 0) return forced;
    // lane16 adds up in another order than the two others, so a shape has one of them for every t: a row's result must not depend on how
    // many rows a window has
    if (fmt == DSC_Q5_K || fmt == DSC_Q4_K) {
        if (k <= 2560 && t <= 2) return fmt == DSC_Q5_K ? k > 1280 : t == 2 && k <= 1280;  // lane8 R1 or R2
        if (k <= 2560) return t <= 4 ? 1 : 2;                                      // lane8 R2, R4
        return t == 1 ? (rows <= 2560 && k > 4096 ? 4 : 3) : t == 2 ? 4 : 8;       // lane16 R1 or R2, R2, "ahead" R4
    }
    // the same choice was best (or within ~5%) for both shapes of an expert's matrices
    if (t <= 2) return 1;                        // lane8 R2
    if (t == 4) return 2;                        // lane8 R4
    return 8;                                    // staged R4
}

// dsc_gemv with the job array in device memory. One launch, so T = 1 or 2 only; the pointers inside the jobs are not
// checked here (the code that writes them must keep dsc_gemv's alignment rules).
template <int F>
static cudaError_t launch_dev(int variant, const JobsDev& ja, int njobs, const Shape& S, cudaStream_t s) {
    if (S.t == 1) return launch_t<F, 1, JobsDev>(variant, ja, njobs, S, s);
    return launch_t<F, 2, JobsDev>(variant, ja, njobs, S, s);
}
template <>
cudaError_t launch_dev<DSC_Q5_K>(int variant, const JobsDev& ja, int njobs, const Shape& S, cudaStream_t s) {
    return S.t == 1 ? launch_qk<DSC_Q5_K, 1>(variant, ja, njobs, S, s) : launch_qk<DSC_Q5_K, 2>(variant, ja, njobs, S, s);
}
template <>
cudaError_t launch_dev<DSC_Q4_K>(int variant, const JobsDev& ja, int njobs, const Shape& S, cudaStream_t s) {
    return S.t == 1 ? launch_qk<DSC_Q4_K, 1>(variant, ja, njobs, S, s) : launch_qk<DSC_Q4_K, 2>(variant, ja, njobs, S, s);
}

extern "C" int32_t dsc_gemv_dev(int32_t fmt, int32_t variant, const DscGemvJob* dev_jobs, int32_t njobs, int32_t rows,
                                int32_t k, int32_t t, void* stream) {
    if (!dev_jobs || njobs < 1 || (k & 255) || k < 256 || rows < 1 || t < 1 || t > 2) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv_dev: shape");
    if (variant >= DSC_GEMV_VARIANTS) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv_dev: variant");
    const int v = variant < 0 ? dsc_gemv_pick(fmt, rows, k, t) : variant;
    const JobsDev ja = {dev_jobs};
    const Shape S = {rows, k, t, k, rows};
    cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e;
    switch (fmt) {
        case DSC_IQ2_XXS: e = launch_dev<DSC_IQ2_XXS>(v, ja, njobs, S, s); break;
        case DSC_IQ2_XS: e = launch_dev<DSC_IQ2_XS>(v, ja, njobs, S, s); break;
        case DSC_IQ1_M: e = launch_dev<DSC_IQ1_M>(v, ja, njobs, S, s); break;
        case DSC_Q5_K: e = launch_dev<DSC_Q5_K>(v, ja, njobs, S, s); break;
        case DSC_Q4_K: e = launch_dev<DSC_Q4_K>(v, ja, njobs, S, s); break;
        default: e = cudaErrorInvalidValue;
    }
    if (e != cudaSuccess) return dsc_fail_(e, "dsc_gemv_dev");
    return 0;
}

extern "C" int32_t dsc_gemv(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows,
                            int32_t k, int32_t t, void* stream) {
    return dsc_gemv_at(fmt, variant, jobs, njobs, rows, k, t, k, rows, stream);
}
extern "C" int32_t dsc_gemv_at(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows,
                               int32_t k, int32_t t, int32_t xs, int32_t ys, void* stream) {
    if (njobs < 1 || njobs > DSC_MAX_JOBS || (k & 255) || k < 256 || rows < 1 || t < 1) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: shape");
    if (variant >= DSC_GEMV_VARIANTS) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: variant");
    // Alignment the kernels rely on: IQ2_XXS / IQ2_XS read u16 (rows are 2-byte aligned only), IQ1_M reads 8 bytes inside blocks of 56,
    // Q5_K 16 bytes inside blocks of 176 (Q4_K: 144), x is read as float4.
    const uintptr_t walign = fmt == DSC_Q5_K || fmt == DSC_Q4_K ? 16 : fmt == DSC_IQ1_M ? 8 : 2;
    for (int i = 0; i < njobs; ++i) {
        if (((uintptr_t) jobs[i].w & (walign - 1)) || ((uintptr_t) jobs[i].x & 15) || ((uintptr_t) jobs[i].y & 3) || !jobs[i].w || !jobs[i].x || !jobs[i].y)
            return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: null or misaligned pointer (w: 2 bytes IQ2_*, 8 IQ1_M, 16 Q5_K and Q4_K; x: 16; y: 4)");
    }
    cudaStream_t s = (cudaStream_t) stream;
    // Any T >= 1: the kernels exist for T = 1, 2, 4, 8, 16, and one of them also does fewer rows. So up to 16 rows read the weights once.
    for (int t0 = 0; t0 < t; t0 += 16) {
        const int n = t - t0 < 16 ? t - t0 : 16;
        const int c = n == 5 && fmt == DSC_Q5_K ? 5 : n > 8 ? 16 : n > 4 ? 8 : n > 2 ? 4 : n;
        const Shape S = {rows, k, n, xs, ys};
        int v = variant < 0 ? dsc_gemv_pick(fmt, rows, k, c) : variant;
        JobsArg ja;
        for (int i = 0; i < njobs; ++i) {
            ja.j[i].w = jobs[i].w;
            ja.j[i].x = jobs[i].x + (size_t) t0 * xs;
            ja.j[i].y = jobs[i].y + (size_t) t0 * ys;
        }
        cudaError_t e;
        switch (fmt) {
            case DSC_IQ2_XXS: e = launch_f<DSC_IQ2_XXS>(v, c, ja, njobs, S, s); break;
            case DSC_IQ2_XS: e = launch_f<DSC_IQ2_XS>(v, c, ja, njobs, S, s); break;
            case DSC_IQ1_M: e = launch_f<DSC_IQ1_M>(v, c, ja, njobs, S, s); break;
            case DSC_Q5_K: e = launch_f<DSC_Q5_K>(v, c, ja, njobs, S, s); break;
            case DSC_Q4_K: e = launch_f<DSC_Q4_K>(v, c, ja, njobs, S, s); break;
            default: e = cudaErrorInvalidValue;
        }
        if (e != cudaSuccess) return dsc_fail_(e, "dsc_gemv");
    }
    return 0;
}

__global__ void k_swiglu(const float* __restrict__ gu, float* __restrict__ h, int n_experts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_experts * n) return;
    int e = i / n, k = i - e * n;
    float g = gu[(size_t) 2 * e * n + k], u = gu[(size_t) (2 * e + 1) * n + k];
    h[i] = g / (1.f + __expf(-g)) * u;
}

__global__ void k_combine(const float* __restrict__ y, float* __restrict__ out, int n_experts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int e = 0; e < n_experts; ++e) s += y[(size_t) e * n + i];
    out[i] = s / (float) n_experts;
}

extern "C" int32_t dsc_swiglu(const float* gu, float* h, int32_t n_experts, int32_t n, void* stream) {
    int tot = n_experts * n;
    k_swiglu<<<(tot + 255) / 256, 256, 0, (cudaStream_t) stream>>>(gu, h, n_experts, n);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsc_combine(const float* y, float* out, int32_t n_experts, int32_t n, void* stream) {
    k_combine<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, out, n_experts, n);
    CK(cudaGetLastError());
    return 0;
}
