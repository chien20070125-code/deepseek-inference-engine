// Fused decode GEMV: y = W x straight from the quantised bytes in VRAM, for T input vectors at once.
// Formats: IQ1_M, IQ2_XXS, IQ2_XS, Q4_K, Q5_K (the per-value
// arithmetic follows ggml's dequantize_row_* in the same f32 operation order as ds-quant).
// Activations and accumulation are f32. Tables: OUT_DIR/dsq_tables.inc, generated from ds-quant.
#include "dsc.h"
#include "pdl.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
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

// ---------------------------------------------------------------- Q5_K, Q4_K on the tensor cores
// The same products, for one to four rows of x at the price of one. The weights are whole numbers but for the two f16 factors of a block, and x becomes whole numbers too: 256 values get
// 26 bits, scaled by a power of two for the largest of them, in four planes of signed bytes. mma.sync.m16n8k32 adds up 32 products of a code and a byte exactly (as many weights share a
// scale), the scales are multiplied in int32, and only the sum of a whole block becomes a float. A row's blocks are added in their order: its result depends on nothing but the row.
//
// A warp keeps 256 columns of x in registers and takes groups of 16 rows of the matrix; a block has the same groups for warps x 256 columns at a time. What comes from VRAM waits in
// registers too, every byte of them a byte of the matrix: U groups are on their way before x is needed, so also while the kernel before this one still runs (`early`, pdl.h).
constexpr int TEN_ROOM = 544;  // floats in which a warp turns its x round: [8][32] uint2, and [32] uint32 of sums
struct TenShape {
    int rows, nb, t, xs, ys, per, rem, warps, early;  // block i has the groups i * per + min(i, rem) .. , per or one more
};
template <int F> struct TenRaw {  // rows g and g + 8 of a group, 256 columns, a quarter of the bytes
    uint4 h[2];
    uint2 hi[F == DSC_Q5_K ? 2 : 1], lo[2][4];
};
// x of 256 columns for SETS mmas of two rows each: lane 4 n + q has plane n % 4 of row n / 4, columns 8 q .. 8 q + 7 of every 32; their sums; and the way back, for the row of the lane's sums
template <int SETS> struct TenX {
    uint2 b[SETS][8];
    uint32_t sum[SETS];
    float back[SETS];
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
// Lane 4 g + q has rows g and g + 8 of the codes (a0, a2 and a1, a3), column g of the bytes, and the sums of its rows with columns 2 q (c0, c2) and 2 q + 1. Of the 32 products it has
// eight; which ones, both sides must agree on.
__device__ __forceinline__ void mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(0));
}
// v = sum of 256^p d_p with signed bytes d_p, for |v| < 2^30
__device__ __forceinline__ uint32_t digits(int v) { return ((uint32_t) v + 0x00808080u) ^ 0x00808080u; }
__device__ __forceinline__ void planes(uint32_t (&o)[4], uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t t0 = prmt(a, b, 0x5140), t1 = prmt(c, d, 0x5140), t2 = prmt(a, b, 0x7362), t3 = prmt(c, d, 0x7362);
    o[0] = prmt(t0, t1, 0x5410); o[1] = prmt(t0, t1, 0x7632); o[2] = prmt(t2, t3, 0x5410); o[3] = prmt(t2, t3, 0x7632);
}
// Not __ldg: x may be what the kernel before this one writes.
template <int SETS>
__device__ __forceinline__ void ten_x(TenX<SETS>& d, const float* x, int xs, int T, uint2* sm) {
    const int lane = threadIdx.x & 31, j = lane >> 2, q = lane & 3;
    uint32_t* const sums = (uint32_t*) (sm + 256);
    float4 v[2 * SETS][2];
#pragma unroll
    for (int t = 0; t < 2 * SETS; ++t) {
        v[t][0] = v[t][1] = {};
        if (t < T) {
            const float4* const p = (const float4*) (x + (size_t) t * xs + 8 * lane);
            v[t][0] = p[0]; v[t][1] = p[1];
        }
    }
#pragma unroll
    for (int s = 0; s < SETS; ++s) {
        float back[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = v[2 * s + h][0], b = v[2 * s + h][1];
            const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint32_t m = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) m = max(m, __float_as_uint(f[i]) & 0x7fffffffu);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(~0u, m, o));
            const uint32_t e = max(m >> 23, 40u);              // the largest is below 2^(e - 126)
            const float up = __uint_as_float((278u - e) << 23);  // and below 2^25 with this: the sum of 32 has 31 bits
            back[h] = e == 255u ? NAN : __uint_as_float((e - 24u) << 23);
            int n[8], z = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { n[i] = __float2int_rn(f[i] * up); z += n[i]; }
            uint32_t lo[4], hi[4];
            planes(lo, digits(n[0]), digits(n[1]), digits(n[2]), digits(n[3]));
            planes(hi, digits(n[4]), digits(n[5]), digits(n[6]), digits(n[7]));
#pragma unroll
            for (int p = 0; p < 4; ++p) sm[j * 32 + 4 * (4 * h + p) + q] = {lo[p], hi[p]};
            z += __shfl_xor_sync(~0u, z, 1);
            z += __shfl_xor_sync(~0u, z, 2);  // of the 32 columns
            const uint32_t u = digits(z), u1 = __shfl_sync(~0u, u, (lane + 4) & 31), u2 = __shfl_sync(~0u, u, (lane + 8) & 31), u3 = __shfl_sync(~0u, u, (lane + 12) & 31);
            planes(lo, u, u1, u2, u3);
            if (q == 0 && (j & 3) == 0)
#pragma unroll
                for (int p = 0; p < 4; ++p) sums[4 * (4 * h + p) + (j >> 2)] = lo[p];
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 8; ++k) d.b[s][k] = sm[k * 32 + lane];
        d.sum[s] = q < 2 ? sums[lane] : 0u;
        d.back[s] = q < 2 ? back[0] : back[1];
        __syncwarp();
    }
}
template <int F>
__device__ __forceinline__ void ten_load(TenRaw<F>& r, const uint8_t* const (&p)[2], int q) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        r.h[i] = __ldg((const uint4*) p[i]);
        if constexpr (F == DSC_Q5_K) r.hi[i] = __ldg((const uint2*) (p[i] + 16 + 8 * q));
#pragma unroll
        for (int k = 0; k < 4; ++k) r.lo[i][k] = __ldg((const uint2*) (p[i] + QK_BYTES<F> - 128 + 32 * k + 8 * q));
    }
}
// out[s][i]: 256 columns of the lane's row i times row 2 s + q / 2 of x, on the lanes with an even q.
template <int F, int SETS>
__device__ __forceinline__ void ten_block(const TenRaw<F>& r, const TenX<SETS>& x, float (&out)[SETS][2]) {
    const int q = threadIdx.x & 3;
    const uint32_t m0 = q == 0 ? 0x3f3f3f3fu : 0u, m1 = q == 1 ? 0x0f0f0f0fu : 0u, m2 = q == 1 ? 0x30303030u : 0u;
    uint32_t sc[2][2], mi[2];  // the eight scales and, four a lane, the eight offsets of a row, as bytes
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 h = r.h[i];
        sc[i][0] = h.y & 0x3f3f3f3fu;
        sc[i][1] = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
        mi[i] = (h.z & m0) | ((h.w >> 4) & m1) | ((h.z >> 2) & m2);
    }
    int y[SETS][4] = {}, o[SETS][4];
#pragma unroll
    for (int s = 0; s < SETS; ++s) mma32(o[s], mi[0], mi[1], 0u, 0u, uint2{x.sum[s], 0u});
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const auto codes = [&](int i, bool second) {
            const uint2 l = r.lo[i][j >> 1];
            const uint32_t v = second ? l.y : l.x, c = (j & 1 ? v >> 4 : v) & 0x0f0f0f0fu;
            if constexpr (F == DSC_Q4_K) return c;
            else {
                const uint32_t b = second ? r.hi[i].y : r.hi[i].x;
                return c | ((j < 4 ? b << (4 - j) : b >> (j - 4)) & 0x10101010u);
            }
        };
        const uint32_t a0 = codes(0, false), a1 = codes(1, false), a2 = codes(0, true), a3 = codes(1, true);
        const int s0 = (int) prmt(sc[0][j >> 2], 0, 0x4440u | (j & 3)), s1 = (int) prmt(sc[1][j >> 2], 0, 0x4440u | (j & 3));
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
            int c[4];
            mma32(c, a0, a1, a2, a3, x.b[s][j]);
            y[s][0] += s0 * c[0]; y[s][1] += s0 * c[1]; y[s][2] += s1 * c[2]; y[s][3] += s1 * c[3];
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float d = h2f(r.h[i].x & 0xffff), m = -h2f(r.h[i].x >> 16);
#pragma unroll
        for (int s = 0; s < SETS; ++s) {  // this lane has planes 0 and 1 or 2 and 3
            const float a = fmaf(m, (float) o[s][2 * i], d * (float) y[s][2 * i]), b = fmaf(m, (float) o[s][2 * i + 1], d * (float) y[s][2 * i + 1]);
            const float v = fmaf(256.f, b, a);
            out[s][i] = fmaf(65536.f, __shfl_xor_sync(~0u, v, 1), v) * x.back[s];
        }
    }
}
template <int F, int SETS, int U, int REGS>
__global__ void __maxnreg__(REGS) k_gemv_ten(JobsArg jobs, TenShape S) {
    extern __shared__ __align__(16) float room[];
    const DscGemvJob& jb = jobs.j[blockIdx.y];
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, w = threadIdx.x >> 5, W = S.warps;
    const int first = blockIdx.x * S.per + min((int) blockIdx.x, S.rem), n = S.per + ((int) blockIdx.x < S.rem), most = S.per + (S.rem > 0);
    float* const parts = room + W * TEN_ROOM;  // [256 columns][group][row of x][16]
    const auto load = [&](TenRaw<F>& r, int k, int c) {
        const uint8_t* p[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) p[i] = (const uint8_t*) jb.w + ((size_t) min((first + k) * 16 + g + 8 * i, S.rows - 1) * S.nb + c) * QK_BYTES<F>;  // a row past the end: the last one again, not stored
        ten_load<F>(r, p, q);
    };
    let_next_start();
    TenRaw<F> r[U];
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (u < n) load(r[u], u, w);
    if (S.early) after_previous();
    for (int c = w; c < S.nb; c += W) {
        TenX<SETS> x;
        ten_x<SETS>(x, jb.x + 256 * c, S.xs, S.t, (uint2*) (room + w * TEN_ROOM));
        for (int k = 0; k < n; k += U) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (k + u >= n) break;
                float o[SETS][2];
                ten_block<F, SETS>(r[u], x, o);
                if (k + u + U < n) load(r[u], k + u + U, c);
                else if (c + W < S.nb) load(r[u], u, c + W);
                if ((q & 1) == 0)
#pragma unroll
                    for (int s = 0; s < SETS; ++s) {
                        float* const p = parts + ((c * most + k + u) * 2 * SETS + 2 * s + (q >> 1)) * 16 + g;
                        p[0] = o[s][0]; p[8] = o[s][1];
                    }
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x >> 4; i < n * S.t; i += 2 * W) {  // sixteen threads: a group and a row of x
        const int t = i / n, k = i - t * n, l = threadIdx.x & 15, row = (first + k) * 16 + l;
        float v = 0.f;
        for (int c = 0; c < S.nb; ++c) v += parts[((c * most + k) * 2 * SETS + t) * 16 + l];
        if (row < S.rows) jb.y[(size_t) t * S.ys + row] = v;
    }
}

static int sms_here() {
    static std::atomic<int> of[32];
    int d = 0;
    cudaGetDevice(&d);
    int n = of[d & 31];
    if (!n) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
        of[d & 31] = n;
    }
    return n;
}
template <int F, int SETS, int U, int REGS>
static cudaError_t launch_ten(const JobsArg& ja, int njobs, TenShape S, int per_sm, cudaStream_t s) {
    const int groups = (S.rows + 15) / 16;
    const size_t most = 96 * 1024 / per_sm;
    size_t smem;
    int blocks = min(max(sms_here() * per_sm / njobs, 1), groups);
    for (;; ++blocks) {  // so many that the sums of one have room
        S.per = groups / blocks; S.rem = groups % blocks;
        smem = ((size_t) S.warps * TEN_ROOM + (size_t) S.nb * (S.per + (S.rem > 0)) * 2 * SETS * 16) * 4;
        if (smem <= most || blocks == groups) break;
    }
    if (smem > 48 * 1024)
        if (cudaError_t e = cudaFuncSetAttribute(k_gemv_ten<F, SETS, U, REGS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)) return e;
    return pdl_launch_with(smem, S.early, k_gemv_ten<F, SETS, U, REGS>, dim3(blocks, njobs), 32 * S.warps, s, ja, S);
}
// Up to eight rows of x.
template <int F>
static cudaError_t launch_tensor(const JobsArg& ja, int njobs, const Shape& S, bool early, cudaStream_t s) {
    const int nb = S.k >> 8, W = nb <= 8 ? nb : nb <= 16 ? 8 : 16, per_sm = W <= 5 ? 3 : W <= 8 ? 2 : 1;
    const TenShape T = {S.rows, nb, S.t, S.xs, S.ys, 0, 0, W, early};
    if (S.t <= 2) return launch_ten<F, 1, 2, 96>(ja, njobs, T, per_sm, s);
    if (S.t <= 4) return launch_ten<F, 2, 2, 128>(ja, njobs, T, per_sm, s);
    return launch_ten<F, 4, 1, 128>(ja, njobs, T, per_sm, s);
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
        case 3: return launch_qk<F, 3>(variant, ja, njobs, S, s);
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
    const bool qk = fmt == DSC_Q5_K || fmt == DSC_Q4_K;
    if (forced >= 0 && (qk || forced != DSC_GEMV_TENSOR)) return forced;
    // a shape has one order of adding up for every t: a row's result must not depend on how many rows a window has
    if (qk) return DSC_GEMV_TENSOR;
    // the same choice was best (or within ~5%) for both shapes of an expert's matrices
    if (t <= 2) return 1;                        // lane8 R2
    if (t == 4) return 2;                        // lane8 R4
    return 8;                                    // staged R4
}

// The best of the kernels without shared memory: what runs beside others leaves them room. One order of adding up for every t, as above.
extern "C" int32_t dsc_gemv_lanes(int32_t fmt, int32_t rows, int32_t k, int32_t t) {
    if (fmt != DSC_Q5_K && fmt != DSC_Q4_K) return -1;
    if (k <= 2560 && t <= 2) return fmt == DSC_Q5_K ? k > 1280 : t == 2 && k <= 1280;  // lane8 R1 or R2
    if (k <= 2560) return t <= 4 ? 1 : 2;                                              // lane8 R2, R4
    return t == 1 ? (rows <= 2560 && k > 4096 ? 4 : 3) : t == 2 ? 4 : t == 3 ? 7 : 8;  // lane16 R1 or R2, R2, "ahead" R2, R4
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
    int v = variant < 0 ? dsc_gemv_pick(fmt, rows, k, t) : variant;
    if (v == DSC_GEMV_TENSOR) v = k <= 2560 ? 1 : 4;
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
    return dsc_gemv_next(fmt, variant, jobs, njobs, rows, k, t, xs, ys, 0, stream);
}
extern "C" int32_t dsc_gemv_next(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows,
                                 int32_t k, int32_t t, int32_t xs, int32_t ys, int32_t early, void* stream) {
    if (njobs < 1 || njobs > DSC_MAX_JOBS || (k & 255) || k < 256 || rows < 1 || t < 1) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: shape");
    const bool qk = fmt == DSC_Q5_K || fmt == DSC_Q4_K;
    if (variant >= DSC_GEMV_VARIANTS || (variant == DSC_GEMV_TENSOR && !qk)) return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: variant");
    // Alignment the kernels rely on: IQ2_XXS / IQ2_XS read u16 (rows are 2-byte aligned only), IQ1_M reads 8 bytes inside blocks of 56,
    // Q5_K 16 bytes inside blocks of 176 (Q4_K: 144), x is read as float4.
    const uintptr_t walign = qk ? 16 : fmt == DSC_IQ1_M ? 8 : 2;
    for (int i = 0; i < njobs; ++i) {
        if (((uintptr_t) jobs[i].w & (walign - 1)) || ((uintptr_t) jobs[i].x & 15) || ((uintptr_t) jobs[i].y & 3) || !jobs[i].w || !jobs[i].x || !jobs[i].y)
            return dsc_fail_(cudaErrorInvalidValue, "dsc_gemv: null or misaligned pointer (w: 2 bytes IQ2_*, 8 IQ1_M, 16 Q5_K and Q4_K; x: 16; y: 4)");
    }
    cudaStream_t s = (cudaStream_t) stream;
    // Any T >= 1: the kernels exist for T = 1, 2, 4, 8, 16, and one of them also does fewer rows. So up to 16 rows read the weights once; eight on the tensor cores.
    const bool tensor = qk && (variant < 0 ? dsc_gemv_pick(fmt, rows, k, t) : variant) == DSC_GEMV_TENSOR;
    const int step = tensor ? 8 : 16;
    for (int t0 = 0; t0 < t; t0 += step) {
        const int n = t - t0 < step ? t - t0 : step;
        const int c = qk && n == 3 ? 3 : n == 5 && fmt == DSC_Q5_K ? 5 : n > 8 ? 16 : n > 4 ? 8 : n > 2 ? 4 : n;
        const Shape S = {rows, k, n, xs, ys};
        int v = variant < 0 ? dsc_gemv_pick(fmt, rows, k, c) : variant;
        JobsArg ja;
        for (int i = 0; i < njobs; ++i) {
            ja.j[i].w = jobs[i].w;
            ja.j[i].x = jobs[i].x + (size_t) t0 * xs;
            ja.j[i].y = jobs[i].y + (size_t) t0 * ys;
        }
        cudaError_t e;
        if (tensor) e = fmt == DSC_Q4_K ? launch_tensor<DSC_Q4_K>(ja, njobs, S, early || t0, s) : launch_tensor<DSC_Q5_K>(ja, njobs, S, early || t0, s);
        else switch (fmt) {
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
