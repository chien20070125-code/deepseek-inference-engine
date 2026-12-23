// GPU dequantisation of whole blocks to f32 and/or f16, every format ds-quant decodes
// (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ1_M, MXFP4).
//
// The f32 result is bit-equal to ds-quant (and so to ggml / gguf-py): the same f32 operations in the same order,
// with explicit __fmul_rn / __fsub_rn where the CPU code multiplies and subtracts, so nvcc cannot contract them
// into an FMA (that would change the last bit). The f16 result is the f32 value rounded to nearest-even
// (__float2half_rn): exact only when the f32 value fits in 11 significand bits (always for F16 / BF16-within-range
// sources; for the quantised formats it is a rounding, relative error <= 2^-11, overflow to +-inf above 65504).
// One thread decodes one group of 8 consecutive values (32-byte f32 store, 16-byte f16 store); the plain float
// formats use one thread per value. Source bytes are read with byte / 16-bit loads: no alignment beyond 2 bytes
// (1 for MXFP4, 4 for F32) is needed, so any block-aligned slice of a tensor can be decoded in place.
#include "dsc.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "dsq_tables.inc"

int32_t dsc_fail_(cudaError_t e, const char* where);
void dsc_set_err_(const char* msg);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {

__device__ __forceinline__ uint32_t u8(const uint8_t* p, int o) { return __ldg(p + o); }
__device__ __forceinline__ uint32_t u16(const uint8_t* p, int o) { return __ldg(p + o) | ((uint32_t) __ldg(p + o + 1) << 8); }
__device__ __forceinline__ uint32_t u32(const uint8_t* p, int o) { return u16(p, o) | (u16(p, o + 2) << 16); }
__device__ __forceinline__ float h2f(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float sgn(uint32_t signs, int j) { return ((signs >> j) & 1) ? -1.0f : 1.0f; }
__device__ __forceinline__ uint32_t ksign(uint32_t i) { return i | ((__popc(i) & 1) << 7); }
__device__ __forceinline__ uint32_t gbyte(unsigned long long g, int j) { return (uint32_t) (g >> (8 * j)) & 255u; }

// ---- one group of 8 values of a block: w[j] = value 8*g + j ----

__device__ __forceinline__ void g_q8_0(const uint8_t* b, int g, float (&w)[8]) {
    const float d = h2f(u16(b, 0));
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = mul((float) (int) (signed char) u8(b, 2 + 8 * g + j), d);
}

__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, uint32_t& sc, uint32_t& m) {
    if (j < 4) {
        sc = u8(q, j) & 63;
        m = u8(q, j + 4) & 63;
    } else {
        const uint32_t a = u8(q, j + 4), lo = u8(q, j - 4), hi = u8(q, j);
        sc = (a & 0xF) | ((lo >> 6) << 4);
        m = (a >> 4) | ((hi >> 6) << 4);
    }
}

__device__ __forceinline__ void g_q5_k(const uint8_t* b, int g, float (&w)[8]) {
    const int j = g >> 2, c = g >> 3, half = j & 1, l0 = (g & 3) * 8;
    const float d = h2f(u16(b, 0)), mn = h2f(u16(b, 2));
    uint32_t sc, m;
    scale_min_k4(b + 4, j, sc, m);
    const float d1 = mul(d, (float) sc), m1 = mul(mn, (float) m);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t ql = u8(b, 48 + 32 * c + l0 + i);
        const int q = (int) (half ? (ql >> 4) : (ql & 15)) + (((u8(b, 16 + l0 + i) >> j) & 1) ? 16 : 0);
        w[i] = __fsub_rn(mul(d1, (float) q), m1);
    }
}

__device__ __forceinline__ void g_q4_k(const uint8_t* b, int g, float (&w)[8]) {
    const int j = g >> 2;
    uint32_t sc, m;
    scale_min_k4(b + 4, j, sc, m);
    const float d1 = mul(h2f(u16(b, 0)), (float) sc), m1 = mul(h2f(u16(b, 2)), (float) m);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = u8(b, 16 + 32 * (g >> 3) + (g & 3) * 8 + i);
        w[i] = __fsub_rn(mul(d1, (float) (j & 1 ? q >> 4 : q & 15)), m1);
    }
}

__device__ __forceinline__ void g_q6_k(const uint8_t* b, int g, float (&w)[8]) {
    const int n = g >> 4, p = (g & 15) * 8, qd = p >> 5, l0 = p & 31;
    const float d = h2f(u16(b, 208));
    const float sc = (float) (int) (signed char) u8(b, 192 + 8 * n + (l0 >> 4) + 2 * qd);
    const float ds = mul(d, sc);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int l = l0 + i;
        const uint32_t ql = u8(b, 64 * n + l + 32 * (qd & 1));
        const uint32_t qh = (u8(b, 128 + 32 * n + l) >> (2 * qd)) & 3;
        const int q = (int) ((qd < 2 ? (ql & 15) : (ql >> 4)) | (qh << 4)) - 32;
        w[i] = mul(ds, (float) q);
    }
}

__device__ __forceinline__ void g_iq4_nl(const uint8_t* b, int g, float (&w)[8]) {
    const float d = h2f(u16(b, 0));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = u8(b, 2 + 8 * (g & 1) + j);
        w[j] = mul(d, (float) dsq_kv_iq4nl[g < 2 ? (q & 15) : (q >> 4)]);
    }
}

__device__ __forceinline__ void g_mxfp4(const uint8_t* b, int g, float (&w)[8]) {
    const uint32_t e = u8(b, 0);
    const float d = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));  // 2^(e-128), as ggml_e8m0_to_fp32_half
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = u8(b, 1 + 8 * (g & 1) + j);
        w[j] = mul((float) dsq_kv_fp4[g < 2 ? (q & 15) : (q >> 4)], d);
    }
}

__device__ __forceinline__ void g_iq2_xxs(const uint8_t* b, int g, float (&w)[8]) {
    const int ib = g >> 2, l = g & 3;
    const float d = h2f(u16(b, 0));
    const uint32_t a1 = u32(b, 2 + 8 * ib + 4);
    const float db = mul(mul(d, 0.5f + (float) (a1 >> 28)), 0.25f);
    const unsigned long long grid = dsq_iq2xxs_grid[u8(b, 2 + 8 * ib + l)];
    const uint32_t signs = ksign((a1 >> (7 * l)) & 127);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = mul(mul(db, (float) gbyte(grid, j)), sgn(signs, j));
}

__device__ __forceinline__ void g_iq2_xs(const uint8_t* b, int g, float (&w)[8]) {
    const int ib = g >> 2, l = g & 3;
    const float d = h2f(u16(b, 0));
    const uint32_t s = u8(b, 66 + ib);
    const float db = mul(mul(d, 0.5f + (float) (l < 2 ? (s & 15) : (s >> 4))), 0.25f);
    const uint32_t q = u16(b, 2 + 2 * g);
    const unsigned long long grid = dsq_iq2xs_grid[q & 511];
    const uint32_t signs = ksign(q >> 9);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = mul(mul(db, (float) gbyte(grid, j)), sgn(signs, j));
}

__device__ __forceinline__ void g_iq1_m(const uint8_t* b, int g, float (&w)[8]) {
    const int ib = g >> 2, l = g & 3;
    const uint32_t s0 = u16(b, 48), s1 = u16(b, 50), s2 = u16(b, 52), s3 = u16(b, 54);
    const float d = h2f((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
    const uint32_t s = (ib >> 1) == 0 ? s0 : (ib >> 1) == 1 ? s1 : (ib >> 1) == 2 ? s2 : s3;
    const int sh = 6 * (ib & 1) + ((l >> 1) ? 3 : 0);
    const float dl = mul(d, (float) (2 * (int) ((s >> sh) & 7) + 1));
    const uint32_t qh = u8(b, 32 + 2 * ib + (l >> 1));
    const uint32_t idx = u8(b, 4 * ib + l) | (((l & 1) ? (qh << 4) : (qh << 8)) & 0x700);
    const float delta = ((l & 1) ? (qh & 0x80) : (qh & 0x08)) ? -0.125f : 0.125f;
    const unsigned long long grid = dsq_iq1s_grid[idx];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = mul(dl, (float) (int) (signed char) gbyte(grid, j) + delta);
}

template <int F> __device__ __forceinline__ void group8(const uint8_t* b, int g, float (&w)[8]);
template <> __device__ __forceinline__ void group8<8>(const uint8_t* b, int g, float (&w)[8]) { g_q8_0(b, g, w); }
template <> __device__ __forceinline__ void group8<12>(const uint8_t* b, int g, float (&w)[8]) { g_q4_k(b, g, w); }
template <> __device__ __forceinline__ void group8<13>(const uint8_t* b, int g, float (&w)[8]) { g_q5_k(b, g, w); }
template <> __device__ __forceinline__ void group8<14>(const uint8_t* b, int g, float (&w)[8]) { g_q6_k(b, g, w); }
template <> __device__ __forceinline__ void group8<20>(const uint8_t* b, int g, float (&w)[8]) { g_iq4_nl(b, g, w); }
template <> __device__ __forceinline__ void group8<39>(const uint8_t* b, int g, float (&w)[8]) { g_mxfp4(b, g, w); }
template <> __device__ __forceinline__ void group8<16>(const uint8_t* b, int g, float (&w)[8]) { g_iq2_xxs(b, g, w); }
template <> __device__ __forceinline__ void group8<17>(const uint8_t* b, int g, float (&w)[8]) { g_iq2_xs(b, g, w); }
template <> __device__ __forceinline__ void group8<29>(const uint8_t* b, int g, float (&w)[8]) { g_iq1_m(b, g, w); }

template <int F, int BB, int GPB>
__global__ void k_dequant(const uint8_t* __restrict__ src, uint64_t n_groups, float* __restrict__ o32, __half* __restrict__ o16) {
    const uint64_t t = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_groups) return;
    float w[8];
    group8<F>(src + (t / GPB) * BB, (int) (t % GPB), w);
    if (o32) {
        float4* p = (float4*) (o32 + t * 8);
        p[0] = make_float4(w[0], w[1], w[2], w[3]);
        p[1] = make_float4(w[4], w[5], w[6], w[7]);
    }
    if (o16) {
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(w[2 * i], w[2 * i + 1]);
        *(uint4*) (o16 + t * 8) = *(uint4*) h;
    }
}

// F32 / F16 / BF16: one value per thread.
template <int F>
__global__ void k_plain(const uint8_t* __restrict__ src, uint64_t n, float* __restrict__ o32, __half* __restrict__ o16) {
    const uint64_t t = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v;
    if (F == 0) v = __uint_as_float(__ldg((const unsigned int*) src + t));
    else if (F == 1) v = h2f(__ldg((const unsigned short*) src + t));
    else v = __uint_as_float((uint32_t) __ldg((const unsigned short*) src + t) << 16);
    if (o32) o32[t] = v;
    if (o16) o16[t] = __float2half_rn(v);
}

}  // namespace

static bool fmt_info(int32_t fmt, int* bv, int* bb, int* align) {
    switch (fmt) {
        case 0: *bv = 1; *bb = 4; *align = 4; return true;
        case 1: case 30: *bv = 1; *bb = 2; *align = 2; return true;
        case 8: *bv = 32; *bb = 34; *align = 2; return true;
        case 12: *bv = 256; *bb = 144; *align = 2; return true;
        case 13: *bv = 256; *bb = 176; *align = 2; return true;
        case 14: *bv = 256; *bb = 210; *align = 2; return true;
        case 20: *bv = 32; *bb = 18; *align = 2; return true;
        case 16: *bv = 256; *bb = 66; *align = 2; return true;
        case 17: *bv = 256; *bb = 74; *align = 2; return true;
        case 29: *bv = 256; *bb = 56; *align = 2; return true;
        case 39: *bv = 32; *bb = 17; *align = 1; return true;
    }
    return false;
}

extern "C" int32_t dsc_dequant_info(int32_t fmt, int32_t* block_values, int32_t* block_bytes) {
    int bv, bb, al;
    if (!fmt_info(fmt, &bv, &bb, &al)) { dsc_set_err_("dsc_dequant: unsupported ggml type"); return (int32_t) cudaErrorInvalidValue; }
    *block_values = bv;
    *block_bytes = bb;
    return 0;
}

template <int F, int BB, int BV>
static void launch(const uint8_t* src, uint64_t nblk, float* o32, __half* o16, cudaStream_t s) {
    const uint64_t ng = nblk * (BV / 8);
    const unsigned thr = 256;
    k_dequant<F, BB, BV / 8><<<(unsigned) ((ng + thr - 1) / thr), thr, 0, s>>>(src, ng, o32, o16);
}

extern "C" int32_t dsc_dequant(int32_t fmt, const void* src, uint64_t src_bytes, float* out32, uint16_t* out16, void* stream) {
    int bv, bb, al;
    if (!fmt_info(fmt, &bv, &bb, &al)) { dsc_set_err_("dsc_dequant: unsupported ggml type"); return (int32_t) cudaErrorInvalidValue; }
    if (src_bytes % (uint64_t) bb != 0) {
        char m[160];
        snprintf(m, sizeof m, "dsc_dequant: %llu bytes is not a whole number of blocks (block = %d bytes)", (unsigned long long) src_bytes, bb);
        dsc_set_err_(m);
        return (int32_t) cudaErrorInvalidValue;
    }
    if (((uintptr_t) src % al) != 0) { dsc_set_err_("dsc_dequant: source pointer is not aligned"); return (int32_t) cudaErrorInvalidValue; }
    if (((uintptr_t) out32 % 32) != 0 || ((uintptr_t) out16 % 16) != 0) { dsc_set_err_("dsc_dequant: output pointer must be 32 (f32) / 16 (f16) byte aligned"); return (int32_t) cudaErrorInvalidValue; }
    const uint64_t nblk = src_bytes / bb;
    if (nblk == 0) return 0;
    if (bv != 1 && (nblk * bv) % 8 != 0) { dsc_set_err_("dsc_dequant: internal"); return (int32_t) cudaErrorInvalidValue; }
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* p = (const uint8_t*) src;
    __half* h = (__half*) out16;
    switch (fmt) {
        case 0: k_plain<0><<<(unsigned) ((nblk + 255) / 256), 256, 0, s>>>(p, nblk, out32, h); break;
        case 1: k_plain<1><<<(unsigned) ((nblk + 255) / 256), 256, 0, s>>>(p, nblk, out32, h); break;
        case 30: k_plain<30><<<(unsigned) ((nblk + 255) / 256), 256, 0, s>>>(p, nblk, out32, h); break;
        case 8: launch<8, 34, 32>(p, nblk, out32, h, s); break;
        case 12: launch<12, 144, 256>(p, nblk, out32, h, s); break;
        case 13: launch<13, 176, 256>(p, nblk, out32, h, s); break;
        case 14: launch<14, 210, 256>(p, nblk, out32, h, s); break;
        case 20: launch<20, 18, 32>(p, nblk, out32, h, s); break;
        case 39: launch<39, 17, 32>(p, nblk, out32, h, s); break;
        case 16: launch<16, 66, 256>(p, nblk, out32, h, s); break;
        case 17: launch<17, 74, 256>(p, nblk, out32, h, s); break;
        case 29: launch<29, 56, 256>(p, nblk, out32, h, s); break;
    }
    CK(cudaGetLastError());
    return 0;
}

// Times `iters` decodes of `nblocks` blocks (device source, f16 output when out_f16 else f32); ms per decode.
extern "C" int32_t dsc_bench_dequant(int32_t fmt, const void* src, uint64_t nblocks, void* out, int32_t out_f16, int32_t iters, double* out_ms) {
    int bv, bb, al;
    if (!fmt_info(fmt, &bv, &bb, &al)) { dsc_set_err_("unsupported ggml type"); return (int32_t) cudaErrorInvalidValue; }
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    int32_t rc = 0;
    for (int it = 0; it < iters + 3 && !rc; ++it) {
        if (it == 3) CK(cudaEventRecord(a, 0));
        rc = dsc_dequant(fmt, src, nblocks * bb, out_f16 ? nullptr : (float*) out, out_f16 ? (uint16_t*) out : nullptr, nullptr);
    }
    if (rc) return rc;
    CK(cudaEventRecord(b, 0));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    *out_ms = ms / iters;
    return 0;
}
