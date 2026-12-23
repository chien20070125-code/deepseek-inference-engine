// Packed KV memory rows of DeepSeek V4.1: layouts, device pack / unpack and accessors.
// Layout ported from Project Maya / Strata src/dsv41/ds4_kernels.{cuh,cu} (MIT, see NOTICE.md).
// Rounding = ds-ref ops.rs fp8_round / fp4_round_e4m3 / fp4_round_pow2 applied to the RAW row (tests/pack.rs).
//
//   PK_FP8  window ring   512 values: 512 E4M3 codes, then 16 UE8M0 scales (one per 32)          = 528 B
//   PK_FP4  compressed    512 values: 256 B E2M1 codes (value 2i = low nibble), 32 E4M3 scales   = 288 B
//   PK_FP4P index key     128 values:  64 B E2M1 codes, 4 UE8M0 scales (per 32), 12 zero bytes   =  80 B
// E2M1 code = sign << 3 | index into {0, .5, 1, 1.5, 2, 3, 4, 6}.  UE8M0 byte = the F32 exponent byte of a power of two.
// value = code value * group scale.  -0 is kept.  Rows are a multiple of 16 B: a 16-byte aligned base keeps every load
// aligned.  NaN and infinity in a raw row are not supported (ds-ref does not define them either).
#pragma once
#include <stdint.h>

#define PK_FP8 1
#define PK_FP4 2
#define PK_FP4P 3
#define PK_KV_D 512
#define PK_KEY_D 128
#define PK_FP8_ROW 528
#define PK_FP4_ROW 288
#define PK_KEY_ROW 80
#define PK_RING 128   // window length (rows a query sees, itself included)

#ifdef __cplusplus
extern "C" {
#endif
// Bytes and values of one row of a format (0 = unknown format).
int32_t dsp_row_bytes(int32_t fmt);
int32_t dsp_row_values(int32_t fmt);
// raw f32 rows [n][d] (device) -> packed rows [n][row bytes] (device).
int32_t dsp_pack(int32_t fmt, const float* raw, uint64_t n, uint8_t* out, void* stream);
// packed rows -> f32 rows [n][d].  how 0: pk_*_at per value; 1: pk_*_load16 chunks.
int32_t dsp_unpack(int32_t fmt, const uint8_t* rows, uint64_t n, float* out, int32_t how, void* stream);
// Attention-shaped read of 128 window + 512 compressed rows, 64 heads.  variant 0: f32 rows (win_f, comp_f);
// 1: packed rows read with pk_*_at; 2: packed rows, score pass with pk_*_load16.  out [64][512].
// out_ms = device ms per launch over `iters` launches (after 5 warm-up launches).
int32_t dsp_bench_attn(int32_t variant, const float* q, const float* win_f, const float* comp_f, const uint8_t* win_p,
                       const uint8_t* comp_p, const float* sinks, float* out, int32_t iters, double* out_ms);
#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// ---------------------------------------------------------------- ring
// Slot of a position in a ring of `slots` rows.
__host__ __device__ __forceinline__ int pk_ring_slot(int pos, int slots) { return pos % slots; }
// First position a query at `pos` sees; it sees lo .. pos, pos - lo + 1 <= PK_RING rows.
__host__ __device__ __forceinline__ int pk_ring_lo(int pos) { return pos + 1 > PK_RING ? pos + 1 - PK_RING : 0; }
__host__ __device__ __forceinline__ int pk_ring_count(int pos) { return pos + 1 - pk_ring_lo(pos); }
// Row pointers.
__device__ __forceinline__ const uint8_t* pk_ring_row(const uint8_t* ring, int pos, int slots) {
    return ring + (size_t) pk_ring_slot(pos, slots) * PK_FP8_ROW;
}
__device__ __forceinline__ const uint8_t* pk_comp_row(const uint8_t* comp, int g) { return comp + (size_t) g * PK_FP4_ROW; }
__device__ __forceinline__ const uint8_t* pk_key_row(const uint8_t* keys, int g) { return keys + (size_t) g * PK_KEY_ROW; }

// ---------------------------------------------------------------- codes
__device__ __forceinline__ uint8_t pk_e4m3_code(float v) {   // nearest even, saturating at 448
    return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float pk_e4m3_value(uint8_t c) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return __half2float(__half(h));
}
// v already clamped to [-6, 6]; nearest, ties to the even index (ops.rs e2m1_round).
__device__ __forceinline__ uint32_t pk_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t i = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return i | ((__float_as_uint(v) >> 31) << 3);
}
__device__ __forceinline__ float pk_e2m1_value(uint32_t c) {   // low 4 bits of c
    const float m = (float) ((0xC8643210u >> ((c & 7u) * 4)) & 15u) * 0.5f;
    return __uint_as_float(__float_as_uint(m) | ((c & 8u) << 28));
}
__device__ __forceinline__ float pk_ue8m0_value(uint8_t b) { return __uint_as_float((uint32_t) b << 23); }
__device__ __forceinline__ float pk_pow2_ceil(float v) {   // v > 0
    int e;
    const float m = frexpf(v, &e);
    return m == 0.5f ? ldexpf(1.f, e - 1) : ldexpf(1.f, e);
}

// ---------------------------------------------------------------- accessors: value i of a row
__device__ __forceinline__ float pk_fp8_at(const uint8_t* row, int i) {
    return pk_e4m3_value(row[i]) * pk_ue8m0_value(row[PK_KV_D + (i >> 5)]);
}
__device__ __forceinline__ float pk_fp4_at(const uint8_t* row, int i) {
    return pk_e2m1_value(row[i >> 1] >> ((i & 1) * 4)) * pk_e4m3_value(row[PK_KV_D / 2 + (i >> 4)]);
}
__device__ __forceinline__ float pk_fp4p_at(const uint8_t* row, int i) {
    return pk_e2m1_value(row[i >> 1] >> ((i & 1) * 4)) * pk_ue8m0_value(row[PK_KEY_D / 2 + (i >> 5)]);
}
// ---------------------------------------------------------------- accessors: values 16c .. 16c + 15 (one code load)
__device__ __forceinline__ void pk_fp8_load16(const uint8_t* row, int c, float out[16]) {   // c < 32
    const uint4 w = ((const uint4*) row)[c];
    const float s = pk_ue8m0_value(row[PK_KV_D + (c >> 1)]);
    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 16; ++j) out[j] = pk_e4m3_value((uint8_t) (u[j >> 2] >> ((j & 3) * 8))) * s;
}
__device__ __forceinline__ void pk_nibbles16(const uint8_t* codes, int c, float s, float out[16]) {
    const uint2 w = ((const uint2*) codes)[c];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = pk_e2m1_value(w.x >> (j * 4)) * s;
        out[8 + j] = pk_e2m1_value(w.y >> (j * 4)) * s;
    }
}
__device__ __forceinline__ void pk_fp4_load16(const uint8_t* row, int c, float out[16]) {   // c < 32
    pk_nibbles16(row, c, pk_e4m3_value(row[PK_KV_D / 2 + c]), out);
}
__device__ __forceinline__ void pk_fp4p_load16(const uint8_t* row, int c, float out[16]) {   // c < 8
    pk_nibbles16(row, c, pk_ue8m0_value(row[PK_KEY_D / 2 + (c >> 1)]), out);
}
// ---------------------------------------------------------------- a whole row into shared memory, by one warp
// Call with all 32 lanes, lane = threadIdx.x & 31; __syncthreads() before other warps read dst.
__device__ __forceinline__ void pk_fp8_row(const uint8_t* row, int lane, float* dst /* [512] */) {
    pk_fp8_load16(row, lane, dst + 16 * lane);
}
__device__ __forceinline__ void pk_fp4_row(const uint8_t* row, int lane, float* dst /* [512] */) {
    pk_fp4_load16(row, lane, dst + 16 * lane);
}
__device__ __forceinline__ void pk_fp4p_row(const uint8_t* row, int lane, float* dst /* [128] */) {
    if (lane < 8) pk_fp4p_load16(row, lane, dst + 16 * lane);
}

// ---------------------------------------------------------------- pack, inside a warp
// Every lane of a warp calls with its own value v = x[i], lane == i % 32 (so the warp holds values 32k .. 32k + 31).
// The raw value goes in; the code and (by the group's first lane) the scale are written to `row`; the rounded value
// comes back, bit for bit what unpacking gives.
__device__ __forceinline__ float pk_warp_amax(float v, int group) {   // group = 16 or 32 lanes
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, a, o);
        if (o < group) a = fmaxf(a, other);
    }
    return a;
}
__device__ __forceinline__ float pk_fp8_store(float v, int i, uint8_t* row) {
    const float s = pk_pow2_ceil(fmaxf(pk_warp_amax(v, 32), 1e-4f) / 448.0f);
    const uint8_t c = pk_e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f));
    row[i] = c;
    if ((i & 31) == 0) row[PK_KV_D + (i >> 5)] = (uint8_t) (__float_as_uint(s) >> 23);
    return pk_e4m3_value(c) * s;
}
__device__ __forceinline__ void pk_put_nibble(uint32_t c, int i, uint8_t* row) {
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, c, 1);
    if ((i & 1) == 0) row[i >> 1] = (uint8_t) (c | (hi << 4));
}
__device__ __forceinline__ float pk_fp4_store(float v, int i, uint8_t* row) {
    const uint8_t sc = pk_e4m3_code(fmaxf(pk_warp_amax(v, 16), 6.0f * 0.001953125f) / 6.0f);
    const float s = pk_e4m3_value(sc);
    const uint32_t c = pk_e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f));
    pk_put_nibble(c, i, row);
    if ((i & 15) == 0) row[PK_KV_D / 2 + (i >> 4)] = sc;
    return pk_e2m1_value(c) * s;
}
// Writes values only; the 12 padding bytes (68 .. 79) are the caller's to zero (pk_fp4p_pad).
__device__ __forceinline__ float pk_fp4p_store(float v, int i, uint8_t* row) {
    const float s = pk_pow2_ceil(fmaxf(pk_warp_amax(v, 32), 6.0f * 1.1754943508222875e-38f) / 6.0f);
    const uint32_t c = pk_e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f));
    pk_put_nibble(c, i, row);
    if ((i & 31) == 0) row[PK_KEY_D / 2 + (i >> 5)] = (uint8_t) (__float_as_uint(s) >> 23);
    return pk_e2m1_value(c) * s;
}
__device__ __forceinline__ void pk_fp4p_pad(int i, uint8_t* row) {   // call with i = 0 .. 11 (any threads)
    if (i < 12) row[PK_KEY_D / 2 + 4 + i] = 0;
}
#endif  // __CUDACC__
