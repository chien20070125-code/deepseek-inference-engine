// Kernels over pack.h: bulk pack / unpack and the attention-shaped read benchmark.
#include "pack.h"
#include "dsc.h"

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {

// a block per row, a thread per value
template <int FMT, int D, int ROW>
__global__ void k_pk_pack(const float* __restrict__ raw, uint8_t* __restrict__ out) {
    const int i = threadIdx.x;
    const float v = raw[(size_t) blockIdx.x * D + i];
    uint8_t* row = out + (size_t) blockIdx.x * ROW;
    if (FMT == PK_FP8) pk_fp8_store(v, i, row);
    else if (FMT == PK_FP4) pk_fp4_store(v, i, row);
    else {
        pk_fp4p_store(v, i, row);
        pk_fp4p_pad(i, row);
    }
}

// how 0: a thread per value; how 1: a thread per 16 values
template <int FMT, int D, int ROW>
__global__ void k_pk_unpack(const uint8_t* __restrict__ rows, float* __restrict__ out, int how) {
    const int i = threadIdx.x;
    const uint8_t* row = rows + (size_t) blockIdx.x * ROW;
    float* o = out + (size_t) blockIdx.x * D;
    if (how == 0) {
        o[i] = FMT == PK_FP8 ? pk_fp8_at(row, i) : FMT == PK_FP4 ? pk_fp4_at(row, i) : pk_fp4p_at(row, i);
    } else if (i < D / 16) {
        float v[16];
        if (FMT == PK_FP8) pk_fp8_load16(row, i, v);
        else if (FMT == PK_FP4) pk_fp4_load16(row, i, v);
        else pk_fp4p_load16(row, i, v);
        for (int j = 0; j < 16; ++j) o[i * 16 + j] = v[j];
    }
}

constexpr int BH = 64, BD = PK_KV_D, BW = PK_RING, BC = 512, BN = BW + BC, BT = 256;

__device__ __forceinline__ float warp_add(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_reduce(float v, float* red, bool is_max) {   // red[8]
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, other) : v + other;
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int i = 1; i < BT / 32; ++i) r = is_max ? fmaxf(r, red[i]) : r + red[i];
    __syncthreads();
    return r;
}

// a head a block: scores of 640 rows (a warp a row), softmax with a sink, weighted sum (a thread 2 values).
// V 0 and 1 add in the same order, so their outputs are bit-equal.
template <int V>
__global__ void k_pk_attn(const float* __restrict__ q, const float* __restrict__ wf, const float* __restrict__ cf,
                          const uint8_t* __restrict__ wp, const uint8_t* __restrict__ cp, const float* __restrict__ sinks,
                          float* __restrict__ out) {
    __shared__ float qs[BD], sc[BN], os[BD], red[BT / 32];
    const int h = blockIdx.x;
    for (int i = threadIdx.x; i < BD; i += BT) qs[i] = q[(size_t) h * BD + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = warp; r < BN; r += BT / 32) {
        const bool w = r < BW;
        float a = 0.f;
        if (V == 0) {
            const float* row = w ? wf + (size_t) r * BD : cf + (size_t) (r - BW) * BD;
            for (int i = lane; i < BD; i += 32) a += qs[i] * row[i];
        } else {
            const uint8_t* row = w ? pk_ring_row(wp, r, PK_RING) : pk_comp_row(cp, r - BW);
            if (V == 1) {
                if (w) for (int i = lane; i < BD; i += 32) a += qs[i] * pk_fp8_at(row, i);
                else for (int i = lane; i < BD; i += 32) a += qs[i] * pk_fp4_at(row, i);
            } else {
                float v[16];
                if (w) pk_fp8_load16(row, lane, v);
                else pk_fp4_load16(row, lane, v);
                for (int j = 0; j < 16; ++j) a += qs[lane * 16 + j] * v[j];
            }
        }
        a = warp_add(a);
        if (lane == 0) sc[r] = a * (1.0f / 22.627417f);
    }
    __syncthreads();
    float m = sinks[h];
    for (int r = threadIdx.x; r < BN; r += BT) m = fmaxf(m, sc[r]);
    m = block_reduce(m, red, true);
    float den = 0.f;
    for (int r = threadIdx.x; r < BN; r += BT) {
        const float e = expf(sc[r] - m);
        sc[r] = e;
        den += e;
    }
    den = block_reduce(den, red, false) + expf(sinks[h] - m);
    for (int i = threadIdx.x; i < BD; i += BT) {
        float a = 0.f;
        if (V == 0) {
            for (int r = 0; r < BW; ++r) a += sc[r] * wf[(size_t) r * BD + i];
            for (int r = 0; r < BC; ++r) a += sc[BW + r] * cf[(size_t) r * BD + i];
        } else {
            for (int r = 0; r < BW; ++r) a += sc[r] * pk_fp8_at(pk_ring_row(wp, r, PK_RING), i);
            for (int r = 0; r < BC; ++r) a += sc[BW + r] * pk_fp4_at(pk_comp_row(cp, r), i);
        }
        os[i] = a / den;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < BD; i += BT) out[(size_t) h * BD + i] = os[i];
}

}  // namespace

extern "C" int32_t dsp_row_bytes(int32_t fmt) {
    return fmt == PK_FP8 ? PK_FP8_ROW : fmt == PK_FP4 ? PK_FP4_ROW : fmt == PK_FP4P ? PK_KEY_ROW : 0;
}
extern "C" int32_t dsp_row_values(int32_t fmt) {
    return fmt == PK_FP8 || fmt == PK_FP4 ? PK_KV_D : fmt == PK_FP4P ? PK_KEY_D : 0;
}

extern "C" int32_t dsp_pack(int32_t fmt, const float* raw, uint64_t n, uint8_t* out, void* stream) {
    if (dsp_row_bytes(fmt) == 0 || n > 0x7fffffffu) return dsc_fail_(cudaErrorInvalidValue, "dsp_pack: fmt / n");
    if (n == 0) return 0;
    cudaStream_t s = (cudaStream_t) stream;
    const unsigned g = (unsigned) n;
    if (fmt == PK_FP8) k_pk_pack<PK_FP8, PK_KV_D, PK_FP8_ROW><<<g, PK_KV_D, 0, s>>>(raw, out);
    else if (fmt == PK_FP4) k_pk_pack<PK_FP4, PK_KV_D, PK_FP4_ROW><<<g, PK_KV_D, 0, s>>>(raw, out);
    else k_pk_pack<PK_FP4P, PK_KEY_D, PK_KEY_ROW><<<g, PK_KEY_D, 0, s>>>(raw, out);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsp_unpack(int32_t fmt, const uint8_t* rows, uint64_t n, float* out, int32_t how, void* stream) {
    if (dsp_row_bytes(fmt) == 0 || n > 0x7fffffffu) return dsc_fail_(cudaErrorInvalidValue, "dsp_unpack: fmt / n");
    if (n == 0) return 0;
    cudaStream_t s = (cudaStream_t) stream;
    const unsigned g = (unsigned) n;
    if (fmt == PK_FP8) k_pk_unpack<PK_FP8, PK_KV_D, PK_FP8_ROW><<<g, PK_KV_D, 0, s>>>(rows, out, how);
    else if (fmt == PK_FP4) k_pk_unpack<PK_FP4, PK_KV_D, PK_FP4_ROW><<<g, PK_KV_D, 0, s>>>(rows, out, how);
    else k_pk_unpack<PK_FP4P, PK_KEY_D, PK_KEY_ROW><<<g, PK_KEY_D, 0, s>>>(rows, out, how);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsp_bench_attn(int32_t variant, const float* q, const float* win_f, const float* comp_f,
                                  const uint8_t* win_p, const uint8_t* comp_p, const float* sinks, float* out,
                                  int32_t iters, double* out_ms) {
    if (variant < 0 || variant > 2 || iters < 1) return dsc_fail_(cudaErrorInvalidValue, "dsp_bench_attn");
    auto run = [&]() {
        auto f = variant == 0 ? k_pk_attn<0> : variant == 1 ? k_pk_attn<1> : k_pk_attn<2>;
        f<<<BH, BT>>>(q, win_f, comp_f, win_p, comp_p, sinks, out);
    };
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) run();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) run();
    CK(cudaEventRecord(b));
    CK(cudaGetLastError());
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    *out_ms = ms / iters;
    return 0;
}
