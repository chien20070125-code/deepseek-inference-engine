// Device / page-locked memory helpers and the memory-bandwidth floor measurement.
#include "dsc.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

// Of an allocation that fails, whose caller may do with less or with other memory: the runtime keeps the error as the thread's last one, and the check behind the next
// launch would find it there.
static int32_t failed_alloc(cudaError_t e, const char* where) {
    if (e == cudaSuccess) return 0;
    (void) cudaGetLastError();
    return dsc_fail_(e, where);
}

extern "C" int32_t dsc_malloc(void** out, uint64_t bytes) { return failed_alloc(cudaMalloc(out, bytes), "cudaMalloc"); }
extern "C" int32_t dsc_free(void* p) { CK(cudaFree(p)); return 0; }
extern "C" int32_t dsc_h2d(void* dst, const void* src, uint64_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); return 0; }
extern "C" int32_t dsc_d2h(void* dst, const void* src, uint64_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); return 0; }
extern "C" int32_t dsc_sync(void) { CK(cudaDeviceSynchronize()); return 0; }

extern "C" int32_t dsc_host_alloc(void** out, uint64_t bytes) {
    return failed_alloc(cudaHostAlloc(out, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
}
extern "C" int32_t dsc_host_free(void* p) { CK(cudaFreeHost(p)); return 0; }

extern "C" int32_t dsc_host_device_ptr(void* host, void** out, int32_t* ok) {
    int dev = 0, can = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&can, cudaDevAttrCanMapHostMemory, dev));
    *ok = 0;
    *out = nullptr;
    if (!can) return 0;
    CK(cudaHostGetDevicePointer(out, host, 0));
    *ok = 1;
    return 0;
}

// Grid-stride streaming read, 4 independent uint4 loads in flight per thread.
__global__ void k_read_gs(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        uint4 a = __ldg(p + i), b = __ldg(p + i + stride), c = __ldg(p + i + 2 * stride), d = __ldg(p + i + 3 * stride);
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n; i += stride) { uint4 a = __ldg(p + i); acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;  // practically never; keeps the loads alive
}

// Grid-stride with U loads in flight and a chosen block size.
template <int U>
__global__ void k_read_gsu(const uint4* __restrict__ p, size_t n, unsigned* out) {
    unsigned acc = 0;
    size_t stride = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * stride < n; i += U * stride) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __ldcs(p + i + u * stride);
#pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n; i += stride) { uint4 a = __ldcs(p + i); acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;
}

// Each block reads its own contiguous chunk (like one CTA reading a run of weight rows); U loads in flight.
template <int U>
__global__ void k_read_chunk(const uint4* __restrict__ p, size_t n, size_t per_block, unsigned* out) {
    unsigned acc = 0;
    size_t s = (size_t) blockIdx.x * per_block, e = s + per_block;
    if (e > n) e = n;
    size_t i = s + threadIdx.x;
    for (; i + (U - 1) * blockDim.x < e; i += U * blockDim.x) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = __ldg(p + i + u * blockDim.x);
#pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < e; i += blockDim.x) { uint4 a = __ldg(p + i); acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) out[blockIdx.x] = acc;
}

__global__ void k_fill_hash(uint4* p, size_t n) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned long long z = (i + 1) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        unsigned long long w = z * 0xD6E8FEB86659FD93ull;
        p[i] = make_uint4((unsigned) z, (unsigned) (z >> 32), (unsigned) w, (unsigned) (w >> 32));
    }
}

extern "C" int32_t dsc_bench_membw(uint64_t bytes, int32_t variant, int32_t blocks_per_sm, int32_t iters, double* out_ms) {
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int bps_arg = blocks_per_sm;
    if (blocks_per_sm <= 0) blocks_per_sm = 4;
    size_t n = bytes / 16;
    unsigned char *a = nullptr, *b = nullptr;
    unsigned* out = nullptr;
    CK(cudaMalloc(&a, n * 16));
    if (variant == 2) CK(cudaMalloc(&b, n * 16));
    CK(cudaMalloc(&out, 1 << 20));
    if (getenv("DSRS_MEMBW_CONST")) { CK(cudaMemset(a, 0x5a, n * 16)); }  // the old constant fill, for comparison
    else { k_fill_hash<<<1024, 256>>>((uint4*) a, n); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }  // pseudo-random bytes, like weights
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    int threads = 512;
    int blocks = sms * blocks_per_sm;
    // chunk variant: many more blocks than resident slots, each a 1 MiB chunk
    size_t per_block = (size_t) (variant != 0 && variant != 2 && bps_arg > 0 ? bps_arg : 1024) * 1024 / 16;
    int cblocks = (int) ((n + per_block - 1) / per_block);
    float total = 0.f;
    // warm-up: about 50 passes so the memory and core clocks have ramped up before timing
    const int warm = getenv("DSRS_MEMBW_WARM") ? atoi(getenv("DSRS_MEMBW_WARM")) : 50;
    for (int it = 0; it < iters + warm; ++it) {
        CK(cudaEventRecord(e0));
        if (variant == 0) k_read_gs<<<blocks, threads>>>((const uint4*) a, n, out);
        else if (variant == 8) k_read_gsu<8><<<blocks, 256>>>((const uint4*) a, n, out);
        else if (variant == 9) k_read_gsu<2><<<blocks, 256>>>((const uint4*) a, n, out);
        else if (variant == 10) k_read_gsu<4><<<blocks, 1024>>>((const uint4*) a, n, out);
        else if (variant == 1) k_read_chunk<4><<<cblocks, threads>>>((const uint4*) a, n, per_block, out);
        else if (variant == 3) k_read_chunk<1><<<cblocks, threads>>>((const uint4*) a, n, per_block, out);
        else if (variant == 4) k_read_chunk<2><<<cblocks, threads>>>((const uint4*) a, n, per_block, out);
        else if (variant == 5) k_read_chunk<8><<<cblocks, threads>>>((const uint4*) a, n, per_block, out);
        else if (variant == 6) k_read_chunk<4><<<cblocks, 256>>>((const uint4*) a, n, per_block, out);
        else if (variant == 7) k_read_chunk<4><<<cblocks, 1024>>>((const uint4*) a, n, per_block, out);
        else CK(cudaMemcpyAsync(b, a, n * 16, cudaMemcpyDeviceToDevice));
        CK(cudaGetLastError());
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (it >= warm) total += ms;
    }
    *out_ms = total / iters;
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(a));
    if (b) CK(cudaFree(b));
    CK(cudaFree(out));
    return 0;
}
