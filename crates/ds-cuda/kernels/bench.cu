// Small measurements that help choose the engine design. Not used at run time.
#include "dsc.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

// Copies `total_bytes` between host and device in blocks of `block_bytes`, `iters` times,
// spread over `streams` CUDA streams. dir 0 = host to device, 1 = device to host.
// Returns the best iteration in GB/s (1e9 bytes).
extern "C" int32_t dsc_bench_copy(int32_t device, uint64_t total_bytes, uint64_t block_bytes, int32_t pinned,
                                  int32_t streams, int32_t iters, int32_t dir, double* out_gbps) {
    CK(cudaSetDevice(device));
    if (streams < 1) streams = 1;
    unsigned char* host = nullptr;
    if (pinned) {
        CK(cudaHostAlloc((void**) &host, total_bytes, cudaHostAllocDefault));
    } else {
        host = (unsigned char*) malloc(total_bytes);
        if (!host) return dsc_fail_(cudaErrorMemoryAllocation, "malloc");
    }
    for (uint64_t i = 0; i < total_bytes; i += 4096) host[i] = (unsigned char) (i >> 12);
    unsigned char* dev = nullptr;
    CK(cudaMalloc(&dev, total_bytes));
    CK(cudaMemset(dev, 1, total_bytes));
    std::vector<cudaStream_t> st(streams);
    for (auto& s : st) CK(cudaStreamCreate(&s));
    double best = 0.0;
    for (int it = 0; it < iters + 1; ++it) {  // first pass is a warm-up
        auto t0 = std::chrono::steady_clock::now();
        int k = 0;
        for (uint64_t off = 0; off < total_bytes; off += block_bytes, ++k) {
            uint64_t n = total_bytes - off < block_bytes ? total_bytes - off : block_bytes;
            if (dir == 0) CK(cudaMemcpyAsync(dev + off, host + off, n, cudaMemcpyHostToDevice, st[k % streams]));
            else CK(cudaMemcpyAsync(host + off, dev + off, n, cudaMemcpyDeviceToHost, st[k % streams]));
        }
        for (auto& s : st) CK(cudaStreamSynchronize(s));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double gbps = (double) total_bytes / 1e9 / sec;
        if (it > 0 && gbps > best) best = gbps;
    }
    for (auto& s : st) CK(cudaStreamDestroy(s));
    CK(cudaFree(dev));
    if (pinned) CK(cudaFreeHost(host)); else free(host);
    *out_gbps = best;
    return 0;
}

// Page-locks `total_bytes` of host RAM with cudaHostAlloc, touches every page, frees it.
// Tells how much RAM can be pinned on this machine and how long that takes.
extern "C" int32_t dsc_bench_pin(int32_t device, uint64_t total_bytes, double* alloc_sec, double* touch_sec, double* free_sec) {
    CK(cudaSetDevice(device));
    unsigned char* host = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    CK(cudaHostAlloc((void**) &host, total_bytes, cudaHostAllocDefault));
    auto t1 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < total_bytes; i += 4096) host[i] = (unsigned char) (i >> 12);
    auto t2 = std::chrono::steady_clock::now();
    CK(cudaFreeHost(host));
    auto t3 = std::chrono::steady_clock::now();
    *alloc_sec = std::chrono::duration<double>(t1 - t0).count();
    *touch_sec = std::chrono::duration<double>(t2 - t1).count();
    *free_sec = std::chrono::duration<double>(t3 - t2).count();
    return 0;
}

// Holds `count` page-locked allocations of `chunk_bytes` each in this one process.
extern "C" int32_t dsc_bench_pin_chunks(uint64_t chunk_bytes, int32_t count, uint32_t flags, int32_t* n_ok, double* alloc_sec,
                                        double* touch_sec, double* free_sec, char* err_text, int32_t err_len) {
    std::vector<unsigned char*> blocks;
    if (err_text && err_len > 0) err_text[0] = 0;
    double al = 0.0;
    for (int i = 0; i < count; ++i) {
        unsigned char* p = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaHostAlloc((void**) &p, chunk_bytes, flags);
        al += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            if (err_text && err_len > 0) snprintf(err_text, err_len, "allocation %d of %d (%.2f GiB each, %.2f GiB already held): %s", i + 1, count,
                                                  (double) chunk_bytes / (1 << 30), (double) i * chunk_bytes / (1 << 30), cudaGetErrorString(e));
            cudaGetLastError();
            break;
        }
        blocks.push_back(p);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (auto* p : blocks)
        for (uint64_t i = 0; i < chunk_bytes; i += 4096) p[i] = (unsigned char) (i >> 12);
    auto t2 = std::chrono::steady_clock::now();
    int32_t rc = 0;
    for (auto* p : blocks) {
        cudaError_t e = cudaFreeHost(p);
        if (e != cudaSuccess && !rc) rc = dsc_fail_(e, "cudaFreeHost");
    }
    auto t3 = std::chrono::steady_clock::now();
    *n_ok = (int32_t) blocks.size();
    *alloc_sec = al;
    *touch_sec = std::chrono::duration<double>(t2 - t1).count();
    *free_sec = std::chrono::duration<double>(t3 - t2).count();
    return rc;
}
