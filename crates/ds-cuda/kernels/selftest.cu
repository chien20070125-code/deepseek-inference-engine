#include "dsc.h"
#include <cuda_runtime.h>
#include <cstring>
#include <cstdio>

static thread_local char g_err[256] = "";

// Shared by every kernel file: records the error text and returns the code.
int32_t dsc_fail_(cudaError_t e, const char* where) {
    snprintf(g_err, sizeof(g_err), "%s: %s", where, cudaGetErrorString(e));
    return (int32_t) e;
}
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

void dsc_set_err_(const char* msg) { snprintf(g_err, sizeof(g_err), "%s", msg); }

extern "C" const char* dsc_last_error(void) { return g_err; }

extern "C" int32_t dsc_device_count(int32_t* out) {
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    *out = n;
    return 0;
}

extern "C" int32_t dsc_device_info(int32_t device, DscDeviceInfo* out) {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, device));
    CK(cudaSetDevice(device));
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    memset(out, 0, sizeof(*out));
    strncpy(out->name, p.name, sizeof(out->name) - 1);
    out->total_bytes = tot;
    out->free_bytes = fr;
    out->cc_major = p.major;
    out->cc_minor = p.minor;
    return 0;
}

__global__ void k_saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

extern "C" int32_t dsc_selftest_saxpy(int32_t device, int32_t n, float a, const float* x, float* y) {
    CK(cudaSetDevice(device));
    float *dx = nullptr, *dy = nullptr;
    CK(cudaMalloc(&dx, (size_t) n * sizeof(float)));
    CK(cudaMalloc(&dy, (size_t) n * sizeof(float)));
    CK(cudaMemcpy(dx, x, (size_t) n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, y, (size_t) n * sizeof(float), cudaMemcpyHostToDevice));
    k_saxpy<<<(n + 255) / 256, 256>>>(n, a, dx, dy);
    CK(cudaGetLastError());
    CK(cudaMemcpy(y, dy, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
    return 0;
}
