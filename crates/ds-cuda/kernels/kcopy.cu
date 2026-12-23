// Copies and clears by kernels (kcopy.h).
#include "kcopy.h"
#include "dsc.h"

int32_t dsc_fail_(cudaError_t e, const char* where);

namespace {
template <class T>
__global__ void k_copy(const T* __restrict__ from, T* __restrict__ to, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = from[i];
}
__global__ void k_zero(uint4* to, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = make_uint4(0, 0, 0, 0);
}
unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }
int32_t done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? 0 : dsc_fail_(e, what);
}
}  // namespace

int32_t dsc_kcopy(void* to, const void* from, size_t bytes, cudaStream_t s) {
    const uintptr_t a = (uintptr_t) to | (uintptr_t) from | bytes;
    if (a & 3) return dsc_fail_(cudaErrorInvalidValue, "dsc_kcopy: not whole aligned words");
    if (a & 15) k_copy<uint32_t><<<blocks(bytes / 4), 256, 0, s>>>((const uint32_t*) from, (uint32_t*) to, bytes / 4);
    else k_copy<uint4><<<blocks(bytes / 16), 256, 0, s>>>((const uint4*) from, (uint4*) to, bytes / 16);
    return done("dsc_kcopy");
}
int32_t dsc_kzero(void* to, size_t bytes, cudaStream_t s) {
    if (((uintptr_t) to | bytes) & 15) return dsc_fail_(cudaErrorInvalidValue, "dsc_kzero: not whole aligned 16 bytes");
    k_zero<<<blocks(bytes / 16), 256, 0, s>>>((uint4*) to, bytes / 16);
    return done("dsc_kzero");
}
extern "C" int32_t dsra_kcopy(void* to, const void* from, uint64_t bytes, void* stream) { return dsc_kcopy(to, from, bytes, (cudaStream_t) stream); }
