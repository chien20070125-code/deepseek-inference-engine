// Copies between device memory and page-locked host memory by kernels. The driver's copies (cudaMemcpyAsync) of all streams share the queues of
// the copy engines: a small one waits behind the hundreds of MB of experts that are on their way for the next layer. These do not.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Whole words, 4-byte aligned; 16 bytes at a time if everything is a multiple of 16. Host memory: page-locked (cudaHostAlloc).
int32_t dsc_kcopy(void* to, const void* from, size_t bytes, cudaStream_t s);
int32_t dsc_kzero(void* to, size_t bytes, cudaStream_t s);  // device memory, multiples of 16 bytes
