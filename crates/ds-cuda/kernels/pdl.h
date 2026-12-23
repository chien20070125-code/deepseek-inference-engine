// Programmatic dependent launch: a kernel launched by pdl_launch may start while the one before it still runs. It reads weights at once,
// and calls after_previous() in every block before it touches anything else: that returns when the kernel before has ended and its writes
// can be seen. What it reads after that must not be behind a `const ... __restrict__` pointer or __ldg: such loads count as constant for
// the whole kernel and may be moved up.
#pragma once
#include <cuda_runtime.h>

static __device__ __forceinline__ void let_next_start() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
static __device__ __forceinline__ void after_previous() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

template <class... P, class... A>
static cudaError_t pdl_launch(void (*k)(P...), dim3 grid, int threads, void* stream, A... args) {
    cudaLaunchConfig_t c = {};
    c.gridDim = grid;
    c.blockDim = dim3(threads);
    c.stream = (cudaStream_t) stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    return cudaLaunchKernelEx(&c, k, ((P) args)...);
}
