// Inside a kernel: wait for what the host brings while the graph runs. All threads of every block call await_host before they read it. The loads
// after it must stay behind its barrier. Plain ones do, for the compiler as well as in the memory model of PTX; those from a
// `const ... __restrict__` pointer or by __ldg need not, they count as constant for the whole kernel (ld.global.nc).
#pragma once
#include <cuda_runtime.h>
#include "stage.h"

// Only the first block asks the host, and it tells the others through a word on the card: the bus serves reads of one address one after the
// other, 0.6 us each. What the host wrote before its flag can be seen by whoever has the flag by an acquiring load, and by those that hear of it
// in the same way; a system-wide fence instead would take 5 us more while an expert is copied.
static __device__ __forceinline__ void await_host(const DslAwait& a) {
    if (threadIdx.x == 0 && *(const volatile uint32_t*) a.err == 0) {
        const bool first = blockIdx.x + blockIdx.y + blockIdx.z == 0;
        const uint32_t want = *a.seq;
        const long long t0 = clock64();
        for (;;) {
            uint32_t v;
            if (first) asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(&a.there->seq) : "memory");
            else asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.seen) : "memory");
            if (v == want) break;
            if (clock64() - t0 > DSS_WAIT_CYCLES) {
                *a.err = a.code;
                break;
            }
        }
        if (first && a.seen) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(a.seen), "r"(want) : "memory");
    }
    __syncthreads();
}
