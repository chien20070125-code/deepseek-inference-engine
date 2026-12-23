// Large products on the tensor cores, by cuBLAS. The library (cublas64_13.dll) is looked for at run time, so that this one links without it.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Load the library and make this device's handle (kept until the process ends). dsc_gemm does it too, but then the first product waits.
int32_t dsc_blas_start();

// C = alpha A B, matrices by columns as BLAS has them: A (or its transpose: ta) m x k, B k x n, C m x n; `count` times over, product i with A + i da,
// B + i db, C + i dc (in values; the parts of C must not overlap). A and B are fp16, or fp32 (in32), C is fp16 or fp32 (out32), and the sums
// run in fp32. The last bits depend on the card and on the shape.
struct DscMul {
    int m, n, k;
    const void* a;
    int64_t lda;
    bool ta;
    const void* b;
    int64_t ldb;
    bool tb;
    void* c;
    int64_t ldc;
    bool in32, out32;
    int count;
    int64_t da, db, dc;
    float alpha;
    float beta = 0.f;  // C = alpha A B + beta C
    int way = 0;       // products whose streams run beside each other need different ones (0 or 1): each has a handle with work memory of its own
};
int32_t dsc_mul(const DscMul& p, cudaStream_t s);

// C[t][r] = sum_k X[t][k] W[r][k], n times over: W is rows x k, one row after the other; the rows of X are ldx values apart, those of C ldc.
struct DscGemm {
    int rows, k, t;
    const void* w;
    const void* x;
    int64_t ldx;
    void* c;
    int64_t ldc;
    int n;
    int64_t dw, dx, dc;
    bool in32, out32;
    float alpha = 1.f;
    int way = 0;
};
inline int32_t dsc_gemm(const DscGemm& g, cudaStream_t s) {
    return dsc_mul({g.rows, g.t, g.k, g.w, g.k, true, g.x, g.ldx, false, g.c, g.ldc, g.in32, g.out32, g.n, g.dw, g.dx, g.dc, g.alpha, 0.f, g.way}, s);
}
