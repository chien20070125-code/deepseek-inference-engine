// See blas.h.
#include "blas.h"
#include "dsc.h"
#include <cublas_v2.h>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

int32_t dsc_fail_(cudaError_t e, const char* where);
void dsc_set_err_(const char* msg);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
struct Blas {
    cublasStatus_t (*create)(cublasHandle_t*);
    cublasStatus_t (*set_stream)(cublasHandle_t, cudaStream_t);
    cublasStatus_t (*gemm)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType,
                           int, const void*, cudaDataType, int, const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
    cublasStatus_t (*batch)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType, int,
                            long long, const void*, cudaDataType, int, long long, const void*, void*, cudaDataType, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t);
};
struct Card {
    std::mutex lock;
    cublasHandle_t hd = nullptr;
    cudaStream_t stream = nullptr;
};
constexpr int CARDS = 16, WAYS = 2;
std::mutex loading;
Blas blas = {};
Card cards[CARDS][WAYS];

int32_t bad(const char* what) {
    dsc_set_err_(what);
    return (int32_t) cudaErrorUnknown;
}
int32_t fail(cublasStatus_t s) {
    char m[64];
    snprintf(m, sizeof m, "cuBLAS status %d", (int) s);
    return bad(m);
}
bool load() {
    std::lock_guard<std::mutex> g(loading);
    if (blas.gemm) return true;
    const char* name = "cublas64_13.dll";
    HMODULE m = LoadLibraryA(name);
    const char* root = getenv("CUDA_PATH");
    for (const char* sub : {"\\bin\\x64\\", "\\bin\\"}) {
        if (m || !root) break;
        m = LoadLibraryExA((std::string(root) + sub + name).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    if (!m) return false;
    Blas t = {};
    t.create = (decltype(t.create)) GetProcAddress(m, "cublasCreate_v2");
    t.set_stream = (decltype(t.set_stream)) GetProcAddress(m, "cublasSetStream_v2");
    t.gemm = (decltype(t.gemm)) GetProcAddress(m, "cublasGemmEx");
    t.batch = (decltype(t.batch)) GetProcAddress(m, "cublasGemmStridedBatchedEx");
    if (!t.create || !t.set_stream || !t.gemm || !t.batch) return false;
    blas = t;
    return true;
}
// The handle of the current device; the caller holds its lock.
int32_t open(Card& c) {
    if (c.hd) return 0;
    if (!load()) return bad("cublas64_13.dll not found (PATH or CUDA_PATH)");
    const cublasStatus_t s = blas.create(&c.hd);
    return s == CUBLAS_STATUS_SUCCESS ? 0 : fail(s);
}
int32_t card(Card** c, int way) {
    int d = 0;
    CK(cudaGetDevice(&d));
    if (d >= CARDS || way < 0 || way >= WAYS) return bad("cuBLAS: too many devices, or no such way");
    *c = &cards[d][way];
    return 0;
}
}  // namespace

int32_t dsc_blas_start() {
    for (int way = 0; way < WAYS; ++way) {
        Card* c = nullptr;
        if (int32_t r = card(&c, way)) return r;
        std::lock_guard<std::mutex> g(c->lock);
        if (int32_t r = open(*c)) return r;
    }
    return 0;
}

int32_t dsc_mul(const DscMul& p, cudaStream_t s) {
    Card* c = nullptr;
    if (int32_t r = card(&c, p.way)) return r;
    std::lock_guard<std::mutex> hold(c->lock);
    if (int32_t r = open(*c)) return r;
    if (c->stream != s) {
        const cublasStatus_t r = blas.set_stream(c->hd, s);
        if (r != CUBLAS_STATUS_SUCCESS) return fail(r);
        c->stream = s;
    }
    const cudaDataType in = p.in32 ? CUDA_R_32F : CUDA_R_16F, out = p.out32 ? CUDA_R_32F : CUDA_R_16F;
    const cublasGemmAlgo_t how = p.in32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    const cublasOperation_t ta = p.ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb = p.tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasStatus_t r =
        p.count == 1 ? blas.gemm(c->hd, ta, tb, p.m, p.n, p.k, &p.alpha, p.a, in, (int) p.lda, p.b, in, (int) p.ldb, &p.beta, p.c, out, (int) p.ldc, CUBLAS_COMPUTE_32F, how)
                     : blas.batch(c->hd, ta, tb, p.m, p.n, p.k, &p.alpha, p.a, in, (int) p.lda, p.da, p.b, in, (int) p.ldb, p.db, &p.beta, p.c, out, (int) p.ldc, p.dc, p.count,
                                  CUBLAS_COMPUTE_32F, how);
    return r == CUBLAS_STATUS_SUCCESS ? 0 : fail(r);
}
