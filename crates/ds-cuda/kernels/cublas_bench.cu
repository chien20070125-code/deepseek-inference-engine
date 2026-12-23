// Prefill benchmark: decode experts to f16 in VRAM and multiply M rows per expert with cuBLAS half-precision GEMM.
// Only compiled with the cargo feature `cublas`. Not used at run time; it answers "what does a prompt read cost if the
// experts are decoded to f16 and run through tensor-core GEMMs".
#include "dsc.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
void dsc_set_err_(const char* msg);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CB(call) do { cublasStatus_t s_ = (call); if (s_ != CUBLAS_STATUS_SUCCESS) { char m_[128]; snprintf(m_, sizeof m_, "%s: cublas status %d", #call, (int) s_); dsc_set_err_(m_); return (int32_t) cudaErrorUnknown; } } while (0)

namespace {
const int I = 2304, D = 5120;

__global__ void k_swiglu(const __half* g, const __half* u, __half* h, size_t n) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = __half2float(g[i]), b = __half2float(u[i]);
    h[i] = __float2half_rn(a / (1.0f + __expf(-a)) * b);
}
__global__ void k_fill(__half* x, size_t n, unsigned seed) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = (unsigned) i * 2654435761u + seed;
    v ^= v >> 15; v *= 2246822519u; v ^= v >> 13;
    x[i] = __float2half_rn(((v & 0xffff) / 65535.0f - 0.5f) * 0.5f);
}

struct Set {  // decoded f16 weights of one expert
    __half *g, *u, *d;
};
struct Act {  // activations of M rows
    __half *x, *g, *u, *h, *y;
};

// C(rows x M) = W(rows x K, row-major = K x rows column-major, transposed) * X(K x M)
cublasStatus_t gemm(cublasHandle_t hd, const __half* w, int rows, int k, const __half* x, int m, __half* c, bool acc16) {
    const float a32 = 1.0f, b32 = 0.0f;
    const __half a16 = __float2half(1.0f), b16 = __float2half(0.0f);
    return cublasGemmEx(hd, CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k, acc16 ? (const void*) &a16 : (const void*) &a32, w, CUDA_R_16F, k, x, CUDA_R_16F, k,
                        acc16 ? (const void*) &b16 : (const void*) &b32, c, CUDA_R_16F, rows, acc16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
}  // namespace

extern "C" int32_t dsc_bench_prefill(const void* experts, uint64_t gu, uint64_t dn, int32_t fg, int32_t fd, int32_t n, int32_t m, int32_t mode, int32_t contend,
                                     int32_t acc16, int32_t iters, double* out) {
    const uint64_t eb = 2 * gu + dn;
    const size_t wn = (size_t) I * D;  // values per matrix
    uint8_t* q = nullptr;
    CK(cudaMalloc(&q, eb * n));
    CK(cudaMemcpy(q, experts, eb * n, cudaMemcpyHostToDevice));
    const int NS = 4;  // decoded weight sets; the pipeline uses 2, the GEMM-alone loop cycles through 4 (4 x 70 MB >> 96 MB L2)
    Set sets[NS];
    for (auto& s : sets) { CK(cudaMalloc(&s.g, wn * 2)); CK(cudaMalloc(&s.u, wn * 2)); CK(cudaMalloc(&s.d, wn * 2)); }
    Act act[2];
    for (auto& a : act) {
        CK(cudaMalloc(&a.x, (size_t) D * m * 2)); CK(cudaMalloc(&a.g, (size_t) I * m * 2)); CK(cudaMalloc(&a.u, (size_t) I * m * 2));
        CK(cudaMalloc(&a.h, (size_t) I * m * 2)); CK(cudaMalloc(&a.y, (size_t) D * m * 2));
        k_fill<<<(unsigned) (((size_t) D * m + 255) / 256), 256>>>(a.x, (size_t) D * m, 17);
    }
    cudaStream_t sg, sd;
    CK(cudaStreamCreateWithFlags(&sg, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking));
    cublasHandle_t hd;
    CB(cublasCreate(&hd));
    CB(cublasSetStream(hd, sg));
    cudaEvent_t t0, t1, dec_done[2], gemm_done[2];
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&dec_done[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&gemm_done[i], cudaEventDisableTiming)); }

    auto decode = [&](int e, const Set& s, cudaStream_t st) -> int32_t {
        const uint8_t* b = q + (uint64_t) e * eb;
        int32_t rc = dsc_dequant(fg, b, gu, nullptr, (uint16_t*) s.g, st);
        if (!rc) rc = dsc_dequant(fg, b + gu, gu, nullptr, (uint16_t*) s.u, st);
        if (!rc) rc = dsc_dequant(fd, b + 2 * gu, dn, nullptr, (uint16_t*) s.d, st);
        return rc;
    };
    auto expert_gemms = [&](const Set& s, const Act& a) -> int32_t {
        CB(gemm(hd, s.g, I, D, a.x, m, a.g, acc16));
        CB(gemm(hd, s.u, I, D, a.x, m, a.u, acc16));
        k_swiglu<<<(unsigned) (((size_t) I * m + 255) / 256), 256, 0, sg>>>(a.g, a.u, a.h, (size_t) I * m);
        CB(gemm(hd, s.d, D, I, a.h, m, a.y, acc16));
        return 0;
    };
    auto ms = [&](cudaStream_t st, int* rc_out) {
        float v = 0; cudaEventRecord(t1, st); cudaEventSynchronize(t1); *rc_out = (int) cudaEventElapsedTime(&v, t0, t1); return (double) v;
    };
    int rc = 0;
    // warm-up and correctness check: expert 0, gate output column 0 (first 4 rows) against an f64 dot of the decoded weights
    if ((rc = decode(0, sets[0], sg))) return rc;
    if ((rc = expert_gemms(sets[0], act[0]))) return rc;
    CK(cudaStreamSynchronize(sg));
    {
        std::vector<__half> w(4 * (size_t) D), x(D), g(I * (size_t) m);
        CK(cudaMemcpy(w.data(), sets[0].g, w.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(x.data(), act[0].x, x.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g.data(), act[0].g, g.size() * 2, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int r = 0; r < 4; ++r) {
            double s = 0, mag = 0;
            for (int k = 0; k < D; ++k) { double p = (double) __half2float(w[(size_t) r * D + k]) * (double) __half2float(x[k]); s += p; mag += fabs(p); }
            worst = std::max(worst, fabs(s - (double) __half2float(g[r])) / std::max(mag, 1e-30));
        }
        // down projection, row 0..3 of the output, column m-1
        std::vector<__half> hcol(I), wd(4 * (size_t) I), ycol(4);
        CK(cudaMemcpy(hcol.data(), act[0].h + (size_t) (m - 1) * I, I * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wd.data(), sets[0].d, wd.size() * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < 4; ++r) {
            CK(cudaMemcpy(&ycol[r], act[0].y + (size_t) (m - 1) * D + r, 2, cudaMemcpyDeviceToHost));
            double s = 0, mag = 0;
            for (int k = 0; k < I; ++k) { double p = (double) __half2float(wd[(size_t) r * I + k]) * (double) __half2float(hcol[k]); s += p; mag += fabs(p); }
            worst = std::max(worst, fabs(s - (double) __half2float(ycol[r])) / std::max(mag, 1e-30));
        }
        out[5] = worst;
    }

    // (1) decode alone: n experts x 3 matrices, `iters` passes
    CK(cudaEventRecord(t0, sg));
    for (int it = 0; it < iters; ++it) for (int e = 0; e < n; ++e) if ((rc = decode(e, sets[e % NS], sg))) return rc;
    out[0] = ms(sg, &rc) / ((double) iters * n);
    // (2) GEMMs alone (SwiGLU separately timed)
    CK(cudaEventRecord(t0, sg));
    for (int it = 0; it < iters; ++it) for (int e = 0; e < n; ++e) {
        const Set& s = sets[e % NS];
        CB(gemm(hd, s.g, I, D, act[0].x, m, act[0].g, acc16));
        CB(gemm(hd, s.u, I, D, act[0].x, m, act[0].u, acc16));
        CB(gemm(hd, s.d, D, I, act[0].h, m, act[0].y, acc16));
    }
    double gemm_ms = ms(sg, &rc) / ((double) iters * n);
    out[1] = gemm_ms;
    out[2] = 2.0 * 3.0 * I * (double) D * m / (gemm_ms * 1e-3) / 1e12;
    CK(cudaEventRecord(t0, sg));
    for (int it = 0; it < iters; ++it) for (int e = 0; e < n; ++e)
        k_swiglu<<<(unsigned) (((size_t) I * m + 255) / 256), 256, 0, sg>>>(act[0].g, act[0].u, act[0].h, (size_t) I * m);
    out[6] = ms(sg, &rc) / ((double) iters * n);

    // (3) end to end, optionally with a second thread copying page-locked RAM to the GPU at full rate
    std::atomic<bool> stop(false), started(false);
    std::atomic<uint64_t> copied(0);
    std::atomic<double> copy_sec(0.0);
    std::thread th;
    unsigned char* pin = nullptr;
    void* dbuf = nullptr;
    const uint64_t CH = 128ull << 20;
    if (contend) {
        CK(cudaHostAlloc((void**) &pin, 2 * CH, cudaHostAllocDefault));
        for (uint64_t i = 0; i < 2 * CH; i += 4096) pin[i] = 1;
        CK(cudaMalloc(&dbuf, 2 * CH));
        th = std::thread([&] {
            cudaStream_t s0, s1;
            cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
            started = true;
            auto t = std::chrono::steady_clock::now();
            uint64_t bytes = 0;
            while (!stop) {
                cudaMemcpyAsync(dbuf, pin, CH, cudaMemcpyHostToDevice, s0);
                cudaMemcpyAsync((char*) dbuf + CH, pin + CH, CH, cudaMemcpyHostToDevice, s1);
                cudaStreamSynchronize(s0);
                cudaStreamSynchronize(s1);
                bytes += 2 * CH;
            }
            copy_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            copied = bytes;
            cudaStreamDestroy(s0);
            cudaStreamDestroy(s1);
        });
        while (!started) std::this_thread::yield();
    }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t0, sg));
    for (int it = 0; it < iters; ++it) {
        for (int e = 0; e < n; ++e) {
            const int s = e & 1;
            if (mode == 0) {
                if ((rc = decode(e, sets[s], sg))) break;
                if ((rc = expert_gemms(sets[s], act[s]))) break;
            } else {
                // decode of expert e waits until the GEMMs that used this set (expert e - 2) are done
                if (e >= 2 || it > 0) CK(cudaStreamWaitEvent(sd, gemm_done[s], 0));
                if ((rc = decode(e, sets[s], sd))) break;
                CK(cudaEventRecord(dec_done[s], sd));
                CK(cudaStreamWaitEvent(sg, dec_done[s], 0));
                if ((rc = expert_gemms(sets[s], act[s]))) break;
                CK(cudaEventRecord(gemm_done[s], sg));
            }
        }
        if (rc) break;
    }
    double e2e = ms(sg, &rc);
    CK(cudaDeviceSynchronize());
    out[3] = e2e / ((double) iters * n);
    out[4] = 0.0;
    if (contend) {
        stop = true;
        th.join();
        out[4] = copy_sec > 0 ? (double) copied / 1e9 / copy_sec : 0.0;
        cudaFreeHost(pin);
        cudaFree(dbuf);
    }
    cublasDestroy(hd);
    for (auto& s : sets) { cudaFree(s.g); cudaFree(s.u); cudaFree(s.d); }
    for (auto& a : act) { cudaFree(a.x); cudaFree(a.g); cudaFree(a.u); cudaFree(a.h); cudaFree(a.y); }
    cudaFree(q);
    cudaStreamDestroy(sg);
    cudaStreamDestroy(sd);
    return rc;
}
