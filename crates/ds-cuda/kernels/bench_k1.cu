// Decode-path benchmarks: fused GEMV over a large pool, token equivalent of the expert
// part (sustained / bursty), cost of experts that are not in VRAM.
#include "dsc.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
struct Ev {
    cudaEvent_t a = nullptr, b = nullptr;
    ~Ev() { if (a) cudaEventDestroy(a); if (b) cudaEventDestroy(b); }
};
struct DevMem {
    std::vector<void*> p;
    ~DevMem() { for (void* q : p) cudaFree(q); }
    void* add(void* q) { p.push_back(q); return q; }
};
}  // namespace

extern "C" int32_t dsc_bench_gemv(int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                                  int32_t rows, int32_t k, int32_t t, int32_t jpl, int32_t n_launch,
                                  const float* x, float* y, double* out_ms) {
    if (jpl < 1 || jpl > DSC_MAX_JOBS) return dsc_fail_(cudaErrorInvalidValue, "dsc_bench_gemv: jobs");
    Ev ev;
    CK(cudaEventCreate(&ev.a));
    CK(cudaEventCreate(&ev.b));
    DscGemvJob jobs[DSC_MAX_JOBS];
    long long next = 0;
    auto one = [&]() -> int32_t {
        for (int j = 0; j < jpl; ++j) {
            jobs[j].w = (const unsigned char*) pool + (uint64_t) (next % n_mats) * mat_bytes;
            jobs[j].x = x;
            jobs[j].y = y + (size_t) j * t * rows;
            ++next;
        }
        return dsc_gemv(fmt, variant, jobs, jpl, rows, k, t, nullptr);
    };
    for (int i = 0; i < 20; ++i) CKD(one());
    CK(cudaEventRecord(ev.a));
    for (int i = 0; i < n_launch; ++i) CKD(one());
    CK(cudaEventRecord(ev.b));
    CK(cudaEventSynchronize(ev.b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
    *out_ms = ms / n_launch;
    return 0;
}

// Records one layer: gate+up of 6 experts (12 jobs, one launch), SwiGLU, down (6 jobs), combine.
static int32_t layer_launches(const DscTokLayer& L, int t, const float* x, float* gu, float* h, float* dout, float* out,
                              cudaStream_t s, int n_exp) {
    const int I = 2304, D = 5120;
    DscGemvJob jobs[DSC_MAX_JOBS];
    for (int e = 0; e < n_exp; ++e) {
        jobs[2 * e] = {L.gate[e], x, gu + (size_t) (2 * e) * t * I};
        jobs[2 * e + 1] = {L.up[e], x, gu + (size_t) (2 * e + 1) * t * I};
    }
    CKD(dsc_gemv(L.fmt_gu, -1, jobs, 2 * n_exp, I, D, t, s));
    CKD(dsc_swiglu(gu, h, n_exp, t * I, s));
    for (int e = 0; e < n_exp; ++e) jobs[e] = {L.down[e], h + (size_t) e * t * I, dout + (size_t) e * t * D};
    CKD(dsc_gemv(L.fmt_down, -1, jobs, n_exp, D, I, t, s));
    CKD(dsc_combine(dout, out, n_exp, t * D, s));
    return 0;
}

// Distinct mode: row r of the T rows uses its own 6 experts (L[r]); the GEMV runs with T = 1 over 12 * T gate/up jobs and 6 * T
// down jobs. This is what T rows of different tokens (speculative verification, two conversations) really read: T times the bytes.
static int32_t layer_launches_distinct(const DscTokLayer* const* Lr, int t, const float* x, float* gu, float* h, float* dout,
                                       float* out, cudaStream_t s, int n_exp) {
    const int I = 2304, D = 5120;
    DscGemvJob jobs[DSC_MAX_JOBS];
    int n = 0;
    for (int r = 0; r < t; ++r)
        for (int e = 0; e < n_exp; ++e) {
            jobs[n++] = {Lr[r]->gate[e], x + (size_t) r * D, gu + (size_t) (2 * e * t + r) * I};
            jobs[n++] = {Lr[r]->up[e], x + (size_t) r * D, gu + (size_t) ((2 * e + 1) * t + r) * I};
        }
    CKD(dsc_gemv(Lr[0]->fmt_gu, -1, jobs, n, I, D, 1, s));
    CKD(dsc_swiglu(gu, h, n_exp, t * I, s));
    n = 0;
    for (int r = 0; r < t; ++r)
        for (int e = 0; e < n_exp; ++e) jobs[n++] = {Lr[r]->down[e], h + (size_t) (e * t + r) * I, dout + (size_t) (e * t + r) * D};
    CKD(dsc_gemv(Lr[0]->fmt_down, -1, jobs, n, D, I, 1, s));
    CKD(dsc_combine(dout, out, n_exp, t * D, s));
    return 0;
}

extern "C" int32_t dsc_bench_token(const DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t mode,
                                   double period_ms, int32_t iters, int32_t distinct, double* out) {
    const int I = 2304, D = 5120;
    if (t < 1 || n_var < 1 || (distinct && (n_var < t || 12 * t > DSC_MAX_JOBS))) return dsc_fail_(cudaErrorInvalidValue, "dsc_bench_token: distinct mode needs n_var >= T and T <= 5");
    DevMem m;
    float *x, *gu, *h, *dout, *o;
    CK(cudaMalloc(&x, (size_t) t * D * 4)); m.add(x);
    CK(cudaMalloc(&gu, (size_t) 12 * t * I * 4)); m.add(gu);
    CK(cudaMalloc(&h, (size_t) 6 * t * I * 4)); m.add(h);
    CK(cudaMalloc(&dout, (size_t) 6 * t * D * 4)); m.add(dout);
    CK(cudaMalloc(&o, (size_t) t * D * 4)); m.add(o);
    {
        std::vector<float> hx((size_t) t * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float) ((i * 2654435761u) % 2001) / 1000.f - 1.f;
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<cudaGraphExec_t> ex(n_var, nullptr);
    int32_t rc = 0;
    for (int v = 0; v < n_var && rc == 0; ++v) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < n_layers && rc == 0; ++l) {
            if (!distinct) rc = layer_launches(layers[v * n_layers + l], t, x, gu, h, dout, o, s, 6);
            else {
                const DscTokLayer* Lr[8];
                for (int r = 0; r < t; ++r) Lr[r] = &layers[((v + r) % n_var) * n_layers + l];
                rc = layer_launches_distinct(Lr, t, x, gu, h, dout, o, s, 6);
            }
        }
        cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (rc) break;
        CK(ce);
        CK(cudaGraphInstantiate(&ex[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    Ev ev;
    if (rc == 0) {
        CK(cudaEventCreate(&ev.a));
        CK(cudaEventCreate(&ev.b));
        for (int i = 0; i < 2 * n_var + 4; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
        CK(cudaStreamSynchronize(s));
        if (mode == 0) {
            CK(cudaEventRecord(ev.a, s));
            for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
            CK(cudaEventRecord(ev.b, s));
            CK(cudaEventSynchronize(ev.b));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
            out[0] = ms / iters;
        } else {
            // Idle first so the card can drop its clock, as between replies.
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            auto tick = std::chrono::steady_clock::now();
            const auto per = std::chrono::duration<double, std::milli>(period_ms);
            for (int i = 0; i < iters; ++i) {
                tick += std::chrono::duration_cast<std::chrono::steady_clock::duration>(per);
                while (std::chrono::steady_clock::now() < tick) {}
                CK(cudaEventRecord(ev.a, s));
                CK(cudaGraphLaunch(ex[i % n_var], s));
                CK(cudaEventRecord(ev.b, s));
                CK(cudaEventSynchronize(ev.b));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
                out[i] = ms;
            }
        }
    }
    for (auto e : ex) if (e) cudaGraphExecDestroy(e);
    cudaStreamDestroy(s);
    return rc;
}

extern "C" int32_t dsc_bench_miss(const void* tmpl, uint64_t gu_bytes, uint64_t down_bytes, int32_t fmt_gu,
                                  int32_t fmt_down, int32_t way, int32_t m, int32_t t, int32_t pool_n, int32_t iters,
                                  double* out_ms, int32_t* supported) {
    const int I = 2304, D = 5120;
    if (m < 1 || m > 16) return dsc_fail_(cudaErrorInvalidValue, "dsc_bench_miss: m");
    *supported = 1;
    const uint64_t eb = 2 * gu_bytes + down_bytes;
    const uint64_t stride = (eb + 255) & ~(uint64_t) 255;
    DevMem dm;
    unsigned char* host = nullptr;
    unsigned char* hostdev = nullptr;
    unsigned char* pool = nullptr;  // where the kernels read in ways 0 and 2; VRAM slots in way 1
    struct HostGuard { unsigned char* h = nullptr; ~HostGuard() { if (h) cudaFreeHost(h); } } hg;
    if (way == 0) {
        CK(cudaMalloc(&pool, stride * pool_n)); dm.add(pool);
        for (int i = 0; i < pool_n; ++i) CK(cudaMemcpy(pool + stride * i, tmpl, eb, cudaMemcpyHostToDevice));
    } else {
        int dev = 0, can = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&can, cudaDevAttrCanMapHostMemory, dev));
        if (way >= 2 && !can) { *supported = 0; *out_ms = 0; return 0; }
        CK(cudaHostAlloc((void**) &host, stride * pool_n, cudaHostAllocMapped | cudaHostAllocPortable));
        hg.h = host;
        for (int i = 0; i < pool_n; ++i) memcpy(host + stride * i, tmpl, eb);
        if (way >= 2) { CK(cudaHostGetDevicePointer((void**) &hostdev, host, 0)); pool = hostdev; }
        else { CK(cudaMalloc(&pool, stride * 16)); dm.add(pool); }
    }
    float *x, *gu, *h, *dout, *o;
    CK(cudaMalloc(&x, (size_t) t * D * 4)); dm.add(x);
    CK(cudaMemset(x, 0, (size_t) t * D * 4));
    CK(cudaMalloc(&gu, (size_t) 32 * t * I * 4)); dm.add(gu);
    CK(cudaMalloc(&h, (size_t) 16 * t * I * 4)); dm.add(h);
    CK(cudaMalloc(&dout, (size_t) 16 * t * D * 4)); dm.add(dout);
    CK(cudaMalloc(&o, (size_t) t * D * 4)); dm.add(o);
    cudaStream_t sc, sk;
    CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sk, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> cev(16);
    for (auto& e : cev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    Ev ev;
    CK(cudaEventCreate(&ev.a));
    CK(cudaEventCreate(&ev.b));
    double total = 0.0;
    long long next = 0;
    int32_t rc = 0;
    for (int it = 0; it < iters + 2 && rc == 0; ++it) {
        CK(cudaEventRecord(ev.a, sk));
        if (way == 0 || way >= 2) {
            const int var = way == 3 ? 7 : -1;  // way 3: staged R2 mapping (16-byte loads, many bytes in flight)
            DscGemvJob jobs[DSC_MAX_JOBS];
            for (int e = 0; e < m; ++e) {
                const unsigned char* b = pool + stride * (next++ % pool_n);
                jobs[2 * e] = {b, x, gu + (size_t) (2 * e) * t * I};
                jobs[2 * e + 1] = {b + gu_bytes, x, gu + (size_t) (2 * e + 1) * t * I};
            }
            if ((rc = dsc_gemv(fmt_gu, var, jobs, 2 * m, I, D, t, sk))) break;
            if ((rc = dsc_swiglu(gu, h, m, t * I, sk))) break;
            next -= m;
            for (int e = 0; e < m; ++e) {
                const unsigned char* b = pool + stride * (next++ % pool_n);
                jobs[e] = {b + 2 * gu_bytes, h + (size_t) e * t * I, dout + (size_t) e * t * D};
            }
            if ((rc = dsc_gemv(fmt_down, var, jobs, m, D, I, t, sk))) break;
            if ((rc = dsc_combine(dout, o, m, t * D, sk))) break;
        } else {
            CK(cudaStreamWaitEvent(sc, ev.a, 0));
            for (int e = 0; e < m; ++e) {
                unsigned char* slot = pool + stride * e;
                CK(cudaMemcpyAsync(slot, host + stride * (next++ % pool_n), eb, cudaMemcpyHostToDevice, sc));
                CK(cudaEventRecord(cev[e], sc));
            }
            for (int e = 0; e < m && rc == 0; ++e) {
                const unsigned char* b = pool + stride * e;
                CK(cudaStreamWaitEvent(sk, cev[e], 0));
                DscGemvJob jobs[2] = {{b, x, gu + (size_t) (2 * e) * t * I}, {b + gu_bytes, x, gu + (size_t) (2 * e + 1) * t * I}};
                if ((rc = dsc_gemv(fmt_gu, -1, jobs, 2, I, D, t, sk))) break;
                if ((rc = dsc_swiglu(gu + (size_t) 2 * e * t * I, h + (size_t) e * t * I, 1, t * I, sk))) break;
                DscGemvJob dj = {b + 2 * gu_bytes, h + (size_t) e * t * I, dout + (size_t) e * t * D};
                if ((rc = dsc_gemv(fmt_down, -1, &dj, 1, D, I, t, sk))) break;
            }
            if (rc) break;
            if ((rc = dsc_combine(dout, o, m, t * D, sk))) break;
        }
        CK(cudaEventRecord(ev.b, sk));
        CK(cudaEventSynchronize(ev.b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
        if (it >= 2) total += ms;
    }
    for (auto e : cev) cudaEventDestroy(e);
    cudaStreamDestroy(sc);
    cudaStreamDestroy(sk);
    if (rc) return rc;
    *out_ms = total / iters;
    return 0;
}
