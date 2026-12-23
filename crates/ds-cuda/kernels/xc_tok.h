// XC token-window benchmark: one layer = quantize x (XQ) + gate/up with fused SwiGLU (12 jobs, one launch) +
// quantize the 6 (or 6T) h rows + down (one launch) + combine (dsc_combine from gemv.cu, same as K1's token benchmark).
// Every step is inside the timed CUDA graph. Weights in the XC layout (same bytes as GGUF).
#include <vector>
#include <cstdlib>

#ifndef CKD
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)
#endif

// rows per half-warp (+10 * prefetch distance) chosen from the bench-xc gemv tables (RTX 5090, 2026-12-21)
static int xc_pick_r(int fmt, bool gu, int t) {
    (void) gu;
    if (const char* e = getenv("DSRS_XC_R")) return atoi(e);
    if (fmt == DSC_IQ1_M && t == 1) return 1;
    return 2;
}

static int32_t xc_layer(const DscTokLayer* const* Lr, int t, bool distinct, int ns, const float* x, uint8_t* xqx, float* h,
                        uint8_t* xqh, float* dout, float* out, cudaStream_t s) {
    const int I = 2304, D = 5120;
    const size_t rbD = xq_row_bytes(D, ns), rbI = xq_row_bytes(I, ns);
    const int tg = distinct ? 1 : t;  // T of each GEMV job
    const int nr = distinct ? t : 1;   // rows with their own experts
    CKD(dsc_xc_xq(x, D, t, D, xqx, ns, s));
    XQJob jobs[DSC_MAX_JOBS];
    int n = 0;
    for (int r = 0; r < nr; ++r)
        for (int e = 0; e < 6; ++e) {
            float* he = h + (size_t) (e * nr + r) * tg * I;
            jobs[n++] = {Lr[r]->gate[e], xqx + (size_t) r * rbD, he};
            jobs[n++] = {Lr[r]->up[e], xqx + (size_t) r * rbD, he};
        }
    CKD(dsc_xc_gemv_q(Lr[0]->fmt_gu, xc_pick_r(Lr[0]->fmt_gu, true, tg), ns, 1, jobs, n, I, D, tg, s));
    CKD(dsc_xc_xq(h, I, 6 * t, I, xqh, ns, s));
    n = 0;
    for (int r = 0; r < nr; ++r)
        for (int e = 0; e < 6; ++e) {
            const size_t q = (size_t) (e * nr + r);
            jobs[n++] = {Lr[r]->down[e], xqh + q * tg * rbI, dout + q * tg * D};
        }
    CKD(dsc_xc_gemv_q(Lr[0]->fmt_down, xc_pick_r(Lr[0]->fmt_down, false, tg), ns, 0, jobs, n, D, I, tg, s));
    CKD(dsc_combine(dout, out, 6, t * D, s));
    return 0;
}

// layers: n_var * n_layers (pointers to XC matrices). out[0] = ms per window (iters graphs back to back), out[1] = checksum
// of the output of one more window run after the timing (sum of |out|), out[2] = 1 if every output value is finite.
extern "C" int32_t dsc_xc_bench_token(const DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t ns,
                                      int32_t iters, int32_t distinct, double* out) {
    const int I = 2304, D = 5120;
    { const int32_t e0 = dsc_xc_init(); if (e0) return e0; }
    if (t < 1 || t > 5 || n_var < 1 || (distinct && n_var < t) || (ns != 3 && ns != 4))
        return dsc_fail_(cudaErrorInvalidValue, "dsc_xc_bench_token: t / n_var / ns");
    const size_t rbD = xq_row_bytes(D, ns), rbI = xq_row_bytes(I, ns);
    float *x = nullptr, *h = nullptr, *dout = nullptr, *o = nullptr;
    uint8_t *xqx = nullptr, *xqh = nullptr;
    struct Fr { std::vector<void*> p; ~Fr() { for (auto q : p) cudaFree(q); } } fr;
    CK(cudaMalloc(&x, (size_t) t * D * 4)); fr.p.push_back(x);
    CK(cudaMalloc(&h, (size_t) 6 * t * I * 4)); fr.p.push_back(h);
    CK(cudaMalloc(&dout, (size_t) 6 * t * D * 4)); fr.p.push_back(dout);
    CK(cudaMalloc(&o, (size_t) t * D * 4)); fr.p.push_back(o);
    CK(cudaMalloc(&xqx, (size_t) t * rbD)); fr.p.push_back(xqx);
    CK(cudaMalloc(&xqh, (size_t) 6 * t * rbI)); fr.p.push_back(xqh);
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
            const DscTokLayer* Lr[8];
            for (int r = 0; r < (distinct ? t : 1); ++r) Lr[r] = &layers[((v + r) % n_var) * n_layers + l];
            rc = xc_layer(Lr, t, distinct != 0, ns, x, xqx, h, xqh, dout, o, s);
        }
        cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (rc) break;
        CK(ce);
        CK(cudaGraphInstantiate(&ex[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    cudaEvent_t a = nullptr, b = nullptr;
    if (rc == 0) {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        for (int i = 0; i < 2 * n_var + 4; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
        CK(cudaStreamSynchronize(s));
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ex[i % n_var], s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, a, b));
        out[0] = ms / iters;
        CK(cudaGraphLaunch(ex[0], s));
        CK(cudaStreamSynchronize(s));
        std::vector<float> ho((size_t) t * D);
        CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double cs = 0.0;
        int fin = 1;
        for (float v : ho) { cs += fabs((double) v); if (!isfinite(v)) fin = 0; }
        out[1] = cs;
        out[2] = fin;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    for (auto e : ex) if (e) cudaGraphExecDestroy(e);
    cudaStreamDestroy(s);
    return rc;
}
