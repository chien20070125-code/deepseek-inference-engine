// one MoE layer of the expert part (gate+up, SwiGLU, down, combine) with the table kernels of xb_tab.cu where a
// format has them, the direct fused GEMV of gemv.cu otherwise; and the CUDA-graph token benchmark built on it.
// Partial sums: a table GEMV writes nch column-chunk partials per output (layout in xb.h); SwiGLU and combine add them.
#include "dsc.h"
#include "xb.h"
#include <cuda_runtime.h>
#include <chrono>
#include <thread>
#include <vector>
#include <cstdlib>

#ifndef XB_SPLIT_DEFAULT
#define XB_SPLIT_DEFAULT 0
#endif

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int I = 2304, D = 5120;

// h[g * hgoff + e * hse + tt * hst + row] = silu(sum_c gate part) * (sum_c up part); gate of expert e = job 2e, up = 2e + 1.
__global__ void k_xb_swiglu(const float* __restrict__ part, size_t pstride, int nch, int nw, int t, int rows, float* __restrict__ h,
                            size_t hgoff, int hse, int hst, int n_exp, int ngroups) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // no-op unless launched with programmatic serialization
    asm volatile("griddepcontrol.launch_dependents;");
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_g = n_exp * t * rows;
    if (i >= ngroups * per_g) return;
    const int g = i / per_g, q = i - g * per_g;
    const int e = q / (t * rows), q2 = q - e * t * rows, tt = q2 / rows, row = q2 - tt * rows;
    const float* p = part + g * pstride;
    float gs = 0.f, us = 0.f;
    for (int c = 0; c < nch; ++c) {
        gs += p[((size_t) (c * nw + 2 * e) * t + tt) * rows + row];
        us += p[((size_t) (c * nw + 2 * e + 1) * t + tt) * rows + row];
    }
    h[g * hgoff + (size_t) e * hse + (size_t) tt * hst + row] = gs / (1.f + __expf(-gs)) * us;
}

// out[(qa * TT + tt) * rows + row] = sum_e sum_c pd[(qa * n_exp + e) * pds + (c * TT + tt) * rows + row] / n_exp
__global__ void k_xb_combine(const float* __restrict__ pd, size_t pds, int nch, int n_exp, int QA, int TT, int rows, float* __restrict__ out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= QA * TT * rows) return;
    const int qa = i / (TT * rows), q = i - qa * TT * rows, tt = q / rows, row = q - tt * rows;
    float s = 0.f;
    for (int e = 0; e < n_exp; ++e)
        for (int c = 0; c < nch; ++c) s += pd[(size_t) (qa * n_exp + e) * pds + ((size_t) c * TT + tt) * rows + row];
    out[i] = s / (float) n_exp;
}

bool has_table(int fmt) { return xb_has_table(fmt) != 0; }

template <typename K, typename... A>
cudaError_t launch_small(bool pdl, K kern, int n, cudaStream_t s, A... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((n + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kern, args...);
}
}  // namespace

// Workspace sizes in floats for t rows, n_exp experts (both modes): pgu, h, pd.
extern "C" void xb_layer_ws(int32_t n_exp, int32_t t, uint64_t* pgu, uint64_t* h, uint64_t* pd) {
    const uint64_t nmax = 20;  // most column chunks of any variant
    *pgu = nmax * 2 * n_exp * (uint64_t) t * I;
    *h = (uint64_t) n_exp * t * I;
    *pd = nmax * (uint64_t) n_exp * t * D;
}

// One layer. distinct = 0: the t rows share Lr[0]'s experts; 1: row r uses Lr[r] (t <= 4). vgu / vd: table variant, -1 = direct kernel.
extern "C" int32_t xb_layer(const DscTokLayer* const* Lr, int32_t n_exp, int32_t t, int32_t distinct, const float* x, float* pgu, float* h,
                            float* pd, float* out, int32_t vgu, int32_t vd, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    // "split": shared rows run as t groups of one row over the same experts (the weights are read by concurrent CTAs, the
    // second read mostly from L2) through the T = 1 kernels. XB_SPLIT_SHARED = max t for which this is used (0 = off).
    const DscTokLayer* Ls[4];
    {
        static int split_max = -1;
        if (split_max < 0) {
            const char* e = getenv("XB_SPLIT_SHARED");
            split_max = e ? atoi(e) : XB_SPLIT_DEFAULT;
        }
        if (!distinct && t >= 2 && t <= 4 && t <= split_max && vgu != -1) {
            for (int r = 0; r < t; ++r) Ls[r] = Lr[0];
            Lr = Ls;
            distinct = 1;
        }
    }
    const int ng = distinct ? t : 1;  // x groups of gate/up
    const int tk = distinct ? 1 : t;  // rows per kernel call
    if (n_exp < 1 || n_exp > 8 || (distinct && t > 4)) return dsc_fail_(cudaErrorInvalidValue, "xb_layer: shape");
    const int fgu = Lr[0]->fmt_gu, fd = Lr[0]->fmt_down;
    if (vgu == -2) vgu = xb_pick(fgu, D, tk);
    if (vd == -2) vd = xb_pick(fd, I, tk);
    // table kernels exist for T = 1 and 2 (per kernel call); T = 4 shared rows go through the direct kernel
    const bool tab_gu = vgu >= 0 && has_table(fgu) && tk <= 2, tab_d = vd >= 0 && has_table(fd) && tk <= 2;
    const int nch_gu = tab_gu ? xb_nch(fgu, D, tk, vgu) : 1;
    const int nch_d = tab_d ? xb_nch(fd, I, tk, vd) : 1;
    const size_t pg_stride = (size_t) nch_gu * 2 * n_exp * tk * I;
    const size_t pds = (size_t) nch_d * tk * D;
    const bool pdl = ((vgu >= 0 ? vgu : 0) | (vd >= 0 ? vd : 0)) & 128;
    const bool fuse_sw = tab_d && (vd & 64);  // the pair down kernel computes SwiGLU of the partials itself
    // gate + up
    if (tab_gu) {
        XbGroup gs[4];
        for (int r = 0; r < ng; ++r) {
            gs[r].xpart = nullptr;
            gs[r].x = x + (size_t) r * D;
            gs[r].y = pgu + r * pg_stride;
            gs[r].nw = 2 * n_exp;
            for (int e = 0; e < n_exp; ++e) {
                gs[r].w[2 * e] = Lr[r]->gate[e];
                gs[r].w[2 * e + 1] = Lr[r]->up[e];
            }
        }
        CKD(xb_gemv(fgu, vgu, gs, ng, I, D, tk, s));
    } else {
        DscGemvJob jobs[DSC_MAX_JOBS];
        int n = 0;
        for (int r = 0; r < ng; ++r)
            for (int e = 0; e < n_exp; ++e) {
                jobs[n++] = {Lr[r]->gate[e], x + (size_t) r * D, pgu + r * pg_stride + (size_t) (2 * e) * tk * I};
                jobs[n++] = {Lr[r]->up[e], x + (size_t) r * D, pgu + r * pg_stride + (size_t) (2 * e + 1) * tk * I};
            }
        CKD(dsc_gemv(fgu, -1, jobs, n, I, D, tk, s));
    }
    // SwiGLU: h[e][row r or tt][i]
    if (!fuse_sw) {
        const int tot = ng * n_exp * tk * I;
        const size_t hgoff = distinct ? I : 0;
        const int hse = t * I, hst = distinct ? 0 : I;
        CK(launch_small(pdl, k_xb_swiglu, tot, s, (const float*) pgu, pg_stride, nch_gu, 2 * n_exp, tk, (int) I, h, hgoff, hse, hst, (int) n_exp, ng));
    }
    // down: group (r, e) reads h[e][r] (distinct) or h[e][0..t) (shared)
    if (tab_d) {
        XbGroup gs[XB_MAX_GROUPS];
        int n = 0;
        for (int r = 0; r < ng; ++r)
            for (int e = 0; e < n_exp; ++e) {
                gs[n].x = h + (size_t) e * t * I + (size_t) r * I;
                gs[n].y = pd + (size_t) (r * n_exp + e) * pds;
                gs[n].nw = 1;
                gs[n].w[0] = Lr[r]->down[e];
                gs[n].xpart = fuse_sw ? pgu + r * pg_stride : nullptr;
                gs[n].xnch = nch_gu;
                gs[n].xnw = 2 * n_exp;
                gs[n].xj = 2 * e;
                ++n;
            }
        CKD(xb_gemv(fd, vd, gs, n, D, I, tk, s));
    } else {
        DscGemvJob jobs[DSC_MAX_JOBS];
        int n = 0;
        for (int r = 0; r < ng; ++r)
            for (int e = 0; e < n_exp; ++e) {
                jobs[n] = {Lr[r]->down[e], h + (size_t) e * t * I + (size_t) r * I, pd + (size_t) (r * n_exp + e) * pds};
                ++n;
            }
        CKD(dsc_gemv(fd, -1, jobs, n, D, I, tk, s));
    }
    {
        const int tot = t * D;
        CK(launch_small(pdl, k_xb_combine, tot, s, (const float*) pd, pds, nch_d, (int) n_exp, ng, tk, (int) D, out));
    }
    return 0;
}

// Sustained token benchmark (as dsc_bench_token mode 0): layers = n_var * n_layers, one CUDA graph per variant, variants in turn.
// out[0] = ms per token equivalent (iters graphs back to back); out[1] = checksum of the last outputs (taken outside the timing).
extern "C" int32_t xb_bench_token(const DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t distinct, int32_t vgu,
                                  int32_t vd, int32_t iters, double* out) {
    if (t < 1 || n_var < 1 || (distinct && (n_var < t || t > 4))) return dsc_fail_(cudaErrorInvalidValue, "xb_bench_token: distinct needs n_var >= T and T <= 4");
    CKD(xb_init());
    uint64_t ngu, nh, npd;
    xb_layer_ws(6, t, &ngu, &nh, &npd);
    std::vector<void*> bufs;
    struct Free { std::vector<void*>& b; ~Free() { for (void* p : b) cudaFree(p); } } fr{bufs};
    float *x, *pgu, *h, *pd, *o;
    CK(cudaMalloc(&x, (size_t) t * D * 4)); bufs.push_back(x);
    CK(cudaMalloc(&pgu, ngu * 4)); bufs.push_back(pgu);
    CK(cudaMalloc(&h, nh * 4)); bufs.push_back(h);
    CK(cudaMalloc(&pd, npd * 4)); bufs.push_back(pd);
    CK(cudaMalloc(&o, (size_t) t * D * 4)); bufs.push_back(o);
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
            for (int r = 0; r < t && r < 8; ++r) Lr[r] = &layers[(distinct ? (v + r) % n_var : v) * n_layers + l];
            rc = xb_layer(Lr, 6, t, distinct, x, pgu, h, pd, o, vgu, vd, s);
        }
        cudaError_t ce = cudaStreamEndCapture(s, &g);
        if (rc) break;
        CK(ce);
        CK(cudaGraphInstantiate(&ex[v], g, 0));
        CK(cudaGraphDestroy(g));
    }
    if (rc == 0) {
        cudaEvent_t a, b;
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
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        std::vector<float> ho((size_t) t * D);
        CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
        double cs = 0;
        for (float f : ho) cs += f;
        out[1] = cs;
    }
    for (auto e : ex) if (e) cudaGraphExecDestroy(e);
    cudaStreamDestroy(s);
    return rc;
}
