// (Partial-sum tables, GGUF bytes in place): C ABI used by crates/ds-cuda/src/xb.rs.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XB_MAX_W 16
#define XB_MAX_GROUPS 24
// Matrices that read the same input x (T rows of K floats, 16-byte aligned). Output: PARTIAL sums per column chunk,
// y[((c * nw + j) * T + t) * rows + row] for chunk c < xb_nch(fmt, K, T, variant); the full result is the sum over c.
// SwiGLU input (pair kernel only, xpart != NULL): x[t][k] = silu(G) * U with G = sum_c xpart[((c * xnw + xj) * T + t) * K + k],
// U the same with xj + 1, c < xnch (the gate / up partials of a table GEMV); x is then not read.
typedef struct XbGroup {
    const float* x;
    float* y;
    int32_t nw;
    int32_t xnch;
    const void* w[XB_MAX_W];
    const float* xpart;
    int32_t xnw;
    int32_t xj;
} XbGroup;

// One-time setup (must run outside stream capture; xb_bench_token calls it).
int32_t xb_init(void);
// 1 when the format has a table kernel (others go through the direct fused GEMV of gemv.cu).
int32_t xb_has_table(int32_t fmt);
// Variant used by xb_layer for v = -2 (auto): -1 = direct kernel.
int32_t xb_pick(int32_t fmt, int32_t k, int32_t t);
int32_t xb_nch(int32_t fmt, int32_t k, int32_t t, int32_t variant);
int32_t xb_gemv(int32_t fmt, int32_t variant, const XbGroup* groups, int32_t ngroups, int32_t rows, int32_t k, int32_t t, void* stream);
// xb_gemv with the group array in DEVICE memory (pair kernels only, never programmatic dependent launch).
int32_t xb_gemv_dev(int32_t fmt, int32_t variant, const XbGroup* dev_groups, int32_t ngroups, int32_t rows, int32_t k,
                    int32_t t, void* stream);
int32_t xb_sum_parts(const float* part, float* out, int32_t nch, int32_t n, void* stream);
// ms per launch of ng groups x nw matrices from a pool (variant < 0 = direct kernel on the same jobs). x: ng * T * K floats.
int32_t xb_bench_gemv(int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes, int32_t rows,
                      int32_t k, int32_t t, int32_t ng, int32_t nw, int32_t n_launch, const float* x, float* y, double* out_ms);

// One MoE layer (xb_layer.cu): gate+up, SwiGLU, down, combine for n_exp experts and t rows; distinct = 0: rows share Lr[0],
// 1: row r uses Lr[r] (t <= 4). vgu / vd = table variant, -1 = direct kernel, -2 = xb_pick per format. Workspace sizes (floats) from xb_layer_ws.
struct DscTokLayer;
void xb_layer_ws(int32_t n_exp, int32_t t, uint64_t* pgu, uint64_t* h, uint64_t* pd);
int32_t xb_layer(const struct DscTokLayer* const* Lr, int32_t n_exp, int32_t t, int32_t distinct, const float* x, float* pgu, float* h,
                 float* pd, float* out, int32_t vgu, int32_t vd, void* stream);
// Sustained token benchmark: out[0] = ms per token equivalent, out[1] = checksum of the final outputs.
int32_t xb_bench_token(const struct DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t distinct, int32_t vgu,
                       int32_t vd, int32_t iters, double* out);

#ifdef __cplusplus
}
#endif
