// The small kernels of a decode window (DeepSeek V4.1 Flash), as a synthetic stage of L layers with the
// model's real shapes, random valid weights, and a synthetic KV memory.
//
// TIMING STAND-INS: these kernels do the real amount of work on the real sizes, but there is no CPU reference of the
// whole layer yet. Some steps follow the model's definition exactly (checked by tests/chain.rs against CPU code), others approximate it
// ("exact / approximate": kernels/chain.cu). Do not use them for model output.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSC_CHAIN_ABI 1
#define DSC_CHAIN_MAX_LAYERS 40

typedef struct DscChainCfg {
    uint32_t abi;         // DSC_CHAIN_ABI
    int32_t n_layers;     // L (1..40)
    int32_t first_layer;  // absolute index of the first layer (0, 20, 30, ...); first_layer + n_layers <= 40
    int32_t t;            // rows per window, 1 or 2
    int32_t n_ctx;        // tokens already in the KV memory (the new rows sit at positions n_ctx + 1 + r, see chain.cu)
    int32_t engram;       // 1: Engram step at layers 1 and 14 (when inside the stage)
    int32_t fmt_gu[DSC_CHAIN_MAX_LAYERS];    // expert gate/up format of layer first_layer + i (ggml id)
    int32_t fmt_down[DSC_CHAIN_MAX_LAYERS];  // expert down format
    uint64_t seed;
} DscChainCfg;

typedef struct DscChainInfo {
    int32_t launches_total;      // kernel launches of one window, whole stage
    int32_t launches_products;   // of which weight-reading products (gemv.cu Q5_K / IQ, own Q8_0)
    int32_t launches_small;      // the rest
    int32_t launches_layer[DSC_CHAIN_MAX_LAYERS];  // per layer (the final post kernel counts on the last layer)
    double bytes_products;       // bytes read by the products in one window (weights)
    double bytes_small_weights;  // weights read by small kernels (HC fn F32, router F32, BF16 compressor / indexer)
    double bytes_kv;             // KV memory read (window rings, selected compressed rows, index keys)
    double bytes_expert;         // part of bytes_products that is routed experts
    int32_t n_comp[4];           // compressed rows per source layer 2, 8, 14, 20 at row 0 (0 = not used)
    int32_t topk_overflow;       // > 0 if a top-k candidate list overflowed during the last run (result approximate)
} DscChainInfo;

int32_t dsc_chain_create(const DscChainCfg* cfg, void** out);
int32_t dsc_chain_destroy(void* st);
int32_t dsc_chain_info(void* st, DscChainInfo* out);
// what: 0 = whole stage, 1 = weight products only, 2 = small kernels only (products skipped).
// mode: 0 = one CUDA graph per window, 1 = plain stream launches.
// period_ms <= 0: sustained, `iters` windows back to back, out[0] = ms per window.
// period_ms > 0: one window every period_ms, out[i] = GPU ms of window i (events around it), i < iters.
int32_t dsc_chain_bench(void* st, int32_t what, int32_t mode, double period_ms, int32_t iters, double* out);
// Restores the initial hidden state and KV memory, runs one window (mode as above), copies the hidden state out
// (t x 4 x 5120 floats) and the top-k picks of every index source inside the stage (t x 512 ints each, up to 8 sources).
int32_t dsc_chain_run_once(void* st, int32_t mode, float* h_out, int32_t* picks_out);
// Probe of the current hidden state (no reset): out4 = {non-finite count, max |h|, rms h, top-k overflow flag}.
int32_t dsc_chain_probe(void* st, double* out4);
// Empty-kernel chain: ms per launch for n dependent launches, mode 0 graph / 1 stream.
int32_t dsc_chain_launch_cost(int32_t n, int32_t mode, int32_t iters, double* out_ms);

// ---- single-step tests (host buffers in / out; see tests/chain.rs for the CPU references) ----
// HC post (attention side: y = ao) + HC mix + lagged pre-mix of one layer. h: t x 4 x 5120 (in/out), y: t x 5120,
// pmix: t x 24 (pre | post | comb of the previous mix), fn: 24 x 20480, scale 3, base 24.
// Out: mix_out t x 24 (pre | post | comb), xm t x 5120 (un-normalised mix), rx t (rms factor).
int32_t dsc_chain_test_hc(int32_t t, float* h, const float* y, const float* pmix, const float* fn, const float* scale,
                          const float* base, float* mix_out, float* xm, float* rx);
// Router: x = xm * rx * norm; logits = Wg x (Wg 384 x 5120); picks / weights by the model's definition. Out: xn t x 5120, picks t x 6, w t x 6.
int32_t dsc_chain_test_router(int32_t t, const float* xm, const float* rx, const float* norm, const float* wg,
                              const float* bias, float* xn, int32_t* picks, float* w);
// SwiGLU with clamp 10 on n values: h = silu(min(g, 10)) * clamp(u, -10, 10).
int32_t dsc_chain_test_swiglu(int32_t n, const float* g, const float* u, float* h);
// Top-k of n floats (k <= 2048): picks in increasing index order; larger value first, lower index on a tie.
int32_t dsc_chain_test_topk(int32_t n, int32_t k, const float* v, int32_t* picks, int32_t* overflow);
// Quantisers: kind 1 = FP8 "quant 1" (32 values, pow2 scale), 2 = FP4 "quant 2" (16 values, e4m3 scale),
// 3 = FP4 "quant 3" fp4p (32 values, pow2 scale). n a multiple of 32. out = dequantised values.
int32_t dsc_chain_test_quant(int32_t kind, int32_t n, const float* in, float* out);
// RMS norm: out = v * rsqrt(mean(v^2) + 1e-20) * w, n <= 8192, one vector.
int32_t dsc_chain_test_rms(int32_t n, const float* v, const float* w, float* out);

#ifdef __cplusplus
}
#endif
