// The real computation of one trunk block of DeepSeek V4.1 Flash on the GPU (T = 1 .. 8 rows), on the real
// GGUF weights, following the model's definition. Checked against ds-ref (CPU) by
// tests/layer.rs and `dsrs layer-check`.
//
// Covered: HC mix (attention and FFN), lagged pre-mix + RMS norm, q down/norm/up + rope, window KV row (norm, rope, FP8,
// written into the KV memory), attention with sink over the window rows and a GIVEN list of compressed rows (layers that
// read a KV source but are not themselves a source / index source), inverse rope + FP8, grouped output LoRA, output,
// HC post, router (sqrt-softplus, bias, top-6, weights), shared expert, 6 routed experts (SwiGLU with clamp), weighted
// combine, HC post; Engram (layers 1 and 14) from given table row bytes.
// NOT covered: the picture-token bias, the "Faster" top-5 mode, the int8 activation rounding of the Strata engine (the reference
// does not do it either).
// the compressor and the indexer (source layers 2, 8, 14, 20, 24, 28, 32, 36) are in comp.h / comp.cu; dsl_ws_set_comp
// attaches them to a layer.
#pragma once
#include <stdint.h>
#include "step.h"

#ifdef __cplusplus
extern "C" {
#endif


// Weights of one layer: device pointers to the GGUF bytes, with their ggml type ids. F32 vectors are device floats.
typedef struct DslWeights {
    const float* attn_norm;
    const void* q_a; int32_t fmt_q_a;
    const float* q_a_norm;
    const void* q_b; int32_t fmt_q_b;
    const void* kv; int32_t fmt_kv;
    const float* kv_norm;
    const float* sinks;
    const void* out_a; int32_t fmt_out_a;
    const void* out_b; int32_t fmt_out_b;
    const void* hc_attn_fn; int32_t fmt_hc_attn_fn;
    const float* hc_attn_scale;
    const float* hc_attn_base;
    const void* hc_ffn_fn; int32_t fmt_hc_ffn_fn;
    const float* hc_ffn_scale;
    const float* hc_ffn_base;
    const float* ffn_norm;
    const void* gate_inp; int32_t fmt_gate_inp;
    const float* probs_b;
    const void* sh_gate; const void* sh_up; int32_t fmt_sh_gu;
    const void* sh_down; int32_t fmt_sh_down;
    int32_t fmt_exp_gu, fmt_exp_down;
    // Engram (NULL when the layer has none)
    const void* engram_kv; int32_t fmt_engram_kv;
    const float* engram_gate;
    int32_t fmt_engram_rows;   // type of the Engram table rows (IQ4_NL)
    // rope table of this layer: 32 frequencies (freqs_win for ratio 0, freqs_comp otherwise)
    const float* freqs;
    float eps, hc_eps, route_scale, swiglu_limit;
    int32_t hc_iters;
    // What of the layer this card computes: attention heads (a multiple of 8: q_b, the sinks, the groups of out_a and the columns of out_b
    // that belong to them) and hidden units (multiples of 256) of the shared expert and of every routed one. All of it is 64, 2304, 2304;
    // with less, the matrices above are the parts, and the sums of the other card are added in the hyper-connection step (DslFast.swap).
    int32_t nh, fs, fe;
} DslWeights;

// Device pointers of the 6 routed experts of each row (gate, up, down).
typedef struct DslExperts {
    const void* gate[DSL_TMAX][6];
    const void* up[DSL_TMAX][6];
    const void* down[DSL_TMAX][6];
} DslExperts;

// Shortcuts for experts that are not in VRAM. Both change the output; 0 = off.
typedef struct DslSub {
    // A pick that is not in VRAM gives way to the best expert there that was not picked, if that one's score is at least rho times
    // the pick's. The lowest-ranked pick goes first; the first one that finds none ends it. The weights follow the final picks.
    float rho;
    float skip;  // a pick that is not in VRAM and has less than this share of the row's weight is left out
} DslSub;

// Buffers of the workspace (dsl_ws_buf): inputs the host fills, and the value after each step (for the checks).
enum DslBuf {
    DSL_H_IN = 0,     // in: T x 4 x 5120 streams entering the layer
    DSL_PRE_IN,       // in: T x 4 lagged pre vector
    DSL_ENG_BYTES,    // in: T x 24 Engram table rows (raw bytes)
    DSL_ENG_IN,       // T x 4 x 5120 streams after the Engram apply
    DSL_ENG_GATES,    // T x 4
    DSL_A_MIX,        // T x 24 pre | post | comb
    DSL_X_ATTN,       // T x 5120
    DSL_QR,           // T x 1280
    DSL_Q,            // T x 32768 (roped; not yet with DslFast)
    DSL_KV_NEW,       // T x 512 (copy of the rows written into the KV memory)
    DSL_O,            // T x 32768 (attention output after inverse rope + FP8)
    DSL_ATTN_OUT,     // T x 5120
    DSL_MID,          // T x 4 x 5120
    DSL_F_MIX,        // T x 24
    DSL_X_FFN,        // T x 5120
    DSL_SCORE,        // T x 384 router score sqrt(softplus(l)) (no bias)
    DSL_PICKS,        // T x 6 int32
    DSL_RW,           // T x 6
    DSL_MOE,          // T x 5120
    DSL_H_OUT,        // T x 4 x 5120
    DSL_WIN,          // in/out: KV memory of the layer, per seat win_rows x 512 (row = position, or position % win_rows for a ring;
                      // FP8-rounded values as f32)
    DSL_COMP,         // in: max_comp x 512 compressed rows of the KV source
    DSL_COMP_IDX,     // in: T x 512 int32 compressed rows attended by each row
    DSL_OWN,          // T x 6 int32: the router's own picks, before DslSub.rho
    DSL_NBUF
};

// One seat, KV row = position, its own work buffers.
int32_t dsl_ws_create(int32_t max_pos, int32_t max_comp, void** out);
// win_rows KV rows for each of `seats` seats. ring = 1: win_rows is a power of two >= 128 + DSL_TMAX and row = position % win_rows
// (a rewind by up to win_rows - 128 rows stays inside). shared != NULL: every buffer except the KV memory (DSL_WIN, DSL_COMP) is that
// workspace's; it must outlive this one, and only one layer at a time may use it.
int32_t dsl_ws_create2(int32_t max_pos, int32_t win_rows, int32_t ring, int32_t seats, int32_t max_comp, void* shared, void** out);
// Inputs and outputs of the layer inside a chain of layers: h_in / h_out T x 4 x 5120, pre with `pre_stride` floats per row (4 for
// DSL_PRE_IN, 24 for the DSL_F_MIX of the layer before), x_host: page-locked host memory that also gets DSL_X_FFN, or NULL.
// NULL for h_in, h_out or pre keeps the workspace's own buffer.
int32_t dsl_ws_link(void* ws, const float* h_in, const float* pre, int32_t pre_stride, float* h_out, float* x_host);
// The product of an Engram layer further on. It needs nothing but table rows, so the layers before it can make it, each a part beside its
// attention, which hardly reads the VRAM.
typedef struct DslLater {
    const DslWeights* w;     // its layer; NULL = there is none
    const float* e;          // [T][6144] the decoded rows (dsl_engram_rows)
    float* kv;               // [T][25600] gets the product
    int32_t part, done;      // of these 25600: how many a layer makes, and how many have been launched
} DslLater;
// The fast kernels of trunk.h for the small steps instead of the simple ones of layer.cu, which they are checked against. DSL_MOE and
// what lies between the steps is then not kept. The other fields are for the layers of a chain, which share their work buffers.
// Streams for a graph with branches: [0] the shared expert, and beside the attention's products the choice of compressed rows; [1] the mix;
// [2] `later`, for which the main stream waits only in that layer.
typedef struct DslSide {
    void *stream[3], *event[3];
    int32_t busy;            // bit i: the main stream has not waited for branch i yet
    DslLater later;
} DslSide;
typedef struct DslFast {
    int32_t on;              // DSL_ONCE in it: the routed experts are read once for all rows that want them (xs.h), not by a kernel for every row
    int32_t left_nch;        // > 0: dsl_part_b_finish was not called for the layer before (this many partial products per expert): part A
    const float* y_host;     // here adds its results to the streams in DSL_MID, which gives h_in. These two: DslPartB of that layer
    const uint32_t* n_miss;
    float* tap;              // T x 5120 floats of page-locked memory: the mean of the streams entering the layer
    float* x_out;            // the same: dsl_part_b_finish leaves the streams mixed with this layer's last pre vector
    const float* rope;       // trk_rope for this window and this layer's frequencies; NULL = part A makes it
    const struct TrkJobs* jobs;  // read when part A is launched: the picks also give these (trunk.h). NULL = no
    const struct TrkSwap* swap;  // two cards share the layers: the records of this layer's attention output, of its FFN output, and of the
                                 // FFN output of the layer before (left_nch), read when they are launched. NULL = one card
    DslSide* side;           // of all layers of the chain; NULL = everything on one stream
    const uint32_t* here;    // DslPartB of the layer before, like y_host
} DslFast;
#define DSL_ONCE 2
int32_t dsl_ws_fast(void* ws, const DslFast* f);
// Device memory with the shortcuts and with the 384 addresses of the layer's experts (NULL = not in VRAM). NULL detaches both.
int32_t dsl_ws_sub(void* ws, const DslSub* sub, const void* const* table);
int32_t dsl_ws_destroy(void* ws);
int32_t dsl_ws_buf(void* ws, int32_t id, void** ptr, uint64_t* bytes);
// attach the layer's compressor / indexer (comp.h; the struct is copied, NULL detaches it). Part A then runs dsp_step before
// the attention, and the attention takes the compressed rows, their list and their count from the device (DspStore.rows,
// DspPicks.idx / cnt) instead of DSL_COMP, DSL_COMP_IDX and ncomp.
struct DspLayer;
int32_t dsl_ws_set_comp(void* ws, const struct DspLayer* comp);
// Part A: Engram (if W->engram_kv), attention half, FFN HC mix, router. Rows t < T sit at positions p0 + t.
// ncomp[t]: number of compressed rows of row t (taken from DSL_COMP_IDX). Picks / weights stay on the device.
int32_t dsl_part_a(const DslWeights* w, void* ws, int32_t t, int32_t p0, const int32_t* ncomp, void* stream);
// The same for any rows (ncomp is only read when no compressor is attached; NULL = none).
int32_t dsl_part_a_rows(const DslWeights* w, void* ws, int32_t t, const DslRow* rows, const int32_t* ncomp, void* stream);
// The same with the rows read from device memory when the kernels run, for graphs. n_score / nb_cand: see dsp_step (comp.h).
int32_t dsl_part_a_step(const DslWeights* w, void* ws, int32_t t, const DslStep* step, int32_t n_score, int32_t nb_cand, void* stream);
// Write the rows of a step to device memory, in stream order.
int32_t dsl_set_step(DslStep* dst, const DslRow* rows, int32_t t, void* stream);
// Part B: shared + routed experts, combine, HC post. ex: the experts of each row (the host read the picks).
int32_t dsl_part_b(const DslWeights* w, void* ws, int32_t t, const DslExperts* ex, void* stream);
// Time of the whole layer (A + B) as one CUDA graph with the given experts: `repeats` replays, out_ms = ms per replay.
int32_t dsl_time(const DslWeights* w, void* ws, int32_t t, int32_t p0, const int32_t* ncomp, const DslExperts* ex,
                 int32_t repeats, double* out_ms);

#ifdef __cplusplus
}
#endif
