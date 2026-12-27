// Bulk reader, dense half: everything of one trunk block except the routed experts, for S consecutive rows
// (positions p0 .. p0 + S - 1) of one conversation. Same math as layer.cu / the compressor (the model's definition and
// 3), checked against ds-ref by tests/read.rs. Every value of a row depends only on that row's inputs and the state before it, and
// every sum has an order fixed by the row alone, so cutting the same rows into other slices gives the same bits.
//
//   dsra_part_a:  streams h (S x 4 x 5120) and the lagged pre vectors in  ->  h after the attention half (in place), the FFN input
//                 DSRA_X_FFN (S x 5120 f32), DSRA_PICKS (S x 6 uint16), DSRA_RW (S x 6 f32), and DSRA_MOE (S x 5120 f32) = the
//                 shared expert's output
//   routed half:  adds sum_k rw[k] * expert[picks[k]](x_ffn) to DSRA_MOE
//   dsra_part_b:  h after the FFN half (in place), pre = this block's f_pre
//
// Conversation state is the packed row format of pack.h, so the decode path can go on from it (and the other way round).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSRA_TOPK 512       // stride of DsraChoice.idx
#define DSRA_GRP_SLOTS 16   // compressor inputs kept: position p in slot p % 16 (DSP_GRP_SLOTS)
#define DSRA_RING 256       // window rows kept: position p in row p % 256 (the ring of a stage)
#define DSRA_ENG_ROW 144    // bytes of one Engram table row (256 values IQ4_NL); 24 rows per position, contiguous

// Matrices (GGUF bytes on the device, ggml type id) and F32 vectors of one block; p = NULL where the block has none.
enum { DSRA_Q_A, DSRA_KV, DSRA_Q_B, DSRA_OUT_A, DSRA_OUT_B, DSRA_HCA_FN, DSRA_HCF_FN, DSRA_GATE_INP, DSRA_SH_GATE, DSRA_SH_UP,
       DSRA_SH_DOWN, DSRA_COMP_KV, DSRA_COMP_GATE, DSRA_IX_K, DSRA_IX_Q_B, DSRA_IX_PROJ, DSRA_ENG_KV, DSRA_NMAT };
enum { DSRA_ATTN_NORM, DSRA_Q_NORM, DSRA_KV_NORM, DSRA_SINKS, DSRA_HCA_SCALE, DSRA_HCA_BASE, DSRA_HCF_SCALE, DSRA_HCF_BASE,
       DSRA_FFN_NORM, DSRA_PROBS_B, DSRA_COMP_NORM, DSRA_IX_K_NORM, DSRA_ENG_GATE, DSRA_PROBS_B_PIC, DSRA_FREQS, DSRA_NVEC };
enum { DSRA_CAND_NONE = 0, DSRA_CAND_MAKE = 1, DSRA_CAND_USE = 2 };

typedef struct DsraMat { const void* p; int64_t fmt; } DsraMat;

typedef struct DsraLayer {
    DsraMat mat[DSRA_NMAT];
    const float* vec[DSRA_NVEC];
    float eps, hc_eps, route_scale, swiglu_limit;
    int32_t hc_iters, ratio, is_source, is_index, cand_role, topk, cand_blocks, cand_block;
    int32_t nh, fs;     // attention heads and hidden units of the shared expert that this card computes: 64 and 2304, or a part (whole groups
                        // of 8 heads) when two cards share the block. The matrices are then the parts of layer.rs, Share.
} DsraLayer;

// State kept across slices (device).
typedef struct DsraState {
    uint8_t* ring;      // this block's window ring: DSRA_RING rows PK_FP8 (dsra_rows_only: may be NULL, then none are made)
    uint8_t* rows;      // compressed rows of its KV source, max_rows x PK_FP4 (ratio > 0)
    uint8_t* keys;      // index keys of its KV source, max_rows x PK_FP4P
    float* grp_kv;      // DSRA_GRP_SLOTS x 512 compressor products of the last positions (KV sources with ratio > 1)
    float* grp_gate;
    int64_t max_rows;
} DsraState;

// Rows chosen by the latest index source, for the rows of the slice (written by index sources, read by the blocks after them).
typedef struct DsraChoice {
    int32_t* idx;       // S x DSRA_TOPK, increasing
    int32_t* cnt;       // S
    uint32_t* cand;     // S x cand_words: bit b = candidate block b kept; may be NULL while no row has more than cand_blocks blocks
    int64_t cand_words;
} DsraChoice;

typedef struct DsraSlice {
    float* h;               // S x 4 x 5120, in / out
    float* pre;             // S x 4, in / out
    const uint8_t* engram;  // S x 24 x DSRA_ENG_ROW (blocks with an Engram), else NULL
    const uint8_t* picture; // S flags: 1 = a row of a picture. It routes with DSRA_PROBS_B_PIC and has no Engram. NULL = none is
    int32_t s, p0;
    int64_t at;             // the slice's first row in the seam buffers
} DsraSlice;

// Workspace buffers. The first four are the seam to the routed experts and hold max_b rows (as DSRA_F_MIX, which part b reads): part a
// of several slices, the experts over all their rows, then part b of the slices. The rest is for the checks: with keep = 0 some of
// them share memory (q / o, x_attn / attn_out, ...) and only hold the last value written.
enum { DSRA_X_FFN, DSRA_PICKS, DSRA_RW, DSRA_MOE,
       DSRA_A_MIX, DSRA_X_ATTN, DSRA_QR, DSRA_Q, DSRA_KVNEW, DSRA_CKR, DSRA_CGR, DSRA_LAT, DSRA_IQ8, DSRA_IQS, DSRA_IW, DSRA_SCORE,
       DSRA_O, DSRA_ATTN_OUT, DSRA_F_MIX, DSRA_RSCORE, DSRA_ENG_IN, DSRA_ENG_GATES, DSRA_OA, DSRA_SHGU,
       // these too are part of the seam, with max_b rows: the DSRA_BEHIND experts that come behind a row's six, best first (uint16), and the scores
       // of the six and of those (f32)
       DSRA_BEHIND_E, DSRA_SCORES, DSRA_NBUF };
#define DSRA_BEHIND 10

#define DSRA_NSTAGE 12  // engram, hc + norm, q / kv, compressor, index (its queries), attention, output, hc + router, shared, part b, the index's scores, its choice

// mem != NULL: the workspace lives in these mem_bytes of device memory (dsra_ws_need of them), which the caller keeps.
int32_t dsra_ws_create(int32_t max_s, int64_t max_b, int64_t max_rows, int32_t keep, void* mem, uint64_t mem_bytes, void** out);
uint64_t dsra_ws_need(int32_t max_s, int64_t max_b, int64_t max_rows);
int32_t dsra_ws_destroy(void* ws);
int32_t dsra_ws_buf(void* ws, int32_t id, void** ptr, uint64_t* bytes);
uint64_t dsra_ws_bytes(void* ws);
// on != 0: wait after every stage and add its milliseconds to ms[DSRA_NSTAGE] (dsra_ws_times reads and clears them).
int32_t dsra_ws_profile(void* ws, int32_t on);
// Second moments of the inputs of the large dense products: from now on every slice adds X^T X of its rows to these fp32 matrices, which are symmetric:
// g[0] 1280 x 1280 (DSRA_Q_B), g[1] 8 times 4096 x 4096 (the groups of DSRA_OUT_A), g[2] 8192 x 8192 (DSRA_OUT_B), g[3] 5120 x 5120 (DSRA_SH_GATE and _UP),
// g[4] 2304 x 2304 (DSRA_SH_DOWN). g = NULL: no more. For whole layers only (not a card's half).
int32_t dsra_ws_moments(void* ws, float* const* g);
int32_t dsra_ws_times(void* ws, double* ms);
int32_t dsra_struct_bytes(int32_t which);  // sizeof DsraLayer, DsraState, DsraChoice, DsraSlice: checked by read.rs

// which: 1 = up to the attention's output DSRA_ATTN_OUT, 2 = what follows it, 3 = both. Two cards that share a block do 1, add the other
// one's output to theirs (dsra_sum_out, dsra_sum_in), do 2 and the routed experts, add the other one's DSRA_MOE to theirs, then part b.
int32_t dsra_part_a(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, int32_t which, void* ws, void* stream);
int32_t dsra_part_b(const DsraLayer* l, const DsraSlice* sl, void* ws, void* stream);
// The scores and the choice of an index source alone, for queries that lie in DSRA_IQ8, DSRA_IQS and DSRA_IW (tests, timing).
int32_t dsra_choose(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, void* ws, void* stream);
// Which experts will the next block probably need? Its router over this block's FFN input: *count (device, 384 values) = how many rows of the
// slice would pick each; with `more` the slice's rows are added to those counted before. Between part a and part b.
int32_t dsra_guess(const DsraLayer* next, const DsraSlice* sl, int32_t more, void* ws, void* stream, const uint32_t** count);
// The parts of a sum that two cards made, rows x 5120: each card sends its own through page-locked host memory, in fp16 with a scale per row, and
// keeps it rounded in the same way (out); then it adds the other one's (in). Both end with the same bits.
int32_t dsra_sum_out(float* y, uint16_t* host, float* scale, int32_t rows, void* stream);
int32_t dsra_sum_in(const uint16_t* host, const float* scale, float* y, int32_t rows, void* stream);
// Only the rows other positions read: window rows and, in a KV source, compressed rows and keys. For rows whose output nobody needs.
// The streams are left alone (an Engram block still applies its Engram, in the slice's part of the seam buffers).
int32_t dsra_rows_only(const DsraLayer* l, const DsraState* st, const DsraSlice* sl, void* ws, void* stream);

// Before the first block: row which[t] of e (5120 wide) into the four streams of row t of h, pre vectors 1, 0, 0, 0.
int32_t dsra_embed(const float* e, const uint32_t* which, float* h, float* pre, int64_t rows, void* stream);
// Rows of streams (4 x 5120 each) between a block's memory and page-locked host memory, there in fp16 with a scale per row.
int32_t dsra_rows_out(const float* h, uint16_t* to, float* scale, int64_t rows, void* stream);
int32_t dsra_rows_in(const uint16_t* from, const float* scale, float* h, int64_t rows, void* stream);
// What the drafter reads of the streams entering a block: their mean, rows x 5120 (summed in f64, as ds-ref).
int32_t dsra_tap(const float* h, float* out, int64_t rows, void* stream);
// The trunk's output rows, before the final norm: the streams behind the last block, mixed with its pre vectors, as k_mix_out of stage.cu.
int32_t dsra_mix(const float* h, const float* pre, float* out, int64_t rows, void* stream);

// c[t * ldc + r] = sum_k x[t * ldx + k] w[r * k_ + k], fp32, any rows / t; the product kernel of this file (tests, timing).
int32_t dsra_gemm(const float* w, int32_t rows, int32_t k, const float* x, int64_t ldx, int32_t t, float* c, int64_t ldc, void* stream);

#ifdef __cplusplus
}
#endif
