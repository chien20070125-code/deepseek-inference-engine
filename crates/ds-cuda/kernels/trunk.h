// Fast kernels of the trunk's small steps, for T = 1 .. DSL_TMAX rows. layer.cu has the simple version of the same arithmetic and decides
// which one runs (dsl_ws_fast); the simple one is what these are checked against.
//
// A row's result depends neither on the other rows of the window nor on its place in it: every sum has a fixed order, and no
// multiplication and addition is joined unless the source says fmaf (trunk.cu is compiled with -fmad=false).
#pragma once
#include <stdint.h>
#include "layer.h"
#include "stage.h"
#include "xb.h"
#include "dsc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRK_BLOCKS 160                                   // blocks of a hyper-connection kernel, 32 elements each
#define TRK_PART (DSL_TMAX * TRK_BLOCKS * 32)            // floats of the partial sums
#define TRK_ROPE (DSL_TMAX * 32 * 2)                     // floats of a trk_rope table: cos and sin for 32 frequencies and every row
#define TRK_SEGS 5

// Two cards compute the same window at the same time, each with its part of the heads and hidden units. What they add to the streams they
// swap block by block: each writes its sums to a record in page-locked host memory, waits until the other's are there, and adds them.
// Everything else both compute, so their streams stay the same bit for bit. There is no flag and no fence (640 blocks and warps that
// each wait for a system-wide fence need 80 us): a place where nothing has arrived holds TRK_SWAP_NONE, no result of arithmetic, and
// whoever has read a number puts that back. The next window writes to the place only after both cards are through this one.
#define TRK_SWAP_REC (DSL_TMAX * 32)                     // floats of a block's record: 32 sums a row
#define TRK_SWAP_NONE 0x7fedcafeu
#define TRK_SWAP_WAIT 3600000000ll    // 1.3 to 1.8 s: longer than a card may wait for the host (DSS_WAIT_CYCLES), also on a card with a higher clock; below the 2 s of Windows
typedef struct TrkSwap {
    float *mine, *theirs;    // TRK_BLOCKS + 1 records each, NULL = one card has the whole sums
    uint32_t* err;           // device: gets `code` when the other card does not come; nobody waits after that
    uint32_t code;
    const uint32_t* arrived; // device: DssFeed.arrived; both cards leave the smaller of the two counts in
    uint32_t* agreed;        // this. NULL = not here. The count goes into a record of its own behind those of the blocks
} TrkSwap;

// The step between two half layers: what the first one computed goes into the four streams, and the second one's input and the partial sums
// of its mix are made from them. The mix itself (trk_mix) is needed only at the next such step, so it can be made beside the second half.
typedef struct TrkHc {
    const float* src;        // [T][4][5120] streams
    float* dst;              // [T][4][5120] the new streams, other memory than src; NULL when nothing is added to them
    const float* y;          // [T][5120] attention output; with dpart: the shared expert's output
    const float* pmix;       // [T][24] the mix `y` is added with
    const float* dpart;      // [T * 6][nch][5120] partial products of the routed experts, NULL = none
    const float* rw;         // [T][6] their weights
    const float* y_host;     // [T][5120] what the host computed, read for the rows with n_miss[t] != 0
    const uint32_t* n_miss;
    const uint32_t* here;    // [T] bit k: the partial products of the row's expert k are there, else they are 0; NULL = all are
    const float* eg_kv;      // [T][5][5120] Engram: gate[t][s] * kv[t][4] is added to stream s after that; NULL = none
    const float* eg_gate;    // [T][4]
    const void* fn;          // [24][4 * 5120] f32: `part` is made with these, NULL = not
    const float* pre;        // [T][pre_stride] weights of the streams in x, NULL = no x
    const float* norm;       // [5120] weights of the elements of x, given together with fn
    float* x;                // [T][5120] that sum, times norm; with norm it still has to be divided by its rms, which is that before norm:
    float* sq;               // [T][160] partial sums of the squares for that (row_scale in trunk.cu)
    float* tap;              // [T][5120] the streams' mean, NULL = no. Like dst and x it may be page-locked host memory, which the host reads
                             // behind a flag that a later kernel sets behind a system-wide fence: this one has none
    float* part;             // [T][160][32] partial sums for trk_mix
    int32_t nch, pre_stride, t;
    TrkSwap swap;            // of y and the experts' sums
} TrkHc;
int32_t trk_hc(const TrkHc* a, void* stream);
typedef struct TrkMix {
    const float* part;
    const float *scale, *base;
    float* mix;              // [T][24] pre | post | comb
    int32_t t, iters;
    float eps, hc_eps;
} TrkMix;
int32_t trk_mix(const TrkMix* a, void* stream);

// out[t][k] = cos and sin of (position of row t) * freqs[k], k < 32.
int32_t trk_rope(const float* freqs, const DslStep* step, float* out, int32_t t, void* stream);

// Products of one input x (TrkHc.x, not yet divided by its rms) with matrices of 5120 columns, Q8_0 or BF16 (or one of F32), whose numbers
// of rows are multiples of 8. They are left as the sums of four parts of the columns: part[t][4][rows of all matrices].
typedef struct TrkProj {
    struct {
        const void* w;
        int32_t fmt, rows;
    } seg[TRK_SEGS];
    int32_t rows, t;         // rows: of all matrices
    const float *x, *sq;
    float* x_out;            // [T][5120] x divided by its rms, for others
    float* part;
    float eps;
} TrkProj;
int32_t trk_proj(const TrkProj* a, void* stream);
// From such parts, where the first matrices are q_a and kv: the normed q row, and the window KV row (norm, rope, FP8) in the KV memory.
typedef struct TrkQkv {
    const float *part, *sq;
    const float *q_norm, *kv_norm;
    const float* rope;       // trk_rope
    const DslStep* step;
    float *qr, *kv_new;      // [T][1280], [T][512] a copy of the KV rows
    uint8_t* win;            // KV memory: position p of a seat in row seat * win_rows + (p & win_mask)
    int32_t win_rows, win_mask, t;
    float eps;
    int32_t rows;            // of all matrices in the parts
} TrkQkv;
int32_t trk_qkv(const TrkQkv* a, void* stream);

// Experts that come while the graph runs, and the guess for a later layer (DssFeed, DssGuess in stage.h).
typedef struct TrkAhead {
    const DssCame* came;             // device: of this layer; NULL = none come
    const uint32_t *agreed, *first;  // device: came[e] counts if *first <= no <= *agreed
    const void* gate;                // the router of the later layer, the second matrix in the parts, and its bias
    int32_t fmt;
    const float* bias;
    DssGuess* guess;                 // page-locked host memory; NULL = no guess
} TrkAhead;

// From such parts, where the first matrix is the router (384 rows): the picks (the arithmetic of layer.cu's k_route) and, if jobs is given, what k_jobs of stage.cu leaves.
typedef struct TrkJobs {
    const void* const* table;  // device: the 384 addresses of this layer's experts, NULL = not in VRAM
    const void* zero;
    DslPartBufs b;
    uint32_t up_off, down_off;
    XbGroup *gu_groups, *down_groups;
    DscGemvJob *gu_jobs, *down_jobs;
    DssReq* req;               // page-locked host memory, like x_host
    float* x_host;             // [T][5120]: gets x of the rows with an expert for the host; NULL = the other card gives it
    uint32_t* n_miss;          // [T] how many it has
    const uint32_t* seq;       // these two: device
    TrkAhead ahead;
    const void** blob;         // [T][6], device: the addresses of the experts (NULL = the row does without it) for xs.h; NULL = the four arrays above get jobs
    uint32_t* here;            // [T] with it: bit k = there is one
} TrkJobs;
typedef struct TrkPick {
    const float *part, *sq, *bias;
    const DslSub* sub;         // device; NULL = no shortcuts
    const void* const* table;  // as in TrkJobs, for sub
    float* score;              // [T][384]
    int32_t *picks, *own;      // [T][6]
    float* rw;                 // [T][6]
    float scale, eps;
    int32_t t, rows;           // rows: of all matrices in the parts
} TrkPick;
int32_t trk_pick(const TrkPick* a, const TrkJobs* jobs, void* stream);

// The shared expert between its products: act[t][i] = silu(min(g, lim)) * clamp(u, -lim, lim) for its fs hidden units (a multiple of 256),
// where g and u are gu[0][t][i] and gu[1][t][i], products of the x above, divided by its rms.
int32_t trk_act(const float* gu, const float* sq, float* act, int32_t fs, int32_t t, float eps, float lim, void* stream);

// Engram gates [T][4] from the streams h [T][4][5120], kv [T][5][5120] and the gate weights [4][5120].
int32_t trk_gates(const float* h, const float* kv, const float* gw, float* gate, float eps, int32_t t, float* part, uint32_t* counter, void* stream);

#ifdef __cplusplus
}
#endif
