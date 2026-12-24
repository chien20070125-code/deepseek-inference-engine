// the compressor and the indexer of DeepSeek V4.1 Flash on the GPU, for T = 1 .. 8 rows (the model's KV compression,
// 3.5). It is the part of ds-ref Model::attention() between the window KV row and the attention itself: dsl_part_a (layer.cu)
// calls dsp_step there when a layer has a DspLayer attached, and the attention then reads its compressed rows, their list and
// their count from the device. Checked against ds-ref by tests/comp.rs, tests/comp_layer.rs and `dsrs layer-check`.
//
// Layer kinds (by the roles in DspLayer):
//   KV source + index source (2, 8, 14: ratio 2; 20: ratio 1)  compressor, index key, query, scores, top-k; 20 also makes the
//                                                               candidate blocks
//   index source only (24, 28, 32, 36)                          query, scores over layer 20's keys inside layer 20's candidate
//                                                               blocks, top-k
//   reader (every other layer with ratio > 0)                   nothing to compute: reads the rows and the choice of its sources
//
// step.h says which position and seat row t of a call is. A row sees every compressed row and key that an earlier row of the SAME
// call and seat completes, and never one that a later row completes (it only looks at rows g < (pos + 1) / ratio).
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "step.h"
#include "pack.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DSP_TMAX DSL_TMAX
#define DSP_MAX_TOPK 512   // most rows an index source picks (the stride of DspPicks.idx)
#define DSP_GRP_SLOTS 16   // positions kept of the compressor inputs; must be >= ratio - 1 + T (a rewind by up to 7 rows stays inside)
#define DSP_SEL_JOBS (2 * DSP_TMAX)  // selections one dsp_select call can run
#define DSP_MAX_CAND 2048  // most candidate blocks dsp_step_fast can choose (the stride of DspPicks.blocks)

// State of ONE KV source layer, kept across positions (device pointers). Every buffer holds one block of the size given below per
// seat, seat after seat.
typedef struct DspStore {
    float* grp_kv;     // DSP_GRP_SLOTS x 512: compressor kv products of the last positions (position p in slot p % DSP_GRP_SLOTS)
    float* grp_gate;   // the same for the gate products (ratio > 1)
    uint8_t* rows;     // max_rows compressed KV rows, roped at g * ratio (PK_FP4 of pack.h)
    uint8_t* keys;     // max_rows index keys, roped at g * ratio (PK_FP4P)
    int32_t max_rows;
} DspStore;

// What the latest index source chose for the T rows of the current step; the layers after it read the same choice.
typedef struct DspPicks {
    int32_t* idx;      // T x DSP_MAX_TOPK compressed rows, in increasing order
    int32_t* cnt;      // T
    uint8_t* cand;     // T x max_blocks keep flags of the candidate blocks (written only when the restriction is in force)
    int32_t max_blocks;
    int32_t* blocks;   // dsp_step_fast: T x DSP_MAX_CAND, the same blocks as a list in increasing order
    int32_t* nblocks;  // T
} DspPicks;

enum { DSP_CAND_NONE = 0, DSP_CAND_MAKE = 1, DSP_CAND_USE = 2 };

// One layer: weights (GGUF bytes on the device, NULL where the layer has none), parameters, state and work buffers.
typedef struct DspLayer {
    const void* comp_kv; int32_t fmt_comp_kv;      // 512 x 5120
    const void* comp_gate; int32_t fmt_comp_gate;  // 512 x 5120, ratio > 1 only
    const float* comp_norm;                        // 512
    const void* ix_k; int32_t fmt_ix_k;            // 128 x 512
    const float* ix_k_norm;                        // 128
    const void* ix_q_b; int32_t fmt_ix_q_b;        // 4096 x 1280
    const void* ix_proj; int32_t fmt_ix_proj;      // 32 x 5120
    const float* freqs;                            // 32 rope frequencies (compressor table)
    float eps;
    int32_t ratio;
    int32_t is_source, is_index, cand_role;
    int32_t topk, cand_blocks, cand_block;         // 512, 2048, 8 in the model; tests use smaller top-k / block counts
    DspStore store;
    DspPicks picks;
    // Values of the current step, kept for the checks.
    float* ckr;        // T x 512 compressor kv products
    float* cgr;        // T x 512 compressor gate products
    float* lat;        // T x 512 latent after the compressor norm, before the rope (rows that complete a group)
    float* iq;         // T x 4096 index query (roped, FP4-rounded)
    double* iw;        // T x 32 head weights (scaled)
    float* score;      // T x max_rows scores (-inf outside the candidate blocks)
    // Scratch.
    float* iq_raw;     // T x 4096
    float* iw_raw;     // T x 32
    float* bmax;       // T x max_blocks
    void* sel;         // dsp_select_bytes(max_rows)
} DspLayer;

// One step for the t rows described by `step` (device memory): x = T x 5120 normed attention input, qr = T x 1280 normed q LoRA
// row. Everything is launched on `stream`; nothing is read back to the host. A reader layer launches nothing.
// n_score / nb_cand say how much of the scoring part to launch: at least what dsp_need gives for the rows (0 = that part is not
// launched). Larger values are fine: every kernel looks at the step and leaves early, so a graph can be captured for a bucket.
int32_t dsp_step(const DspLayer* layer, const float* x, const float* qr, int32_t t, const DslStep* step, int32_t n_score, int32_t nb_cand, void* stream);
// Host: compressed rows to score (0 = no row of the window needs scores) and candidate blocks to make (0 = none). Fails when a row
// does not fit the store.
int32_t dsp_need(const DspLayer* layer, const DslRow* rows, int32_t t, int32_t* n_score, int32_t* nb_cand);

// The same step among the fast kernels of trunk.h, which make the products with x: dsp_parts adds the layer's matrices to a trk_proj call
// (behind those that are there already) and notes in *in where their products will be. The step is three launches then, for any
// length of the text. A later index source looks only at the rows of the candidate blocks: score[t][i] is that of row
// blocks[t][i / 8] * 8 + i % 8, not of row i. The scores differ from dsp_step's in the last bits only, as the products do.
typedef struct DspParts {
    const float *part, *sq;              // see TrkProj
    const float* rope;                   // trk_rope of freqs
    int32_t rows;                        // of all matrices of the trk_proj call
    int32_t at_kv, at_gate, at_proj;     // the first row of comp_kv, comp_gate and ix_proj
} DspParts;
struct TrkProj;
void dsp_parts(const DspLayer* layer, struct TrkProj* proj, DspParts* in);
int32_t dsp_step_fast(const DspLayer* layer, const DspParts* in, const float* qr, int32_t t, const DslStep* step, int32_t n_score, int32_t nb_cand, void* stream);
// The same with x given as for dsp_step (tests). scratch: DSP_ALONE floats of device memory.
#define DSP_ALONE (DSP_TMAX * (5120 + 160 + 64 + 4 * 1056))
int32_t dsp_step_fast_alone(const DspLayer* layer, const float* x, const float* qr, int32_t t, const DslStep* step, int32_t n_score, int32_t nb_cand, float* scratch, void* stream);

// y[t][r] = W[r] . x[t] with the arithmetic of ds-ref mat.rs dot(). fmt: 30 (BF16) or 0 (F32); k a multiple of 64.
int32_t dsp_matvec(int32_t fmt, const void* w, const float* x, float* y, int32_t rows, int32_t k, int32_t t, void* stream);

// Exact selection of the k largest of v[0 .. n) (ds-ref ops.rs topk_sorted: a tie goes to the lower index; -inf and NaN are never
// chosen; fewer than k when there are not enough). Output: idx in increasing order and *cnt, or flag[i] = chosen; either may be
// NULL. A job with n <= 0 is skipped (its outputs are not touched).
typedef struct DspSelJob {
    const float* v;
    int32_t n, k;
    int32_t* idx;
    int32_t* cnt;
    uint8_t* flag;
} DspSelJob;
uint64_t dsp_select_bytes(int32_t max_n);
int32_t dsp_select(const DspSelJob* jobs, int32_t njobs, void* scratch, int32_t max_n, void* stream);
// The same with the selection of dsp_step_fast (tests): k up to 2048, idx and cnt are needed, scratch of dsp_select_fast_bytes(max_n).
uint64_t dsp_select_fast_bytes(int32_t max_n);
int32_t dsp_select_fast(const DspSelJob* jobs, int32_t njobs, void* scratch, int32_t max_n, void* stream);

// Fill device memory with 0xff bytes: NaN as float, -1 as int (state that nobody has written yet must show up as a wrong result).
int32_t dsp_poison(void* p, uint64_t bytes);
int32_t dsp_layer_bytes(void);  // sizeof(DspLayer), checked by comp.rs

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
// ---- storage of the state buffers: compressed row g and index key g of a seat, its compressor inputs.
__device__ __forceinline__ uint8_t* dsp_seat_rows(const DspStore& s, int seat) { return s.rows + (size_t) seat * s.max_rows * PK_FP4_ROW; }
__device__ __forceinline__ uint8_t* dsp_seat_keys(const DspStore& s, int seat) { return s.keys + (size_t) seat * s.max_rows * PK_KEY_ROW; }
__device__ __forceinline__ float* dsp_seat_grp(float* ring, int seat) { return ring + (size_t) seat * DSP_GRP_SLOTS * 512; }
// Compressor input e of position p (grp_kv or grp_gate).
__device__ __forceinline__ float dsp_grp(const float* ring, int p, int e) { return ring[(size_t) (p % DSP_GRP_SLOTS) * 512 + e]; }
__device__ __forceinline__ void dsp_grp_put(float* ring, int p, int e, float v) { ring[(size_t) (p % DSP_GRP_SLOTS) * 512 + e] = v; }
// Keep flag of candidate block b for row t of the step.
__device__ __forceinline__ bool dsp_cand(const DspPicks& p, int t, int b) { return p.cand[(size_t) t * p.max_blocks + b] != 0; }
#endif
