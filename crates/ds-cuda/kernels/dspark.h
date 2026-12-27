// The DSpark drafter (3 blocks, 128 experts each, top 3) on the GPU: a seed step (the window rows of accepted trunk positions)
// and a draft step (5 rows, no causal mask inside the block, then the Markov chain over the trunk's output head). Each step is one
// CUDA graph. Checked against ds-ref by tests/dspark.rs.
#pragma once
#include <stdint.h>
#include "short.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DSD_BLOCKS 3
#define DSD_ROWS 5       // rows of a draft block: the token to draft after and 4 noise positions
#define DSD_FEW 3        // so many drafts have a graph of their own, which is quicker
#define DSD_TOP 64       // with a temperature a draft is drawn from so many tokens, the best ones
#define DSD_SEED_MAX 8   // most positions seeded at once
#define DSD_DIM 5120
#define DSD_TAPS (3 * DSD_DIM)

// Matrices are row-major, on the device. "8 bits": a signed code c per value, then a scale s (f32) per 256 values of a row; the value is
// c * s; the codes of 32 values lie in the order dspark.cu calls `nib`. "4 bits": the code of place p in that order is a nibble of byte
// (p / 8) * 4 + p % 4, the high one for the second four of 8; then a scale (BF16) per 32 values of a row; the value is 16 c * s. "MXFP4 apart": all nibble blocks (16 bytes per 32 values: the low nibbles are values 0..15,
// the high ones 16..31), and the scale bytes of all blocks in an array of their own.
typedef struct DsdBlock {
    const float* attn_norm;
    const void* q_kv;      // 4 bits, 1280 rows of attn_q_a and 512 rows of attn_kv, x 5120
    const float* q_norm;
    const float* kv_norm;
    const void* q_b;       // 4 bits, 32768 x 1280
    const float* sinks;
    const void* out_a;     // 4 bits, 8 groups of 1024 x 4096
    const void* out_b;     // 4 bits, 5120 x 8192
    const float* hc_fn[2];     // F32 24 x 20480: attention, FFN
    const float* hc_scale[2];
    const float* hc_base[2];
    const float* ffn_norm;
    const void* gates;     // 4 bits, 2304 rows of the shared gate, 2304 of the shared up, 128 of the router, x 5120
    const float* probs_b;
    const void* sh_down;   // 4 bits, 5120 x 2304
    const void* gu_q;      // MXFP4 apart: per expert 2304 gate rows and 2304 up rows x 5120
    const uint8_t* gu_e;
    const void* dn_q;      // MXFP4 apart: per expert 5120 rows x 2304
    const uint8_t* dn_e;
} DsdBlock;

typedef struct DsdWeights {
    DsdBlock blk[DSD_BLOCKS];
    const void* fc;        // 4 bits, 5120 x 15360
    const float* main_norm;
    const float* norm;
    const void* mk_embed;  // BF16 vocab x 256
    const void* mk_head;   // 8 bits, vocab x 256
    const float* conf_w;   // 5120 + 256
    DshHead head;          // the trunk's head, and the same in 2 bits
    float near_;           // DshRun.near_ for the drafts' logits; 0 = all of them exact
    int32_t drafts;        // drafts wanted, at most DSD_ROWS. The rows behind them take part in the last block's attention and end there
    const float* noise;    // embedding row of the noise token
    const float* freqs;    // 32 window rope frequencies
    float eps, hc_eps, route_scale, swiglu_limit;
    int32_t hc_iters;
    int32_t seats;         // conversations with a window of their own
} DsdWeights;

// Page-locked block between host and GPU. Fill `draft` or `seed` only while no graph of that kind runs.
typedef struct DsdHost {
    struct {
        int32_t p0;        // positions seeded so far
        int32_t y;         // the token at p0
        int32_t seat;
        float stop;        // no draft from the first row on whose confidence is below this
        uint32_t seq;
        float temp;        // 0: every draft is the best token; else it is drawn from the DSD_TOP best ones at this temperature
        double u[DSD_ROWS];  // with these numbers of [0, 1), one for each draft; 1 + a token: that token, whatever the row says
        float emb[DSD_DIM];  // embedding row of y
    } draft;
    struct {
        int32_t pos;       // position of the first row
        int32_t seat;
        int32_t n;         // rows; set by dsd_seed
        int32_t pad;
        float taps[DSD_SEED_MAX][DSD_TAPS];
    } seed;
    struct {
        int32_t tok[DSD_ROWS];  // -1: not drafted, or not wanted
        float conf[DSD_ROWS];
        uint32_t seq;           // written last
        int32_t pad[5];
        // With a temperature, what each draft was drawn from: tokens in rising order and their weights, whole numbers of at most 2^24. A token's
        // probability is its share of the sum of the weights, not about but exactly.
        int32_t id[DSD_ROWS][DSD_TOP];
        float w[DSD_ROWS][DSD_TOP];
    } out;
} DsdHost;

enum DsdBuf {
    DSD_RING = 0,  // BF16, seats x 3 x 256 x 512: position p in slot p % 256
    DSD_H,         // 4 x 5 x 4 x 5120: the embedded block, then the streams after block b (after the last one only the rows with a draft)
    DSD_PICKS,     // int32 3 x 5 x 3; of the last block only the rows with a draft count
    DSD_LOGITS,    // 5 x vocab: the rows' logits; with a temperature, those of the rows that have a draft with the bias of the token before
    DSD_NBUF
};

int32_t dsd_create(const DsdWeights* w, void** out);
int32_t dsd_destroy(void* d);
int32_t dsd_host(void* d, DsdHost** out, uint64_t* bytes);
int32_t dsd_buf(void* d, int32_t id, void** ptr, uint64_t* bytes);
// Launch (they return at once): window rows of positions pos .. pos + n - 1 from DsdHost.seed; a draft from DsdHost.draft, whose
// result is there when out.seq == draft.seq. Rows of positions the trunk throws away may be seeded: the next seeds replace them.
int32_t dsd_seed(void* d, int32_t n);
int32_t dsd_draft(void* d, int32_t drafts);
int32_t dsd_sync(void* d);
// ms per replay of the draft graph (n = 0) or of the seed graph for n rows, on what is in DsdHost.
int32_t dsd_time(void* d, int32_t n, int32_t repeats, double* out_ms);

#ifdef __cplusplus
}
#endif
