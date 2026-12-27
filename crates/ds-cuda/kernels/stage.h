// One stage of the trunk (consecutive layers on one GPU) as ONE CUDA graph per window shape, with the experts that are not in VRAM
// computed by the host while the graph runs.
//
//   host                                             GPU (one graph)
//   fill DssIn, launch                          ->   k_in: rows, table changes, streams, pre: all into VRAM
//   Engram table rows as they come, eng[i].seq  ->   (the first Engram layer waits for its own; the second one's product is made on a branch,
//                                                     beside the attention of the layers before it: layer.h, DslLater)
//                                                    layer 0: part A (x_ffn also goes to DssHost.x), router
//   req[0]: picks, weights, misses              <-   k_jobs: jobs for the product kernels, request to the host
//   misses? partial sums into DssHost.y,             part B with the resident experts (a missing one reads zeros)
//   rep[0].seq = seq                            ->   k_wait (spins only when the layer has misses), combine adds DssHost.y
//                                                    layer 1 ...
//   out.seq == seq: streams and pre             <-   k_out
//
// All of DssHost is page-locked host memory that both sides read and write directly; nothing between the launch and the result goes
// through the driver. x and y are shared by the layers: a layer's request is posted after the combine of the layer before.
//
// Two cards can share a stage (DssPair): a graph on each, with all of its layers but only a part of the heads and hidden units of each
// (DslWeights.nh, fs, fe). Both get the same window and swap their sums twice a layer (trunk.h, TrkSwap); every expert lies on both, a
// part each. The second card's requests have the same picks, but nobody answers them: the first one adds the host's sums to its own.
// A stage that starts with misses must be answered within DSS_WAIT_CYCLES per layer, else the graph ends with out.err set.
//
// With a DssFeed the host can copy experts into VRAM while the graph runs, and the next layer that picks them has them. To know which
// ones, every layer also multiplies its experts' input with the router of the layer after the next one (DssHost.guess): the streams change
// little from layer to layer, and two thirds of the guesses are right.
#pragma once
#include <stdint.h>
#include "layer.h"
#include "comp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DSS_ABI 4
#define DSS_TAPS 3                           // trunk layers whose entering streams the drafter reads
#define DSS_MAX_LAYERS 40
#define DSS_NEXPERTS 384
#define DSS_KE 6
#define DSS_MAX_UPD 1024
#define DSS_MAX_ENG 2
#define DSS_MIN_CAP 512                      // smallest position bucket (see dss_launch)
#define DSS_MAX_BLOCKS 16384                // candidate blocks per window row that can go to the next stage
#define DSS_AHEAD 2                          // the layer that a guess is for: so many after the one that makes it
#define DSS_WAIT_CYCLES 3000000000ll         // 1.0 to 1.5 s, by the clock (a disk can take half a second for one expert); Windows resets a GPU that is busy with one kernel for 2 s

// Expert `entry` = layer index in the stage * 384 + expert now sits at `base` in VRAM (NULL = not in VRAM).
typedef struct DssUpd {
    int32_t entry, pad;
    const void* base;
} DssUpd;

// Copies of experts into VRAM that a running graph can use (dss_feed_*). The copy engine writes came[layer index * 384 + expert] behind the
// expert's bytes, and then `arrived`. A layer has the expert if first <= no <= arrived (as it reads them; the two cards of a pair take the
// smaller count), or if its table says so.
typedef struct DssCame {
    const void* base;
    uint32_t no, pad;       // the number of the copy, from 1 on
} DssCame;
typedef struct DssFeed {    // device memory
    DssCame* came;
    uint32_t* arrived;      // number of the last copy that is complete
} DssFeed;

// What a stage that starts between a KV source and its readers takes over from the stage before it (another GPU), per window row.
typedef struct DssSide {
    uint8_t rows[DSL_TMAX][PK_FP4_ROW];  // the compressed row this position completes (if it does)
    uint8_t keys[DSL_TMAX][PK_KEY_ROW];  // its index key
    int32_t idx[DSL_TMAX][DSP_MAX_TOPK];
    int32_t cnt[DSL_TMAX];
    uint8_t cand[DSL_TMAX][DSS_MAX_BLOCKS];
} DssSide;
typedef struct DssSideSpec {
    DspStore store;                 // of the KV source
    DspPicks picks;
    int32_t ratio, cand_block;
} DssSideSpec;

typedef struct DssPair {
    float *mine, *theirs;           // page-locked memory both cards reach, dss_pair_bytes(layers) each, after dss_pair_clear
    int32_t second;
} DssPair;
#define DSS_ERR_SWAP 1000                    // DssOut.err: this + 2 * layer index (+ 1: the experts' sums) = the other card did not come
#define DSS_ERR_ENG 2000                     // this + i = the table rows of the stage's Engram layer i did not come

typedef struct DssIn {
    uint32_t seq;          // different for every launch, never 0; the same on the two cards of a pair
    int32_t t, n_upd;
    uint32_t first;        // copies before this one count no more: what they brought is in the table, or gone
    DslSub sub;
    int32_t pad2[2];
    DslRow row[DSL_TMAX];
    float pre[DSL_TMAX * 4];
    DssUpd upd[DSS_MAX_UPD];
    float h[DSL_TMAX * 4 * 5120];   // the streams, one after the other; with DssLayer.first one a row
    uint8_t eng[DSS_MAX_ENG][DSL_TMAX * 24 * 1024];  // Engram table rows of the stage's 1st / 2nd Engram layer (DssHost.eng)
    DssSide side;
} DssIn;

// What a layer tells the host comes in words of 8 bytes, 8 of them (a cache line) for each row: a store of 8 bytes arrives as a whole, so no
// word needs a fence and a flag behind it, for which a kernel waits 5 to 10 us whenever an expert is copied. The lower half of a word is a float
// or a count. In the upper one are an expert (bits 0 to 8), the one that the router itself had picked in its place (9 to 17; DslSub.rho may have
// replaced it), its state (18 and 19: 0 = in VRAM, 1 = the host computes it, 2 = left out by DslSub.skip), and at the top the window's mark.
// Marks come again after 2,048 windows, and a window has old words where the ones before it had fewer rows: the host clears the words first.
#define DSS_MARK(seq) (0x800u | ((seq) & 0x7ffu))
typedef struct DssReq {
    uint64_t row[DSL_TMAX][8];   // the 6 picks with their weights; the copies up to this one were there; x of this row is there (it has a pick
} DssReq;                        // with state 1; that word comes behind a fence)

// The picks that layer l + DSS_AHEAD would make of the experts' input of layer l, with their keys (score + bias), the largest first.
typedef struct DssGuess {
    uint64_t row[DSL_TMAX][8];   // 6 of them
} DssGuess;

typedef struct DssRep {
    volatile uint32_t seq;
    uint32_t pad[15];
} DssRep;

typedef struct DssOut {
    float h[DSL_TMAX * 4 * 5120];           // not with DssLayer.last
    float pre[DSL_TMAX * 4];
    uint32_t err;           // 1 + layer index of the first wait that ran out of time, 0 = fine
    volatile uint32_t seq;  // written last
    uint32_t pad[30];
    DssSide side;
    float x[DSL_TMAX * 5120];               // DssLayer.last: the trunk's output rows before the final norm
    float tap[DSS_TAPS][DSL_TMAX * 5120];   // DssLayer.tap: the mean of the streams entering that layer
} DssOut;

typedef struct DssHost {
    DssIn in;
    DssReq req[DSS_MAX_LAYERS];
    DssGuess guess[DSS_MAX_LAYERS];         // with a DssFeed, of all layers but the last DSS_AHEAD; the second card of a pair makes none
    float x[DSL_TMAX * 5120];
    DssRep rep[DSS_MAX_LAYERS];
    float y[DSL_TMAX * 5120];
    DssOut out;
    DssRep eng[DSS_MAX_ENG];                // = in.seq: all rows of in.eng[i] are there
} DssHost;
#ifdef __CUDACC__
// Such a word; `high`: its upper half without the mark.
static __device__ __forceinline__ void dss_tell(uint64_t* at, uint32_t seq, uint32_t high, uint32_t low) {
    *(volatile uint64_t*) at = (uint64_t) (DSS_MARK(seq) << 20 | high) << 32 | low;
}
#endif

typedef struct DssLayer {
    const DslWeights* w;    // must stay valid
    void* ws;               // workspaces that share their work buffers (dsl_ws_create2)
    int32_t ratio;          // 0 = window only
    int32_t topk, cand_blocks, cand_block, is_index, makes_cand, uses_cand;  // for the launch bounds of the scoring part
    uint32_t up_off, down_off;  // offsets of the up / down matrix inside an expert's blob (gate at 0)
    uint32_t blob_bytes;
    int32_t tap;            // 1 .. DSS_TAPS: leave DssOut.tap[tap - 1]; 0 = no
    int32_t last;           // the trunk ends here: leave DssOut.x
    int32_t first;          // the trunk begins here: the four streams that enter are the same, and DssIn.h has them once
} DssLayer;

// side_in: take DssIn.side into this store before the first layer; side_out: leave DssOut.side for the next stage. NULL = no.
// fast: the kernels of trunk.h (see DslFast in layer.h). pair: this is one of two cards; NULL = the only one. The second card leaves no more
// than DssOut.pre: the first one's results are the same.
int32_t dss_create(const DssLayer* layers, int32_t n, const DssSideSpec* side_in, const DssSideSpec* side_out, int32_t fast, const DssPair* pair, void** out);
uint64_t dss_pair_bytes(int32_t n_layers);
void dss_pair_clear(void* mem, uint64_t bytes);  // before the first window, and after one that failed (no graph may run)
int32_t dss_set_device(int32_t device);
int32_t dss_get_device(int32_t* device);
// Before the first graph, for a stage with the fast kernels: its graphs take what comes through `f` (which must stay).
int32_t dss_set_feed(void* st, const DssFeed* f);
int32_t dss_guesses(void* st, int32_t l);  // 1 = layer index l leaves a DssGuess
int32_t dss_destroy(void* st);
int32_t dss_host(void* st, DssHost** out, uint64_t* bytes);
// The whole expert table (layers x 384 blob addresses, NULL = not in VRAM), copied before the call returns. No graph may run.
int32_t dss_set_table(void* st, const void* const* bases);
// Capture the graph for windows of t rows whose positions are below `cap` (rounded up to a power of two >= DSS_MIN_CAP), if it is
// not there yet. *ms = time spent. once: the routed experts are read once each (DSL_ONCE of layer.h), if the stage can do it: with the fast kernels, blobs aligned to 16 bytes.
int32_t dss_prepare(void* st, int32_t t, int32_t cap, int32_t once, double* ms);
// Launch the window described in DssHost.in. The host then answers requests and waits for out.seq.
int32_t dss_launch(void* st, int32_t t, int32_t cap, int32_t once);
int32_t dss_sync(void* st);            // wait for the graph through the driver (errors)
int32_t dss_n_graphs(void* st);
// GPU time of `repeats` launches back to back of the window in DssHost.in (no misses: the host does not answer), ms per window.
// other: the stage on the other card of a pair (`devices`: of the two), which runs along; the time is then the slower one's.
int32_t dss_time(void* st, void* other, const int32_t* devices, int32_t t, int32_t cap, int32_t once, int32_t repeats, double* out_ms);

// Copies between host memory and VRAM on a stream of its own, with a page-locked buffer of `bytes`.
int32_t dss_mover_create(uint64_t bytes, void** out);
int32_t dss_mover_destroy(void* m);
uint8_t* dss_mover_buf(void* m);
int32_t dss_mover_copy(void* m, void* dst, const void* src, uint64_t n);  // host side: the buffer or other page-locked memory; returns when the bytes have arrived

// The host's end of a DssFeed for `layers` layers, on the current device.
int32_t dss_feed_create(int32_t layers, void** out);
int32_t dss_feed_destroy(void* f);
int32_t dss_feed_raw(void* f, DssFeed* out);
// Copy n bytes of page-locked memory to dst in VRAM as copy number `no` (each time one more than before): then expert `entry` is there. Returns
// at once. At most DSS_FEED_MOST copies may be under way.
#define DSS_FEED_MOST 64
int32_t dss_feed_send(void* f, int32_t entry, void* dst, const void* src, uint64_t n, uint32_t no);
int32_t dss_feed_wait(void* f);        // until all of them have come

// Used by layer.cu: part B with device job arrays.
typedef struct DslPartB {
    const void *gu_groups, *down_groups;   // XbGroup arrays on the device (table formats): T of 12 matrices, 6 T of 1
    const void *gu_jobs, *down_jobs;       // DscGemvJob arrays (direct formats): 12 T, 6 T
    const float* y_host;                   // partial sums the host computed
    const uint32_t* n_miss;                // device: [t] how many experts of this layer the host computes for a row
    const void* const* blob;               // with DSL_ONCE, in place of the four arrays: XsArgs of xs.h
    uint32_t up_off, down_off;
    const uint32_t* here;                  // device: [t] bit k: expert k of the row is in VRAM, so it has results. NULL = all
} DslPartB;
// The stage calls this for the job writer: where part B puts its values.
typedef struct DslPartBufs {
    const float* x;                        // T x 5120
    float *gu_part, *act, *dpart;
    uint64_t pstride;
    int32_t nch_down;
    int32_t gu_table, down_table;          // 1 = XbGroup jobs, 0 = DscGemvJob jobs
    int32_t fe;                            // hidden units of an expert (DslWeights.fe)
    const int32_t *picks, *own;
    const float* rw;
    float *h_in, *h_out, *f_mix;
} DslPartBufs;
int32_t dsl_part_b_bufs(const DslWeights* w, void* ws, DslPartBufs* out);
// Launches everything of part B up to the combine step, and the combine step, separately (the wait goes in between).
int32_t dsl_part_b_products(const DslWeights* w, void* ws, int32_t t, const DslPartB* b, void* stream);
int32_t dsl_part_b_finish(const DslWeights* w, void* ws, int32_t t, const DslPartB* b, void* stream);
// What the host brings while the graph runs (await.h) is there when there->seq == *seq; after DSS_WAIT_CYCLES without that *err = code.
typedef struct DslAwait {
    const DssRep* there;     // page-locked host memory; NULL = no need to wait
    const uint32_t* seq;     // device, like the next two
    uint32_t* seen;          // gets *seq when the kernel's first block has seen the flag; NULL = it has only one
    uint32_t* err;
    uint32_t code;
} DslAwait;
// Where the Engram table rows are (NULL = DSL_ENG_BYTES), and when.
int32_t dsl_ws_engram_src(void* ws, const void* rows, const DslAwait* come);
// t rows of the table that are there -> e [t][6144], for DslSide.later.
int32_t dsl_engram_rows(const void* rows, float* e, int32_t t, void* stream);

#ifdef __cplusplus
}
#endif
