// See stage.h.
#include "dsc.h"
#include "xb.h"
#include "trunk.h"
#include "await.h"
#include "xs.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <tuple>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = 5120, HC = 4, KE = DSS_KE, NE = DSS_NEXPERTS, MIX = 24, TM = DSL_TMAX;
constexpr size_t SWAP_SITE = (size_t) (TRK_BLOCKS + 1) * TRK_SWAP_REC;  // floats of one swap
constexpr int FEED_RING = 2 * DSS_FEED_MOST;
static_assert(offsetof(DssIn, h) % 16 == 0 && offsetof(DssIn, eng) % 16 == 0, "the kernels read 16 bytes at a time");
static_assert(offsetof(DssHost, req) % 64 == 0 && offsetof(DssHost, guess) % 64 == 0, "a row of a request is a cache line");

// Device side of one stage.
struct Dev {
    DslStep step;
    DslSub sub;
    uint32_t seq, err;
    uint32_t first, agreed;  // see DssFeed; agreed: for a pair
    uint32_t n_miss[DSS_MAX_LAYERS][TM];
    uint32_t here[TM];  // of the layer whose experts were picked last, as Jobs
    uint32_t seen[DSS_MAX_ENG];  // see DslAwait
    float pre[TM * HC];
    float rope[2][TRK_ROPE];  // of the layers without and with compressed rows
};
struct Jobs {
    XbGroup gu_groups[TM];
    XbGroup down_groups[TM * KE];
    DscGemvJob gu_jobs[TM * 2 * KE];
    DscGemvJob down_jobs[TM * KE];
    const void* blob[TM * KE];
};

// What the host gives a window, into VRAM. Block 0: rows, pre vectors and expert table changes, of which the first ones are read along with
// the rest, before it is known how many there are. The other blocks: the streams, 16 bytes a thread; `once`: the four of a row are the same.
__global__ void k_in(const DssIn* __restrict__ in, Dev* __restrict__ d, const void** __restrict__ table, float4* __restrict__ h, bool once) {
    const int i = threadIdx.x;
    if (blockIdx.x > 0) {
        const int e = (blockIdx.x - 1) * blockDim.x + i, t = e / (D / 4), k = e - t * (D / 4);
        const float4 v = ((const float4*) in->h)[e];
        if (!once) h[e] = v;
        else
#pragma unroll
            for (int s = 0; s < HC; ++s) h[(t * HC + s) * (D / 4) + k] = v;
        return;
    }
    const DssUpd u = in->upd[i];
    if (i < TM) d->step.row[i] = in->row[i];
    if (i < TM * HC) d->pre[i] = in->pre[i];
    if (i == 0) {
        d->sub = in->sub;
        d->seq = in->seq;
        d->err = 0;
        d->first = in->first;
    }
    const int n = in->n_upd;
    if (i < n) table[u.entry] = u.base;
    for (int k = i + blockDim.x; k < n; k += blockDim.x) {
        const DssUpd u = in->upd[k];
        table[u.entry] = u.base;
    }
}

// One thread per (row, expert): the jobs of the product kernels for the experts the router picked, and the request to the host. An expert
// that is not in VRAM gets a pointer to zeros (its products are exactly 0), and the host computes it.
struct JobArgs {
    const void* const* table;  // of this layer
    const void* zero;
    DslPartBufs b;
    uint32_t up_off, down_off;
    Jobs* jobs;
    Dev* d;
    DssReq* req;
    int layer, T;
};
__global__ void k_jobs(JobArgs a) {
    __shared__ unsigned miss[TM];
    const int i = threadIdx.x, t = i / KE, e = i - t * KE, T = a.T;
    if (i < TM) miss[i] = 0;
    __syncthreads();
    if (i < T * KE) {
        const int id = a.b.picks[i];
        const bool ok = id >= 0 && id < NE;
        const uint8_t* base = ok ? (const uint8_t*) a.table[id] : nullptr;
        const void *gate = a.zero, *up = a.zero, *down = a.zero;
        int state = 0;
        if (base) {
            gate = base;
            up = base + a.up_off;
            down = base + a.down_off;
        } else {
            float all = 0.f;
            for (int k = 0; k < KE; ++k) all += a.b.rw[t * KE + k];
            state = a.b.rw[i] < a.d->sub.skip * all ? 2 : 1;
            if (state == 1) atomicAdd(&miss[t], 1u);
        }
        const float* x = a.b.x + (size_t) t * D;
        float* gu = a.b.gu_part + (size_t) t * a.b.pstride;
        const float* act = a.b.act + (size_t) (e * T + t) * a.b.fe;
        float* dp = a.b.dpart + (size_t) i * a.b.nch_down * D;
        if (a.b.gu_table) {
            XbGroup& g = a.jobs->gu_groups[t];
            g.w[2 * e] = gate;
            g.w[2 * e + 1] = up;
            if (e == 0) {
                g.x = x;
                g.y = gu;
                g.nw = 2 * KE;
                g.xpart = nullptr;
                g.xnch = g.xnw = g.xj = 0;
            }
        } else {
            a.jobs->gu_jobs[2 * i] = {gate, x, gu + (size_t) (2 * e) * a.b.fe};
            a.jobs->gu_jobs[2 * i + 1] = {up, x, gu + (size_t) (2 * e + 1) * a.b.fe};
        }
        if (a.b.down_table) {
            XbGroup& g = a.jobs->down_groups[i];
            g.x = act;
            g.y = dp;
            g.nw = 1;
            g.w[0] = down;
            g.xpart = nullptr;
            g.xnch = g.xnw = g.xj = 0;
        } else {
            a.jobs->down_jobs[i] = {down, act, dp};
        }
        dss_tell(&a.req->row[t][e], a.d->seq, state << 18 | a.b.own[i] << 9 | id, __float_as_uint(a.b.rw[i]));
    }
    __syncthreads();
    if (i < T) {
        a.d->n_miss[a.layer][i] = miss[i];
        dss_tell(&a.req->row[i][KE], a.d->seq, 0, 0);
        dss_tell(&a.req->row[i][KE + 1], a.d->seq, 0, 0);  // k_premix_norm has left x
    }
}

// One thread: wait for what the host brings. n_miss: for its sums of a layer, if it computes experts for one of the T rows.
__global__ void k_wait(const uint32_t* __restrict__ n_miss, DslAwait come, int T) {
    uint32_t n = !n_miss;
    for (int t = 0; n_miss && t < T; ++t) n += n_miss[t];
    if (n) await_host(come);
}

// Streams to the host. Grid (blocks, 1), block 256, 16 bytes a thread.
__global__ void k_out(const float4* __restrict__ h, float4* __restrict__ out, int n4) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) out[i] = h[i];
    __threadfence_system();
}
// The end, one thread: the pre vectors, then the flag. The fence is for whatever the graph has left in host memory: all of its kernels have
// ended before this one begins, so what they wrote comes before the flag as well.
__global__ void k_out_flag(const float* __restrict__ mix, const Dev* __restrict__ d, DssOut* __restrict__ out, int T) {
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < HC; ++k) out->pre[t * HC + k] = mix[t * MIX + k];
    out->err = d->err;
    __threadfence_system();
    out->seq = d->seq;
}

// What the drafter reads of a row: the mean of the streams entering a layer (f64, as ds-ref). grid (D / 256, T), block 256.
__global__ void k_tap(const float* __restrict__ h, float* __restrict__ out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    double a = 0.0;
    for (int s = 0; s < HC; ++s) a += (double) h[((size_t) t * HC + s) * D + i];
    out[(size_t) t * D + i] = (float) (0.25 * a);
    __threadfence_system();
}
// The trunk's output rows: the streams mixed with the last pre vector (the arithmetic of layer.cu's k_premix_norm). Same grid.
__global__ void k_mix_out(const float* __restrict__ h, const float* __restrict__ mix, float* __restrict__ out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const float *hv = h + (size_t) t * HC * D, *wv = mix + t * MIX;
    float a = 0.f;
    for (int s = 0; s < HC; ++s) a += wv[s] * hv[s * D + i];
    out[(size_t) t * D + i] = a;
    __threadfence_system();
}

// The part of the state that the stage on the next GPU needs, one block per row.
__global__ void k_side_out(DssSideSpec a, const Dev* __restrict__ d, DssSide* __restrict__ o) {
    const int t = blockIdx.x, i = threadIdx.x, n = blockDim.x;
    const DslRow r = d->step.row[t];
    const int done = (r.pos + 1) / a.ratio;
    if ((r.pos + 1) % a.ratio == 0) {
        const uint8_t *row = pk_comp_row(dsp_seat_rows(a.store, r.seat), done - 1), *key = pk_key_row(dsp_seat_keys(a.store, r.seat), done - 1);
        for (int e = i; e < PK_FP4_ROW / 4; e += n) ((uint32_t*) o->rows[t])[e] = ((const uint32_t*) row)[e];
        for (int e = i; e < PK_KEY_ROW / 4; e += n) ((uint32_t*) o->keys[t])[e] = ((const uint32_t*) key)[e];
    }
    for (int k = i; k < DSP_MAX_TOPK; k += n) o->idx[t][k] = a.picks.idx[(size_t) t * DSP_MAX_TOPK + k];
    if (i == 0) o->cnt[t] = a.picks.cnt[t];
    const int nb = (done + a.cand_block - 1) / a.cand_block;
    if (nb <= a.picks.max_blocks)
        for (int b = i; b < nb; b += n) o->cand[t][b] = a.picks.cand[(size_t) t * a.picks.max_blocks + b];
    __threadfence_system();
}
__global__ void k_side_in(const DssSide* __restrict__ o, const Dev* __restrict__ d, DssSideSpec a) {
    const int t = blockIdx.x, i = threadIdx.x, n = blockDim.x;
    const DslRow r = d->step.row[t];
    const int done = (r.pos + 1) / a.ratio;
    if ((r.pos + 1) % a.ratio == 0) {
        uint8_t *row = (uint8_t*) pk_comp_row(dsp_seat_rows(a.store, r.seat), done - 1), *key = (uint8_t*) pk_key_row(dsp_seat_keys(a.store, r.seat), done - 1);
        for (int e = i; e < PK_FP4_ROW / 4; e += n) ((uint32_t*) row)[e] = ((const uint32_t*) o->rows[t])[e];
        for (int e = i; e < PK_KEY_ROW / 4; e += n) ((uint32_t*) key)[e] = ((const uint32_t*) o->keys[t])[e];
    }
    for (int k = i; k < DSP_MAX_TOPK; k += n) a.picks.idx[(size_t) t * DSP_MAX_TOPK + k] = o->idx[t][k];
    if (i == 0) a.picks.cnt[t] = o->cnt[t];
    const int nb = (done + a.cand_block - 1) / a.cand_block;
    if (nb <= a.picks.max_blocks)
        for (int b = i; b < nb; b += n) a.picks.cand[(size_t) t * a.picks.max_blocks + b] = o->cand[t][b];
}

struct Stage {
    bool fast = false;
    DssPair pair = {};
    DssFeed feed = {};
    DssSideSpec side_in = {}, side_out = {};  // ratio 0 = none
    std::vector<DssLayer> layers;
    std::vector<DslPartBufs> bufs;
    DssHost* host = nullptr;
    Dev* dev = nullptr;
    Jobs* jobs = nullptr;
    const void** table = nullptr;  // layers x 384 blob addresses on the device
    void* zero = nullptr;
    cudaStream_t s = nullptr;
    DslSide side = {};
    cudaEvent_t picked = nullptr;  // a layer has picked its experts
    float *later_e = nullptr, *later_kv = nullptr;  // see DslLater, for the second Engram layer
    std::map<std::tuple<int, int, int>, cudaGraphExec_t> graphs;  // rows, position bucket, DSL_ONCE
};

int bucket(int cap) {
    int b = DSS_MIN_CAP;
    while (b < cap) b *= 2;
    return b;
}

// `once`: DslFast.on has DSL_ONCE, if the stage can do it.
std::tuple<int, int, bool> key_of(const Stage* st, int t, int cap, bool once) {
    const auto can = [](const DssLayer& y) { return xs_ok(y.w->fmt_exp_gu, y.w->fmt_exp_down, y.w->fe) && y.up_off % 16 == 0 && y.down_off % 16 == 0; };
    return {t, bucket(cap), once && st->fast && std::all_of(st->layers.begin(), st->layers.end(), can)};
}

// Can layer l guess for a later one? Two matrices share a kernel unless they are F32.
bool guesses(const Stage* st, int l) {
    const auto small = [&](int k) { return st->layers[k].w->fmt_gate_inp != 0; };
    return st->feed.came && !(st->pair.mine && st->pair.second) && l + DSS_AHEAD < (int) st->layers.size() && small(l) && small(l + DSS_AHEAD);
}

int32_t launch_all(Stage* st, int T, int cap, bool once_each) {
    cudaStream_t s = st->s;
    DssHost* H = st->host;
    const bool fast = st->fast, once = st->layers[0].first;
    k_in<<<1 + T * (once ? 1 : HC) * D / 4 / 256, 256, 0, s>>>(&H->in, st->dev, st->table, (float4*) st->bufs[0].h_in, once);
    CK(cudaGetLastError());
    if (st->side_in.ratio) {
        k_side_in<<<T, 256, 0, s>>>(&H->in.side, st->dev, st->side_in);
        CK(cudaGetLastError());
    }
    int neng = 0;
    st->side.busy = 0;
    st->side.later = {};
    const int n = (int) st->layers.size();
    const bool two = st->pair.mine, second = two && st->pair.second;
    const auto swap = [&](int l, int half) {
        const size_t at = (size_t) (2 * l + half) * SWAP_SITE;
        const bool count = st->feed.came && half == 0;  // the step before the router
        return TrkSwap{st->pair.mine + at, st->pair.theirs + at, &st->dev->err, (uint32_t) (DSS_ERR_SWAP + 2 * l + half), count ? st->feed.arrived : nullptr, count ? &st->dev->agreed : nullptr};
    };
    for (int k = 0; k < 2 && fast; ++k)
        for (const DssLayer& y : st->layers)
            if ((y.ratio > 0) == k) {
                CKD(trk_rope(y.w->freqs, &st->dev->step, st->dev->rope[k], T, s));
                break;
            }
    int e1 = -1, e2 = -1;  // the Engram layers
    for (int l = 0; l < n; ++l)
        if (st->layers[l].w->engram_kv) (e1 < 0 ? e1 : e2) = l;
    const bool later = st->later_e != nullptr;
    if (later) {  // the rows of the second one, as soon as they come
        const cudaStream_t q = (cudaStream_t) st->side.stream[2];
        CK(cudaEventRecord(st->picked, s));
        CK(cudaStreamWaitEvent(q, st->picked, 0));
        k_wait<<<1, 1, 0, q>>>(nullptr, DslAwait{&H->eng[1], &st->dev->seq, nullptr, &st->dev->err, (uint32_t) (DSS_ERR_ENG + 1)}, T);
        CK(cudaGetLastError());
        CKD(dsl_engram_rows(H->in.eng[1], st->later_e, T, q));
    }
    for (int l = 0; l < n; ++l) {
        const DssLayer& y = st->layers[l];
        const DslPartBufs& b = st->bufs[l];
        // the streams alternate between two buffers (in the fast version between h_in and DSL_MID); the pre vector of the layer before is
        // the head of its FFN mix
        const bool odd = !fast && l % 2, end = l == n - 1;
        float* out = fast ? (end && !y.last && !second ? H->out.h : nullptr) : odd ? b.h_in : b.h_out;  // nullptr: a buffer on the card
        CKD(dsl_ws_link(y.ws, odd ? b.h_out : b.h_in, l ? b.f_mix : st->dev->pre, l ? MIX : HC, out, H->x));
        const void* const* table = st->table + (size_t) l * NE;
        DslFast f = {fast};
        TrkAhead ahead = {};
        if (st->feed.came) {
            ahead.came = st->feed.came + (size_t) l * NE;
            ahead.agreed = two ? &st->dev->agreed : st->feed.arrived;
            ahead.first = &st->dev->first;
        }
        if (guesses(st, l)) {
            const DslWeights* w = st->layers[l + DSS_AHEAD].w;
            ahead.gate = w->gate_inp;
            ahead.fmt = w->fmt_gate_inp;
            ahead.bias = w->probs_b;
            ahead.guess = &H->guess[l];
        }
        const TrkJobs jobs = {table, st->zero, b, y.up_off, y.down_off, st->jobs->gu_groups, st->jobs->down_groups, st->jobs->gu_jobs, st->jobs->down_jobs,
                              &H->req[l], second ? nullptr : H->x, st->dev->n_miss[l], &st->dev->seq, ahead, once_each ? st->jobs->blob : nullptr, st->dev->here};
        const uint32_t* const here = once_each ? st->dev->here : nullptr;
        const TrkSwap swaps[3] = {swap(l, 0), swap(l, 1), l ? swap(l - 1, 1) : TrkSwap{}};
        if (fast) {
            if (l) f = {1, once_each ? 1 : st->bufs[l - 1].nch_down, second ? nullptr : H->y, st->dev->n_miss[l - 1]};
            if (l) f.here = here;
            if (once_each) f.on |= DSL_ONCE;
            if (y.tap && !second) f.tap = H->out.tap[y.tap - 1];
            if (y.last && !second) f.x_out = H->out.x;
            f.rope = st->dev->rope[y.ratio > 0];
            f.jobs = &jobs;
            if (two) f.swap = swaps;
            if (st->side.stream[0]) f.side = &st->side;
        }
        CKD(dsl_ws_fast(y.ws, &f));
        if (y.w->engram_kv) {
            if (neng >= DSS_MAX_ENG) return dsc_fail_(cudaErrorInvalidValue, "dss: too many Engram layers");
            const DslAwait come = {&H->eng[neng], &st->dev->seq, &st->dev->seen[neng], &st->dev->err, (uint32_t) (DSS_ERR_ENG + neng)};
            CKD(dsl_ws_engram_src(y.ws, H->in.eng[neng], &come));
            ++neng;
        }
        if (l == e1 + 1 && later) {
            const int layers = e2 - e1 - 1 > 0 ? e2 - e1 - 1 : 1, blocks = (HC + 1) * D / 32;  // a kernel's block takes up to 32 rows of the matrix
            st->side.later = {st->layers[e2].w, st->later_e, st->later_kv, (blocks + layers - 1) / layers * 32, 0};
        }
        if (y.tap && !fast) {
            k_tap<<<dim3(D / 256, T), 256, 0, s>>>(l % 2 ? b.h_out : b.h_in, H->out.tap[y.tap - 1]);
            CK(cudaGetLastError());
        }
        int n_score = 0, nb = 0;
        if (y.is_index) {
            const int rows = cap / y.ratio, blocks = (rows + y.cand_block - 1) / y.cand_block;
            const bool cand = blocks > y.cand_blocks;
            if (rows > y.topk || (cand && (y.makes_cand || y.uses_cand))) n_score = rows;
            if (cand && y.makes_cand) nb = blocks;
        }
        CKD(dsl_ws_sub(y.ws, &st->dev->sub, table));
        CKD(dsl_part_a_step(y.w, y.ws, T, &st->dev->step, n_score, nb, s));
        if (!fast) {
            const JobArgs a = {table, st->zero, b, y.up_off, y.down_off, st->jobs, st->dev, &H->req[l], l, T};
            k_jobs<<<1, TM * KE, 0, s>>>(a);
            CK(cudaGetLastError());
        }
        const DslPartB pb = {st->jobs->gu_groups, st->jobs->down_groups, st->jobs->gu_jobs, st->jobs->down_jobs, second ? nullptr : H->y, st->dev->n_miss[l], st->jobs->blob, y.up_off, y.down_off, here};
        // the kernel that waits for the host takes 1 us also when it need not: it goes on the branch of the shared expert, which ends before the
        // routed ones do
        cudaStream_t w = s;
        if (!second && fast && st->side.stream[0]) {
            w = (cudaStream_t) st->side.stream[0];
            CK(cudaEventRecord(st->picked, s));
        }
        CKD(dsl_part_b_products(y.w, y.ws, T, &pb, s));
        if (!second) {
            if (w != s) CK(cudaStreamWaitEvent(w, st->picked, 0));
            k_wait<<<1, 1, 0, w>>>(st->dev->n_miss[l], DslAwait{&H->rep[l], &st->dev->seq, nullptr, &st->dev->err, (uint32_t) (1 + l)}, T);
            CK(cudaGetLastError());
        }
        if (!fast || end) CKD(dsl_part_b_finish(y.w, y.ws, T, &pb, s));
    }
    const DslPartBufs& b = st->bufs[n - 1];
    if (!fast) {
        const float* h = n % 2 ? b.h_out : b.h_in;
        if (st->layers[n - 1].last) k_mix_out<<<dim3(D / 256, T), 256, 0, s>>>(h, b.f_mix, H->out.x);
        else k_out<<<T * HC * D / 4 / 256, 256, 0, s>>>((const float4*) h, (float4*) H->out.h, T * HC * D / 4);
        CK(cudaGetLastError());
    }
    if (st->side_out.ratio) {
        k_side_out<<<T, 256, 0, s>>>(st->side_out, st->dev, &H->out.side);
        CK(cudaGetLastError());
    }
    k_out_flag<<<1, 1, 0, s>>>(b.f_mix, st->dev, &H->out, T);
    CK(cudaGetLastError());
    return 0;
}
}  // namespace

extern "C" int32_t dss_destroy(void* p) {
    Stage* st = (Stage*) p;
    if (!st) return 0;
    if (st->s) cudaStreamSynchronize(st->s);
    for (auto& g : st->graphs) cudaGraphExecDestroy(g.second);
    if (st->s) cudaStreamDestroy(st->s);
    if (st->picked) cudaEventDestroy(st->picked);
    for (void* e : st->side.event)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* q : st->side.stream)
        if (q) cudaStreamDestroy((cudaStream_t) q);
    cudaFree(st->later_e);
    cudaFree(st->later_kv);
    cudaFreeHost(st->host);
    cudaFree(st->dev);
    cudaFree(st->jobs);
    cudaFree(st->table);
    cudaFree(st->zero);
    delete st;
    return 0;
}

extern "C" int32_t dss_set_device(int32_t device) {
    CK(cudaSetDevice(device));
    return 0;
}

extern "C" int32_t dss_get_device(int32_t* device) {
    int d = 0;
    CK(cudaGetDevice(&d));
    *device = d;
    return 0;
}

extern "C" uint64_t dss_pair_bytes(int32_t n_layers) { return (uint64_t) n_layers * 2 * SWAP_SITE * sizeof(float); }
extern "C" void dss_pair_clear(void* mem, uint64_t bytes) {
    for (uint64_t i = 0; i < bytes / 4; ++i) ((volatile uint32_t*) mem)[i] = TRK_SWAP_NONE;
}

extern "C" int32_t dss_create(const DssLayer* layers, int32_t n, const DssSideSpec* side_in, const DssSideSpec* side_out, int32_t fast, const DssPair* pair, void** out) {
    if (n < 1 || n > DSS_MAX_LAYERS) return dsc_fail_(cudaErrorInvalidValue, "dss_create: layers");
    if (pair && (!fast || !pair->mine || !pair->theirs)) return dsc_fail_(cudaErrorInvalidValue, "dss_create: two cards swap in the fast kernels, through host memory");
    Stage* st = new Stage();
    uint32_t blob = 0;
    int32_t r = 0;
    st->fast = fast;
    if (pair) st->pair = *pair;
    if (side_in) st->side_in = *side_in;
    if (side_out) st->side_out = *side_out;
    for (const DssSideSpec* p : {side_in, side_out})
        if (p && (p->ratio < 1 || p->picks.max_blocks > DSS_MAX_BLOCKS)) r = dsc_fail_(cudaErrorInvalidValue, "dss_create: too many candidate blocks for the hand-over");
    for (int l = 0; l < n && r == 0; ++l) {
        st->layers.push_back(layers[l]);
        blob = layers[l].blob_bytes > blob ? layers[l].blob_bytes : blob;
        DslPartBufs b;
        r = dsl_part_b_bufs(layers[l].w, layers[l].ws, &b);
        st->bufs.push_back(b);
        if (r == 0 && l > 0 && b.x != st->bufs[0].x) r = dsc_fail_(cudaErrorInvalidValue, "dss_create: the layers do not share their work buffers");
    }
    auto ck = [&](cudaError_t e, const char* w) { if (r == 0 && e != cudaSuccess) r = dsc_fail_(e, w); };
    if (r == 0) {
        ck(cudaHostAlloc((void**) &st->host, sizeof(DssHost), cudaHostAllocMapped), "dss_create: host memory");
        ck(cudaMalloc((void**) &st->dev, sizeof(Dev)), "dss_create");
        ck(cudaMalloc((void**) &st->jobs, sizeof(Jobs)), "dss_create");
        ck(cudaMalloc((void**) &st->table, (size_t) n * NE * sizeof(void*)), "dss_create");
        ck(cudaMalloc(&st->zero, blob), "dss_create");
        if (r == 0) {
            memset((void*) st->host, 0, sizeof(DssHost));
            ck(cudaMemset(st->dev, 0, sizeof(Dev)), "dss_create");
            ck(cudaMemset(st->jobs, 0, sizeof(Jobs)), "dss_create");
            ck(cudaMemset(st->table, 0, (size_t) n * NE * sizeof(void*)), "dss_create");
            ck(cudaMemset(st->zero, 0, blob), "dss_create");
            ck(cudaStreamCreateWithPriority(&st->s, cudaStreamNonBlocking, -2), "dss_create");
            if (fast && !getenv("DSRS_ONE")) {
                for (int i = 0; i < 3; ++i) {
                    ck(cudaStreamCreateWithFlags((cudaStream_t*) &st->side.stream[i], cudaStreamNonBlocking), "dss_create");
                    ck(cudaEventCreateWithFlags((cudaEvent_t*) &st->side.event[i], cudaEventDisableTiming), "dss_create");
                }
                ck(cudaEventCreateWithFlags(&st->picked, cudaEventDisableTiming), "dss_create");
                if (std::count_if(layers, layers + n, [](const DssLayer& y) { return y.w->engram_kv != nullptr; }) > 1) {
                    ck(cudaMalloc((void**) &st->later_e, (size_t) TM * 24 * 256 * sizeof(float)), "dss_create");
                    ck(cudaMalloc((void**) &st->later_kv, (size_t) TM * (HC + 1) * D * sizeof(float)), "dss_create");
                }
            }
            // The SM on which it waits for the host has room then for a block of a kernel that needs much shared memory (xs.cu); in the other mode that block has to wait too.
            ck(cudaFuncSetAttribute(k_wait, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), "dss_create");
            ck(cudaDeviceSynchronize(), "dss_create");
        }
    }
    if (r) {
        dss_destroy(st);
        return r;
    }
    *out = st;
    return 0;
}

extern "C" int32_t dss_guesses(void* p, int32_t l) { return guesses((Stage*) p, l); }

extern "C" int32_t dss_set_feed(void* p, const DssFeed* f) {
    Stage* st = (Stage*) p;
    if (!st->fast || !st->graphs.empty()) return dsc_fail_(cudaErrorInvalidValue, "dss_set_feed: a stage with the fast kernels, before its first graph");
    st->feed = *f;
    return 0;
}

extern "C" int32_t dss_host(void* p, DssHost** out, uint64_t* bytes) {
    *out = ((Stage*) p)->host;
    *bytes = sizeof(DssHost);
    return 0;
}

extern "C" int32_t dss_set_table(void* p, const void* const* bases) {
    Stage* st = (Stage*) p;
    CK(cudaStreamSynchronize(st->s));
    CK(cudaMemcpy(st->table, bases, st->layers.size() * NE * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());  // the graph stream is not ordered with the default stream
    return 0;
}

namespace {
struct Feed {
    struct Item {               // what the copy engine writes behind an expert
        DssCame came;
        uint32_t no, pad[11];
    };
    DssFeed dev = {};
    Item* ring = nullptr;       // page-locked
    cudaStream_t s = nullptr;
    int layers = 0;
};
}  // namespace
extern "C" int32_t dss_feed_destroy(void* p) {
    Feed* f = (Feed*) p;
    if (!f) return 0;
    if (f->s) cudaStreamSynchronize(f->s);
    if (f->s) cudaStreamDestroy(f->s);
    cudaFree(f->dev.came);
    cudaFree(f->dev.arrived);
    cudaFreeHost(f->ring);
    delete f;
    return 0;
}
extern "C" int32_t dss_feed_create(int32_t layers, void** out) {
    Feed* f = new Feed();
    f->layers = layers;
    int32_t r = 0;
    auto ck = [&](cudaError_t e) { if (r == 0 && e != cudaSuccess) r = dsc_fail_(e, "dss_feed_create"); };
    const size_t bytes = (size_t) layers * NE * sizeof(DssCame);
    ck(cudaMalloc((void**) &f->dev.came, bytes));
    ck(cudaMalloc((void**) &f->dev.arrived, 64));
    ck(cudaHostAlloc((void**) &f->ring, FEED_RING * sizeof(Feed::Item), cudaHostAllocDefault));
    ck(cudaStreamCreateWithFlags(&f->s, cudaStreamNonBlocking));
    if (r == 0) {
        ck(cudaMemset(f->dev.came, 0, bytes));
        ck(cudaMemset(f->dev.arrived, 0, 64));
        ck(cudaDeviceSynchronize());
    }
    if (r) {
        dss_feed_destroy(f);
        return r;
    }
    *out = f;
    return 0;
}
extern "C" int32_t dss_feed_raw(void* p, DssFeed* out) {
    *out = ((Feed*) p)->dev;
    return 0;
}
extern "C" int32_t dss_feed_send(void* p, int32_t entry, void* dst, const void* src, uint64_t n, uint32_t no) {
    Feed* f = (Feed*) p;
    if (entry < 0 || entry >= f->layers * NE) return dsc_fail_(cudaErrorInvalidValue, "dss_feed_send: entry");
    Feed::Item& i = f->ring[no % FEED_RING];
    i.came = {dst, no, 0};
    i.no = no;
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, f->s));
    CK(cudaMemcpyAsync(f->dev.came + entry, &i.came, sizeof(DssCame), cudaMemcpyHostToDevice, f->s));
    CK(cudaMemcpyAsync(f->dev.arrived, &i.no, sizeof(uint32_t), cudaMemcpyHostToDevice, f->s));
    const cudaError_t q = cudaStreamQuery(f->s);  // makes the driver submit the work now
    if (q != cudaSuccess && q != cudaErrorNotReady) return dsc_fail_(q, "dss_feed_send");
    return 0;
}
extern "C" int32_t dss_feed_wait(void* p) {
    CK(cudaStreamSynchronize(((Feed*) p)->s));
    return 0;
}

namespace {
struct Mover {
    void* buf = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e = nullptr;
};
}  // namespace
extern "C" int32_t dss_mover_destroy(void* p) {
    Mover* m = (Mover*) p;
    if (!m) return 0;
    if (m->s) cudaStreamSynchronize(m->s);
    if (m->e) cudaEventDestroy(m->e);
    if (m->s) cudaStreamDestroy(m->s);
    cudaFreeHost(m->buf);
    delete m;
    return 0;
}
extern "C" int32_t dss_mover_create(uint64_t bytes, void** out) {
    Mover* m = new Mover();
    int32_t r = 0;
    auto ck = [&](cudaError_t e) { if (r == 0 && e != cudaSuccess) r = dsc_fail_(e, "dss_mover_create"); };
    ck(cudaHostAlloc(&m->buf, bytes, cudaHostAllocDefault));
    if (r == 0) ck(cudaStreamCreateWithFlags(&m->s, cudaStreamNonBlocking));
    if (r == 0) ck(cudaEventCreateWithFlags(&m->e, cudaEventBlockingSync | cudaEventDisableTiming));
    if (r) {
        dss_mover_destroy(m);
        return r;
    }
    *out = m;
    return 0;
}
extern "C" uint8_t* dss_mover_buf(void* m) { return (uint8_t*) ((Mover*) m)->buf; }
extern "C" int32_t dss_mover_copy(void* p, void* dst, const void* src, uint64_t n) {
    Mover* m = (Mover*) p;
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, m->s));  // which way: the addresses tell
    CK(cudaEventRecord(m->e, m->s));
    CK(cudaEventSynchronize(m->e));  // sleeps, does not spin
    return 0;
}

extern "C" int32_t dss_prepare(void* p, int32_t t, int32_t cap, int32_t once, double* ms) {
    Stage* st = (Stage*) p;
    if (ms) *ms = 0.0;
    if (t < 1 || t > TM || cap < 1) return dsc_fail_(cudaErrorInvalidValue, "dss_prepare: window");
    const auto key = key_of(st, t, cap, once);
    if (st->graphs.count(key)) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st->s, cudaStreamCaptureModeThreadLocal));
    const int32_t rc = launch_all(st, t, std::get<1>(key), std::get<2>(key));
    const cudaError_t ce = cudaStreamEndCapture(st->s, &g);
    if (rc) {
        if (g) cudaGraphDestroy(g);
        return rc;
    }
    CK(ce);
    const cudaError_t ie = cudaGraphInstantiate(&ge, g, 0);
    cudaGraphDestroy(g);
    CK(ie);
    st->graphs[key] = ge;
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

extern "C" int32_t dss_launch(void* p, int32_t t, int32_t cap, int32_t once) {
    Stage* st = (Stage*) p;
    CKD(dss_prepare(p, t, cap, once, nullptr));
    CK(cudaGraphLaunch(st->graphs[key_of(st, t, cap, once)], st->s));
    const cudaError_t q = cudaStreamQuery(st->s);  // makes the driver submit the work now
    if (q != cudaSuccess && q != cudaErrorNotReady) return dsc_fail_(q, "dss_launch");
    return 0;
}

extern "C" int32_t dss_sync(void* p) {
    CK(cudaStreamSynchronize(((Stage*) p)->s));
    return 0;
}
extern "C" int32_t dss_n_graphs(void* p) { return (int32_t) ((Stage*) p)->graphs.size(); }

extern "C" int32_t dss_time(void* p, void* other, const int32_t* devices, int32_t t, int32_t cap, int32_t once, int32_t repeats, double* out_ms) {
    struct Card {
        Stage* st;
        cudaGraphExec_t g;
        cudaEvent_t a, b;
    } card[2];
    const int n = other ? 2 : 1;
    const auto on = [&](int i) { return devices ? cudaSetDevice(devices[i]) : cudaSuccess; };
    for (int i = 0; i < n; ++i) {
        Card& c = card[i];
        c.st = (Stage*) (i ? other : p);
        CK(on(i));
        CKD(dss_prepare(c.st, t, cap, once, nullptr));
        c.g = c.st->graphs[key_of(c.st, t, cap, once)];
        CK(cudaEventCreate(&c.a));
        CK(cudaEventCreate(&c.b));
    }
    for (int r = -3; r < repeats; ++r)  // the first three only warm up
        for (int i = 0; i < n; ++i) {
            CK(on(i));
            if (r == 0) CK(cudaEventRecord(card[i].a, card[i].st->s));
            CK(cudaGraphLaunch(card[i].g, card[i].st->s));
            if (r == repeats - 1) CK(cudaEventRecord(card[i].b, card[i].st->s));
            if (n > 1) cudaStreamQuery(card[i].st->s);  // submit it now: the other card waits for it
        }
    *out_ms = 0.0;
    for (int i = 0; i < n; ++i) {
        CK(on(i));
        CK(cudaEventSynchronize(card[i].b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, card[i].a, card[i].b));
        if (ms / repeats > *out_ms) *out_ms = ms / repeats;
        cudaEventDestroy(card[i].a);
        cudaEventDestroy(card[i].b);
    }
    return 0;
}
