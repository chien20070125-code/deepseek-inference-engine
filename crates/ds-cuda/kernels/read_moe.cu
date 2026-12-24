// Bulk reader, expert half: Y[row] += sum_k w[row][k] * E[picks[row][k]](X[row]) for one layer and a slice of
// S rows. Host code walks the experts that have rows and only enqueues: gather the rows, then either
//   few rows:  the fused decode GEMV (gemv.cu) on the quantised bytes, f32 throughout, many experts in each launch; or
//   otherwise: decode gate / up / down (dequant.cu) to fp16 (or f32) and multiply with cuBLAS; or, if the configuration says q8, rows in 8 bits and
//              products from the quantised bytes on the tensor cores (read_q8.cu), many experts in each launch,
// SwiGLU as ds-ref, scatter with the weights. Experts not in VRAM are brought into a landing area by a thread of its own (Copier) and computed
// in the order in which they come; the experts in VRAM fill the time in between. Behind the experts of a call come those that the next one will
// probably need, so that the bus also works while the GPU does what lies between two calls. Somebody else can compute experts that would be copied for
// a few rows only (DsrmHelp).
//
// The scatter-add goes into a 64-bit fixed-point accumulator (unit 2^-32), folded into Y once at the end: integer
// addition is exact, so the result does not depend on the order the experts are processed in.
//
#include "blas.h"
#include "dsc.h"
#include "kcopy.h"
#include "read.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include <immintrin.h>

int32_t dsc_fail_(cudaError_t e, const char* where);
void dsc_set_err_(const char* msg);
int32_t dsq8_pieces();
size_t dsq8_bytes(int groups, int k);
int32_t dsq8_run(const uint8_t* const (*w)[3], const int* off, const int* n, int np, int groups, const int fmt[3], int units, float lim, const float* x, const unsigned* rows, const float* weights,
                 uint8_t* xb, uint8_t* hb, long long* acc, float* out, cudaStream_t s);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define RC(call) do { int32_t r_ = (call); if (r_) return r_; } while (0)

struct DsrmExpert { const uint8_t *gate, *up, *down; };
struct DsrmCfg {
    int32_t fmt_gate, fmt_up, fmt_down, n_experts, s_max, slots, gemv_max_rows, full_f32;  // slots: experts in the landing area
    float swiglu_limit;
    int32_t part_max;      // most rows of one product (an expert with more is computed in parts)
    int32_t units;         // most hidden units of an expert (2304, or fewer when each of two cards computes a part of them)
    int32_t q8;            // rows in 8 bits instead of fp16 for experts of more than gemv_max_rows rows
    uint64_t slot_bytes;   // room per expert in the landing area
};
struct DsrmStats {
    uint64_t copied_bytes;
    int32_t experts, streamed, gemv_experts, gemm_experts, ahead, wasted, helped, replaced, left_out;
};
// The experts of the call after this one: where they lie, their formats and hidden units, and how often it will probably pick each.
struct DsrmNext {
    const DsrmExpert *host, *resident;
    const uint32_t* count;       // device, n_experts values
    int32_t fmt_gate, fmt_up, fmt_down, units, most;   // most: copy at most so many
};

// A shortcut that changes the answers. Of the experts that are not in VRAM, those that the fewest rows want are not copied: a pick of them gives way to the best
// expert behind the row's six that is at hand and has at least rho times its score, or it is left out if it has less than `skip` of the row's weight (as DslSub in
// layer.h does it for windows). That goes for up to `share` of all picks, and for experts of at most FEW_ROWS rows.
struct DsrmFew {
    const uint16_t* behind;   // device, s x BEHIND (read.h, DSRA_BEHIND_E)
    const float* scores;      // device, s x (NK + BEHIND) (DSRA_SCORES)
    float rho, skip, share;
};

// Computes some experts that would be copied. The functions run on the caller's thread and return 0, or something else for an error of their own.
struct DsrmHelp {
    void* ctx;
    int32_t room;             // rows that fit into x and y
    float *x, *y;             // page-locked, room x D each
    uint32_t* rows;           // page-locked: which rows of X they are
    const float* ones;        // page-locked, room ones
    // take[e] = 1: it takes expert e, one of those with copy[e] = 1 (2: asked for by the call before, 0: in VRAM or not wanted). count[e]: its rows.
    int32_t (*choose)(void* ctx, const int32_t* count, const uint8_t* copy, uint8_t* take);
    // x has n rows. Entry i: y[row[i]] += w[i] expert[i](x[row[i]]); those of an expert follow each other. Null: another card's call has it done.
    int32_t (*start)(void* ctx, int32_t n, const int32_t* expert, const int32_t* row, const float* w, int32_t entries);
    int32_t (*wait)(void* ctx);  // until y is there
};

namespace {
constexpr int32_t HELP_FAILED = -7001;   // read_moe.rs has the reason
constexpr int D = 5120, NK = 6;
// Most rows of one GEMV: the kernels exist for 1, 2, 4, 8, 16 rows. An expert with more rows is several of them.
constexpr int PAD_MAX = 16;
constexpr int UNITS = DSC_MAX_JOBS / 2;  // GEMVs of one launch (gate and up are jobs of the same one)
constexpr int BATCH_ROWS = 256;          // room for rows of a launch, at least
constexpr int BEHIND = DSRA_BEHIND, FEW_ROWS = 32;
constexpr uint16_t NOBODY = 0xffff;      // a pick that is left out

// The units of a launch: unit u has n[u] entries of the lists from off[u] on, for rows u t .. u t + n[u] - 1 of xe and ye.
struct UnitList { int off[UNITS], n[UNITS]; };

__global__ void k_gather_units(const float* __restrict__ x, const unsigned* __restrict__ rows, UnitList l, int t, float4* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / (D / 4), u = row / t, r = row - u * t;
    if (r < l.n[u]) out[i] = ((const float4*) (x + (size_t) rows[l.off[u] + r] * D))[i % (D / 4)];
}
__global__ void k_gather_f32(const float* __restrict__ x, const unsigned* __restrict__ rows, float4* __restrict__ out, int n) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int r = t / (D / 4), c = t % (D / 4);
    out[t] = ((const float4*) (x + (size_t) rows[r] * D))[c];
}
__global__ void k_gather_f16(const float* __restrict__ x, const unsigned* __restrict__ rows, uint2* __restrict__ out, int n) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int r = t / (D / 4), c = t % (D / 4);
    const float4 v = ((const float4*) (x + (size_t) rows[r] * D))[c];
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    out[t] = make_uint2(*(const unsigned*) &a, *(const unsigned*) &b);
}

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(__half* p, float v) { *p = __float2half_rn(v); }

// h = silu(min(g, lim)) * clamp(u, -lim, lim); row r of g / u starts at r * stride, row r of h at r * ff.
template <class T>
__global__ void k_swiglu_rm(const float* __restrict__ g, const float* __restrict__ u, int stride, T* __restrict__ h, int ff, int n, float lim) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int r = t / ff, i = t % ff;
    const float gv = fminf(g[(size_t) r * stride + i], lim);
    const float u0 = u[(size_t) r * stride + i];
    const float uv = u0 > lim ? lim : u0 < -lim ? -lim : u0;  // a NaN passes through, as ds-ref's clamp
    put(h + t, gv / (1.0f + expf(-gv)) * uv);
}

// acc[row] += w * y in fixed point. A value that does not fit (NaN, inf, |v| >= 2^28) makes the output element NaN. NK = 6 addends below 2^28 stay
// inside int64 (a larger limit lets the sum wrap around unnoticed).
__device__ __forceinline__ bool fixed(float p, long long& a) {
    if (!(fabsf(p) < 268435456.0f)) return false;
    a = __float2ll_rn(p * 4294967296.0f);
    return true;
}
__global__ void k_scatter(const float4* __restrict__ y, const unsigned* __restrict__ rows, const float* __restrict__ w, long long* __restrict__ acc, float* __restrict__ out, int n) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int r = t / (D / 4), c = t % (D / 4);
    const float4 v = y[t];
    const float p[4] = {w[r] * v.x, w[r] * v.y, w[r] * v.z, w[r] * v.w};
    const size_t at = (size_t) rows[r] * D + 4 * c;
    long long a;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (fixed(p[j], a)) atomicAdd((unsigned long long*) acc + at + j, (unsigned long long) a);
        else out[at + j] = __int_as_float(0x7fc00000);
}
// (Atomic, since the two streams of a call can add to the same rows, and so can the units of a launch.)
__global__ void k_scatter_units(const float4* __restrict__ y, const unsigned* __restrict__ rows, const float* __restrict__ w, UnitList l, int t, unsigned long long* __restrict__ acc,
                                float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / (D / 4), u = row / t, r = row - u * t;
    if (r >= l.n[u]) return;
    const float4 v = y[i];
    const int e = l.off[u] + r;
    const float p[4] = {w[e] * v.x, w[e] * v.y, w[e] * v.z, w[e] * v.w};
    const size_t at = (size_t) rows[e] * D + 4 * (i % (D / 4));
    long long a;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (fixed(p[j], a)) atomicAdd(acc + at + j, (unsigned long long) a);
        else out[at + j] = __int_as_float(0x7fc00000);
}

__global__ void k_fold(const long long* __restrict__ acc, float* __restrict__ y, size_t n) {
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    y[t] += (float) ((double) acc[t] * (1.0 / 4294967296.0));
}

inline unsigned blocks(size_t n) { return (unsigned) ((n + 255) / 256); }

// Brings experts from host memory into the landing area, on a thread and a stream of its own: first those that the present call waits for, then the
// likely ones of the next. Only a few copies are under way at a time: what turns out not to be needed can still be dropped, and copies queued far
// ahead with events between the two streams hold up the kernels (pauses of 1 to 12 ms on the worker's cards, 2026-12-23).
struct Copier {
    static constexpr int UNDER_WAY = 4, READS = 64;
    enum State { FREE, COMING, HERE, READ };  // READ: kernels that read it are launched
    struct Slot { State state = FREE; int expert = -1; bool next = false, drop = false, taken = false; };
    struct Want { int expert; DsrmExpert from; size_t by[3]; };

    int device = 0;
    uint8_t* land = nullptr;
    size_t slot_bytes = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t arrived[UNDER_WAY] = {}, read[READS] = {};
    std::mutex lock;  // of all that follows
    std::condition_variable wake;
    std::vector<Slot> slot;
    std::vector<int> free;
    std::deque<Want> urgent, later;
    std::deque<std::pair<int, int>> coming;                 // slot and event of the copies under way
    std::deque<std::pair<cudaEvent_t, std::vector<int>>> reads;  // slots that are free when the event has passed
    bool stop = false, starting = false;  // starting: a copy is being queued without the lock
    uint64_t copied_bytes = 0;
    std::atomic<uint32_t> news{0};   // arrivals so far
    std::atomic<int32_t> error{0};
    std::thread thread;

    int32_t start(int slots) {
        CK(cudaGetDevice(&device));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (cudaEvent_t& e : arrived) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (cudaEvent_t& e : read) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        slot.resize(slots);
        for (int i = slots; i-- > 0;) free.push_back(i);
        thread = std::thread([this] { run(); });
        return 0;
    }
    ~Copier() {
        if (thread.joinable()) {
            { std::lock_guard<std::mutex> g(lock); stop = true; }
            wake.notify_one();
            thread.join();
        }
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
        for (cudaEvent_t e : arrived) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : read) if (e) cudaEventDestroy(e);
    }
    void release(int i) {
        slot[i] = Slot();
        free.push_back(i);
    }
    // Nothing that was asked for is wanted any more.
    void forget() {
        std::lock_guard<std::mutex> g(lock);
        urgent.clear();
        later.clear();
        for (int i = 0; i < (int) slot.size(); ++i)
            if (slot[i].state == HERE) release(i);
            else if (slot[i].state == COMING) slot[i].drop = true;
    }
    // One copy when gate | up | down are one block, else three.
    cudaError_t copy(uint8_t* to, const Want& w, cudaEvent_t e) {
        const size_t g = w.by[0], u = w.by[1], d = w.by[2];
        cudaError_t r;
        if (w.from.up == w.from.gate + g && w.from.down == w.from.up + u) {
            r = cudaMemcpyAsync(to, w.from.gate, g + u + d, cudaMemcpyHostToDevice, stream);
        } else {
            r = cudaMemcpyAsync(to, w.from.gate, g, cudaMemcpyHostToDevice, stream);
            if (!r) r = cudaMemcpyAsync(to + g, w.from.up, u, cudaMemcpyHostToDevice, stream);
            if (!r) r = cudaMemcpyAsync(to + g + u, w.from.down, d, cudaMemcpyHostToDevice, stream);
        }
        return r ? r : cudaEventRecord(e, stream);
    }
    void run() {
        cudaError_t bad = cudaSetDevice(device);
        int n = 0;  // copies started
        std::unique_lock<std::mutex> g(lock);
        while (!stop && !bad) {
            bool moved = false;
            while (!coming.empty() && !bad) {
                const cudaError_t e = cudaEventQuery(arrived[coming.front().second]);
                if (e == cudaErrorNotReady) break;
                bad = e;
                const int i = coming.front().first;
                coming.pop_front();
                if (slot[i].drop) release(i);
                else slot[i].state = HERE;
                news.fetch_add(1, std::memory_order_release);
                moved = true;
            }
            while (!reads.empty() && !bad) {
                const cudaError_t e = cudaEventQuery(reads.front().first);
                if (e == cudaErrorNotReady) break;
                bad = e;
                for (int i : reads.front().second) release(i);
                reads.pop_front();
                moved = true;
            }
            while ((int) coming.size() < UNDER_WAY && !free.empty() && !(urgent.empty() && later.empty()) && !bad) {
                std::deque<Want>& from = urgent.empty() ? later : urgent;
                const Want w = from.front();
                const int i = free.back(), e = n++ % UNDER_WAY;
                slot[i].state = COMING;
                slot[i].expert = w.expert;
                slot[i].next = &from == &later;
                from.pop_front();
                free.pop_back();
                copied_bytes += w.by[0] + w.by[1] + w.by[2];
                starting = true;
                g.unlock();
                bad = copy(land + (size_t) i * slot_bytes, w, arrived[e]);
                g.lock();
                starting = false;
                coming.push_back({i, e});
                moved = true;
            }
            if (moved || bad) continue;
            if (coming.empty() && reads.empty()) {
                wake.wait(g);
            } else {
                g.unlock();
                rest();
                g.lock();
            }
        }
        if (bad) error = (int32_t) bad;
    }
    static void rest() { for (int i = 0; i < 32; ++i) _mm_pause(); }
};

// What the experts of one of the two streams of a call are computed with. The GPU waits 5 to 20 us from one launch to the next in a stream, an expert
// takes seven launches, and most of them are short: the other stream fills these times.
struct Way {
    cudaStream_t s = nullptr;
    void* wall = nullptr;                 // decoded weights: [gate; up] 2 ff x 5120, then down 5120 x ff
    void* xe = nullptr;                   // gathered rows, M x 5120
    float* cgu = nullptr;                 // gate and up products, f32
    void* h = nullptr;                    // M x ff
    float* ye = nullptr;                  // M x 5120
};
constexpr int WAYS = 2;

struct Moe {
    DsrmCfg c;
    int ff;  // hidden units of the experts
    size_t gu_bytes[2], down_bytes, expert_bytes;
    // device
    uint8_t* land = nullptr;  // `slots` experts, each gate | up | down
    Way way[WAYS];                        // the first one computes on the caller's stream
    cudaStream_t second = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;  // of what the second stream does for a call
    long long* acc = nullptr;             // s_max x 5120
    unsigned* rows = nullptr;             // row of X of every entry (row, expert), expert after expert
    float* rw = nullptr;                  // its weight
    // page-locked staging for the picks
    uint16_t* h_picks = nullptr;
    float *h_w = nullptr, *h_rw = nullptr;
    unsigned* h_rows = nullptr;
    uint32_t* h_count = nullptr;
    uint16_t* h_behind = nullptr;    // for DsrmFew, when it is first used
    float* h_scores = nullptr;
    std::vector<char> guessed;       // the experts that the last call asked for ahead, whether they have come or not
    cudaEvent_t finished = nullptr;  // end of the last call
    uint64_t launched = 0;           // groups of experts so far: group i has the event copier.read[i % READS]
    Copier copier;
    bool given = false;  // the device buffers lie in the caller's memory
    ~Moe() {
        cudaDeviceSynchronize();
        for (void* p : {(void*) land, (void*) acc, (void*) rows, (void*) rw})
            if (p && !given) cudaFree(p);
        for (Way& w : way)
            for (void* p : {w.wall, w.xe, (void*) w.cgu, w.h, (void*) w.ye})
                if (p && !given) cudaFree(p);
        if (second) cudaStreamDestroy(second);
        for (cudaEvent_t e : {begin, end}) if (e) cudaEventDestroy(e);
        for (void* p : {(void*) h_picks, (void*) h_w, (void*) h_rw, (void*) h_rows, (void*) h_count, (void*) h_behind, (void*) h_scores})
            if (p) cudaFreeHost(p);
        if (finished) cudaEventDestroy(finished);
    }
};

// Bytes of the three matrices of an expert.
int32_t matrix_bytes(const int32_t fm[3], int32_t units, size_t by[3]) {
    if (units < 256 || units % 256) { dsc_set_err_("dsrm: hidden units"); return (int32_t) cudaErrorInvalidValue; }
    for (int i = 0; i < 3; ++i) {
        if (fm[i] != DSC_IQ1_M && fm[i] != DSC_IQ2_XXS && fm[i] != DSC_IQ2_XS) { dsc_set_err_("dsrm: expert formats are IQ1_M, IQ2_XXS, IQ2_XS"); return (int32_t) cudaErrorInvalidValue; }
        int32_t bv, bb;
        RC(dsc_dequant_info(fm[i], &bv, &bb));
        by[i] = (size_t) (i < 2 ? units : D) * ((i < 2 ? D : units) / bv) * bb;  // a multiple of 256
    }
    return 0;
}

// A part of an expert's rows: `n` entries from `off` on in the lists of rows. GEMVs of one launch have the same class `t` >= n.
struct Unit { int e, off, n; };
// One launch of every step. gemm: a single expert, decoded unless it is a further part of the one before. q8: units of at most 8 t rows for read_q8.cu.
struct Batch { std::vector<Unit> units; int t; bool gemm, decode, q8 = false; };
constexpr int Q8_ROWS = 64;   // of a unit, at most

// at: where every expert lies in device memory.
int32_t run_gemv(Moe& m, const Way& v, const Batch& b, const DsrmExpert* at, const float* x, float* y) {
    const DsrmCfg& c = m.c;
    cudaStream_t s = v.s;
    const int ff = m.ff, U = (int) b.units.size(), t = b.t, ng = U * t * (D / 4);
    float *xe = (float*) v.xe, *up = v.cgu + (size_t) U * t * ff, *h = (float*) v.h;
    UnitList l = {};
    for (int i = 0; i < U; ++i) { l.off[i] = b.units[i].off; l.n[i] = b.units[i].n; }
    k_gather_units<<<blocks(ng), 256, 0, s>>>(x, m.rows, l, t, (float4*) xe, ng);
    DscGemvJob gu[2 * UNITS], down[UNITS];
    for (int i = 0; i < U; ++i) {
        const size_t r = (size_t) i * t;
        const DsrmExpert& w = at[b.units[i].e];
        gu[i] = {w.gate, xe + r * D, v.cgu + r * ff};
        gu[U + i] = {w.up, xe + r * D, up + r * ff};
        down[i] = {w.down, h + r * ff, v.ye + r * D};
    }
    if (c.fmt_gate == c.fmt_up) {
        RC(dsc_gemv(c.fmt_gate, -1, gu, 2 * U, ff, D, t, s));
    } else {
        RC(dsc_gemv(c.fmt_gate, -1, gu, U, ff, D, t, s));
        RC(dsc_gemv(c.fmt_up, -1, gu + U, U, ff, D, t, s));
    }
    k_swiglu_rm<float><<<blocks((size_t) U * t * ff), 256, 0, s>>>(v.cgu, up, ff, h, ff, U * t * ff, c.swiglu_limit);
    RC(dsc_gemv(c.fmt_down, -1, down, U, D, ff, t, s));
    k_scatter_units<<<blocks(ng), 256, 0, s>>>((const float4*) v.ye, m.rows, m.rw, l, t, (unsigned long long*) m.acc, y, ng);
    CK(cudaGetLastError());
    return 0;
}

int32_t run_gemm(Moe& m, const Way& v, const Batch& b, const DsrmExpert* at, const float* x, float* y) {
    const DsrmCfg& c = m.c;
    cudaStream_t s = v.s;
    const int way = (int) (&v - m.way);
    const DsrmExpert e = at[b.units[0].e];
    const int off = b.units[0].off, n = b.units[0].n;
    const int ff = m.ff, ng = n * (D / 4);
    const size_t es = c.full_f32 ? 4 : 2, g = m.gu_bytes[0], u = m.gu_bytes[1], d = m.down_bytes;
    uint8_t *w = (uint8_t*) v.wall, *down = w + 2 * (size_t) ff * D * es;
    if (c.full_f32) k_gather_f32<<<blocks(ng), 256, 0, s>>>(x, m.rows + off, (float4*) v.xe, ng);
    else k_gather_f16<<<blocks(ng), 256, 0, s>>>(x, m.rows + off, (uint2*) v.xe, ng);
    if (b.decode) {
        const auto decode = [&](int fmt, const uint8_t* from, size_t bytes, uint8_t* to) {
            return dsc_dequant(fmt, from, bytes, c.full_f32 ? (float*) to : nullptr, c.full_f32 ? nullptr : (uint16_t*) to, s);
        };
        // matrices that lie one behind the other in the same format are decoded by one launch
        const bool gu = c.fmt_gate == c.fmt_up && e.up == e.gate + g, all = gu && c.fmt_up == c.fmt_down && e.down == e.up + u;
        RC(decode(c.fmt_gate, e.gate, all ? g + u + d : gu ? g + u : g, w));
        if (!gu) RC(decode(c.fmt_up, e.up, u, w + (size_t) ff * D * es));
        if (!all) RC(decode(c.fmt_down, e.down, d, down));
    }
    RC(dsc_gemm({2 * ff, D, n, w, v.xe, D, v.cgu, 2 * ff, 1, 0, 0, 0, c.full_f32 != 0, true, 1.f, way}, s));
    if (c.full_f32) k_swiglu_rm<float><<<blocks((size_t) n * ff), 256, 0, s>>>(v.cgu, v.cgu + ff, 2 * ff, (float*) v.h, ff, n * ff, c.swiglu_limit);
    else k_swiglu_rm<__half><<<blocks((size_t) n * ff), 256, 0, s>>>(v.cgu, v.cgu + ff, 2 * ff, (__half*) v.h, ff, n * ff, c.swiglu_limit);
    RC(dsc_gemm({D, ff, n, down, v.h, ff, v.ye, D, 1, 0, 0, 0, c.full_f32 != 0, true, 1.f, way}, s));
    k_scatter<<<blocks(ng), 256, 0, s>>>((const float4*) v.ye, m.rows + off, m.rw + off, m.acc, y, ng);
    CK(cudaGetLastError());
    return 0;
}

int part_rows(const DsrmCfg& c) { return std::max(c.part_max, BATCH_ROWS); }

int32_t run_q8(Moe& m, const Way& v, const Batch& b, const DsrmExpert* at, const float* x, float* y) {
    const DsrmCfg& c = m.c;
    const int np = (int) b.units.size();
    std::vector<const uint8_t*> w(3 * np);
    std::vector<int> off(np), n(np);
    for (int i = 0; i < np; ++i) {
        const DsrmExpert& e = at[b.units[i].e];
        w[3 * i] = e.gate; w[3 * i + 1] = e.up; w[3 * i + 2] = e.down;
        off[i] = b.units[i].off; n[i] = b.units[i].n;
    }
    const int fmt[3] = {c.fmt_gate, c.fmt_up, c.fmt_down};
    return dsq8_run((const uint8_t* const (*)[3]) w.data(), off.data(), n.data(), np, b.t, fmt, m.ff, c.swiglu_limit, x, m.rows, m.rw, (uint8_t*) v.xe, (uint8_t*) v.h, m.acc, y, v.s);
}
// Most units of a launch: the rows as bytes have the room of the float ones.
int q8_units(const Moe& m, int t) {
    const size_t p = part_rows(m.c);
    return (int) std::min<size_t>({(size_t) dsq8_pieces(), p * D * 4 / dsq8_bytes(t, D), p * m.c.units * 4 / dsq8_bytes(t, m.ff)});
}
int row_class(int n) {
    int t = 1;
    while (t < n) t *= 2;
    return t;
}

// Bytes of the device buffers in the order of Moe's fields, multiples of 256.
constexpr int NDEV = 4 + 5 * WAYS;
void dev_sizes(const DsrmCfg& c, size_t out[NDEV]) {
    const size_t s = c.s_max, es = c.full_f32 ? 4 : 2, p = part_rows(c);  // xe and h also hold f32 rows of the GEMV path
    const size_t ff = c.units;
    const size_t n[4] = {(size_t) c.slots * c.slot_bytes, s * D * 8, s * NK * 4, s * NK * 4}, of_way[5] = {3 * ff * D * es, p * D * 4, p * 2 * ff * 4, p * ff * 4, p * D * 4};
    for (int i = 0; i < NDEV; ++i) out[i] = ((i < 4 ? n[i] : of_way[(i - 4) % 5]) + 255) / 256 * 256;
}
bool bad_cfg(const DsrmCfg& c) {
    return c.n_experts < 1 || c.n_experts > 65535 || c.s_max < 1 || c.s_max > 65536 || c.slots < 1 || c.part_max < PAD_MAX || c.slot_bytes % 256 ||
           c.units < 256 || c.units % 256;
}
}  // namespace

extern "C" int32_t dsrm_destroy(void* p) {
    delete (Moe*) p;
    return 0;
}

// The formats of the experts of the next calls (ggml type ids) and their hidden units.
extern "C" int32_t dsrm_format(void* p, int32_t gate, int32_t up, int32_t down, int32_t units) {
    Moe& m = *(Moe*) p;
    const int32_t fm[3] = {gate, up, down};
    size_t by[3];
    if (units > m.c.units) { dsc_set_err_("dsrm: hidden units"); return (int32_t) cudaErrorInvalidValue; }
    RC(matrix_bytes(fm, units, by));
    if (by[0] + by[1] + by[2] > m.c.slot_bytes) { dsc_set_err_("dsrm: experts of this format do not fit the landing area"); return (int32_t) cudaErrorInvalidValue; }
    m.c.fmt_gate = gate;
    m.c.fmt_up = up;
    m.c.fmt_down = down;
    m.ff = units;
    m.gu_bytes[0] = by[0];
    m.gu_bytes[1] = by[1];
    m.down_bytes = by[2];
    m.expert_bytes = by[0] + by[1] + by[2];
    return 0;
}

static int32_t create_in(Moe& m, uint8_t* mem, uint64_t mem_bytes) {
    const DsrmCfg& c = m.c;
    RC(dsrm_format(&m, c.fmt_gate, c.fmt_up, c.fmt_down, c.units));
    RC(dsc_blas_start());
    size_t size[NDEV], at = 0;
    dev_sizes(c, size);
    void** buf[NDEV] = {(void**) &m.land, (void**) &m.acc, (void**) &m.rows, (void**) &m.rw};
    for (int i = 0; i < WAYS; ++i) {
        Way& w = m.way[i];
        void** const of[5] = {&w.wall, &w.xe, (void**) &w.cgu, &w.h, (void**) &w.ye};
        std::copy(of, of + 5, buf + 4 + 5 * i);
    }
    m.given = mem != nullptr;
    for (int i = 0; i < NDEV; ++i) {
        if (!mem) {
            CK(cudaMalloc(buf[i], size[i]));
            continue;
        }
        if (at + size[i] > mem_bytes) { dsc_set_err_("dsrm: the given memory is too small"); return (int32_t) cudaErrorInvalidValue; }
        *buf[i] = mem + at;
        at += size[i];
    }
    const size_t s = c.s_max;
    CK(cudaHostAlloc((void**) &m.h_picks, s * NK * 2, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &m.h_w, s * NK * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &m.h_rw, s * NK * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &m.h_rows, s * NK * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &m.h_count, (size_t) c.n_experts * 4, cudaHostAllocDefault));
    for (cudaEvent_t* e : {&m.finished, &m.begin, &m.end}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&m.second, cudaStreamNonBlocking));
    m.way[1].s = m.second;
    m.guessed.assign(c.n_experts, 0);
    m.copier.land = m.land;
    m.copier.slot_bytes = c.slot_bytes;
    return m.copier.start(c.slots);
}

// Bytes of device memory an object with this configuration needs.
extern "C" uint64_t dsrm_need(const DsrmCfg* cfg) {
    size_t n[NDEV], sum = 0;
    dev_sizes(*cfg, n);
    for (size_t v : n) sum += v;
    return sum;
}

// mem != null: the device buffers live in these mem_bytes (dsrm_need of them), which the caller keeps.
extern "C" int32_t dsrm_create(const DsrmCfg* cfg, void* mem, uint64_t mem_bytes, void** out) {
    *out = nullptr;
    if (bad_cfg(*cfg)) { dsc_set_err_("dsrm: bad configuration"); return (int32_t) cudaErrorInvalidValue; }
    Moe* m = new Moe;
    m->c = *cfg;
    const int32_t r = create_in(*m, (uint8_t*) mem, mem_bytes);
    if (r) { delete m; return r; }
    *out = m;
    return 0;
}

// Wait until no host memory is being read. What was to be copied for the next call and has not been started is left out: that call asks for it.
extern "C" int32_t dsrm_pause(void* handle) {
    Copier& k = ((Moe*) handle)->copier;
    std::unique_lock<std::mutex> g(k.lock);
    k.later.clear();
    while ((k.starting || !k.coming.empty()) && !k.error) {
        g.unlock();
        Copier::rest();
        g.lock();
    }
    return k.error ? dsc_fail_((cudaError_t) k.error.load(), "dsrm: copying an expert") : 0;
}

// Which experts of those that are `away` are not worth a copy: see DsrmFew. count[e]: the rows that want expert e.
template <class Count, class Away>
static std::vector<char> few_rows(int n, const Count& count, const Away& away, float share) {
    std::vector<int> v;
    std::vector<char> few(n, 0);
    int64_t all = 0;
    for (int e = 0; e < n; ++e) {
        all += count[e];
        if (count[e] && count[e] <= FEW_ROWS && away(e)) v.push_back(e);
    }
    std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return count[a] < count[b]; });
    int64_t left = (int64_t) (share * all);
    for (int e : v) {
        if ((left -= count[e]) < 0) break;
        few[e] = 1;
    }
    return few;
}

// Changes the picks and weights in host memory as DsrmFew says. The same on two cards that share the layer: it hangs on the rows, on what is in VRAM and on what was
// asked for ahead.
static void do_without(Moe& m, int s, const std::vector<int>& count, const DsrmExpert* host, const DsrmExpert* resident, const DsrmFew& f, DsrmStats* st) {
    // (one that is only in the files was asked for in vain, and nobody has read it if no row picked it)
    const auto at_hand = [&](int e) { return resident[e].gate || (m.guessed[e] && host[e].gate); };
    const std::vector<char> few = few_rows(m.c.n_experts, count, [&](int e) { return !at_hand(e); }, f.share);
    for (int r = 0; r < s; ++r) {
        uint16_t* const p = m.h_picks + (size_t) r * NK;
        float* const w = m.h_w + (size_t) r * NK;
        bool any = false;
        for (int k = 0; k < NK; ++k) any |= few[p[k]] != 0;
        if (!any) continue;
        const float* const score = m.h_scores + (size_t) r * (NK + BEHIND);
        const uint16_t* const behind = m.h_behind + (size_t) r * BEHIND;
        float v[NK], all = 0.f, sum = 0.f;
        for (int k = 0; k < NK; ++k) { v[k] = score[k]; all += w[k]; }
        for (int k = NK, j = 0; k-- > 0;) {  // the weakest pick first
            if (!few[p[k]]) continue;
            // one that other rows want anyway will do as well
            while (j < BEHIND && !at_hand(behind[j]) && (!count[behind[j]] || few[behind[j]])) ++j;
            if (j == BEHIND || !(score[NK + j] >= f.rho * v[k])) break;
            p[k] = behind[j];
            v[k] = score[NK + j++];
            ++st->replaced;
        }
        for (int k = 0; k < NK; ++k) sum += v[k];
        for (int k = 0; k < NK; ++k) {
            w[k] = v[k] / (sum + 1e-20f) * all;
            if (few[p[k]] && w[k] < f.skip * all) { p[k] = NOBODY; ++st->left_out; }
        }
    }
}

// x, picks, weights, y: device. host / resident: n_experts entries (resident.gate = null: not in VRAM).
// order: n_experts expert ids giving the processing order, or null (ascending). copy_only: only the host -> VRAM copies.
// rows: receives how many rows picked each of the n_experts experts. next: what the call after this one is about, or null. few, help: or null.
extern "C" int32_t dsrm_run(void* handle, const float* x, const uint16_t* picks, const float* weights, float* y, int32_t s,
                            const DsrmExpert* host, const DsrmExpert* resident, const uint16_t* order, int32_t copy_only, const DsrmNext* next,
                            const DsrmFew* few, const DsrmHelp* help, void* stream, DsrmStats* st, int32_t* rows) {
    Moe& m = *(Moe*) handle;
    const DsrmCfg& c = m.c;
    cudaStream_t cs = (cudaStream_t) stream;
    memset(st, 0, sizeof *st);
    if (s < 1 || s > c.s_max) { dsc_set_err_("dsrm: s out of range"); return (int32_t) cudaErrorInvalidValue; }
    // The picks decide what is streamed and the size of every product: bring them to the host (waits for `stream`).
    RC(dsc_kcopy(m.h_picks, picks, (size_t) s * NK * 2, cs));
    RC(dsc_kcopy(m.h_w, weights, (size_t) s * NK * 4, cs));
    if (next && next->count) RC(dsc_kcopy(m.h_count, next->count, (size_t) c.n_experts * 4, cs));
    if (few) {
        if (!m.h_behind) CK(cudaHostAlloc((void**) &m.h_behind, (size_t) c.s_max * BEHIND * 2, cudaHostAllocDefault));
        if (!m.h_scores) CK(cudaHostAlloc((void**) &m.h_scores, (size_t) c.s_max * (NK + BEHIND) * 4, cudaHostAllocDefault));
        RC(dsc_kcopy(m.h_behind, few->behind, (size_t) s * BEHIND * 2, cs));
        RC(dsc_kcopy(m.h_scores, few->scores, (size_t) s * (NK + BEHIND) * 4, cs));
    }
    CK(cudaStreamSynchronize(cs));
    CK(cudaEventSynchronize(m.finished));  // the buffers are reused: the last call may have been queued on another stream

    std::vector<int> count(c.n_experts, 0);
    for (int r = 0; r < s; ++r) {
        const uint16_t* p = m.h_picks + (size_t) r * NK;
        for (int k = 0; k < NK; ++k) {
            bool bad = p[k] >= c.n_experts;
            for (int j = 0; j < k; ++j) bad |= p[j] == p[k];
            if (bad) { dsc_set_err_("dsrm: a row has an expert out of range or twice"); return (int32_t) cudaErrorInvalidValue; }
            ++count[p[k]];
        }
    }
    std::copy(count.begin(), count.end(), rows);
    if (few) {
        do_without(m, s, count, host, resident, *few, st);
        std::fill(count.begin(), count.end(), 0);
        for (int k = 0; k < s * NK; ++k) if (m.h_picks[k] != NOBODY) ++count[m.h_picks[k]];
    }
    if (order) {  // a repeated id can keep the totals right and still skip an expert
        std::vector<bool> seen(c.n_experts, false);
        for (int i = 0; i < c.n_experts; ++i) {
            if (order[i] >= c.n_experts || seen[order[i]]) { dsc_set_err_("dsrm: order is not a permutation of the experts"); return (int32_t) cudaErrorInvalidValue; }
            seen[order[i]] = true;
        }
    }
    // Every expert's entries (row of X, place among its six), expert after expert.
    std::vector<int> first(c.n_experts + 1, 0);
    for (int e = 0; e < c.n_experts; ++e) first[e + 1] = first[e] + count[e];
    {
        std::vector<int> fill = first;
        for (int k = 0; k < s * NK; ++k) {
            if (m.h_picks[k] == NOBODY) continue;
            const int i = fill[m.h_picks[k]]++;
            m.h_rows[i] = k / NK;
            m.h_rw[i] = m.h_w[k];
        }
    }
    std::vector<int> streamed, here;
    for (int i = 0; i < c.n_experts; ++i) {
        const int e = order ? order[i] : i;
        if (!count[e]) continue;
        ++st->experts;
        if (!resident[e].gate) {
            if (!host[e].gate || !host[e].up || !host[e].down) { dsc_set_err_("dsrm: an expert is neither in VRAM nor in host memory"); return (int32_t) cudaErrorInvalidValue; }
            streamed.push_back(e);
        } else if (!resident[e].up || !resident[e].down) {
            dsc_set_err_("dsrm: a resident expert needs gate, up and down");
            return (int32_t) cudaErrorInvalidValue;
        } else here.push_back(e);
    }
    // experts with as many rows together, so that a launch can take many of them
    const auto more = [&](int a, int b) { return count[a] > count[b]; };
    std::stable_sort(streamed.begin(), streamed.end(), more);
    std::stable_sort(here.begin(), here.end(), more);
    // Which of them somebody else computes hangs on the rows and on what is in VRAM, but not on how far the copies are or on what host memory holds, so that
    // the same call has the same bits: so none that the call before has guessed.
    std::vector<int> helped;
    const auto no_help = [&] {  // the next call may be about anything
        m.copier.forget();
        std::fill(m.guessed.begin(), m.guessed.end(), 0);
        return HELP_FAILED;
    };
    if (help && !copy_only && !streamed.empty()) {
        std::vector<uint8_t> copy(c.n_experts, 0), take(c.n_experts, 0);
        for (int e : streamed) copy[e] = m.guessed[e] ? 2 : 1;
        if (help->choose(help->ctx, count.data(), copy.data(), take.data())) return no_help();
        for (int e = 0; e < c.n_experts; ++e) if (take[e] && copy[e] == 1) helped.push_back(e); else take[e] = 0;
        streamed.erase(std::remove_if(streamed.begin(), streamed.end(), [&](int e) { return take[e] != 0; }), streamed.end());
    }
    st->streamed = (int) streamed.size();
    st->helped = (int) helped.size();

    const size_t by[3] = {m.gu_bytes[0], m.gu_bytes[1], m.down_bytes};
    size_t next_by[3] = {};
    std::vector<int> likely;
    if (next && next->count && !copy_only) {
        const int32_t fm[3] = {next->fmt_gate, next->fmt_up, next->fmt_down};
        RC(matrix_bytes(fm, next->units, next_by));
        if (next_by[0] + next_by[1] + next_by[2] > c.slot_bytes) { dsc_set_err_("dsrm: experts of the next call do not fit the landing area"); return (int32_t) cudaErrorInvalidValue; }
        const auto away = [&](int e) { return !next->resident[e].gate; };
        const std::vector<char> not_worth = few_rows(c.n_experts, m.h_count, away, few ? few->share : 0.f);
        for (int e = 0; e < c.n_experts; ++e)
            if (m.h_count[e] && away(e) && !not_worth[e]) likely.push_back(e);
        std::stable_sort(likely.begin(), likely.end(), [&](int a, int b) { return m.h_count[a] > m.h_count[b]; });
        likely.resize(std::min<size_t>(likely.size(), std::max(0, next->most)));
    }
    std::fill(m.guessed.begin(), m.guessed.end(), 0);
    for (int e : likely) m.guessed[e] = 1;
    // those that host memory does not hold now cannot be copied ahead
    likely.erase(std::remove_if(likely.begin(), likely.end(), [&](int e) { return !next->host[e].gate || !next->host[e].up || !next->host[e].down; }), likely.end());

    // The copier gets to know what is needed. Experts that it brought or has in its list for this call stay; the others go.
    Copier& k = m.copier;
    std::vector<int> slot_of(c.n_experts, -1), ready;
    {
        std::vector<char> asked(c.n_experts, 0);
        std::lock_guard<std::mutex> g(k.lock);
        for (int i = 0; i < c.slots; ++i) {
            Copier::Slot& l = k.slot[i];
            if (!l.next) continue;
            l.next = false;
            if (count[l.expert] && !resident[l.expert].gate) { asked[l.expert] = 1; ++st->ahead; }
            else {
                ++st->wasted;
                if (l.state == Copier::HERE) k.release(i);
                else l.drop = true;
            }
        }
        for (const Copier::Want& w : k.later)
            if (count[w.expert] && !resident[w.expert].gate) { asked[w.expert] = 1; k.urgent.push_back(w); }
        k.later.clear();
        for (int e : streamed)
            if (!asked[e]) k.urgent.push_back({e, host[e], {by[0], by[1], by[2]}});
        for (int e : likely) k.later.push_back({e, next->host[e], {next_by[0], next_by[1], next_by[2]}});
        k.copied_bytes = 0;
    }
    k.wake.notify_one();
    int help_n = 0;  // rows with the helper
    if (!helped.empty() && help->start) {
        std::vector<int> place(s, -1);
        std::vector<int32_t> expert, row;
        std::vector<float> w;
        for (int e : helped)
            for (int i = first[e]; i < first[e + 1]; ++i) {
                int& p = place[m.h_rows[i]];
                if (p < 0) {
                    if (help_n == help->room) { dsc_set_err_("dsrm: too many rows for the helper"); no_help(); return (int32_t) cudaErrorInvalidValue; }
                    help->rows[p = help_n++] = m.h_rows[i];
                }
                expert.push_back(e); row.push_back(p); w.push_back(m.h_rw[i]);
            }
        k_gather_f32<<<blocks((size_t) help_n * (D / 4)), 256, 0, cs>>>(x, help->rows, (float4*) help->x, help_n * (D / 4));
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(cs));
        if (help->start(help->ctx, help_n, expert.data(), row.data(), w.data(), (int32_t) w.size())) return no_help();
    }
    // experts that have come since the last look
    uint32_t seen = k.news.load() - 1;
    const auto look = [&] {
        const uint32_t now = k.news.load(std::memory_order_acquire);
        if (now == seen) return;
        seen = now;
        std::lock_guard<std::mutex> g(k.lock);
        for (int i = 0; i < c.slots; ++i) {
            Copier::Slot& l = k.slot[i];
            if (l.state != Copier::HERE || l.next || l.taken) continue;
            l.taken = true;
            slot_of[l.expert] = i;
            ready.push_back(l.expert);
        }
    };
    // the slots of these experts are free when `e` has passed (null: now)
    const auto leave = [&](const std::vector<int>& who, cudaEvent_t e) {
        std::vector<int> v;
        for (int x : who) if (slot_of[x] >= 0) v.push_back(slot_of[x]);
        if (v.empty() && !e) return;
        { std::lock_guard<std::mutex> g(k.lock);
          for (int i : v) if (e) k.slot[i].state = Copier::READ; else k.release(i);
          if (e) k.reads.push_back({e, v}); }
        k.wake.notify_one();
    };
    const auto broken = [&]() -> int32_t { return dsc_fail_((cudaError_t) k.error.load(), "dsrm: copying an expert"); };
    size_t left = streamed.size();
    if (copy_only) {
        while (left) {
            if (k.error) return broken();
            look();
            left -= ready.size();
            leave(ready, nullptr);
            ready.clear();
            Copier::rest();
        }
        st->copied_bytes = (uint64_t) streamed.size() * m.expert_bytes;
        return 0;
    }

    // The launches for some experts, those with as many rows together.
    const auto batches = [&](const std::vector<int>& who) {
        struct Piece { int e, from, n, t; };
        std::vector<Batch> v;
        std::vector<Piece> small, bytes;
        const bool q8 = c.q8 && !c.full_f32 && c.fmt_gate == c.fmt_up;
        for (int e : who) {
            if (q8 && count[e] > c.gemv_max_rows) {
                ++st->gemm_experts;
                for (int a = 0; a < count[e]; a += Q8_ROWS) {
                    const int n = std::min(count[e] - a, Q8_ROWS);
                    bytes.push_back({e, first[e] + a, n, row_class((n + 7) / 8)});
                }
                continue;
            }
            const bool gemv = count[e] <= c.gemv_max_rows;
            const int most = gemv ? PAD_MAX : c.part_max;
            ++(gemv ? st->gemv_experts : st->gemm_experts);
            for (int a = 0; a < count[e]; a += most) {
                const int n = std::min(count[e] - a, most);
                if (gemv) small.push_back({e, first[e] + a, n, row_class(n)});
                else v.push_back({{{e, first[e] + a, n}}, n, true, a == 0});
            }
        }
        std::stable_sort(bytes.begin(), bytes.end(), [](const Piece& a, const Piece& b) { return a.t > b.t; });
        for (const Piece& p : bytes) {
            if (v.empty() || v.back().t != p.t || (int) v.back().units.size() == q8_units(m, p.t)) v.push_back({{}, p.t, false, false, true});
            v.back().units.push_back({p.e, p.from, p.n});
        }
        std::stable_sort(small.begin(), small.end(), [](const Piece& a, const Piece& b) { return a.t > b.t; });
        for (const Piece& p : small) {
            if (v.empty() || v.back().gemm || v.back().q8 || v.back().t != p.t || (int) v.back().units.size() == std::min(UNITS, part_rows(c) / p.t)) v.push_back({{}, p.t, false, false});
            v.back().units.push_back({p.e, p.from, p.n});
        }
        return v;
    };
    const std::vector<Batch> of_here = batches(here);
    std::vector<DsrmExpert> at(resident, resident + c.n_experts);  // where an expert is when its turn comes

    RC(dsc_kcopy(m.rows, m.h_rows, (size_t) s * NK * 4, cs));
    RC(dsc_kcopy(m.rw, m.h_rw, (size_t) s * NK * 4, cs));
    RC(dsc_kzero(m.acc, (size_t) s * D * 8, cs));
    m.way[0].s = cs;
    CK(cudaEventRecord(m.begin, cs));
    CK(cudaStreamWaitEvent(m.second, m.begin, 0));
    std::deque<cudaEvent_t> flying;  // groups on the GPU
    int turn = 0;
    const auto launch = [&](const std::vector<Batch>& v, const std::vector<int>& who) -> int32_t {
        for (int e : who) {
            const uint8_t* p = m.land + (size_t) slot_of[e] * c.slot_bytes;
            at[e] = {p, p + by[0], p + by[0] + by[1]};
        }
        bool used[WAYS] = {};
        for (const Batch& b : v) {
            if (!b.gemm || b.decode) turn = (turn + 1) % WAYS;  // a further part of an expert needs what the first one has decoded
            used[turn] = true;
            const Way& w = m.way[turn];
            RC(b.q8 ? run_q8(m, w, b, at.data(), x, y) : b.gemm ? run_gemm(m, w, b, at.data(), x, y) : run_gemv(m, w, b, at.data(), x, y));
        }
        for (int i = WAYS; i-- > 0;) {
            if (!used[i]) continue;
            used[i] = false;
            const cudaEvent_t e = k.read[m.launched++ % Copier::READS];
            CK(cudaEventRecord(e, m.way[i].s));
            flying.push_back(e);
            // the slots are free when all streams that have used them have passed: these events are looked at in their order
            leave(std::none_of(used, used + WAYS, [](bool u) { return u; }) ? who : std::vector<int>{}, e);
        }
        return 0;
    };
    // Two or three groups are always queued, so that the GPU does not wait for this thread; experts that have come go first, in groups of 8 if possible.
    constexpr size_t MANY = 8, DEEP = 4 * WAYS;
    size_t h = 0;
    while (left || h < of_here.size()) {
        if (k.error) return broken();
        look();
        while (!flying.empty()) {
            const cudaError_t e = cudaEventQuery(flying.front());
            if (e == cudaErrorNotReady) break;
            CK(e);
            flying.pop_front();
        }
        const bool all = ready.size() == left, more_here = h < of_here.size();
        if (flying.size() < DEEP && !ready.empty() && (ready.size() >= MANY || all || (!more_here && flying.size() < 2))) {
            // those with as many rows together, and not too many: their slots are free only when the whole group is done
            std::stable_sort(ready.begin(), ready.end(), more);
            const std::vector<int> who(ready.begin(), ready.begin() + std::min(ready.size(), 2 * MANY));
            ready.erase(ready.begin(), ready.begin() + who.size());
            RC(launch(batches(who), who));
            left -= who.size();
        } else if (flying.size() < DEEP && more_here) {
            RC(launch({of_here[h]}, {}));
            ++h;
        } else Copier::rest();
    }
    { std::lock_guard<std::mutex> g(k.lock); st->copied_bytes = k.copied_bytes; }
    CK(cudaEventRecord(m.end, m.second));
    CK(cudaStreamWaitEvent(cs, m.end, 0));
    if (help_n) {
        if (help->wait(help->ctx)) return no_help();
        k_scatter<<<blocks((size_t) help_n * (D / 4)), 256, 0, cs>>>((const float4*) help->y, help->rows, help->ones, m.acc, y, help_n * (D / 4));
    }
    k_fold<<<blocks((size_t) s * D), 256, 0, cs>>>(m.acc, y, (size_t) s * D);
    CK(cudaGetLastError());
    CK(cudaEventRecord(m.finished, cs));
    return 0;
}
