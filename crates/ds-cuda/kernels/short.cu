// See short.h. Every sum has a fixed order and does not depend on the other rows of x, so a row gives the same bits in every run.
#include "short.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

namespace {
constexpr int D = DSH_DIM, NB = D / 256, CH = 5, EXACT = 640;  // CH: chunks of 1024 columns; EXACT: blocks of k_exact
constexpr float LOST = 0.12f;  // the part of the matrix' energy that 2 bits do not have

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
// Afterwards lane l holds the warp's sum of v[l].
__device__ __forceinline__ float warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < o; ++i) {
            const float keep = up ? v[i + o] : v[i], give = up ? v[i] : v[i + o];
            v[i] = keep + __shfl_xor_sync(~0u, give, o);
        }
    }
    return v[0];
}
// The sum over a block of 256 threads, in every thread.
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) r += sm[i];
    return r;
}
// Floats as numbers in the same order, above 0, and back.
__device__ __forceinline__ uint32_t order(float v) {
    const uint32_t u = __float_as_uint(v);
    return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u);
}
__device__ __forceinline__ float unorder(uint32_t u) { return __uint_as_float(u ^ (u >> 31 ? 0x80000000u : 0xffffffffu)); }
__device__ __forceinline__ int dot_u(uint32_t w, uint32_t x, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(x), "r"(c));
    return r;
}

// Of `n` following blocks of 256 values (176 bytes each) at p the values number i: two f16 (scale and offset of the block), eight scales and
// eight offsets of 6 bits, the high bits of the codes, their low nibbles.
template <int N>
__device__ __forceinline__ void q5_values(const uint8_t* p, int i, float (&w)[N]) {
    uint4 h[N];
    uint32_t hi[N], lo[N];
#pragma unroll
    for (int b = 0; b < N; ++b) {
        h[b] = __ldg((const uint4*) (p + b * 176));
        hi[b] = __ldg(p + b * 176 + 16 + (i & 31));
        lo[b] = __ldg(p + b * 176 + 48 + 32 * (i >> 6) + (i & 31));
    }
    const int j = i >> 5, s = 8 * (j & 3);
#pragma unroll
    for (int b = 0; b < N; ++b) {
        const uint32_t y = h[b].y >> s, z = h[b].z >> s, v = h[b].w >> s;
        const uint32_t sc = j < 4 ? y & 63 : (v & 15) | ((y >> 2) & 48), m = j < 4 ? z & 63 : ((v >> 4) & 15) | ((z >> 2) & 48);
        const float d = __half2float(__ushort_as_half((unsigned short) h[b].x)), dm = __half2float(__ushort_as_half((unsigned short) (h[b].x >> 16)));
        const uint32_t q = (j & 1 ? lo[b] >> 4 : lo[b] & 15) | ((hi[b] >> j) & 1) << 4;
        w[b] = fmaf(d * (float) sc, (float) q, -(dm * (float) m));
    }
}

// A block a token.
__global__ void __launch_bounds__(256) k_make(DshHead a) {
    __shared__ float w[D];
    __shared__ float sm[8];
    const int tok = blockIdx.x, i = threadIdx.x;
    float v[NB], s = 0.f;
    q5_values<NB>(a.exact + (size_t) tok * NB * 176, i, v);
#pragma unroll
    for (int b = 0; b < NB; ++b) { w[256 * b + i] = v[b]; s = fmaf(v[b], v[b], s); }
    const float step = sqrtf(block_sum(s, sm) / D), up = step > 0.f ? 1.f / step : 0.f;
    __syncthreads();
    const auto code = [&](float x) { return fminf(fmaxf(floorf(x * up) + 2.f, 0.f), 3.f); };
    float xy = 0.f, yy = 0.f;  // the step that fits the codes best
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float c = code(v[b]) - 1.5f;
        xy = fmaf(v[b], c, xy);
        yy = fmaf(c, c, yy);
    }
    xy = block_sum(xy, sm);
    __syncthreads();
    yy = block_sum(yy, sm);
    __syncthreads();
    if (i == 0) a.step[tok] = xy / yy;
    for (int k = i; k < D / 16; k += 256) {
        uint32_t u = 0;
#pragma unroll
        for (int c = 0; c < 16; ++c) u |= (uint32_t) code(w[16 * k + c]) << (8 * (c & 3) + 2 * (c >> 2));
        a.code[(size_t) tok * (D / 16) + k] = u;
    }
}

// x = v / rms(v) * norm and its codes. A block a row, a warp has 32 values that follow each other, five times.
__global__ void __launch_bounds__(1024) k_input(const float* __restrict__ v, const float* __restrict__ norm, float eps, float* __restrict__ x, uint8_t* __restrict__ q, float2* __restrict__ m) {
    constexpr int N = D / 1024;
    __shared__ float sm[32];
    const int t = blockIdx.x, i = threadIdx.x;
    float a[N], n[N], s = 0.f;
#pragma unroll
    for (int j = 0; j < N; ++j) { a[j] = v[t * D + 1024 * j + i]; n[j] = __ldg(norm + 1024 * j + i); }
#pragma unroll
    for (int j = 0; j < N; ++j) s = fmaf(a[j], a[j], s);
    s = warp_sum(s);
    if ((i & 31) == 0) sm[i >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) s += sm[j];
    const float r = 1.f / sqrtf(s / D + eps);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int at = t * D + 1024 * j + i;
        const float y = a[j] * r * n[j];
        float am = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
        const int c = am > 0.f ? (int) rintf(y * (127.f / am)) : 0;
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        x[at] = y;
        q[at] = (uint8_t) c;
        const float u = am * (1.f / 127.f);
        if ((i & 31) == 0) m[at >> 5] = float2{u, u * (float) sum};
    }
}

// The product with the 2-bit matrix. A warp has 1024 columns, a lane 32 of them, for which it keeps x; five warps a token. They go on by groups of
// G tokens, whose G * T sums a warp adds up at once.
template <int T>
__global__ void __launch_bounds__(320) k_short(DshHead a, const uint4* __restrict__ q, const float2* __restrict__ m, const float* __restrict__ r, float* __restrict__ y,
                                               uint32_t* __restrict__ top) {
    constexpr int G = 32 / T, N = 4, SETS = 2;
    __shared__ float part[SETS * N][CH][32], best[SETS * N][T];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, set = warp / CH, c = warp - set * CH, g0 = c * 32 + lane;
    const uint2* w = (const uint2*) a.code + (size_t) (blockIdx.x * SETS + set) * (N * G) * (D / 32) + g0;
    uint4 x[T][2];
    float sc[T], off[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        x[t][0] = __ldg(q + t * (D / 16) + 2 * g0);
        x[t][1] = __ldg(q + t * (D / 16) + 2 * g0 + 1);
        const float2 u = __ldg(m + t * (D / 32) + g0);
        sc[t] = u.x;
        off[t] = -1.5f * u.y;
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        uint2 v[G];
#pragma unroll
        for (int g = 0; g < G; ++g) v[g] = __ldg(w + (n * G + g) * (D / 32));  // the last block may run past the last token
        float s[32];
#pragma unroll
        for (int i = G * T; i < 32; ++i) s[i] = 0.f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            uint32_t k[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = (v[g].x >> (2 * i)) & 0x03030303u;
                k[4 + i] = (v[g].y >> (2 * i)) & 0x03030303u;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int d0 = dot_u(k[3], x[t][0].w, dot_u(k[2], x[t][0].z, dot_u(k[1], x[t][0].y, dot_u(k[0], x[t][0].x, 0))));
                const int d1 = dot_u(k[7], x[t][1].w, dot_u(k[6], x[t][1].z, dot_u(k[5], x[t][1].y, dot_u(k[4], x[t][1].x, d0))));
                s[g * T + t] = fmaf(sc[t], (float) d1, off[t]);
            }
        }
        part[set * N + n][c][lane] = warp_sums(s);
    }
    __syncthreads();
    if (warp < SETS * N) {
        const int g = lane / T, t = lane - g * T, tok = (blockIdx.x * SETS * N + warp) * G + g;
        float v = -INFINITY;
        if (g < G && tok < a.vocab) {
            const float* p = &part[warp][0][lane];
            v = (((p[0] + p[32]) + (p[64] + p[96])) + p[128]) * a.step[tok] * (r ? r[t] : 1.f);
            y[(size_t) t * a.vocab + tok] = v;
        }
#pragma unroll
        for (int i = 0; i < T; ++i) {
            float b = t == i ? v : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor_sync(~0u, b, o));
            if (lane == 0) best[warp][i] = b;
        }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float b = -INFINITY;
#pragma unroll
        for (int i = 0; i < SETS * N; ++i) b = fmaxf(b, best[i][threadIdx.x]);
        atomicMax(top + threadIdx.x, order(b));
    }
}

// Which tokens are near the best one: those within half of `near_` for themselves, or with `rest` all in one list. grid (vocab / 256, t)
__global__ void __launch_bounds__(256) k_near(const float* __restrict__ y, DshWork* __restrict__ w, float near_, int vocab, bool rest) {
    __shared__ float sm[8];
    const int t = blockIdx.y, tok = blockIdx.x * 256 + threadIdx.x;
    const float top = unorder(w->top[t]), d = y[(size_t) t * vocab + tok] - top;
    const bool in = d >= -near_;
    if (in) {
        const int far = !rest && d < -0.5f * near_;
        const uint32_t i = atomicAdd(&w->n[t][far], 1u);
        if (i < DSH_LIST) w->id[t][far][i] = tok;
    }
    if (!rest) return;
    // an approximate logit is right in the mean, but the mean of exp() lies higher: by half the variance of the error, which is a fixed part of
    // the logits' own
    const float mean = block_sum(d, sm) / 256;
    __syncthreads();
    const float var = block_sum((d - mean) * (d - mean), sm) / 256;
    __syncthreads();
    const float s = block_sum(in ? 0.f : expf(d), sm) * expf(0.5f * LOST / (1.f - LOST) * var);
    if (threadIdx.x == 0) atomicAdd((unsigned long long*) &w->rest[t], (unsigned long long) ((double) s * 0x1p40));  // whole numbers: any order gives the same sum
}

// How many tokens of a list get the exact logit: all or none.
__device__ __forceinline__ uint32_t listed(const DshWork* w, int t, int far) {
    const uint32_t n = w->n[t][far];
    return n + (far ? w->n[t][0] : 0) <= DSH_LIST ? n : 0;
}
// The exact logit of a token for row t, in every thread of a block of 256.
__device__ __forceinline__ float exact_logit(const DshHead& a, const DshRun& p, uint32_t tok, int t, float* sm) {
    const uint8_t* e = a.exact + (size_t) tok * NB * 176;
    const int i = threadIdx.x;
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < NB; b += 10) {
        float v[10];
        q5_values<10>(e + b * 176, i, v);
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            const size_t at = (size_t) t * D + 256 * (b + j) + i;
            const float x = p.x ? p.x[at] : ((const float2*) p.m)[at >> 5].x * (float) (int8_t) p.q[at];
            s = fmaf(v[j], x, s);
        }
    }
    s = block_sum(s, sm);
    return p.r ? s * p.r[t] : s;
}
// Of all tokens for a row. A block a token.
__global__ void __launch_bounds__(256) k_all(DshHead a, DshRun p, int t) {
    __shared__ float sm[8];
    const float s = exact_logit(a, p, blockIdx.x, t, sm);
    if (threadIdx.x == 0) p.y[(size_t) t * a.vocab + blockIdx.x] = s;
}

// The exact logits of those, one after another by a block each. The last block makes `work` ready for the next run.
__global__ void __launch_bounds__(256) k_exact(DshHead a, DshRun p) {
    __shared__ float sm[8];
    __shared__ bool last;
    const int i = threadIdx.x;
    DshWork* const w = p.work;
    uint32_t before = 0;
    for (int l = 0; l < 2 * p.t; ++l) {
        const int t = l >> 1, far = l & 1;
        const uint32_t n = listed(w, t, far);
        // the first one of this list that is this block's: numbers go on from list to list
        for (uint32_t k = (blockIdx.x + EXACT - before % EXACT) % EXACT; k < n; k += EXACT) {
            const uint32_t tok = w->id[t][far][k];
            const float s = exact_logit(a, p, tok, t, sm);
            if (i == 0) {
                p.y[(size_t) t * a.vocab + tok] = s;
                if (!far) w->y[t][k] = s;
            }
            __syncthreads();
        }
        before += n;
    }
    if (i == 0) {
        __threadfence();
        last = atomicAdd(&w->done, 1u) == EXACT - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = 0; p.list && t < p.t; ++t) {
        const uint32_t n = listed(w, t, 0);
        for (uint32_t k = i; 4 * k < n; k += 256) {
            ((uint4*) p.list[t].id)[k] = ((const uint4*) w->id[t][0])[k];
            ((float4*) p.list[t].y)[k] = ((const float4*) w->y[t])[k];
        }
    }
    __syncthreads();
    if (i < p.t) {
        if (p.list) {
            p.list[i].n = w->n[i][0];
            p.list[i].top = unorder(w->top[i]);
            p.list[i].rest = (double) w->rest[i] * 0x1p-40;
        }
        w->n[i][0] = w->n[i][1] = w->top[i] = 0;
        w->rest[i] = 0;
        if (i == 0) w->done = 0;
    }
    if (!p.list) return;
    __threadfence_system();
    __syncthreads();
    if (i == 0) *p.done = *p.seq;
}
}  // namespace

extern "C" int32_t dsh_make(const DshHead* h, void* stream) {
    if (h->vocab < 1 || h->vocab % 256 || (uintptr_t) h->exact % 16) return dsc_fail_(cudaErrorInvalidValue, "dsh_make: vocab, or a matrix not at a multiple of 16");
    k_make<<<h->vocab, 256, 0, (cudaStream_t) stream>>>(*h);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsh_run(const DshHead* h, const DshRun* a, void* stream) {
    if (a->t < 1 || a->t > DSH_ROWS || !(a->near_ >= 0.f) || (a->list && (!a->seq || !a->done))) return dsc_fail_(cudaErrorInvalidValue, "dsh_run: rows, or how near");
    cudaStream_t s = (cudaStream_t) stream;
    switch (a->t) {
#define RUN(T) case T: k_short<T><<<(h->vocab + 8 * (32 / T) - 1) / (8 * (32 / T)), 320, 0, s>>>(*h, (const uint4*) a->q, (const float2*) a->m, a->r, a->y, a->work->top); break;
        RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7) RUN(8)
#undef RUN
    }
    CK(cudaGetLastError());
    k_near<<<dim3(h->vocab / 256, a->t), 256, 0, s>>>(a->y, a->work, a->near_, h->vocab, a->list != nullptr);
    CK(cudaGetLastError());
    k_exact<<<EXACT, 256, 0, s>>>(*h, *a);
    CK(cudaGetLastError());
    return 0;
}

namespace {
struct Head {
    DshHead h;
    DshHost* host = nullptr;
    DshWork* work = nullptr;
    float *norm = nullptr, *x = nullptr, *y = nullptr;
    uint8_t* q = nullptr;
    float2* m = nullptr;
    cudaStream_t s = nullptr;
    cudaGraphExec_t graph[DSH_ROWS] = {};
};
int32_t record(Head* d, float eps, float near_, int t) {
    k_input<<<t, 1024, 0, d->s>>>(d->host->v[0], d->norm, eps, d->x, d->q, d->m);
    CK(cudaGetLastError());
    const DshRun r = {d->q, (const float*) d->m, d->x, nullptr, near_, t, d->y, d->work, d->host->list, &d->host->seq, &d->host->done};
    return dsh_run(&d->h, &r, d->s);
}
int32_t build(Head* d, const float* norm, float eps, float near_) {
    CK(cudaHostAlloc((void**) &d->host, sizeof(DshHost), cudaHostAllocMapped));
    memset((void*) d->host, 0, sizeof(DshHost));
    CK(cudaMalloc((void**) &d->work, sizeof(DshWork)));
    CK(cudaMemset(d->work, 0, sizeof(DshWork)));
    CK(cudaMalloc((void**) &d->norm, D * sizeof(float)));
    CK(cudaMemcpy(d->norm, norm, D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &d->x, DSH_ROWS * D * sizeof(float)));
    CK(cudaMalloc((void**) &d->q, DSH_ROWS * D));
    CK(cudaMalloc((void**) &d->m, DSH_ROWS * D / 32 * sizeof(float2)));
    CK(cudaMalloc((void**) &d->y, (size_t) DSH_ROWS * d->h.vocab * sizeof(float)));
    CK(cudaStreamCreateWithPriority(&d->s, cudaStreamNonBlocking, -2));
    CK(cudaDeviceSynchronize());
    for (int t = 1; t <= DSH_ROWS; ++t) {
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(d->s, cudaStreamCaptureModeThreadLocal));
        const int32_t rc = record(d, eps, near_, t);
        const cudaError_t e = cudaStreamEndCapture(d->s, &g);
        if (rc) { if (g) cudaGraphDestroy(g); return rc; }
        CK(e);
        CK(cudaGraphInstantiate(&d->graph[t - 1], g, 0));
        CK(cudaGraphDestroy(g));
    }
    // CUDA loads a kernel at its first launch and may wait for all others on the card to end (Programming Guide, Lazy Loading). dsh_all is called while the trunk's graph
    // waits for the calling thread: then neither would go on. So its kernel runs once now.
    CK(cudaMemset(d->x, 0, DSH_ROWS * D * sizeof(float)));
    return dsh_all(d, 0);
}
}  // namespace

extern "C" int32_t dsh_destroy(void* p) {
    Head* d = (Head*) p;
    if (!d) return 0;
    if (d->s) cudaStreamSynchronize(d->s);
    for (auto g : d->graph)
        if (g) cudaGraphExecDestroy(g);
    if (d->s) cudaStreamDestroy(d->s);
    for (void* q : {(void*) d->work, (void*) d->norm, (void*) d->x, (void*) d->q, (void*) d->m, (void*) d->y}) cudaFree(q);
    cudaFreeHost(d->host);
    delete d;
    return 0;
}

extern "C" int32_t dsh_create(const DshHead* h, const float* norm, float eps, float near_, void** out) {
    Head* d = new Head();
    d->h = *h;
    const int32_t r = build(d, norm, eps, near_);
    if (r) { dsh_destroy(d); return r; }
    *out = d;
    return 0;
}

extern "C" int32_t dsh_host(void* p, DshHost** host, float** y, uint64_t* bytes) {
    *host = ((Head*) p)->host;
    *y = ((Head*) p)->y;
    *bytes = sizeof(DshHost);
    return 0;
}

extern "C" int32_t dsh_launch(void* p, int32_t t) {
    Head* d = (Head*) p;
    if (t < 1 || t > DSH_ROWS) return dsc_fail_(cudaErrorInvalidValue, "dsh_launch: rows");
    CK(cudaGraphLaunch(d->graph[t - 1], d->s));
    const cudaError_t q = cudaStreamQuery(d->s);  // makes the driver submit the work now
    if (q != cudaSuccess && q != cudaErrorNotReady) return dsc_fail_(q, "dsh_launch");
    return 0;
}

extern "C" int32_t dsh_sync(void* p) {
    CK(cudaStreamSynchronize(((Head*) p)->s));
    return 0;
}

extern "C" int32_t dsh_all(void* p, int32_t t) {
    Head* d = (Head*) p;
    if (t < 0 || t >= DSH_ROWS) return dsc_fail_(cudaErrorInvalidValue, "dsh_all: row");
    DshRun r = {};
    r.x = d->x;
    r.y = d->y;
    k_all<<<d->h.vocab, 256, 0, d->s>>>(d->h, r, t);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(d->s));
    return 0;
}
