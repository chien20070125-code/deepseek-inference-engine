// The small kernels of one decode window of DeepSeek V4.1 Flash on one GPU, fused, in a synthetic stage of L
// layers with the real shapes of the model, random valid weights and a synthetic KV memory.
//
// TIMING STAND-INS. Every kernel does the real amount of work on the real sizes (same matrices, same vector lengths,
// same number of KV rows read, same top-k), written as for the engine. There is no CPU reference of the whole layer
// yet: tests/chain.rs checks the steps that are cheap to check (RMS norm, HC mix + Sinkhorn + post, router top-6,
// SwiGLU, top-k, the three quantisers); the rest is approximate. Not for model output.
//
// Fusion rule: neighbouring steps share one kernel wherever no weight read by another kernel separates them. Steps
// that need a reduction over the whole vector use the "last CTA" pattern (partials, a counter, the last CTA finishes),
// so a reduction never costs an extra launch. One window of one layer (no indexer, no compressor) = 7 small kernels +
// 7 weight products:
//   hc        FFN HC post of the previous layer (+ MoE combine) | HC mix (24 dots over 20480) | Sinkhorn | lagged pre-mix | RMS factor
//   xproj     Q8_0 q_a + kv (+ BF16 compressor kv / gate, + BF16 indexer proj) on the normed x | last CTA: q_norm, kv norm, rope,
//             FP8 into the ring, compressor (softmax gate, norm, rope, FP4 row), index key (BF16 512x128, norm, rope, fp4p row)
//   q_b       Q5_K (gemv.cu)
//   [iq, score+hist, select]  indexer at index-source layers (BF16 1280x4096 + rope + fp4p | scores over n rows + histogram |
//             exact top-k, picks sorted by row); layer 20 adds block-max top-2048 candidates (hist + select)
//   attn      sparse attention partials over window + picked compressed rows (q rope on load, FP8/FP4 rows dequantised on load)
//   comb      merge of the partials with the sink | inverse rope | FP8 rounding
//   wo_a      Q5_K, 8 groups in one launch (gemv.cu)   [+ permute for T > 1: gemv.cu has no output stride]
//   wo_b      Q5_K (gemv.cu)
//   hc        attention HC post | HC mix for the FFN | Sinkhorn | pre-mix | RMS factor
//   router    x norm (also written out for the shared expert) | F32 384x5120 | last CTA: sqrt-softplus, bias, top-6, weights
//   sh gate/up Q5_K, expert gate/up IQ (gemv.cu)
//   swiglu    shared + 6 experts per row, clamp 10
//   expert down IQ, shared down Q5_K (gemv.cu); the weighted combine is fused into the next hc kernel
// The small kernels are launched with programmatic dependent launch (see pdl_wait): they fetch their weights while
// the previous kernel finishes. DSRS_CHAIN_PDL=0 turns that off (measured: 0.03-0.07 ms per 20-layer window slower).
#include "dsc.h"
#include "chain.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <thread>
#include <algorithm>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = 5120, HD = 512, NH = 64, QL = 1280, KVD = 512, QB = NH * HD, OL = 1024, OG = 8;
constexpr int WIN = 128, NE = 384, KE = 6, FF = 2304, IH = 32, IHD = 128, ITOPK = 512, CANDK = 2048;
constexpr int MIXS = 24, TMAX = 2;
constexpr int RING_ROW = 528, COMP_ROW = 288, KEY_ROW = 80;
constexpr float EPS = 1e-20f, HC_EPS = 1e-6f;
constexpr int EG_DIM = 6144, EG_OUT = 25600, EG_ROWB = 144;
constexpr int HBINS = 2048, HSHIFT = 21;
constexpr int ATT_CH = 16, ATT_NCH = (WIN + ITOPK + ATT_CH - 1) / ATT_CH, PST = 516;
constexpr int SEL_CAP = 32768;
constexpr int HC_E = 32, HC_THREADS = 128, HC_GRID = D / HC_E;
constexpr int RT_ROWS = 2, RT_KS = 4, RT_K = D / RT_KS, RT_GRID = NE / RT_ROWS * RT_KS;
constexpr int ATT_HG = 8;
constexpr int Q8_BYTES = 34;

__constant__ signed char c_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// Sum over the block (any multiple of 32 threads up to 1024); every thread gets the same value, fixed order.
__device__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sm[i];
    return r;
}
__device__ __forceinline__ float h2f(uint32_t u) { return __half2float(__ushort_as_half((unsigned short) u)); }
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return __ldg((const unsigned short*) p); }
// 2^ceil(log2(x)) for x > 0 (exact).
__device__ __forceinline__ float pow2ceil(float x) {
    int e;
    const float m = frexpf(x, &e);
    if (m == 0.5f) e -= 1;
    return ldexpf(1.f, e);
}
__device__ __forceinline__ int log2i(float s) { return ilogbf(s); }
__device__ __forceinline__ uint8_t f2e4m3(float x) { return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float e4m32f(uint32_t c) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3);
    return __half2float(__half(hr));
}
// E2M1 value of a 4-bit code from a register constant (a __constant__ table serialises divergent lanes).
__device__ __forceinline__ float e2m1_val(uint32_t c) {
    const float m = 0.5f * (float) ((0xC8643210u >> (4 * (c & 7))) & 15);
    return (c & 8) ? -m : m;
}
// E2M1 code, round to nearest, ties to the even mantissa (grid 0 .5 1 1.5 2 3 4 6); bit 3 = sign.
__device__ __forceinline__ uint32_t e2m1_code(float v) {
    const uint32_t s = v < 0.f ? 8u : 0u;
    const float a = fabsf(v);
    const uint32_t c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.f ? 6 : 7;
    return s | c;
}
// quant 1 (FP8, 32 values, power-of-two scale), quant 2 (FP4, 16 values, e4m3 scale), quant 3 (fp4p, 32 values, power-of-two scale)
__device__ __forceinline__ float q1_scale(float amax) { return pow2ceil(fmaxf(amax, 1e-4f) / 448.f); }
__device__ __forceinline__ uint8_t q1_code(float v, float s) { return f2e4m3(fminf(fmaxf(v / s, -448.f), 448.f)); }
__device__ __forceinline__ uint8_t q2_scode(float amax) { return f2e4m3(fmaxf(amax, 6.f * 0.001953125f) / 6.f); }
__device__ __forceinline__ uint32_t q2_code(float v, float s) { return e2m1_code(fminf(fmaxf(v / s, -6.f), 6.f)); }
__device__ __forceinline__ float q3_scale(float amax) { return pow2ceil(fmaxf(amax, 6.f * 1.17549435e-38f) / 6.f); }
// sin / cos of pos * f: the float product, reduced to [-pi, pi] first so sincosf stays on its fast path for long
// contexts (pos * f > 48039 would take the slow Payne-Hanek path). Same cost class as a table-free engine kernel.
__device__ __forceinline__ void sc_angle(int pos, float f, float* s, float* c) {
    float x = (float) pos * f;
    x -= 6.28318530717958648f * rintf(x * 0.159154943091895336f);
    sincosf(x, s, c);
}
__device__ __forceinline__ void rope2(float& a, float& b, int pos, float f, bool inv) {
    float s, c;
    sc_angle(pos, f, &s, &c);
    if (inv) s = -s;
    const float re = a * c - b * s, im = a * s + b * c;
    a = re;
    b = im;
}
__device__ __forceinline__ float swiglu_f(float g, float u) {
    const float z = fminf(g, 10.f);
    return z / (1.f + expf(-z)) * fminf(fmaxf(u, -10.f), 10.f);
}
// Order-preserving map float -> uint32 (larger float, larger key).
__device__ __forceinline__ uint32_t okey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// Programmatic dependent launch (PDL): a kernel launched with the PDL attribute may start while its predecessor is
// still finishing; it may only read constant weights before pdl_wait(), which waits for the predecessor grid to complete
// and its writes to be visible. Every global write and every read of computed data comes after pdl_wait(), so the
// ordering of the chain is unchanged. Without the attribute both are no-ops.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Last-CTA pattern: true in exactly one CTA, after every CTA's writes are visible.
__device__ __forceinline__ bool last_cta(unsigned* counter) {
    __shared__ bool s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned n = gridDim.x * gridDim.y * gridDim.z;
        s_last = atomicAdd(counter, 1u) == n - 1;
    }
    __syncthreads();
    if (s_last) __threadfence();
    return s_last;
}
__device__ void bitonic_sort(int* a, int p) {
    for (int k = 2; k <= p; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < p; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    const int x = a[i], y = a[ixj];
                    if ((x > y) == up) { a[i] = y; a[ixj] = x; }
                }
            }
            __syncthreads();
        }
}

// Warp reduce-scatter of 32 values: afterwards lane l holds the warp total of v[l] (31 shuffles instead of 32 x 5).
// Fixed order, so deterministic.
__device__ __forceinline__ float warp_rs32(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16, n = 16; o > 0; o >>= 1, n >>= 1) {
        const bool hi = lane & o;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float keep = hi ? v[i + n] : v[i], give = hi ? v[i] : v[i + n];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, o);
        }
    }
    return v[0];
}

// ---------------------------------------------------------------- HC: post | Engram | mix | Sinkhorn | pre-mix
struct HcArgs {
    float* h; int T;
    int post;                 // 0 none, 1 y = ao, 2 y = sh + sum_r rw[r] dout[r] (MoE combine)
    const float* y; const float* dout; const float* rw; const float* pmix;   // pmix: post / comb of the mix being applied
    int eg;                   // 0, 1 = Engram gate partials (after post), 2 = apply the gates
    const float* eg_kv; const float* eg_w; float* eg_gate;
    int mix; const float* fn; const float* scale; const float* base; const float* plag;
    float* mix_out; float* xm; float* rx;
    float* part; unsigned* counter;
};

// Thread = (element e, stream s): warp s of a CTA holds stream s of 32 consecutive elements; 160 CTAs x 128 threads.
// Every thread recomputes the 4 post values of its element (cheap) so the pre-mix needs no exchange.
__global__ void __launch_bounds__(HC_THREADS) k_hc(HcArgs a) {
    const int lane = threadIdx.x & 31, s = threadIdx.x >> 5;
    const int e = blockIdx.x * HC_E + lane;
    const int T = a.T;
    pdl_trigger();
    float f[24];  // the mix weights do not depend on anything computed here: issue their loads first
    if (a.mix)
#pragma unroll
        for (int m = 0; m < 24; ++m) f[m] = __ldg(a.fn + (size_t) m * 4 * D + s * D + e);
    const float egw = a.eg == 1 ? __ldg(a.eg_w + s * D + e) : 0.f;
    pdl_wait();
    float acc[TMAX][26];
    float own[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        own[t] = 0.f;
#pragma unroll
        for (int j = 0; j < 26; ++j) acc[t][j] = 0.f;
    }
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= T) break;
        float* hp = a.h + (size_t) t * 4 * D + e;
        float hv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) hv[k] = hp[k * D];
        bool wr = false;
        if (a.post) {
            float yv = a.y[t * D + e];
            if (a.post == 2)
#pragma unroll
                for (int r = 0; r < KE; ++r) yv = fmaf(a.rw[t * KE + r], a.dout[(size_t) (t * KE + r) * D + e], yv);
            const float* pm = a.pmix + t * MIXS;
            float nh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = pm[4 + k] * yv;
#pragma unroll
                for (int j = 0; j < 4; ++j) v = fmaf(pm[8 + 4 * j + k], hv[j], v);
                nh[k] = v;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) hv[k] = nh[k];
            wr = true;
        }
        if (a.eg == 2) {
            const float val = a.eg_kv[(size_t) t * 5 * D + 4 * D + e];
#pragma unroll
            for (int k = 0; k < 4; ++k) hv[k] = fmaf(a.eg_gate[t * 4 + k], val, hv[k]);
            wr = true;
        }
        const float mine = s == 0 ? hv[0] : s == 1 ? hv[1] : s == 2 ? hv[2] : hv[3];
        own[t] = mine;
        // The four warps of a CTA (one per stream) read ALL four streams of their element above and each writes back its own
        // stream here, in place: without a barrier a fast warp can store before a slow warp has loaded (a read-after-write
        // race, seen as graph-run-to-graph-run differences at T = 2). `wr` is the same for the whole CTA.
        if (wr) { __syncthreads(); hp[s * D] = mine; }
        if (a.eg == 1) {
            const float key = a.eg_kv[(size_t) t * 5 * D + s * D + e], w = egw;
            acc[t][0] = mine * w * key;
            acc[t][1] = mine * mine;
            acc[t][2] = key * key;
        }
        if (a.mix) {
            acc[t][24] = mine * mine;
            if (s == 0) {
                const float* pl = a.plag + t * MIXS;
                const float xv = pl[0] * hv[0] + pl[1] * hv[1] + pl[2] * hv[2] + pl[3] * hv[3];
                a.xm[t * D + e] = xv;
                acc[t][25] = xv * xv;
            }
        }
    }
    if (a.mix) {
#pragma unroll
        for (int m = 0; m < 24; ++m)
#pragma unroll
            for (int t = 0; t < TMAX; ++t) acc[t][m] = f[m] * own[t];
    }
    if (!a.mix && a.eg != 1) return;
    __shared__ float red[4][TMAX][26];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= T) break;
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = j < 26 ? acc[t][j] : 0.f;
        const float tot_ = warp_rs32(v);
        if (lane < 26) red[s][t][lane] = tot_;
    }
    __syncthreads();
    const int nslot = a.mix ? 26 : 12;
    if (threadIdx.x < T * 32) {
        const int t = threadIdx.x >> 5, j = lane;
        if (j < nslot) {
            const float v = a.mix ? red[0][t][j] + red[1][t][j] + red[2][t][j] + red[3][t][j] : red[j / 3][t][j % 3];
            a.part[((size_t) blockIdx.x * TMAX + t) * 32 + j] = v;
        }
    }
    if (!last_cta(a.counter)) return;
    // final reduction: every thread loads its CTAs' partials of all slots at once (one round trip), fixed order
    __shared__ float wred[4][TMAX][26];
    __shared__ float tot[TMAX][32];
    {
        float lv[TMAX][26];
        const int c0 = threadIdx.x, c1 = threadIdx.x + HC_THREADS;
#pragma unroll
        for (int t = 0; t < TMAX; ++t)
#pragma unroll
            for (int j = 0; j < 26; ++j) {
                float v = 0.f;
                if (t < T && j < nslot) {
                    if (c0 < (int) gridDim.x) v = __ldcg(a.part + ((size_t) c0 * TMAX + t) * 32 + j);
                    if (c1 < (int) gridDim.x) v += __ldcg(a.part + ((size_t) c1 * TMAX + t) * 32 + j);
                }
                lv[t][j] = v;
            }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t >= T) break;
            float v[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) v[j] = j < 26 ? lv[t][j] : 0.f;
            const float tt = warp_rs32(v);
            if (lane < 26) wred[s][t][lane] = tt;
        }
    }
    __syncthreads();
    if (threadIdx.x < T * 32 && lane < nslot) {
        const int t = threadIdx.x >> 5;
        tot[t][lane] = wred[0][t][lane] + wred[1][t][lane] + wred[2][t][lane] + wred[3][t][lane];
    }
    __syncthreads();
    if (s < T) {  // warp t finishes row t; Sinkhorn on 16 lanes (lane = 4 j + k), sums by shuffles
        const int t = s;
        if (a.eg == 1) {
            if (lane < 4) {
                const int k = lane;
                const float dot = tot[t][3 * k] * rsqrtf(tot[t][3 * k + 1] / D + EPS) * rsqrtf(tot[t][3 * k + 2] / D + EPS) / sqrtf((float) D);
                const float sg = (float) ((dot > 0.f) - (dot < 0.f));
                const float g = sg * sqrtf(fmaxf(fabsf(dot), 1e-6f));
                a.eg_gate[t * 4 + k] = 1.f / (1.f + expf(-g));
            }
        } else {
            const float r = rsqrtf(tot[t][24] / (4.f * D) + EPS);
            float* mo = a.mix_out + t * MIXS;
            if (lane < 4) mo[lane] = 1.f / (1.f + expf(-(tot[t][lane] * r * a.scale[0] + a.base[lane]))) + HC_EPS;
            else if (lane < 8) mo[lane] = 2.f / (1.f + expf(-(tot[t][lane] * r * a.scale[1] + a.base[lane])));
            const int i = lane & 15;
            float c = tot[t][8 + i] * r * a.scale[2] + a.base[8 + i];
            float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float ex = expf(c - mx);
            float sm_ = ex + __shfl_xor_sync(0xffffffffu, ex, 1);
            sm_ += __shfl_xor_sync(0xffffffffu, sm_, 2);
            c = ex / sm_ + HC_EPS;
            float cs = c + __shfl_xor_sync(0xffffffffu, c, 4);
            cs += __shfl_xor_sync(0xffffffffu, cs, 8);
            c = c / (cs + HC_EPS);
            for (int it = 1; it < 20; ++it) {
                float rs = c + __shfl_xor_sync(0xffffffffu, c, 1);
                rs += __shfl_xor_sync(0xffffffffu, rs, 2);
                c = c / (rs + HC_EPS);
                cs = c + __shfl_xor_sync(0xffffffffu, c, 4);
                cs += __shfl_xor_sync(0xffffffffu, cs, 8);
                c = c / (cs + HC_EPS);
            }
            if (lane < 16) mo[8 + lane] = c;
            if (lane == 0) a.rx[t] = rsqrtf(tot[t][25] / D + EPS);
        }
    }
    if (threadIdx.x == 0) *a.counter = 0;
}

// ---------------------------------------------------------------- projections of the attention input x (+ epilogue)
struct XSeg { const void* w; float* y; int fmt; int rows; };
struct XArgs {
    XSeg seg[5]; int nseg; int total_rows; int T;
    const float* xm; const float* rx; const float* norm;
    int epi;
    const float* qnorm; float* qr;
    const float* kvnorm; uint8_t* ring; const float* freq; int p0;
    int comp_R; float* cst; const float* cnorm; uint8_t* comp; uint8_t* keys; const uint16_t* wik; const float* knorm; const float* fcomp;
    int ckv_seg, cg_seg, iw_seg; float* iw;
    unsigned* counter;
};

// Epilogue of the last CTA, one task per warp so the loads of all tasks overlap:
//   warp 0: q LoRA norm -> qr;  warp 1: window KV row (norm, rope, FP8 into the ring);
//   warp 2: compressor latent (R = 2: softmax gate over the two slots) + norm + rope + FP4 row;  warp 3: indexer head weights;
//   then all 8 warps: index key W_ik (BF16 128 x 512) . latent;  warp 0: key norm, rope, fp4p row.
__device__ void xproj_epilogue(const XArgs& a) {
    __shared__ __align__(16) float lat[KVD];
    __shared__ float kq[IHD];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int t = 0; t < a.T; ++t) {
        const int p = a.p0 + t;
        const int R = a.comp_R;
        const bool go = R == 1 || (R == 2 && ((p + 1) % 2) == 0);
        const int g = R ? (p + 1) / R - 1 : 0;
        if (w == 0) {
            const float* qa = a.seg[0].y + t * QL;
            float v[QL / 32], nw[QL / 32];  // all loads issued before any store (a store between loads serialises them)
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < QL / 32; ++k) { v[k] = __ldcg(qa + lane + 32 * k); nw[k] = __ldg(a.qnorm + lane + 32 * k); }
#pragma unroll
            for (int k = 0; k < QL / 32; ++k) ss += v[k] * v[k];
            ss = warp_sum(ss);
            const float rs = rsqrtf(ss / QL + EPS);
#pragma unroll
            for (int k = 0; k < QL / 32; ++k) a.qr[t * QL + lane + 32 * k] = v[k] * rs * nw[k];
        } else if (w == 1) {
            const int i0 = lane * 16;  // 16 consecutive values per lane
            const float4* kv = (const float4*) (a.seg[1].y + t * KVD + i0);
            float v[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) { const float4 x = __ldcg(kv + q); v[4 * q] = x.x; v[4 * q + 1] = x.y; v[4 * q + 2] = x.z; v[4 * q + 3] = x.w; }
            float nw[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) { const float4 n4 = __ldg((const float4*) (a.kvnorm + i0) + q); nw[4 * q] = n4.x; nw[4 * q + 1] = n4.y; nw[4 * q + 2] = n4.z; nw[4 * q + 3] = n4.w; }
            float ss = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
            ss = warp_sum(ss);
            const float rs = rsqrtf(ss / KVD + EPS);
#pragma unroll
            for (int q = 0; q < 16; ++q) v[q] *= rs * nw[q];
            if (i0 >= KVD - 64)
#pragma unroll
                for (int q = 0; q < 16; q += 2) rope2(v[q], v[q + 1], p, a.freq[(i0 + q - (KVD - 64)) >> 1], false);
            float am = 0.f;
#pragma unroll
            for (int q = 0; q < 16; ++q) am = fmaxf(am, fabsf(v[q]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));  // 32-value group = 2 lanes
            const float s = q1_scale(am);
            uint32_t wd[4] = {0, 0, 0, 0};
#pragma unroll
            for (int q = 0; q < 16; ++q) wd[q >> 2] |= (uint32_t) q1_code(v[q], s) << (8 * (q & 3));
            uint8_t* row = a.ring + (size_t) (p % WIN) * RING_ROW;
            *(uint4*) (row + i0) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
            if ((lane & 1) == 0) row[KVD + (lane >> 1)] = (uint8_t) (log2i(s) + 127);
        } else if (w == 2 && R) {
            const int i0 = lane * 16;
            const float* ck = a.seg[a.ckv_seg].y + t * KVD + i0;
            float c[16], nw[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) { const float4 n4 = __ldg((const float4*) (a.cnorm + i0) + q); nw[4 * q] = n4.x; nw[4 * q + 1] = n4.y; nw[4 * q + 2] = n4.z; nw[4 * q + 3] = n4.w; }
            if (R == 1) {
#pragma unroll
                for (int q = 0; q < 16; ++q) c[q] = __ldcg(ck + q);
            } else {
                const float* cg = a.seg[a.cg_seg].y + t * KVD + i0;
                // [slot][kv | gate][512]; lane owns its 16 values in both slots: this row's values go in from registers,
                // the other slot's are read first (no load waits behind a store)
                const int me = p % 2;
                float* st = a.cst + me * 2 * KVD;
                const float* ot = a.cst + (1 - me) * 2 * KVD;
                float kn[16], gn[16], ko[16], go_[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) { kn[q] = __ldcg(ck + q); gn[q] = __ldcg(cg + q); ko[q] = __ldcg(ot + i0 + q); go_[q] = __ldcg(ot + KVD + i0 + q); }
#pragma unroll
                for (int q = 0; q < 16; ++q) { st[i0 + q] = kn[q]; st[KVD + i0 + q] = gn[q]; }
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const float k0 = me == 0 ? kn[q] : ko[q], g0 = me == 0 ? gn[q] : go_[q];
                    const float k1 = me == 0 ? ko[q] : kn[q], g1 = me == 0 ? go_[q] : gn[q];
                    const float m = fmaxf(g0, g1), e0 = expf(g0 - m), e1 = expf(g1 - m);
                    c[q] = (k0 * e0 + k1 * e1) / (e0 + e1);
                }
            }
            if (go) {
                float ss = 0.f;
#pragma unroll
                for (int q = 0; q < 16; ++q) ss += c[q] * c[q];
                ss = warp_sum(ss);
                const float rs = rsqrtf(ss / KVD + EPS);
#pragma unroll
                for (int q = 0; q < 16; ++q) { c[q] *= rs * nw[q]; lat[i0 + q] = c[q]; }
                if (i0 >= KVD - 64)
#pragma unroll
                    for (int q = 0; q < 16; q += 2) rope2(c[q], c[q + 1], g * R, a.fcomp[(i0 + q - (KVD - 64)) >> 1], false);
                float am = 0.f;
#pragma unroll
                for (int q = 0; q < 16; ++q) am = fmaxf(am, fabsf(c[q]));
                const uint8_t scb = q2_scode(am);  // one 16-value group per lane
                const float s = e4m32f(scb);
                uint32_t wd[2] = {0, 0};
#pragma unroll
                for (int q = 0; q < 16; ++q) wd[q >> 3] |= q2_code(c[q], s) << (4 * (q & 7));
                uint8_t* cr = a.comp + (size_t) g * COMP_ROW;
                *(uint2*) (cr + lane * 8) = make_uint2(wd[0], wd[1]);
                cr[256 + lane] = scb;
            }
        } else if (w == 3 && a.iw_seg >= 0) {
            a.iw[t * IH + lane] = __ldcg(a.seg[a.iw_seg].y + t * IH + lane) * 0.08838834764831845f * 0.17677669529663687f;
        }
        __syncthreads();
        if (R && go) {
            float lv[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) lv[q] = lat[lane * 16 + q];
            for (int r0 = 0; r0 < IHD / 8; r0 += 8) {  // 8 rows of loads in flight per warp
                uint4 v[8][2];
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const uint4* wr = (const uint4*) (a.wik + (size_t) (w * (IHD / 8) + r0 + rr) * KVD);
                    v[rr][0] = __ldg(wr + lane * 2); v[rr][1] = __ldg(wr + lane * 2 + 1);  // 16 bf16 per lane
                }
                float res[8];
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const uint32_t u[8] = {v[rr][0].x, v[rr][0].y, v[rr][0].z, v[rr][0].w, v[rr][1].x, v[rr][1].y, v[rr][1].z, v[rr][1].w};
                    float acc = 0.f;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        acc = fmaf(__uint_as_float(u[q] << 16), lv[2 * q], acc);
                        acc = fmaf(__uint_as_float(u[q] & 0xffff0000u), lv[2 * q + 1], acc);
                    }
                    res[rr] = warp_sum(acc);
                }
                if (lane == 0)
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) kq[w * (IHD / 8) + r0 + rr] = res[rr];
            }
            __syncthreads();
            if (w == 0) {
                const int k0 = lane * 4;
                const float4 kn4 = __ldg((const float4*) (a.knorm + k0));
                const float knw[4] = {kn4.x, kn4.y, kn4.z, kn4.w};
                float v[4] = {kq[k0], kq[k0 + 1], kq[k0 + 2], kq[k0 + 3]};
                const float ss = warp_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
                const float rs = rsqrtf(ss / IHD + EPS);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] *= rs * knw[q];
                if (k0 >= 64) { rope2(v[0], v[1], g * R, a.fcomp[(k0 - 64) >> 1], false); rope2(v[2], v[3], g * R, a.fcomp[(k0 + 2 - 64) >> 1], false); }
                float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));  // 32 values = 8 lanes
                const float s = q3_scale(am);
                uint8_t* kr = a.keys + (size_t) g * KEY_ROW;
                kr[2 * lane] = (uint8_t) (e2m1_code(v[0] / s) | (e2m1_code(v[1] / s) << 4));
                kr[2 * lane + 1] = (uint8_t) (e2m1_code(v[2] / s) | (e2m1_code(v[3] / s) << 4));
                if ((lane & 7) == 0) kr[64 + (lane >> 3)] = (uint8_t) (log2i(s) + 127);
            }
            __syncthreads();
        }
    }
}

// One warp per output row. The row's weight lines are prefetched into L2 FIRST (they do not depend on x), then x is
// normalised into shared memory, so the DRAM latency of the weights overlaps the staging. (A register prefetch of the
// whole row was tried: 38 us instead of 24 us per call, register pressure.)
__global__ void __launch_bounds__(256) k_xproj(XArgs a) {
    extern __shared__ float xs[];  // [T][D] normed x
    const int T = a.T;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    // one warp per row, 8 rows per CTA (two warps per row on 448 CTAs was tried: 1 us per call slower)
    const int row = blockIdx.x * 8 + w;
    int sgi = 0, r = row;
    const bool live = row < a.total_rows;
    if (live) while (r >= a.seg[sgi].rows) { r -= a.seg[sgi].rows; ++sgi; }
    const XSeg sg = a.seg[live ? sgi : 0];
    if (live) {
        const size_t rb = sg.fmt == 8 ? (size_t) (D / 32) * Q8_BYTES : (size_t) D * 2;
        const uint8_t* rp = (const uint8_t*) sg.w + (size_t) r * rb;
        for (size_t o = (size_t) lane * 128; o < rb; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(rp + o));
    }
    pdl_trigger();
    pdl_wait();
    for (int i = threadIdx.x; i < T * D / 4; i += blockDim.x) {
        const int t = i / (D / 4), k = (i % (D / 4)) * 4;
        const float4 xv = *(const float4*) (a.xm + t * D + k), nv = *(const float4*) (a.norm + k);
        const float rr = a.rx[t];
        *(float4*) (xs + t * D + k) = make_float4(xv.x * rr * nv.x, xv.y * rr * nv.y, xv.z * rr * nv.z, xv.w * rr * nv.w);
    }
    __syncthreads();
    if (live) {
        float acc[TMAX] = {0.f, 0.f};
        if (sg.fmt == 8) {  // Q8_0: f16 d + 32 int8, 34-byte blocks (2-byte aligned)
            const uint8_t* rp = (const uint8_t*) sg.w + (size_t) r * (D / 32) * Q8_BYTES;
            for (int b = lane; b < D / 32; b += 32) {
                const uint8_t* blk = rp + b * Q8_BYTES;
                const float d = h2f(ld16(blk));
                float s[TMAX] = {0.f, 0.f};
#pragma unroll
                for (int ii = 0; ii < 16; ++ii) {
                    const int i = (ii + lane) & 15;  // rotate so the lanes of a warp hit different shared-memory banks
                    const uint32_t u = ld16(blk + 2 + 2 * i);
                    const float q0 = (float) ((int) (u << 24) >> 24), q1 = (float) ((int) (u << 16) >> 24);
#pragma unroll
                    for (int t = 0; t < TMAX; ++t)
                        if (t < T) {
                            const float2 xv = *(const float2*) (xs + t * D + b * 32 + 2 * i);
                            s[t] = fmaf(q0, xv.x, fmaf(q1, xv.y, s[t]));
                        }
                }
#pragma unroll
                for (int t = 0; t < TMAX; ++t) acc[t] = fmaf(d, s[t], acc[t]);
            }
        } else {  // BF16
            const uint4* rp = (const uint4*) ((const uint8_t*) sg.w + (size_t) r * D * 2);
#pragma unroll 4
            for (int j = lane; j < D / 8; j += 32) {
                const uint4 v = __ldg(rp + j);
                const float wv[8] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u),
                                     __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u)};
#pragma unroll
                for (int t = 0; t < TMAX; ++t)
                    if (t < T) {
                        const float4 x0 = *(const float4*) (xs + t * D + j * 8), x1 = *(const float4*) (xs + t * D + j * 8 + 4);
                        acc[t] += wv[0] * x0.x + wv[1] * x0.y + wv[2] * x0.z + wv[3] * x0.w + wv[4] * x1.x + wv[5] * x1.y + wv[6] * x1.z + wv[7] * x1.w;
                    }
            }
        }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0 && t < T) sg.y[t * sg.rows + r] = v;
        }
    }
    if (!a.epi) return;
    if (!last_cta(a.counter)) return;
    xproj_epilogue(a);
    if (threadIdx.x == 0) *a.counter = 0;
}

// ---------------------------------------------------------------- indexer query: BF16 1280x4096 | rope | fp4p
__global__ void __launch_bounds__(256) k_iq(const uint16_t* wq, const float* qr, float* iq, int T, int p0, const float* fcomp) {
    __shared__ float qs[TMAX][QL];
    __shared__ float res[TMAX][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    constexpr int NV = QL / 8 / 32;  // 5 uint4 per lane per row
    uint4 rb[4][NV];
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
        const uint4* rp = (const uint4*) (wq + (size_t) (blockIdx.x * 32 + w * 4 + ii) * QL);
#pragma unroll
        for (int j = 0; j < NV; ++j) rb[ii][j] = __ldg(rp + lane + 32 * j);
    }
    pdl_trigger();
    pdl_wait();
    for (int i = threadIdx.x; i < T * QL; i += blockDim.x) qs[i / QL][i % QL] = qr[i];
    __syncthreads();
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
        const int lr = w * 4 + ii;
        float acc[TMAX] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const uint4 v = rb[ii][j];
            const int jj = lane + 32 * j;
            const float wv[8] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u),
                                 __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u)};
#pragma unroll
            for (int t = 0; t < TMAX; ++t)
                if (t < T) {
                    const float4 x0 = *(const float4*) (&qs[t][jj * 8]), x1 = *(const float4*) (&qs[t][jj * 8 + 4]);
                    acc[t] += wv[0] * x0.x + wv[1] * x0.y + wv[2] * x0.z + wv[3] * x0.w + wv[4] * x1.x + wv[5] * x1.y + wv[6] * x1.z + wv[7] * x1.w;
                }
        }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0 && t < T) res[t][lr] = v;
        }
    }
    __syncthreads();
    if (w < T) {
        const int t = w, row = blockIdx.x * 32 + lane, dim = row & (IHD - 1);
        float v = res[t][lane];
        const float pv = __shfl_xor_sync(0xffffffffu, v, 1);
        if (dim >= 64) {
            float s, c;
            sc_angle(p0 + t, fcomp[(dim - 64) >> 1], &s, &c);
            v = (dim & 1) ? pv * s + v * c : v * c - pv * s;
        }
        float am = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float s = q3_scale(am);
        iq[t * (IH * IHD) + row] = e2m1_val(e2m1_code(v / s)) * s;
    }
}

// ---------------------------------------------------------------- top-k machinery (histogram + exact select)
__device__ void find_thr(const unsigned* hist, int k, int* thr) {
    const int lane = threadIdx.x & 31;
    unsigned c = 0;
    for (int i = 0; i < HBINS / 32; ++i) c += __ldcg(hist + HBINS - 1 - (HBINS / 32) * lane - i);
    unsigned inc = c;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    const unsigned exc = inc - c;
    const bool hit = exc < (unsigned) k && inc >= (unsigned) k;
    const unsigned ball = __ballot_sync(0xffffffffu, hit);
    const unsigned total = __shfl_sync(0xffffffffu, inc, 31);
    if (ball == 0) {
        if (lane == 0) { thr[0] = -1; thr[1] = (int) total; thr[2] = (int) total; }
        return;
    }
    if (lane == __ffs(ball) - 1) {
        unsigned cum = exc;
        for (int i = 0; i < HBINS / 32; ++i) {
            const int b = HBINS - 1 - (HBINS / 32) * lane - i;
            const unsigned hb = __ldcg(hist + b);
            if (cum + hb >= (unsigned) k) { thr[0] = b; thr[1] = (int) cum; thr[2] = k; break; }
            cum += hb;
        }
    }
}

struct HiArgs { const float* v; int stride; int n[TMAX]; int T; unsigned* hist; int k; int* thr; unsigned* counter; };
__global__ void __launch_bounds__(256) k_hist(HiArgs a) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ unsigned shist[];
    for (int i = threadIdx.x; i < a.T * HBINS; i += blockDim.x) shist[i] = 0;
    __syncthreads();
    for (int t = 0; t < a.T; ++t)
        for (int q = 0; q < 4; ++q) {
            const int i = blockIdx.x * 1024 + q * 256 + threadIdx.x;
            if (i < a.n[t]) {
                const float f = a.v[t * a.stride + i];
                if (f != -INFINITY) atomicAdd(&shist[t * HBINS + (okey(f) >> HSHIFT)], 1u);
            }
        }
    __syncthreads();
    for (int i = threadIdx.x; i < a.T * HBINS; i += blockDim.x)
        if (shist[i]) atomicAdd(&a.hist[i], shist[i]);
    if (!last_cta(a.counter)) return;
    if ((threadIdx.x >> 5) < a.T) find_thr(a.hist + (threadIdx.x >> 5) * HBINS, a.k, a.thr + (threadIdx.x >> 5) * 4);
    __syncthreads();
    if (threadIdx.x == 0) *a.counter = 0;
}

struct ScArgs {
    const float* iq; const float* iw; const uint8_t* keys; int n[TMAX]; int T;
    const int* cand; int cstride; int nslots[TMAX]; int nslot_max;
    float* scores; int sstride; float* bmax; int nb;
    unsigned* hist; int k; int* thr; unsigned* counter;
    int gpw;  // groups of 4 rows per warp (even, 2..8): fewer rows per CTA when n is small
};
// Indexer scores score[g] = sum_h relu(iq_h . k_g) * iw_h over the rows (or the candidate blocks' rows), + histogram.
// Lane = head; 4 rows at a time per warp; keys dequantised into shared memory (fp4p: E2M1 codes, UE8M0 scale per 32).
__global__ void __launch_bounds__(256) k_iscore(ScArgs a) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float sm[];
    const int T = a.T;
    float* iqs = sm;                               // [T][32][132]
    float* ks = iqs + T * IH * 132;                // [8 warps][4][128]
    unsigned* shist = (unsigned*) (ks + 8 * 4 * IHD);  // [T][2048]
    for (int i = threadIdx.x; i < T * IH * IHD; i += blockDim.x) {
        const int t = i / (IH * IHD), h = (i / IHD) % IH, d = i % IHD;
        iqs[(t * IH + h) * 132 + d] = a.iq[i];
    }
    for (int i = threadIdx.x; i < T * HBINS; i += blockDim.x) shist[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float iwv[TMAX];
    for (int t = 0; t < TMAX; ++t) iwv[t] = t < T ? a.iw[t * IH + lane] : 0.f;
    const int nmax_row = a.n[T - 1];
    const int base = blockIdx.x * 32 * a.gpw + w * 4 * a.gpw;
    const int npass = a.cand ? T : 1;
    float* kw = ks + w * 4 * IHD;
    for (int ps = 0; ps < npass; ++ps) {
        float bm[TMAX] = {-INFINITY, -INFINITY};
        // prefetch the raw key bytes of all the warp's rows (one round trip instead of one per group)
        uint2 kc[8];
        uint32_t ksb[8];
        const int r = lane >> 3, part = lane & 7;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            kc[g] = make_uint2(0, 0);
            ksb[g] = 0;
            if (g < a.gpw) {
                const int slot = base + g * 4 + r;
                int row = slot;
                bool ok = slot < a.nslot_max;
                if (a.cand) { ok = slot < a.nslots[ps]; row = ok ? a.cand[ps * a.cstride + (slot >> 3)] * 8 + (slot & 7) : 0; }
                ok = ok && row < nmax_row;
                if (ok) {
                    const uint8_t* kr = a.keys + (size_t) row * KEY_ROW;
                    kc[g] = __ldg((const uint2*) (kr + part * 8));
                    ksb[g] = __ldg(kr + 64 + (part >> 1));
                }
            }
        }
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g >= a.gpw) break;
            const int slot0 = base + g * 4;
            {
                float* kd = kw + r * IHD + part * 16;
                const float sc = ksb[g] ? ldexpf(1.f, (int) ksb[g] - 127) : 0.f;
                const uint2 c = kc[g];
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t by = ((b < 4 ? c.x : c.y) >> (8 * (b & 3))) & 0xff;
                    kd[2 * b] = e2m1_val(by & 15) * sc;
                    kd[2 * b + 1] = e2m1_val(by >> 4) * sc;
                }
            }
            __syncwarp();
            float acc[TMAX][4];
#pragma unroll
            for (int t = 0; t < TMAX; ++t)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[t][r] = 0.f;
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                const bool on = a.cand ? t == ps : t < T;
                if (!on) continue;
                const float* qh = iqs + (t * IH + lane) * 132;
#pragma unroll 4
                for (int d = 0; d < IHD; d += 4) {
                    const float4 q4 = *(const float4*) (qh + d);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float4 k4 = *(const float4*) (kw + r * IHD + d);
                        acc[t][r] = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, fmaf(q4.w, k4.w, acc[t][r]))));
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TMAX; ++t) {
                const bool on = a.cand ? t == ps : t < T;
                if (!on) continue;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float sc = warp_sum(fmaxf(acc[t][r], 0.f) * iwv[t]);
                    const int slot = slot0 + r;
                    if (slot >= a.nslots[t]) continue;
                    const int row = a.cand ? a.cand[t * a.cstride + (slot >> 3)] * 8 + (slot & 7) : slot;
                    const bool valid = row < a.n[t];
                    const float val = valid ? sc : -INFINITY;
                    if (lane == 0) {
                        a.scores[(size_t) t * a.sstride + slot] = val;
                        if (valid) atomicAdd(&shist[t * HBINS + (okey(sc) >> HSHIFT)], 1u);
                    }
                    if (a.bmax) bm[t] = fmaxf(bm[t], val);
                }
                if (a.bmax && (g & 1)) {
                    const int b = slot0 >> 3;
                    if (lane == 0 && b < a.nb) a.bmax[t * a.nb + b] = (b == (a.n[t] - 1) / 8) ? INFINITY : bm[t];
                    bm[t] = -INFINITY;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * HBINS; i += blockDim.x)
        if (shist[i]) atomicAdd(&a.hist[i], shist[i]);
    if (!last_cta(a.counter)) return;
    if (w < T) find_thr(a.hist + w * HBINS, a.k, a.thr + w * 4);
    __syncthreads();
    if (threadIdx.x == 0) *a.counter = 0;
}

struct SeArgs {
    const float* v; int stride; int nslots[TMAX]; int T;
    const int* cand; int cstride;
    const int* thr; int* picks; int kstride;
    int* cnt; uint2* cbuf; unsigned* hist; unsigned* counter; int* diag;
};
// Exact top-k given the histogram threshold: rows above the threshold bin are taken at once, the threshold bin is
// resolved by the last CTA with radix passes (8 bits each) over its candidates; equal values keep the lowest rows.
// Output sorted by row.
__global__ void __launch_bounds__(256) k_select(SeArgs a) {
    pdl_trigger();
    pdl_wait();
    for (int t = 0; t < a.T; ++t) {
        const int B = a.thr[t * 4];
        for (int q = 0; q < 4; ++q) {
            const int i = blockIdx.x * 1024 + q * 256 + threadIdx.x;
            if (i >= a.nslots[t]) continue;
            const float f = a.v[(size_t) t * a.stride + i];
            if (f == -INFINITY) continue;
            const uint32_t key = okey(f);
            const int bin = (int) (key >> HSHIFT);
            const int row = a.cand ? a.cand[t * a.cstride + (i >> 3)] * 8 + (i & 7) : i;
            if (bin > B) {
                const int p = atomicAdd(&a.cnt[t * 2], 1);
                a.picks[t * a.kstride + p] = row;
            } else if (bin == B) {
                const int c = atomicAdd(&a.cnt[t * 2 + 1], 1);
                if (c < SEL_CAP) a.cbuf[(size_t) t * SEL_CAP + c] = make_uint2(key, (uint32_t) row);
            }
        }
    }
    if (!last_cta(a.counter)) return;
    __shared__ unsigned h256[256];
    __shared__ int s_n, s_D, s_taken, s_all, s_eq;
    __shared__ int sbuf[CANDK];
    const int tid = threadIdx.x;
    for (int t = 0; t < a.T; ++t) {
        const int B = a.thr[t * 4], k = a.thr[t * 4 + 2];
        int above = __ldcg(a.cnt + t * 2);
        int c = __ldcg(a.cnt + t * 2 + 1);
        if (c > SEL_CAP) { if (tid == 0) atomicAdd(a.diag, 1); c = SEL_CAP; }
        int need = k - above;
        const uint2* cb = a.cbuf + (size_t) t * SEL_CAP;
        int* pk = a.picks + t * a.kstride;
        if (tid == 0) s_n = above;
        __syncthreads();
        if (B >= 0 && need > 0) {
            uint32_t prefix = (uint32_t) B << HSHIFT, mask = 0xFFFFFFFFu << HSHIFT;
            int shift = HSHIFT;
            while (need > 0 && shift > 0) {
                const int bits = shift < 8 ? shift : 8;
                shift -= bits;
                const uint32_t dm = (1u << bits) - 1;
                h256[tid] = 0;
                __syncthreads();
                for (int j = tid; j < c; j += blockDim.x) {
                    const uint2 e = __ldcg(cb + j);
                    if ((e.x & mask) == prefix) atomicAdd(&h256[(e.x >> shift) & dm], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int cum = 0, dg = 0;
                    for (int d = (int) dm; d >= 0; --d) {
                        if (cum + (int) h256[d] >= need) { dg = d; break; }
                        cum += (int) h256[d];
                    }
                    s_D = dg; s_taken = cum; s_eq = (int) h256[dg]; s_all = (int) h256[dg] == need - cum;
                }
                __syncthreads();
                const uint32_t dg = (uint32_t) s_D;
                const bool all = s_all;
                for (int j = tid; j < c; j += blockDim.x) {
                    const uint2 e = __ldcg(cb + j);
                    if ((e.x & mask) == prefix) {
                        const uint32_t d = (e.x >> shift) & dm;
                        if (d > dg || (all && d == dg)) pk[atomicAdd(&s_n, 1)] = (int) e.y;
                    }
                }
                need -= s_taken + (all ? s_eq : 0);
                prefix |= dg << shift;
                mask |= dm << shift;
                __syncthreads();
            }
            if (need > 0) {  // equal values: the lowest rows
                if (tid == 0) s_eq = 0;
                __syncthreads();
                for (int j = tid; j < c; j += blockDim.x) {
                    const uint2 e = __ldcg(cb + j);
                    if (e.x == prefix) {
                        const int q = atomicAdd(&s_eq, 1);
                        if (q < CANDK) sbuf[q] = (int) e.y;
                    }
                }
                __syncthreads();
                int m = s_eq;
                if (m > CANDK) { if (tid == 0) atomicAdd(a.diag, 1); m = CANDK; }
                int p2 = 1;
                while (p2 < m) p2 <<= 1;
                for (int j = m + tid; j < p2; j += blockDim.x) sbuf[j] = 0x7fffffff;
                __syncthreads();
                bitonic_sort(sbuf, p2);
                for (int j = tid; j < need && j < m; j += blockDim.x) pk[s_n + j] = sbuf[j];
                __syncthreads();
            }
        }
        __syncthreads();
        const int nfin = B < 0 ? above : k;
        int p2 = 1;
        while (p2 < nfin) p2 <<= 1;
        for (int j = tid; j < p2; j += blockDim.x) sbuf[j] = j < nfin ? __ldcg(pk + j) : 0x7fffffff;
        __syncthreads();
        bitonic_sort(sbuf, p2);
        for (int j = tid; j < nfin; j += blockDim.x) pk[j] = sbuf[j];
        for (int j = tid; j < HBINS; j += blockDim.x) a.hist[t * HBINS + j] = 0;
        if (tid == 0) { a.cnt[t * 2] = 0; a.cnt[t * 2 + 1] = 0; }
        __syncthreads();
    }
    if (tid == 0) *a.counter = 0;
}

// ---------------------------------------------------------------- attention core (MQA, 64 heads x 512, sink)
struct AtArgs { const float* q; const uint8_t* ring; const uint8_t* comp; const int* picks; int kstride; int p0; int T; int ncomp[TMAX]; const float* freq; float* part; };
// Grid (chunk of 16 rows, group of 8 heads, row t), one head per warp. Rows = window (FP8, ring) then picked
// compressed rows (FP4). The 16 dot products of a warp are reduced with one butterfly (16 shuffles, not 16 x 5).
__global__ void __launch_bounds__(256) k_attn(AtArgs a) {
    pdl_trigger();
    pdl_wait();
    __shared__ float kv[ATT_CH][HD];
    const int c = blockIdx.x, hg = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int p = a.p0 + t;
    const int W = p + 1 < WIN ? p + 1 : WIN;
    const int nrows = W + a.ncomp[t];
    const int r0 = c * ATT_CH;
    float* pt = a.part + (size_t) (t * ATT_NCH + c) * NH * PST;
    if (r0 >= nrows) {
        if (tid < ATT_HG) { pt[(hg * ATT_HG + tid) * PST] = -INFINITY; pt[(hg * ATT_HG + tid) * PST + 1] = 0.f; }
        return;
    }
    const int w = tid >> 5, lane = tid & 31;
    const int h = hg * ATT_HG + w;
    const float* qh = a.q + (size_t) t * QB + h * HD;
    float qv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qv[i] = qh[lane + 32 * i];
    {
        // 16 threads per row; thread `part` takes the 4-byte words part, part + 16, ... so 16 threads read and
        // write consecutive addresses (float4 stores, no bank conflicts)
        const int rr = tid >> 4, part = tid & 15, row = r0 + rr;
        float* dst = kv[rr];
        if (row < nrows && row < W) {
            const int pos = p - W + 1 + row;
            const uint8_t* src = a.ring + (size_t) (pos % WIN) * RING_ROW;
            const uint4 sc4 = __ldg((const uint4*) (src + KVD));
            const uint32_t scw[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int wi = part + 16 * k;
                const uint32_t wd = __ldg((const uint32_t*) src + wi);
                const int grp = wi >> 3;
                const float sc = ldexpf(1.f, (int) ((scw[grp >> 2] >> (8 * (grp & 3))) & 0xff) - 127);
                *(float4*) (dst + 4 * wi) = make_float4(e4m32f(wd & 0xff) * sc, e4m32f((wd >> 8) & 0xff) * sc, e4m32f((wd >> 16) & 0xff) * sc, e4m32f(wd >> 24) * sc);
            }
        } else if (row < nrows) {
            const int g = a.picks ? a.picks[t * a.kstride + (row - W)] : row - W;
            const uint8_t* src = a.comp + (size_t) g * COMP_ROW;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int wi = part + 16 * k;
                const uint32_t wd = __ldg((const uint32_t*) src + wi);
                const float s = e4m32f(__ldg(src + 256 + (wi >> 1)));
                *(float4*) (dst + 8 * wi) = make_float4(e2m1_val(wd & 15) * s, e2m1_val((wd >> 4) & 15) * s, e2m1_val((wd >> 8) & 15) * s, e2m1_val((wd >> 12) & 15) * s);
                *(float4*) (dst + 8 * wi + 4) = make_float4(e2m1_val((wd >> 16) & 15) * s, e2m1_val((wd >> 20) & 15) * s, e2m1_val((wd >> 24) & 15) * s, e2m1_val(wd >> 28) * s);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) *(float4*) (dst + 4 * (part + 16 * k)) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 14; i < 16; ++i) {  // rope on dims 448..511 at p
        const int d = lane + 32 * i;
        const float pv = __shfl_xor_sync(0xffffffffu, qv[i], 1);
        float s, cs;
        sc_angle(p, a.freq[(d - 448) >> 1], &s, &cs);
        qv[i] = (d & 1) ? pv * s + qv[i] * cs : qv[i] * cs - pv * s;
    }
    float v[ATT_CH];
#pragma unroll
    for (int r = 0; r < ATT_CH; ++r) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc = fmaf(qv[i], kv[r][lane + 32 * i], acc);
        v[r] = acc;
    }
    // butterfly reduce-scatter: after it lane l holds the full sum of row myr(l)
#pragma unroll
    for (int o = 16, n = 16; o >= 2; o >>= 1, n >>= 1) {
        const bool up = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n / 2; ++j) {
            const float send = up ? v[j] : v[j + n / 2];
            const float keep = up ? v[j + n / 2] : v[j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float sc = (v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1)) * 0.044194173824159216f;
    const int myr = (((lane >> 4) & 1) << 3) | (((lane >> 3) & 1) << 2) | (((lane >> 2) & 1) << 1) | ((lane >> 1) & 1);
    if (r0 + myr >= nrows) sc = -INFINITY;
    float m = sc;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float pr = sc == -INFINITY ? 0.f : __expf(sc - m);
    const float l = warp_sum((lane & 1) ? 0.f : pr);
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < ATT_CH; ++r) {
        const int src = (((r >> 3) & 1) << 4) | (((r >> 2) & 1) << 3) | (((r >> 1) & 1) << 2) | ((r & 1) << 1);
        const float pp = __shfl_sync(0xffffffffu, pr, src);
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = fmaf(pp, kv[r][lane + 32 * i], o[i]);
    }
    float* ph = pt + h * PST;
    if (lane == 0) { ph[0] = m; ph[1] = l; }
#pragma unroll
    for (int i = 0; i < 16; ++i) ph[4 + lane + 32 * i] = o[i];
}

struct AcArgs { const float* part; const float* sinks; int p0; int T; int ncomp[TMAX]; const float* freq; float* o; };
// Merge of the chunk partials with the sink | inverse rope | FP8 (quant 1); output grouped [8][T][4096] for wo_a.
__global__ void __launch_bounds__(128) k_attn_comb(AcArgs a) {
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int p = a.p0 + t;
    const int W = p + 1 < WIN ? p + 1 : WIN;
    const int nch = (W + a.ncomp[t] + ATT_CH - 1) / ATT_CH;
    const float* pt = a.part + ((size_t) t * ATT_NCH * NH + h) * PST;
    const size_t cs = (size_t) NH * PST;
    const float sink = a.sinks[h];
    float M = sink;
#pragma unroll 8
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pt[c * cs]);
    float den = expf(sink - M);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
    for (int c = 0; c < nch; ++c) {
        const float mc = pt[c * cs], lc = pt[c * cs + 1];
        const float f = lc > 0.f ? expf(mc - M) : 0.f;
        den += lc * f;
        const float4 oc = *(const float4*) (pt + c * cs + 4 + 4 * tid);
        acc.x = fmaf(f, oc.x, acc.x); acc.y = fmaf(f, oc.y, acc.y); acc.z = fmaf(f, oc.z, acc.z); acc.w = fmaf(f, oc.w, acc.w);
    }
    const float inv = 1.f / den;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    const int d0 = 4 * tid;
    if (d0 >= HD - 64) {
        rope2(acc.x, acc.y, p, a.freq[(d0 - 448) >> 1], true);
        rope2(acc.z, acc.w, p, a.freq[(d0 + 2 - 448) >> 1], true);
    }
    float am = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = q1_scale(am);
    acc.x = e4m32f(q1_code(acc.x, s)) * s; acc.y = e4m32f(q1_code(acc.y, s)) * s;
    acc.z = e4m32f(q1_code(acc.z, s)) * s; acc.w = e4m32f(q1_code(acc.w, s)) * s;
    *(float4*) (a.o + ((size_t) (h / 8) * a.T + t) * (8 * HD) + (h % 8) * HD + d0) = acc;
}

__global__ void k_permute(const float* oa, float* oa2, int T) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * OG * OL) return;
    const int t = i / (OG * OL), j = i % (OG * OL), g = j / OL, r = j % OL;
    oa2[i] = oa[((size_t) g * T + t) * OL + r];
}

// ---------------------------------------------------------------- router: norm | F32 384x5120 | sqrt-softplus, top-6, weights
struct RtArgs { const float* xm; const float* rx; const float* norm; const float* wg; const float* bias; float* xn; float* logits; int* picks; float* rw; int T; unsigned* counter; };
// CTA = 2 expert rows x one quarter of K (768 small CTAs, so the 170 SMs get an even share of the 7.9 MB);
// logits partials [quarter][T][384]; the last CTA adds the quarters and picks.
__global__ void __launch_bounds__(32 * RT_ROWS) k_router(RtArgs a) {
    __shared__ __align__(16) float xs[TMAX][RT_K];
    const int T = a.T;
    const int ks = blockIdx.x % RT_KS, rg = blockIdx.x / RT_KS, k0 = ks * RT_K;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int e = rg * RT_ROWS + w;
    const float4* wr = (const float4*) (a.wg + (size_t) e * D + k0);
    constexpr int NW = RT_K / 4 / 32;  // 20 float4 per lane, loaded before the staging
    float4 wv4[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) wv4[j] = __ldg(wr + lane + 32 * j);
    pdl_trigger();
    pdl_wait();
    for (int i = threadIdx.x; i < T * RT_K / 4; i += blockDim.x) {
        const int t = i / (RT_K / 4), k = (i % (RT_K / 4)) * 4;
        const float4 xv = *(const float4*) (a.xm + t * D + k0 + k), nv = *(const float4*) (a.norm + k0 + k);
        const float r = a.rx[t];
        *(float4*) (&xs[t][k]) = make_float4(xv.x * r * nv.x, xv.y * r * nv.y, xv.z * r * nv.z, xv.w * r * nv.w);
    }
    __syncthreads();
    if (rg < RT_K / 32 && (int) threadIdx.x < T * 32) {  // the normed x for the shared expert / experts
        const int t = threadIdx.x >> 5, k = rg * 32 + (threadIdx.x & 31);
        a.xn[t * D + k0 + k] = xs[t][k];
    }
    float acc[TMAX] = {0.f, 0.f};
#pragma unroll
    for (int jj = 0; jj < NW; ++jj) {
        const int j = lane + 32 * jj;
        const float4 wv = wv4[jj];
#pragma unroll
        for (int t = 0; t < TMAX; ++t)
            if (t < T) {
                const float4 xv = *(const float4*) (&xs[t][4 * j]);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
    }
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < T) a.logits[(ks * T + t) * NE + e] = v;
    }
    if (!last_cta(a.counter)) return;
    if (w < T) {
        const int t = w;
        float sv[12], sel[12];
        bool used[12];
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int ex = lane + 32 * j;
            float l = 0.f;
            for (int q = 0; q < RT_KS; ++q) l += __ldcg(a.logits + (q * T + t) * NE + ex);
            const float sp = l > 20.f ? l : log1pf(expf(l));
            sv[j] = sqrtf(sp);
            sel[j] = sv[j] + a.bias[ex];
            used[j] = false;
        }
        float sp6[KE], ssum = 0.f;
        for (int r = 0; r < KE; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 12; ++j)
                if (!used[j] && (sel[j] > bv || bi == 0x7fffffff)) { bv = sel[j]; bi = lane + 32 * j; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float mine = 0.f;
#pragma unroll
            for (int j = 0; j < 12; ++j)
                if (lane + 32 * j == bi) { used[j] = true; mine = sv[j]; }
            const float s = __shfl_sync(0xffffffffu, mine, bi & 31);
            sp6[r] = s;
            ssum += s;
            if (lane == 0) a.picks[t * KE + r] = bi;
        }
        if (lane == 0)
            for (int r = 0; r < KE; ++r) a.rw[t * KE + r] = sp6[r] / (ssum + 1e-20f) * 1.5f;
    }
    __syncthreads();
    if (threadIdx.x == 0) *a.counter = 0;
}

__global__ void k_swiglu2(const float* shg, const float* shu, const float* egu, float* shh, float* eh, int T) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * FF) { shh[i] = swiglu_f(shg[i], shu[i]); return; }
    const int j = i - T * FF;
    if (j >= T * KE * FF) return;
    const int er = j / FF, k = j - er * FF;
    eh[j] = swiglu_f(egu[(size_t) (2 * er) * FF + k], egu[(size_t) (2 * er + 1) * FF + k]);
}

// Engram: IQ4_NL rows (24 per row t, 144 bytes each) -> e [T][6144].
__global__ void k_eg_dequant(const uint8_t* rows, float* e, int T) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * EG_DIM) return;
    const int t = i / EG_DIM, j = i % EG_DIM, col = j / 256, v = j % 256, b = v / 32, q = v % 32;
    const uint8_t* blk = rows + ((size_t) t * 24 + col) * EG_ROWB + b * 18;
    const float d = h2f(ld16(blk));
    const uint32_t by = blk[2 + (q & 15)];
    e[i] = d * (float) c_iq4nl[q < 16 ? (by & 15) : (by >> 4)];
}

__global__ void k_empty() {}

// ---------------------------------------------------------------- synthetic data
__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
__device__ __forceinline__ float unitf(uint64_t v) { return (float) (v >> 40) / (float) (1u << 23) - 1.f; }
__global__ void k_fill_bytes(uint8_t* p, size_t n, uint64_t seed) {
    const size_t nw = n / 8;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < nw; i += (size_t) gridDim.x * blockDim.x)
        ((uint64_t*) p)[i] = mix64(seed + i * 0x9E3779B97F4A7C15ULL);
    if (blockIdx.x == 0 && threadIdx.x < (n & 7)) p[nw * 8 + threadIdx.x] = (uint8_t) mix64(seed ^ threadIdx.x);
}
// kind 0: f16 scale (2^(emin-15) .. ), at byte `off` of each block; 1: IQ1_M super-scale nibbles; 2: UE8M0 bytes 125..129
// over [off, off+cnt); 3: E4M3 scale bytes 0x30..0x3f over [off, off+cnt); 4: replace E4M3 NaN codes over [off, off+cnt)
__global__ void k_fix(uint8_t* p, size_t nblk, int bb, int off, int cnt, int kind, int emin, int erange, uint64_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < nblk; i += (size_t) gridDim.x * blockDim.x) {
        uint8_t* b = p + i * bb;
        uint64_t v = mix64(seed ^ (i * 0x2545F4914F6CDD1DULL));
        if (kind == 0 || kind == 1) {
            const uint16_t d = (uint16_t) (((v & 1) << 15) | ((uint64_t) (emin + (int) ((v >> 1) % erange)) << 10) | ((v >> 8) & 0x3ff));
            if (kind == 0) { b[off] = (uint8_t) d; b[off + 1] = (uint8_t) (d >> 8); }
            else
                for (int q = 0; q < 4; ++q) {
                    uint16_t s = (uint16_t) (b[48 + 2 * q] | (b[49 + 2 * q] << 8));
                    s = (uint16_t) ((s & 0x0fff) | (((d >> (4 * q)) & 0xf) << 12));
                    b[48 + 2 * q] = (uint8_t) s; b[49 + 2 * q] = (uint8_t) (s >> 8);
                }
        } else {
            for (int q = 0; q < cnt; ++q) {
                uint8_t& x = b[off + q];
                if (kind == 2) x = (uint8_t) (125 + (mix64(v + q) % 5));
                else if (kind == 3) x = (uint8_t) (0x30 + (mix64(v + q) & 15));
                else if ((x & 0x7f) == 0x7f) x ^= 1;
            }
        }
    }
}
__global__ void k_fill_f32(float* p, size_t n, float center, float amp, uint64_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = center + amp * unitf(mix64(seed + i * 0x9E3779B97F4A7C15ULL));
}
__global__ void k_fill_bf16(uint16_t* p, size_t n, float amp, uint64_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = (uint16_t) (__float_as_uint(amp * unitf(mix64(seed + i * 0x9E3779B97F4A7C15ULL))) >> 16);
}

// ---------------------------------------------------------------- tests
__global__ void k_test_quant(int kind, const float* in, float* out) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    const float v = in[i];
    float am = fabsf(v);
    const int lim = kind == 2 ? 8 : 16;
    for (int o = lim; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (kind == 1) { const float s = q1_scale(am); out[i] = e4m32f(q1_code(v, s)) * s; }
    else if (kind == 2) { const float s = e4m32f(q2_scode(am)); out[i] = e2m1_val(q2_code(v, s)) * s; }
    else { const float s = q3_scale(am); out[i] = e2m1_val(e2m1_code(v / s)) * s; }
}
__global__ void k_test_rms(int n, const float* v, const float* w, float* out) {
    __shared__ float sm[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += v[i] * v[i];
    ss = block_sum(ss, sm);
    const float rs = rsqrtf(ss / n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = v[i] * rs * w[i];
}
__global__ void k_test_swiglu(int n, const float* g, const float* u, float* h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = swiglu_f(g[i], u[i]);
}

int fmt_block_bytes(int fmt) {
    switch (fmt) {
        case DSC_Q5_K: return 176;
        case DSC_IQ2_XXS: return 66;
        case DSC_IQ2_XS: return 74;
        case DSC_IQ1_M: return 56;
        case 8: return Q8_BYTES;
        default: return 0;
    }
}
size_t mat_bytes(int fmt, int rows, int k) {
    if (fmt == 8) return (size_t) rows * (k / 32) * Q8_BYTES;
    return (size_t) rows * (k / 256) * fmt_block_bytes(fmt);
}

// ---------------------------------------------------------------- the stage
struct Layer {
    int la = 0, R = 0, src = -1, idxl = -1;
    bool is_src = false, is_idx = false, engram = false;
    void *qa = nullptr, *kv = nullptr, *qb = nullptr, *woa = nullptr, *wob = nullptr, *shg = nullptr, *shu = nullptr, *shd = nullptr;
    float *attn_norm = nullptr, *qnorm = nullptr, *kvnorm = nullptr, *ffn_norm = nullptr, *sinks = nullptr;
    float *ha_fn = nullptr, *ha_sc = nullptr, *ha_base = nullptr, *hf_fn = nullptr, *hf_sc = nullptr, *hf_base = nullptr;
    float *wg = nullptr, *bias = nullptr;
    uint16_t *ckv = nullptr, *cg = nullptr, *wik = nullptr, *iqw = nullptr, *iproj = nullptr;
    float *cnorm = nullptr, *knorm = nullptr;
    void* egw = nullptr; float* eg_gw = nullptr;
    void* gate[KE * TMAX] = {}; void* up[KE * TMAX] = {}; void* down[KE * TMAX] = {};
    int fgu = 0, fdn = 0;
    uint8_t* ring = nullptr;
    float* mix_a = nullptr; float* mix_f = nullptr;
};
struct Src { uint8_t* comp = nullptr; uint8_t* keys = nullptr; float* cst = nullptr; float* cst0 = nullptr; int R = 0; int cap = 0; };

const int kSrcLayers[4] = {2, 8, 14, 20};
const int kIdxLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};
int ratio_of(int la) { return la < 2 ? 0 : la < 20 ? 2 : 1; }
int src_of(int la) { int s = -1; for (int x : kSrcLayers) if (x <= la) s = x; return ratio_of(la) ? s : -1; }
int idx_of(int la) { int s = -1; for (int x : kIdxLayers) if (x <= la) s = x; return ratio_of(la) ? s : -1; }
int src_slot(int la) { for (int i = 0; i < 4; ++i) if (kSrcLayers[i] == la) return i; return -1; }
int idx_slot(int la) { for (int i = 0; i < 8; ++i) if (kIdxLayers[i] == la) return i; return -1; }

// Launch with the PDL attribute (g_pdl, default on; DSRS_CHAIN_PDL=0 turns it off for the comparison).
static bool g_pdl = true;
template <class... P, class... A>
static cudaError_t launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t st, A... args) {
    cudaLaunchConfig_t c{};
    c.gridDim = g; c.blockDim = b; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = g_pdl ? 1 : 0;
    c.attrs = at; c.numAttrs = 1;
    return cudaLaunchKernelEx(&c, k, ((P) args)...);
}

struct Stage {
    DscChainCfg cfg{};
    int T = 1, L = 1, first = 0, p0 = 0;
    std::vector<Layer> lay;
    Src src[4];
    int* picks[8] = {};
    bool picks_synth[8] = {};
    int* cand = nullptr; bool cand_synth = false;
    float *fwin = nullptr, *fcomp = nullptr;
    float *h = nullptr, *h0 = nullptr, *mix_init = nullptr;
    float *xm = nullptr, *rx = nullptr, *qa = nullptr, *qr = nullptr, *kvr = nullptr, *ckr = nullptr, *cgr = nullptr, *iwr = nullptr, *iw = nullptr;
    float *q = nullptr, *iq = nullptr, *scores = nullptr, *bmax = nullptr, *part = nullptr, *o = nullptr, *oa = nullptr, *oa2 = nullptr, *ao = nullptr;
    float *xn = nullptr, *logits = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr, *shh = nullptr, *egu = nullptr, *eh = nullptr, *dout = nullptr, *sh = nullptr;
    float *eg_e = nullptr, *eg_kv = nullptr, *eg_gate = nullptr; uint8_t* eg_rows = nullptr;
    float* hc_part = nullptr;
    int *picks_e = nullptr, *thr = nullptr, *cnt = nullptr, *diag = nullptr;
    unsigned *hist = nullptr, *counters = nullptr;
    uint2* cbuf = nullptr;
    int sstride = 0, nb_max = 0;
    std::vector<void*> mem;
    cudaStream_t s = nullptr;
    // accounting (filled by one recording pass)
    int launches_total = 0, launches_prod = 0;
    int launches_layer[DSC_CHAIN_MAX_LAYERS] = {};
    double b_prod = 0, b_small = 0, b_kv = 0, b_exp = 0;
    bool counting = false;
    int cur_layer = 0;
    cudaGraphExec_t gexec[3] = {nullptr, nullptr, nullptr};

    ~Stage() {
        for (auto g : gexec) if (g) cudaGraphExecDestroy(g);
        if (s) cudaStreamDestroy(s);
        for (void* p : mem) cudaFree(p);
    }
    template <class T> int32_t alloc(T** out, size_t n) {
        void* p = nullptr;
        CK(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
        mem.push_back(p);
        *out = (T*) p;
        return 0;
    }
    int32_t quant(void** out, int fmt, int rows, int k, uint64_t sd) {
        const size_t nb = mat_bytes(fmt, rows, k);
        uint8_t* p;
        CKD(alloc(&p, nb));
        k_fill_bytes<<<1024, 256, 0, s>>>(p, nb, sd);
        const int bb = fmt_block_bytes(fmt);
        const size_t nblk = nb / bb;
        if (fmt == DSC_Q5_K) { k_fix<<<1024, 256, 0, s>>>(p, nblk, bb, 0, 0, 0, 3, 4, sd + 1); k_fix<<<1024, 256, 0, s>>>(p, nblk, bb, 2, 0, 0, 3, 4, sd + 2); }
        else if (fmt == 8) k_fix<<<1024, 256, 0, s>>>(p, nblk, bb, 0, 0, 0, 3, 4, sd + 1);
        else if (fmt == DSC_IQ1_M) k_fix<<<1024, 256, 0, s>>>(p, nblk, bb, 0, 0, 1, 5, 4, sd + 1);
        else k_fix<<<1024, 256, 0, s>>>(p, nblk, bb, 0, 0, 0, 5, 4, sd + 1);
        CK(cudaGetLastError());
        *out = p;
        return 0;
    }
    int32_t f32(float** out, size_t n, float c, float amp, uint64_t sd) {
        CKD(alloc(out, n));
        k_fill_f32<<<256, 256, 0, s>>>(*out, n, c, amp, sd);
        CK(cudaGetLastError());
        return 0;
    }
    int32_t bf16(uint16_t** out, size_t n, float amp, uint64_t sd) {
        CKD(alloc(out, n));
        k_fill_bf16<<<512, 256, 0, s>>>(*out, n, amp, sd);
        CK(cudaGetLastError());
        return 0;
    }
    int ncomp_rows(int R, int t) const { return (p0 + t + 1) / R; }

    int32_t create(const DscChainCfg& c);
    int32_t record(cudaStream_t st, int what);
    int32_t rec_layer(cudaStream_t st, int li, bool prod, bool small);
    int32_t gemv(int fmt, const DscGemvJob* jobs, int nj, int rows, int k, int t, cudaStream_t st) {
        if (counting) {
            launches_total++; launches_prod++; launches_layer[cur_layer]++;
            for (int i = 0; i < nj; ++i) b_prod += (double) mat_bytes(fmt, rows, k);
            return 0;
        }
        return dsc_gemv(fmt, -1, jobs, nj, rows, k, t, st);
    }
    void small_launch() { if (counting) { launches_total++; launches_layer[cur_layer]++; } }
};

int32_t Stage::create(const DscChainCfg& c) {
    cfg = c;
    T = c.t; L = c.n_layers; first = c.first_layer;
    { const char* e = getenv("DSRS_CHAIN_PDL"); g_pdl = !(e && e[0] == '0'); }
    if (c.abi != DSC_CHAIN_ABI || T < 1 || T > TMAX || L < 1 || first < 0 || first + L > 40 || c.n_ctx < 0)
        return dsc_fail_(cudaErrorInvalidValue, "dsc_chain_create: config (abi, t 1..2, layers, n_ctx)");
    // Positions of the new rows: p0 = n_ctx + 1 for even n_ctx, so a ratio-2 compressor completes a group at row 0
    // (the worst case: in real decoding every second token does).
    p0 = c.n_ctx + 1 - (c.n_ctx & 1);
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint64_t sd = c.seed * 1000003ull + 17;
    auto nsd = [&]() { sd = sd * 6364136223846793005ull + 1442695040888963407ull; return sd; };
    // rope tables (ARCH 3.2)
    {
        float fw[32], fc[32];
        for (int i = 0; i < 32; ++i) {
            fw[i] = (float) (1.0 / pow(10000.0, 2.0 * i / 64.0));
            const double base = 160000.0, orig = 65536.0, factor = 16.0;
            double f = 1.0 / pow(base, 2.0 * i / 64.0);
            auto corr = [&](double rot) { return 64.0 * log(orig / (rot * 2.0 * 3.14159265358979323846)) / (2.0 * log(base)); };
            const double low = std::max(floor(corr(32.0)), 0.0), high = std::min(ceil(corr(1.0)), 63.0);
            const double ramp = std::min(std::max((i - low) / std::max(high - low, 1e-3), 0.0), 1.0);
            fc[i] = (float) (f / factor * ramp + f * (1.0 - ramp));
        }
        CKD(alloc(&fwin, 32)); CKD(alloc(&fcomp, 32));
        CK(cudaMemcpy(fwin, fw, sizeof fw, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(fcomp, fc, sizeof fc, cudaMemcpyHostToDevice));
    }
    lay.resize(L);
    int nmax_rows = 1;
    for (int li = 0; li < L; ++li) {
        Layer& y = lay[li];
        y.la = first + li;
        y.R = ratio_of(y.la);
        y.src = src_of(y.la);
        y.idxl = idx_of(y.la);
        y.is_src = src_slot(y.la) >= 0;
        y.is_idx = idx_slot(y.la) >= 0;
        y.engram = c.engram && (y.la == 1 || y.la == 14);
        y.fgu = c.fmt_gu[li]; y.fdn = c.fmt_down[li];
        if (!fmt_block_bytes(y.fgu) || !fmt_block_bytes(y.fdn) || y.fgu == DSC_Q5_K || y.fdn == DSC_Q5_K)
            return dsc_fail_(cudaErrorInvalidValue, "dsc_chain_create: expert format (IQ1_M / IQ2_XXS / IQ2_XS)");
        CKD(quant(&y.qa, 8, QL, D, nsd()));
        CKD(quant(&y.kv, 8, KVD, D, nsd()));
        CKD(quant(&y.qb, DSC_Q5_K, QB, QL, nsd()));
        CKD(quant(&y.woa, DSC_Q5_K, OG * OL, 8 * HD, nsd()));
        CKD(quant(&y.wob, DSC_Q5_K, D, OG * OL, nsd()));
        CKD(quant(&y.shg, DSC_Q5_K, FF, D, nsd()));
        CKD(quant(&y.shu, DSC_Q5_K, FF, D, nsd()));
        CKD(quant(&y.shd, DSC_Q5_K, D, FF, nsd()));
        CKD(f32(&y.attn_norm, D, 1.f, .1f, nsd())); CKD(f32(&y.ffn_norm, D, 1.f, .1f, nsd()));
        CKD(f32(&y.qnorm, QL, 1.f, .1f, nsd())); CKD(f32(&y.kvnorm, KVD, 1.f, .1f, nsd()));
        CKD(f32(&y.sinks, NH, 0.f, 1.f, nsd()));
        CKD(f32(&y.ha_fn, 24 * 4 * D, 0.f, .02f, nsd())); CKD(f32(&y.hf_fn, 24 * 4 * D, 0.f, .02f, nsd()));
        CKD(f32(&y.ha_sc, 4, 1.f, .2f, nsd())); CKD(f32(&y.hf_sc, 4, 1.f, .2f, nsd()));
        CKD(f32(&y.ha_base, MIXS, 0.f, .5f, nsd())); CKD(f32(&y.hf_base, MIXS, 0.f, .5f, nsd()));
        CKD(f32(&y.wg, (size_t) NE * D, 0.f, .02f, nsd()));
        CKD(f32(&y.bias, NE, 0.f, .1f, nsd()));
        if (y.is_src && y.la != 20) CKD(bf16(&y.cg, (size_t) KVD * D, .02f, nsd()));
        if (y.is_src) {
            CKD(bf16(&y.ckv, (size_t) KVD * D, .02f, nsd()));
            CKD(bf16(&y.wik, (size_t) IHD * KVD, .05f, nsd()));
            CKD(f32(&y.cnorm, KVD, 1.f, .1f, nsd())); CKD(f32(&y.knorm, IHD, 1.f, .1f, nsd()));
        }
        if (y.is_idx) {
            CKD(bf16(&y.iqw, (size_t) IH * IHD * QL, .03f, nsd()));
            CKD(bf16(&y.iproj, (size_t) IH * D, .02f, nsd()));
        }
        if (y.engram) {
            CKD(quant(&y.egw, DSC_Q5_K, EG_OUT, EG_DIM, nsd()));
            CKD(f32(&y.eg_gw, 4 * D, 0.f, .05f, nsd()));
        }
        for (int j = 0; j < KE * T; ++j) {
            CKD(quant(&y.gate[j], y.fgu, FF, D, nsd()));
            CKD(quant(&y.up[j], y.fgu, FF, D, nsd()));
            CKD(quant(&y.down[j], y.fdn, D, FF, nsd()));
        }
        uint8_t* ring;
        CKD(alloc(&ring, (size_t) WIN * RING_ROW));
        k_fill_bytes<<<64, 256, 0, s>>>(ring, (size_t) WIN * RING_ROW, nsd());
        k_fix<<<64, 128, 0, s>>>(ring, WIN, RING_ROW, 0, KVD, 4, 0, 1, 0);
        k_fix<<<64, 128, 0, s>>>(ring, WIN, RING_ROW, KVD, 16, 2, 0, 1, nsd());
        y.ring = ring;
        CKD(alloc(&y.mix_a, T * MIXS)); CKD(alloc(&y.mix_f, T * MIXS));
        CK(cudaMemsetAsync(y.mix_a, 0, T * MIXS * 4, s)); CK(cudaMemsetAsync(y.mix_f, 0, T * MIXS * 4, s));
        if (y.R) {
            const int ss = src_slot(y.src);
            if (!src[ss].comp) {
                Src& z = src[ss];
                z.R = ratio_of(y.src);
                z.cap = (p0 + TMAX) / z.R + 8;
                CKD(alloc(&z.comp, (size_t) z.cap * COMP_ROW));
                CKD(alloc(&z.keys, (size_t) z.cap * KEY_ROW));
                k_fill_bytes<<<1024, 256, 0, s>>>(z.comp, (size_t) z.cap * COMP_ROW, nsd());
                k_fix<<<1024, 256, 0, s>>>(z.comp, z.cap, COMP_ROW, 256, 32, 3, 0, 1, nsd());
                k_fill_bytes<<<1024, 256, 0, s>>>(z.keys, (size_t) z.cap * KEY_ROW, nsd());
                k_fix<<<1024, 256, 0, s>>>(z.keys, z.cap, KEY_ROW, 64, 4, 2, 0, 1, nsd());
                if (const char* e = getenv("DSRS_CHAIN_STRESS")) {  // reviewer stress: every index key identical -> every score tied
                    if (e[0] == 't') {
                        std::vector<uint8_t> hk((size_t) z.cap * KEY_ROW, 0x22);
                        for (int g = 0; g < z.cap; ++g) for (int j = 64; j < 68; ++j) hk[(size_t) g * KEY_ROW + j] = 127;
                        CK(cudaMemcpy(z.keys, hk.data(), hk.size(), cudaMemcpyHostToDevice));
                    }
                }
                CKD(f32(&z.cst, 4 * KVD, 0.f, 1.f, nsd()));
                CKD(alloc(&z.cst0, 4 * KVD));
                CK(cudaMemcpyAsync(z.cst0, z.cst, 4 * KVD * 4, cudaMemcpyDeviceToDevice, s));
            }
            nmax_rows = std::max(nmax_rows, ncomp_rows(src[ss].R, T - 1));
            const int is = idx_slot(y.idxl);
            if (!picks[is]) {
                CKD(alloc(&picks[is], T * ITOPK));
                if (y.idxl < first) {  // the index source runs on an earlier card: synthetic picks, sorted rows
                    picks_synth[is] = true;
                    std::vector<int> hp(T * ITOPK);
                    for (int t = 0; t < T; ++t) {
                        const int n = ncomp_rows(src[ss].R, t);
                        const int k = std::min(ITOPK, n);
                        for (int j = 0; j < k; ++j) hp[t * ITOPK + j] = (int) ((long long) j * n / k);
                    }
                    CK(cudaMemcpy(picks[is], hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
                }
            }
        }
    }
    // candidate blocks (layer 20 computes them; layers 24-36 use them when ceil(n/8) > 2048)
    {
        const int n20 = (p0 + T) / 1;
        nb_max = (n20 + 7) / 8 + 1;
        CKD(alloc(&cand, T * CANDK));
        bool need = false;
        for (auto& y : lay) if (y.la >= 24 && y.is_idx) need = true;
        if (need && first > 20) {
            cand_synth = true;
            std::vector<int> hc(T * CANDK);
            for (int t = 0; t < T; ++t) {
                const int nb = (ncomp_rows(1, t) + 7) / 8;
                for (int j = 0; j < CANDK; ++j) hc[t * CANDK + j] = (int) ((long long) j * nb / CANDK);
            }
            CK(cudaMemcpy(cand, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice));
        }
    }
    sstride = std::max(nmax_rows, CANDK * 8) + 64;
    CKD(alloc(&h, T * 4 * D)); CKD(alloc(&h0, T * 4 * D));
    k_fill_f32<<<256, 256, 0, s>>>(h, (size_t) T * 4 * D, 0.f, 1.f, nsd());
    CK(cudaMemcpyAsync(h0, h, (size_t) T * 4 * D * 4, cudaMemcpyDeviceToDevice, s));
    {
        std::vector<float> mi(T * MIXS, 0.f);
        for (int t = 0; t < T; ++t) mi[t * MIXS] = 1.f;  // pre = [1, 0, 0, 0]
        CKD(alloc(&mix_init, T * MIXS));
        CK(cudaMemcpy(mix_init, mi.data(), mi.size() * 4, cudaMemcpyHostToDevice));
    }
    CKD(alloc(&xm, T * D)); CKD(alloc(&rx, TMAX)); CKD(alloc(&qa, T * QL)); CKD(alloc(&qr, T * QL)); CKD(alloc(&kvr, T * KVD));
    CKD(alloc(&ckr, T * KVD)); CKD(alloc(&cgr, T * KVD)); CKD(alloc(&iwr, T * IH)); CKD(alloc(&iw, T * IH));
    CKD(alloc(&q, (size_t) T * QB)); CKD(alloc(&iq, T * IH * IHD));
    CKD(alloc(&scores, (size_t) T * sstride)); CKD(alloc(&bmax, (size_t) T * nb_max));
    CKD(alloc(&part, (size_t) T * ATT_NCH * NH * PST));
    CKD(alloc(&o, (size_t) OG * T * 8 * HD)); CKD(alloc(&oa, (size_t) OG * T * OL)); CKD(alloc(&oa2, (size_t) T * OG * OL)); CKD(alloc(&ao, T * D));
    CKD(alloc(&xn, T * D)); CKD(alloc(&logits, RT_KS * T * NE)); CKD(alloc(&rw, T * KE)); CKD(alloc(&picks_e, T * KE));
    CKD(alloc(&shg, T * FF)); CKD(alloc(&shu, T * FF)); CKD(alloc(&shh, T * FF));
    CKD(alloc(&egu, (size_t) T * KE * 2 * FF)); CKD(alloc(&eh, (size_t) T * KE * FF)); CKD(alloc(&dout, (size_t) T * KE * D)); CKD(alloc(&sh, T * D));
    if (getenv("DSRS_CHAIN_SENTINEL")) CK(cudaMemsetAsync(scores, 0xFF, (size_t) T * sstride * 4, s));  // NaN sentinel: the probe counts the slots a window really scored
    CK(cudaMemsetAsync(dout, 0, (size_t) T * KE * D * 4, s)); CK(cudaMemsetAsync(sh, 0, T * D * 4, s)); CK(cudaMemsetAsync(rw, 0, T * KE * 4, s));
    CKD(alloc(&eg_e, T * EG_DIM)); CKD(alloc(&eg_kv, (size_t) T * EG_OUT)); CKD(alloc(&eg_gate, T * 4));
    CKD(alloc(&eg_rows, (size_t) T * 24 * EG_ROWB));
    k_fill_bytes<<<16, 256, 0, s>>>(eg_rows, (size_t) T * 24 * EG_ROWB, nsd());
    k_fix<<<16, 256, 0, s>>>(eg_rows, (size_t) T * 24 * 8, 18, 0, 0, 0, 8, 4, nsd());
    CKD(alloc(&hc_part, HC_GRID * TMAX * 32));
    CKD(alloc(&thr, TMAX * 4 * 2)); CKD(alloc(&cnt, TMAX * 2 * 2)); CKD(alloc(&diag, 4));
    CKD(alloc(&hist, TMAX * HBINS * 2)); CKD(alloc(&counters, 64)); CKD(alloc(&cbuf, (size_t) TMAX * SEL_CAP));
    CK(cudaMemsetAsync(thr, 0, TMAX * 8 * 4, s)); CK(cudaMemsetAsync(cnt, 0, TMAX * 4 * 4, s)); CK(cudaMemsetAsync(diag, 0, 16, s));
    CK(cudaMemsetAsync(hist, 0, TMAX * HBINS * 2 * 4, s)); CK(cudaMemsetAsync(counters, 0, 64 * 4, s));
    for (int i = 0; i < 8; ++i) if (picks[i] && !picks_synth[i]) CK(cudaMemsetAsync(picks[i], 0, T * ITOPK * 4, s));
    {
        const int sm_score = (TMAX * IH * 132 + 8 * 4 * IHD) * 4 + TMAX * HBINS * 4;
        CK(cudaFuncSetAttribute(k_iscore, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_score));
        CK(cudaFuncSetAttribute(k_hist, cudaFuncAttributeMaxDynamicSharedMemorySize, TMAX * HBINS * 4));
    }
    CK(cudaStreamSynchronize(s));
    // accounting pass
    counting = true;
    b_prod = b_small = b_kv = b_exp = 0;
    launches_total = launches_prod = 0;
    CKD(record(s, 0));
    counting = false;
    return 0;
}

int32_t Stage::rec_layer(cudaStream_t st, int li, bool prod, bool small) {
    Layer& y = lay[li];
    cur_layer = li;
    const Layer* prev = li > 0 ? &lay[li - 1] : nullptr;
    unsigned* ctr = counters;
    auto chk = [&]() -> int32_t { if (!counting) CK(cudaGetLastError()); return 0; };
    DscGemvJob jobs[DSC_MAX_JOBS];
    // ---- Engram (layers 1, 14): rows -> e (small), W_ekv (product), gate partials + apply inside the HC kernels
    if (y.engram) {
        if (small) {
            small_launch();
            if (!counting) launch(k_eg_dequant, dim3((T * EG_DIM + 255) / 256), dim3(256), 0, st, eg_rows, eg_e, T);
            CKD(chk());
        }
        if (prod) {
            jobs[0] = {y.egw, eg_e, eg_kv};
            CKD(gemv(DSC_Q5_K, jobs, 1, EG_OUT, EG_DIM, T, st));
        }
    }
    // ---- attention-side HC (with the previous layer's FFN post + MoE combine)
    if (small) {
        HcArgs a{};
        a.h = h; a.T = T; a.part = hc_part; a.counter = ctr + 0;
        if (prev) { a.post = 2; a.y = sh; a.dout = dout; a.rw = rw; a.pmix = prev->mix_f; }
        if (y.engram) {
            a.eg = 1; a.eg_kv = eg_kv; a.eg_w = y.eg_gw; a.eg_gate = eg_gate;
            small_launch();
            if (!counting) launch(k_hc, dim3(HC_GRID), dim3(HC_THREADS), 0, st, a);
            CKD(chk());
            a = HcArgs{};
            a.h = h; a.T = T; a.part = hc_part; a.counter = ctr + 0;
            a.eg = 2; a.eg_kv = eg_kv; a.eg_gate = eg_gate;
            b_small += counting ? 4.0 * D * 4 : 0;
        }
        a.mix = 1; a.fn = y.ha_fn; a.scale = y.ha_sc; a.base = y.ha_base; a.plag = prev ? prev->mix_f : mix_init;
        a.mix_out = y.mix_a; a.xm = xm; a.rx = rx;
        small_launch();
        if (!counting) launch(k_hc, dim3(HC_GRID), dim3(HC_THREADS), 0, st, a);
        CKD(chk());
        if (counting) b_small += 24.0 * 4 * D * 4;
    }
    // ---- x projections (Q8_0 q_a, kv; BF16 compressor and indexer proj) + epilogue
    {
        XArgs a{};
        a.T = T; a.xm = xm; a.rx = rx; a.norm = y.attn_norm; a.counter = ctr + 1;
        a.seg[0] = {y.qa, qa, 8, QL};
        a.seg[1] = {y.kv, kvr, 8, KVD};
        a.nseg = 2;
        a.ckv_seg = a.cg_seg = a.iw_seg = -1;
        if (small) {
            if (y.is_src) { a.ckv_seg = a.nseg; a.seg[a.nseg++] = {y.ckv, ckr, 30, KVD}; }
            if (y.is_src && y.la != 20) { a.cg_seg = a.nseg; a.seg[a.nseg++] = {y.cg, cgr, 30, KVD}; }
            if (y.is_idx) { a.iw_seg = a.nseg; a.seg[a.nseg++] = {y.iproj, iwr, 30, IH}; }
            a.epi = 1;
            a.qnorm = y.qnorm; a.qr = qr; a.kvnorm = y.kvnorm; a.ring = y.ring; a.freq = y.R ? fcomp : fwin; a.p0 = p0;
            if (y.is_src) {
                Src& z = src[src_slot(y.la)];
                a.comp_R = z.R; a.cst = z.cst; a.cnorm = y.cnorm; a.comp = z.comp; a.keys = z.keys; a.wik = y.wik; a.knorm = y.knorm; a.fcomp = fcomp;
            }
            a.iw = iw;
        }
        if (prod || small) {
            a.total_rows = 0;
            for (int i = 0; i < a.nseg; ++i) a.total_rows += a.seg[i].rows;
            if (counting) {
                launches_total++; launches_layer[li]++;
                if (!small) launches_prod++;
                b_prod += (double) mat_bytes(8, QL, D) + (double) mat_bytes(8, KVD, D);
                for (int i = 2; i < a.nseg; ++i) b_small += (double) a.seg[i].rows * D * 2;
                if (y.is_src) b_small += (double) IHD * KVD * 2;
            } else {
                launch(k_xproj, dim3((a.total_rows + 7) / 8), dim3(256), T * D * 4, st, a);
                CKD(chk());
            }
        }
    }
    // ---- q_b (Q5_K)
    if (prod) { jobs[0] = {y.qb, qr, q}; CKD(gemv(DSC_Q5_K, jobs, 1, QB, QL, T, st)); }
    // ---- indexer at index-source layers
    int kpick[TMAX] = {0, 0};
    const int* att_picks = nullptr;
    const uint8_t* comp_rows = nullptr;
    if (y.R) {
        const Src& z = src[src_slot(y.src)];
        comp_rows = z.comp;
        bool dense = true;
        for (int t = 0; t < T; ++t) { const int n = ncomp_rows(z.R, t); kpick[t] = std::min(ITOPK, n); if (n > ITOPK) dense = false; }
        att_picks = dense ? nullptr : picks[idx_slot(y.idxl)];
        if (y.is_idx && small && !dense) {
            small_launch();
            if (!counting) launch(k_iq, dim3(IH * IHD / 32), dim3(256), 0, st, y.iqw, qr, iq, T, p0, fcomp);
            CKD(chk());
            if (counting) b_small += (double) IH * IHD * QL * 2;
            int n[TMAX] = {0, 0};
            for (int t = 0; t < T; ++t) n[t] = ncomp_rows(z.R, t);
            const bool restrict_ = y.la >= 24 && (n[0] + 7) / 8 > CANDK;
            const bool make_cand = y.la == 20 && (n[0] + 7) / 8 > CANDK;
            ScArgs sa{};
            sa.iq = iq; sa.iw = iw; sa.keys = z.keys; sa.T = T;
            for (int t = 0; t < TMAX; ++t) sa.n[t] = t < T ? n[t] : 0;
            sa.cand = restrict_ ? cand : nullptr; sa.cstride = CANDK;
            for (int t = 0; t < TMAX; ++t) sa.nslots[t] = t < T ? (restrict_ ? CANDK * 8 : n[t]) : 0;
            sa.nslot_max = std::max(sa.nslots[0], sa.nslots[T - 1]);
            sa.scores = scores; sa.sstride = sstride;
            sa.bmax = make_cand ? bmax : nullptr; sa.nb = nb_max;
            sa.hist = hist; sa.k = ITOPK; sa.thr = thr; sa.counter = ctr + 2;
            sa.gpw = std::min(8, std::max(2, 2 * ((sa.nslot_max + 2 * 170 * 64 - 1) / (2 * 170 * 64))));
            small_launch();
            if (!counting) {
                const int smb = (T * IH * 132 + 8 * 4 * IHD) * 4 + T * HBINS * 4;
                launch(k_iscore, dim3((sa.nslot_max + 32 * sa.gpw - 1) / (32 * sa.gpw)), dim3(256), smb, st, sa);
            }
            CKD(chk());
            if (counting) b_kv += (double) KEY_ROW * sa.nslot_max * (restrict_ ? T : 1);
            SeArgs se{};
            se.v = scores; se.stride = sstride; se.T = T;
            for (int t = 0; t < TMAX; ++t) se.nslots[t] = sa.nslots[t];
            se.cand = sa.cand; se.cstride = CANDK; se.thr = thr; se.picks = picks[idx_slot(y.la)]; se.kstride = ITOPK;
            se.cnt = cnt; se.cbuf = cbuf; se.hist = hist; se.counter = ctr + 3; se.diag = diag;
            small_launch();
            if (!counting) launch(k_select, dim3((sa.nslot_max + 1023) / 1024), dim3(256), 0, st, se);
            CKD(chk());
            if (make_cand) {
                HiArgs hi{};
                hi.v = bmax; hi.stride = nb_max; hi.T = T;
                for (int t = 0; t < TMAX; ++t) hi.n[t] = t < T ? (n[t] + 7) / 8 : 0;
                hi.hist = hist + TMAX * HBINS; hi.k = CANDK; hi.thr = thr + TMAX * 4; hi.counter = ctr + 4;
                small_launch();
                if (!counting) launch(k_hist, dim3((hi.n[T - 1] + 1023) / 1024), dim3(256), T * HBINS * 4, st, hi);
                CKD(chk());
                SeArgs s2{};
                s2.v = bmax; s2.stride = nb_max; s2.T = T;
                for (int t = 0; t < TMAX; ++t) s2.nslots[t] = hi.n[t];
                s2.cand = nullptr; s2.thr = thr + TMAX * 4; s2.picks = cand; s2.kstride = CANDK;
                s2.cnt = cnt + TMAX * 2; s2.cbuf = cbuf; s2.hist = hist + TMAX * HBINS; s2.counter = ctr + 5; s2.diag = diag;
                small_launch();
                if (!counting) launch(k_select, dim3((hi.n[T - 1] + 1023) / 1024), dim3(256), 0, st, s2);
                CKD(chk());
            }
        }
    }
    // ---- attention core
    if (small) {
        AtArgs a{};
        a.q = q; a.ring = y.ring; a.comp = comp_rows; a.picks = att_picks; a.kstride = ITOPK; a.p0 = p0; a.T = T;
        a.ncomp[0] = kpick[0]; a.ncomp[1] = kpick[1]; a.freq = y.R ? fcomp : fwin; a.part = part;
        small_launch();
        if (!counting) launch(k_attn, dim3(dim3(ATT_NCH, NH / ATT_HG, T)), dim3(256), 0, st, a);
        CKD(chk());
        AcArgs c{};
        c.part = part; c.sinks = y.sinks; c.p0 = p0; c.T = T; c.ncomp[0] = kpick[0]; c.ncomp[1] = kpick[1]; c.freq = a.freq; c.o = o;
        small_launch();
        if (!counting) launch(k_attn_comb, dim3(dim3(NH, T)), dim3(128), 0, st, c);
        CKD(chk());
        if (counting)
            for (int t = 0; t < T; ++t) b_kv += (double) std::min(WIN, p0 + t + 1) * RING_ROW + (double) kpick[t] * COMP_ROW;
    }
    // ---- output LoRA (Q5_K, 8 groups) and output (Q5_K)
    if (prod) {
        for (int g = 0; g < OG; ++g) jobs[g] = {(const uint8_t*) y.woa + (size_t) g * OL * mat_bytes(DSC_Q5_K, 1, 8 * HD), o + (size_t) g * T * 8 * HD, oa + (size_t) g * T * OL};
        CKD(gemv(DSC_Q5_K, jobs, OG, OL, 8 * HD, T, st));
    }
    if (small && T > 1) {
        small_launch();
        if (!counting) launch(k_permute, dim3((T * OG * OL + 255) / 256), dim3(256), 0, st, oa, oa2, T);
        CKD(chk());
    }
    if (prod) { jobs[0] = {y.wob, T > 1 ? oa2 : oa, ao}; CKD(gemv(DSC_Q5_K, jobs, 1, D, OG * OL, T, st)); }
    // ---- FFN-side HC (attention post)
    if (small) {
        HcArgs a{};
        a.h = h; a.T = T; a.part = hc_part; a.counter = ctr + 0;
        a.post = 1; a.y = ao; a.pmix = y.mix_a;
        a.mix = 1; a.fn = y.hf_fn; a.scale = y.hf_sc; a.base = y.hf_base; a.plag = y.mix_a;
        a.mix_out = y.mix_f; a.xm = xm; a.rx = rx;
        small_launch();
        if (!counting) launch(k_hc, dim3(HC_GRID), dim3(HC_THREADS), 0, st, a);
        CKD(chk());
        if (counting) b_small += 24.0 * 4 * D * 4;
        RtArgs r{};
        r.xm = xm; r.rx = rx; r.norm = y.ffn_norm; r.wg = y.wg; r.bias = y.bias; r.xn = xn; r.logits = logits; r.picks = picks_e; r.rw = rw; r.T = T; r.counter = ctr + 6;
        small_launch();
        if (!counting) launch(k_router, dim3(RT_GRID), dim3(32 * RT_ROWS), 0, st, r);
        CKD(chk());
        if (counting) b_small += (double) NE * D * 4;
    }
    // ---- shared expert + routed experts. The router's picks are computed but the expert pointers are fixed per row
    // (6 distinct experts per row and layer, chosen at create time): gemv.cu takes host pointers, a device-side
    // expert table is not built yet. Same bytes and same kernels.
    if (prod) {
        jobs[0] = {y.shg, xn, shg};
        jobs[1] = {y.shu, xn, shu};
        CKD(gemv(DSC_Q5_K, jobs, 2, FF, D, T, st));
        int nj = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < KE; ++r) {
                jobs[nj++] = {y.gate[t * KE + r], xn + t * D, egu + (size_t) ((t * KE + r) * 2) * FF};
                jobs[nj++] = {y.up[t * KE + r], xn + t * D, egu + (size_t) ((t * KE + r) * 2 + 1) * FF};
            }
        const double eb0 = b_prod;
        CKD(gemv(y.fgu, jobs, nj, FF, D, 1, st));
        if (counting) b_exp += b_prod - eb0;
    }
    if (small) {
        small_launch();
        if (!counting) launch(k_swiglu2, dim3((T * (1 + KE) * FF + 255) / 256), dim3(256), 0, st, shg, shu, egu, shh, eh, T);
        CKD(chk());
    }
    if (prod) {
        int nj = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < KE; ++r) jobs[nj++] = {y.down[t * KE + r], eh + (size_t) (t * KE + r) * FF, dout + (size_t) (t * KE + r) * D};
        const double eb0 = b_prod;
        CKD(gemv(y.fdn, jobs, nj, D, FF, 1, st));
        if (counting) b_exp += b_prod - eb0;
        jobs[0] = {y.shd, shh, sh};
        CKD(gemv(DSC_Q5_K, jobs, 1, D, FF, T, st));
    }
    return 0;
}

int32_t Stage::record(cudaStream_t st, int what) {
    const bool prod = what != 2, small = what != 1;
    for (int li = 0; li < L; ++li) CKD(rec_layer(st, li, prod, small));
    if (small) {  // FFN post of the last layer: the hidden state that leaves the stage
        HcArgs a{};
        a.h = h; a.T = T; a.post = 2; a.y = sh; a.dout = dout; a.rw = rw; a.pmix = lay[L - 1].mix_f; a.part = hc_part; a.counter = counters;
        small_launch();
        if (!counting) { launch(k_hc, dim3(HC_GRID), dim3(HC_THREADS), 0, st, a); CK(cudaGetLastError()); }
    }
    return 0;
}

int32_t graph_of(Stage* S, int what, cudaGraphExec_t* out) {
    if (S->gexec[what]) { *out = S->gexec[what]; return 0; }
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(S->s, cudaStreamCaptureModeThreadLocal));
    const int32_t rc = S->record(S->s, what);
    cudaError_t ce = cudaStreamEndCapture(S->s, &g);
    if (rc) return rc;
    CK(ce);
    CK(cudaGraphInstantiate(&S->gexec[what], g, 0));
    CK(cudaGraphDestroy(g));
    *out = S->gexec[what];
    return 0;
}

struct Ev {
    cudaEvent_t a = nullptr, b = nullptr;
    ~Ev() { if (a) cudaEventDestroy(a); if (b) cudaEventDestroy(b); }
};
}  // namespace

extern "C" int32_t dsc_chain_create(const DscChainCfg* cfg, void** out) {
    if (!cfg || !out) return dsc_fail_(cudaErrorInvalidValue, "dsc_chain_create: null");
    Stage* S = new Stage();
    const int32_t rc = S->create(*cfg);
    if (rc) { delete S; return rc; }
    *out = S;
    return 0;
}

extern "C" int32_t dsc_chain_destroy(void* st) {
    delete (Stage*) st;
    return 0;
}

extern "C" int32_t dsc_chain_info(void* st, DscChainInfo* out) {
    Stage* S = (Stage*) st;
    memset(out, 0, sizeof *out);
    out->launches_total = S->launches_total;
    out->launches_products = S->launches_prod;
    out->launches_small = S->launches_total - S->launches_prod;
    for (int i = 0; i < DSC_CHAIN_MAX_LAYERS; ++i) out->launches_layer[i] = S->launches_layer[i];
    out->bytes_products = S->b_prod;
    out->bytes_small_weights = S->b_small;
    out->bytes_kv = S->b_kv;
    out->bytes_expert = S->b_exp;
    for (int i = 0; i < 4; ++i) out->n_comp[i] = S->src[i].comp ? S->ncomp_rows(S->src[i].R, 0) : 0;
    int d = 0;
    CK(cudaMemcpy(&d, S->diag, 4, cudaMemcpyDeviceToHost));
    out->topk_overflow = d;
    return 0;
}

extern "C" int32_t dsc_chain_bench(void* st, int32_t what, int32_t mode, double period_ms, int32_t iters, double* out) {
    Stage* S = (Stage*) st;
    if (what < 0 || what > 2 || iters < 1) return dsc_fail_(cudaErrorInvalidValue, "dsc_chain_bench: args");
    cudaGraphExec_t ge = nullptr;
    if (mode == 0) CKD(graph_of(S, what, &ge));
    auto one = [&]() -> int32_t {
        if (mode == 0) { CK(cudaGraphLaunch(ge, S->s)); return 0; }
        return S->record(S->s, what);
    };
    Ev ev;
    CK(cudaEventCreate(&ev.a));
    CK(cudaEventCreate(&ev.b));
    for (int i = 0; i < 5; ++i) CKD(one());
    CK(cudaStreamSynchronize(S->s));
    if (period_ms <= 0) {
        CK(cudaEventRecord(ev.a, S->s));
        for (int i = 0; i < iters; ++i) CKD(one());
        CK(cudaEventRecord(ev.b, S->s));
        CK(cudaEventSynchronize(ev.b));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
        out[0] = ms / iters;
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        auto tick = std::chrono::steady_clock::now();
        const auto per = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(period_ms));
        for (int i = 0; i < iters; ++i) {
            tick += per;
            while (std::chrono::steady_clock::now() < tick) {}
            CK(cudaEventRecord(ev.a, S->s));
            CKD(one());
            CK(cudaEventRecord(ev.b, S->s));
            CK(cudaEventSynchronize(ev.b));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
            out[i] = ms;
        }
    }
    return 0;
}

extern "C" int32_t dsc_chain_run_once(void* st, int32_t mode, float* h_out, int32_t* picks_out) {
    Stage* S = (Stage*) st;
    CK(cudaMemcpyAsync(S->h, S->h0, (size_t) S->T * 4 * D * 4, cudaMemcpyDeviceToDevice, S->s));
    for (auto& z : S->src) if (z.cst) CK(cudaMemcpyAsync(z.cst, z.cst0, 4 * KVD * 4, cudaMemcpyDeviceToDevice, S->s));
    if (mode == 0) {
        cudaGraphExec_t ge;
        CKD(graph_of(S, 0, &ge));
        CK(cudaGraphLaunch(ge, S->s));
    } else {
        CKD(S->record(S->s, 0));
    }
    CK(cudaStreamSynchronize(S->s));
    CK(cudaMemcpy(h_out, S->h, (size_t) S->T * 4 * D * 4, cudaMemcpyDeviceToHost));
    if (picks_out) {
        int n = 0;
        for (int i = 0; i < 8; ++i)
            if (S->picks[i] && !S->picks_synth[i]) {
                CK(cudaMemcpy(picks_out + (size_t) n * S->T * ITOPK, S->picks[i], (size_t) S->T * ITOPK * 4, cudaMemcpyDeviceToHost));
                ++n;
            }
    }
    return 0;
}

// State probe (reviewer): copies the CURRENT hidden state (no reset) and counts non-finite values, the largest |value| and the
// top-k overflow flag. Used to show that the benchmark windows (which do not reset h) stay finite and on the normal paths.
extern "C" int32_t dsc_chain_probe(void* st, double* out4) {  // out4 has 8 doubles
    Stage* S = (Stage*) st;
    CK(cudaStreamSynchronize(S->s));
    const size_t n = (size_t) S->T * 4 * D;
    std::vector<float> hh(n);
    CK(cudaMemcpy(hh.data(), S->h, n * 4, cudaMemcpyDeviceToHost));
    double nonfin = 0, mx = 0, ss = 0;
    for (float v : hh) { if (!std::isfinite(v)) nonfin += 1; else { mx = std::max(mx, (double) fabsf(v)); ss += (double) v * v; } }
    int d = 0;
    CK(cudaMemcpy(&d, S->diag, 4, cudaMemcpyDeviceToHost));
    out4[0] = nonfin; out4[1] = mx; out4[2] = sqrt(ss / n); out4[3] = d;
    // what the last attention core and the last indexer scoring really covered (row t = 0)
    {
        std::vector<float> l1(ATT_NCH);
        for (int c = 0; c < ATT_NCH; ++c) CK(cudaMemcpy(&l1[c], S->part + ((size_t) c * NH + 0) * PST + 1, 4, cudaMemcpyDeviceToHost));
        int chunks = 0; for (float v : l1) if (v > 0.f) ++chunks;
        std::vector<float> sc(S->sstride);
        CK(cudaMemcpy(sc.data(), S->scores, (size_t) S->sstride * 4, cudaMemcpyDeviceToHost));
        int fin = 0; for (float v : sc) if (std::isfinite(v)) ++fin;
        std::vector<int> pk(ITOPK);
        int np = 0;
        for (int i = 0; i < 8; ++i) if (S->picks[i] && !S->picks_synth[i]) {
            CK(cudaMemcpy(pk.data(), S->picks[i], ITOPK * 4, cudaMemcpyDeviceToHost));
            np = 0; for (int j = 0; j < ITOPK; ++j) if (j == 0 || pk[j] > pk[j - 1]) ++np;
        }
        out4[4] = chunks; out4[5] = fin; out4[6] = np;
    }
    return 0;
}

extern "C" int32_t dsc_chain_launch_cost(int32_t n, int32_t mode, int32_t iters, double* out_ms) {
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraphExec_t ge = nullptr;
    if (mode == 0) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < n; ++i) k_empty<<<1, 32, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphDestroy(g));
    }
    auto one = [&]() {
        if (mode == 0) cudaGraphLaunch(ge, s);
        else for (int i = 0; i < n; ++i) k_empty<<<1, 32, 0, s>>>();
    };
    for (int i = 0; i < 3; ++i) one();
    CK(cudaStreamSynchronize(s));
    Ev ev;
    CK(cudaEventCreate(&ev.a));
    CK(cudaEventCreate(&ev.b));
    CK(cudaEventRecord(ev.a, s));
    for (int i = 0; i < iters; ++i) one();
    CK(cudaEventRecord(ev.b, s));
    CK(cudaEventSynchronize(ev.b));
    CK(cudaGetLastError());
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
    *out_ms = ms / iters / n;
    if (ge) cudaGraphExecDestroy(ge);
    cudaStreamDestroy(s);
    return 0;
}

// ---------------------------------------------------------------- single-step tests
namespace {
struct TBuf {
    std::vector<void*> p;
    ~TBuf() { for (void* q : p) cudaFree(q); }
    template <class T> T* up(const T* h, size_t n) {
        void* d = nullptr;
        if (cudaMalloc(&d, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) return nullptr;
        p.push_back(d);
        if (h) cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice);
        else cudaMemset(d, 0, n * sizeof(T));
        return (T*) d;
    }
};
}  // namespace

extern "C" int32_t dsc_chain_test_hc(int32_t t, float* h, const float* y, const float* pmix, const float* fn, const float* scale,
                                     const float* base, float* mix_out, float* xm, float* rx) {
    if (t < 1 || t > TMAX) return dsc_fail_(cudaErrorInvalidValue, "test_hc: t");
    TBuf b;
    HcArgs a{};
    a.h = b.up(h, (size_t) t * 4 * D); a.T = t; a.post = 1; a.y = b.up(y, (size_t) t * D); a.pmix = b.up(pmix, (size_t) t * MIXS);
    a.mix = 1; a.fn = b.up(fn, (size_t) 24 * 4 * D); a.scale = b.up(scale, 3); a.base = b.up(base, MIXS); a.plag = a.pmix;
    a.mix_out = b.up<float>(nullptr, (size_t) t * MIXS); a.xm = b.up<float>(nullptr, (size_t) t * D); a.rx = b.up<float>(nullptr, TMAX);
    a.part = b.up<float>(nullptr, HC_GRID * TMAX * 32); a.counter = b.up<unsigned>(nullptr, 1);
    k_hc<<<HC_GRID, HC_THREADS>>>(a);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, a.h, (size_t) t * 4 * D * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mix_out, a.mix_out, (size_t) t * MIXS * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(xm, a.xm, (size_t) t * D * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rx, a.rx, (size_t) t * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int32_t dsc_chain_test_router(int32_t t, const float* xm, const float* rx, const float* norm, const float* wg,
                                         const float* bias, float* xn, int32_t* picks, float* w) {
    if (t < 1 || t > TMAX) return dsc_fail_(cudaErrorInvalidValue, "test_router: t");
    TBuf b;
    RtArgs r{};
    r.xm = b.up(xm, (size_t) t * D); r.rx = b.up(rx, t); r.norm = b.up(norm, D); r.wg = b.up(wg, (size_t) NE * D); r.bias = b.up(bias, NE);
    r.xn = b.up<float>(nullptr, (size_t) t * D); r.logits = b.up<float>(nullptr, (size_t) RT_KS * t * NE); r.picks = b.up<int>(nullptr, t * KE);
    r.rw = b.up<float>(nullptr, t * KE); r.T = t; r.counter = b.up<unsigned>(nullptr, 1);
    k_router<<<RT_GRID, 32 * RT_ROWS>>>(r);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(xn, r.xn, (size_t) t * D * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(picks, r.picks, (size_t) t * KE * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(w, r.rw, (size_t) t * KE * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int32_t dsc_chain_test_swiglu(int32_t n, const float* g, const float* u, float* hh) {
    TBuf b;
    float *dg = b.up(g, n), *du = b.up(u, n), *dh = b.up<float>(nullptr, n);
    k_test_swiglu<<<(n + 255) / 256, 256>>>(n, dg, du, dh);
    CK(cudaGetLastError());
    CK(cudaMemcpy(hh, dh, (size_t) n * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int32_t dsc_chain_test_topk(int32_t n, int32_t k, const float* v, int32_t* picks, int32_t* overflow) {
    if (n < 1 || k < 1 || k > CANDK) return dsc_fail_(cudaErrorInvalidValue, "test_topk: n, k");
    TBuf b;
    HiArgs hi{};
    hi.v = b.up(v, n); hi.stride = n; hi.n[0] = n; hi.T = 1; hi.hist = b.up<unsigned>(nullptr, HBINS); hi.k = k;
    hi.thr = b.up<int>(nullptr, 8); hi.counter = b.up<unsigned>(nullptr, 2);
    CK(cudaFuncSetAttribute(k_hist, cudaFuncAttributeMaxDynamicSharedMemorySize, TMAX * HBINS * 4));
    k_hist<<<(n + 1023) / 1024, 256, HBINS * 4>>>(hi);
    CK(cudaGetLastError());
    SeArgs se{};
    se.v = hi.v; se.stride = n; se.nslots[0] = n; se.T = 1; se.thr = hi.thr; se.picks = b.up<int>(nullptr, CANDK); se.kstride = CANDK;
    se.cnt = b.up<int>(nullptr, 4); se.cbuf = b.up<uint2>(nullptr, SEL_CAP); se.hist = hi.hist; se.counter = hi.counter + 1; se.diag = b.up<int>(nullptr, 1);
    k_select<<<(n + 1023) / 1024, 256>>>(se);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(picks, se.picks, (size_t) std::min(k, n) * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(overflow, se.diag, 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int32_t dsc_chain_test_quant(int32_t kind, int32_t n, const float* in, float* out) {
    if (n % 32 || kind < 1 || kind > 3) return dsc_fail_(cudaErrorInvalidValue, "test_quant: kind, n");
    TBuf b;
    float *di = b.up(in, n), *dout_ = b.up<float>(nullptr, n);
    k_test_quant<<<n / 32, 32>>>(kind, di, dout_);
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, dout_, (size_t) n * 4, cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int32_t dsc_chain_test_rms(int32_t n, const float* v, const float* w, float* out) {
    if (n < 1 || n > 8192) return dsc_fail_(cudaErrorInvalidValue, "test_rms: n");
    TBuf b;
    float *dv = b.up(v, n), *dw = b.up(w, n), *dout_ = b.up<float>(nullptr, n);
    k_test_rms<<<1, 256>>>(n, dv, dw, dout_);
    CK(cudaGetLastError());
    CK(cudaMemcpy(out, dout_, (size_t) n * 4, cudaMemcpyDeviceToHost));
    return 0;
}
