// compressor and indexer (see comp.h). Written for correctness first: every step follows ds-ref (crates/ds-ref/src/model.rs
// attention() and indexer(), ops.rs) in the same order and with the same precision (f32 products summed per 64 values, the rest
// in f64), so the values that enter an FP4 rounding differ from the reference only by what the inputs differ. All results are
// the same from run to run: floating-point sums have a fixed order, only integer counters use atomics.
//
// Launches of one step: source layer: 2 products (1 at ratio 1) + k_comp. Index source: k_take_all, and when a row has more
// compressed rows than it may pick (or needs / obeys the candidate blocks): 2 products, k_iq, k_score, [k_bmax], dsp_select (9).
//
// dsp_step_fast, at the end, does the same in three launches.
#include "dsc.h"
#include "comp.h"
#include "trunk.h"
#include "pdl.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)

namespace {
constexpr int D = 5120, HD = 512, QL = 1280, RD = 64, NF = RD / 2;
constexpr int IH = 32, IHD = 128, IQ = IH * IHD, TM = DSP_TMAX;
static_assert(DSP_GRP_SLOTS >= 1 + TM, "a ratio-2 group and a full window must fit the ring of compressor inputs");
constexpr int F_F32 = 0, F_BF16 = 30;

// ---------------------------------------------------------------- small helpers (the same formulas as in layer.cu)
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// 2^ceil(log2 v) for v > 0, exact (ops.rs pow2_ceil).
__device__ __forceinline__ float pow2_ceil(float v) {
    int e;
    const float m = frexpf(v, &e);  // v = m 2^e, m in [0.5, 1)
    return m == 0.5f ? ldexpf(1.f, e - 1) : ldexpf(1.f, e);
}
// E4M3 round to nearest even with saturation at 448 (ops.rs e4m3_round).
__device__ __forceinline__ float e4m3(float x) {
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3)));
}
// Nearest value of the E2M1 grid 0 .5 1 1.5 2 3 4 6, a tie goes to the even code (ops.rs e2m1_round). NaN stays NaN, so that
// state nobody has written shows up in the result.
__device__ __forceinline__ float e2m1(float v) {
    const float a = fabsf(v);
    if (a != a) return v;
    const float r = a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f : a < 1.75f ? 1.5f : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
    return copysignf(r, v);
}
__device__ __forceinline__ float clamp6(float v) { return v < -6.f ? -6.f : v > 6.f ? 6.f : v; }
// FP4 with a power-of-two scale per 32 values, one value per lane (ops.rs fp4_round_pow2).
__device__ __forceinline__ float fp4_pow2_lane(float v) {
    const float am = fmaxf(warp_max(fabsf(v)), 6.f * 1.17549435e-38f);  // 6 * 2^-126
    const float s = pow2_ceil(am / 6.f);
    return e2m1(clamp6(v / s)) * s;
}
// Rotate the pair (a, b) by pos * f: f32 angle, sin / cos in f64 (ops.rs rope_tail).
__device__ __forceinline__ void rope_pair(float& a, float& b, int pos, float f) {
    const float ang = (float) pos * f;
    double s, c;
    sincos((double) ang, &s, &c);
    const double x = a, y = b;
    a = (float) (x * c - y * s);
    b = (float) (x * s + y * c);
}

// ---------------------------------------------------------------- products, arithmetic of ds-ref mat.rs dot()
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
// p + w * x with two roundings, never contracted to a fused multiply-add
__device__ __forceinline__ float mac(float p, float w, float x) { return __fadd_rn(p, __fmul_rn(w, x)); }

// 64 products (values off .. off + 63 of w): 8 f32 sums over every eighth value, then their sum in order.
template <int FMT>
__device__ __forceinline__ float dot64(const void* __restrict__ w, size_t off, const float* __restrict__ x) {
    float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 x0 = ((const float4*) x)[2 * i], x1 = ((const float4*) x)[2 * i + 1];
        if (FMT == F_BF16) {
            const uint4 v = ((const uint4*) ((const uint16_t*) w + off))[i];
            p[0] = mac(p[0], bf_lo(v.x), x0.x); p[1] = mac(p[1], bf_hi(v.x), x0.y);
            p[2] = mac(p[2], bf_lo(v.y), x0.z); p[3] = mac(p[3], bf_hi(v.y), x0.w);
            p[4] = mac(p[4], bf_lo(v.z), x1.x); p[5] = mac(p[5], bf_hi(v.z), x1.y);
            p[6] = mac(p[6], bf_lo(v.w), x1.z); p[7] = mac(p[7], bf_hi(v.w), x1.w);
        } else {
            const float4 a = ((const float4*) ((const float*) w + off))[2 * i], b = ((const float4*) ((const float*) w + off))[2 * i + 1];
            p[0] = mac(p[0], a.x, x0.x); p[1] = mac(p[1], a.y, x0.y); p[2] = mac(p[2], a.z, x0.z); p[3] = mac(p[3], a.w, x0.w);
            p[4] = mac(p[4], b.x, x1.x); p[5] = mac(p[5], b.y, x1.y); p[6] = mac(p[6], b.z, x1.z); p[7] = mac(p[7], b.w, x1.w);
        }
    }
    float s = p[0];
#pragma unroll
    for (int l = 1; l < 8; ++l) s = __fadd_rn(s, p[l]);
    return s;
}

// y[t][r] = W[r] . x[t]; one warp per row, lane = every 32nd chunk of 64 values; the chunk sums are added in f64.
template <int FMT>
__global__ void k_mv64(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int T) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    double acc[TM] = {};
    for (int c = lane; c < k / 64; c += 32)
        for (int t = 0; t < T; ++t) acc[t] += (double) dot64<FMT>(w, (size_t) r * k + (size_t) c * 64, x + (size_t) t * k + c * 64);
    for (int t = 0; t < T; ++t) {
        const double s = warp_sum_d(acc[t]);
        if (lane == 0) y[(size_t) t * rows + r] = (float) s;
    }
}

int32_t mv(int fmt, const void* w, const float* x, float* y, int rows, int k, int T, cudaStream_t s) {
    if (k % 64 != 0 || T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsp matvec: k must be a multiple of 64, T 1 .. 8");
    const int grid = (rows + 7) / 8;
    if (fmt == F_BF16) k_mv64<F_BF16><<<grid, 256, 0, s>>>(w, x, y, rows, k, T);
    else if (fmt == F_F32) k_mv64<F_F32><<<grid, 256, 0, s>>>(w, x, y, rows, k, T);
    else return dsc_fail_(cudaErrorInvalidValue, "dsp matvec: weight format not supported (BF16 / F32)");
    CK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------- what a row at position pos has to do (ds-ref indexer())
struct RowPlan {
    int n;             // compressed rows it may see
    int nb;            // candidate blocks of those rows
    bool restricted;   // only rows inside the candidate blocks count
    bool make_cand;    // this layer makes the candidate blocks
    bool score;        // the scores are needed (otherwise: take all n rows)
};
__host__ __device__ __forceinline__ RowPlan row_plan(const DspLayer& a, int pos) {
    RowPlan p;
    p.n = (pos + 1) / a.ratio;
    p.nb = (p.n + a.cand_block - 1) / a.cand_block;
    const bool cand = p.nb > a.cand_blocks;
    p.restricted = a.cand_role == DSP_CAND_USE && cand;
    p.make_cand = a.cand_role == DSP_CAND_MAKE && cand;
    p.score = p.n > a.topk || p.restricted || p.make_cand;
    return p;
}

// ---------------------------------------------------------------- compressor + index key: grid T, block 512 (one thread per element)
// Row t stores its products in the ring; when it completes group g = pos / R: softmax over the R positions per element, norm,
// index key (product, norm, rope at g R, FP4 per 32), compressed row (rope at g R, FP4 per 16). The rows of the call read each
// other's products from ckr / cgr, never from the ring, so the T blocks do not depend on each other.
//
// src(gate, t, e): product e of row t with the kv (0) or gate (1) matrix.
//
// Doubles, as in the reference: a value that is rounded to 4 bits next must not fall on another side. But the GPU has few units for them and
// this is one block, so exp(x) for x <= 0 takes the terms from r^4 on as floats (relative error 1e-10), and one warp does the block's root.
__device__ __forceinline__ double exp_small(float x) {
    x = fmaxf(x, -60.f);
    const float n = rintf(x * 1.44269504f);
    const double r = fma((double) n, -0.69314718055994531, (double) x);
    const float f = (float) r, tail = fmaf(fmaf(fmaf(fmaf(fmaf(f, 1.f / 362880, 1.f / 40320), f, 1.f / 5040), f, 1.f / 720), f, 1.f / 120), f, 1.f / 24);
    const double p = fma(fma(fma(fma((double) tail, r, 1.0 / 6), r, 0.5), r, 1.0), r, 1.0);
    return __hiloint2double(__double2hiint(p) + ((int) n << 20), __double2loint(p));
}
// The sum of d * w over the warp, products and sums in two floats.
__device__ __forceinline__ float2 warp_dot(float d, float w) {
    float hi = __fmul_rn(d, w), lo = __fmaf_rn(d, w, -hi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float h = __shfl_xor_sync(~0u, hi, o), l = __shfl_xor_sync(~0u, lo, o);
        const float s = __fadd_rn(hi, h), v = __fsub_rn(s, hi);
        const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(h, v));  // s + e = hi + h exactly
        const float r = __fadd_rn(__fadd_rn(lo, l), e);
        hi = __fadd_rn(s, r);
        lo = __fsub_rn(r, __fsub_rn(hi, s));
    }
    return {hi, lo};
}
// 1 / sqrt(sum of x^2 over the block / n + eps).
__device__ __forceinline__ double block_norm(float x, int n, float eps, double* sm) {
    const int lane = threadIdx.x & 31;
    const float2 s = warp_dot(x, x);
    __syncthreads();
    if (lane == 0) sm[threadIdx.x >> 5] = (double) s.x + (double) s.y;
    __syncthreads();
    if (threadIdx.x < 32) {
        const double v = 1.0 / sqrt(warp_sum_d(lane < blockDim.x / 32 ? sm[lane] : 0.0) / n + (double) eps);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    return sm[0];
}
template <class Src>
__device__ __forceinline__ void compress(const DspLayer& a, const DslStep* st, int t, const Src& src) {
    __shared__ double smd[32];
    __shared__ float v[HD];
    __shared__ float part[IHD * 8];
    __shared__ float k[IHD];
    const int e = threadIdx.x, R = a.ratio;
    const DslRow rw = st->row[t];
    const int pos = rw.pos, p0 = pos - (t - rw.first);  // p0: position of the first row of this seat in the call
    float* const gkv = dsp_seat_grp(a.store.grp_kv, rw.seat);
    float* const ggate = dsp_seat_grp(a.store.grp_gate, rw.seat);
    const float own = src(0, t, e);
    dsp_grp_put(gkv, pos, e, own);
    if (R > 1) dsp_grp_put(ggate, pos, e, src(1, t, e));
    if ((pos + 1) % R != 0) return;
    const int g = pos / R;
    const auto at = [&](int gate, int s) {
        const int q = g * R + s;
        return q >= p0 ? src(gate, rw.first + q - p0, e) : dsp_grp(gate ? ggate : gkv, q, e);
    };
    float x;
    if (R == 1) {
        x = own;
    } else if (R == 2) {  // the larger weight is 1
        const float k0 = at(0, 0), k1 = at(0, 1), d = at(1, 0) - at(1, 1);
        const double w = exp_small(-fabsf(d)), den = 1.0 + w, sum = d >= 0.f ? fma((double) k1, w, (double) k0) : fma((double) k0, w, (double) k1);
        const double y = 1.f / (float) den, q = sum * y;
        x = (float) fma(q, fma(-den, y, 1.0), q);
    } else {
        float m = -INFINITY;
        for (int s = 0; s < R; ++s) m = fmaxf(m, at(1, s));
        double den = 0.0, acc = 0.0;
        for (int s = 0; s < R; ++s) {
            const double w = exp((double) (at(1, s) - m));
            den += w;
            acc += (double) at(0, s) * w;
        }
        x = (float) (acc / den);
    }
    const double r = block_norm(x, HD, a.eps, smd);
    v[e] = (float) ((double) x * r) * a.comp_norm[e];
    a.lat[(size_t) t * HD + e] = v[e];
    __syncthreads();
    if (a.ix_k) {
        for (int q = e; q < IHD * 8; q += HD) {  // q = (key row, chunk of 64)
            const size_t off = (size_t) (q >> 3) * HD + (q & 7) * 64;
            part[q] = a.fmt_ix_k == F_BF16 ? dot64<F_BF16>(a.ix_k, off, v + (q & 7) * 64) : dot64<F_F32>(a.ix_k, off, v + (q & 7) * 64);
        }
        __syncthreads();
        float kk = 0.f;
        if (e < IHD) {
            double acc = 0.0;
            for (int c = 0; c < 8; ++c) acc += (double) part[e * 8 + c];
            kk = (float) acc;
        }
        const double rk = block_norm(kk, IHD, a.eps, smd);
        if (e < IHD) k[e] = (float) ((double) kk * rk) * a.ix_k_norm[e];
        __syncthreads();
        if (e < NF) rope_pair(k[IHD - RD + 2 * e], k[IHD - RD + 2 * e + 1], g * R, a.freqs[e]);
        __syncthreads();
        uint8_t* const key = dsp_seat_keys(a.store, rw.seat) + (size_t) g * PK_KEY_ROW;
        if (e < IHD) pk_fp4p_store(k[e], e, key);
        pk_fp4p_pad(e, key);
    }
    if (e < NF) rope_pair(v[HD - RD + 2 * e], v[HD - RD + 2 * e + 1], g * R, a.freqs[e]);
    __syncthreads();
    pk_fp4_store(v[e], e, dsp_seat_rows(a.store, rw.seat) + (size_t) g * PK_FP4_ROW);
}
struct FromStep {
    const float *kv, *gate;
    __device__ __forceinline__ float operator()(int g, int t, int e) const { return (g ? gate : kv)[(size_t) t * HD + e]; }
};
__global__ void k_comp(DspLayer a, const DslStep* __restrict__ st) { compress(a, st, blockIdx.x, FromStep{a.ckr, a.cgr}); }

// ---------------------------------------------------------------- index query and head weights: grid (16, T), block 256
// One warp = 32 consecutive values = one FP4 block; rope on values 64 .. 127 of each head at the row's own position.
__global__ void k_iq(DspLayer a, const DslStep* __restrict__ st, double wscale) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, e = i % IHD;
    float v = a.iq_raw[(size_t) t * IQ + i];
    if (e >= IHD - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, v, 1);
        const bool odd = e & 1;
        float x = odd ? o : v, y = odd ? v : o;
        rope_pair(x, y, st->row[t].pos, a.freqs[(e - (IHD - RD)) >> 1]);
        v = odd ? y : x;
    }
    a.iq[(size_t) t * IQ + i] = fp4_pow2_lane(v);
    if (blockIdx.x == 0 && threadIdx.x < IH) a.iw[(size_t) t * IH + threadIdx.x] = (double) a.iw_raw[(size_t) t * IH + threadIdx.x] * wscale;
}

// ---------------------------------------------------------------- scores: grid (rows / 8, T), block 256: warp = row, lane = head
// score[g] = sum_h max(q_h . k_g, 0) * iw_h. The products of 32 values with one scale each are exact in f32 (E2M1 codes times
// powers of two: at most 13 bits), the four sums and the heads are added in f64.
__global__ void k_score(DspLayer a, const DslStep* __restrict__ st) {
    const int t = blockIdx.y, g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), h = threadIdx.x & 31;
    const RowPlan p = row_plan(a, st->row[t].pos);
    if (!p.score || g >= p.n) return;
    const uint8_t* const key = pk_key_row(dsp_seat_keys(a.store, st->row[t].seat), g);
    float* out = a.score + (size_t) t * a.store.max_rows + g;
    if (p.restricted && !dsp_cand(a.picks, t, g / a.cand_block)) {
        if (h == 0) *out = -INFINITY;
        return;
    }
    const float4* q = (const float4*) (a.iq + (size_t) (t * IH + h) * IHD);
    double dt = 0.0;
#pragma unroll
    for (int b = 0; b < IHD / 32; ++b) {
        const uint4 u = ((const uint4*) key)[b];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 x = q[b * 8 + j];
            const uint32_t c = w[j >> 1] >> (16 * (j & 1));
            s += x.x * pk_e2m1_value(c) + x.y * pk_e2m1_value(c >> 4) + x.z * pk_e2m1_value(c >> 8) + x.w * pk_e2m1_value(c >> 12);
        }
        dt += (double) (s * pk_ue8m0_value(key[PK_KEY_D / 2 + b]));
    }
    const double v = warp_sum_d((dt < 0.0 ? 0.0 : dt) * a.iw[(size_t) t * IH + h]);  // a NaN (key never written) stays NaN
    if (h == 0) *out = (float) v;
}

// ---------------------------------------------------------------- candidate blocks: block maxima (ops.rs candidate_rows), the block
// of the newest row counts as +inf. grid (blocks / 256, T), one thread per candidate block.
__global__ void k_bmax(DspLayer a, const DslStep* __restrict__ st) {
    const int t = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x, cb = a.cand_block;
    const RowPlan p = row_plan(a, st->row[t].pos);
    if (!p.make_cand || b >= p.nb) return;
    const float* s = a.score + (size_t) t * a.store.max_rows;
    float m = -INFINITY;
    for (int i = b * cb; i < (b + 1) * cb && i < p.n; ++i) m = fmaxf(m, s[i]);
    a.bmax[(size_t) t * a.picks.max_blocks + b] = b == (p.n - 1) / cb ? INFINITY : m;
}

// ---------------------------------------------------------------- the engine's shortcut: a row with n <= top-k takes all n rows
__global__ void k_take_all(DspLayer a, const DslStep* __restrict__ st) {
    const int t = blockIdx.x, i = threadIdx.x;
    const RowPlan p = row_plan(a, st->row[t].pos);
    if (p.score) return;  // dsp_select writes this row's list
    if (i < p.n) a.picks.idx[t * DSP_MAX_TOPK + i] = i;
    if (i == 0) a.picks.cnt[t] = p.n;
}

// ---------------------------------------------------------------- exact top-k selection
// The k-th largest value is found digit by digit (11 + 11 + 10 bits of an order-preserving integer key) from histograms; then a
// row is chosen when its key is larger, or equal and among the first `need` equal ones in row order. The write step places the
// chosen rows by prefix sums, so the list is sorted by row and does not depend on timing.
constexpr int BINS = 2048, SEL_CHUNK = 1024, SEL_PASSES = 3;
constexpr uint32_t KEY_NEG_INF = 0x007fffffu;  // okey(-inf): smaller than the key of every value that can be chosen
struct SelState {
    uint32_t key;   // leading digits of the k-th largest key, after the last pass the whole key
    int32_t need;   // how many of the rows that share these digits are still to be chosen
    int32_t all;    // 1 = there are no more than k candidates, take them all
    int32_t total;  // number of candidates
};
struct SelArgs {
    DspSelJob* j;      // device memory, written by k_sel_set or k_sel_jobs
    SelState* st;      // per job
    unsigned* hist;    // per job, BINS
    int *gt, *eq;      // per job, per chunk: rows above / at the threshold
    int cstride;
};
__device__ __forceinline__ uint32_t okey(float f) {  // increasing with f, -0 and +0 alike
    const uint32_t u = __float_as_uint(f == 0.f ? 0.f : f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ int sel_bits(int pass) { return pass < 2 ? 11 : 10; }
__device__ __forceinline__ int sel_shift(int pass) { return pass == 0 ? 21 : pass == 1 ? 10 : 0; }

struct SelHost {
    DspSelJob j[DSP_SEL_JOBS];
};
__global__ void k_sel_set(DspSelJob* __restrict__ dst, SelHost v) { dst[threadIdx.x] = v.j[threadIdx.x]; }  // grid 1, block DSP_SEL_JOBS
// The jobs of one step: 0 .. T - 1 the rows, T .. 2 T - 1 the candidate blocks. grid 1, block 2 T.
__global__ void k_sel_jobs(DspLayer a, const DslStep* __restrict__ st, DspSelJob* __restrict__ dst, int T) {
    const int j = threadIdx.x, t = j < T ? j : j - T;
    const RowPlan p = row_plan(a, st->row[t].pos);
    DspSelJob o = {nullptr, 0, 0, nullptr, nullptr, nullptr};
    if (j < T && p.score) o = {a.score + (size_t) t * a.store.max_rows, p.n, a.topk < p.n ? a.topk : p.n, a.picks.idx + t * DSP_MAX_TOPK, a.picks.cnt + t, nullptr};
    if (j >= T && p.make_cand) o = {a.bmax + (size_t) t * a.picks.max_blocks, p.nb, a.cand_blocks, nullptr, nullptr, a.picks.cand + (size_t) t * a.picks.max_blocks};
    dst[j] = o;
}
__global__ void k_sel_init(SelArgs a, int njobs) {  // grid 1, block 256
    for (int i = threadIdx.x; i < njobs * BINS; i += blockDim.x) a.hist[i] = 0;
    const int j = threadIdx.x;
    if (j < njobs) a.st[j] = SelState{0u, a.j[j].k, 0, 0};
}

// Histogram of digit `pass` over the values whose leading digits are still those of the threshold. grid (chunks, jobs), block 256.
__global__ void k_sel_hist(SelArgs a, int pass) {
    __shared__ unsigned h[BINS];
    const int j = blockIdx.y, c0 = blockIdx.x * SEL_CHUNK;
    const int n = a.j[j].n;
    if (c0 >= n) return;
    const SelState s = a.st[j];
    if (s.all) return;
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) h[b] = 0;
    __syncthreads();
    const int bits = sel_bits(pass), shift = sel_shift(pass), end = min(c0 + SEL_CHUNK, n);
    for (int i = c0 + threadIdx.x; i < end; i += blockDim.x) {
        const float f = a.j[j].v[i];
        if (!(f > -INFINITY)) continue;  // -inf and NaN
        const uint32_t key = okey(f);
        if (pass > 0 && (key >> (shift + bits)) != s.key) continue;
        atomicAdd(&h[(key >> shift) & ((1u << bits) - 1)], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        if (h[b]) atomicAdd(&a.hist[(size_t) j * BINS + b], h[b]);
}

// Find the digit of the k-th largest key; clears the histogram for the next pass. grid jobs, block 256: thread i holds the 8 bins
// 2047 - 8 i .. 2040 - 8 i, so the prefix sum runs from the largest digit down.
__global__ void k_sel_step(SelArgs a, int pass) {
    __shared__ int ws[8];
    const int j = blockIdx.x, i = threadIdx.x, lane = i & 31, w = i >> 5;
    if (a.j[j].n <= 0) return;
    const SelState s = a.st[j];
    unsigned* h = a.hist + (size_t) j * BINS + (BINS - 8 - 8 * i);
    int c8[8], c = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        c8[q] = (int) h[7 - q];
        c += c8[q];
        h[7 - q] = 0;
    }
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) ws[w] = inc;
    __syncthreads();
    int before = 0, total = 0;
    for (int q = 0; q < 8; ++q) {
        if (q < w) before += ws[q];
        total += ws[q];
    }
    inc += before;
    __syncthreads();
    if (s.all) return;
    if (pass == 0 && total <= s.need) {
        if (i == 0) a.st[j] = SelState{0u, 0, 1, total};
        return;
    }
    int cum = inc - c;
    if (cum < s.need && s.need <= inc) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (cum < s.need && s.need <= cum + c8[q])
                a.st[j] = SelState{(s.key << sel_bits(pass)) | (uint32_t) (BINS - 1 - 8 * i - q), s.need - cum, 0, pass == 0 ? total : s.total};
            cum += c8[q];
        }
    }
}

// Rows above and at the threshold per chunk. grid (chunks, jobs), block 256.
__global__ void k_sel_count(SelArgs a) {
    __shared__ int sg, se;
    const int j = blockIdx.y, c = blockIdx.x, n = a.j[j].n;
    if (c * SEL_CHUNK >= n) return;
    const SelState s = a.st[j];
    const uint32_t th = s.all ? KEY_NEG_INF : s.key;
    if (threadIdx.x == 0) sg = se = 0;
    int ng = 0, ne = 0;
    for (int i = c * SEL_CHUNK + threadIdx.x; i < min((c + 1) * SEL_CHUNK, n); i += blockDim.x) {
        const float f = a.j[j].v[i];
        if (!(f > -INFINITY)) continue;
        const uint32_t key = okey(f);
        ng += key > th;
        ne += key == th;
    }
    __syncthreads();
    atomicAdd(&sg, ng);
    atomicAdd(&se, ne);
    __syncthreads();
    if (threadIdx.x == 0) {
        a.gt[(size_t) j * a.cstride + c] = sg;
        a.eq[(size_t) j * a.cstride + c] = se;
    }
}

// Write the chosen rows (list in row order and / or flags). grid (chunks, jobs), block 256.
__global__ void k_sel_write(SelArgs a) {
    __shared__ int sg, se, weq[8], wsel[8];
    const int j = blockIdx.y, c = blockIdx.x, i = threadIdx.x, lane = i & 31, w = i >> 5;
    const DspSelJob jb = a.j[j];
    if (c * SEL_CHUNK >= jb.n) return;
    const SelState s = a.st[j];
    const uint32_t th = s.all ? KEY_NEG_INF : s.key;
    const int need = s.all ? 0 : s.need;
    if (c == 0 && i == 0 && jb.cnt) *jb.cnt = s.all ? s.total : jb.k;
    if (i == 0) sg = se = 0;
    int g = 0, q = 0;
    for (int x = i; x < c; x += blockDim.x) {
        g += a.gt[(size_t) j * a.cstride + x];
        q += a.eq[(size_t) j * a.cstride + x];
    }
    __syncthreads();
    atomicAdd(&sg, g);
    atomicAdd(&se, q);
    __syncthreads();
    int eq_before = se, out = sg + min(se, need);
    __syncthreads();
    const unsigned below = (1u << lane) - 1;
    for (int o = 0; o < SEL_CHUNK; o += 256) {
        const int r = c * SEL_CHUNK + o + i;
        const float f = r < jb.n ? jb.v[r] : -INFINITY;
        const uint32_t key = f > -INFINITY ? okey(f) : 0u;
        const bool eq = key == th;
        const unsigned me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) weq[w] = __popc(me);
        __syncthreads();
        int rank = eq_before + __popc(me & below);
        for (int x = 0; x < w; ++x) rank += weq[x];
        const bool sel = key > th || (eq && rank < need);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) wsel[w] = __popc(ms);
        for (int x = 0; x < 8; ++x) eq_before += weq[x];
        __syncthreads();
        int at = out + __popc(ms & below);
        for (int x = 0; x < 8; ++x) {
            if (x < w) at += wsel[x];
            out += wsel[x];
        }
        if (sel && jb.idx) jb.idx[at] = r;
        if (jb.flag && r < jb.n) jb.flag[r] = sel ? 1 : 0;
        __syncthreads();
    }
}

int sel_chunks(int n) { return (n + SEL_CHUNK - 1) / SEL_CHUNK; }

// ================================================================ the fast step: k_prep (compressed rows, their keys, queries), k_rank
// (scores), k_choose (the choice). A row's numbers do not depend on the other rows of the call.
//
// Query and key values are FP4: 0 .5 1 1.5 2 3 4 6 with a sign, so twice the value fits a byte, and the products of 32 values are an exact
// integer times the scales of the two groups. Row t's query lies as such bytes in the simple step's iq_raw, with the scales of its groups
// behind them (times 1/4, for the two doublings), and its head weights in iw_raw.
constexpr int QB = 32, NQ = IQ / QB;              // rows of the query matrix a block of k_prep does: one group; groups of a query
constexpr int CB = 8;                             // rows of a candidate block
__device__ __forceinline__ int8_t* q_codes(const DspLayer& a, int t) { return (int8_t*) (a.iq_raw + (size_t) t * IQ); }
__device__ __forceinline__ float* q_scales(const DspLayer& a, int t) { return a.iq_raw + (size_t) t * IQ + IQ / 4; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}
// row_scale of trunk.cu: 1 / rms of row t of x, for all lanes of a warp.
__device__ __forceinline__ float row_scale(const float* sq, int t, float eps) {
    float p[TRK_BLOCKS / 32];
#pragma unroll
    for (int q = 0; q < TRK_BLOCKS / 32; ++q) p[q] = sq[t * TRK_BLOCKS + 32 * q + (threadIdx.x & 31)];
    float s = p[0];
#pragma unroll
    for (int q = 1; q < TRK_BLOCKS / 32; ++q) s += p[q];
    return 1.f / sqrtf(warp_sum(s) / D + eps);
}
struct FromParts {
    const DspParts& in;
    const float* scale;  // of every row
    __device__ __forceinline__ float operator()(int g, int t, int e) const {
        const float* p = in.part + (size_t) t * 4 * in.rows + (g ? in.at_gate : in.at_kv) + e;
        return (p[0] + p[in.rows] + p[2 * in.rows] + p[3 * in.rows]) * scale[t];
    }
};

// Group b of the queries: 32 rows of the matrix (two a warp), rope on the upper half of a head, FP4.
template <int TT>
__device__ __forceinline__ void make_query(const DspLayer& a, const DspParts& in, const float* qr, int T) {
    __shared__ __align__(16) float xs[TT][QL];
    __shared__ float y[TT][QB];
    constexpr int NW = QL / 256, NX = (TT * QL / 4 + 511) / 512;
    const int b = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const uint4* m = (const uint4*) ((const uint16_t*) a.ix_q_b + (size_t) (b * QB + 2 * w) * QL) + lane;
    uint4 u[2][NW];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int j = 0; j < NW; ++j) u[r][j] = __ldg(m + r * (QL / 8) + 32 * j);
    after_previous();
    float4 v[NX];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
        const int i = threadIdx.x + 512 * j;
        if (i < T * QL / 4) v[j] = ((const float4*) qr)[i];
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
        const int i = threadIdx.x + 512 * j;
        if (i < T * QL / 4) ((float4*) xs)[i] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const uint4 c = u[r][j];
            const float f[8] = {bf_lo(c.x), bf_hi(c.x), bf_lo(c.y), bf_hi(c.y), bf_lo(c.z), bf_hi(c.z), bf_lo(c.w), bf_hi(c.w)};
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 p = ((const float4*) xs[t])[2 * (lane + 32 * j)], q = ((const float4*) xs[t])[2 * (lane + 32 * j) + 1];
                float s = acc[t];
                s = fmaf(f[0], p.x, s); s = fmaf(f[1], p.y, s); s = fmaf(f[2], p.z, s); s = fmaf(f[3], p.w, s);
                s = fmaf(f[4], q.x, s); s = fmaf(f[5], q.y, s); s = fmaf(f[6], q.z, s); s = fmaf(f[7], q.w, s);
                acc[t] = s;
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[t][2 * w + r] = s;
        }
    }
    __syncthreads();
    if (w < T) {
        const int i = b * QB + lane;
        float s = y[w][lane];
        if (b & 2) {  // values 64 .. 127 of the head
            const float2 cs = ((const float2*) in.rope)[w * NF + (b & 1) * 16 + (lane >> 1)];
            const float o = __shfl_xor_sync(~0u, s, 1);
            s = lane & 1 ? o * cs.y + s * cs.x : s * cs.x - o * cs.y;
        }
        const float scale = pow2_ceil(fmaxf(warp_max(fabsf(s)), 6.f * 1.17549435e-38f) / 6.f), code = e2m1(clamp6(s / scale));
        a.iq[(size_t) w * IQ + i] = code * scale;
        q_codes(a, w)[i] = (int8_t) (2.f * code);
        if (lane == 0) q_scales(a, w)[b] = 0.25f * scale;
    } else if (b == 0 && w >= TM && w < TM + T) {  // the head weights
        const int t = w - TM;
        const float* p = in.part + (size_t) t * 4 * in.rows + in.at_proj + lane;
        const float s = (p[0] + p[in.rows] + p[2 * in.rows] + p[3 * in.rows]) * row_scale(in.sq, t, a.eps);
        a.iw_raw[t * IH + lane] = s;
        a.iw[t * IH + lane] = (double) s / 64;  // 64: the two square roots in k_iq's call
    }
}

// Blocks 0 .. nq - 1: the groups of the queries, nq = NQ or 0. Behind them a block per row for the compressor. qr: T x 1280.
template <int TT>
__global__ void __launch_bounds__(512) k_prep(DspLayer a, DspParts in, const DslStep* st, const float* qr, int T, int nq) {
    __shared__ float scale[TM];
    let_next_start();
    if (blockIdx.x < nq) {
        make_query<TT>(a, in, qr, T);
        return;
    }
    const int t = blockIdx.x - nq, e = threadIdx.x, w = e >> 5;
    after_previous();
    if (w < T) {
        const float r = row_scale(in.sq, w, a.eps);
        if ((e & 31) == 0) scale[w] = r;
    }
    __syncthreads();
    const FromParts src = {in, scale};
    a.ckr[(size_t) t * HD + e] = src(0, t, e);  // for the checks
    if (a.ratio > 1) a.cgr[(size_t) t * HD + e] = src(1, t, e);
    compress(a, st, t, src);
}

// An instruction of a warp multiplies 16 keys (rows) by 8 heads of a query (columns): the 32 values of each that share a scale, as exact sums of whole
// numbers. With r = lane / 4 and l = lane % 4 a lane brings values 8 l .. 8 l + 7 of rows r and r + 8 and of column r, and gets the sums of rows r, r, r + 8,
// r + 8 with columns 2 l, 2 l + 1, 2 l, 2 l + 1. They start at the bits of the float TOP, so they come out as the floats TOP + sum and need no conversion.
constexpr float TOP = 12582912.f;                 // 1.5 * 2^23: one more in its bits is one more in its value
constexpr uint32_t TOP_BITS = 0x4B400000u;
constexpr int KEYS = 16;
constexpr int GROUP = 32;                         // rows whose largest score k_choose looks at first when there are many
int groups(int rows) { return rows / GROUP + 1; }

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// Four FP4 codes as bytes, twice the value.
__device__ __forceinline__ uint32_t codes4(uint32_t c) {
    const uint32_t m = c & 0x7777u, s = prmt(0x0000ff00u, 0u, (c >> 3) & 0x1111u);
    return (prmt(0x03020100u, 0x0c080604u, m) & ~s) | (prmt(0xfdfeff00u, 0xf4f8fafcu, m) & s);
}
// Sums in two floats. hi + lo += d * w:
__device__ __forceinline__ void add_product(float& hi, float& lo, float d, float w) {
    const float p = __fmul_rn(d, w), s = __fadd_rn(hi, p), v = __fsub_rn(s, hi);
    const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(p, v));  // s + e = hi + p exactly
    lo = __fadd_rn(lo, __fadd_rn(__fmaf_rn(d, w, -p), e));
    hi = s;
}
// hi + lo += h + l; hi is the rounded sum then, as in warp_dot.
__device__ __forceinline__ void add_two(float& hi, float& lo, float h, float l) {
    const float s = __fadd_rn(hi, h), v = __fsub_rn(s, hi);
    const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(h, v));
    const float r = __fadd_rn(__fadd_rn(lo, l), e);
    hi = __fadd_rn(s, r);
    lo = __fsub_rn(r, __fsub_rn(hi, s));
}

template <int TT>
struct RankMem {
    __align__(16) uint2 q[TT][IH / 8][4][8][4];   // [row][eight heads][32 values][head][l]
    __align__(16) float s[TT][IH / 8][4][8];      // [row][eight heads][l][32 values, head 2 l or 2 l + 1]
    __align__(8) float w[TT][IH];
    int own[TT];                                  // of the places: those that the row may choose
};
// What a lane has of 16 keys: its values for each scale, the scales of its two keys, whether these are there.
struct Keys {
    uint32_t v[4][4];
    float s[4][2];
    bool on[2];
};
// Block (x, y): places x * each .. of the compressed rows, for row y of the window and those behind it of the same conversation, whose own blocks leave. In
// a layer that obeys candidate blocks it does row y alone: the places are those of the rows of its blocks. A warp takes 16 HV places at a time. k_choose
// needs the largest score of every GROUP places (HV = 2) and of every candidate block, if those are to be made.
template <int TT, int HV>
__global__ void __launch_bounds__(256) k_rank(DspLayer a, const DslStep* st, float* top, int each, int T) {
    __shared__ RankMem<TT> m;
    const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, l = lane & 3, y = blockIdx.y, x0 = blockIdx.x * each;
    let_next_start();
    const DslRow rw = st->row[y];
    int rows = 1;
    if (a.cand_role != DSP_CAND_USE) {
        if (rw.first != y) return;
        while (rows < TT && y + rows < T && st->row[y + rows].first == y) ++rows;
    }
    const RowPlan p = row_plan(a, rw.pos + rows - 1);  // the last row may see the most
    after_previous();
    const int n = !p.score ? 0 : p.restricted ? a.picks.nblocks[y] * CB : p.n;
    if (x0 >= n) return;
    for (int t = 0; t < rows; ++t) {
        ((uint4*) m.q[t][tid >> 6][(tid >> 1) & 3][(tid >> 3) & 7])[tid & 1] = ((const uint4*) q_codes(a, y + t))[tid];
        const int h = tid >> 2, b = tid & 3;
        if (h < IH) m.s[t][h >> 3][(h & 7) >> 1][2 * b + (h & 1)] = q_scales(a, y + t)[tid];
        else if (h < IH + IH / 4) m.w[t][tid - 4 * IH] = a.iw_raw[(y + t) * IH + tid - 4 * IH];
        if (tid == 0) m.own[t] = p.restricted ? n : (rw.pos + t + 1) / a.ratio;
    }
    __syncthreads();
    const uint8_t* const keys = dsp_seat_keys(a.store, rw.seat);
    const int32_t* const blocks = p.restricted ? a.picks.blocks + y * DSP_MAX_CAND : nullptr;
    const int end = x0 + each < n ? x0 + each : n;
    for (int g0 = x0 + (tid >> 5) * KEYS * HV; g0 < end; g0 += 8 * KEYS * HV) {
        Keys k[HV];
#pragma unroll
        for (int u = 0; u < HV; ++u)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = g0 + KEYS * u + CB * j + r, g = !blocks ? i : i < n ? blocks[i / CB] * CB + r : p.n;
                const bool on = k[u].on[j] = i < n && g < p.n;
                const uint32_t* const key = (const uint32_t*) pk_key_row(keys, g);
                const uint32_t e = on ? key[PK_KEY_D / 8] : 0u;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t c = on ? key[4 * b + l] : 0u;
                    k[u].v[b][j] = codes4(c);
                    k[u].v[b][2 + j] = codes4(c >> 16);
                    k[u].s[b][j] = pk_ue8m0_value((uint8_t) (e >> (8 * b)));
                }
            }
        for (int t = 0; t < rows; ++t) {
            const int own = m.own[t];
            float best = -INFINITY;
#pragma unroll
            for (int u = 0; u < HV; ++u) {
                float hi[2] = {0.f, 0.f}, lo[2] = {0.f, 0.f};
#pragma unroll
                for (int e = 0; e < IH / 8; ++e) {
                    const float4 s0 = ((const float4*) m.s[t][e][l])[0], s1 = ((const float4*) m.s[t][e][l])[1];
                    const float s[4][2] = {{s0.x, s0.y}, {s0.z, s0.w}, {s1.x, s1.y}, {s1.z, s1.w}};
                    const float2 w = ((const float2*) m.w[t])[4 * e + l];
                    float d[4];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 q = m.q[t][e][b][r][l];
                        const uint32_t(&v)[4] = k[u].v[b];
                        uint32_t c[4];
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(q.x), "r"(q.y), "r"(TOP_BITS));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float f = k[u].s[b][i >> 1], x = fmaf(__uint_as_float(c[i]), f, -TOP * f);  // exact: a scale is a power of two
                            d[i] = b == 0 ? x * s[b][i & 1] : fmaf(x, s[b][i & 1], d[i]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) add_product(hi[i >> 1], lo[i >> 1], d[i] < 0.f ? 0.f : d[i], i & 1 ? w.y : w.x);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) {
                        const float h = __shfl_xor_sync(~0u, hi[j], o), z = __shfl_xor_sync(~0u, lo[j], o);
                        add_two(hi[j], lo[j], h, z);
                    }
                    const int i = g0 + KEYS * u + CB * j + r;
                    const float v = k[u].on[j] ? hi[j] * (1.f / 64.f) : -INFINITY;  // NaN (a key never written) stays NaN
                    if (l == j && i < n) a.score[(size_t) (y + t) * a.store.max_rows + i] = v;
                    float big = i < own ? v : -INFINITY;
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) big = fmaxf(big, __shfl_xor_sync(~0u, big, o));
                    if (p.make_cand && lane == j && i < n) {
                        a.bmax[(size_t) (y + t) * a.picks.max_blocks + i / CB] = big;
                        a.picks.cand[(size_t) (y + t) * a.picks.max_blocks + i / CB] = 0;
                    }
                    best = fmaxf(best, big);
                }
            }
            if (HV > 1 && lane == 0) top[(size_t) (y + t) * (a.store.max_rows / GROUP + 1) + g0 / GROUP] = best;
        }
    }
}

// The k largest of n values, k <= 2 CTH, by one block of CTH threads. Of more than WHOLE values it goes only through the groups whose largest one can be among
// the k: at least k values reach the k-th largest of the groups' largest, so none below that is chosen.
constexpr int CTH = 1024, KEEP = 20, WHOLE = KEEP * CTH;  // KEEP: keys that a thread holds in registers
struct Choice {
    const float* v;           // -inf and NaN are never chosen; of equal values the first ones are
    int n, k;
    int32_t *idx, *cnt;       // chosen places in increasing order and their number
    uint8_t* flag;            // set for the chosen ones, all are zero before; NULL = not wanted
    const int32_t* blocks;    // value i belongs to row blocks[i / CB] * CB + i % CB, n <= WHOLE; NULL = to row i
    const float* top;         // the largest of every 2^wide values, wide >= 2; read if n > WHOLE
    int wide;
    bool newest;              // the last value counts as larger than all others
};
struct ChoiceMem {
    uint32_t bin[CTH], low[32], high[32], lo;
    int sums[32], left, over, got;
    uint16_t near[WHOLE >> 2];
};
// The sum of c over the threads before this one; *total: over all.
__device__ __forceinline__ int before_me(int c, int* sums, int* total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(~0u, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) sums[w] = inc;
    __syncthreads();
    int all = sums[lane], low = lane < w ? all : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        all += __shfl_xor_sync(~0u, all, o);
        low += __shfl_xor_sync(~0u, low, o);
    }
    __syncthreads();
    *total = all;
    return low + inc - c;
}
// MANY: a thread may have more keys than KEEP and then reads them anew each time. Without it the function ends with false when that would be needed.
template <bool MANY>
__device__ __forceinline__ bool choose_from(const Choice& c, ChoiceMem& m) {
    constexpr int ALL = 0x7fffffff;
    const int i = threadIdx.x, w = c.wide, low = (1 << w) - 1;
    uint32_t key[KEEP];                  // 0: cannot be chosen
    uint32_t lo = 0, hi = 0;             // the key looked for is one of lo .. hi; the last value has hi if c.newest, which none of the others has. 0: not known yet
    int need = 0, total = 0;             // how many of those that have it are chosen; the latest sum over the block
    const float* v;                      // the values it goes through: n of them, or those of the groups in m.near
    int n, from, mine, most;             // this thread has places from .. from + mine - 1, none has more than `most`
    bool near = false;
    const auto place = [&](int p) { return near ? (m.near[p >> w] << w) + (p & low) : p; };
    const auto mark = [&](int o) {
        const int last = (near ? (total - 1) << w | ((n - 1) & low) : n - 1) - from;
        if (!c.newest || last < o || last >= mine) return;
#pragma unroll
        for (int q = 0; q < KEEP; ++q)
            if (o + q == last) key[q] = hi;
    };
    const auto load = [&](int o) {
        float x[KEEP];
#pragma unroll
        for (int q = 0; q < KEEP; ++q) {
            const int p = o + q < mine ? place(from + o + q) : n;
            x[q] = p < n ? v[p] : -INFINITY;
        }
#pragma unroll
        for (int q = 0; q < KEEP; ++q) key[q] = x[q] > -INFINITY ? okey(x[q]) : 0u;
        if (hi) mark(o);
    };
    // f(o) for every KEEP keys of this thread, those of places from + o ..
    const auto each = [&](const auto& f) {
        for (int o = 0; !o || (MANY && o < most); o += KEEP) {
            if (MANY && most > KEEP) load(o);
            f(o);
        }
    };
    const auto bits = [&](const auto& f) {
        uint32_t b = 0;
#pragma unroll
        for (int q = 0; q < KEEP; ++q) b |= (uint32_t) f(key[q]) << q;
        return b;
    };
    int bl[4] = {0, 0, 0, 0};
    for (bool top = c.n > WHOLE && c.n >> w < 65535;; top = false) {
        v = top ? c.top : c.v;
        n = top ? (c.n + low) >> w : c.n;
        const int all = near ? total << w : n, a = all / CTH, b = all % CTH;
        if (!MANY && all > WHOLE) return false;
        from = i * a + i * b / CTH;
        mine = (i + 1) * a + (i + 1) * b / CTH - from;
        most = (all + CTH - 1) / CTH;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (c.blocks && (from / CB + q) * CB < n) bl[q] = c.blocks[from / CB + q];
        load(0);
        if (!hi) {  // first bounds: every thread has one key that reaches lo, or two if so many are to be chosen; none is above hi
            uint32_t x1 = 0, x2 = 0;
            each([&](int) {
#pragma unroll
                for (int q = 0; q < KEEP; ++q) {
                    const uint32_t x = key[q];
                    x2 = max(x2, min(x1, x));
                    x1 = max(x1, x);
                }
            });
            uint32_t h = x1;
            if (c.k > CTH) x1 = x2;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                x1 = min(x1, __shfl_xor_sync(~0u, x1, o));
                h = max(h, __shfl_xor_sync(~0u, h, o));
            }
            if ((i & 31) == 0) {
                m.low[i >> 5] = x1;
                m.high[i >> 5] = h;
            }
            __syncthreads();
            x1 = m.low[i & 31];
            h = m.high[i & 31];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                x1 = min(x1, __shfl_xor_sync(~0u, x1, o));
                h = max(h, __shfl_xor_sync(~0u, h, o));
            }
            lo = max(x1, 1u);
            hi = h + 1;
            mark(0);
        }
        // The key of the k-th largest, by histograms of ever smaller parts of lo .. hi. Among the groups any lower bound does that not too many of them reach.
        const int enough = top ? WHOLE >> w : 0;
        int left = c.k, over = 0;        // it is the left-th largest of those in lo .. end, `over` are above
        uint32_t end = hi;
        for (bool first = true;; first = false) {
            const uint32_t span = end - lo;
            const int s = max(22 - __clz(span), 0);  // span >> s < CTH
            m.bin[i] = 0;
            __syncthreads();
            each([&](int) {
#pragma unroll
                for (int q = 0; q < KEEP; ++q)
                    if (const uint32_t d = key[q] - lo; d <= span) atomicAdd(m.bin + (d >> s), 1u);
            });
            __syncthreads();
            const int here = m.bin[CTH - 1 - i], at = before_me(here, m.sums, &total);
            if (first && total <= left) {  // no more than are to be chosen
                need = ALL;
                break;
            }
            if (at < left && left <= at + here) {
                m.lo = lo + ((uint32_t) (CTH - 1 - i) << s);
                m.left = left - at;
                m.over = over + at;
                m.got = over + at + here;
            }
            __syncthreads();
            lo = m.lo;
            need = left = m.left;
            over = m.over;
            const int got = m.got;
            __syncthreads();
            if (s == 0 || got <= enough) break;
            end = min(end, lo + (1u << s) - 1);
        }
        if (!top) break;
        int own = 0;
        each([&](int) { own += __popc(bits([&](uint32_t x) { return x >= lo; })); });
        int to = before_me(own, m.sums, &total);
        if (total <= enough) {           // else very many have the same value
            each([&](int o) {
                for (uint32_t b = bits([&](uint32_t x) { return x >= lo; }); b; b &= b - 1) m.near[to++] = (uint16_t) (from + o + __ffs(b) - 1);
            });
            near = true;
            __syncthreads();
        }
        if (need == ALL) lo = 1;         // fewer than k groups have anything to choose: no bound
    }
    int above = 0, equal = 0;
    each([&](int) {
        above += __popc(bits([&](uint32_t x) { return x > lo; }));
        equal += __popc(bits([&](uint32_t x) { return x == lo; }));
    });
    int take = need - before_me(equal, m.sums, &total);
    take = take < 0 ? 0 : take < equal ? take : equal;
    int at = before_me(above + take, m.sums, &total);
    each([&](int o) {
        uint32_t b = bits([&](uint32_t x) { return x > lo; }), e = bits([&](uint32_t x) { return x == lo; });
        for (; e && take > 0; e &= e - 1, --take) b |= e & (0u - e);
        for (; b; b &= b - 1) {
            const int p = place(from + o + __ffs(b) - 1), j = p / CB - from / CB;
            c.idx[at++] = c.blocks ? (j == 0 ? bl[0] : j == 1 ? bl[1] : j == 2 ? bl[2] : bl[3]) * CB + p % CB : p;
            if (c.flag) c.flag[p] = 1;
        }
    });
    if (i == 0) *c.cnt = total;
    return true;
}
__device__ __noinline__ void choose_many(const Choice& c, ChoiceMem& m) { choose_from<true>(c, m); }
__device__ __forceinline__ void choose(const Choice& c, ChoiceMem& m) {
    if (!choose_from<false>(c, m)) choose_many(c, m);
}

// Blocks 0 .. T - 1: the rows; T .. 2 T - 1, when candidate blocks are to be made: those.
__global__ void __launch_bounds__(CTH) k_choose(DspLayer a, const DslStep* st, const float* top, int T) {
    __shared__ ChoiceMem m;
    const int j = blockIdx.x, t = j < T ? j : j - T, i = threadIdx.x;
    let_next_start();
    const RowPlan p = row_plan(a, st->row[t].pos);
    const int nb = p.restricted ? a.picks.nblocks[t] : 0;
    after_previous();
    int32_t* const blocks = a.picks.blocks + t * DSP_MAX_CAND;
    const float* const tops = top + (size_t) t * (a.store.max_rows / GROUP + 1);
    Choice c;
    if (j < T) {
        int32_t* const idx = a.picks.idx + t * DSP_MAX_TOPK;
        if (!p.score) {  // no more rows than it may choose
            if (i < p.n) idx[i] = i;
            if (i == 0) a.picks.cnt[t] = p.n;
            return;
        }
        c = {a.score + (size_t) t * a.store.max_rows, p.restricted ? nb * CB : p.n, a.topk, idx, a.picks.cnt + t, nullptr, p.restricted ? blocks : nullptr, tops, 5, false};
    } else {
        if (!p.make_cand) return;
        c = {a.bmax + (size_t) t * a.picks.max_blocks, p.nb, a.cand_blocks, blocks, a.picks.nblocks + t, a.picks.cand + (size_t) t * a.picks.max_blocks, nullptr, tops, 2, true};
    }
    static_assert(GROUP == 1 << 5 && GROUP == CB << 2);
    choose(c, m);
}
// For dsp_select_fast: the groups' largest values, as k_rank makes them.
__host__ __device__ __forceinline__ int job_wide(const DspSelJob& j) { return j.k <= DSP_MAX_TOPK ? 5 : 2; }
__global__ void k_tops(const DspSelJob* jobs, float* top, int stride) {  // grid (stride / 256, jobs)
    const DspSelJob j = jobs[blockIdx.y];
    const int g = blockIdx.x * blockDim.x + threadIdx.x, wide = job_wide(j), first = g << wide;
    if (first >= j.n) return;
    float best = -INFINITY;
    for (int i = first; i < first + (1 << wide) && i < j.n; ++i) {
        best = fmaxf(best, j.v[i]);
        if (j.flag) j.flag[i] = 0;
    }
    top[(size_t) blockIdx.y * stride + g] = best;
}
__global__ void __launch_bounds__(CTH) k_choose_jobs(const DspSelJob* jobs, const float* top, int stride) {
    __shared__ ChoiceMem m;
    const DspSelJob j = jobs[blockIdx.x];
    if (j.n > 0) choose({j.v, j.n, j.k, j.idx, j.cnt, j.flag, nullptr, top + (size_t) blockIdx.x * stride, job_wide(j), false}, m);
}
// trk_hc's sums of squares for an x that is normed already.
__global__ void k_unit(float* sq, float eps) {  // grid T, block TRK_BLOCKS
    sq[blockIdx.x * TRK_BLOCKS + threadIdx.x] = threadIdx.x ? 0.f : (1.f - eps) * D;
}
}  // namespace

extern "C" int32_t dsp_matvec(int32_t fmt, const void* w, const float* x, float* y, int32_t rows, int32_t k, int32_t t, void* stream) {
    return mv(fmt, w, x, y, rows, k, t, (cudaStream_t) stream);
}

extern "C" int32_t dsp_poison(void* p, uint64_t bytes) {
    CK(cudaMemset(p, 0xff, bytes));
    return 0;
}

extern "C" int32_t dsp_layer_bytes(void) { return (int32_t) sizeof(DspLayer); }

// The scratch memory: what the simple selection needs, then the largest values of the groups for the fast one.
static uint64_t simple_bytes(int max_n) {
    const uint64_t b = DSP_SEL_JOBS * (sizeof(DspSelJob) + sizeof(SelState) + BINS * sizeof(unsigned) + 2 * (uint64_t) sel_chunks(max_n > 0 ? max_n : 1) * sizeof(int));
    return (b + 255) / 256 * 256;
}
static float* fast_top(void* scratch, int max_n) { return (float*) ((uint8_t*) scratch + simple_bytes(max_n)); }
extern "C" uint64_t dsp_select_bytes(int32_t max_n) { return simple_bytes(max_n) + (uint64_t) TM * groups(max_n) * sizeof(float); }
extern "C" uint64_t dsp_select_fast_bytes(int32_t max_n) { return simple_bytes(max_n) + (uint64_t) DSP_SEL_JOBS * (max_n / 4 + 1) * sizeof(float); }

namespace {
SelArgs sel_args(void* scratch, int max_n) {
    SelArgs a = {};
    a.j = (DspSelJob*) scratch;
    a.st = (SelState*) (a.j + DSP_SEL_JOBS);
    a.hist = (unsigned*) (a.st + DSP_SEL_JOBS);
    a.cstride = sel_chunks(max_n);
    a.gt = (int*) (a.hist + DSP_SEL_JOBS * BINS);
    a.eq = a.gt + (size_t) DSP_SEL_JOBS * a.cstride;
    return a;
}
// The selection for jobs that are already in a.j; none has more than nmax values.
int32_t select_run(const SelArgs& a, int njobs, int nmax, cudaStream_t s) {
    const dim3 grid(sel_chunks(nmax), njobs);
    k_sel_init<<<1, 256, 0, s>>>(a, njobs);
    CK(cudaGetLastError());
    for (int p = 0; p < SEL_PASSES; ++p) {
        k_sel_hist<<<grid, 256, 0, s>>>(a, p);
        CK(cudaGetLastError());
        k_sel_step<<<njobs, 256, 0, s>>>(a, p);
        CK(cudaGetLastError());
    }
    k_sel_count<<<grid, 256, 0, s>>>(a);
    CK(cudaGetLastError());
    k_sel_write<<<grid, 256, 0, s>>>(a);
    CK(cudaGetLastError());
    return 0;
}
}  // namespace

extern "C" int32_t dsp_select(const DspSelJob* jobs, int32_t njobs, void* scratch, int32_t max_n, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (njobs < 1 || njobs > DSP_SEL_JOBS) return dsc_fail_(cudaErrorInvalidValue, "dsp_select: number of jobs");
    SelHost v = {};
    int nmax = 0;
    for (int j = 0; j < njobs; ++j) {
        v.j[j] = jobs[j];
        if (jobs[j].n > max_n || (jobs[j].n > 0 && jobs[j].k < 1)) return dsc_fail_(cudaErrorInvalidValue, "dsp_select: n or k of a job");
        nmax = jobs[j].n > nmax ? jobs[j].n : nmax;
    }
    if (nmax == 0) return 0;
    const SelArgs a = sel_args(scratch, max_n);
    k_sel_set<<<1, DSP_SEL_JOBS, 0, s>>>(a.j, v);
    CK(cudaGetLastError());
    return select_run(a, njobs, nmax, s);
}

extern "C" int32_t dsp_select_fast(const DspSelJob* jobs, int32_t njobs, void* scratch, int32_t max_n, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (njobs < 1 || njobs > DSP_SEL_JOBS) return dsc_fail_(cudaErrorInvalidValue, "dsp_select_fast: number of jobs");
    SelHost v = {};
    for (int j = 0; j < njobs; ++j) {
        v.j[j] = jobs[j];
        if (jobs[j].n > max_n || (jobs[j].n > 0 && (jobs[j].k < 1 || jobs[j].k > 2 * CTH || !jobs[j].idx || !jobs[j].cnt))) return dsc_fail_(cudaErrorInvalidValue, "dsp_select_fast: a job");
    }
    DspSelJob* const dev = (DspSelJob*) scratch;
    float* const top = fast_top(scratch, max_n);
    const int stride = max_n / 4 + 1;
    k_sel_set<<<1, DSP_SEL_JOBS, 0, s>>>(dev, v);
    CK(cudaGetLastError());
    k_tops<<<dim3((stride + 255) / 256, njobs), 256, 0, s>>>(dev, top, stride);
    CK(cudaGetLastError());
    k_choose_jobs<<<njobs, CTH, 0, s>>>(dev, top, stride);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int32_t dsp_need(const DspLayer* lp, const DslRow* rows, int32_t T, int32_t* n_score, int32_t* nb_cand) {
    const DspLayer& a = *lp;
    *n_score = *nb_cand = 0;
    if (T < 1 || T > TM) return dsc_fail_(cudaErrorInvalidValue, "dsp_need: rows");
    if (a.ratio < 1 || a.ratio - 1 + T > DSP_GRP_SLOTS || a.cand_block < 1 || a.cand_blocks < 1) return dsc_fail_(cudaErrorInvalidValue, "dsp_need: ratio / candidate parameters");
    for (int t = 0; t < T; ++t) {
        if (rows[t].pos < 0 || rows[t].seat < 0 || rows[t].first < 0 || rows[t].first > t) return dsc_fail_(cudaErrorInvalidValue, "dsp_need: a row of the step");
        if ((rows[t].pos + 1) / a.ratio > a.store.max_rows) return dsc_fail_(cudaErrorInvalidValue, "dsp_need: more compressed rows than the store holds");
        if (!a.is_index) continue;
        const RowPlan p = row_plan(a, rows[t].pos);
        if ((p.restricted || p.make_cand) && p.nb > a.picks.max_blocks) return dsc_fail_(cudaErrorInvalidValue, "dsp_need: more candidate blocks than the mask holds");
        if (p.score && p.n > *n_score) *n_score = p.n;
        if (p.make_cand && p.nb > *nb_cand) *nb_cand = p.nb;
    }
    return 0;
}

extern "C" int32_t dsp_step(const DspLayer* lp, const float* x, const float* qr, int32_t T, const DslStep* st, int32_t n_score, int32_t nb_cand, void* stream) {
    const DspLayer& a = *lp;
    cudaStream_t s = (cudaStream_t) stream;
    if (T < 1 || T > TM || !st) return dsc_fail_(cudaErrorInvalidValue, "dsp_step: rows");
    if (a.ratio < 1 || a.ratio - 1 + T > DSP_GRP_SLOTS || a.cand_block < 1 || a.cand_blocks < 1) return dsc_fail_(cudaErrorInvalidValue, "dsp_step: ratio / candidate parameters");
    // Compressor (and the index key) of a KV source
    if (a.is_source) {
        CKD(mv(a.fmt_comp_kv, a.comp_kv, x, a.ckr, HD, D, T, s));
        if (a.ratio > 1) CKD(mv(a.fmt_comp_gate, a.comp_gate, x, a.cgr, HD, D, T, s));
        k_comp<<<T, HD, 0, s>>>(a, st);
        CK(cudaGetLastError());
    }
    if (!a.is_index) return 0;
    // Which compressed rows each token attends to
    if (a.topk < 1 || a.topk > DSP_MAX_TOPK) return dsc_fail_(cudaErrorInvalidValue, "dsp_step: top-k outside 1 .. 512");
    k_take_all<<<T, DSP_MAX_TOPK, 0, s>>>(a, st);
    CK(cudaGetLastError());
    if (n_score <= 0) return 0;
    n_score = n_score < a.store.max_rows ? n_score : a.store.max_rows;
    nb_cand = nb_cand < a.picks.max_blocks ? nb_cand : a.picks.max_blocks;
    CKD(mv(a.fmt_ix_q_b, a.ix_q_b, qr, a.iq_raw, IQ, QL, T, s));
    CKD(mv(a.fmt_ix_proj, a.ix_proj, x, a.iw_raw, IH, D, T, s));
    k_iq<<<dim3(IQ / 256, T), 256, 0, s>>>(a, st, 1.0 / (sqrt((double) IHD) * sqrt((double) IH)));
    CK(cudaGetLastError());
    k_score<<<dim3((n_score + 7) / 8, T), 256, 0, s>>>(a, st);
    CK(cudaGetLastError());
    if (nb_cand > 0) {
        k_bmax<<<dim3((nb_cand + 255) / 256, T), 256, 0, s>>>(a, st);
        CK(cudaGetLastError());
    }
    const SelArgs sa = sel_args(a.sel, a.store.max_rows);
    k_sel_jobs<<<1, 2 * T, 0, s>>>(a, st, sa.j, T);
    CK(cudaGetLastError());
    return select_run(sa, nb_cand > 0 ? 2 * T : T, n_score, s);
}

extern "C" void dsp_parts(const DspLayer* a, TrkProj* p, DspParts* in) {
    int m = 0;
    while (m < TRK_SEGS && p->seg[m].rows) ++m;
    const auto add = [&](const void* w, int32_t fmt, int32_t rows) {
        const int32_t at = p->rows;
        if (m < TRK_SEGS) p->seg[m++] = {w, fmt, rows};
        p->rows += rows;
        return at;
    };
    if (a->is_source) in->at_kv = add(a->comp_kv, a->fmt_comp_kv, HD);
    if (a->is_source && a->ratio > 1) in->at_gate = add(a->comp_gate, a->fmt_comp_gate, HD);
    if (a->is_index) in->at_proj = add(a->ix_proj, a->fmt_ix_proj, IH);
    in->part = p->part;
    in->sq = p->sq;
    in->rows = p->rows;
}

extern "C" int32_t dsp_step_fast(const DspLayer* lp, const DspParts* in, const float* qr, int32_t T, const DslStep* st, int32_t n_score, int32_t nb_cand, void* stream) {
    const DspLayer& a = *lp;
    if (T < 1 || T > TM || !st) return dsc_fail_(cudaErrorInvalidValue, "dsp_step_fast: rows");
    if (a.ratio < 1 || a.ratio - 1 + T > DSP_GRP_SLOTS || a.cand_block != CB || a.cand_blocks < 1 || a.cand_blocks > DSP_MAX_CAND) return dsc_fail_(cudaErrorInvalidValue, "dsp_step_fast: ratio / candidate parameters");
    if (a.is_index && (a.topk < 1 || a.topk > DSP_MAX_TOPK || a.fmt_ix_q_b != F_BF16)) return dsc_fail_(cudaErrorInvalidValue, "dsp_step_fast: top-k or the query matrix");
    const int nq = a.is_index && n_score > 0 ? NQ : 0, grid = nq + (a.is_source ? T : 0);
    if (grid) CK(pdl_launch(T == 1 ? k_prep<1> : T == 2 ? k_prep<2> : T <= 4 ? k_prep<4> : k_prep<TM>, dim3(grid), 512, stream, a, *in, st, qr, (int) T, nq));
    if (!a.is_index) return 0;
    if (!nq) {
        k_take_all<<<T, DSP_MAX_TOPK, 0, (cudaStream_t) stream>>>(a, st);
        CK(cudaGetLastError());
        return 0;
    }
    n_score = n_score < a.store.max_rows ? n_score : a.store.max_rows;
    if (a.cand_role == DSP_CAND_USE && n_score > a.cand_blocks * CB) n_score = a.cand_blocks * CB;
    // Rows of a block: few when there are few, so that they spread over the GPU.
    const bool many = n_score > WHOLE;
    const int each = many ? (n_score / 512 + 255) / 256 * 256 : 8 * KEYS, tt = a.cand_role == DSP_CAND_USE ? 1 : T;
    auto* const rank = many ? (tt == 1 ? k_rank<1, 2> : tt == 2 ? k_rank<2, 2> : tt <= 4 ? k_rank<4, 2> : k_rank<TM, 2>)
                            : (tt == 1 ? k_rank<1, 1> : tt == 2 ? k_rank<2, 1> : tt <= 4 ? k_rank<4, 1> : k_rank<TM, 1>);
    float* const top = fast_top(a.sel, a.store.max_rows);
    CK(pdl_launch(rank, dim3((n_score + each - 1) / each, T), 256, stream, a, st, top, each, (int) T));
    CK(pdl_launch(k_choose, dim3(nb_cand > 0 ? 2 * T : T), CTH, stream, a, st, top, (int) T));
    return 0;
}

extern "C" int32_t dsp_step_fast_alone(const DspLayer* a, const float* x, const float* qr, int32_t T, const DslStep* st, int32_t n_score, int32_t nb_cand, float* scratch, void* stream) {
    TrkProj p = {};
    p.t = T; p.eps = a->eps;
    p.x = x; p.sq = scratch;
    float* const rope = scratch + TM * TRK_BLOCKS;
    p.x_out = rope + TRK_ROPE;
    p.part = p.x_out + TM * D;
    DspParts in = {};
    dsp_parts(a, &p, &in);
    in.rope = rope;
    k_unit<<<T, TRK_BLOCKS, 0, (cudaStream_t) stream>>>(scratch, a->eps);
    CK(cudaGetLastError());
    CKD(trk_rope(a->freqs, st, rope, T, stream));
    if (p.rows) CKD(trk_proj(&p, stream));
    return dsp_step_fast(a, &in, qr, T, st, n_score, nb_cand, stream);
}
