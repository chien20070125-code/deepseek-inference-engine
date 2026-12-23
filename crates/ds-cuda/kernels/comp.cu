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
constexpr int HBINS = 4096, HSHIFT = 20;          // histogram of the values to choose from: the leading 12 bits of okey()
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
__device__ __forceinline__ void make_query(const DspLayer& a, const DspParts& in, const float* qr, uint32_t* hist, int T) {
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
    if (const int i = b * 512 + threadIdx.x; i < 2 * T * HBINS / 4) ((uint4*) hist)[i] = uint4{};  // for k_rank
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
__global__ void __launch_bounds__(512) k_prep(DspLayer a, DspParts in, const DslStep* st, const float* qr, uint32_t* hist, int T, int nq) {
    __shared__ float scale[TM];
    let_next_start();
    if (blockIdx.x < nq) {
        make_query<TT>(a, in, qr, hist, T);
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

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ int dot4(uint32_t x, uint32_t y, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(c));
    return r;
}
// Four FP4 codes as bytes, twice the value.
__device__ __forceinline__ uint32_t codes4(uint32_t c) {
    const uint32_t m = c & 0x7777u, s = prmt(0x0000ff00u, 0u, (c >> 3) & 0x1111u);
    return (prmt(0x03020100u, 0x0c080604u, m) & ~s) | (prmt(0xfdfeff00u, 0xf4f8fafcu, m) & s);
}
// Warp = `per` places of row t's list of candidates, lane = head. The list is that of the rows, or of the candidate blocks' rows. With the blocks to
// be made as well, per is CB and a warp has the rows of one of them.
__global__ void __launch_bounds__(256) k_rank(DspLayer a, const DslStep* st, uint32_t* hist, int per, int T) {
    __shared__ __align__(16) uint32_t ks[8][32];
    const int t = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5, first = (blockIdx.x * 8 + w) * per;
    let_next_start();
    const DslRow rw = st->row[t];
    after_previous();
    const RowPlan p = row_plan(a, rw.pos);
    const int n = !p.score ? 0 : p.restricted ? a.picks.nblocks[t] * CB : p.n;
    if (first >= n) return;
    uint4 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = ((const uint4*) q_codes(a, t))[lane * 8 + i];
    const float4 qs = ((const float4*) q_scales(a, t))[lane];
    const float iw = a.iw_raw[t * IH + lane];
    const uint8_t* const keys = dsp_seat_keys(a.store, rw.seat);
    uint32_t code[CB], scale[CB];
    bool on[CB];
#pragma unroll
    for (int j = 0; j < CB; ++j) {
        const int i = first + j;
        on[j] = j < per && i < n;
        if (!on[j]) continue;
        const int g = p.restricted ? a.picks.blocks[t * DSP_MAX_CAND + i / CB] * CB + i % CB : i;
        on[j] = g < p.n;
        if (!on[j]) continue;
        const uint8_t* const key = pk_key_row(keys, g);
        code[j] = ((const uint16_t*) key)[lane];
        scale[j] = *(const uint32_t*) (key + PK_KEY_D / 2);
    }
    float best = -INFINITY;
#pragma unroll
    for (int j = 0; j < CB; ++j) {
        if (j >= per || first + j >= n) break;
        float v = -INFINITY;
        if (on[j]) {
            ks[w][lane] = codes4(code[j]);
            __syncwarp();
            float d = 0.f;
#pragma unroll
            for (int b = 0; b < IHD / 32; ++b) {
                const uint4 k0 = ((const uint4*) ks[w])[2 * b], k1 = ((const uint4*) ks[w])[2 * b + 1], q0 = q[2 * b], q1 = q[2 * b + 1];
                int s = dot4(q0.x, k0.x, 0);
                s = dot4(q0.y, k0.y, s); s = dot4(q0.z, k0.z, s); s = dot4(q0.w, k0.w, s);
                s = dot4(q1.x, k1.x, s); s = dot4(q1.y, k1.y, s); s = dot4(q1.z, k1.z, s); s = dot4(q1.w, k1.w, s);
                d += (float) s * ((b == 0 ? qs.x : b == 1 ? qs.y : b == 2 ? qs.z : qs.w) * pk_ue8m0_value((uint8_t) (scale[j] >> (8 * b))));
            }
            __syncwarp();
            v = warp_dot(d < 0.f ? 0.f : d, iw).x * (1.f / 64.f);  // NaN (a key never written) stays NaN
        }
        best = fmaxf(best, v);
        if (lane) continue;
        a.score[(size_t) t * a.store.max_rows + first + j] = v;
        if (v > -INFINITY) atomicAdd(hist + t * HBINS + (okey(v) >> HSHIFT), 1u);
    }
    if (lane || !p.make_cand) return;
    const int b = first / CB;
    if (b == (p.n - 1) / CB) best = INFINITY;  // the block of the newest row
    a.bmax[(size_t) t * a.picks.max_blocks + b] = best;
    if (best > -INFINITY) atomicAdd(hist + (T + t) * HBINS + (okey(best) >> HSHIFT), 1u);
}

// The exact choice of the k largest of n values by one block of 1024 threads.
struct Choice {
    const float* v;           // -inf and NaN are never chosen; of equal values the first ones are
    int n, k;
    int32_t *idx, *cnt;       // chosen places in increasing order and their number
    uint8_t* flag;            // chosen or not, for each of the n; NULL = not wanted
    const int32_t* blocks;    // value i belongs to row blocks[i / CB] * CB + i % CB, n <= 16384; NULL = to row i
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
// hist: how many values have which leading 12 bits. That gives those of the k-th largest key, two passes over the values the other 20.
__device__ __forceinline__ void choose(const Choice& c, const uint32_t* hist) {
    constexpr int N = 1024, KEEP = 16;
    __shared__ int sums[32], need_;
    __shared__ uint32_t h[N], thr_;
    const int i = threadIdx.x, R = (c.n + N - 1) / N, r0 = i * R;  // this thread's values: r0 .. r0 + R - 1
    uint32_t key[KEEP];
    const auto load = [&](int o) {
        float v[KEEP];
#pragma unroll
        for (int q = 0; q < KEEP; ++q) v[q] = o + q < R && r0 + o + q < c.n ? c.v[r0 + o + q] : -INFINITY;
#pragma unroll
        for (int q = 0; q < KEEP; ++q) key[q] = v[q] > -INFINITY ? okey(v[q]) : 0u;
    };
    const auto each = [&](const auto& f) {
        for (int o = 0; o < R; o += KEEP) {
            if (R > KEEP) load(o);
#pragma unroll
            for (int q = 0; q < KEEP; ++q) f(o + q, key[q]);
        }
    };
    const uint4 bin = ((const uint4*) hist)[N - 1 - i];  // the largest keys in thread 0
    int32_t bl[3] = {0, 0, 0};
#pragma unroll
    for (int q = 0; q < 3; ++q)
        if (c.blocks && (r0 / CB + q) * CB < c.n) bl[q] = c.blocks[r0 / CB + q];
    if (R <= KEEP) load(0);
    int total, at = before_me(bin.x + bin.y + bin.z + bin.w, sums, &total);
    const bool all = total <= c.k;
    const int num[4] = {(int) bin.w, (int) bin.z, (int) bin.y, (int) bin.x};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (!all && at < c.k && c.k <= at + num[q]) {
            thr_ = 4 * (N - 1 - i) + 3 - q;
            need_ = c.k - at;
        }
        at += num[q];
    }
    __syncthreads();
    uint32_t thr = all ? 0u : thr_;  // the leading bits of the k-th largest key; of those that have them, `need` are to be chosen
    int need = all ? 0 : need_;
    for (int s = 10; s >= 0 && !all; s -= 10) {
        h[i] = 0;
        __syncthreads();
        each([&](int, uint32_t k) {
            const bool in = k >> (s + 10) == thr;
            const unsigned m = __ballot_sync(~0u, in);
            if (!in) return;
            const uint32_t d = (k >> s) & (N - 1);
            int same;
            __match_all_sync(m, d, &same);  // many equal values: one addition a warp
            if (!same) atomicAdd(h + d, 1u);
            else if ((i & 31) == __ffs(m) - 1) atomicAdd(h + d, (uint32_t) __popc(m));
        });
        __syncthreads();
        const int here = h[N - 1 - i];
        at = before_me(here, sums, &total);
        if (at < need && need <= at + here) {
            thr_ = thr << 10 | (N - 1 - i);
            need_ = need - at;
        }
        __syncthreads();
        thr = thr_;
        need = need_;
    }
    int above = 0, equal = 0;
    each([&](int, uint32_t k) {
        above += k > thr;
        equal += k == thr && !all;
    });
    int take = need - before_me(equal, sums, &total);
    take = take < 0 ? 0 : take < equal ? take : equal;
    at = before_me(above + take, sums, &total);
    each([&](int q, uint32_t k) {
        bool sel = k > thr;
        if (k == thr && !all && take > 0) {
            sel = true;
            --take;
        }
        const int r = r0 + q, b = r / CB - r0 / CB;
        if (sel) c.idx[at++] = c.blocks ? (b == 0 ? bl[0] : b == 1 ? bl[1] : bl[2]) * CB + r % CB : r;
        if (c.flag && q < R && r < c.n) c.flag[r] = sel;
    });
    if (i == 0) *c.cnt = total;
}

// Blocks 0 .. T - 1: the rows; T .. 2 T - 1, when candidate blocks are to be made: those.
__global__ void __launch_bounds__(1024) k_choose(DspLayer a, const DslStep* st, const uint32_t* hist, int T) {
    const int j = blockIdx.x, t = j < T ? j : j - T, i = threadIdx.x;
    let_next_start();
    const RowPlan p = row_plan(a, st->row[t].pos);
    const int nb = p.restricted ? a.picks.nblocks[t] : 0;
    after_previous();
    int32_t* const blocks = a.picks.blocks + t * DSP_MAX_CAND;
    Choice c;
    if (j < T) {
        int32_t* const idx = a.picks.idx + t * DSP_MAX_TOPK;
        if (!p.score) {  // no more rows than it may choose
            if (i < p.n) idx[i] = i;
            if (i == 0) a.picks.cnt[t] = p.n;
            return;
        }
        c = {a.score + (size_t) t * a.store.max_rows, p.restricted ? nb * CB : p.n, a.topk, idx, a.picks.cnt + t, nullptr, p.restricted ? blocks : nullptr};
    } else {
        if (!p.make_cand) return;
        c = {a.bmax + (size_t) t * a.picks.max_blocks, p.nb, a.cand_blocks, blocks, a.picks.nblocks + t, a.picks.cand + (size_t) t * a.picks.max_blocks, nullptr};
    }
    choose(c, hist + j * HBINS);
}
// For dsp_select_fast.
__global__ void k_tally(const DspSelJob* jobs, uint32_t* hist) {  // grid (values, jobs)
    const DspSelJob j = jobs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < j.n && j.v[i] > -INFINITY) atomicAdd(hist + blockIdx.y * HBINS + (okey(j.v[i]) >> HSHIFT), 1u);
}
__global__ void __launch_bounds__(1024) k_choose_jobs(const DspSelJob* jobs, const uint32_t* hist) {
    const DspSelJob j = jobs[blockIdx.x];
    if (j.n > 0) choose({j.v, j.n, j.k, j.idx, j.cnt, j.flag, nullptr}, hist + blockIdx.x * HBINS);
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

// The scratch memory: what the simple selection needs, then the histograms of the fast one.
static uint64_t simple_bytes(int max_n) {
    const uint64_t b = DSP_SEL_JOBS * (sizeof(DspSelJob) + sizeof(SelState) + BINS * sizeof(unsigned) + 2 * (uint64_t) sel_chunks(max_n > 0 ? max_n : 1) * sizeof(int));
    return (b + 255) / 256 * 256;
}
static uint32_t* fast_hist(void* scratch, int max_n) { return (uint32_t*) ((uint8_t*) scratch + simple_bytes(max_n)); }
extern "C" uint64_t dsp_select_bytes(int32_t max_n) { return simple_bytes(max_n) + DSP_SEL_JOBS * HBINS * sizeof(uint32_t); }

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
        if (jobs[j].n > max_n || (jobs[j].n > 0 && (jobs[j].k < 1 || !jobs[j].idx || !jobs[j].cnt))) return dsc_fail_(cudaErrorInvalidValue, "dsp_select_fast: a job");
    }
    DspSelJob* const dev = (DspSelJob*) scratch;
    uint32_t* const hist = fast_hist(scratch, max_n);
    CK(cudaMemsetAsync(hist, 0, DSP_SEL_JOBS * HBINS * sizeof(uint32_t), s));
    k_sel_set<<<1, DSP_SEL_JOBS, 0, s>>>(dev, v);
    CK(cudaGetLastError());
    k_tally<<<dim3((max_n + 255) / 256, njobs), 256, 0, s>>>(dev, hist);
    CK(cudaGetLastError());
    k_choose_jobs<<<njobs, 1024, 0, s>>>(dev, hist);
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
    // ARCH 2.1 step 6 and 3.4: compressor (and the index key) of a KV source
    if (a.is_source) {
        CKD(mv(a.fmt_comp_kv, a.comp_kv, x, a.ckr, HD, D, T, s));
        if (a.ratio > 1) CKD(mv(a.fmt_comp_gate, a.comp_gate, x, a.cgr, HD, D, T, s));
        k_comp<<<T, HD, 0, s>>>(a, st);
        CK(cudaGetLastError());
    }
    if (!a.is_index) return 0;
    // ARCH 3.5: which compressed rows each token attends to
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
    uint32_t* const hist = fast_hist(a.sel, a.store.max_rows);
    const int nq = a.is_index && n_score > 0 ? NQ : 0, grid = nq + (a.is_source ? T : 0);
    if (grid) CK(pdl_launch(T == 1 ? k_prep<1> : T == 2 ? k_prep<2> : T <= 4 ? k_prep<4> : k_prep<TM>, dim3(grid), 512, stream, a, *in, st, qr, hist, (int) T, nq));
    if (!a.is_index) return 0;
    if (!nq) {
        k_take_all<<<T, DSP_MAX_TOPK, 0, (cudaStream_t) stream>>>(a, st);
        CK(cudaGetLastError());
        return 0;
    }
    n_score = n_score < a.store.max_rows ? n_score : a.store.max_rows;
    if (a.cand_role == DSP_CAND_USE && n_score > a.cand_blocks * CB) n_score = a.cand_blocks * CB;
    const int per = nb_cand > 0 || n_score > 4 * 1360 ? CB : n_score > 2 * 1360 ? 4 : n_score > 1360 ? 2 : 1;  // 1360 warps: 8 on each of 170 SMs
    CK(pdl_launch(k_rank, dim3((n_score + 8 * per - 1) / (8 * per), T), 256, stream, a, st, hist, per, (int) T));
    CK(pdl_launch(k_choose, dim3(nb_cand > 0 ? 2 * T : T), 1024, stream, a, st, hist, (int) T));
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
