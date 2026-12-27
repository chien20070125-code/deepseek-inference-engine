// Bulk reader, dense half (see read.h). The quantised matrices are decoded once per use into one scratch buffer.
// The large ones (q up, attention output, shared expert, Engram) go to fp16 and are multiplied on the tensor cores (blas.h), 4 to 6 times as
// fast as fp32 products on the shader cores. fp16 rounds a weight by 2^-12 of its value, a twentieth of what the quantisation did to it; the
// last bits depend on the slice length. The small ones go to fp32 and a kernel of our own, whose bits depend on nothing but the row: two cards
// that share a block both compute them and must come to the same picks.
#include "blas.h"
#include "dsc.h"
#include "kcopy.h"
#include "pack.h"
#include "read.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define CKD(call) do { int32_t r_ = (call); if (r_ != 0) return r_; } while (0)
#define BAD(cond, what) do { if (cond) return dsc_fail_(cudaErrorInvalidValue, what); } while (0)

namespace {
constexpr int D = 5120, HC = 4, HD = 512, NH = 64, QL = 1280, QB = NH * HD, OL = 1024, OG = 8, OGIN = QB / OG;
constexpr int NE = 384, KE = 6, FF = 2304, WIN = PK_RING, MIX = 24, RD = 64, NF = RD / 2;
constexpr int IH = 32, IHD = 128, IQ = IH * IHD;
constexpr int EG_IN = 24 * 256, EG_FMT = 20;
constexpr int F_F32 = 0;
constexpr int ATT_ROWS = WIN + DSRA_TOPK;     // most rows one query attends to
constexpr int ATT_BATCH = 64;                 // most queries per attention launch: 1 MB of rows, scores and sums each, which should stay in the L2 cache
constexpr uint64_t SCORE_MIN = 16ull << 20;   // floats of the score buffer

constexpr uint64_t DEC_BYTES = (uint64_t) QB * QL * 2;  // scratch for a decoded matrix: the largest ones in fp16

struct Shape { int rows, k; };
constexpr Shape SHAPE[DSRA_NMAT] = {{QL, D}, {HD, D}, {QB, QL}, {OG * OL, OGIN}, {D, OG * OL}, {MIX, HC * D}, {MIX, HC * D}, {NE, D}, {FF, D}, {FF, D},
                                    {D, FF}, {HD, D}, {HD, D}, {IHD, HD}, {IQ, QL}, {IH, D}, {(HC + 1) * D, EG_IN}};

// ---------------------------------------------------------------- helpers (formulas of layer.cu / ops.rs)
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// Sum over the block (blockDim a multiple of 32), fixed order; every thread gets the result.
template <typename T>
__device__ T block_sum(T v, T* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = 0;
    for (int i = 0; i < nw; ++i) r += sm[i];
    __syncthreads();
    return r;
}
__device__ __forceinline__ void rot(float& a, float& b, double c, double s) {
    const double x = a, y = b;
    a = (float) (x * c - y * s);
    b = (float) (x * s + y * c);
}
// Angle as ds-ref: f32 product, sin / cos in f64.
__device__ __forceinline__ void rope_pair(float& a, float& b, int pos, float f) {
    double s, c;
    sincos((double) ((float) pos * f), &s, &c);
    rot(a, b, c, s);
}

// ---------------------------------------------------------------- fp32 product
// C[t][r] = sum_k X[t][k] W[r][k], as the sum of the pieces k = 0 .. GP - 1, GP .. 2 GP - 1, ..., each summed in order. One block = TILE rows
// of W x TILE rows of X in one piece; a thread owns N x N results. So a result does not depend on the tile (or its size) it is computed in, and
// a narrow product still has blocks for all SMs.
constexpr int GK = 32, GP = 1024;
extern __shared__ float g_dyn[];
template <int TILE, int N>
__global__ void k_gemm(const float* __restrict__ W, int rows, int K, const float* __restrict__ X, size_t ldx, int T, float* __restrict__ C, size_t ldc, size_t piece) {
    constexpr int THR = (TILE / N) * (TILE / N), Q = N / 4;
    float* ws = g_dyn;               // [k][row of W]
    float* xs = g_dyn + GK * TILE;   // [k][row of X]
    const int tid = threadIdx.x, r0 = blockIdx.x * TILE, t0 = blockIdx.y * TILE, end = min(K, ((int) blockIdx.z + 1) * GP);
    const int rg = tid / (TILE / N) * N, tg = tid % (TILE / N) * N;
    C += blockIdx.z * piece;
    float tot[N][N];
#pragma unroll
    for (int i = 0; i < N * N; ++i) tot[i / N][i % N] = 0.f;
    for (int k0 = blockIdx.z * GP; k0 < end; k0 += GK) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TILE * GK / 4 / THR; ++j) {
            const int i = tid + THR * j, row = i / (GK / 4), kk = i % (GK / 4) * 4;
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 w = r0 + row < rows ? *(const float4*) (W + (size_t) (r0 + row) * K + k0 + kk) : z;
            const float4 x = t0 + row < T ? *(const float4*) (X + (size_t) (t0 + row) * ldx + k0 + kk) : z;
            ws[kk * TILE + row] = w.x; ws[(kk + 1) * TILE + row] = w.y; ws[(kk + 2) * TILE + row] = w.z; ws[(kk + 3) * TILE + row] = w.w;
            xs[kk * TILE + row] = x.x; xs[(kk + 1) * TILE + row] = x.y; xs[(kk + 2) * TILE + row] = x.z; xs[(kk + 3) * TILE + row] = x.w;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < GK; ++k) {
            float4 w4[Q], x4[Q];
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                w4[q] = *(const float4*) (ws + k * TILE + rg + 4 * q);
                x4[q] = *(const float4*) (xs + k * TILE + tg + 4 * q);
            }
            float w[N], x[N];
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                w[4 * q] = w4[q].x; w[4 * q + 1] = w4[q].y; w[4 * q + 2] = w4[q].z; w[4 * q + 3] = w4[q].w;
                x[4 * q] = x4[q].x; x[4 * q + 1] = x4[q].y; x[4 * q + 2] = x4[q].z; x[4 * q + 3] = x4[q].w;
            }
#pragma unroll
            for (int i = 0; i < N * N; ++i) tot[i / N][i % N] = fmaf(w[i / N], x[i % N], tot[i / N][i % N]);
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j)
        if (t0 + tg + j < T)
#pragma unroll
            for (int i = 0; i < N; ++i)
                if (r0 + rg + i < rows) C[(size_t) (t0 + tg + j) * ldc + r0 + rg + i] = tot[i][j];
}

// C[t][r] = the sum of the pieces in order; rows of a piece are lp values apart, lp = rows rounded up to 4. grid ceil(t lp / 4 / 256), block 256.
__global__ void k_pieces(const float* __restrict__ P, size_t piece, int n, int lp, int rows, int T, float* __restrict__ C, size_t ldc) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int t = (int) (i / (lp / 4)), r = (int) (i % (lp / 4)) * 4;
    if (t >= T) return;
    float4 a = *(const float4*) (P + 4 * i);
    for (int z = 1; z < n; ++z) {
        const float4 b = *(const float4*) (P + z * piece + 4 * i);
        a = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    float* c = C + t * ldc + r;
    c[0] = a.x;
    if (r + 1 < rows) c[1] = a.y;
    if (r + 2 < rows) c[2] = a.z;
    if (r + 3 < rows) c[3] = a.w;
}

size_t gemm_room(int rows, int k, int t) { return k > GP ? (size_t) ((k + GP - 1) / GP) * t * ((rows + 3) / 4 * 4) : 0; }  // floats

template <int TILE, int N>
int32_t gemm_as(const float* w, int rows, int k, const float* x, size_t ldx, int t, float* c, size_t ldc, size_t piece, cudaStream_t s) {
    k_gemm<TILE, N><<<dim3((rows + TILE - 1) / TILE, (t + TILE - 1) / TILE, (k + GP - 1) / GP), (TILE / N) * (TILE / N), 2 * TILE * GK * sizeof(float), s>>>(w, rows, k, x, ldx, t, c, ldc, piece);
    CK(cudaGetLastError());
    return 0;
}
// part: gemm_room floats for the pieces.
int32_t gemm(const float* w, int rows, int k, const float* x, size_t ldx, int t, float* c, size_t ldc, float* part, cudaStream_t s) {
    BAD(k % 64 != 0 || rows < 1 || t < 1 || ldx % 4 != 0, "dsra_gemm: k must be a multiple of 64, ldx of 4");
    const int n = (k + GP - 1) / GP, lp = (rows + 3) / 4 * 4;
    const size_t piece = (size_t) t * lp;
    float* const to = n > 1 ? part : c;
    const size_t lt = n > 1 ? lp : ldc;
    // the largest tile that the rows fill and that still gives every SM blocks
    const auto blocks = [&](int tile) { return ((rows + tile - 1) / tile) * ((t + tile - 1) / tile) * n; };
    const int tile = rows > 64 && blocks(128) >= 340 ? 128 : rows > 32 && blocks(64) >= 340 ? 64 : 32;
    if (tile == 128) CKD((gemm_as<128, 8>(w, rows, k, x, ldx, t, to, lt, piece, s)));
    else if (tile == 64) CKD((gemm_as<64, 8>(w, rows, k, x, ldx, t, to, lt, piece, s)));
    else CKD((gemm_as<32, 4>(w, rows, k, x, ldx, t, to, lt, piece, s)));
    if (n > 1) {
        k_pieces<<<(unsigned) ((piece / 4 + 255) / 256), 256, 0, s>>>(to, piece, n, lp, rows, t, c, ldc);
        CK(cudaGetLastError());
    }
    return 0;
}

// ---------------------------------------------------------------- hyper-connections, norms
__global__ void k_sincos(const float* __restrict__ freqs, int p0, int S, double2* __restrict__ cs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * NF) return;
    double s, c;
    sincos((double) ((float) (p0 + i / NF) * freqs[i % NF]), &s, &c);
    cs[i] = make_double2(c, s);
}

// Mean-square factor of the 4 streams and pre / post / comb of row t (ops.rs hc_split); raw = the 24 products, replaced by the
// result. grid S, block 256.
__global__ void k_hc_split(const float* __restrict__ h, const float* __restrict__ scale, const float* __restrict__ base, float* __restrict__ mix_io,
                           float eps, float hc_eps, int iters) {
    __shared__ double sm[8];
    const int t = blockIdx.x;
    const float4* hv = (const float4*) (h + (size_t) t * HC * D);
    float q = 0.f;
    for (int i = threadIdx.x; i < HC * D / 4; i += blockDim.x) {
        const float4 v = hv[i];
        q += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const double r = 1.0 / sqrt(block_sum((double) q, sm) / (HC * D) + (double) eps);
    if (threadIdx.x) return;
    float mix[MIX], c[HC * HC], *o = mix_io + t * MIX;
    for (int m = 0; m < MIX; ++m) mix[m] = (float) ((double) o[m] * r);
    for (int s = 0; s < HC; ++s) {
        o[s] = 1.f / (1.f + expf(-(mix[s] * scale[0] + base[s]))) + hc_eps;
        o[HC + s] = 2.f / (1.f + expf(-(mix[HC + s] * scale[1] + base[HC + s])));
    }
    for (int j = 0; j < HC; ++j) {
        float row[HC], m = -INFINITY, s = 0.f;
        for (int k = 0; k < HC; ++k) {
            row[k] = mix[2 * HC + j * HC + k] * scale[2] + base[2 * HC + j * HC + k];
            m = fmaxf(m, row[k]);
        }
        for (int k = 0; k < HC; ++k) { row[k] = expf(row[k] - m); s += row[k]; }
        for (int k = 0; k < HC; ++k) c[j * HC + k] = row[k] / s + hc_eps;
    }
    for (int it = 0; it < iters; ++it) {
        if (it > 0)
            for (int j = 0; j < HC; ++j) {
                float s = 0.f;
                for (int k = 0; k < HC; ++k) s += c[j * HC + k];
                for (int k = 0; k < HC; ++k) c[j * HC + k] /= s + hc_eps;
            }
        for (int k = 0; k < HC; ++k) {
            float s = 0.f;
            for (int j = 0; j < HC; ++j) s += c[j * HC + k];
            for (int j = 0; j < HC; ++j) c[j * HC + k] /= s + hc_eps;
        }
    }
    for (int i = 0; i < HC * HC; ++i) o[2 * HC + i] = c[i];
}

// x[t] = rms(sum_s w[t][s] h[t][s], norm). grid S, block 256.
__global__ void k_premix_norm(const float* __restrict__ h, const float* __restrict__ w, int wstride, const float* __restrict__ norm, float* __restrict__ x, float eps) {
    constexpr int EACH = D / 4 / 256;
    __shared__ double sm[8];
    const int t = blockIdx.x;
    const float4* hv = (const float4*) (h + (size_t) t * HC * D);
    const float4 wv = *(const float4*) (w + (size_t) t * wstride);
    const float ws[HC] = {wv.x, wv.y, wv.z, wv.w};
    float4 v[EACH];
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < EACH; ++j) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4 b = hv[s * (D / 4) + threadIdx.x + j * 256];
            a = make_float4(a.x + ws[s] * b.x, a.y + ws[s] * b.y, a.z + ws[s] * b.z, a.w + ws[s] * b.w);
        }
        v[j] = a;
        q += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float r = (float) (1.0 / sqrt(block_sum((double) q, sm) / D + (double) eps));
#pragma unroll
    for (int j = 0; j < EACH; ++j) {
        const int i = threadIdx.x + j * 256;
        const float4 a = v[j], n = ((const float4*) norm)[i];
        ((float4*) (x + (size_t) t * D))[i] = make_float4(a.x * r * n.x, a.y * r * n.y, a.z * r * n.z, a.w * r * n.w);
    }
}

// h[t][k][e] = post[k] y[t][e] + sum_j comb[j][k] h[t][j][e], in place. grid (D / 256, S), block 256.
__global__ void k_hc_post(const float* __restrict__ y, const float* __restrict__ mix, float* __restrict__ h) {
    const int t = blockIdx.y, e = blockIdx.x * 256 + threadIdx.x;
    const float *m = mix + t * MIX, yv = y[(size_t) t * D + e];
    float r[HC], *hv = h + (size_t) t * HC * D + e;
#pragma unroll
    for (int j = 0; j < HC; ++j) r[j] = hv[j * D];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        float a = m[HC + k] * yv;
#pragma unroll
        for (int j = 0; j < HC; ++j) a += m[2 * HC + j * HC + k] * r[j];
        hv[k * D] = a;
    }
}
__global__ void k_copy_pre(const float* __restrict__ mix, float* __restrict__ pre, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S * HC) pre[i] = mix[(size_t) (i / HC) * MIX + i % HC];
}

// Engram apply for stream k, h in place; not for the rows of a picture. grid S, block 1024.
__global__ void k_engram(float* __restrict__ h, const float* __restrict__ key, const float* __restrict__ val, const float* __restrict__ gw, int k,
                         float* __restrict__ gates, float eps, const uint8_t* __restrict__ picture) {
    __shared__ double sm[32];
    const int t = blockIdx.x;
    if (picture && picture[t]) {
        if (gates && threadIdx.x == 0) gates[t * HC + k] = 0.f;
        return;
    }
    float* hk = h + ((size_t) t * HC + k) * D;
    const float *ky = key + (size_t) t * D, *v = val + (size_t) t * D, *wk = gw + (size_t) k * D;
    double sd = 0.0, sh = 0.0, sk = 0.0;
    for (int i = threadIdx.x; i < D; i += 1024) {
        sd += (double) hk[i] * wk[i] * ky[i];
        sh += (double) hk[i] * hk[i];
        sk += (double) ky[i] * ky[i];
    }
    sd = block_sum(sd, sm);
    sh = block_sum(sh, sm);
    sk = block_sum(sk, sm);
    const double dot = sd * (1.0 / sqrt(sh / D + eps)) * (1.0 / sqrt(sk / D + eps)) / sqrt((double) D);
    const float g = (float) (1.0 / (1.0 + exp(-copysign(sqrt(fmax(fabs(dot), 1e-6)), dot))));
    if (threadIdx.x == 0) gates[t * HC + k] = g;
    for (int i = threadIdx.x; i < D; i += 1024) hk[i] += g * v[i];
}

// ---------------------------------------------------------------- q and window rows
__global__ void k_qnorm(const float* __restrict__ norm, float* __restrict__ q, float eps) {  // in place; grid S, block 256
    __shared__ double sm[8];
    float* v = q + (size_t) blockIdx.x * QL;
    double a = 0.0;
    for (int i = threadIdx.x; i < QL; i += 256) a += (double) v[i] * v[i];
    const double r = 1.0 / sqrt(block_sum(a, sm) / QL + eps);
    for (int i = threadIdx.x; i < QL; i += 256) v[i] = (float) ((double) v[i] * r) * norm[i];
}
// Window KV row: norm, rope, FP8. grid S, block 512.
__global__ void k_kv(const float* __restrict__ kvr, const float* __restrict__ norm, const double2* __restrict__ cs, uint8_t* __restrict__ out, float eps) {
    __shared__ double sm[16];
    __shared__ float row[HD];
    const int t = blockIdx.x, i = threadIdx.x;
    const float v = kvr[(size_t) t * HD + i];
    const double r = 1.0 / sqrt(block_sum((double) v * v, sm) / HD + eps);
    row[i] = (float) ((double) v * r) * norm[i];
    __syncthreads();
    if (i < NF) {
        const double2 c = cs[t * NF + i];
        rot(row[HD - RD + 2 * i], row[HD - RD + 2 * i + 1], c.x, c.y);
    }
    __syncthreads();
    pk_fp8_store(row[i], i, out + (size_t) t * PK_FP8_ROW);
}
// Rope on the last 64 values of every head of q. grid (NH * NF / 256, S), block 256.
__global__ void k_rope_q(__half* __restrict__ q, const double2* __restrict__ cs) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, h = j / NF, i = j % NF;
    __half2* v = (__half2*) (q + (size_t) t * QB + (size_t) h * HD + HD - RD + 2 * i);
    const double2 c = cs[t * NF + i];
    float2 p = __half22float2(*v);
    rot(p.x, p.y, c.x, c.y);
    *v = __float22half2_rn(p);
}
// The last rows of the slice into the ring / the compressor's partial group. grid rows, block PK_FP8_ROW / 16 resp. 512.
__global__ void k_ring_save(const uint8_t* __restrict__ src, uint8_t* __restrict__ ring, int first, int p0) {
    const int t = first + blockIdx.x;
    ((uint4*) (ring + (size_t) pk_ring_slot(p0 + t, DSRA_RING) * PK_FP8_ROW))[threadIdx.x] = ((const uint4*) (src + (size_t) t * PK_FP8_ROW))[threadIdx.x];
}
__global__ void k_grp_save(const float* __restrict__ src, float* __restrict__ grp, int first, int p0) {
    const int t = first + blockIdx.x;
    grp[(size_t) ((p0 + t) % DSRA_GRP_SLOTS) * HD + threadIdx.x] = src[(size_t) t * HD + threadIdx.x];
}

// ---------------------------------------------------------------- compressor + index key (as k_comp of the compressor kernels, packed output)
// Group g = g0 + block. Its positions are in the slice (ckr / cgr) or, before p0, in the partial-group buffers. block 512.
__device__ __forceinline__ float dot64(const float* __restrict__ w, const float* __restrict__ x) {
    float s = 0.f;
#pragma unroll 8
    for (int i = 0; i < 64; ++i) s += w[i] * x[i];
    return s;
}
struct CompArgs {
    const float *ckr, *cgr, *grp_kv, *grp_gate, *norm, *ix_k, *ix_k_norm, *freqs;
    uint8_t *rows, *keys;
    float* lat;
    int R, g0, p0;
    float eps;
};
__global__ void k_comp(CompArgs a) {
    __shared__ double sm[16];
    __shared__ float v[HD], part[IHD * 8], k[IHD];
    const int e = threadIdx.x, g = a.g0 + blockIdx.x, R = a.R;
    float x;
    if (R == 1) {
        x = a.ckr[(size_t) (g - a.p0) * HD + e];
    } else {
        float kv[DSRA_GRP_SLOTS], gs[DSRA_GRP_SLOTS], m = -INFINITY;
        for (int s = 0; s < R; ++s) {
            const int q = g * R + s;
            const size_t at = (size_t) (q >= a.p0 ? q - a.p0 : q % DSRA_GRP_SLOTS) * HD + e;
            kv[s] = (q >= a.p0 ? a.ckr : a.grp_kv)[at];
            gs[s] = (q >= a.p0 ? a.cgr : a.grp_gate)[at];
            m = fmaxf(m, gs[s]);
        }
        double w[DSRA_GRP_SLOTS], den = 0.0, acc = 0.0;
        for (int s = 0; s < R; ++s) den += w[s] = exp((double) (gs[s] - m));
        for (int s = 0; s < R; ++s) acc += (double) kv[s] * (w[s] / den);
        x = (float) acc;
    }
    const double r = 1.0 / sqrt(block_sum((double) x * x, sm) / HD + (double) a.eps);
    v[e] = (float) ((double) x * r) * a.norm[e];
    if (a.lat) a.lat[(size_t) blockIdx.x * HD + e] = v[e];
    __syncthreads();
    // index key from the latent before its rope
    for (int q = e; q < IHD * 8; q += HD) part[q] = dot64(a.ix_k + (size_t) (q >> 3) * HD + (q & 7) * 64, v + (q & 7) * 64);
    __syncthreads();
    float kk = 0.f;
    if (e < IHD) {
        double acc = 0.0;
        for (int c = 0; c < 8; ++c) acc += (double) part[e * 8 + c];
        kk = (float) acc;
    }
    const double rk = 1.0 / sqrt(block_sum((double) kk * kk, sm) / IHD + (double) a.eps);
    if (e < IHD) k[e] = (float) ((double) kk * rk) * a.ix_k_norm[e];
    __syncthreads();
    if (e < NF) {
        rope_pair(k[IHD - RD + 2 * e], k[IHD - RD + 2 * e + 1], g * R, a.freqs[e]);
        rope_pair(v[HD - RD + 2 * e], v[HD - RD + 2 * e + 1], g * R, a.freqs[e]);
    }
    __syncthreads();
    uint8_t* key = a.keys + (size_t) g * PK_KEY_ROW;
    if (e < IHD) pk_fp4p_store(k[e], e, key);
    pk_fp4p_pad(e, key);
    pk_fp4_store(v[e], e, a.rows + (size_t) g * PK_FP4_ROW);
}

// ---------------------------------------------------------------- index query and scores
// Query values are E2M1 codes: kept as twice their value (integers -12 .. 12) with half the scale per 32 values, so the products
// with the keys are exact integer dots. grid (16, S), block 256: a warp = 32 values = one FP4 group.
__global__ void k_iq(const float* __restrict__ raw, const double2* __restrict__ cs, signed char* __restrict__ iq8, float* __restrict__ iqs) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x, e = i % IHD;
    float v = raw[(size_t) t * IQ + i];
    if (e >= IHD - RD) {
        const float o = __shfl_xor_sync(0xffffffffu, v, 1);
        const bool odd = e & 1;
        float x = odd ? o : v, y = odd ? v : o;
        const double2 c = cs[t * NF + ((e - (IHD - RD)) >> 1)];
        rot(x, y, c.x, c.y);
        v = odd ? y : x;
    }
    const float s = pk_pow2_ceil(fmaxf(pk_warp_amax(v, 32), 6.f * 1.17549435e-38f) / 6.f);
    const float c = pk_e2m1_value(pk_e2m1_code(fminf(fmaxf(v / s, -6.f), 6.f)));
    iq8[(size_t) t * IQ + i] = (signed char) (int) (2.f * c);
    if ((i & 31) == 0) iqs[(size_t) t * (IQ / 32) + (i >> 5)] = 0.5f * s;
}
__global__ void k_iw(const float* __restrict__ raw, float* __restrict__ iw, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S * IH) iw[i] = (float) ((double) raw[i] * (1.0 / (sqrt((double) IHD) * sqrt((double) IH))));
}

// The products of queries and keys are made on the tensor cores, one instruction for a warp: 16 keys (rows) by 8 queries or heads (columns),
// the 32 values that share a scale, exact sums of whole numbers. With r = lane / 4 and l = lane % 4 a lane brings values 8 l .. 8 l + 7 of rows r
// and r + 8 and of column r, and gets the sums of rows r, r, r + 8, r + 8 with columns 2 l, 2 l + 1, 2 l, 2 l + 1. The sums start at the bits of
// the float TOP, so they come out as the floats TOP + sum and need no conversion.
constexpr float TOP = 12582912.f;  // 1.5 * 2^23: one more in its bits is one more in its value
constexpr uint32_t TOP_BITS = 0x4B400000u;
constexpr int CB = 8;              // compressed rows of a candidate block
constexpr int SQ = 8;              // queries of a block of k_score

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
// 4 E2M1 codes (16 bits of a key row) as 4 signed bytes of twice the value: with both signs from tables, then the right one of each.
__device__ __forceinline__ uint32_t key_bytes(uint32_t n4) {
    const uint32_t size = n4 & 0x7777u;
    return prmt(prmt(0x03020100u, 0x0C080604u, size), prmt(0xFDFEFF00u, 0xF4F8FAFCu, size), (n4 >> 1 & 0x4444u) | 0x3210u);
}
// What a lane has of 16 keys: its values of rows r and r + 8 for each scale, and the scales of the two.
struct Keys16 {
    uint32_t v[4][4];
    float s[4][2];
};
// g[j]: the key in row r + 8 j; zeros where on[j] is false.
__device__ __forceinline__ Keys16 load_keys(const uint8_t* keys, const int (&g)[2], const bool (&on)[2], int l) {
    Keys16 k;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t* const key = (const uint32_t*) (keys + (size_t) g[j] * PK_KEY_ROW);
        const uint32_t e = on[j] ? key[16] : 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t c = on[j] ? key[4 * b + l] : 0u;
            k.v[b][j] = key_bytes(c);
            k.v[b][2 + j] = key_bytes(c >> 16);
            k.s[b][j] = 0.5f * pk_ue8m0_value((uint8_t) (e >> (8 * b)));
        }
    }
    return k;
}
// d = max(q . k, 0) of the lane's two keys with its two columns: q[b][column][l] the values, s[2 b + column] the scales, summed in the order of b.
__device__ __forceinline__ void head_dots(float (&d)[4], const Keys16& k, const uint2 (&q)[4][8][4], const float (&s)[8], int r, int l) {
    const float4 s0 = *(const float4*) s, s1 = *(const float4*) (s + 4);
    const float sv[4][2] = {{s0.x, s0.y}, {s0.z, s0.w}, {s1.x, s1.y}, {s1.z, s1.w}};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint2 v = q[b][r][l];
        uint32_t c[4];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(k.v[b][0]), "r"(k.v[b][1]), "r"(k.v[b][2]), "r"(k.v[b][3]), "r"(v.x), "r"(v.y), "r"(TOP_BITS));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = fmaf(__uint_as_float(c[i]), k.s[b][i >> 1], -TOP * k.s[b][i >> 1]);  // exact, a scale is a power of two
            d[i] = b == 0 ? x * sv[b][i & 1] : fmaf(x, sv[b][i & 1], d[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = fmaxf(d[i], 0.f);
}

struct ScoreArgs {
    const signed char* iq8;     // T x IQ values, the scales of every 32 of them, the weights of the heads
    const float *iqs, *iw;
    const uint8_t* keys;
    int n, T, each;             // compressed rows, queries, compressed rows of a block (a multiple of 128)
    int pos0, R;                // row t may choose the first (pos0 + t + 1) / R compressed rows
    float* score;               // T x stride
    size_t stride;
    float* bmax;                // T x bstride or NULL: the largest score of every CB rows, of those that row t may choose
    size_t bstride;
};
// score[t][g] = sum_h max(q_h . k_g, 0) iw_h. A lane makes 4 scores at a time and goes through the heads: the order of the float sums, eight heads and
// then the four eighths, decides the last bits. grid (ceil(n / each), ceil(T / SQ)), block 256.
__global__ void __launch_bounds__(256, 2) k_score(ScoreArgs a) {
    __shared__ __align__(16) uint2 qd[IH][4][SQ][4];    // [head][32 values][query][l]
    __shared__ __align__(16) float qs[IH][4][8];        // [head][l][scale, query]
    __shared__ __align__(8) float hw[IH][SQ];
    const int tid = threadIdx.x, r = (tid & 31) >> 2, l = tid & 3, t0 = blockIdx.y * SQ;
#pragma unroll
    for (int i = tid; i < SQ * IQ / 16; i += 256) {  // neighbours read what lies side by side
        const int t = i / (IQ / 16), h = i / 8 % IH, p = i % 8;
        ((uint4*) qd[h][p >> 1][t])[p & 1] = t0 + t < a.T ? ((const uint4*) (a.iq8 + (size_t) t0 * IQ))[i] : make_uint4(0, 0, 0, 0);
    }
    {
        const int t = tid / IH, h = tid % IH;
        const size_t i = (size_t) t0 * IH + tid;
        const bool on = t0 + t < a.T;
        const float4 v = on ? ((const float4*) a.iqs)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        float* const to = qs[h][t >> 1] + (t & 1);
        to[0] = v.x; to[2] = v.y; to[4] = v.z; to[6] = v.w;
        hw[h][t] = on ? a.iw[i] : 0.f;
    }
    __syncthreads();
    // of the lane's two queries: how many rows they may choose from, whether they are there, where their results go
    const int t = t0 + 2 * l, own[2] = {(a.pos0 + t + 1) / a.R, (a.pos0 + t + 2) / a.R};
    const bool in[2] = {t < a.T, t + 1 < a.T}, blocks = a.bmax != nullptr;
    float* const score[2] = {a.score + (size_t) t * a.stride, a.score + (size_t) (t + 1) * a.stride};
    float* const bmax[2] = {a.bmax + (size_t) t * a.bstride, a.bmax + (size_t) (t + 1) * a.bstride};
    const int g1 = blockIdx.x * a.each, end = min(g1 + a.each, a.n);
    for (int g0 = g1 + (tid >> 5) * 16; g0 < end; g0 += 128) {
        const int g[2] = {g0 + r, g0 + 8 + r};
        const bool on[2] = {g[0] < a.n, g[1] < a.n};
        const Keys16 k = load_keys(a.keys, g, on, l);
        float sum[4];
#pragma unroll
        for (int e = 0; e < IH; e += 8) {
            float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
            for (int h = e; h < e + 8; ++h) {
                float d[4];
                head_dots(d, k, qd[h], qs[h][l], r, l);
                const float2 w = *(const float2*) (hw[h] + 2 * l);
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] = fmaf(d[i], i & 1 ? w.y : w.x, p[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] = e ? sum[i] + p[i] : p[i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (on[i >> 1] && in[i & 1]) score[i & 1][g[i >> 1]] = sum[i];
        if (!blocks) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float m = g[i >> 1] < own[i & 1] ? sum[i] : -INFINITY;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (r == 0 && on[i >> 1] && in[i & 1]) bmax[i & 1][g[i >> 1] / CB] = m;
        }
    }
}

// In a long conversation a row has 16,384 candidates among hundreds of thousands: only these are scored then, as k_score does it. A row has a list of its candidate
// blocks (k_cand_list); score[t][j] is that of row j % CB of block list[t][j / CB].
struct CandArgs {
    const uint32_t* bits;       // T x words: bit b = block b is a candidate
    size_t words;
    uint32_t* list;             // T x most, rising
    int* count;                 // T
    int most;                   // most blocks a row has
    int pos0, R;                // row t may choose the first (pos0 + t + 1) / R compressed rows
};
__global__ void k_cand_list(CandArgs a) {  // grid T, block 512
    constexpr int TH = 512;
    __shared__ int ws[TH / 32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nb = ((a.pos0 + t + 1) / a.R + CB - 1) / CB, nw = (nb + 31) / 32;
    const uint32_t* const b = a.bits + (size_t) t * a.words;
    int base = 0;
    for (int i0 = 0; i0 < nw; i0 += TH) {
        const int i = i0 + tid;
        uint32_t m = i < nw ? b[i] : 0u;
        const int own = __popc(m);
        int at = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, at, o);
            if (lane >= o) at += v;
        }
        if (lane == 31) ws[w] = at;
        __syncthreads();
        at += base - own;
        for (int q = 0; q < TH / 32; ++q) {
            if (q < w) at += ws[q];
            base += ws[q];
        }
        for (; m; m &= m - 1, ++at)
            if (at < a.most) a.list[(size_t) t * a.most + at] = i * 32 + __ffs((int) m) - 1;
        __syncthreads();
    }
    if (tid == 0) a.count[t] = base < a.most ? base : a.most;
}
// The 8 columns are heads of the one row here, two neighbours of each eighth: in the end a lane has had all of an eighth (l), in their order.
// grid (ceil(most * CB / CKEYS), T), block 128: a warp takes two candidate blocks at a time.
constexpr int CKEYS = 1024;
__global__ void k_score_cand(CandArgs a, const signed char* __restrict__ iq8, const float* __restrict__ iqs, const float* __restrict__ iw, const uint8_t* __restrict__ keys,
                             float* __restrict__ score) {
    __shared__ __align__(16) uint2 qd[4][4][8][4];      // [two neighbours][32 values][eighth, head][l]
    __shared__ __align__(16) float qs[4][4][8];         // [two neighbours][eighth][scale, head]
    __shared__ __align__(8) float hw[4][8];
    const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, l = lane & 3, t = blockIdx.y, j0 = blockIdx.x * CKEYS, m = a.count[t] * CB, n = (a.pos0 + t + 1) / a.R;
    if (j0 >= m) return;
#pragma unroll
    for (int i = tid; i < IH * (IHD / 16); i += 128) {
        const int h = i >> 3, p = i & 7;
        ((uint4*) qd[(h & 7) >> 1][p >> 1][(h >> 3) * 2 + (h & 1)])[p & 1] = ((const uint4*) (iq8 + ((size_t) t * IH + h) * IHD))[p];
    }
    {
        const int h = tid >> 2, b = tid & 3;
        qs[(h & 7) >> 1][h >> 3][2 * b + (h & 1)] = iqs[((size_t) t * IH + h) * 4 + b];
        if (b == 0) hw[(h & 7) >> 1][(h >> 3) * 2 + (h & 1)] = iw[(size_t) t * IH + h];
    }
    __syncthreads();
    const uint32_t* const list = a.list + (size_t) t * a.most;
    float* const to = score + (size_t) t * a.most * CB;
    const int end = min(j0 + CKEYS, m);
    for (int x = j0 + (tid >> 5) * 16; x < end; x += 64) {
        int g[2];
        bool on[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            g[j] = x + 8 * j < m ? (int) list[x / CB + j] * CB + r : n;
            on[j] = g[j] < n;
        }
        const Keys16 k = load_keys(keys, g, on, l);
        float p[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d[4];
            head_dots(d, k, qd[h], qs[h][l], r, l);
            const float2 w = *(const float2*) (hw[h] + 2 * l);
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i >> 1] = fmaf(d[i], i & 1 ? w.y : w.x, p[i >> 1]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float sum = __shfl_sync(0xffffffffu, p[j], lane - l);
#pragma unroll
            for (int e = 1; e < 4; ++e) sum += __shfl_sync(0xffffffffu, p[j], lane - l + e);
            if (l == 0 && x + 8 * j < m) to[x + 8 * j + r] = on[j] ? sum : -INFINITY;
        }
    }
}

// ---------------------------------------------------------------- exact top-k of one row (ops.rs topk_sorted)
// The k-th largest key is found digit by digit (11 + 11 + 10 bits of an order-preserving integer), then the values are walked in
// index order: larger keys are taken, equal ones until k is reached (a tie goes to the lower index). -inf / NaN are never taken.
// Among hundreds of thousands only the blocks of CB values count whose largest one can be among the k.
constexpr int BINS = 2048, TKB = 512;
constexpr int FLY = 4;      // loads that a thread has on their way at a time
struct TopkMem {
    unsigned hist[BINS];
    int ws[TKB / 32], need;
    uint32_t key;
};
__device__ __forceinline__ uint32_t topk_key(float f) {  // 0 = never taken
    if (!(f > -INFINITY)) return 0u;
    const uint32_t u = __float_as_uint(f == 0.f ? 0.f : f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
// The sum of `mine`, the same in all lanes of a warp, over the warps before this one; all: over all of them.
__device__ __forceinline__ int warps_before(int mine, int& all, int* ws) {
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) ws[w] = mine;
    __syncthreads();
    int before = 0;
    all = 0;
    for (int q = 0; q < TKB / 32; ++q) {
        if (q < w) before += ws[q];
        all += ws[q];
    }
    __syncthreads();
    return before;
}
// The k-th largest key of value(0) .. value(n - 1); need: how many of those that have it belong to the k largest. 0 and none if there are no more
// than k to take. With two digits instead of three: the least key that begins as it does.
template <class V>
__device__ uint32_t kth_key(V value, int n, int k, int digits, int& need, TopkMem& m) {
    const int tid = threadIdx.x, lane = tid & 31;
    uint32_t key = 0;
    need = k;
    for (int pass = 0; pass < digits; ++pass) {
        const int bits = pass < 2 ? 11 : 10, shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        for (int b = tid; b < BINS; b += TKB) m.hist[b] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += FLY * TKB) {
            float v[FLY];
#pragma unroll
            for (int j = 0; j < FLY; ++j) v[j] = i + j * TKB < n ? value(i + j * TKB) : -INFINITY;
#pragma unroll
            for (int j = 0; j < FLY; ++j) {
                const uint32_t x = topk_key(v[j]);
                if (x && (pass == 0 || (x >> (shift + bits)) == key)) atomicAdd(&m.hist[(x >> shift) & ((1u << bits) - 1)], 1u);
            }
        }
        __syncthreads();
        // thread i holds bins 2047 - 4 i .. 2044 - 4 i: prefix sums run from the largest digit down
        int c = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) c += (int) m.hist[BINS - 1 - 4 * tid - q];
        int cum = c, all;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, cum, o);
            if (lane >= o) cum += v;
        }
        cum += warps_before(__shfl_sync(0xffffffffu, cum, 31), all, m.ws) - c;
        if (pass == 0 && all <= k) {
            need = 0;
            return 0u;
        }
        if (cum < need && need <= cum + c)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cq = (int) m.hist[BINS - 1 - 4 * tid - q];
                if (cum < need && need <= cum + cq) { m.key = (key << bits) | (uint32_t) (BINS - 1 - 4 * tid - q); m.need = need - cum; }
                cum += cq;
            }
        __syncthreads();
        key = m.key;
        need = m.need;
        __syncthreads();
    }
    return digits < 3 ? key << 10 : key;
}
// Calls out(p, i) for every value i with a larger key and for the first `need` with this one, in index order (p = 0, 1, ..), and returns their number.
// bits: NULL or `words` words, in which these values get a one and the others a zero.
template <class V, class Out>
__device__ int pick(V value, int n, uint32_t key, int need, uint32_t* bits, size_t words, Out out, TopkMem& m) {
    const int tid = threadIdx.x, lane = tid & 31;
    const unsigned below = (1u << lane) - 1;
    int count = 0;
    for (int i1 = 0; i1 < n; i1 += FLY * TKB) {
        const int i0 = i1 + (tid >> 5) * 32 * FLY + lane;  // a warp has 32 FLY neighbours
        uint32_t x[FLY];
        float v[FLY];
#pragma unroll
        for (int j = 0; j < FLY; ++j) v[j] = i0 + 32 * j < n ? value(i0 + 32 * j) : -INFINITY;
#pragma unroll
        for (int j = 0; j < FLY; ++j) x[j] = topk_key(v[j]);
        unsigned eq[FLY] = {}, sel[FLY];
        int rank = 0, all;
        if (need) {
            int c = 0;
#pragma unroll
            for (int j = 0; j < FLY; ++j) c += __popc(eq[j] = __ballot_sync(0xffffffffu, x[j] == key));
            rank = warps_before(c, all, m.ws);
        }
        int c = 0;
#pragma unroll
        for (int j = 0; j < FLY; ++j) {
            sel[j] = __ballot_sync(0xffffffffu, x[j] > key || ((eq[j] >> lane & 1u) && rank + __popc(eq[j] & below) < need));
            rank += __popc(eq[j]);
            c += __popc(sel[j]);
        }
        if (need) need = max(need - all, 0);
        int at = count + warps_before(c, all, m.ws);
        count += all;
#pragma unroll
        for (int j = 0; j < FLY; ++j) {
            const int i = i0 + 32 * j;
            if (bits && lane == 0 && (size_t) (i >> 5) < words) bits[i >> 5] = sel[j];
            if (sel[j] >> lane & 1u) out(at + __popc(sel[j] & below), i);
            at += __popc(sel[j]);
        }
    }
    __syncthreads();
    return count;
}

struct TopkArgs {
    const float* v;             // T x stride
    size_t stride;
    const uint32_t* mask;       // T x mask_words or NULL: only the values of blocks whose bit is set count
    size_t mask_words;
    const float* bmax;          // T x bstride or NULL: the largest value of each block
    size_t bstride;
    int pos0, R;                // row t has (pos0 + t + 1) / R values
    int k;
    int *idx, *cnt;             // T x DSRA_TOPK, T
    CandArgs of = {};           // with a list: the values are those of its candidates, in their order (k_score_cand)
};
constexpr int NEAR = 640;       // room for the blocks that count: k, and more if some of them have the same largest value
__global__ void k_topk(TopkArgs a) {  // grid T, block 512
    __shared__ TopkMem m;
    __shared__ float near[NEAR * CB];
    __shared__ int from[NEAR];
    const int t = blockIdx.x, tid = threadIdx.x, n = a.of.list ? a.of.count[t] * CB : (a.pos0 + t + 1) / a.R, nb = (n + CB - 1) / CB;
    const float* const v = a.v + (size_t) t * a.stride;
    int* const idx = a.idx + (size_t) t * DSRA_TOPK;
    int need, count, blocks = NEAR + 1;
    if (a.bmax && nb > 2 * a.k) {
        // At least k values reach the k-th largest of the blocks' largest values, so the k largest are in blocks that do.
        const float* const bmax = a.bmax + (size_t) t * a.bstride;
        const auto value = [=](int b) { return bmax[b]; };
        if (const uint32_t least = kth_key(value, nb, a.k, 2, need, m))
            blocks = pick(value, nb, least - 1, 0, nullptr, 0, [&](int p, int b) { if (p < NEAR) from[p] = b; }, m);
    }
    if (blocks <= NEAR) {
        const auto index = [&](int i) { return from[i / CB] * CB + i % CB; };
#pragma unroll
        for (int j = 0; j < NEAR * CB / TKB; ++j)
            if (const int i = tid + j * TKB; i < blocks * CB) near[i] = index(i) < n ? v[index(i)] : -INFINITY;
        __syncthreads();
        const auto value = [&](int i) { return near[i]; };
        const uint32_t key = kth_key(value, blocks * CB, a.k, 3, need, m);
        count = pick(value, blocks * CB, key, need, nullptr, 0, [&](int p, int i) { idx[p] = index(i); }, m);
    } else {
        const uint32_t* const mask = a.mask ? a.mask + (size_t) t * a.mask_words : nullptr;
        const uint32_t* const list = a.of.list ? a.of.list + (size_t) t * a.of.most : nullptr;
        const auto value = [=](int i) { return mask && !(mask[i / CB >> 5] >> (i / CB & 31) & 1u) ? -INFINITY : v[i]; };
        const uint32_t key = kth_key(value, n, a.k, 3, need, m);
        count = pick(value, n, key, need, nullptr, 0, [=](int p, int i) { idx[p] = list ? (int) list[i / CB] * CB + i % CB : i; }, m);
    }
    if (tid == 0) a.cnt[t] = count;
}
// The k blocks with the largest values, as bits; the block of the newest row counts as +inf (ops.rs candidate_rows). grid T, block 512.
__global__ void k_top_blocks(const float* __restrict__ bmax, size_t bstride, int pos0, int R, int k, uint32_t* __restrict__ bits, size_t words) {
    __shared__ TopkMem m;
    const int t = blockIdx.x, nb = ((pos0 + t + 1) / R + CB - 1) / CB;
    const auto value = [=](int b) { return b == nb - 1 ? INFINITY : bmax[(size_t) t * bstride + b]; };
    int need;
    const uint32_t key = kth_key(value, nb, k, 3, need, m);
    pick(value, nb, key, need, bits + (size_t) t * words, words, [](int, int) {}, m);
}
// Rows with n <= top-k take every compressed row. grid T, block 512.
__global__ void k_take_all(int p0, int R, int* __restrict__ idx, int* __restrict__ cnt) {
    const int t = blockIdx.x, i = threadIdx.x, n = (p0 + t + 1) / R;
    if (i < n) idx[(size_t) t * DSRA_TOPK + i] = i;
    if (i == 0) cnt[t] = n;
}

// ---------------------------------------------------------------- attention
// Row t of the slice attends to its window rows max(0, pos - 127) .. pos, then its chosen compressed rows, in this order. Three
// kernels per batch of rows: scores, softmax with the sink, weighted sum (with inverse rope and FP8).
struct AttArgs {
    const __half* q;            // S x QB
    __half* o;                  // S x QB, may be q
    const uint8_t *ring, *kvnew, *rows;
    const int *idx, *cnt;       // NULL for window-only blocks
    const float* sinks;
    const double2* cs;
    // of a batch of queries: the lr rows of each, decoded [lr][512]; scores [lr][nh], weights [lr][nh]; the heads' sums [nh][512]
    __half* r16;
    float* p;
    __half* p16;
    float* sum;
    int p0, t0;
    int nh;                     // heads that are computed; q and o keep room for NH
    int lr;                     // room for rows per query, a multiple of 64
};
// Row r of the list of position pos: its packed bytes and whether it is an FP8 (window) row; NULL past the end.
__device__ __forceinline__ const uint8_t* att_row(const AttArgs& a, int t, int nw, int n, int r, bool& fp8) {
    const int pos = a.p0 + t;
    fp8 = r < nw;
    if (r >= n) return nullptr;
    if (!fp8) return a.rows + (size_t) a.idx[(size_t) t * DSRA_TOPK + r - nw] * PK_FP4_ROW;
    const int p = pos + 1 - nw + r;
    return p >= a.p0 ? a.kvnew + (size_t) (p - a.p0) * PK_FP8_ROW : a.ring + (size_t) pk_ring_slot(p, DSRA_RING) * PK_FP8_ROW;
}
__device__ __forceinline__ void att_load16(const uint8_t* row, bool fp8, int c, float v[16]) {
    if (!row) {
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = 0.f;
    } else if (fp8) pk_fp8_load16(row, c, v);
    else pk_fp4_load16(row, c, v);
}

// The rows of each query in fp16 (their FP8 and FP4 values fit exactly), zeros behind the last. grid (lr / 64, batch), block 256.
__global__ void k_att_rows(AttArgs a) {
    const int tb = blockIdx.y, t = a.t0 + tb, r0 = blockIdx.x * 64;
    const int nw = pk_ring_count(a.p0 + t), n = nw + (a.cnt ? a.cnt[t] : 0);
    for (int g = threadIdx.x; g < 64 * HD / 16; g += 256) {
        const int r = r0 + (g >> 5), c = g & 31;
        bool fp8;
        const uint8_t* row = att_row(a, t, nw, n, r, fp8);
        float v[16];
        att_load16(row, fp8, c, v);
        __half2 h[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) h[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
        uint4* to = (uint4*) (a.r16 + ((size_t) tb * a.lr + r) * HD + c * 16);
        to[0] = ((const uint4*) h)[0];
        to[1] = ((const uint4*) h)[1];
    }
}
// p16[r][h] = softmax of p[.][h] with the sink in the denominator, 0 behind the last row. grid (nh / 8, batch), block 256: thread = one head,
// every 32nd row, which it keeps in registers.
__global__ void k_att_softmax(AttArgs a) {
    constexpr int WAYS = 32, EACH = ATT_ROWS / WAYS;
    __shared__ float sm[WAYS][8];
    const int tb = blockIdx.y, t = a.t0 + tb, hl = threadIdx.x & 7, h = blockIdx.x * 8 + hl, w = threadIdx.x >> 3;
    const int n = pk_ring_count(a.p0 + t) + (a.cnt ? a.cnt[t] : 0), each = a.lr / WAYS;
    const float* p = a.p + ((size_t) tb * a.lr + w) * a.nh + h;
    __half* out = a.p16 + ((size_t) tb * a.lr + w) * a.nh + h;
    float v[EACH], m = -INFINITY;
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (i < each) {
            v[i] = w + i * WAYS < n ? p[(size_t) i * WAYS * a.nh] : -INFINITY;
            m = fmaxf(m, v[i]);
        }
    sm[w][hl] = m;
    __syncthreads();
    for (int i = 0; i < WAYS; ++i) m = fmaxf(m, sm[i][hl]);
    const float sink = a.sinks[h];
    m = fmaxf(m, fmaxf(sink, -1e30f));
    __syncthreads();
    float den = 0.f;
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (i < each) den += v[i] = expf(v[i] - m);
    sm[w][hl] = den;
    __syncthreads();
    den = expf(sink - m);
    for (int i = 0; i < WAYS; ++i) den += sm[i][hl];
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (i < each) out[(size_t) i * WAYS * a.nh] = __float2half_rn(v[i] / den);
}
// o[h] = fp8(rope^-1(sum[h])). grid (nh / 8, batch), block 256: a warp takes 32 values, the group with one FP8 scale (ops.rs fp8_round
// "quant 1"); fp16 holds the results exactly.
__global__ void k_att_out(AttArgs a) {
    const int tb = blockIdx.y, t = a.t0 + tb, lane = threadIdx.x & 31;
    const float* sum = a.sum + ((size_t) tb * a.nh + blockIdx.x * 8) * HD;
    __half* o = a.o + (size_t) t * QB + blockIdx.x * 8 * HD;
    for (int g = threadIdx.x >> 5; g < 8 * HD / 32; g += 8) {
        const int i = g * 32 + lane, d = i % HD;
        float v;
        if (d < HD - RD) v = sum[i];
        else {
            float2 p = *(const float2*) (sum + (i & ~1));
            const double2 c = a.cs[t * NF + (d - (HD - RD)) / 2];
            rot(p.x, p.y, c.x, -c.y);
            v = i & 1 ? p.y : p.x;
        }
        float am = fmaxf(fabsf(v), 1e-4f);
#pragma unroll
        for (int k = 16; k > 0; k >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, k));
        const float s = pk_pow2_ceil(am / 448.f);
        o[i] = __float2half_rn(pk_e4m3_value(pk_e4m3_code(fminf(fmaxf(v / s, -448.f), 448.f))) * s);
    }
}

// ---------------------------------------------------------------- router (ops.rs route_score / route_pick / route_weights): grid S, block 384
// bias_pic: of the rows that `picture` marks, if there are both. RANKS > KE: also the experts that come behind the six, and the scores of all of them.
template <int RANKS>
__global__ void k_route(const float* __restrict__ logits, const float* __restrict__ bias, const float* __restrict__ bias_pic, const uint8_t* __restrict__ picture,
                        float* __restrict__ score, uint16_t* __restrict__ picks, float* __restrict__ rw, float scale, uint16_t* __restrict__ behind, float* __restrict__ scores) {
    __shared__ float sv[NE], bv[NE / 32];
    __shared__ int bi[NE / 32];
    const int t = blockIdx.x, e = threadIdx.x;
    const float l = logits[(size_t) t * NE + e], s = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    sv[e] = s;
    if (score) score[(size_t) t * NE + e] = s;
    float key = s + (picture && bias_pic && picture[t] ? bias_pic : bias)[e];
    if (!isfinite(key)) key = -INFINITY;
    bool taken = false;
    int pk[RANKS];
    for (int r = 0; r < RANKS; ++r) {
        // argmax over the experts not taken: larger key first, lower index on a tie; idx = NE marks "none"
        float v = key;
        int idx = taken ? NE : e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (i2 < NE && (idx == NE || v2 > v || (v2 == v && i2 < idx))) { v = v2; idx = i2; }
        }
        __syncthreads();
        if ((e & 31) == 0) { bv[e >> 5] = v; bi[e >> 5] = idx; }
        __syncthreads();
        float best = 0.f;
        int b = NE;
        for (int w = 0; w < NE / 32; ++w)
            if (bi[w] < NE && (b == NE || bv[w] > best || (bv[w] == best && bi[w] < b))) { best = bv[w]; b = bi[w]; }
        pk[r] = b;
        if (e == b) taken = true;
    }
    if (e) return;
    float sum = 0.f;
    for (int r = 0; r < KE; ++r) sum += sv[pk[r]];
    for (int r = 0; r < KE; ++r) {
        picks[t * KE + r] = (uint16_t) pk[r];
        if (rw) rw[t * KE + r] = sv[pk[r]] / (sum + 1e-20f) * scale;
    }
    if (RANKS == KE) return;
    for (int r = 0; r < RANKS; ++r) scores[t * RANKS + r] = sv[pk[r]];
    for (int r = KE; r < RANKS; ++r) behind[t * (RANKS - KE) + r - KE] = (uint16_t) pk[r];
}
__global__ void k_count(const uint16_t* __restrict__ picks, int n, unsigned* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(count + picks[i], 1u);
}
// Row t of gu: the fs gate products, then the fs up products.
__global__ void k_swiglu(const float* __restrict__ gu, int fs, __half* __restrict__ h, size_t n, float lim) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* v = gu + i / fs * 2 * fs + i % fs;
    const float g = fminf(v[0], lim), u = fminf(fmaxf(v[fs], -lim), lim);
    h[i] = __float2half_rn(g / (1.f + expf(-g)) * u);
}
__global__ void k_half(const float4* __restrict__ x, uint2* __restrict__ h, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 v = x[i];
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    h[i] = make_uint2(*(const unsigned*) &a, *(const unsigned*) &b);
}

// ---------------------------------------------------------------- workspace
struct Ws {
    void* buf[DSRA_NBUF] = {};
    uint64_t size[DSRA_NBUF] = {};
    float *dec, *kvr, *logits, *att_p, *att_sum, *bmax, *iw_raw;
    __half *att_r, *att_w;
    __half* x16;   // rows as an fp16 product takes them
    uint16_t* gpicks;   // dsra_guess: picks of the rows, how often each expert was picked
    unsigned* gcount;
    float* part;   // pieces of the fp32 products
    double2* cs;
    int max_s;
    int64_t max_b, max_rows;
    uint64_t score_n, total = 0;
    uint8_t* mem = nullptr;  // given memory (next free byte) and its end; count: only add up the sizes
    uint8_t* mem_end = nullptr;
    bool count = false;
    bool keep, prof = false;
    double ms[DSRA_NSTAGE] = {};
    std::chrono::steady_clock::time_point t0;
    std::vector<void*> all;
    float* moments[5] = {};  // dsra_ws_moments
};
int32_t alloc(Ws* w, void** p, uint64_t bytes) {
    bytes = (bytes + 255) / 256 * 256;
    w->total += bytes;
    if (w->count) return 0;
    if (w->mem) {
        BAD(bytes > (uint64_t) (w->mem_end - w->mem), "dsra: the given memory is too small");
        *p = w->mem;
        w->mem += bytes;
    } else {
        CK(cudaMalloc(p, bytes));
        w->all.push_back(*p);
    }
    if (w->keep) CK(cudaMemset(*p, 0xff, bytes));  // a value nobody wrote must show up as NaN in the checks
    return 0;
}
int32_t stage(Ws* w, int i, cudaStream_t s) {  // i < 0: start
    if (!w->prof) return 0;
    CK(cudaStreamSynchronize(s));
    const auto now = std::chrono::steady_clock::now();
    if (i >= 0) w->ms[i] += std::chrono::duration<double, std::milli>(now - w->t0).count();
    w->t0 = now;
    return 0;
}
unsigned blocks(size_t n, unsigned per) { return (unsigned) ((n + per - 1) / per); }
constexpr int GH = NH / OG;  // heads of an output group

// Rows and columns of a matrix as this card has it.
Shape shape(const DsraLayer* l, int id) {
    Shape s = SHAPE[id];
    if (id == DSRA_Q_B) s.rows = l->nh * HD;
    if (id == DSRA_OUT_A) s.rows = l->nh / GH * OL;
    if (id == DSRA_OUT_B) s.k = l->nh / GH * OL;
    if (id == DSRA_SH_GATE || id == DSRA_SH_UP) s.rows = l->fs;
    if (id == DSRA_SH_DOWN) s.k = l->fs;
    return s;
}

// The bytes of rows r0 .. r0 + rows of matrix `id`.
int32_t rows_of(const DsraLayer* l, int id, int r0, int rows, const uint8_t** src, uint64_t* bytes) {
    const DsraMat& m = l->mat[id];
    BAD(!m.p, "dsra: a matrix this block needs is missing");
    const int k = shape(l, id).k;
    int32_t bv = 0, bb = 0;
    CKD(dsc_dequant_info((int32_t) m.fmt, &bv, &bb));
    BAD(k % bv != 0, "dsra: row length is not a whole number of blocks");
    const uint64_t rb = (uint64_t) k / bv * bb;
    *src = (const uint8_t*) m.p + r0 * rb;
    *bytes = rb * rows;
    return 0;
}
// c = rows r0 .. r0 + rows of matrix `id` (rows = 0: all) times x in fp32: decoded first unless it is F32.
int32_t prod(const DsraLayer* l, int id, const float* x, size_t ldx, int t, float* c, size_t ldc, Ws* w, cudaStream_t s, int r0 = 0, int rows = 0) {
    Shape sh = shape(l, id);
    if (rows) sh.rows = rows;
    const uint8_t* src;
    uint64_t bytes;
    CKD(rows_of(l, id, r0, sh.rows, &src, &bytes));
    const float* wf = (const float*) src;
    if (l->mat[id].fmt != F_F32) {
        BAD((uint64_t) sh.rows * sh.k * 4 > DEC_BYTES, "dsra: a matrix is too large for the scratch buffer in fp32");
        CKD(dsc_dequant((int32_t) l->mat[id].fmt, src, bytes, w->dec, nullptr, s));
        wf = w->dec;
    }
    return gemm(wf, sh.rows, sh.k, x, ldx, t, c, ldc, w->part, s);
}
// Rows r0 .. r0 + rows of matrix `id` in fp16, `at` values into the scratch buffer.
int32_t decode16(const DsraLayer* l, int id, int r0, int rows, size_t at, Ws* w, cudaStream_t s) {
    const uint8_t* src;
    uint64_t bytes;
    CKD(rows_of(l, id, r0, rows, &src, &bytes));
    BAD((at + (uint64_t) rows * shape(l, id).k) * 2 > DEC_BYTES, "dsra: a matrix is too large for the scratch buffer");
    return dsc_dequant((int32_t) l->mat[id].fmt, src, bytes, nullptr, (uint16_t*) w->dec + at, s);
}
// c = the rows x k values in the scratch buffer times x, both fp16.
int32_t prod16(int rows, int k, const __half* x, size_t ldx, int t, void* c, size_t ldc, bool out32, Ws* w, cudaStream_t s) {
    return dsc_gemm({rows, k, t, w->dec, x, (int64_t) ldx, c, (int64_t) ldc, 1, 0, 0, 0, false, out32}, s);
}
// Adds X^T X to the i-th of the second moments if they are wanted, for `n` groups of k values that lie side by side in the rows of x.
int32_t add_moments(Ws* w, int i, const __half* x, size_t ldx, int k, int t, int n, cudaStream_t s) {
    if (!w->moments[i]) return 0;
    return dsc_mul({k, k, t, x, (int64_t) ldx, false, x, (int64_t) ldx, true, w->moments[i], k, false, true, n, k, k, (int64_t) k * k, 1.f, 1.f}, s);
}
int32_t to_half(const float* x, int k, int t, __half* h, cudaStream_t s) {  // k: a multiple of 4
    const size_t n = (size_t) t * k / 4;
    k_half<<<blocks(n, 256), 256, 0, s>>>((const float4*) x, (uint2*) h, n);
    CK(cudaGetLastError());
    return 0;
}
#define FB(id) ((float*) w->buf[id])

int32_t hc_mix(const DsraLayer* l, int fn, int scale, int base, const DsraSlice* sl, float* out, Ws* w, cudaStream_t s) {
    CKD(prod(l, fn, sl->h, HC * D, sl->s, out, MIX, w, s));
    k_hc_split<<<sl->s, 256, 0, s>>>(sl->h, l->vec[scale], l->vec[base], out, l->eps, l->hc_eps, l->hc_iters);
    CK(cudaGetLastError());
    return 0;
}

int32_t engram(const DsraLayer* l, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int S = sl->s;
    // borrowed until the attention half needs them: q for the decoded table rows, the FFN buffers for key and value
    __half* e = (__half*) w->buf[DSRA_Q];
    float *key = FB(DSRA_X_FFN) + sl->at * D, *val = FB(DSRA_MOE) + sl->at * D, *e32 = nullptr;
    // the Engram changes the streams: two cards that share the block must do it with the same bits, so without the library
    const bool shared = l->nh < NH;
    if (shared) {
        e32 = FB(DSRA_OA);  // 8,192 floats a row, not in use yet
        CKD(dsc_dequant(EG_FMT, sl->engram, (uint64_t) S * 24 * DSRA_ENG_ROW, e32, nullptr, s));
    } else CKD(dsc_dequant(EG_FMT, sl->engram, (uint64_t) S * 24 * DSRA_ENG_ROW, nullptr, (uint16_t*) e, s));
    const auto times = [&](int r0, float* c) -> int32_t {
        for (int r = 0; shared && r < D; r += D / 2) CKD(prod(l, DSRA_ENG_KV, e32, EG_IN, S, c + r, D, w, s, r0 + r, D / 2));
        if (shared) return 0;
        CKD(decode16(l, DSRA_ENG_KV, r0, D, 0, w, s));
        return prod16(D, EG_IN, e, EG_IN, S, c, D, true, w, s);
    };
    CKD(times(HC * D, val));
    for (int k = 0; k < HC; ++k) {
        CKD(times(k * D, key));
        k_engram<<<S, 1024, 0, s>>>(sl->h, key, val, l->vec[DSRA_ENG_GATE], k, FB(DSRA_ENG_GATES), l->eps, sl->picture);
        CK(cudaGetLastError());
    }
    if (w->keep) CK(cudaMemcpyAsync(w->buf[DSRA_ENG_IN], sl->h, (size_t) S * HC * D * 4, cudaMemcpyDeviceToDevice, s));
    return 0;
}

int32_t compressor(const DsraLayer* l, const DsraState* st, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int S = sl->s, R = l->ratio, g0 = sl->p0 / R, g1 = (sl->p0 + S) / R;
    CKD(prod(l, DSRA_COMP_KV, FB(DSRA_X_ATTN), D, S, FB(DSRA_CKR), HD, w, s));
    if (R > 1) CKD(prod(l, DSRA_COMP_GATE, FB(DSRA_X_ATTN), D, S, FB(DSRA_CGR), HD, w, s));
    if (g1 > g0) {
        CKD(dsc_dequant((int32_t) l->mat[DSRA_IX_K].fmt, l->mat[DSRA_IX_K].p, (uint64_t) IHD * HD * 2, w->dec, nullptr, s));
        const CompArgs a = {FB(DSRA_CKR), FB(DSRA_CGR), st->grp_kv, st->grp_gate, l->vec[DSRA_COMP_NORM], w->dec, l->vec[DSRA_IX_K_NORM], l->vec[DSRA_FREQS],
                            st->rows, st->keys, w->keep ? FB(DSRA_LAT) : nullptr, R, g0, sl->p0, l->eps};
        k_comp<<<g1 - g0, HD, 0, s>>>(a);
        CK(cudaGetLastError());
    }
    if (R > 1) {
        const int n = S < DSRA_GRP_SLOTS ? S : DSRA_GRP_SLOTS;
        k_grp_save<<<n, HD, 0, s>>>(FB(DSRA_CKR), st->grp_kv, S - n, sl->p0);
        k_grp_save<<<n, HD, 0, s>>>(FB(DSRA_CGR), st->grp_gate, S - n, sl->p0);
        CK(cudaGetLastError());
    }
    return 0;
}

// First row of the slice (or S) for which more than `lim` units of `div` compressed rows exist.
int first_over(const DsraSlice* sl, int R, int64_t lim, int div) {
    const int64_t pos = (lim * div + 1) * R - 1;  // the first position with n = lim * div + 1 rows
    const int64_t t = pos - sl->p0;
    return t < 0 ? 0 : t > sl->s ? sl->s : (int) t;
}

// made: the queries are in the workspace already (dsra_choose).
int32_t indexer(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, bool made, Ws* w, cudaStream_t s) {
    const int S = sl->s, R = l->ratio, p0 = sl->p0;
    BAD(l->topk < 1 || l->topk > DSRA_TOPK || l->cand_block != CB || l->cand_blocks < 1, "dsra: top-k / candidate parameters");
    // rows from tc on have candidate blocks (made or obeyed), rows from ts on need scores; both only ever start, going forward
    const int tc = l->cand_role == DSRA_CAND_NONE ? S : first_over(sl, R, l->cand_blocks, CB);
    int ts = first_over(sl, R, l->topk, 1);
    ts = tc < ts ? tc : ts;
    if (ts > 0) {
        k_take_all<<<ts, DSRA_TOPK, 0, s>>>(p0, R, ch->idx, ch->cnt);
        CK(cudaGetLastError());
    }
    if (ts == S) return 0;
    const int64_t n_max = (p0 + S) / R, nb_max = (n_max + CB - 1) / CB;
    // the score buffer is laid out for this many rows: with keep = 1 longer score rows would run past its end
    BAD(n_max > w->max_rows, "dsra: more compressed rows than the workspace was made for");
    BAD(tc < S && (!ch->cand || ch->cand_words * 32 < nb_max), "dsra: candidate blocks needed but DsraChoice.cand is missing or too small");
    if (!made) {
        CKD(prod(l, DSRA_IX_Q_B, FB(DSRA_QR), QL, S, FB(DSRA_OA), IQ, w, s));
        CKD(prod(l, DSRA_IX_PROJ, FB(DSRA_X_ATTN), D, S, w->iw_raw, IH, w, s));
        k_iq<<<dim3(IQ / 256, S), 256, 0, s>>>(FB(DSRA_OA), w->cs, (signed char*) w->buf[DSRA_IQ8], FB(DSRA_IQS));
        k_iw<<<blocks((size_t) S * IH, 256), 256, 0, s>>>(w->iw_raw, FB(DSRA_IW), S);
        CK(cudaGetLastError());
    }
    CKD(stage(w, 4, s));
    const size_t stride = (size_t) (n_max + 127) / 128 * 128, bstride = stride / CB;
    int batch = (int) (w->score_n / stride < (uint64_t) S ? w->score_n / stride : S);
    BAD(batch < 1, "dsra: score buffer smaller than one row (ws max_rows)");
    if (batch > SQ) batch -= batch % SQ;
    // the rows' scores, lists and counts, when only the candidates are scored
    const int64_t most = (int64_t) l->cand_blocks * CB;
    const bool only = l->cand_role == DSRA_CAND_USE && !w->keep && n_max > 2 * most;
    const int64_t room = most + l->cand_blocks + 1;
    BAD(only && (int64_t) w->score_n < room, "dsra: score buffer smaller than the candidates of one row");
    const signed char* const iq8 = (const signed char*) w->buf[DSRA_IQ8];
    const float *const iqs = FB(DSRA_IQS), *const iw = FB(DSRA_IW);
    for (int t0 = ts; t0 < S;) {
        const size_t q0 = (size_t) t0 * IH;
        int32_t *const idx = ch->idx + (size_t) t0 * DSRA_TOPK, *const cnt = ch->cnt + t0;
        uint32_t* const bits = t0 >= tc ? ch->cand + (size_t) t0 * ch->cand_words : nullptr;
        const size_t words = (size_t) ch->cand_words;
        if (only && t0 >= tc) {
            const int T = (int) (S - t0 < (int64_t) w->score_n / room ? S - t0 : (int64_t) w->score_n / room);
            float* const score = FB(DSRA_SCORE);
            uint32_t* const list = (uint32_t*) (score + T * most);
            const CandArgs c = {bits, words, list, (int*) (list + (size_t) T * l->cand_blocks), l->cand_blocks, p0 + t0, R};
            k_cand_list<<<T, 512, 0, s>>>(c);
            k_score_cand<<<dim3(blocks((size_t) most, CKEYS), T), 128, 0, s>>>(c, iq8 + q0 * IHD, iqs + q0 * 4, iw + q0, st->keys, score);
            CKD(stage(w, 10, s));
            k_topk<<<T, TKB, 0, s>>>(TopkArgs{score, (size_t) most, nullptr, 0, nullptr, 0, p0 + t0, R, l->topk, idx, cnt, c});
            CK(cudaGetLastError());
            CKD(stage(w, 11, s));
            t0 += T;
            continue;
        }
        int T = S - t0 < batch ? S - t0 : batch;
        if (t0 < tc && t0 + T > tc) T = tc - t0;  // a batch is all with or all without candidate blocks
        const int n = (p0 + t0 + T) / R, pos0 = p0 + t0;
        float* score = FB(DSRA_SCORE) + (w->keep ? (size_t) (t0 - ts) * stride : 0);
        const bool make = bits && l->cand_role == DSRA_CAND_MAKE, obey = bits && !make;
        // two blocks or more for every SM, if that is possible with 128 rows each
        const int each = (int) std::min<int64_t>(1024, (int64_t) n * blocks(T, SQ) / 340 / 128 * 128 + 128);
        // the largest score of every CB rows: for the choice of candidate blocks, and in a long conversation for that of rows
        float* const bmax = make || (!obey && n > 2 * l->topk * CB) ? w->bmax : nullptr;
        const ScoreArgs a = {iq8 + q0 * IHD, iqs + q0 * 4, iw + q0, st->keys, n, T, each, pos0, R, score, stride, bmax, bstride};
        k_score<<<dim3(blocks(n, each), blocks(T, SQ)), 256, 0, s>>>(a);
        CK(cudaGetLastError());
        CKD(stage(w, 10, s));
        if (make) k_top_blocks<<<T, TKB, 0, s>>>(bmax, bstride, pos0, R, l->cand_blocks, bits, words);
        k_topk<<<T, TKB, 0, s>>>(TopkArgs{score, stride, obey ? bits : nullptr, words, bmax, bstride, pos0, R, l->topk, idx, cnt});
        CK(cudaGetLastError());
        CKD(stage(w, 11, s));
        t0 += T;
    }
    return 0;
}

int32_t check_rows(const DsraLayer* l, const DsraState* st, const DsraSlice* sl, const Ws* w) {
    BAD(sl->s < 1 || sl->s > w->max_s || sl->p0 < 0, "dsra: rows of the slice (more than the workspace holds?)");
    BAD(sl->at < 0 || sl->at + sl->s > w->max_b, "dsra: the slice lies outside the seam buffers");
    BAD(l->ratio < 0 || l->ratio > DSRA_GRP_SLOTS, "dsra: ratio");
    BAD(l->is_source && (!st->rows || !st->keys), "dsra: a KV source needs room for its rows and keys");
    BAD(l->is_source && l->ratio > 1 && (!st->grp_kv || !st->grp_gate), "dsra: partial-group buffers missing");
    BAD(l->ratio > 0 && ((int64_t) sl->p0 + sl->s) / l->ratio > st->max_rows, "dsra: more compressed rows than the state holds");
    BAD(l->mat[DSRA_ENG_KV].p && !sl->engram, "dsra: Engram rows missing");
    BAD(l->nh < GH || l->nh > NH || l->nh % GH || l->fs < 256 || l->fs > FF || l->fs % 256, "dsra: this card's part of the block");
    return 0;
}

// Engram, then the attention input DSRA_X_ATTN; the rope angles of the slice.
int32_t attention_input(const DsraLayer* l, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int S = sl->s;
    CKD(stage(w, -1, s));
    if (l->mat[DSRA_ENG_KV].p) CKD(engram(l, sl, w, s));
    CKD(stage(w, 0, s));
    k_sincos<<<blocks((size_t) S * NF, 256), 256, 0, s>>>(l->vec[DSRA_FREQS], sl->p0, S, w->cs);
    k_premix_norm<<<S, 256, 0, s>>>(sl->h, sl->pre, HC, l->vec[DSRA_ATTN_NORM], FB(DSRA_X_ATTN), l->eps);
    CK(cudaGetLastError());
    return stage(w, 1, s);
}

int32_t window_rows(const DsraLayer* l, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    CKD(prod(l, DSRA_KV, FB(DSRA_X_ATTN), D, sl->s, w->kvr, HD, w, s));
    k_kv<<<sl->s, HD, 0, s>>>(w->kvr, l->vec[DSRA_KV_NORM], w->cs, (uint8_t*) w->buf[DSRA_KVNEW], l->eps);
    CK(cudaGetLastError());
    return 0;
}

int32_t ring_save(const DsraState* st, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int n = sl->s < DSRA_RING ? sl->s : DSRA_RING;
    k_ring_save<<<n, PK_FP8_ROW / 16, 0, s>>>((const uint8_t*) w->buf[DSRA_KVNEW], st->ring, sl->s - n, sl->p0);
    CK(cudaGetLastError());
    return 0;
}
}  // namespace

extern "C" int32_t dsra_struct_bytes(int32_t which) {
    return which == 0 ? sizeof(DsraLayer) : which == 1 ? sizeof(DsraState) : which == 2 ? sizeof(DsraChoice) : sizeof(DsraSlice);
}

static int32_t ws_fill(Ws* w, int32_t max_s, int64_t max_b, int64_t max_rows) {
    w->max_s = max_s;
    w->max_b = max_b;
    w->max_rows = max_rows;
    const uint64_t S = (uint64_t) max_s, B = (uint64_t) max_b, rows128 = (uint64_t) (max_rows + 127) / 128 * 128;
    w->score_n = w->keep ? S * rows128 : 4 * rows128 > SCORE_MIN ? 4 * rows128 : SCORE_MIN;
    if (max_rows == 0) w->score_n = 1;
    const uint64_t size[DSRA_NBUF] = {B * D * 4, B * KE * 2, B * KE * 4, B * D * 4,
                                      S * MIX * 4, S * D * 4, S * QL * 4, S * QB * 2, S * PK_FP8_ROW, S * HD * 4, S * HD * 4, S * HD * 4, S * IQ, S * (IQ / 32) * 4,
                                      S * IH * 4, w->score_n * 4, S * QB * 2, S * D * 4, B * MIX * 4, S * NE * 4, S * HC * D * 4, S * HC * 4, S * OG * OL * 4, S * FF * 2 * 4,
                                      B * DSRA_BEHIND * 2, B * (KE + DSRA_BEHIND) * 4};
    int32_t r = 0;
    for (int i = 0; i < DSRA_NBUF && !r; ++i) {
        w->size[i] = size[i];
        const int same = i == DSRA_O ? DSRA_Q : i == DSRA_ATTN_OUT ? DSRA_X_ATTN : -1;
        if (!w->keep && same >= 0) w->buf[i] = w->buf[same];
        else if (!w->keep && (i == DSRA_LAT || i == DSRA_RSCORE || i == DSRA_ENG_IN)) w->size[i] = 0;  // only written for the checks
        else r = alloc(w, &w->buf[i], size[i]);
    }
    r = r ? r : alloc(w, (void**) &w->dec, DEC_BYTES);
    r = r ? r : alloc(w, (void**) &w->x16, S * D * 2);
    r = r ? r : alloc(w, (void**) &w->gpicks, S * KE * 2);
    r = r ? r : alloc(w, (void**) &w->gcount, NE * 4);
    w->part = (float*) w->buf[DSRA_Q];  // QB / 2 floats a row: more than any fp32 product needs, and never in use beside one
    if (w->keep) r = r ? r : alloc(w, (void**) &w->part, S * QB * 2);
    r = r ? r : alloc(w, (void**) &w->kvr, S * HD * 4);
    r = r ? r : alloc(w, (void**) &w->logits, S * NE * 4);
    const uint64_t A = ATT_BATCH;
    r = r ? r : alloc(w, (void**) &w->att_r, A * ATT_ROWS * HD * 2);
    r = r ? r : alloc(w, (void**) &w->att_p, A * ATT_ROWS * NH * 4);
    r = r ? r : alloc(w, (void**) &w->att_w, A * ATT_ROWS * NH * 2);
    r = r ? r : alloc(w, (void**) &w->att_sum, A * QB * 4);
    r = r ? r : alloc(w, (void**) &w->bmax, (w->score_n / CB + 1) * 4);
    r = r ? r : alloc(w, (void**) &w->iw_raw, S * IH * 4);
    r = r ? r : alloc(w, (void**) &w->cs, S * NF * sizeof(double2));
    return r;
}
extern "C" int32_t dsra_ws_create(int32_t max_s, int64_t max_b, int64_t max_rows, int32_t keep, void* mem, uint64_t mem_bytes, void** out) {
    BAD(max_s < 1 || max_b < max_s || max_rows < 0, "dsra_ws_create: sizes");
    CKD(dsc_blas_start());
    Ws* w = new Ws();
    w->keep = keep != 0;
    w->mem = (uint8_t*) mem;
    w->mem_end = w->mem + mem_bytes;
    const int32_t r = ws_fill(w, max_s, max_b, max_rows);
    if (r) { dsra_ws_destroy(w); return r; }
    *out = w;
    return 0;
}
extern "C" uint64_t dsra_ws_need(int32_t max_s, int64_t max_b, int64_t max_rows) {
    Ws w;
    w.keep = false;
    w.count = true;
    ws_fill(&w, max_s, max_b, max_rows);
    return w.total;
}
extern "C" int32_t dsra_ws_destroy(void* p) {
    Ws* w = (Ws*) p;
    if (!w) return 0;
    for (void* q : w->all) cudaFree(q);
    delete w;
    return 0;
}
extern "C" int32_t dsra_ws_buf(void* p, int32_t id, void** ptr, uint64_t* bytes) {
    Ws* w = (Ws*) p;
    BAD(id < 0 || id >= DSRA_NBUF, "dsra_ws_buf: id");
    *ptr = w->buf[id];
    *bytes = w->size[id];
    return 0;
}
extern "C" uint64_t dsra_ws_bytes(void* p) { return ((Ws*) p)->total; }
extern "C" int32_t dsra_ws_profile(void* p, int32_t on) { ((Ws*) p)->prof = on != 0; return 0; }
extern "C" int32_t dsra_ws_moments(void* p, float* const* g) {
    for (int i = 0; i < 5; ++i) ((Ws*) p)->moments[i] = g ? g[i] : nullptr;
    return 0;
}
extern "C" int32_t dsra_ws_times(void* p, double* ms) {
    Ws* w = (Ws*) p;
    for (int i = 0; i < DSRA_NSTAGE; ++i) { ms[i] = w->ms[i]; w->ms[i] = 0.0; }
    return 0;
}
extern "C" int32_t dsra_gemm(const float* w, int32_t rows, int32_t k, const float* x, int64_t ldx, int32_t t, float* c, int64_t ldc, void* stream) {
    float* part = nullptr;
    const size_t n = rows > 0 && k > 0 && t > 0 ? gemm_room(rows, k, t) : 0;
    if (n) CK(cudaMalloc(&part, n * 4));
    const int32_t r = gemm(w, rows, k, x, (size_t) ldx, t, c, (size_t) ldc, part, (cudaStream_t) stream);
    if (n) CK(cudaFree(part));  // waits for the work
    return r;
}

extern "C" int32_t dsra_rows_only(const DsraLayer* l, const DsraState* st, const DsraSlice* sl, void* wsp, void* stream) {
    Ws* w = (Ws*) wsp;
    cudaStream_t s = (cudaStream_t) stream;
    CKD(check_rows(l, st, sl, w));
    BAD(st->ring && !l->mat[DSRA_KV].p, "dsra: no kv matrix for the window rows");
    CKD(attention_input(l, sl, w, s));
    if (st->ring) {
        CKD(window_rows(l, sl, w, s));
        CKD(ring_save(st, sl, w, s));
    }
    CKD(stage(w, 2, s));
    if (l->is_source) CKD(compressor(l, st, sl, w, s));
    return stage(w, 3, s);
}

extern "C" int32_t dsra_choose(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, void* wsp, void* stream) {
    Ws* w = (Ws*) wsp;
    CKD(check_rows(l, st, sl, w));
    CKD(stage(w, -1, (cudaStream_t) stream));
    return indexer(l, st, ch, sl, true, w, (cudaStream_t) stream);
}

// Up to DSRA_ATTN_OUT.
static int32_t attention_half(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int S = sl->s;
    BAD(!st->ring, "dsra: window ring missing");
    BAD(l->ratio > 0 && (!st->rows || !ch || !ch->idx || !ch->cnt), "dsra: a block with ratio > 0 needs compressed rows and a choice");
    BAD(l->is_index && !st->keys, "dsra: index keys missing");
    CKD(attention_input(l, sl, w, s));
    CKD(window_rows(l, sl, w, s));
    if (l->is_index) {  // the choice of compressed rows hangs on it: fp16 swapped rows at the cut in one list of seven
        CKD(prod(l, DSRA_Q_A, FB(DSRA_X_ATTN), D, S, FB(DSRA_QR), QL, w, s));
    } else {
        CKD(to_half(FB(DSRA_X_ATTN), D, S, w->x16, s));
        CKD(decode16(l, DSRA_Q_A, 0, QL, 0, w, s));
        CKD(prod16(QL, D, w->x16, D, S, FB(DSRA_QR), QL, true, w, s));
    }
    k_qnorm<<<S, 256, 0, s>>>(l->vec[DSRA_Q_NORM], FB(DSRA_QR), l->eps);
    CK(cudaGetLastError());
    CKD(stage(w, 2, s));
    if (l->is_source) CKD(compressor(l, st, sl, w, s));
    CKD(stage(w, 3, s));
    if (l->is_index) CKD(indexer(l, st, ch, sl, false, w, s));
    CKD(stage(w, 4, s));
    // q up, rope
    CKD(to_half(FB(DSRA_QR), QL, S, w->x16, s));
    CKD(add_moments(w, 0, w->x16, QL, QL, S, 1, s));
    CKD(decode16(l, DSRA_Q_B, 0, l->nh * HD, 0, w, s));
    CKD(prod16(l->nh * HD, QL, w->x16, QL, S, w->buf[DSRA_Q], QB, false, w, s));
    __half *const q = (__half*) w->buf[DSRA_Q], *const o = (__half*) w->buf[DSRA_O], *const oa = (__half*) w->buf[DSRA_OA];
    k_rope_q<<<dim3(l->nh * NF / 256, S), 256, 0, s>>>(q, w->cs);
    CK(cudaGetLastError());
    CKD(stage(w, 2, s));
    // attention
    const int64_t end = (int64_t) sl->p0 + S, comp = l->ratio ? end / l->ratio : 0;
    const int nh = l->nh, lr = (int) ((end < WIN ? end : WIN) + (comp < l->topk ? comp : l->topk) + 63) / 64 * 64;
    AttArgs a = {q, o, st->ring, (const uint8_t*) w->buf[DSRA_KVNEW], st->rows, l->ratio ? ch->idx : nullptr, l->ratio ? ch->cnt : nullptr,
                 l->vec[DSRA_SINKS], w->cs, w->att_r, w->att_p, w->att_w, w->att_sum, sl->p0, 0, nh, lr};
    for (; a.t0 < S; a.t0 += ATT_BATCH) {
        const int T = S - a.t0 < ATT_BATCH ? S - a.t0 : ATT_BATCH;
        k_att_rows<<<dim3(lr / 64, T), 256, 0, s>>>(a);
        CKD(dsc_gemm({nh, HD, lr, q + (size_t) a.t0 * QB, a.r16, HD, a.p, nh, T, QB, (int64_t) lr * HD, (int64_t) lr * nh, false, true, 1.f / sqrtf((float) HD)}, s));
        k_att_softmax<<<dim3(nh / 8, T), 256, 0, s>>>(a);
        // sum[h][d] = sum_r p16[r][h] r16[r][d]
        CKD(dsc_mul({HD, nh, lr, a.r16, HD, false, a.p16, nh, true, a.sum, HD, false, true, T, (int64_t) lr * HD, (int64_t) lr * nh, (int64_t) nh * HD, 1.f}, s));
        k_att_out<<<dim3(nh / 8, T), 256, 0, s>>>(a);
        CK(cudaGetLastError());
    }
    CKD(ring_save(st, sl, w, s));
    CKD(stage(w, 5, s));
    // grouped output LoRA, output
    const int groups = l->nh / GH;
    CKD(add_moments(w, 1, o, QB, OGIN, S, groups, s));
    CKD(decode16(l, DSRA_OUT_A, 0, groups * OL, 0, w, s));
    CKD(dsc_gemm({OL, OGIN, S, w->dec, o, QB, oa, OG * OL, groups, (int64_t) OL * OGIN, OGIN, OL, false, false}, s));
    CKD(add_moments(w, 2, oa, OG * OL, groups * OL, S, 1, s));
    CKD(decode16(l, DSRA_OUT_B, 0, D, 0, w, s));
    CKD(prod16(D, groups * OL, oa, OG * OL, S, FB(DSRA_ATTN_OUT), D, true, w, s));
    return stage(w, 6, s);
}

// From DSRA_ATTN_OUT to the shared expert's output.
static int32_t ffn_half(const DsraLayer* l, const DsraSlice* sl, Ws* w, cudaStream_t s) {
    const int S = sl->s;
    // HC post (its mix is taken from h before the update)
    CKD(hc_mix(l, DSRA_HCA_FN, DSRA_HCA_SCALE, DSRA_HCA_BASE, sl, FB(DSRA_A_MIX), w, s));
    k_hc_post<<<dim3(D / 256, S), 256, 0, s>>>(FB(DSRA_ATTN_OUT), FB(DSRA_A_MIX), sl->h);
    CK(cudaGetLastError());
    CKD(stage(w, 1, s));
    // FFN input (mixed with this block's attention pre vector), router
    float *const x_ffn = FB(DSRA_X_FFN) + sl->at * D, *const moe = FB(DSRA_MOE) + sl->at * D, *const rw = FB(DSRA_RW) + sl->at * KE;
    CKD(hc_mix(l, DSRA_HCF_FN, DSRA_HCF_SCALE, DSRA_HCF_BASE, sl, FB(DSRA_F_MIX) + sl->at * MIX, w, s));
    k_premix_norm<<<S, 256, 0, s>>>(sl->h, FB(DSRA_A_MIX), MIX, l->vec[DSRA_FFN_NORM], x_ffn, l->eps);
    CK(cudaGetLastError());
    CKD(prod(l, DSRA_GATE_INP, x_ffn, D, S, w->logits, NE, w, s));
    k_route<KE + DSRA_BEHIND><<<S, NE, 0, s>>>(w->logits, l->vec[DSRA_PROBS_B], l->vec[DSRA_PROBS_B_PIC], sl->picture, w->keep ? FB(DSRA_RSCORE) : nullptr,
                                               (uint16_t*) w->buf[DSRA_PICKS] + sl->at * KE, rw, l->route_scale, (uint16_t*) w->buf[DSRA_BEHIND_E] + sl->at * DSRA_BEHIND,
                                               FB(DSRA_SCORES) + sl->at * (KE + DSRA_BEHIND));
    CK(cudaGetLastError());
    CKD(stage(w, 7, s));
    // shared expert
    const int fs = l->fs;
    CKD(to_half(x_ffn, D, S, w->x16, s));
    CKD(add_moments(w, 3, w->x16, D, D, S, 1, s));
    CKD(decode16(l, DSRA_SH_GATE, 0, fs, 0, w, s));
    CKD(decode16(l, DSRA_SH_UP, 0, fs, (size_t) fs * D, w, s));
    CKD(prod16(2 * fs, D, w->x16, D, S, FB(DSRA_SHGU), 2 * fs, true, w, s));
    k_swiglu<<<blocks((size_t) S * fs, 256), 256, 0, s>>>(FB(DSRA_SHGU), fs, w->x16, (size_t) S * fs, l->swiglu_limit);
    CK(cudaGetLastError());
    CKD(add_moments(w, 4, w->x16, fs, fs, S, 1, s));
    CKD(decode16(l, DSRA_SH_DOWN, 0, D, 0, w, s));
    CKD(prod16(D, fs, w->x16, fs, S, moe, D, true, w, s));
    return stage(w, 8, s);
}

extern "C" int32_t dsra_part_a(const DsraLayer* l, const DsraState* st, const DsraChoice* ch, const DsraSlice* sl, int32_t which, void* wsp, void* stream) {
    Ws* w = (Ws*) wsp;
    cudaStream_t s = (cudaStream_t) stream;
    BAD(which < 1 || which > 3, "dsra_part_a: which");
    CKD(check_rows(l, st, sl, w));
    if (which & 1) CKD(attention_half(l, st, ch, sl, w, s));
    if (which & 2) CKD(ffn_half(l, sl, w, s));
    return 0;
}

extern "C" int32_t dsra_guess(const DsraLayer* next, const DsraSlice* sl, int32_t more, void* wsp, void* stream, const uint32_t** count) {
    Ws* w = (Ws*) wsp;
    cudaStream_t s = (cudaStream_t) stream;
    BAD(sl->s < 1 || sl->s > w->max_s || sl->at < 0 || sl->at + sl->s > w->max_b, "dsra: the slice lies outside the seam buffers");
    if (!more) CKD(dsc_kzero(w->gcount, NE * 4, s));
    CKD(prod(next, DSRA_GATE_INP, FB(DSRA_X_FFN) + sl->at * D, D, sl->s, w->logits, NE, w, s));
    k_route<KE><<<sl->s, NE, 0, s>>>(w->logits, next->vec[DSRA_PROBS_B], next->vec[DSRA_PROBS_B_PIC], sl->picture, nullptr, w->gpicks, nullptr, next->route_scale, nullptr, nullptr);
    k_count<<<blocks((size_t) sl->s * KE, 256), 256, 0, s>>>(w->gpicks, sl->s * KE, w->gcount);
    CK(cudaGetLastError());
    *count = w->gcount;
    return 0;
}

extern "C" int32_t dsra_part_b(const DsraLayer* l, const DsraSlice* sl, void* wsp, void* stream) {
    (void) l;
    Ws* w = (Ws*) wsp;
    cudaStream_t s = (cudaStream_t) stream;
    BAD(sl->s < 1 || sl->at < 0 || sl->at + sl->s > w->max_b, "dsra: the slice lies outside the seam buffers");
    const float* f_mix = FB(DSRA_F_MIX) + sl->at * MIX;
    CKD(stage(w, -1, s));
    k_hc_post<<<dim3(D / 256, sl->s), 256, 0, s>>>(FB(DSRA_MOE) + sl->at * D, f_mix, sl->h);
    k_copy_pre<<<blocks((size_t) sl->s * HC, 256), 256, 0, s>>>(f_mix, sl->pre, sl->s);
    CK(cudaGetLastError());
    return stage(w, 9, s);
}

namespace {
// y += the other card's fp16 rows. Grid (3, rows), block 256: 640 pairs of float4 in a row.
__global__ void k_add(const uint4* __restrict__ x, const float* __restrict__ scale, float4* __restrict__ y) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i >= D / 8) return;
    const uint4 u = x[t * (D / 8) + i];
    const float s = scale[t];
    const __half2* q = (const __half2*) &u;
    const float2 a = __half22float2(q[0]), b = __half22float2(q[1]), c = __half22float2(q[2]), d = __half22float2(q[3]);
    float4* v = y + t * (D / 4) + 2 * i;
    const float4 p = v[0], r = v[1];
    v[0] = make_float4(p.x + a.x * s, p.y + a.y * s, p.z + b.x * s, p.w + b.y * s);
    v[1] = make_float4(r.x + c.x * s, r.y + c.y * s, r.z + d.x * s, r.w + d.y * s);
}
}  // namespace
namespace {
// Grid (rows, HC), block 256.
__global__ void k_embed(const float4* __restrict__ e, const uint32_t* __restrict__ which, float4* __restrict__ h, float* __restrict__ pre) {
    const size_t t = blockIdx.x, s = blockIdx.y, from = which[t];
    for (int i = threadIdx.x; i < D / 4; i += blockDim.x) h[(t * HC + s) * (D / 4) + i] = e[from * (D / 4) + i];
    if (threadIdx.x == 0) pre[t * HC + s] = s == 0 ? 1.f : 0.f;
}
// Row t of h (W values) into page-locked host memory as fp16, divided by a power of two if a value is too large for that. ROUND: h gets what the
// other side will read. Grid rows, block 256.
template <int W, bool ROUND>
__global__ void k_rows_out(float4* __restrict__ h, uint4* __restrict__ to, float* __restrict__ scale) {
    constexpr int ALL = W / 8, EACH = (ALL + 255) / 256;  // pairs of float4 in a row, and most of a thread
    __shared__ float sm[8];
    const size_t t = blockIdx.x;
    float4 v[EACH][2];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < EACH; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int at = threadIdx.x + 256 * i;
            const float4 a = v[i][j] = at < ALL ? h[t * (W / 4) + at * 2 + j] : make_float4(0.f, 0.f, 0.f, 0.f);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    for (int i = 0; i < 8; ++i) m = fmaxf(m, sm[i]);
    const float s = m < 60000.f ? 1.f : pk_pow2_ceil(m / 60000.f), r = 1.f / s;
    if (threadIdx.x == 0) scale[t] = s;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int at = threadIdx.x + 256 * i;
        if (at >= ALL) return;
        const float4 a = v[i][0], b = v[i][1];
        const __half2 q[4] = {__floats2half2_rn(a.x * r, a.y * r), __floats2half2_rn(a.z * r, a.w * r), __floats2half2_rn(b.x * r, b.y * r), __floats2half2_rn(b.z * r, b.w * r)};
        to[t * ALL + at] = *(const uint4*) q;
        if (ROUND) {
            const float2 c = __half22float2(q[0]), d = __half22float2(q[1]), e = __half22float2(q[2]), f = __half22float2(q[3]);
            h[t * (W / 4) + at * 2] = make_float4(c.x * s, c.y * s, d.x * s, d.y * s);
            h[t * (W / 4) + at * 2 + 1] = make_float4(e.x * s, e.y * s, f.x * s, f.y * s);
        }
    }
}
// The way back. Grid (HC * D / 8 / 256, rows), block 256.
__global__ void k_rows_in(const uint4* __restrict__ from, const float* __restrict__ scale, float4* __restrict__ h) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const uint4 u = from[t * (HC * D / 8) + i];
    const float s = scale[t];
    const __half2* q = (const __half2*) &u;
    const float2 a = __half22float2(q[0]), b = __half22float2(q[1]), c = __half22float2(q[2]), d = __half22float2(q[3]);
    h[t * (HC * D / 4) + 2 * i] = make_float4(a.x * s, a.y * s, b.x * s, b.y * s);
    h[t * (HC * D / 4) + 2 * i + 1] = make_float4(c.x * s, c.y * s, d.x * s, d.y * s);
}
// Grid (rows, D / 256), block 256.
__global__ void k_mean4(const float* __restrict__ h, float* __restrict__ out) {
    const size_t t = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    double a = 0.0;
    for (size_t s = 0; s < HC; ++s) a += (double) h[(t * HC + s) * D + i];
    out[t * D + i] = (float) (0.25 * a);
}
// The same grid.
__global__ void k_mix(const float* __restrict__ h, const float* __restrict__ pre, float* __restrict__ out) {
    const size_t t = blockIdx.x, i = blockIdx.y * blockDim.x + threadIdx.x;
    float a = 0.f;
    for (size_t s = 0; s < HC; ++s) a += pre[t * HC + s] * h[(t * HC + s) * D + i];
    out[t * D + i] = a;
}
}  // namespace

extern "C" int32_t dsra_embed(const float* e, const uint32_t* which, float* h, float* pre, int64_t rows, void* stream) {
    k_embed<<<dim3((unsigned) rows, HC), 256, 0, (cudaStream_t) stream>>>((const float4*) e, which, (float4*) h, pre);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_rows_out(const float* h, uint16_t* to, float* scale, int64_t rows, void* stream) {
    k_rows_out<HC * D, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>((float4*) h, (uint4*) to, scale);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_rows_in(const uint16_t* from, const float* scale, float* h, int64_t rows, void* stream) {
    k_rows_in<<<dim3(HC * D / 8 / 256, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>((const uint4*) from, scale, (float4*) h);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_sum_out(float* y, uint16_t* host, float* scale, int32_t rows, void* stream) {
    BAD(rows < 1, "dsra_sum_out: rows");
    k_rows_out<D, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>((float4*) y, (uint4*) host, scale);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_sum_in(const uint16_t* host, const float* scale, float* y, int32_t rows, void* stream) {
    BAD(rows < 1, "dsra_sum_in: rows");
    k_add<<<dim3(3, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>((const uint4*) host, scale, (float4*) y);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_tap(const float* h, float* out, int64_t rows, void* stream) {
    k_mean4<<<dim3((unsigned) rows, D / 256), 256, 0, (cudaStream_t) stream>>>(h, out);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int32_t dsra_mix(const float* h, const float* pre, float* out, int64_t rows, void* stream) {
    k_mix<<<dim3((unsigned) rows, D / 256), 256, 0, (cudaStream_t) stream>>>(h, pre, out);
    CK(cudaGetLastError());
    return 0;
}
