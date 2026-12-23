// DeepSeek V4.1 Flash's picture tower. The steps are those of the CPU reference (crates/ds-vision, which follows Strata
// src/dsv41/ds4_vision.cu, MIT, ported from Project Maya). The products run on the tensor cores (blas.h): fp16 in, sums in fp32. Nothing else is
// rounded but the rows that come out, which are BF16 as the trunk takes them. The model was trained with BF16 between all steps; the rows here
// are nearer to those without any rounding than the ones with it are (tests/vision.rs).
#include "blas.h"
#include "dsc.h"
#include "vision.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)
#define OK(call) do { if (int32_t r_ = (call)) return r_; } while (0)

namespace {

constexpr int ROWS = 2048;                   // rows of a linear layer in one go: what it leaves stays in the L2 cache
constexpr size_t SCORES = 48u << 20;         // bytes of attention scores at once, for the same reason
constexpr float SMALL = 1.f / 16;            // the middle of the feed-forward is a product of two outputs: so much smaller it fits fp16
constexpr float LARGE = 256.f;               // attention weights are at most 1: so much larger the small ones keep their digits

__device__ __forceinline__ __half h16(float f) { return __float2half_rn(f); }
__device__ __forceinline__ float f32(__half h) { return __half2float(h); }
__device__ __forceinline__ uint16_t bf16(float f) {   // ties to even
    const uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The sum, or the largest, of the threads' values (threads a multiple of 32, at most 1024), for all of them.
template <bool MAX>
__device__ __forceinline__ float block_reduce(float v) {
    __shared__ float part[32], all;
    const auto both = [](float a, float b) { return MAX ? fmaxf(a, b) : a + b; };
    for (int o = 16; o > 0; o >>= 1) v = both(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) part[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < nw ? part[lane] : (MAX ? -INFINITY : 0.f);
        for (int o = 16; o > 0; o >>= 1) v = both(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) all = v;
    }
    __syncthreads();
    return all;
}

// patch i of the grid as 3 p p values, channel first, scaled to [-1, 1]
__global__ void patchify_kernel(const uint8_t* __restrict__ rgb, int gw, int p, int n, __half* __restrict__ out) {
    const int k = 3 * p * p;
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t) n * k) return;
    const int i = (int) (at / k), e = (int) (at % k), c = e / (p * p), r = e % (p * p);
    const size_t y = (i / gw) * p + r / p, x = (i % gw) * p + r % p;
    out[at] = h16((float) rgb[(y * gw * p + x) * 3 + c] / 127.5f - 1.f);
}

// x[r][e] += y[r][e] (y not null) + bias[e] (bias not null)
__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, int rows, int d) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t) rows * d) return;
    float v = x[at];
    if (y) v += y[at];
    if (bias) v += bias[at % d];
    x[at] = v;
}

// weighted RMS norm of row blockIdx.x
__global__ void rms_kernel(const float* __restrict__ x, const float* __restrict__ w, int d, float eps, __half* __restrict__ out) {
    const float* r = x + (size_t) blockIdx.x * d;
    float s = 0.f;
    for (int e = threadIdx.x; e < d; e += blockDim.x) s += r[e] * r[e];
    s = 1.f / sqrtf(block_reduce<false>(s) / (float) d + eps);
    for (int e = threadIdx.x; e < d; e += blockDim.x) out[(size_t) blockIdx.x * d + e] = h16(w[e] * (r[e] * s));
}

// wqkv's output + bias; q and k rotated: a head's value d pairs with d + hd / 2, d < hd / 4 turns with the patch's row, the rest with its
// column. y: rows r0 .. of the picture's patches.
__global__ void qkv_kernel(const float* __restrict__ y, const float* __restrict__ bias, int rows, int r0, int gw,
                           const float* __restrict__ rot, int d, int hd, __half* __restrict__ qkv) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int half = hd / 2, nf = hd / 4, per = d + d / 2;   // d rotated pairs (q, k), then v's d values, two at a time
    if (at >= (size_t) rows * per) return;
    const int r = (int) (at / per), i = (int) (at % per);
    const float* yr = y + (size_t) r * 3 * d;
    __half* o = qkv + (size_t) (r0 + r) * 3 * d;
    if (i >= d) {
        for (int e = 2 * i; e < 2 * i + 2; ++e) o[e] = h16(yr[e] + bias[e]);
        return;
    }
    const int a = (i / half) * hd + i % half, b = a + half, f = i % half;
    const int pos = f < nf ? (r0 + r) / gw : (r0 + r) % gw;
    const float sn = rot[2 * ((size_t) pos * nf + f % nf)], cs = rot[2 * ((size_t) pos * nf + f % nf) + 1];
    const float x1 = yr[a] + bias[a], x2 = yr[b] + bias[b];
    o[a] = h16(x1 * cs - x2 * sn);
    o[b] = h16(x2 * cs + x1 * sn);
}

// Row blockIdx.x of the scores -> weights, LARGE times too large. The row stays in registers: `ns` = n rounded up to 16 values.
constexpr int WIDE = 512, EACH = 5;          // threads, and how many times four values each of them has at most: 10,240 keys
__global__ void softmax_kernel(const float* __restrict__ s, __half* __restrict__ p, int n, int ns) {
    const float4* row = reinterpret_cast<const float4*>(s + (size_t) blockIdx.x * ns);
    float v[EACH][4];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int at = i * WIDE + threadIdx.x;
        if (4 * at >= n) continue;
        const float4 q = row[at];
        const float u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[i][j] = 4 * at + j < n ? u[j] : -INFINITY;
            m = fmaxf(m, v[i][j]);
        }
    }
    m = block_reduce<true>(m);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        if (4 * (i * WIDE + threadIdx.x) >= n) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[i][j] = expf(v[i][j] - m);
            sum += v[i][j];
        }
    }
    const float inv = LARGE / block_reduce<false>(sum);
    uint2* out = reinterpret_cast<uint2*>(p + (size_t) blockIdx.x * ns);
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int at = i * WIDE + threadIdx.x;
        if (4 * at >= n) continue;
        const __half2 a = __floats2half2_rn(v[i][0] * inv, v[i][1] * inv), b = __floats2half2_rn(v[i][2] * inv, v[i][3] * inv);
        out[at] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
}

// silu(gate) * up, SMALL times
__global__ void silu_kernel(const float* __restrict__ gate, const float* __restrict__ up, size_t n, __half* __restrict__ mid) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at < n) mid[at] = h16(gate[at] / (1.f + expf(-gate[at])) * up[at] * SMALL);
}

// cell (bi, bj) of m x m patches as one row, value c m m + kh m + kw (torch's unfold), zero past the grid
__global__ void unfold_kernel(const __half* __restrict__ xn, int gh, int gw, int m, int d, int n_w, int cells, __half* __restrict__ un) {
    const int mm = m * m, k = d * mm;
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t) cells * k) return;
    const int l = (int) (at / k), f = (int) (at % k), c = f / mm, q = f % mm;
    const int y = (l / n_w) * m + q / m, x = (l % n_w) * m + q % m;
    un[at] = y < gh && x < gw ? xn[((size_t) y * gw + x) * d + c] : h16(0.f);
}

// the aligner's first bias and its GELU
__global__ void gelu_kernel(const float* __restrict__ y, const float* __restrict__ bias, size_t n, int d, __half* __restrict__ out) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const float x = y[at] + bias[at % d];
    out[at] = h16(0.5f * x * (1.f + erff(x * 0.70710678118654752f)));
}

// the prompt positions: img_start, (n_w rows, image_newline) x n_h, img_end
__global__ void span_kernel(const float* __restrict__ y, const float* __restrict__ bias, const uint16_t* __restrict__ marks, int n_w,
                            int tokens, int d, uint16_t* __restrict__ out) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (size_t) tokens * d) return;
    const int pos = (int) (at / d), e = (int) (at % d), q = pos - 1;
    if (pos == 0) out[at] = marks[e];
    else if (pos == tokens - 1) out[at] = marks[2 * d + e];
    else if (q % (n_w + 1) == n_w) out[at] = marks[d + e];
    else out[at] = bf16(y[((size_t) (q / (n_w + 1)) * n_w + q % (n_w + 1)) * d + e] + bias[e]);
}

inline int blocks(size_t n) { return (int) ((n + 255) / 256); }

// A picture's shape, and where each buffer starts in the scratch.
struct Pic {
    int n, ns, d, hd, pk, n_h, n_w, cells, tokens, rows, qb;
    uint8_t* rgb;
    float *rot, *x, *s, *y, *up, *ay;
    __half *patches, *xn, *qkv, *o, *p, *mid, *un, *a;
    uint16_t* span;
    size_t bytes;
};

Pic picture(const DsvModel& m, int gh, int gw, void* work) {
    Pic w{};
    w.n = gh * gw;
    w.ns = (w.n + 15) / 16 * 16;
    w.d = m.dim;
    w.hd = m.dim / m.heads;
    w.pk = 3 * m.patch * m.patch;
    w.n_h = (gh + m.merge - 1) / m.merge;
    w.n_w = (gw + m.merge - 1) / m.merge;
    w.cells = w.n_h * w.n_w;
    w.tokens = w.n_h * (w.n_w + 1) + 2;
    w.rows = w.n < ROWS ? w.n : ROWS;
    const size_t fit = SCORES / ((size_t) w.ns * 4) / 8 * 8;
    w.qb = fit < 8 ? 8 : fit > (size_t) w.n ? w.n : (int) fit;
    const size_t n = w.n, d = w.d, wide = 3 * m.dim > m.inter ? 3 * m.dim : m.inter;
    size_t at = 0;
    auto take = [&](auto*& p, size_t count) {
        p = reinterpret_cast<std::remove_reference_t<decltype(p)>>((char*) work + at);
        at += (count * sizeof *p + 255) / 256 * 256;
    };
    take(w.rgb, n * w.pk);
    take(w.rot, (size_t) (gh > gw ? gh : gw) * (w.hd / 4) * 2);
    take(w.x, n * d);
    take(w.xn, n * d);
    take(w.qkv, n * 3 * d);
    take(w.o, n * d);
    take(w.patches, n * w.pk);
    take(w.s, (size_t) w.qb * w.ns);
    take(w.p, (size_t) w.qb * w.ns);
    take(w.y, (size_t) w.rows * wide);
    take(w.up, (size_t) w.rows * m.inter);
    take(w.mid, (size_t) w.rows * m.inter);
    take(w.un, (size_t) w.cells * d * m.merge * m.merge);
    take(w.a, (size_t) w.cells * m.out);
    take(w.ay, (size_t) w.cells * m.out);
    take(w.span, (size_t) w.tokens * m.out);
    w.bytes = at;
    return w;
}

// a linear layer's product: y [rows][out] = alpha x [rows][in] W^T
int32_t linear(cudaStream_t s, const __half* x, const uint16_t* w, int rows, int in, int out, float* y, float alpha = 1.f) {
    return dsc_gemm({out, in, rows, w, x, in, y, out, 1, 0, 0, 0, false, true, alpha}, s);
}

}  // namespace

extern "C" uint64_t dsv_work_bytes(const DsvModel* m, int32_t gh, int32_t gw) { return picture(*m, gh, gw, nullptr).bytes; }

extern "C" int32_t dsv_begin(const DsvModel* mp, const uint8_t* rgb, int32_t gh, int32_t gw, const float* rot, void* work, void* stream) {
    const DsvModel& m = *mp;
    const cudaStream_t s = (cudaStream_t) stream;
    const Pic w = picture(m, gh, gw, work);
    if (w.ns > 4 * WIDE * EACH) return dsc_fail_(cudaErrorInvalidValue, "a picture of so many patches");
    (void) cudaGetLastError();   // an earlier failed cudaMalloc leaves its error behind: not this picture's
    CK(cudaMemcpyAsync(w.rgb, rgb, (size_t) w.n * w.pk, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(w.rot, rot, (size_t) (gh > gw ? gh : gw) * (w.hd / 4) * 8, cudaMemcpyHostToDevice, s));
    patchify_kernel<<<blocks((size_t) w.n * w.pk), 256, 0, s>>>(w.rgb, gw, m.patch, w.n, w.patches);
    OK(linear(s, w.patches, m.patch_w, w.n, w.pk, w.d, w.x));
    add_kernel<<<blocks((size_t) w.n * w.d), 256, 0, s>>>(w.x, nullptr, m.patch_b, w.n, w.d);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    return 0;
}

extern "C" int32_t dsv_block(const DsvModel* mp, int32_t gh, int32_t gw, int32_t block, void* work, void* stream) {
    const DsvModel& m = *mp;
    const DsvBlock& b = m.blocks[block];
    const cudaStream_t s = (cudaStream_t) stream;
    const Pic w = picture(m, gh, gw, work);
    const int n = w.n, d = w.d, hd = w.hd;
    const auto parts = [&](auto f) -> int32_t {
        for (int r0 = 0; r0 < n; r0 += w.rows) OK(f(r0, n - r0 < w.rows ? n - r0 : w.rows));
        return 0;
    };

    // attention: every patch sees every patch
    rms_kernel<<<n, 256, 0, s>>>(w.x, b.ln1, d, m.eps, w.xn);
    OK(parts([&](int r0, int rows) -> int32_t {
        OK(linear(s, w.xn + (size_t) r0 * d, b.qkv, rows, d, 3 * d, w.y));
        qkv_kernel<<<blocks((size_t) rows * (d + d / 2)), 256, 0, s>>>(w.y, b.qkv_b, rows, r0, gw, w.rot, d, hd, w.qkv);
        return 0;
    }));
    for (int h = 0; h < m.heads; ++h) {
        const __half *q = w.qkv + h * hd, *k = q + d, *v = k + d;
        for (int q0 = 0; q0 < n; q0 += w.qb) {
            const int nq = n - q0 < w.qb ? n - q0 : w.qb;
            OK(dsc_mul({n, nq, hd, k, 3 * d, true, q + (size_t) q0 * 3 * d, 3 * d, false, w.s, w.ns, false, true, 1, 0, 0, 0, 1.f / sqrtf((float) hd)}, s));
            softmax_kernel<<<nq, WIDE, 0, s>>>(w.s, w.p, n, w.ns);
            OK(dsc_mul({hd, nq, n, v, 3 * d, false, w.p, w.ns, false, w.o + (size_t) q0 * d + h * hd, d, false, false, 1, 0, 0, 0, 1.f / LARGE}, s));
        }
    }
    OK(parts([&](int r0, int rows) -> int32_t {
        OK(linear(s, w.o + (size_t) r0 * d, b.o, rows, d, d, w.y));
        add_kernel<<<blocks((size_t) rows * d), 256, 0, s>>>(w.x + (size_t) r0 * d, w.y, b.o_b, rows, d);
        return 0;
    }));

    // gated feed-forward
    rms_kernel<<<n, 256, 0, s>>>(w.x, b.ln2, d, m.eps, w.xn);
    OK(parts([&](int r0, int rows) -> int32_t {
        OK(linear(s, w.xn + (size_t) r0 * d, b.gate, rows, d, m.inter, w.y));
        OK(linear(s, w.xn + (size_t) r0 * d, b.up, rows, d, m.inter, w.up));
        silu_kernel<<<blocks((size_t) rows * m.inter), 256, 0, s>>>(w.y, w.up, (size_t) rows * m.inter, w.mid);
        OK(linear(s, w.mid, b.down, rows, m.inter, d, w.y, 1.f / SMALL));
        add_kernel<<<blocks((size_t) rows * d), 256, 0, s>>>(w.x + (size_t) r0 * d, w.y, nullptr, rows, d);
        return 0;
    }));
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    return 0;
}

extern "C" int32_t dsv_end(const DsvModel* mp, int32_t gh, int32_t gw, void* work, uint16_t* span, void* stream) {
    const DsvModel& m = *mp;
    const cudaStream_t s = (cudaStream_t) stream;
    const Pic w = picture(m, gh, gw, work);
    const int k = w.d * m.merge * m.merge;
    rms_kernel<<<w.n, 256, 0, s>>>(w.x, m.post_ln, w.d, m.eps, w.xn);
    unfold_kernel<<<blocks((size_t) w.cells * k), 256, 0, s>>>(w.xn, gh, gw, m.merge, w.d, w.n_w, w.cells, w.un);
    OK(linear(s, w.un, m.w1, w.cells, k, m.out, w.ay));
    gelu_kernel<<<blocks((size_t) w.cells * m.out), 256, 0, s>>>(w.ay, m.b1, (size_t) w.cells * m.out, m.out, w.a);
    OK(linear(s, w.a, m.w2, w.cells, m.out, m.out, w.ay));
    span_kernel<<<blocks((size_t) w.tokens * m.out), 256, 0, s>>>(w.ay, m.b2, m.marks, w.n_w, w.tokens, m.out, w.span);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(span, w.span, (size_t) w.tokens * m.out * 2, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return 0;
}
