// C ABI between the Rust host code and the CUDA kernels. Every function returns 0 on success
// or a CUDA error code; dsc_last_error() gives the text of the last failure on this thread.
// All functions work on the current device (0 unless dsc_set_device was called); the card is
// chosen with CUDA_VISIBLE_DEVICES.
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DscDeviceInfo {
    char name[128];
    uint64_t total_bytes;
    uint64_t free_bytes;
    int32_t cc_major;
    int32_t cc_minor;
} DscDeviceInfo;

const char* dsc_last_error(void);
int32_t dsc_device_count(int32_t* out);
int32_t dsc_device_info(int32_t device, DscDeviceInfo* out);
// y[i] = a * x[i] + y[i] on the GPU; host buffers in, host buffers out. Proves the build chain.
int32_t dsc_selftest_saxpy(int32_t device, int32_t n, float a, const float* x, float* y);

// Design measurement: host<->device copy rate in GB/s (1e9 bytes), best of `iters` passes.
int32_t dsc_bench_copy(int32_t device, uint64_t total_bytes, uint64_t block_bytes, int32_t pinned,
                       int32_t streams, int32_t iters, int32_t dir, double* out_gbps);
// Design measurement: seconds to page-lock, touch and release `total_bytes` of host RAM.
int32_t dsc_bench_pin(int32_t device, uint64_t total_bytes, double* alloc_sec, double* touch_sec, double* free_sec);

// ---- memory (mem.cu) ----
int32_t dsc_malloc(void** out, uint64_t bytes);
int32_t dsc_free(void* p);
int32_t dsc_h2d(void* dst, const void* src, uint64_t bytes);
int32_t dsc_d2h(void* dst, const void* src, uint64_t bytes);
int32_t dsc_sync(void);
// Page-locked host memory (cudaHostAllocMapped | Portable).
int32_t dsc_host_alloc(void** out, uint64_t bytes);
int32_t dsc_host_free(void* p);
// Device pointer of page-locked host memory; *ok = 0 when the card cannot map host memory.
int32_t dsc_host_device_ptr(void* host, void** out, int32_t* ok);
// Memory read bandwidth of `bytes` of VRAM (uint4 loads, xor reduce). variant 0 = grid-stride, 512 threads,
// blocks_per_sm blocks per SM (0 = 4); 1 / 3 / 4 / 5 = each block reads one contiguous chunk of blocks_per_sm KiB
// (0 = 1024) with 4 / 1 / 2 / 8 loads in flight, 512 threads; 6 / 7 = chunk, 4 loads, 256 / 1024 threads;
// 8 / 9 / 10 = grid-stride with __ldcs, 8 loads 256 thr / 2 loads 256 thr / 4 loads 1024 thr;
// 2 = cudaMemcpyAsync device to device (bytes = copy size). Returns ms per pass, average of `iters` passes
// after a 50-pass warm-up (env DSRS_MEMBW_WARM overrides).
int32_t dsc_bench_membw(uint64_t bytes, int32_t variant, int32_t blocks_per_sm, int32_t iters, double* out_ms);

// ---- fused decode GEMV (gemv.cu) ----
// Formats are ggml type ids.
#define DSC_Q4_K 12
#define DSC_Q5_K 13
#define DSC_IQ2_XXS 16
#define DSC_IQ2_XS 17
#define DSC_IQ1_M 29
#define DSC_MAX_JOBS 64
// Thread mappings (variant ids):
//  0..2: "lane8"  each lane decodes 8 values of a 256-block, a warp covers one block per step; R = 1, 2, 4 rows per warp
//  3..5: "lane16" a half-warp per block (two blocks per step), each lane decodes values 8l.. and 128+8l..; R = 1, 2, 4
//  6..8: "staged" the CTA copies its 8R rows to shared memory with 16-byte loads, then decodes as lane8; R = 1, 2, 4
//  9: "tensor" (Q5_K and Q4_K only, and what these get by default): x in whole numbers, products on the tensor cores
#define DSC_GEMV_VARIANTS 10
#define DSC_GEMV_TENSOR 9
// One matrix-vector job: y[t][row] = sum_k W[row][k] * x[t][k], t < T.
// W: rows x K, GGUF layout (row contiguous, blocks along the row). x: T x K f32. y: T x rows f32.
typedef struct DscGemvJob {
    const void* w;
    const float* x;
    float* y;
} DscGemvJob;
// Runs `njobs` (<= DSC_MAX_JOBS) jobs of the same format and shape in one launch (jobs: host array).
// variant < 0 = the measured best for the shape. Any T >= 1 (more than 16 rows take several launches, each reading the weights
// again). K a multiple of 256. Pointers: w 2-byte aligned for IQ2_*, 8 for IQ1_M, 16 for Q5_K and Q4_K, x 16, y 4 (checked;
// error otherwise).
int32_t dsc_gemv(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows, int32_t k,
                 int32_t t, void* stream);
// The same with row t of a job's x at x + t * xs (a multiple of 4) and row t of its y at y + t * ys.
int32_t dsc_gemv_at(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows, int32_t k,
                    int32_t t, int32_t xs, int32_t ys, void* stream);
// The same, and with early != 0 the kernel may start while the one before it in the stream still runs, whose results it waits for before it reads x (pdl.h; only "tensor" does so).
int32_t dsc_gemv_next(int32_t fmt, int32_t variant, const DscGemvJob* jobs, int32_t njobs, int32_t rows, int32_t k,
                      int32_t t, int32_t xs, int32_t ys, int32_t early, void* stream);
// dsc_gemv with the job array in DEVICE memory (written earlier in the same stream / graph). T = 1 or 2.
int32_t dsc_gemv_dev(int32_t fmt, int32_t variant, const DscGemvJob* dev_jobs, int32_t njobs, int32_t rows, int32_t k,
                     int32_t t, void* stream);
// The best variant without shared memory, for a product that runs beside other kernels (-1: the default is one).
int32_t dsc_gemv_lanes(int32_t fmt, int32_t rows, int32_t k, int32_t t);
// The variant dsc_gemv uses for variant < 0.
int32_t dsc_gemv_pick(int32_t fmt, int32_t rows, int32_t k, int32_t t);
// h[e][i] = silu(g[e][i]) * u[e][i], i < n; g of expert e at gu + 2*e*n, u at gu + (2*e+1)*n.
int32_t dsc_swiglu(const float* gu, float* h, int32_t n_experts, int32_t n, void* stream);
// out[i] = sum_e y[e*n + i] / n_experts.
int32_t dsc_combine(const float* y, float* out, int32_t n_experts, int32_t n, void* stream);

// ---- benchmarks (bench_k1.cu) ----
// Times `n_launch` launches of dsc_gemv, each over `jobs_per_launch` distinct matrices taken in turn
// from a pool of `n_mats` matrices of `mat_bytes` each (the pool is far larger than L2).
// x: T x K device floats; y: jobs_per_launch * T * rows device floats. Returns ms per launch.
int32_t dsc_bench_gemv(int32_t fmt, int32_t variant, const void* pool, int32_t n_mats, uint64_t mat_bytes,
                       int32_t rows, int32_t k, int32_t t, int32_t jobs_per_launch, int32_t n_launch,
                       const float* x, float* y, double* out_ms);

// One layer of the token-equivalent benchmark: 6 experts, device pointers.
typedef struct DscTokLayer {
    const void* gate[6];
    const void* up[6];
    const void* down[6];
    int32_t fmt_gu;
    int32_t fmt_down;
} DscTokLayer;
// layers: n_var * n_layers entries (variant v, layer l at v * n_layers + l). One CUDA graph per variant;
// variants are launched in turn so consecutive token equivalents touch different experts.
// mode 0 = sustained: out[0] = ms per token equivalent (average over `iters` back-to-back graphs).
// distinct = 0: the T rows share the 6 experts of a layer (one GEMV launch of T rows); distinct = 1: row r uses the experts of
// variant (v + r) % n_var (needs n_var >= T, T <= 5), so a token equivalent reads T times the bytes.
// mode 1 = bursty: one graph every period_ms; out[i] = GPU ms of burst i, i < iters.
int32_t dsc_bench_token(const DscTokLayer* layers, int32_t n_layers, int32_t n_var, int32_t t, int32_t mode,
                        double period_ms, int32_t iters, int32_t distinct, double* out);

// Cost of experts that are not in VRAM. One expert = gate (2304 x 5120), up (same), down (5120 x 2304).
// tmpl: host bytes of one expert, gate | up | down. pool_n distinct copies are made so nothing stays in L2.
// way 0 = in VRAM; 1 = cudaMemcpyAsync from page-locked RAM into VRAM slots, then the kernels (pipelined per
// expert on two streams); 2 = the kernels read page-locked mapped host memory (automatic mapping); 3 = the same with the staged R2 mapping. Returns ms for `m` experts of one
// layer (average over iters); *supported = 0 when way 2 is not possible on this card.
int32_t dsc_bench_miss(const void* tmpl, uint64_t gu_bytes, uint64_t down_bytes, int32_t fmt_gu, int32_t fmt_down,
                       int32_t way, int32_t m, int32_t t, int32_t pool_n, int32_t iters, double* out_ms,
                       int32_t* supported);


// ---- dequantisation to f32 / f16 (dequant.cu) ----
// Formats are ggml type ids: F32 0, F16 1, Q8_0 8, Q4_K 12, Q5_K 13, Q6_K 14, IQ2_XXS 16, IQ2_XS 17, IQ4_NL 20, IQ1_M 29, BF16 30, MXFP4 39.
// Decodes the whole blocks in `src` (device memory, src_bytes) to out32 (f32, 32-byte aligned) and / or out16 (f16, round to
// nearest even, 16-byte aligned); either output may be NULL. The f32 values are bit-equal to ds-quant. src_bytes that is not a
// whole number of blocks is an error (cudaErrorInvalidValue, text in dsc_last_error), nothing is launched.
int32_t dsc_dequant(int32_t fmt, const void* src, uint64_t src_bytes, float* out32, uint16_t* out16, void* stream);
int32_t dsc_dequant_info(int32_t fmt, int32_t* block_values, int32_t* block_bytes);
// ms per decode of `nblocks` blocks, average of `iters` (3 warm-up decodes first).
int32_t dsc_bench_dequant(int32_t fmt, const void* src, uint64_t nblocks, void* out, int32_t out_f16, int32_t iters, double* out_ms);

// ---- page-locking several allocations in one process (bench.cu) ----
// Allocates `count` page-locked blocks of chunk_bytes each (cudaHostAlloc with `flags`: 0 = default, 1 = portable, 2 = mapped,
// 4 = write-combined), touches every page of every block that succeeded, holds them all, then frees them. Stops at the
// first failure: *n_ok = blocks that were locked, err_text = the first error (empty when none).
int32_t dsc_bench_pin_chunks(uint64_t chunk_bytes, int32_t count, uint32_t flags, int32_t* n_ok, double* alloc_sec,
                             double* touch_sec, double* free_sec, char* err_text, int32_t err_len);

// ---- prefill benchmark with cuBLAS (cublas_bench.cu; only built with the cargo feature `cublas`) ----
// n_experts distinct experts (experts: n_experts * (2*gu_bytes + down_bytes) host bytes, gate | up | down of each) are decoded
// to f16 and multiplied with m rows each (gate, up -> SwiGLU -> down). mode 0: decode and GEMMs in one stream; 1: decode on a
// second stream one expert ahead. contend 1: a second host thread copies page-locked RAM to the GPU at full rate meanwhile.
// acc16 1: f16 accumulation (CUBLAS_COMPUTE_16F), else f32. out[0] = decode ms per expert (alone), out[1] = GEMM ms per expert
// (alone, weights in 4 rotating sets), out[2] = GEMM TFLOP/s, out[3] = end-to-end ms per expert (decode + GEMMs + SwiGLU),
// out[4] = copy GB/s of the second thread (0 without contend), out[5] = max relative error of the checked GEMM outputs
// against an f64 host dot of the decoded f16 weights, out[6] = SwiGLU ms per expert.
int32_t dsc_bench_prefill(const void* experts, uint64_t gu_bytes, uint64_t down_bytes, int32_t fmt_gu, int32_t fmt_down,
                          int32_t n_experts, int32_t m, int32_t mode, int32_t contend, int32_t acc16, int32_t iters, double* out);

#ifdef __cplusplus
}
#endif
