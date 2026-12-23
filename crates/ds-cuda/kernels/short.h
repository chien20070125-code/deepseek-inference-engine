// The output head with a short cut that does not change its result where it matters. The exact matrix (Q5_K, 455 MB) is too much to read for a
// few rows; beside it lies the same one in 2 bits (166 MB), whose logits are off by a quarter of what the logits of a row are spread. With it
// every token gets an approximate logit, and those that come near the largest one of their row get the exact one. The rest keep the approximate
// one: they are too far down to be drawn. Of a list that is too long for its place no token gets the exact one: which ones came first would be chance.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSH_DIM 5120
#define DSH_ROWS 8          // most rows of x
#define DSH_LIST 2048       // most tokens of a row that get the exact logit

typedef struct DshHead {
    const uint8_t* exact;   // Q5_K, vocab x 5120
    uint32_t* code;         // (vocab + 256) x 320 words of 16 codes, the rows behind the last token 0: the value of code c is (c - 1.5) * step[token]
    float* step;            // vocab
    int32_t vocab;          // a multiple of 256
} DshHead;
// Device memory for a run, all 0 before the first one.
typedef struct DshWork {
    uint32_t top[DSH_ROWS];                // order() of the largest approximate logit
    uint32_t n[DSH_ROWS][2];               // tokens near it: the nearer half of the way, the rest of it (with a list for the host all are in the first)
    uint64_t rest[DSH_ROWS];
    uint32_t done, pad[3];
    uint32_t id[DSH_ROWS][2][DSH_LIST];
    float y[DSH_ROWS][DSH_LIST];           // exact logits for the host
} DshWork;
// What the host gets of a row.
typedef struct DshList {
    uint32_t n;             // tokens near the best one; if there are more than DSH_LIST, none of them is here, and all kept the approximate logit
    float top;              // the largest approximate logit
    double rest;            // about the sum of exp(logit - top) over all other tokens
    uint32_t id[DSH_LIST];  // in no order
    float y[DSH_LIST];
} DshList;

// Fill code and step from the exact matrix.
int32_t dsh_make(const DshHead* h, void* stream);
// y[t][token] = r[t] * W[token] . x[t]. x: as codes of -127 .. 127 with a scale for 32 values, q[t][5120] and m[t][160] = (scale, scale * sum of the
// codes), and for the exact logits as f32 if x is given, else the codes. r NULL = 1. `near_`: how far below the largest logit of its row a
// token still gets the exact one, if no more than DSH_LIST are that near; without a list those within half of it still do if they are no more.
// list: page-locked host memory for t rows, or NULL.
typedef struct DshRun {
    const uint8_t* q;
    const float* m;
    const float *x, *r;
    float near_;
    int32_t t;
    float* y;
    DshWork* work;
    DshList* list;
    const uint32_t* seq;    // with a list: *seq goes to *done when the lists are complete (page-locked host memory, both)
    volatile uint32_t* done;
} DshRun;
int32_t dsh_run(const DshHead* h, const DshRun* a, void* stream);

// The head behind the trunk as a CUDA graph: v[t] / rms(v[t]) * norm is x[t]. The host fills v and seq and launches; the lists are complete when
// done == seq.
typedef struct DshHost {
    uint32_t seq;
    volatile uint32_t done;
    uint32_t pad[62];
    float v[DSH_ROWS][DSH_DIM];
    DshList list[DSH_ROWS];
} DshHost;
int32_t dsh_create(const DshHead* h, const float* norm, float eps, float near_, void** out);
int32_t dsh_destroy(void* s);
int32_t dsh_host(void* s, DshHost** host, float** y, uint64_t* bytes);  // y: device, the logits [t][vocab] of the last run
int32_t dsh_launch(void* s, int32_t t);
int32_t dsh_sync(void* s);
int32_t dsh_all(void* s, int32_t t);  // the exact logits of all tokens for row t of the last run, in y; returns when they are there

#ifdef __cplusplus
}
#endif
