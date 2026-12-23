// C ABI of the picture encoder (vision.cu). Matrices are fp16, row-major [out][in]; vectors are f32. Every width (dim, inter, 3 p^2, dim m^2,
// out) is even, so every row starts on 4 bytes.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsvBlock {
    const uint16_t *qkv, *o, *gate, *up, *down;
    const float *ln1, *ln2, *qkv_b, *o_b;
} DsvBlock;

typedef struct DsvModel {
    int32_t layers, dim, heads, inter, patch, merge, out;
    float eps;
    const uint16_t *patch_w, *w1, *w2;
    const float *patch_b, *post_ln, *b1, *b2;
    const uint16_t* marks;   // 3 rows of `out`, BF16: img_start, image_newline, img_end
    const DsvBlock* blocks;  // host array of `layers`
} DsvModel;

// Device bytes of scratch for a picture of gh x gw patches (only the shape fields of `m` are read).
uint64_t dsv_work_bytes(const DsvModel* m, int32_t gh, int32_t gw);
// A picture: dsv_begin, dsv_block for every block in turn, dsv_end; the scratch `work` holds what it has come to in between. Each returns when
// its work is done.
// rgb: host, gh p x gw p x 3 bytes. rot: host, max(gh, gw) x dim / heads / 4 pairs (sin, cos).
int32_t dsv_begin(const DsvModel* m, const uint8_t* rgb, int32_t gh, int32_t gw, const float* rot, void* work, void* stream);
int32_t dsv_block(const DsvModel* m, int32_t gh, int32_t gw, int32_t block, void* work, void* stream);
// span: host, (n_h (n_w + 1) + 2) x out, BF16.
int32_t dsv_end(const DsvModel* m, int32_t gh, int32_t gw, void* work, uint16_t* span, void* stream);

#ifdef __cplusplus
}
#endif
