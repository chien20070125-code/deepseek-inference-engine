// The routed experts of a window, each read once however many of its rows want it (xs.cu). C ABI used by crates/ds-cuda/src/xs.rs and layer.cu.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XS_ROWS 4                    // rows of a launch

typedef struct XsArgs {
    const void* const* blob;         // device: [t][6] the experts of the rows, gate at 0, 16-byte aligned; NULL = not in VRAM: it costs nothing, and nothing is written for it
    uint32_t up_off, down_off;       // where the other two matrices are, multiples of 16
    const float* x;                  // [t][5120]
    float* act;                      // [t][6][fe] hidden values: silu(min(gate x, lim)) * clamp(up x, -lim, lim)
    float* out;                      // [t][6][5120] down act
    int32_t t, fe;                   // rows; hidden units: 2304, or the 1280 or 1024 of a card of a pair
    float lim;
    uint32_t* turn;                  // device: one number, 0 before the first xs_gu. xs_gu counts in it, the xs_down behind it sets it back: they follow each other in one stream
} XsArgs;

int32_t xs_ok(int32_t fmt_gu, int32_t fmt_down, int32_t fe);
int32_t xs_gu(int32_t fmt, const XsArgs* a, void* stream);     // act
int32_t xs_down(int32_t fmt, const XsArgs* a, void* stream);   // out

#ifdef __cplusplus
}
#endif
