// Which token each row of a window is. The kernels read this from device memory, so one captured graph serves every position.
#pragma once
#include <stdint.h>

#define DSL_TMAX 8  // most rows of one window

// Row t of a window: position `pos` of the conversation in seat `seat` (each seat has its own KV memory). Rows first .. t of the
// window belong to that seat and sit at consecutive positions; a row of another seat starts a new run.
typedef struct DslRow {
    int32_t pos, seat, first, pad;
} DslRow;
typedef struct DslStep {
    DslRow row[DSL_TMAX];
} DslStep;
