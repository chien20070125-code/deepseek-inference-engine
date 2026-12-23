// Upload loop (page-locked RAM -> VRAM ring) for "dsrs bench-dram".
#include "dsc.h"
#include <cuda_runtime.h>
#include <vector>
#include <thread>
#include <chrono>

int32_t dsc_fail_(cudaError_t e, const char* where);
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return dsc_fail_(e_, #call); } while (0)

// Copies 9 MB-style chunks from the page-locked pieces (round robin over all pieces and chunks) into a ring of
// `nslots` VRAM slots until *stop != 0. At most `nslots` copies are in flight (one per slot). *counter (bytes of
// completed copies) is updated as copies finish. `nstreams` copy streams are used in turn.
extern "C" int32_t dram_upload(int32_t dev, const uint64_t* piece_ptrs, int32_t n_pieces, uint64_t piece_bytes,
                               uint64_t chunk, int32_t nslots, int32_t nstreams, volatile int32_t* stop,
                               volatile uint64_t* counter) {
    CK(cudaSetDevice(dev));
    unsigned char* ring = nullptr;
    CK(cudaMalloc(&ring, chunk * nslots));
    std::vector<cudaStream_t> st(nstreams);
    for (auto& s : st) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> ev(nslots);
    for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    const uint64_t per_piece = piece_bytes / chunk;
    const uint64_t total = per_piece * (uint64_t) n_pieces;
    uint64_t i = 0, done = 0;  // issued, credited
    int32_t rc = 0;
    while (!*stop && rc == 0) {
        // free a slot: wait for the oldest copy when the ring is full, credit every finished copy
        while (done < i && (i - done >= (uint64_t) nslots || cudaEventQuery(ev[done % nslots]) == cudaSuccess)) {
            cudaError_t e = cudaEventSynchronize(ev[done % nslots]);
            if (e != cudaSuccess) { rc = dsc_fail_(e, "dram_upload sync"); break; }
            *counter += chunk;
            ++done;
        }
        if (rc) break;
        uint64_t c = i % total;
        const unsigned char* src = (const unsigned char*) piece_ptrs[c / per_piece] + (c % per_piece) * chunk;
        cudaStream_t s = st[i % nstreams];
        cudaError_t e = cudaMemcpyAsync(ring + (i % nslots) * chunk, src, chunk, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaEventRecord(ev[i % nslots], s);
        if (e != cudaSuccess) { rc = dsc_fail_(e, "dram_upload copy"); break; }
        ++i;
    }
    for (auto& s : st) cudaStreamSynchronize(s);
    for (auto& e : ev) cudaEventDestroy(e);
    for (auto& s : st) cudaStreamDestroy(s);
    cudaFree(ring);
    return rc;
}
