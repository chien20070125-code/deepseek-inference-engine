# Notice: math ported from the Strata DeepSeek engine

The Rust in this crate is a new implementation. The formulas (not code) were taken from these MIT-licensed files of
Strata DSV41. Their copyright lines:

- `tools/dsv41/ref.py`, `tools/dsv41/ref_gguf.py`, `src/dsv41/ds4_kernels.cu`, `src/dsv41/ds4_model.cu`:
  "Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya,
  v1.1.17). Ported into Strata"
- the repository as a whole (`LICENSE`), including `src/dsv41/model/impl_*.inc` and `src/dsv41/ds4_route_core.cuh`:
  "Copyright (c) 2026 Niko1221 and the Strata contributors" (MIT)

| ported into | source | what |
|---|---|---|
| `src/ops.rs` `fp8_round`, `fp4_round_e4m3`, `fp4_round_pow2`, `e2m1_round` | `ref.py:38-79`, `ds4_kernels.cu:187-195` | activation rounding rules (block sizes, scale rules, E2M1 tie rule) |
| `src/ops.rs` `rope_freqs`, `rope_tail` | `ds4_model.cu:555-576`, `ref.py:88-109`, `ds4_kernels.cu:160-177` | YaRN frequency table, adjacent-pair rotation of the last 64 dims |
| `src/ops.rs` `hc_split`, `hc_pre`, `hc_post` | `ds4_kernels.cu:261-349, 405-463`, `ref.py:147-169` | hyper-connection mixes and Sinkhorn normalisation |
| `src/ops.rs` `route_score`, `route_pick`, `route_weights`, `swiglu` | `ds4_route_core.cuh:28-39`, `ds4_kernels.cu:552-621` | router and expert activation |
| `src/ops.rs` `attend`, `topk_sorted`, `candidate_rows` | `ref.py:197-225`, `ds4_kernels.cu:771-1025` | attention with sink, indexer top-k, candidate blocks |
| `src/engram.rs` | `src/dsv41/model/impl_engram.inc:53-67`, `ref_gguf.py:130-145` | n-gram hash |
| `src/model.rs` | `ref.py:228-371`, `ds4_kernels.cu:1460-1483`, `impl_load.inc:1956-1984` | block order (lagged pre-mix), attention / compressor / indexer flow, Engram gate, BF16 embedding |
| `src/dspark.rs` | `src/dsv41/model/impl_draft.inc`, `impl_attn.inc`, `tools/dsv41/dspark_ref.py` | the steps of the DSpark drafter |
