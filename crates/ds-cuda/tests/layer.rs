//! One real trunk layer on the GPU against the CPU reference (ds-ref), on the real weights.
//!
//! Needs the model (env DSRS_GGUF, default the 1214 IQ2_XXS set) and a dump from `dsrs layer-dump` (env DSRS_LAYER_DUMP,
//! default <workspace>/runs/layer/dump with sub-folders L0, L1, L3). A test whose dump folder is missing fails (it does not
//! pass silently). Run with:  cargo test --release -p ds-cuda --test layer -- --test-threads 1
//!
//! Pass criteria:
//! - the router's 6 picks (in order) are identical to the reference at every position;
//! - the streams leaving the layer: relative L2 error |gpu - ref| / |ref| <= 1e-3 at every position. The reviewer measured
//!   that the Strata engine's int8 activation rounding moves block 0 by 0.85 % and the mean log-prob by only 0.04 nats, and
//!   f32 instead of f64 expert sums by 0.019 nats; 1e-3 is 8.5x below the int8 effect, while a wrong step (a missing
//!   rope, a wrong sink, a wrong HC matrix) moves the output by far more than 1 %.

#[path = "layer_support/mod.rs"]
mod layer_support;

use layer_support::Kernels::{Fast, Once, Simple};
use std::path::PathBuf;

const TOL_H: f64 = 1e-3;

fn gguf() -> PathBuf {
    std::env::var_os("DSRS_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder"))
}

fn dump() -> PathBuf {
    std::env::var_os("DSRS_LAYER_DUMP")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/layer/dump"))
}

/// With the simple kernels, with the fast ones, and with those that read an expert once.
fn check(layer: usize, t: usize) {
    for k in [Simple, Fast, Once] {
        let rep = layer_support::run_check(&gguf(), &dump(), layer, t, k).unwrap_or_else(|e| panic!("layer {layer} T {t} {k:?}: {e}"));
        println!("layer {layer}, T = {t}, {k:?}, {} positions\n{}", rep.positions, rep.text());
        assert!(rep.positions >= 8, "fewer than 8 positions checked");
        assert!(rep.pick_diffs.is_empty(), "router picks differ at {} positions: {:?}", rep.pick_diffs.len(), rep.pick_diffs);
        let h = rep.step("h_out").unwrap();
        assert!(h.max_rel() <= TOL_H, "h_out max rel L2 {:.3e} > {TOL_H:e}", h.max_rel());
    }
}

#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer0_plain_window_t1() {
    check(0, 1);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer0_plain_window_t2() {
    check(0, 2);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer3_reads_compressed_rows_t1() {
    check(3, 1);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer3_reads_compressed_rows_t2() {
    check(3, 2);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer1_engram_t1() {
    check(1, 1);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer1_engram_t2() {
    check(1, 2);
}

// Review additions -----------------------------------------------------------------------------------------------------

fn repeat(layer: usize, t: usize) {
    for k in [Simple, Fast, Once] {
        let (calls, bad, graph) = layer_support::run_repeat(&gguf(), &dump(), layer, t, 30, k).unwrap_or_else(|e| panic!("layer {layer} T {t} {k:?}: {e}"));
        println!("layer {layer}, T = {t}, {k:?}: {calls} calls, {bad} buffers differed from the first run of their position, graph replay differs: {graph}");
        assert_eq!(bad, 0, "outputs differ between identical runs (race?)");
        assert!(!graph, "CUDA graph replay differs from the eager run");
    }
}

#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer0_30_runs_identical_t1() {
    repeat(0, 1);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer0_30_runs_identical_t2() {
    repeat(0, 2);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer1_30_runs_identical_t2() {
    repeat(1, 2);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer3_30_runs_identical_t1() {
    repeat(3, 1);
}
#[test]
#[ignore = "needs the model and a dump from dsrs layer-dump (runs/layer/dump or DSRS_LAYER_DUMP); run with -- --ignored"]
fn layer3_30_runs_identical_t2() {
    repeat(3, 2);
}
