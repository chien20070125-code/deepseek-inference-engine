//! The DSpark drafter of a model directory, on the GPU (ds_cuda::dspark).

use crate::stage::{D, TAPPED};
use ds_cuda::dspark::{DraftCfg, DraftGpu, Tensor, BLOCK, SEED_MAX};
use ds_cuda::short::ShortHead;
use ds_cuda::stage::TAPS;
use ds_gguf::GgufSet;
use ds_ref::{dspark::NOISE_TOKEN, Model};
use std::path::Path;
use std::sync::Arc;

/// [`DraftCfg::near`]
const NEAR: f32 = 8.0;

pub fn load(dir: &Path, host: &Model, matrix: Arc<ShortHead>, seats: usize) -> Result<DraftGpu, String> {
    let file = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.to_string_lossy().ends_with("DSpark.gguf"))
        .ok_or_else(|| format!("no *DSpark.gguf in {}", dir.display()))?;
    let e = |e: ds_gguf::Error| format!("{}: {e}", file.display());
    let set = GgufSet::open_paths(&[file.clone()]).map_err(e)?;
    let md = set.metadata();
    let f = |k: &str| md.get_float(&format!("dflash.{k}")).map(|v| v as f32).map_err(e);
    let layers = set.read_array("dflash.target_layers").map_err(e)?.into_i32().map_err(e)?;
    if layers.iter().map(|&l| l as usize).ne(TAPPED) {
        return Err(format!("{}: reads the trunk layers {layers:?}, the engine gives {TAPPED:?}", file.display()));
    }
    let cfg = DraftCfg {
        eps: f("attention.layer_norm_rms_epsilon")?,
        hc_eps: f("hyper_connection.epsilon")?,
        route_scale: f("expert_weights_scale")?,
        swiglu_limit: *set.read_array("dflash.swiglu_clamp_exp").map_err(e)?.into_f32().map_err(e)?.first().ok_or("dflash.swiglu_clamp_exp is empty")?,
        hc_iters: md.get_uint("dflash.hyper_connection.sinkhorn_iterations").map_err(e)? as i32,
        freqs: host.freqs_win.clone(),
        vocab: host.cfg.vocab,
        noise: host.embed(NOISE_TOKEN)?,
        seats,
        drafts: BLOCK,
        near: NEAR,
    };
    DraftGpu::new(&cfg, matrix, &mut |n| {
        let t = set.require_tensor(n).map_err(e)?;
        Ok(Tensor { fmt: t.ty.id(), bytes: set.read_tensor(t).map_err(e)? })
    })
}

/// The drafter's window rows for the first `n` positions that left `taps`, from `p0` on.
pub fn seed(d: &mut DraftGpu, seat: usize, p0: usize, taps: &[Vec<f32>; TAPS], n: usize) -> Result<(), String> {
    for a in (0..n).step_by(SEED_MAX) {
        let mut rows = Vec::with_capacity(SEED_MAX * TAPS * D);
        for t in a..n.min(a + SEED_MAX) {
            taps.iter().for_each(|k| rows.extend_from_slice(&k[t * D..(t + 1) * D]));
        }
        d.seed(seat, p0 + a, &rows)?;
    }
    Ok(())
}
