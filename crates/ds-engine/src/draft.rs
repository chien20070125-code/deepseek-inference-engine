//! The DSpark drafter of a model directory, on the GPU (ds_cuda::dspark).

use crate::stage::{D, TAPPED};
use ds_cuda::dspark::{DraftCfg, DraftGpu, Tensor, BLOCK, SEED_MAX};
use ds_cuda::short::ShortHead;
use ds_cuda::stage::TAPS;
use ds_gguf::GgufSet;
use ds_ref::{dspark::NOISE_TOKEN, Model};
use ds_st::StSet;
use std::path::Path;
use std::sync::Arc;

/// [`DraftCfg::near`]
const NEAR: f32 = 8.0;

/// What a file with changes says besides tensors of the drafter: which experts of a block are kept (I32 numbers), and to which tensors the changes belong (I64: their [`crc32`]).
const KEPT: [&str; 3] = ["blk.0.kept", "blk.1.kept", "blk.2.kept"];
const BASE: &str = "base.crc32";

/// The checksum of zlib, of parts one after another: begin with !0, the result is the complement.
fn crc32(c: u32, bytes: &[u8]) -> u32 {
    let table: [u32; 256] = std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| c >> 1 ^ (0xEDB88320 & (c & 1).wrapping_neg())));
    bytes.iter().fold(c, |c, &b| table[(c as u8 ^ b) as usize] ^ (c >> 8))
}

/// `changes`: a file of safetensors whose tensors take the place of those of the same name.
pub fn load(dir: &Path, changes: Option<&Path>, host: &Model, matrix: Arc<ShortHead>, seats: usize) -> Result<DraftGpu, String> {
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
    let new = changes.map(|p| StSet::open_files(&[p]).map_err(|e| format!("{}: {e}", p.display()))).transpose()?;
    let of = |n: &str| new.as_ref().and_then(|s| Some((s, s.get(n)?)));
    let read = |n: &str| of(n).map(|(s, t)| s.read(t).map_err(|e| format!("{n}: {e}"))).transpose();
    let mut kept: [Vec<usize>; 3] = Default::default();
    for (n, k) in KEPT.iter().zip(&mut kept) {
        *k = read(n)?.unwrap_or_default().chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
    }
    if let Some(s) = &new {
        let mut names: Vec<&str> = s.tensors().iter().map(|t| t.name.as_str()).filter(|n| *n != BASE && !KEPT.contains(n)).collect();
        names.sort_unstable();
        let mut crc = !0;
        for n in names {
            crc = crc32(crc, &set.read_tensor(set.require_tensor(n).map_err(e)?).map_err(e)?);
        }
        let want = read(BASE)?.and_then(|b| Some(i64::from_le_bytes(b.try_into().ok()?)));
        if want != Some(!crc as i64) {
            return Err(format!("the changes of the drafter belong to another one than {} ({want:x?}, here {:x})", file.display(), !crc));
        }
        crate::log(|| format!("drafter: {} tensors changed, experts kept {:?}", s.tensors().len(), kept.each_ref().map(Vec::len)));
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
        kept,
    };
    DraftGpu::new(&cfg, matrix, &mut |n| {
        let t = set.require_tensor(n).map_err(e)?;
        let bytes = match read(n)? {
            Some(b) => b,
            None => set.read_tensor(t).map_err(e)?,
        };
        Ok(Tensor { fmt: t.ty.id(), bytes })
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
