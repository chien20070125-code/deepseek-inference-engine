//! Pictures: from pixels to the rows that enter the trunk.

use crate::Shown;
use ds_cuda::vision::{span_tokens, VisionCfg, VisionGpu, VisionWeights};
use ds_gguf::GgufSet;
use ds_quant::{decode_to_vec, QuantFormat};
use ds_state::Key128;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Bytes of encoded pictures that are kept (one has at most 10 MB): a conversation asks for its pictures again when the store has lost it.
const KEPT: usize = 1 << 30;

/// The encoder. Its weights stay in host memory; for pictures it takes 1.1 to 1.3 GB of VRAM, until [`Eyes::rest`].
pub struct Eyes {
    gpu: VisionGpu,
    cfg: VisionCfg,
    kept: VecDeque<(Key128, Arc<Vec<u16>>)>,
    /// The picture that is being encoded.
    going: Option<Key128>,
}

impl Eyes {
    /// From the `mmproj*.gguf` of a model directory.
    pub fn load(dir: &Path) -> Result<Eyes, String> {
        let file = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| Some(e.ok()?.path()))
            .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mmproj") && n.to_string_lossy().ends_with(".gguf")))
            .ok_or_else(|| format!("no mmproj*.gguf in {}", dir.display()))?;
        let e = |e: ds_gguf::Error| format!("{}: {e}", file.display());
        let set = GgufSet::open_paths(&[file.clone()]).map_err(e)?;
        let md = set.metadata();
        let kind = md.get_str("clip.projector_type").map_err(e)?;
        if kind != "deepseek41v" {
            return Err(format!("{}: a picture encoder of the kind {kind}", file.display()));
        }
        let u = |k: &str| md.get_uint(&format!("clip.vision.{k}")).map(|v| v as usize).map_err(e);
        let cfg = VisionCfg {
            layers: u("block_count")?,
            dim: u("embedding_length")?,
            heads: u("attention.head_count")?,
            inter: u("feed_forward_length")?,
            patch: u("patch_size")?,
            merge: u("projector.scale_factor")?,
            out: u("projection_dim")?,
            theta: 10000.0, // not in the file
            eps: md.get_float("clip.vision.attention.layer_norm_epsilon").map_err(e)? as f32,
        };
        let weights = VisionWeights::from_tensors(cfg, &mut |name| {
            let t = set.require_tensor(name).map_err(e)?;
            let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| format!("{name}: {e}"))?;
            decode_to_vec(fmt, &set.read_tensor(t).map_err(e)?).map_err(|e| format!("{name}: {e}"))
        })?;
        Ok(Eyes { gpu: VisionGpu::new(weights), cfg, kept: VecDeque::new(), going: None })
    }

    /// Encode something small, so that the first picture need not wait for kernels that are loaded.
    pub(crate) fn warm_up(&mut self) -> Result<(), String> {
        let side = self.cfg.patch * self.cfg.merge;
        self.gpu.encode(&vec![128; side * side * 3], side, side)?;
        self.rest();
        Ok(())
    }

    /// Give the VRAM back.
    pub(crate) fn rest(&mut self) {
        self.gpu.free();
        self.going = None;
    }

    /// The rows of a picture, one for each position it takes; None: not ready after `time`, ask again. A picture that is known costs nothing.
    pub(crate) fn look(&mut self, p: &Shown, time: Duration) -> Result<Option<Arc<Vec<u16>>>, String> {
        if let Some(i) = self.kept.iter().position(|k| k.0 == p.key) {
            let k = self.kept.remove(i).unwrap();
            self.kept.push_back(k);
            return Ok(Some(self.kept.back().unwrap().1.clone()));
        }
        let (w, h) = (p.picture.w as usize, p.picture.h as usize);
        if self.going != Some(p.key) {
            let n = span_tokens(&self.cfg, w, h)?;
            if n != p.picture.span as usize {
                return Err(format!("a picture of {w} x {h} takes {n} positions, not {}", p.picture.span));
            }
            self.gpu.begin(&p.picture.rgb, w, h)?;
            self.going = Some(p.key);
        }
        let Some(rows) = self.gpu.step(time)? else { return Ok(None) };
        self.going = None;
        let rows = Arc::new(rows);
        self.kept.push_back((p.key, rows.clone()));
        while self.kept.iter().map(|k| 2 * k.1.len()).sum::<usize>() > KEPT {
            self.kept.pop_front();
        }
        Ok(Some(rows))
    }
}
