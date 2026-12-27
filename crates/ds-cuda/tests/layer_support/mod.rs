//! Shared by tests/layer.rs and `dsrs layer-check` (included there with #[path]): reads a layer dump written by
//! `dsrs layer-dump`, the layer's weights from the GGUF shards, runs the layer on the GPU (ds_cuda::layer) and compares
//! every step with the dump.
#![allow(dead_code)]

pub mod comp; // compressor / indexer (attached to every layer with ratio > 0 when the dump has its source layers)

use ds_cuda::layer::{Buf, LayerCfg, LayerGpu, Share, Tensor, ENG_ROW_SLOT, TMAX};
use ds_gguf::GgufSet;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const D: usize = 5120;
const HC: usize = 4;

/// Negative controls (env DSRS_LAYER_MUTANT, host side only, 0 = none): 1 = attend no compressed rows, 2 = pre vector
/// [1, 0, 0, 0] instead of the dumped one, 3 = the other rope table, 4 = KV memory rows shifted by one position.
/// A correct check must fail under each of them.
fn mutant() -> u32 {
    std::env::var("DSRS_LAYER_MUTANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// How the KV memory (Buf::Win) is filled before a call (review fix, 2026-12-21; the original always uploaded all reference rows,
/// so a kernel that never wrote its own KV row, or read a future row, was not caught):
/// - Chain (default): rows start as NaN; the rows of positions 0..p0 are the ones the GPU wrote itself in the earlier calls
///   (positions are run in order from 0), so a wrong or missing write shows up at the next position;
/// - Prefix (DSRS_LAYER_KV=prefix): before each call, reference rows 0..p0, NaN from p0 on (the GPU must write row p0 itself);
/// - Full (DSRS_LAYER_KV=full): the original behaviour, every reference row of the dump.
#[derive(PartialEq, Clone, Copy, Debug)]
pub enum KvMode {
    Chain,
    Prefix,
    Full,
}

pub fn kv_mode() -> KvMode {
    if mutant() == 4 {
        return KvMode::Prefix;
    }
    match std::env::var("DSRS_LAYER_KV").as_deref() {
        Ok("full") => KvMode::Full,
        Ok("prefix") => KvMode::Prefix,
        _ => KvMode::Chain,
    }
}

/// The trunk shards of a model directory (`*-NNNNN-of-MMMMM.gguf`, sorted by NNNNN; names differ between shards).
pub fn shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if !name.ends_with(".gguf") {
            continue;
        }
        if let Some(i) = name.rfind("-of-") {
            let num = &name[..i];
            if let Some(j) = num.rfind('-') {
                if let Ok(n) = num[j + 1..].parse::<u32>() {
                    v.push((n, p));
                }
            }
        }
    }
    v.sort();
    if v.is_empty() {
        return Err(format!("no *-NNNNN-of-MMMMM.gguf files in {}", dir.display()));
    }
    Ok(v.into_iter().map(|x| x.1).collect())
}

/// Rope frequencies, f32 as ds-ref `ops::rope_freqs` (ported from there; `ds4_model.cu:555-576`).
pub fn rope_freqs(dim: usize, original: u64, base: f64, factor: f64, beta_fast: f64, beta_slow: f64) -> Vec<f32> {
    let mut f: Vec<f32> = (0..dim / 2)
        .map(|i| {
            let e = (2 * i) as f32 / dim as f32;
            1.0f32 / (base as f32).powf(e)
        })
        .collect();
    if original > 0 {
        let corr = |rot: f64| dim as f64 * (original as f64 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = corr(beta_fast).floor().max(0.0);
        let high = corr(beta_slow).ceil().min(dim as f64 - 1.0);
        let den = (high - low).max(1e-3) as f32;
        for (i, fi) in f.iter_mut().enumerate() {
            let ramp = ((i as f32 - low as f32) / den).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *fi = *fi / factor as f32 * (1.0 - smooth) + *fi * smooth;
        }
    }
    f
}

/// A layer dump (`dsrs layer-dump`).
pub struct Dump {
    pub dir: PathBuf,
    pub layer: usize,
    pub positions: usize,
    pub ratio: usize,
    pub engram: bool,
    pub n_comp: usize,
    pub comp_rows: Vec<Vec<i32>>,
    pub engram_rows: Vec<Vec<u64>>,
    /// first position with per-step values (0 in the older dumps; h_in and pre_in exist for every position), and all lines.
    pub detail_from: usize,
    pub meta: HashMap<String, String>,
    cache: std::cell::RefCell<HashMap<String, std::rc::Rc<Vec<f32>>>>,
}

impl Dump {
    pub fn open(dir: &Path) -> Result<Dump, String> {
        let text = std::fs::read_to_string(dir.join("meta.txt")).map_err(|e| format!("{}: {e}", dir.join("meta.txt").display()))?;
        let mut kv = HashMap::new();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(" = ") {
                kv.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        let get = |k: &str| kv.get(k).cloned().ok_or_else(|| format!("meta.txt: {k} missing"));
        let num = |k: &str| -> Result<i64, String> { get(k)?.parse::<i64>().map_err(|_| format!("meta.txt: {k}")) };
        let positions = num("positions")? as usize;
        let list = |s: &str| -> Vec<i64> { s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect() };
        let comp_rows = (0..positions).map(|p| kv.get(&format!("comp_rows.{p}")).map_or(Vec::new(), |s| list(s).into_iter().map(|v| v as i32).collect())).collect();
        let engram = num("engram")? >= 0;
        let engram_rows = if engram { (0..positions).map(|p| list(&kv[&format!("engram_rows.{p}")]).into_iter().map(|v| v as u64).collect()).collect() } else { Vec::new() };
        Ok(Dump {
            dir: dir.to_path_buf(),
            layer: num("layer")? as usize,
            positions,
            ratio: num("ratio")? as usize,
            engram,
            n_comp: num("n_comp")? as usize,
            comp_rows,
            engram_rows,
            detail_from: num("detail_from").unwrap_or(0) as usize,
            meta: kv,
            cache: Default::default(),
        })
    }

    /// a number / a list of numbers of meta.txt.
    pub fn num(&self, k: &str) -> Option<usize> {
        self.meta.get(k)?.parse().ok()
    }
    pub fn list(&self, k: &str) -> Option<Vec<i64>> {
        Some(self.meta.get(k)?.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect())
    }

    /// All values of file `name.f32`.
    pub fn all(&self, name: &str) -> Result<std::rc::Rc<Vec<f32>>, String> {
        if let Some(v) = self.cache.borrow().get(name) {
            return Ok(v.clone());
        }
        let p = self.dir.join(format!("{name}.f32"));
        let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let rc = std::rc::Rc::new(v);
        self.cache.borrow_mut().insert(name.to_string(), rc.clone());
        Ok(rc)
    }

    /// Record of position `p` of a per-position file of `n` values.
    pub fn rec(&self, name: &str, p: usize, n: usize) -> Result<Vec<f32>, String> {
        let a = self.all(name)?;
        // per-step files of a dump with --detail-last start at position detail_from
        if self.detail_from > 0 && a.len() == (self.positions - self.detail_from) * n && p >= self.detail_from {
            return Ok(a[(p - self.detail_from) * n..(p - self.detail_from + 1) * n].to_vec());
        }
        if a.len() != self.positions * n {
            return Err(format!("{name}.f32: {} values, expected {} x {n}", a.len(), self.positions));
        }
        Ok(a[p * n..(p + 1) * n].to_vec())
    }
}

/// The model files and the layer on the GPU.
pub struct Setup {
    pub set: GgufSet,
    pub dump: Dump,
    pub gpu: LayerGpu,
    pub cfg: LayerCfg,
    pub comp: Option<comp::Sparse>,
}

fn meta_f(set: &GgufSet, k: &str) -> Result<f64, String> {
    set.metadata().get_float(&format!("deepseek41.{k}")).map_err(|e| e.to_string())
}
fn meta_u(set: &GgufSet, k: &str) -> Result<u64, String> {
    set.metadata().get_uint(&format!("deepseek41.{k}")).map_err(|e| e.to_string())
}

/// The layer on the GPU, with its compressor / indexer and the source layers it needs (P4c).
pub fn setup(gguf: &Path, dump_dir: &Path, layer: usize) -> Result<Setup, String> {
    let mut s = setup_alone(gguf, dump_dir, layer)?;
    comp::attach(&mut s, gguf, dump_dir)?;
    Ok(s)
}

fn setup_alone(gguf: &Path, dump_dir: &Path, layer: usize) -> Result<Setup, String> {
    setup_share(gguf, dump_dir, layer, Share::WHOLE)
}

/// The layer alone, or a card's part of it: compressed rows and row lists come from the dump.
pub fn setup_share(gguf: &Path, dump_dir: &Path, layer: usize, share: Share) -> Result<Setup, String> {
    let dump = Dump::open(&dump_dir.join(format!("L{layer}"))).or_else(|_| Dump::open(dump_dir))?;
    if dump.layer != layer {
        return Err(format!("the dump is of layer {}, not {layer}", dump.layer));
    }
    let set = GgufSet::open_paths(&shards(gguf)?).map_err(|e| e.to_string())?;
    let lim = set.read_array("deepseek41.swiglu_clamp_exp").map_err(|e| e.to_string())?.into_f32().map_err(|e| e.to_string())?;
    let rope_dim = meta_u(&set, "rope.dimension_count")? as usize;
    let freqs = if (dump.ratio > 0) != (mutant() == 3) {
        rope_freqs(
            rope_dim,
            meta_u(&set, "rope.scaling.original_context_length")?,
            meta_f(&set, "attention.compress_rope_freq_base")?,
            meta_f(&set, "rope.scaling.factor")?,
            meta_f(&set, "rope.scaling.yarn_beta_fast")?,
            meta_f(&set, "rope.scaling.yarn_beta_slow")?,
        )
    } else {
        rope_freqs(rope_dim, 0, meta_f(&set, "rope.freq_base")?, meta_f(&set, "rope.scaling.factor")?, meta_f(&set, "rope.scaling.yarn_beta_fast")?, meta_f(&set, "rope.scaling.yarn_beta_slow")?)
    };
    let name = |s: &str| format!("blk.{layer}.{s}");
    let et = |s: &str| set.require_tensor(&name(s)).map(|t| t.ty.id()).map_err(|e| e.to_string());
    let cfg = LayerCfg {
        eps: meta_f(&set, "attention.layer_norm_rms_epsilon")? as f32,
        hc_eps: meta_f(&set, "hyper_connection.epsilon")? as f32,
        route_scale: meta_f(&set, "expert_weights_scale")? as f32,
        swiglu_limit: lim[layer],
        hc_iters: meta_u(&set, "hyper_connection.sinkhorn_iterations")? as i32,
        freqs,
        max_pos: dump.positions,
        max_comp: dump.n_comp,
        fmt_exp_gu: et("ffn_gate_exps.weight")?,
        fmt_exp_down: et("ffn_down_exps.weight")?,
        fmt_engram_rows: if dump.engram { set.require_tensor("per_layer_token_embd.weight").map_err(|e| e.to_string())?.ty.id() } else { 0 },
        share,
    };
    if et("ffn_up_exps.weight")? != cfg.fmt_exp_gu {
        return Err("expert gate and up of different types".into());
    }
    let gpu = LayerGpu::new(&cfg, &mut |s: &str| match set.tensor(&name(s)) {
        None => Ok(None),
        Some(t) => Ok(Some(Tensor { fmt: t.ty.id(), bytes: set.read_tensor(t).map_err(|e| e.to_string())? })),
    })?;
    if gpu.has_engram() != dump.engram {
        return Err("Engram tensors and the dump disagree".into());
    }
    let s = Setup { set, dump, gpu, cfg, comp: None };
    if s.dump.n_comp > 0 {
        s.gpu.put_rows(Buf::Comp, 0, &s.dump.all("comp")?)?;
    }
    s.fill_win(0)?; // Chain: all NaN (the GPU writes row by row); Prefix / Full: replaced before every call
    Ok(s)
}

impl Setup {
    /// Gate, up and down matrix of an expert.
    pub fn expert(&self, e: usize) -> Result<[Vec<u8>; 3], String> {
        let l = self.dump.layer;
        let mut out: [Vec<u8>; 3] = Default::default();
        for (i, s) in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().enumerate() {
            let t = self.set.require_tensor(&format!("blk.{l}.{s}")).map_err(|e| e.to_string())?;
            let mut b = vec![0u8; t.expert_len().map_err(|e| e.to_string())? as usize];
            self.set.read_expert_into(t, e as u64, &mut b).map_err(|e| e.to_string())?;
            out[i] = b;
        }
        Ok(out)
    }

    /// Reference rows 0..p0, NaN after (history for a single call at p0, independent of the mode).
    pub fn fill_win_ref(&self, p0: usize) -> Result<(), String> {
        let w = self.dump.all("win")?;
        let mut v = vec![f32::NAN; w.len()];
        v[..p0 * 512].copy_from_slice(&w[..p0 * 512]);
        comp::fill_ref(self, p0)?;
        self.gpu.put_rows(Buf::Win, 0, &v)
    }

    /// KV memory before a call at position p0 (see [`KvMode`]).
    pub fn fill_win(&self, p0: usize) -> Result<(), String> {
        let w = self.dump.all("win")?;
        let n = w.len();
        match kv_mode() {
            KvMode::Full => self.gpu.put_rows(Buf::Win, 0, &w[..]),
            KvMode::Chain => self.gpu.put_rows(Buf::Win, 0, &vec![f32::NAN; n]),
            KvMode::Prefix => {
                let mut v = vec![f32::NAN; n];
                let k = p0 * 512;
                if mutant() == 4 {
                    // negative control: the rows 0..p0 are the reference rows shifted by one position
                    v[512..k.max(512)].copy_from_slice(&w[..k.max(512) - 512]);
                    if k > 0 {
                        v[..512].copy_from_slice(&w[..512]);
                    }
                } else {
                    v[..k].copy_from_slice(&w[..k]);
                }
                self.gpu.put_rows(Buf::Win, 0, &v)
            }
        }
    }

    /// Upload the inputs of rows p0 .. p0+t (reference values) and the reference KV memory; returns ncomp per row.
    pub fn load_inputs(&self, p0: usize, t: usize) -> Result<[i32; TMAX], String> {
        let dm = &self.dump;
        if kv_mode() != KvMode::Chain {
            self.fill_win(p0)?;
            comp::fill_ref(self, p0)?;
        }
        let mut ncomp = [0i32; TMAX];
        for r in 0..t {
            let p = p0 + r;
            self.gpu.upload(Buf::HIn, r * HC * D, &dm.rec("h_in", p, HC * D)?)?;
            let pre = if mutant() == 2 { vec![1.0, 0.0, 0.0, 0.0] } else { dm.rec("pre_in", p, HC)? };
            self.gpu.upload(Buf::PreIn, r * HC, &pre)?;
            let cr = &dm.comp_rows[p];
            ncomp[r] = if mutant() == 1 || self.comp.is_some() { 0 } else { cr.len() as i32 }; // with a compressor attached the GPU chooses
            if !cr.is_empty() && self.comp.is_none() {
                self.gpu.upload(Buf::CompIdx, r * 512, cr)?;
            }
            if dm.engram {
                let t = self.set.require_tensor("per_layer_token_embd.weight").map_err(|e| e.to_string())?;
                let rb = t.row_bytes().ok_or("engram row bytes")? as usize;
                for (i, &row) in dm.engram_rows[p].iter().enumerate() {
                    let mut b = vec![0u8; rb];
                    self.set.read_range_into(t, row * rb as u64, &mut b).map_err(|e| e.to_string())?;
                    self.gpu.upload(Buf::EngBytes, (r * 24 + i) * ENG_ROW_SLOT, &b)?;
                }
            }
        }
        comp::before_part_a(self, p0, t)?; // the source layers of this layer, rows p0 .. p0+t
        Ok(ncomp)
    }

    /// Run rows p0 .. p0+t through the whole layer; returns the GPU picks of each row.
    pub fn run(&mut self, p0: usize, t: usize) -> Result<Vec<[usize; 6]>, String> {
        let ncomp = self.load_inputs(p0, t)?;
        self.gpu.part_a(t, p0, &ncomp)?;
        let mut pk = vec![0i32; TMAX * 6];
        self.gpu.download(Buf::Picks, &mut pk)?;
        let picks: Vec<[usize; 6]> = (0..t).map(|r| std::array::from_fn(|i| pk[r * 6 + i] as usize)).collect();
        for p in &picks {
            for &e in p {
                if e >= 384 {
                    return Err(format!("GPU picked expert {e}"));
                }
                if !self.gpu.has_expert(e) {
                    let ex = self.expert(e)?;
                    self.gpu.ensure_expert(e, &mut |_| Ok(ex.clone()))?;
                }
            }
        }
        let ex = self.gpu.expert_table(&picks)?;
        self.gpu.part_b(t, &ex)?;
        Ok(picks)
    }
}

fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// Error statistics of one step over all rows.
#[derive(Default, Clone)]
pub struct StepErr {
    pub name: String,
    pub n: usize,
    /// relative L2 error per row: |gpu - ref| / |ref|
    pub rel: Vec<f64>,
    /// max |gpu - ref| / max |ref| per row
    pub maxrel: Vec<f64>,
    /// elements that differ at all (any amount) / total, summed over rows
    pub differ: usize,
    pub total: usize,
}

impl StepErr {
    // Review fix: f64::max ignores NaN, so a NaN output used to read as error 0 and pass; NaN now wins the fold.
    pub fn max_rel(&self) -> f64 {
        self.rel.iter().cloned().fold(0.0, nan_max)
    }
    pub fn mean_rel(&self) -> f64 {
        if self.rel.is_empty() { 0.0 } else { self.rel.iter().sum::<f64>() / self.rel.len() as f64 }
    }
    pub fn max_elem(&self) -> f64 {
        self.maxrel.iter().cloned().fold(0.0, nan_max)
    }
    fn add(&mut self, g: &[f32], r: &[f32]) {
        let (mut dd, mut rr, mut md, mut mr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (a, b) in g.iter().zip(r) {
            let d = *a as f64 - *b as f64;
            dd += d * d;
            rr += *b as f64 * *b as f64;
            md = md.max(d.abs());
            mr = mr.max((*b as f64).abs());
            if a != b {
                self.differ += 1;
            }
        }
        self.total += g.len();
        let bad = g.iter().any(|v| !v.is_finite());
        self.rel.push(if bad { f64::NAN } else if rr > 0.0 { (dd / rr).sqrt() } else { dd.sqrt() });
        self.maxrel.push(if bad { f64::NAN } else if mr > 0.0 { md / mr } else { md });
        self.n += 1;
    }
}

/// One position where the GPU's picks differ from the reference.
#[derive(Clone, Debug)]
pub struct PickDiff {
    pub pos: usize,
    pub gpu: [usize; 6],
    pub reference: [usize; 6],
    /// (expert, reference biased score, GPU biased score) of the experts in only one of the two sets
    pub detail: Vec<(usize, f32, f32)>,
}

pub struct Report {
    pub layer: usize,
    pub t: usize,
    pub positions: usize,
    pub steps: Vec<StepErr>,
    pub pick_diffs: Vec<PickDiff>,
    /// smallest gap between the 6th and 7th biased reference score over the positions (how close a pick was to flipping)
    pub min_margin: f32,
    pub experts_resident: usize,
    pub comp: Option<comp::CompReport>,
}

impl Report {
    pub fn step(&self, name: &str) -> Option<&StepErr> {
        self.steps.iter().find(|s| s.name == name)
    }
    pub fn text(&self) -> String {
        let mut s = String::new();
        s += &format!("{:<13} {:>7} {:>12} {:>12} {:>12} {:>14}\n", "step", "values", "max rel L2", "mean rel L2", "max |d|/max", "elems differ");
        for e in &self.steps {
            s += &format!(
                "{:<13} {:>7} {:>12.3e} {:>12.3e} {:>12.3e} {:>8}/{:<8}\n",
                e.name,
                e.total / e.n.max(1),
                e.max_rel(),
                e.mean_rel(),
                e.max_elem(),
                e.differ,
                e.total
            );
        }
        s += &format!("router picks: {} of {} positions identical (ordered lists of 6); smallest reference margin between pick 6 and 7: {:.3e}\n", self.positions - self.pick_diffs.len(), self.positions, self.min_margin);
        for d in &self.pick_diffs {
            s += &format!("  position {}: gpu {:?} ref {:?}; differing experts (expert, ref score+bias, gpu score+bias): {:?}\n", d.pos, d.gpu, d.reference, d.detail);
        }
        s += &format!("experts uploaded: {}\n", self.experts_resident);
        if let Some(c) = &self.comp {
            s += &c.text();
        }
        s
    }
}

/// The kernels a layer runs with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernels {
    /// The ones of layer.cu.
    Simple,
    /// Those of trunk.cu.
    Fast,
    /// And those of xs.cu for the experts ([`ds_cuda::stage::Sub::once`]).
    Once,
}

impl From<bool> for Kernels {
    fn from(fast: bool) -> Kernels {
        if fast { Kernels::Fast } else { Kernels::Simple }
    }
}

/// The steps that can be compared: only the simple kernels keep the FFN output apart and the roped q.
fn steps_of(su: &Setup, k: Kernels) -> Vec<&'static (&'static str, Buf, usize, bool)> {
    STEPS.iter().filter(|s| (!s.3 || su.dump.engram) && !(k != Kernels::Simple && matches!(s.1, Buf::Moe | Buf::Q))).collect()
}

/// The steps compared: (dump name, buffer, values per row, engram only).
const STEPS: &[(&str, Buf, usize, bool)] = &[
    ("engram_in", Buf::EngIn, HC * D, true),
    ("engram_gates", Buf::EngGates, HC, true),
    ("a_mix", Buf::AMix, 24, false),
    ("x_attn", Buf::XAttn, D, false),
    ("qr", Buf::Qr, 1280, false),
    ("q", Buf::Q, 32768, false),
    ("kv", Buf::KvNew, 512, false),
    ("o", Buf::O, 32768, false),
    ("attn_out", Buf::AttnOut, D, false),
    ("mid", Buf::Mid, HC * D, false),
    ("f_mix", Buf::FMix, 24, false),
    ("x_ffn", Buf::XFfn, D, false),
    ("rscore", Buf::Score, 384, false),
    ("rw", Buf::Rw, 6, false),
    ("moe_out", Buf::Moe, D, false),
    ("h_out", Buf::HOut, HC * D, false),
];

/// Run every dumped position (T = 1: one row per call; T = 2: pairs p, p+1) and compare.
pub fn run_check(gguf: &Path, dump: &Path, layer: usize, t: usize, k: impl Into<Kernels>) -> Result<Report, String> {
    let k = k.into();
    if t < 1 || t > TMAX {
        return Err("T must be 1 or 2".into());
    }
    let mut su = setup(gguf, dump, layer)?;
    comp::set_fast(&su, k)?;
    let mut crep = comp::CompReport::default();
    let kinds = steps_of(&su, k);
    let mut steps: Vec<StepErr> = kinds.iter().map(|s| StepErr { name: s.0.into(), ..Default::default() }).collect();
    let mut pick_diffs = Vec::new();
    let mut min_margin = f32::INFINITY;
    let bias: Vec<f32> = {
        let tns = su.set.require_tensor(&format!("blk.{layer}.exp_probs_b.bias")).map_err(|e| e.to_string())?;
        su.set.read_tensor(tns).map_err(|e| e.to_string())?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let mut done = 0;
    // the list of calls (as before: p0 = 0, t, 2 t ..; with a compressor attached T = 2 also runs the odd starts)
    let calls = comp::calls(&su, t);
    for (ci, &(p0, t, restart)) in calls.iter().enumerate() {
        if restart {
            comp::restart(&su)?;
            su.fill_win(0)?;
        }
        if p0 < su.dump.detail_from {
            // no per-step values here: part A only, and the checks of the compressor / indexer
            let nc = su.load_inputs(p0, t)?;
            su.gpu.part_a(t, p0, &nc)?;
            comp::check_call(&su, p0, t, &mut crep)?;
            continue;
        }
        let picks = su.run(p0, t)?;
        comp::check_call(&su, p0, t, &mut crep)?;
        for (si, st) in kinds.iter().enumerate() {
            let mut g = vec![0.0f32; t * st.2];
            su.gpu.download(st.1, &mut g)?;
            for r in 0..t {
                let refv = su.dump.rec(st.0, p0 + r, st.2)?;
                if st.0 == "rw" {
                    // weights are only comparable when the picks agree
                    let rp = su.dump.rec("picks", p0 + r, 6)?;
                    if rp.iter().zip(&picks[r]).any(|(a, &b)| *a as usize != b) {
                        continue;
                    }
                }
                steps[si].add(&g[r * st.2..(r + 1) * st.2], &refv);
            }
        }
        if su.comp.is_some() {
            // positions over the h_out limit or with other picks, with what differs there
            comp::check_over(&su, p0, t, &steps, &picks, &mut crep)?;
        }
        let mut gs = vec![0.0f32; t * 384];
        su.gpu.download(Buf::Score, &mut gs)?;
        for r in 0..t {
            let p = p0 + r;
            let rp: Vec<usize> = su.dump.rec("picks", p, 6)?.iter().map(|&v| v as usize).collect();
            let rs = su.dump.rec("rscore", p, 384)?;
            let mut keyed: Vec<f32> = rs.iter().zip(&bias).map(|(a, b)| a + b).collect();
            keyed.sort_by(|a, b| b.partial_cmp(a).unwrap());
            min_margin = min_margin.min(keyed[5] - keyed[6]);
            if rp.as_slice() != picks[r].as_slice() {
                let mut detail = Vec::new();
                for &e in rp.iter().chain(picks[r].iter()) {
                    if !(rp.contains(&e) && picks[r].contains(&e)) && !detail.iter().any(|d: &(usize, f32, f32)| d.0 == e) {
                        detail.push((e, rs[e] + bias[e], gs[r * 384 + e] + bias[e]));
                    }
                }
                pick_diffs.push(PickDiff { pos: p, gpu: picks[r], reference: std::array::from_fn(|i| rp[i]), detail });
            }
        }
        done += t;
        if calls.get(ci + 1).map_or(true, |c| c.2) {
            comp::check_history(&su, p0 + t, &mut crep)?; // end of a chain
        }
    }
    Ok(Report { layer, t, positions: done, steps, pick_diffs, min_margin, experts_resident: su.gpu.experts_resident(), comp: su.comp.is_some().then_some(crep) })
}

pub struct Timing {
    pub position: usize,
    pub runs: Vec<f64>,
    pub median: f64,
}

/// Time of the whole layer as one CUDA graph at the last position(s) of the dump: `runs` runs of `repeats` replays.
pub fn time_layer(gguf: &Path, dump: &Path, layer: usize, t: usize, repeats: usize, runs: usize, k: impl Into<Kernels>) -> Result<Timing, String> {
    let mut su = setup(gguf, dump, layer)?;
    comp::set_fast(&su, k.into())?;
    let p0 = su.dump.positions - t;
    su.fill_win_ref(p0)?;
    let picks = su.run(p0, t)?;
    let ncomp = su.load_inputs(p0, t)?;
    let ex = su.gpu.expert_table(&picks)?;
    let mut v = Vec::new();
    for _ in 0..runs.max(1) {
        v.push(su.gpu.time(t, p0, &ncomp, &ex, repeats)?);
    }
    let mut s = v.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(Timing { position: p0, median: s[s.len() / 2], runs: v })
}

/// Review addition: repeatability. Every dumped position (rows p0 .. p0+t) is run `reps` times with the same inputs; all step
/// buffers, the picks and the KV rows written must be bit-identical to the first run. Then the whole layer is replayed 200
/// times as one CUDA graph at the last position and its output must be bit-identical to the eager run. Returns
/// (calls, buffers that differed from the first run, graph output differs).
pub fn run_repeat(gguf: &Path, dump: &Path, layer: usize, t: usize, reps: usize, k: impl Into<Kernels>) -> Result<(usize, usize, bool), String> {
    let (mut su, k) = (setup(gguf, dump, layer)?, k.into());
    comp::set_fast(&su, k)?;
    let np = su.dump.positions;
    let steps = steps_of(&su, k);
    let snapshot = |su: &Setup, p0: usize| -> Result<Vec<Vec<u8>>, String> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        for st in &steps {
            let mut g = vec![0.0f32; t * st.2];
            su.gpu.download(st.1, &mut g)?;
            out.push(g.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect());
        }
        let mut pk = vec![0i32; TMAX * 6];
        su.gpu.download(Buf::Picks, &mut pk)?;
        out.push(pk.iter().flat_map(|v| v.to_le_bytes()).collect());
        let win = su.gpu.rows(Buf::Win, p0 + t)?;
        out.push(win.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect());
        out.extend(comp::snapshot(su, p0, t)?);
        Ok(out)
    };
    let (mut calls, mut bad) = (0usize, 0usize);
    // with a compressor attached, the last 24 positions (everything runs there: ratio 2 rows, scores, candidate blocks)
    let mut p0 = if su.comp.is_some() { np.saturating_sub(24) } else { 0 };
    let mut last: Option<(usize, Vec<Vec<u8>>)> = None;
    while p0 + t <= np {
        su.fill_win_ref(p0)?;
        su.run(p0, t)?;
        let first = snapshot(&su, p0)?;
        for _ in 1..reps {
            su.fill_win_ref(p0)?;
            su.run(p0, t)?;
            let again = snapshot(&su, p0)?;
            calls += 1;
            bad += first.iter().zip(&again).filter(|(a, b)| a != b).count();
        }
        calls += 1;
        last = Some((p0, first));
        p0 += t;
    }
    let (lp, lsnap) = last.ok_or("no positions")?;
    let hout_idx = steps.iter().position(|s| s.0 == "h_out").unwrap();
    // graph replay at the last position (time_layer's recipe), then compare the output buffer with the eager run
    su.fill_win_ref(lp)?;
    let picks = su.run(lp, t)?;
    let ncomp = su.load_inputs(lp, t)?;
    let ex = su.gpu.expert_table(&picks)?;
    su.gpu.time(t, lp, &ncomp, &ex, 200)?;
    let after = snapshot(&su, lp)?;
    let graph_differs = after[hout_idx] != lsnap[hout_idx];
    Ok((calls, bad, graph_differs))
}
