//! the compressor and the indexer of DeepSeek V4.1 Flash on the GPU (kernels/comp.cu, comp.h). A [`CompGpu`] is attached
//! to a [`crate::layer::LayerGpu`]; part A of the layer then runs it before the attention, and the attention reads the
//! compressed rows it chose directly on the device.
//!
//! Shared between layers: a [`KvSource`] (compressor inputs, compressed rows, index keys of one KV source layer) belongs to that
//! source and to every layer that reads its rows; a [`Selection`] (chosen rows, candidate blocks) is written by the index source
//! of a step and read by the layers after it, until the next index source writes it again.

use crate::layer::{Row, Tensor, TMAX};
use crate::pack::{pack_rounded, unpack, Fmt};
use crate::read::{DevTensor, SourceRows};
use crate::{check, DevBuf};
use std::ffi::c_void;
use std::sync::Arc;

/// Values of one compressed row / latent, one index key, and the index query (32 heads x 128).
pub const ROW: usize = 512;
pub const KEY: usize = 128;
pub const IX_HEADS: usize = 32;
/// Most rows an index source can pick (stride of the row list).
pub const MAX_TOPK: usize = 512;
/// Most candidate blocks the fast step can choose (stride of their list).
pub const MAX_CAND: usize = 2048;
/// Positions of the compressor inputs that are kept.
pub const GRP_SLOTS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DspStore {
    grp_kv: *mut f32,
    grp_gate: *mut f32,
    rows: *mut u8,
    keys: *mut u8,
    max_rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DspPicks {
    idx: *mut i32,
    cnt: *mut i32,
    cand: *mut u8,
    max_blocks: i32,
    blocks: *mut i32,
    nblocks: *mut i32,
}

/// `DspLayer` of comp.h (same fields in the same order; the size is checked in [`CompGpu::new`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DspLayer {
    comp_kv: *const c_void,
    fmt_comp_kv: i32,
    comp_gate: *const c_void,
    fmt_comp_gate: i32,
    comp_norm: *const f32,
    ix_k: *const c_void,
    fmt_ix_k: i32,
    ix_k_norm: *const f32,
    ix_q_b: *const c_void,
    fmt_ix_q_b: i32,
    ix_proj: *const c_void,
    fmt_ix_proj: i32,
    freqs: *const f32,
    eps: f32,
    ratio: i32,
    is_source: i32,
    is_index: i32,
    cand_role: i32,
    topk: i32,
    cand_blocks: i32,
    cand_block: i32,
    store: DspStore,
    picks: DspPicks,
    ckr: *mut f32,
    cgr: *mut f32,
    lat: *mut f32,
    iq: *mut f32,
    iw: *mut f64,
    score: *mut f32,
    iq_raw: *mut f32,
    iw_raw: *mut f32,
    bmax: *mut f32,
    sel: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DspSelJob {
    v: *const f32,
    n: i32,
    k: i32,
    idx: *mut i32,
    cnt: *mut i32,
    flag: *mut u8,
}

extern "C" {
    fn dsp_step(layer: *const DspLayer, x: *const f32, qr: *const f32, t: i32, step: *const c_void, n_score: i32, nb_cand: i32, stream: *mut c_void) -> i32;
    fn dsp_need(layer: *const DspLayer, rows: *const Row, t: i32, n_score: *mut i32, nb_cand: *mut i32) -> i32;
    fn dsl_set_step(dst: *mut c_void, rows: *const Row, t: i32, stream: *mut c_void) -> i32;
    fn dsp_matvec(fmt: i32, w: *const c_void, x: *const f32, y: *mut f32, rows: i32, k: i32, t: i32, stream: *mut c_void) -> i32;
    fn dsp_step_fast_alone(layer: *const DspLayer, x: *const f32, qr: *const f32, t: i32, step: *const c_void, n_score: i32, nb_cand: i32, scratch: *mut f32, stream: *mut c_void) -> i32;
    fn dsp_select_bytes(max_n: i32) -> u64;
    fn dsp_select_fast_bytes(max_n: i32) -> u64;
    fn dsp_select(jobs: *const DspSelJob, njobs: i32, scratch: *mut c_void, max_n: i32, stream: *mut c_void) -> i32;
    fn dsp_select_fast(jobs: *const DspSelJob, njobs: i32, scratch: *mut c_void, max_n: i32, stream: *mut c_void) -> i32;
    fn dsp_poison(p: *mut c_void, bytes: u64) -> i32;
    fn dsp_layer_bytes() -> i32;
    fn dsc_sync() -> i32;
}

fn new_buf(bytes: usize) -> Result<DevBuf, String> {
    let b = DevBuf::new(bytes.max(16)).map_err(|e| e.to_string())?;
    poison(&b)?;
    Ok(b)
}
/// NaN (as f32) / -1 (as i32) everywhere: a value nobody wrote must show up as a wrong result.
fn poison(b: &DevBuf) -> Result<(), String> {
    check(unsafe { dsp_poison(b.ptr(), b.len() as u64) }).map_err(|e| e.to_string())
}

/// State of one KV source layer on the GPU (addresses; what writes and reads them runs in the order the caller launches it): compressor inputs f32, compressed rows and index keys packed (pack.rs, pack.h).
pub struct KvSource {
    grp_kv: DevBuf,
    grp_gate: DevBuf,
    rows: DevBuf,
    keys: DevBuf,
    max_rows: usize,
}

impl KvSource {
    pub(crate) fn raw(&self) -> DspStore {
        DspStore { grp_kv: self.grp_kv.ptr() as _, grp_gate: self.grp_gate.ptr() as _, rows: self.rows.ptr() as _, keys: self.keys.ptr() as _, max_rows: self.max_rows as i32 }
    }
    pub fn new(max_rows: usize) -> Result<Arc<KvSource>, String> {
        KvSource::with_seats(max_rows, 1)
    }
    /// `max_rows` compressed rows for each of `seats` seats. The put / get functions below reach seat 0.
    pub fn with_seats(max_rows: usize, seats: usize) -> Result<Arc<KvSource>, String> {
        Ok(Arc::new(KvSource {
            grp_kv: new_buf(seats * GRP_SLOTS * ROW * 4)?,
            grp_gate: new_buf(seats * GRP_SLOTS * ROW * 4)?,
            rows: new_buf(seats * max_rows * Fmt::Fp4.row_bytes())?,
            keys: new_buf(seats * max_rows * Fmt::Fp4p.row_bytes())?,
            max_rows,
        }))
    }
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }
    /// The rows of a seat, for the bulk reader.
    pub fn at(&self, seat: usize) -> SourceRows {
        let grp = seat * GRP_SLOTS * ROW * 4;
        SourceRows {
            rows: self.rows.at(seat * self.max_rows * Fmt::Fp4.row_bytes()),
            keys: self.keys.at(seat * self.max_rows * Fmt::Fp4p.row_bytes()),
            grp_kv: self.grp_kv.at(grp),
            grp_gate: self.grp_gate.at(grp),
            max_rows: self.max_rows,
        }
    }
    /// VRAM bytes of the state.
    pub fn bytes(&self) -> usize {
        self.grp_kv.len() + self.grp_gate.len() + self.rows.len() + self.keys.len()
    }
    /// Forget everything (all values NaN).
    pub fn reset(&self) -> Result<(), String> {
        [&self.grp_kv, &self.grp_gate, &self.rows, &self.keys].into_iter().try_for_each(poison)
    }
    /// Give compressed rows / index keys `first ..` from the host (tests: history before a single call).
    pub fn put_rows(&self, first: usize, v: &[f32]) -> Result<(), String> {
        self.rows.upload(first * Fmt::Fp4.row_bytes(), &pack_rounded(Fmt::Fp4, v)?).map_err(|e| e.to_string())
    }
    pub fn put_keys(&self, first: usize, v: &[f32]) -> Result<(), String> {
        self.keys.upload(first * Fmt::Fp4p.row_bytes(), &pack_rounded(Fmt::Fp4p, v)?).map_err(|e| e.to_string())
    }
    /// Give the compressor inputs of position `p` (`gate` empty for ratio 1).
    pub fn put_group(&self, p: usize, kv: &[f32], gate: &[f32]) -> Result<(), String> {
        let off = p % GRP_SLOTS * ROW * 4;
        self.grp_kv.upload(off, kv).map_err(|e| e.to_string())?;
        self.grp_gate.upload(off, gate).map_err(|e| e.to_string())
    }
    /// Compressed rows / index keys `0 .. n`.
    pub fn rows(&self, n: usize) -> Result<Vec<f32>, String> {
        let mut b = vec![0u8; n * Fmt::Fp4.row_bytes()];
        self.rows.download(0, &mut b).map_err(|e| e.to_string())?;
        Ok(unpack(Fmt::Fp4, &b))
    }
    pub fn keys(&self, n: usize) -> Result<Vec<f32>, String> {
        let mut b = vec![0u8; n * Fmt::Fp4p.row_bytes()];
        self.keys.download(0, &mut b).map_err(|e| e.to_string())?;
        Ok(unpack(Fmt::Fp4p, &b))
    }
}

/// The choice of the latest index source for the rows of the current step.
pub struct Selection {
    idx: DevBuf,
    cnt: DevBuf,
    cand: DevBuf,
    /// The fast step's list of the candidate blocks and its length.
    blocks: DevBuf,
    nblocks: DevBuf,
    max_blocks: usize,
}

impl Selection {
    pub(crate) fn raw(&self) -> DspPicks {
        DspPicks { idx: self.idx.ptr() as _, cnt: self.cnt.ptr() as _, cand: self.cand.ptr() as _, max_blocks: self.max_blocks as i32, blocks: self.blocks.ptr() as _, nblocks: self.nblocks.ptr() as _ }
    }
    /// `max_blocks`: candidate blocks of the longest history (compressed rows / 8, rounded up).
    pub fn new(max_blocks: usize) -> Result<Arc<Selection>, String> {
        Ok(Arc::new(Selection {
            idx: new_buf(TMAX * MAX_TOPK * 4)?,
            cnt: new_buf(TMAX * 4)?,
            cand: new_buf(TMAX * max_blocks)?,
            blocks: new_buf(TMAX * MAX_CAND * 4)?,
            nblocks: new_buf(TMAX * 4)?,
            max_blocks,
        }))
    }
    pub fn reset(&self) -> Result<(), String> {
        [&self.idx, &self.cnt, &self.cand, &self.blocks, &self.nblocks].into_iter().try_for_each(poison)
    }
    /// The candidate blocks of row `t`, from the fast step (only when the restriction is in force).
    pub fn blocks(&self, t: usize) -> Result<Vec<i32>, String> {
        let mut n = [0i32];
        self.nblocks.download(t * 4, &mut n).map_err(|e| e.to_string())?;
        if n[0] < 0 || n[0] as usize > MAX_CAND {
            return Err(format!("row {t} of the step has {} candidate blocks (never written?)", n[0]));
        }
        let mut v = vec![0i32; n[0] as usize];
        self.blocks.download(t * MAX_CAND * 4, &mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }
    /// The compressed rows row `t` of the step attends to.
    pub fn rows(&self, t: usize) -> Result<Vec<i32>, String> {
        let mut n = [0i32];
        self.cnt.download(t * 4, &mut n).map_err(|e| e.to_string())?;
        if n[0] < 0 || n[0] as usize > MAX_TOPK {
            return Err(format!("row {t} of the step has {} chosen rows (never written?)", n[0]));
        }
        let mut v = vec![0i32; n[0] as usize];
        self.idx.download(t * MAX_TOPK * 4, &mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }
    /// Keep flags of the first `nb` candidate blocks of row `t` (only meaningful when the restriction is in force).
    pub fn cand(&self, t: usize, nb: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; nb];
        self.cand.download(t * self.max_blocks, &mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }
}

/// What a layer does with the candidate blocks: nothing, make them (layer 20), or stay inside them (later index sources).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandRole {
    None = 0,
    Make = 1,
    Use = 2,
}

/// Role and parameters of one layer.
#[derive(Clone, Debug)]
pub struct CompCfg {
    pub eps: f32,
    pub ratio: usize,
    /// The layer computes compressed rows (kv_source_layers) / chooses rows (indexer.source_layers).
    pub is_source: bool,
    pub is_index: bool,
    pub cand: CandRole,
    /// 512 / 2048 / 8 in the model.
    pub topk: usize,
    pub cand_blocks: usize,
    pub cand_block: usize,
    /// The 32 rope frequencies of the compressor table.
    pub freqs: Vec<f32>,
}

/// Values of the last step that a check can read ([`CompGpu::read`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompVal {
    /// Compressor products (512).
    Ckr,
    Cgr,
    /// Latent after the compressor norm, before the rope (512); only written when the row completes a group.
    Lat,
    /// Index query after rope and FP4 (4096), head weights (32, returned as f32), scores of the rows. Only written when the
    /// row needed the scores.
    Iq,
    Iw,
    Score,
}

/// Work buffers of a compressor / indexer step: ckr, cgr, lat, iq, iw, score, iq_raw, iw_raw, bmax, select scratch.
pub struct CompWork {
    b: Vec<DevBuf>,
    max_rows: usize,
    max_blocks: usize,
}

impl CompWork {
    /// Buffers any layer can use whose store and selection are not larger than this.
    pub fn new(max_rows: usize, max_blocks: usize) -> Result<Arc<CompWork>, String> {
        CompWork::new_for(max_rows, max_blocks, true, true)
    }
    fn new_for(n: usize, max_blocks: usize, source: bool, index: bool) -> Result<Arc<CompWork>, String> {
        let select = unsafe { dsp_select_bytes(n.max(1) as i32) } as usize;
        const T: usize = TMAX;
        let sizes = [T * ROW * 4, T * ROW * 4, T * ROW * 4, T * IX_HEADS * KEY * 4, T * IX_HEADS * 8, T * n * 4, T * IX_HEADS * KEY * 4, T * IX_HEADS * 4, T * max_blocks * 4, select];
        // the first three belong to the compressor, the others to the indexer
        let used = |j: usize| if j < 3 { source } else { index };
        let b = sizes.iter().enumerate().map(|(j, &b)| new_buf(if used(j) { b } else { 0 })).collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(CompWork { b, max_rows: n, max_blocks }))
    }
}

/// What bounds the scoring launches of a layer (see stage.h).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shape {
    pub ratio: i32,
    pub topk: i32,
    pub cand_blocks: i32,
    pub cand_block: i32,
    pub is_index: bool,
    pub makes_cand: bool,
    pub uses_cand: bool,
}

/// Compressor / indexer of one layer with its weights on the GPU.
pub struct CompGpu {
    raw: DspLayer,
    store: Arc<KvSource>,
    sel: Arc<Selection>,
    _weights: Vec<DevBuf>,
    tensors: Vec<(String, DevTensor)>,
    /// The rows of a [`CompGpu::step`] call.
    step_buf: DevBuf,
    work: Arc<CompWork>,
    pub weight_bytes: usize,
}

impl CompGpu {
    pub(crate) fn shape(&self) -> Shape {
        let r = &self.raw;
        Shape {
            ratio: r.ratio,
            topk: r.topk,
            cand_blocks: r.cand_blocks,
            cand_block: r.cand_block,
            is_index: r.is_index != 0,
            makes_cand: r.cand_role == CandRole::Make as i32,
            uses_cand: r.cand_role == CandRole::Use as i32,
        }
    }

    /// `get(name)` returns the tensor `blk.N.<name>` (None when the layer has none). `store`: the state of the layer's KV source
    /// (its own when it is one); `sel`: the choice it writes (index sources) or reads.
    pub fn new(cfg: &CompCfg, store: Arc<KvSource>, sel: Arc<Selection>, get: &mut dyn FnMut(&str) -> Result<Option<Tensor>, String>) -> Result<CompGpu, String> {
        CompGpu::new_in(cfg, store, sel, None, get)
    }

    /// The same with work buffers that several layers share (they run one after the other); None = its own.
    pub fn new_in(cfg: &CompCfg, store: Arc<KvSource>, sel: Arc<Selection>, work: Option<Arc<CompWork>>, get: &mut dyn FnMut(&str) -> Result<Option<Tensor>, String>) -> Result<CompGpu, String> {
        if cfg.freqs.len() != 32 {
            return Err(format!("{} rope frequencies, expected 32", cfg.freqs.len()));
        }
        if unsafe { dsp_layer_bytes() } as usize != std::mem::size_of::<DspLayer>() {
            return Err("DspLayer: comp.h and comp.rs disagree about the struct".into());
        }
        let mut weights: Vec<DevBuf> = Vec::new();
        let mut tensors = Vec::new();
        let mut weight_bytes = 0;
        // (pointer, ggml type) of a tensor of rows x k values
        let mut up = |name: &str, need: bool, rows: usize, k: usize| -> Result<(*const c_void, i32), String> {
            if !need {
                return Ok((std::ptr::null(), 0));
            }
            let t = get(name)?.ok_or_else(|| format!("tensor {name} missing"))?;
            let vb = match t.fmt {
                0 => 4,
                30 => 2,
                f => return Err(format!("{name}: ggml type {f} not supported here (F32 / BF16)")),
            };
            if t.bytes.len() != rows * k * vb {
                return Err(format!("{name}: {} bytes, expected {rows} x {k} values", t.bytes.len()));
            }
            if rows == 1 && t.fmt != 0 {
                return Err(format!("{name}: a norm must be F32"));
            }
            let b = DevBuf::from_slice(&t.bytes).map_err(|e| e.to_string())?;
            let p = b.ptr() as *const c_void;
            weight_bytes += t.bytes.len();
            weights.push(b);
            tensors.push((name.to_string(), DevTensor { ptr: p, fmt: t.fmt }));
            Ok((p, t.fmt as i32))
        };
        let (s, i) = (cfg.is_source, cfg.is_index);
        let comp_kv = up("attn_compressor_kv.weight", s, ROW, 5120)?;
        let comp_gate = up("attn_compressor_gate.weight", s && cfg.ratio > 1, ROW, 5120)?;
        let comp_norm = up("attn_compressor_norm.weight", s, 1, ROW)?;
        let ix_k = up("indexer.attn_k.weight", s && i, KEY, ROW)?;
        let ix_k_norm = up("indexer.k_norm.weight", s && i, 1, KEY)?;
        let ix_q_b = up("indexer.attn_q_b.weight", i, IX_HEADS * KEY, 1280)?;
        let ix_proj = up("indexer.proj.weight", i, IX_HEADS, 5120)?;
        let freqs = DevBuf::from_slice(&cfg.freqs).map_err(|e| e.to_string())?;
        let fp = freqs.ptr() as *const f32;
        weights.push(freqs);
        let n = store.max_rows;
        let work = match work {
            Some(w) => w,
            None => CompWork::new_for(n, sel.max_blocks, s, i)?,
        };
        if work.max_rows < n || work.max_blocks < sel.max_blocks {
            return Err("compressor work buffers too small for this layer".into());
        }
        let wk = &work.b;
        let raw = DspLayer {
            comp_kv: comp_kv.0,
            fmt_comp_kv: comp_kv.1,
            comp_gate: comp_gate.0,
            fmt_comp_gate: comp_gate.1,
            comp_norm: comp_norm.0 as *const f32,
            ix_k: ix_k.0,
            fmt_ix_k: ix_k.1,
            ix_k_norm: ix_k_norm.0 as *const f32,
            ix_q_b: ix_q_b.0,
            fmt_ix_q_b: ix_q_b.1,
            ix_proj: ix_proj.0,
            fmt_ix_proj: ix_proj.1,
            freqs: fp,
            eps: cfg.eps,
            ratio: cfg.ratio as i32,
            is_source: s as i32,
            is_index: i as i32,
            cand_role: cfg.cand as i32,
            topk: cfg.topk as i32,
            cand_blocks: cfg.cand_blocks as i32,
            cand_block: cfg.cand_block as i32,
            store: store.raw(),
            picks: sel.raw(),
            ckr: wk[0].ptr() as _,
            cgr: wk[1].ptr() as _,
            lat: wk[2].ptr() as _,
            iq: wk[3].ptr() as _,
            iw: wk[4].ptr() as _,
            score: wk[5].ptr() as _,
            iq_raw: wk[6].ptr() as _,
            iw_raw: wk[7].ptr() as _,
            bmax: wk[8].ptr() as _,
            sel: wk[9].ptr(),
        };
        Ok(CompGpu { raw, store, sel, _weights: weights, tensors, step_buf: new_buf(TMAX * 16)?, work, weight_bytes })
    }

    /// Where a tensor of this part of the layer lies.
    pub fn tensor(&self, name: &str) -> Option<DevTensor> {
        self.tensors.iter().find(|t| t.0 == name).map(|t| t.1)
    }

    pub(crate) fn raw(&self) -> &DspLayer {
        &self.raw
    }
    pub fn store(&self) -> &Arc<KvSource> {
        &self.store
    }
    pub fn selection(&self) -> &Arc<Selection> {
        &self.sel
    }
    pub fn is_source(&self) -> bool {
        self.raw.is_source != 0
    }
    pub fn is_index(&self) -> bool {
        self.raw.is_index != 0
    }

    /// Whether the row at position `pos` needs the scores (otherwise it takes all rows it may see) / whether its layer makes or
    /// obeys the candidate blocks (row_plan() in comp.cu).
    pub fn needs_scores(&self, pos: usize) -> bool {
        self.is_index() && ((pos + 1) / self.raw.ratio as usize > self.raw.topk as usize || self.cand_in_force(pos))
    }
    pub fn cand_in_force(&self, pos: usize) -> bool {
        let nb = ((pos + 1) / self.raw.ratio as usize).div_ceil(self.raw.cand_block as usize);
        self.raw.cand_role != 0 && nb > self.raw.cand_blocks as usize
    }

    /// A value of row `t` of the last step (`n` values from the start; scores: one per compressed row).
    pub fn read(&self, what: CompVal, t: usize, n: usize) -> Result<Vec<f32>, String> {
        let (i, stride) = match what {
            CompVal::Ckr => (0, ROW),
            CompVal::Cgr => (1, ROW),
            CompVal::Lat => (2, ROW),
            CompVal::Iq => (3, IX_HEADS * KEY),
            CompVal::Iw => (4, IX_HEADS),
            CompVal::Score => (5, self.store.max_rows),
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > stride || !(if i < 3 { self.is_source() } else { self.is_index() }) {
            return Err(format!("{what:?}: {n} values asked, but this layer has {}", if n > stride { stride.to_string() } else { "none".into() }));
        }
        if what == CompVal::Iw {
            let mut v = vec![0.0f64; n];
            self.work.b[i].download(t * stride * 8, &mut v).map_err(|e| e.to_string())?;
            return Ok(v.into_iter().map(|x| x as f32).collect());
        }
        let mut v = vec![0.0f32; n];
        self.work.b[i].download(t * stride * 4, &mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }

    /// The scores of row `t`, position `pos`, of the last step, one per compressed row it may see: -inf outside the candidate blocks. `fast`: it was the
    /// fast step, which keeps only those inside.
    pub fn scores(&self, t: usize, pos: usize, fast: bool) -> Result<Vec<f32>, String> {
        let n = (pos + 1) / self.raw.ratio as usize;
        if !(fast && self.raw.cand_role == CandRole::Use as i32 && self.cand_in_force(pos)) {
            return self.read(CompVal::Score, t, n);
        }
        let b = self.sel.blocks(t)?;
        let v = self.read(CompVal::Score, t, (b.len() * 8).min(self.store.max_rows))?;
        let mut out = vec![f32::NEG_INFINITY; n];
        for (i, s) in v.into_iter().enumerate() {
            match out.get_mut(b[i / 8] as usize * 8 + i % 8) {
                Some(o) => *o = s,
                None if s == f32::NEG_INFINITY => {}
                None => return Err(format!("row {t}: a score for a compressed row that is not there")),
            }
        }
        Ok(out)
    }

    /// Fill the values [`CompGpu::read`] returns with NaN (before a call, so that a value the step did not write shows up).
    pub fn poison_values(&self) -> Result<(), String> {
        self.work.b[..6].iter().try_for_each(poison)
    }

    /// The step alone, on given inputs (`x`: t x 5120, `qr`: t x 1280 values on the device), for rows `p0 .. p0 + t`. In a layer,
    /// part A runs it ([`crate::layer::LayerGpu::attach_comp`]).
    pub fn step(&self, x: &DevBuf, qr: &DevBuf, t: usize, p0: usize) -> Result<(), String> {
        assert!(t <= TMAX, "at most {TMAX} rows");
        self.step_rows(x, qr, &Row::run(p0, t)[..t], false)
    }

    /// The same for any rows. `fast`: with the kernels a graph uses.
    pub fn step_rows(&self, x: &DevBuf, qr: &DevBuf, rows: &[Row], fast: bool) -> Result<(), String> {
        let t = rows.len();
        assert!(x.len() >= t * 5120 * 4 && qr.len() >= t * 1280 * 4, "inputs shorter than t rows");
        let (mut n, mut nb) = (0, 0);
        let e = |e: crate::CudaError| e.to_string();
        check(unsafe { dsp_need(&self.raw, rows.as_ptr(), t as i32, &mut n, &mut nb) }).map_err(e)?;
        check(unsafe { dsl_set_step(self.step_buf.ptr(), rows.as_ptr(), t as i32, std::ptr::null_mut()) }).map_err(e)?;
        if fast {
            let scratch = new_buf(TMAX * (5120 + 160 + 64 + 4 * 1056) * 4)?; // DSP_ALONE
            check(unsafe { dsp_step_fast_alone(&self.raw, x.ptr() as _, qr.ptr() as _, t as i32, self.step_buf.ptr(), n, nb, scratch.ptr() as _, std::ptr::null_mut()) }).map_err(e)?;
            return check(unsafe { dsc_sync() }).map_err(e);
        }
        check(unsafe { dsp_step(&self.raw, x.ptr() as _, qr.ptr() as _, t as i32, self.step_buf.ptr(), n, nb, std::ptr::null_mut()) }).map_err(e)?;
        check(unsafe { dsc_sync() }).map_err(e)
    }
}

/// `y = W x` for `t` rows of `x` with the arithmetic of ds-ref (`fmt` 30 = BF16 or 0 = F32; `k` a multiple of 64).
pub fn matvec(fmt: u32, w: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, String> {
    let t = x.len() / k;
    assert_eq!(w.len(), rows * k * if fmt == 0 { 4 } else { 2 });
    let e = |e: crate::CudaError| e.to_string();
    let (wb, xb, yb) = (DevBuf::from_slice(w).map_err(e)?, DevBuf::from_slice(x).map_err(e)?, DevBuf::new(t * rows * 4).map_err(e)?);
    check(unsafe { dsp_matvec(fmt as i32, wb.ptr(), xb.ptr() as _, yb.ptr() as _, rows as i32, k as i32, t as i32, std::ptr::null_mut()) }).map_err(e)?;
    let mut y = vec![0.0f32; t * rows];
    yb.download(0, &mut y).map_err(e)?;
    Ok(y)
}

/// The k largest of each score list (at most 4 lists), in one call: `(chosen indices in increasing order, keep flags)`. `fast`: the way of the fast step.
pub fn select(lists: &[(&[f32], usize)], fast: bool) -> Result<Vec<(Vec<i32>, Vec<u8>)>, String> {
    let e = |e: crate::CudaError| e.to_string();
    let max_n = lists.iter().map(|l| l.0.len()).max().unwrap_or(0).max(1);
    let scratch = new_buf(unsafe { if fast { dsp_select_fast_bytes(max_n as i32) } else { dsp_select_bytes(max_n as i32) } } as usize)?;
    let mut bufs = Vec::new();
    for (v, k) in lists {
        bufs.push((DevBuf::from_slice(v).map_err(e)?, new_buf(k * 4)?, new_buf(4)?, new_buf(v.len())?));
    }
    let jobs: Vec<DspSelJob> = lists.iter().zip(&bufs).map(|((v, k), b)| DspSelJob { v: b.0.ptr() as _, n: v.len() as i32, k: *k as i32, idx: b.1.ptr() as _, cnt: b.2.ptr() as _, flag: b.3.ptr() as _ }).collect();
    let run = if fast { dsp_select_fast } else { dsp_select };
    check(unsafe { run(jobs.as_ptr(), jobs.len() as i32, scratch.ptr(), max_n as i32, std::ptr::null_mut()) }).map_err(e)?;
    check(unsafe { dsc_sync() }).map_err(e)?;
    let mut out = Vec::new();
    for ((v, k), b) in lists.iter().zip(&bufs) {
        let mut n = [0i32];
        b.2.download(0, &mut n).map_err(e)?;
        if n[0] < 0 || n[0] as usize > *k {
            return Err(format!("select: count {} of at most {k}", n[0]));
        }
        let mut idx = vec![0i32; n[0] as usize];
        b.1.download(0, &mut idx).map_err(e)?;
        let mut flag = vec![0u8; v.len()];
        b.3.download(0, &mut flag).map_err(e)?;
        out.push((idx, flag));
    }
    Ok(out)
}
