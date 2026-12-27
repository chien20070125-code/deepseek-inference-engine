//! Bulk reader, dense half: one trunk block without its routed experts for a slice of prompt rows
//! (kernels/read_attn.cu, read.h). The caller owns the weights (GGUF bytes already on the GPU, e.g. those of the decode path) and
//! the conversation's rows; this module only launches work, in order, on the stream it is given (null = default stream).
//!
//! One slice of block l:  `part_a` -> the routed experts add into [`Val::Moe`] -> `part_b`.
//! Blocks run in order, and the slices of one block in position order.

use crate::layer::Share;
use crate::pack::Fmt;
use crate::{check, CudaError, DevBuf};
use std::ffi::c_void;

const NMAT: usize = 17;
const NVEC: usize = 15;
/// Compressed rows a position attends to at most (stride of the choice lists).
pub const TOPK: usize = 512;
/// Window rows kept per block (position p in row p % 256), as the ring of a stage.
pub const RING: usize = 256;
/// Bytes of one Engram table row; a position has 24 of them.
pub const ENGRAM_ROW: usize = 144;
/// Stages of [`ReadWs::times`].
pub const STAGES: [&str; 12] = ["engram", "hc+norm", "q/kv", "compressor", "index", "attention", "output", "hc+router", "shared", "part b", "scores", "choice"];

/// GGUF names (after `blk.N.`) in the order of the enums in read.h, and whether every block has the tensor.
const MATS: [(&str, bool); NMAT] = [
    ("attn_q_a.weight", true),
    ("attn_kv.weight", true),
    ("attn_q_b.weight", true),
    ("attn_output_a.weight", true),
    ("attn_output_b.weight", true),
    ("hc_attn_fn.weight", true),
    ("hc_ffn_fn.weight", true),
    ("ffn_gate_inp.weight", true),
    ("ffn_gate_shexp.weight", true),
    ("ffn_up_shexp.weight", true),
    ("ffn_down_shexp.weight", true),
    ("attn_compressor_kv.weight", false),
    ("attn_compressor_gate.weight", false),
    ("indexer.attn_k.weight", false),
    ("indexer.attn_q_b.weight", false),
    ("indexer.proj.weight", false),
    ("engram_kv.weight", false),
];
const VECS: [(&str, bool); NVEC - 1] = [
    ("attn_norm.weight", true),
    ("attn_q_a_norm.weight", true),
    ("attn_kv_a_norm.weight", true),
    ("attn_sinks.weight", true),
    ("hc_attn_scale.weight", true),
    ("hc_attn_base.weight", true),
    ("hc_ffn_scale.weight", true),
    ("hc_ffn_base.weight", true),
    ("ffn_norm.weight", true),
    ("exp_probs_b.bias", true),
    ("attn_compressor_norm.weight", false),
    ("indexer.k_norm.weight", false),
    ("engram_gate.weight", false),
    ("exp_probs_b_vl.bias", false),
];

#[repr(C)]
#[derive(Clone, Copy)]
struct Mat {
    p: *const c_void,
    fmt: i64,
}
#[repr(C)]
struct RawLayer {
    mat: [Mat; NMAT],
    vec: [*const f32; NVEC],
    eps: f32,
    hc_eps: f32,
    route_scale: f32,
    swiglu_limit: f32,
    hc_iters: i32,
    ratio: i32,
    is_source: i32,
    is_index: i32,
    cand_role: i32,
    topk: i32,
    cand_blocks: i32,
    cand_block: i32,
    nh: i32,
    fs: i32,
}
#[repr(C)]
struct RawState {
    ring: *mut c_void,
    rows: *mut c_void,
    keys: *mut c_void,
    grp_kv: *mut c_void,
    grp_gate: *mut c_void,
    max_rows: i64,
}
#[repr(C)]
struct RawChoice {
    idx: *mut c_void,
    cnt: *mut c_void,
    cand: *mut c_void,
    cand_words: i64,
}
#[repr(C)]
struct RawSlice {
    h: *mut c_void,
    pre: *mut c_void,
    engram: *const c_void,
    picture: *const u8,
    s: i32,
    p0: i32,
    at: i64,
}

extern "C" {
    fn dsra_struct_bytes(which: i32) -> i32;
    fn dsra_ws_create(max_s: i32, max_b: i64, max_rows: i64, keep: i32, mem: *mut c_void, mem_bytes: u64, out: *mut *mut c_void) -> i32;
    fn dsra_ws_need(max_s: i32, max_b: i64, max_rows: i64) -> u64;
    fn dsra_ws_destroy(ws: *mut c_void) -> i32;
    fn dsra_ws_buf(ws: *mut c_void, id: i32, ptr: *mut *mut c_void, bytes: *mut u64) -> i32;
    fn dsra_ws_bytes(ws: *mut c_void) -> u64;
    fn dsra_ws_profile(ws: *mut c_void, on: i32) -> i32;
    fn dsra_ws_moments(ws: *mut c_void, g: *const *mut f32) -> i32;
    fn dsra_ws_times(ws: *mut c_void, ms: *mut f64) -> i32;
    fn dsra_part_a(l: *const RawLayer, st: *const RawState, ch: *const RawChoice, sl: *const RawSlice, which: i32, ws: *mut c_void, stream: *mut c_void) -> i32;
    fn dsra_rows_only(l: *const RawLayer, st: *const RawState, sl: *const RawSlice, ws: *mut c_void, stream: *mut c_void) -> i32;
    fn dsra_part_b(l: *const RawLayer, sl: *const RawSlice, ws: *mut c_void, stream: *mut c_void) -> i32;
    fn dsra_choose(l: *const RawLayer, st: *const RawState, ch: *const RawChoice, sl: *const RawSlice, ws: *mut c_void, stream: *mut c_void) -> i32;
    fn dsra_guess(next: *const RawLayer, sl: *const RawSlice, more: i32, ws: *mut c_void, stream: *mut c_void, count: *mut *const u32) -> i32;
    fn dsra_sum_out(y: *mut f32, host: *mut u16, scale: *mut f32, rows: i32, stream: *mut c_void) -> i32;
    fn dsra_sum_in(host: *const u16, scale: *const f32, y: *mut f32, rows: i32, stream: *mut c_void) -> i32;
    fn dsra_gemm(w: *const f32, rows: i32, k: i32, x: *const f32, ldx: i64, t: i32, c: *mut f32, ldc: i64, stream: *mut c_void) -> i32;
    fn dsra_embed(e: *const f32, which: *const u32, h: *mut f32, pre: *mut f32, rows: i64, stream: *mut c_void) -> i32;
    fn dsra_tap(h: *const f32, out: *mut f32, rows: i64, stream: *mut c_void) -> i32;
    fn dsra_mix(h: *const f32, pre: *const f32, out: *mut f32, rows: i64, stream: *mut c_void) -> i32;
    fn dsc_d2h(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
    fn dsc_h2d(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
    fn dsc_sync() -> i32;
    fn dsra_kcopy(to: *mut c_void, from: *const c_void, bytes: u64, stream: *mut c_void) -> i32;
    fn dsra_rows_out(h: *const f32, to: *mut u16, scale: *mut f32, rows: i64, stream: *mut c_void) -> i32;
    fn dsra_rows_in(from: *const u16, scale: *const f32, h: *mut f32, rows: i64, stream: *mut c_void) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    /// The CUDA runtime's own (it is linked in statically with the kernels).
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: i32, stream: *mut c_void) -> i32;
}

/// Candidate blocks: layer 20 makes them, the later index sources obey them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cand {
    None = 0,
    Make = 1,
    Use = 2,
}

/// Parameters of one block.
#[derive(Clone, Debug)]
pub struct ReadCfg {
    pub eps: f32,
    pub hc_eps: f32,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub hc_iters: i32,
    /// Compression ratio (0 = window only).
    pub ratio: usize,
    /// KV source (2, 8, 14, 20) / index source (those and 24, 28, 32, 36).
    pub is_source: bool,
    pub is_index: bool,
    pub cand: Cand,
    pub topk: usize,
    pub cand_blocks: usize,
    pub cand_block: usize,
    /// Only [`ReadWs::rows_only`] without window rows will run on this block, a KV source without an Engram: it needs just the tensors
    /// of the compressor's path.
    pub rows_only: bool,
    /// What of the block this card computes; the tensors are the parts for it.
    pub share: Share,
}

/// A tensor on the GPU: address of its GGUF bytes and its ggml type id.
#[derive(Clone, Copy, Debug)]
pub struct DevTensor {
    pub ptr: *const c_void,
    pub fmt: u32,
}

/// One trunk block for the reader.
pub struct ReadLayer {
    raw: RawLayer,
    pub cfg: ReadCfg,
}

impl ReadLayer {
    /// `get(name)` returns the tensor `blk.N.<name>` on the GPU (None when the block has none); `freqs`: the 32 rope frequencies of
    /// the block (window table for ratio 0, compressor table otherwise).
    ///
    /// # Safety
    /// The device memory behind the returned tensors and `freqs` must stay valid while the layer is used.
    pub unsafe fn new(cfg: &ReadCfg, freqs: *const f32, get: &mut dyn FnMut(&str) -> Result<Option<DevTensor>, String>) -> Result<ReadLayer, String> {
        let sizes = [std::mem::size_of::<RawLayer>(), std::mem::size_of::<RawState>(), std::mem::size_of::<RawChoice>(), std::mem::size_of::<RawSlice>()];
        for (i, &n) in sizes.iter().enumerate() {
            if dsra_struct_bytes(i as i32) as usize != n {
                return Err(format!("read.h and read.rs disagree about struct {i}"));
            }
        }
        let mut mat = [Mat { p: std::ptr::null(), fmt: 0 }; NMAT];
        let mut vec = [std::ptr::null(); NVEC];
        const ROWS_ONLY: [&str; 6] = ["attn_norm.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_compressor_norm.weight", "indexer.attn_k.weight", "indexer.k_norm.weight"];
        let need = |name: &str, every: bool| every && (!cfg.rows_only || ROWS_ONLY.contains(&name));
        let mut get = |name: &str| if cfg.rows_only && !ROWS_ONLY.contains(&name) { Ok(None) } else { get(name) };
        for (m, (name, every)) in mat.iter_mut().zip(MATS) {
            let need = need(name, every);
            match get(name)? {
                Some(t) => *m = Mat { p: t.ptr, fmt: t.fmt as i64 },
                None if need => return Err(format!("tensor {name} missing")),
                None => {}
            }
        }
        for (v, (name, every)) in vec.iter_mut().zip(VECS) {
            let need = need(name, every);
            match get(name)? {
                Some(t) if t.fmt == 0 => *v = t.ptr as *const f32,
                Some(t) => return Err(format!("{name}: expected F32, found ggml type {}", t.fmt)),
                None if need => return Err(format!("tensor {name} missing")),
                None => {}
            }
        }
        vec[NVEC - 1] = freqs;
        let has = |i: usize| !mat[i].p.is_null();
        let hasv = |i: usize| !vec[i].is_null();
        if cfg.is_source && !(has(11) && has(13) && hasv(10) && hasv(11) && (cfg.ratio < 2 || has(12))) {
            return Err("KV source without its compressor / index key tensors".into());
        }
        if cfg.is_index && !cfg.rows_only && !(has(14) && has(15)) {
            return Err("index source without its query tensors".into());
        }
        if (cfg.is_source || cfg.is_index) && cfg.ratio == 0 || has(16) != hasv(12) {
            return Err("inconsistent block (ratio 0 source, or half an Engram)".into());
        }
        Ok(ReadLayer { raw: Self::raw(cfg, mat, vec), cfg: cfg.clone() })
    }

    /// A block without its tensors: for [`ReadWs::choose`], which needs none.
    pub fn bare(cfg: &ReadCfg) -> ReadLayer {
        ReadLayer { raw: Self::raw(cfg, [Mat { p: std::ptr::null(), fmt: 0 }; NMAT], [std::ptr::null(); NVEC]), cfg: cfg.clone() }
    }

    fn raw(cfg: &ReadCfg, mat: [Mat; NMAT], vec: [*const f32; NVEC]) -> RawLayer {
        RawLayer {
            mat,
            vec,
            eps: cfg.eps,
            hc_eps: cfg.hc_eps,
            route_scale: cfg.route_scale,
            swiglu_limit: cfg.swiglu_limit,
            hc_iters: cfg.hc_iters,
            ratio: cfg.ratio as i32,
            is_source: cfg.is_source as i32,
            is_index: cfg.is_index as i32,
            cand_role: cfg.cand as i32,
            topk: cfg.topk as i32,
            cand_blocks: cfg.cand_blocks as i32,
            cand_block: cfg.cand_block as i32,
            nh: cfg.share.heads.len() as i32,
            fs: cfg.share.shared.len() as i32,
        }
    }

    pub fn has_engram(&self) -> bool {
        !self.raw.mat[NMAT - 1].p.is_null()
    }
}

/// State of one KV source (blocks 2, 8, 14, 20) of one conversation on the GPU, in the row format of pack.rs: addresses of
/// `max_rows` compressed rows ([`Fmt::Fp4`]) and index keys ([`Fmt::Fp4p`]), and of the compressor products of the last
/// [`GRP_SLOTS`](crate::comp::GRP_SLOTS) positions (512 f32 each, position p in slot p % GRP_SLOTS).
#[derive(Clone, Copy)]
pub struct SourceRows {
    pub rows: *mut c_void,
    pub keys: *mut c_void,
    pub grp_kv: *mut c_void,
    pub grp_gate: *mut c_void,
    pub max_rows: usize,
}

impl SourceRows {
    /// The rows from number `r` on, as those of a text of its own that begins there. (The compressor's inputs are only needed from one slice of a text to the next.)
    pub fn from_row(&self, r: usize) -> SourceRows {
        let p = |b: *mut c_void, row: usize| (b as *mut u8).wrapping_add(r * row) as *mut c_void;
        SourceRows { rows: p(self.rows, Fmt::Fp4.row_bytes()), keys: p(self.keys, Fmt::Fp4p.row_bytes()), max_rows: self.max_rows - r, ..*self }
    }
}

/// A window ring of its own for one block (checks): [`RING`] rows [`Fmt::Fp8`].
pub fn new_ring() -> Result<DevBuf, CudaError> {
    DevBuf::new(RING * Fmt::Fp8.row_bytes())
}

/// Compressed rows chosen by the latest index source for the rows of a slice.
#[derive(Clone, Copy)]
pub struct Choice {
    pub idx: *mut c_void,
    pub cnt: *mut c_void,
    pub cand: *mut c_void,
    /// 32-bit words of candidate block bits per position (0: conversations too short for candidate blocks).
    pub cand_words: usize,
}

impl Choice {
    /// Bytes for `rows` positions; `max_blocks`: candidate blocks the longest conversation has (compressed rows / 8), 0 when it
    /// stays at 2,048 or below.
    pub fn need(rows: usize, max_blocks: usize) -> usize {
        rows * (TOPK * 4 + 4 + max_blocks.div_ceil(32) * 4)
    }
    /// A choice in the [`Choice::need`] bytes at `mem`.
    ///
    /// # Safety
    /// `mem` is device memory of that size, valid while the choice is used.
    pub unsafe fn at(mem: *mut c_void, rows: usize, max_blocks: usize) -> Choice {
        let p = |off: usize| (mem as *mut u8).add(off) as *mut c_void;
        Choice { idx: p(0), cnt: p(rows * TOPK * 4), cand: p(rows * (TOPK * 4 + 4)), cand_words: max_blocks.div_ceil(32) }
    }
    /// The choice from its row `r` on.
    pub fn from_row(&self, r: usize) -> Choice {
        let p = |b: *mut c_void, row: usize| (b as *mut u8).wrapping_add(r * row) as *mut c_void;
        Choice { idx: p(self.idx, TOPK * 4), cnt: p(self.cnt, 4), cand: p(self.cand, self.cand_words * 4), cand_words: self.cand_words }
    }
}

/// The rows of one call: `s` rows from position `p0` on. All addresses are the slice's first row on the device.
#[derive(Clone, Copy)]
pub struct Slice {
    /// Streams, 4 x 5120 f32 per row, updated in place.
    pub h: *mut c_void,
    /// Lagged pre vectors, 4 f32 per row ([1, 0, 0, 0] before block 0), updated by `part_b`.
    pub pre: *mut c_void,
    /// Engram blocks: 24 x [`ENGRAM_ROW`] bytes per row; else null.
    pub engram: *const c_void,
    /// One byte per row: 1 = a row of a picture. Null: none is.
    pub picture: *const u8,
    pub s: usize,
    pub p0: usize,
    /// The slice's first row in the workspace's seam buffers.
    pub at: usize,
}

impl Slice {
    fn raw(&self) -> Result<RawSlice, String> {
        if self.p0 + self.s > i32::MAX as usize {
            return Err("slice: position".into());
        }
        Ok(RawSlice { h: self.h, pre: self.pre, engram: self.engram, picture: self.picture, s: self.s as i32, p0: self.p0 as i32, at: self.at as i64 })
    }
}

/// Values in the workspace, `s` rows each (read.h). The first four are the seam to the routed experts (`max_b` rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Val {
    /// FFN input, s x 5120 f32.
    XFfn = 0,
    /// Picked experts, s x 6 u16.
    Picks,
    /// Their weights, s x 6 f32.
    Rw,
    /// s x 5120 f32: the shared expert's output after `part_a`; the routed experts are added to it before `part_b`.
    Moe,
    AMix,
    XAttn,
    Qr,
    Q,
    KvNew,
    Ckr,
    Cgr,
    Lat,
    Iq8,
    IqScale,
    Iw,
    Score,
    O,
    AttnOut,
    FMix,
    RScore,
    EngIn,
    EngGates,
    Oa,
    ShGu,
    /// The [`BEHIND`] experts that come behind a row's six, best first, u16. (Like the first four a value for all rows of the block.)
    Behind,
    /// The router's scores of the six and of those, f32.
    Scores,
}

/// Experts behind a row's picks that are named in [`Val::Behind`] (DSRA_BEHIND of kernels/read.h).
pub const BEHIND: usize = 10;

/// Work buffers for slices of up to `max_s` rows in conversations with up to `max_rows` compressed rows. The seam to the experts holds
/// `max_b` rows: `part_a` of several slices, the experts over all of their rows, then `part_b` of the slices.
pub struct ReadWs {
    p: *mut c_void,
}

impl Drop for ReadWs {
    fn drop(&mut self) {
        unsafe { dsra_ws_destroy(self.p) };
    }
}

impl ReadWs {
    /// `keep`: every step value gets its own memory (for the checks; needs about 1.7 times as much).
    pub fn new(max_s: usize, max_b: usize, max_rows: usize, keep: bool) -> Result<ReadWs, String> {
        let mut p = std::ptr::null_mut();
        check(unsafe { dsra_ws_create(max_s as i32, max_b as i64, max_rows as i64, keep as i32, std::ptr::null_mut(), 0, &mut p) }).map_err(|e| e.to_string())?;
        Ok(ReadWs { p })
    }
    /// Bytes of device memory [`ReadWs::at`] needs.
    pub fn need(max_s: usize, max_b: usize, max_rows: usize) -> usize {
        unsafe { dsra_ws_need(max_s as i32, max_b as i64, max_rows as i64) as usize }
    }
    /// A workspace in given device memory.
    ///
    /// # Safety
    /// `mem` .. `mem + bytes` is device memory nothing else uses while the workspace lives.
    pub unsafe fn at(mem: *mut c_void, bytes: usize, max_s: usize, max_b: usize, max_rows: usize) -> Result<ReadWs, String> {
        let mut p = std::ptr::null_mut();
        check(dsra_ws_create(max_s as i32, max_b as i64, max_rows as i64, 0, mem, bytes as u64, &mut p)).map_err(|e| e.to_string())?;
        Ok(ReadWs { p })
    }
    /// Bytes of VRAM the workspace holds.
    pub fn bytes(&self) -> usize {
        unsafe { dsra_ws_bytes(self.p) as usize }
    }
    /// Device address and size in bytes of a value.
    pub fn val(&self, v: Val) -> (*mut c_void, usize) {
        let (mut p, mut n) = (std::ptr::null_mut(), 0u64);
        unsafe { dsra_ws_buf(self.p, v as i32, &mut p, &mut n) }; // the id is always valid
        (p, n as usize)
    }
    /// The first `out.len()` elements of a value.
    pub fn download<T: Copy>(&self, v: Val, out: &mut [T]) -> Result<(), String> {
        let (p, n) = self.val(v);
        let bytes = std::mem::size_of_val(out);
        if bytes > n {
            return Err(format!("download of {v:?}: {bytes} bytes, it has {n}"));
        }
        check(unsafe { dsc_d2h(out.as_mut_ptr() as *mut c_void, p, bytes as u64) }).map_err(|e| e.to_string())
    }
    /// Overwrite the first `data.len()` elements of a value (for the checks: the routed experts write [`Val::Moe`] on the GPU).
    pub fn upload<T: Copy>(&self, v: Val, data: &[T]) -> Result<(), String> {
        let (p, n) = self.val(v);
        let bytes = std::mem::size_of_val(data);
        if bytes > n {
            return Err(format!("upload of {v:?}: {bytes} bytes, it has {n}"));
        }
        check(unsafe { dsc_h2d(p, data.as_ptr() as *const c_void, bytes as u64) }).map_err(|e| e.to_string())
    }
    /// Wait after every stage and add up its time (slower; for measurements).
    pub fn profile(&self, on: bool) {
        unsafe { dsra_ws_profile(self.p, on as i32) };
    }
    /// Second moments of the inputs of the large dense products: see dsra_ws_moments in kernels/read.h.
    ///
    /// # Safety
    /// The addresses are device memory of the sizes given there, until this is called with None.
    pub unsafe fn moments(&self, g: Option<[*mut f32; 5]>) {
        dsra_ws_moments(self.p, g.as_ref().map_or(std::ptr::null(), |g| g.as_ptr()));
    }
    /// Milliseconds per stage ([`STAGES`]) since the last call.
    pub fn times(&self) -> [f64; STAGES.len()] {
        let mut ms = [0.0; STAGES.len()];
        unsafe { dsra_ws_times(self.p, ms.as_mut_ptr()) };
        ms
    }

    fn state(ring: *mut c_void, src: Option<&SourceRows>) -> RawState {
        let nul = std::ptr::null_mut();
        let s = src.copied().unwrap_or(SourceRows { rows: nul, keys: nul, grp_kv: nul, grp_gate: nul, max_rows: 0 });
        RawState { ring, rows: s.rows, keys: s.keys, grp_kv: s.grp_kv, grp_gate: s.grp_gate, max_rows: s.max_rows as i64 }
    }

    /// Everything up to and including the router and the shared expert; the streams then hold the block's attention half. `ring`:
    /// the block's window ring ([`RING`] rows); `src`: its KV source; `ch`: the choice, written by index sources, read by the blocks
    /// after them.
    ///
    /// # Safety
    /// `stream` is null or a valid CUDA stream; every address is device memory of the size its type says, and outlives the launched
    /// work.
    pub unsafe fn part_a(&self, l: &ReadLayer, ring: *mut c_void, src: Option<&SourceRows>, ch: Option<&Choice>, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        self.steps(3, l, ring, src, ch, sl, stream)
    }

    /// The first half of [`ReadWs::part_a`], up to [`Val::AttnOut`]. When two cards share the block, each then adds the other one's part
    /// ([`ReadWs::add_host`]) and goes on with [`ReadWs::ffn`]; [`Val::Moe`] too is a sum of two parts before `part_b`.
    ///
    /// # Safety
    /// As [`ReadWs::part_a`].
    pub unsafe fn attention(&self, l: &ReadLayer, ring: *mut c_void, src: Option<&SourceRows>, ch: Option<&Choice>, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        self.steps(1, l, ring, src, ch, sl, stream)
    }

    /// The second half of [`ReadWs::part_a`], with the same arguments.
    ///
    /// # Safety
    /// As [`ReadWs::part_a`].
    pub unsafe fn ffn(&self, l: &ReadLayer, ring: *mut c_void, src: Option<&SourceRows>, ch: Option<&Choice>, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        self.steps(2, l, ring, src, ch, sl, stream)
    }

    /// One card's part of a sum that two cards made, `rows` x 5120 f32 at `y`, for the other one: into page-locked host memory as fp16, with a
    /// scale per row. `y` is rounded in the same way.
    ///
    /// # Safety
    /// All ranges live until the work is done.
    pub unsafe fn sum_out(&self, y: *mut c_void, host: *mut u16, scale: *mut f32, rows: usize, stream: *mut c_void) -> Result<(), String> {
        check(dsra_sum_out(y as _, host, scale, rows as i32, stream)).map_err(|e| e.to_string())
    }

    /// Adds the other card's part.
    ///
    /// # Safety
    /// As for `sum_out`.
    pub unsafe fn sum_in(&self, host: *const u16, scale: *const f32, y: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
        check(dsra_sum_in(host, scale, y as _, rows as i32, stream)).map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn steps(&self, which: i32, l: &ReadLayer, ring: *mut c_void, src: Option<&SourceRows>, ch: Option<&Choice>, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        if l.cfg.rows_only || (l.cfg.ratio > 0 && (src.is_none() || ch.is_none())) {
            return Err("a block with ratio > 0 needs its KV source and a choice, and all of its tensors".into());
        }
        check(dsra_part_a(&l.raw, &Self::state(ring, src), &Self::chosen(ch), &sl.raw()?, which, self.p, stream)).map_err(|e| e.to_string())
    }

    fn chosen(ch: Option<&Choice>) -> RawChoice {
        let nul = std::ptr::null_mut();
        ch.map_or(RawChoice { idx: nul, cnt: nul, cand: nul, cand_words: 0 }, |c| RawChoice {
            idx: c.idx,
            cnt: c.cnt,
            cand: if c.cand_words > 0 { c.cand } else { nul },
            cand_words: c.cand_words as i64,
        })
    }

    /// The scores and the choice of an index source alone, for queries that lie in [`Val::Iq8`], [`Val::IqScale`] and [`Val::Iw`] (tests, timing).
    /// Of the slice only `s`, `p0` and `at` count.
    ///
    /// # Safety
    /// As [`ReadWs::part_a`].
    pub unsafe fn choose(&self, l: &ReadLayer, src: &SourceRows, ch: &Choice, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        check(dsra_choose(&l.raw, &Self::state(std::ptr::null_mut(), Some(src)), &Self::chosen(Some(ch)), &sl.raw()?, self.p, stream)).map_err(|e| e.to_string())
    }

    /// Only the rows other positions read: window rows (unless `ring` is null) and, in a KV source, compressed rows and keys. For rows
    /// whose output nobody needs. The streams are left alone (an Engram block still applies its Engram).
    ///
    /// # Safety
    /// As [`ReadWs::part_a`].
    pub unsafe fn rows_only(&self, l: &ReadLayer, ring: *mut c_void, src: Option<&SourceRows>, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        check(dsra_rows_only(&l.raw, &Self::state(ring, src), &sl.raw()?, self.p, stream)).map_err(|e| e.to_string())
    }

    /// Hyper-connection step of the FFN half with [`Val::Moe`]; streams and pre vectors are then the input of the next block.
    ///
    /// # Safety
    /// As [`ReadWs::part_a`], on the same slice, after it.
    pub unsafe fn part_b(&self, l: &ReadLayer, sl: &Slice, stream: *mut c_void) -> Result<(), String> {
        check(dsra_part_b(&l.raw, &sl.raw()?, self.p, stream)).map_err(|e| e.to_string())
    }

    /// Between `part_a` and `part_b`: how many rows of the slice would pick each expert of the block `next`, by its router over this
    /// block's FFN input. With `more` they are added to the rows counted before. Returns the counts, 384 values in device memory.
    ///
    /// # Safety
    /// As for `part_a`.
    pub unsafe fn guess(&self, next: &ReadLayer, sl: &Slice, more: bool, stream: *mut c_void) -> Result<*const u32, String> {
        let mut count = std::ptr::null();
        check(dsra_guess(&next.raw, &sl.raw()?, more as i32, self.p, stream, &mut count)).map_err(|e| e.to_string())?;
        Ok(count)
    }
}

/// Before the first block: row `which[t]` of the embedding rows `e` (5120 f32 each) into the four streams of row t of `h`, for `rows`
/// rows, with the pre vectors 1, 0, 0, 0.
///
/// # Safety
/// Device addresses of enough rows that outlive the launched work; `stream` is null or a valid stream.
pub unsafe fn embed(e: *const c_void, which: *const u32, h: *mut c_void, pre: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_embed(e as _, which, h as _, pre as _, rows as i64, stream)).map_err(|e| e.to_string())
}

/// What the drafter reads of the streams entering a block: their mean, `rows` x 5120 f32.
///
/// # Safety
/// As [`embed`].
pub unsafe fn tap(h: *const c_void, out: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_tap(h as _, out as _, rows as i64, stream)).map_err(|e| e.to_string())
}

/// The rows that leave the trunk: the streams behind the last block, `rows` x 4 x 5120, mixed with its pre vectors, `rows` x 5120 f32.
///
/// # Safety
/// As [`embed`].
pub unsafe fn mix(h: *const c_void, pre: *const c_void, out: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_mix(h as _, pre as _, out as _, rows as i64, stream)).map_err(|e| e.to_string())
}

/// Copy `data` to device memory.
///
/// # Safety
/// `dst` has room for it.
pub unsafe fn put<T: Copy>(dst: *mut c_void, data: &[T]) -> Result<(), String> {
    check(dsc_h2d(dst, data.as_ptr() as *const c_void, std::mem::size_of_val(data) as u64)).map_err(|e| e.to_string())
}

/// Fill `out` from device memory, after the work launched on the default stream.
///
/// # Safety
/// `src` holds that much.
pub unsafe fn get<T: Copy>(src: *const c_void, out: &mut [T]) -> Result<(), String> {
    check(dsc_d2h(out.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(out) as u64)).map_err(|e| e.to_string())
}

/// Queue a copy of `bytes` (whole words) from device to page-locked host memory on `stream`. A kernel does it: the copy engine's queue is full
/// of experts for the next layer.
///
/// # Safety
/// Both ranges live until the copy is done.
pub unsafe fn fetch(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_kcopy(dst, src, bytes as u64, stream)).map_err(|e| format!("copy of {bytes} bytes to the host: {e}"))
}

/// Queue `rows` rows of streams (4 x 5120 f32 each) from device memory to page-locked host memory: fp16, and the scale of each row.
///
/// # Safety
/// All ranges live until the work is done.
pub unsafe fn rows_out(h: *const c_void, to: *mut u16, scale: *mut f32, rows: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_rows_out(h as _, to, scale, rows as i64, stream)).map_err(|e| e.to_string())
}

/// The way back from page-locked host memory.
///
/// # Safety
/// As for [`rows_out`].
pub unsafe fn rows_in(from: *const u16, scale: *const f32, h: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
    check(dsra_rows_in(from, scale, h as _, rows as i64, stream)).map_err(|e| e.to_string())
}

/// Wait for the work on `stream`, and only for that.
///
/// # Safety
/// A valid stream, or null.
pub unsafe fn wait(stream: *mut c_void) -> Result<(), String> {
    match cudaStreamSynchronize(stream) {
        0 => Ok(()),
        e => Err(format!("waiting for a stream: CUDA error {e}")),
    }
}

/// Copy inside device memory, in order with the work launched on `stream`.
///
/// # Safety
/// Both ranges are device memory that lives until the copy is done.
pub unsafe fn copy(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
    const DEVICE_TO_DEVICE: i32 = 3;
    match cudaMemcpyAsync(dst, src, bytes, DEVICE_TO_DEVICE, stream) {
        0 => Ok(()),
        e => Err(format!("copy of {bytes} bytes inside VRAM: CUDA error {e}")),
    }
}

/// Wait for all launched work.
pub fn sync() -> Result<(), CudaError> {
    check(unsafe { dsc_sync() })
}

/// `c[t * ldc + r] = sum_k x[t * ldx + k] w[r * k_len + k]` in fp32, with the reader's own product kernel.
///
/// # Safety
/// Device pointers with room for the given shapes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm(w: *const f32, rows: usize, k: usize, x: *const f32, ldx: usize, t: usize, c: *mut f32, ldc: usize) -> Result<(), CudaError> {
    check(dsra_gemm(w, rows as i32, k as i32, x, ldx as i64, t as i32, c, ldc as i64, std::ptr::null_mut()))
}
