//! One real trunk block on the GPU (kernels/layer.cu, layer.h). The weights are the GGUF bytes, given by
//! the caller (this crate does not read GGUF files); the routed experts are uploaded on demand, one expert at a time.

use crate::{check, CudaError, DevBuf};
use std::collections::HashMap;
use crate::pack::{pack_rounded, unpack, Fmt};
use crate::read::DevTensor;
use std::ffi::c_void;
use std::ops::Range;

pub const TMAX: usize = 8;

/// One row of a window (struct DslRow in kernels/step.h): position `pos` in seat `seat`; `first` = the window row where the run of
/// this seat starts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub pos: i32,
    pub seat: i32,
    pub first: i32,
    pad: i32,
}

impl Row {
    /// The rows of consecutive positions `p0 ..` of seat 0.
    pub fn run(p0: usize, t: usize) -> [Row; TMAX] {
        Row::seats(&[(0, p0, t)]).expect("at most TMAX rows")
    }
    /// Runs of (seat, first position, rows), one after the other.
    pub fn seats(runs: &[(usize, usize, usize)]) -> Result<[Row; TMAX], String> {
        let mut v = [Row::default(); TMAX];
        let mut n = 0;
        for &(seat, p0, t) in runs {
            if n + t > TMAX {
                return Err(format!("{} rows in a window, at most {TMAX}", n + t));
            }
            for k in 0..t {
                v[n + k] = Row { pos: (p0 + k) as i32, seat: seat as i32, first: n as i32, pad: 0 };
            }
            n += t;
        }
        Ok(v)
    }
}

/// Memory of a layer that is not one seat with a KV row per position.
#[derive(Clone, Copy)]
pub struct WsOpts<'a> {
    /// KV rows per seat: 0 = `LayerCfg::max_pos` (row = position), else a power of two used as a ring (>= 128 + TMAX).
    pub ring: usize,
    pub seats: usize,
    /// Use the work buffers of this layer instead of own ones (the layers of a stage run one after the other).
    pub share: Option<&'a LayerGpu>,
}

// Hand-over between two layers, expert tables into an external cache, and the head (used by crate ds-engine).
#[path = "whole.rs"]
pub mod whole;

#[repr(C)]
#[derive(Clone, Copy)]
struct DslWeights {
    attn_norm: *const f32,
    q_a: *const c_void,
    fmt_q_a: i32,
    q_a_norm: *const f32,
    q_b: *const c_void,
    fmt_q_b: i32,
    kv: *const c_void,
    fmt_kv: i32,
    kv_norm: *const f32,
    sinks: *const f32,
    out_a: *const c_void,
    fmt_out_a: i32,
    out_b: *const c_void,
    fmt_out_b: i32,
    hc_attn_fn: *const c_void,
    fmt_hc_attn_fn: i32,
    hc_attn_scale: *const f32,
    hc_attn_base: *const f32,
    hc_ffn_fn: *const c_void,
    fmt_hc_ffn_fn: i32,
    hc_ffn_scale: *const f32,
    hc_ffn_base: *const f32,
    ffn_norm: *const f32,
    gate_inp: *const c_void,
    fmt_gate_inp: i32,
    probs_b: *const f32,
    sh_gate: *const c_void,
    sh_up: *const c_void,
    fmt_sh_gu: i32,
    sh_down: *const c_void,
    fmt_sh_down: i32,
    fmt_exp_gu: i32,
    fmt_exp_down: i32,
    engram_kv: *const c_void,
    fmt_engram_kv: i32,
    engram_gate: *const f32,
    fmt_engram_rows: i32,
    freqs: *const f32,
    eps: f32,
    hc_eps: f32,
    route_scale: f32,
    swiglu_limit: f32,
    hc_iters: i32,
    nh: i32,
    fs: i32,
    fe: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DslExperts {
    gate: [[*const c_void; 6]; TMAX],
    up: [[*const c_void; 6]; TMAX],
    down: [[*const c_void; 6]; TMAX],
}

#[repr(C)]
struct DslFast {
    on: i32,
    left_nch: i32,
    /// For the layers of a stage, which stage.cu fills in.
    chain: [usize; 9],
}

extern "C" {
    fn dsl_ws_create2(max_pos: i32, win_rows: i32, ring: i32, seats: i32, max_comp: i32, shared: *mut c_void, out: *mut *mut c_void) -> i32;
    fn dsl_ws_destroy(ws: *mut c_void) -> i32;
    fn dsl_ws_fast(ws: *mut c_void, f: *const DslFast) -> i32;
    fn dsl_ws_buf(ws: *mut c_void, id: i32, ptr: *mut *mut c_void, bytes: *mut u64) -> i32;
    fn dsl_ws_set_comp(ws: *mut c_void, comp: *const crate::comp::DspLayer) -> i32;
    fn dsl_part_a(w: *const DslWeights, ws: *mut c_void, t: i32, p0: i32, ncomp: *const i32, stream: *mut c_void) -> i32;
    fn dsl_part_a_rows(w: *const DslWeights, ws: *mut c_void, t: i32, rows: *const Row, ncomp: *const i32, stream: *mut c_void) -> i32;
    fn dsl_part_b(w: *const DslWeights, ws: *mut c_void, t: i32, ex: *const DslExperts, stream: *mut c_void) -> i32;
    fn dsl_time(w: *const DslWeights, ws: *mut c_void, t: i32, p0: i32, ncomp: *const i32, ex: *const DslExperts, repeats: i32, out_ms: *mut f64) -> i32;
    fn dsc_sync() -> i32;
}

/// Workspace buffers (enum DslBuf in layer.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Buf {
    HIn = 0,
    PreIn,
    EngBytes,
    EngIn,
    EngGates,
    AMix,
    XAttn,
    Qr,
    Q,
    KvNew,
    O,
    AttnOut,
    Mid,
    FMix,
    XFfn,
    Score,
    Picks,
    Rw,
    Moe,
    HOut,
    Win,
    Comp,
    CompIdx,
    Own,
}

/// Bytes per Engram row slot in [`Buf::EngBytes`].
pub const ENG_ROW_SLOT: usize = 1024;

const HEADS: usize = 64;
/// Hidden units of an expert.
pub const FF: usize = 2304;

/// What one card computes of a layer: attention heads, and hidden units of the shared expert and of every routed one. All of them, or one
/// of the [`Share::halves`] when two cards have the layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub heads: Range<usize>,
    pub shared: Range<usize>,
    pub units: Range<usize>,
}

impl Share {
    pub const WHOLE: Share = Share { heads: 0..HEADS, shared: 0..FF, units: 0..FF };

    /// Layer `l` for two cards. 2304 hidden units are 9 blocks of 256 columns, so one card has 5 of them and the other 4: the larger part
    /// of the routed experts goes to the first card in the even layers, and the larger part of the shared one to the other card.
    pub fn halves(l: usize) -> [Share; 2] {
        let (a, b) = if l % 2 == 0 { (1280, 1024) } else { (1024, 1280) };
        [Share { heads: 0..HEADS / 2, shared: 0..b, units: 0..a }, Share { heads: HEADS / 2..HEADS, shared: b..FF, units: a..FF }]
    }

    /// The part of the tensor `blk.N.<name>` that this card needs.
    pub fn of(&self, name: &str, t: Tensor) -> Result<Tensor, String> {
        if *self == Share::WHOLE {
            return Ok(t);
        }
        // 512 rows of q_b, 128 rows of out_a and 128 columns of out_b belong to a head
        let heads = |k: usize| self.heads.start * k..self.heads.end * k;
        let bytes = match name {
            "attn_q_b.weight" => cut_rows(&t.bytes, HEADS * 512, heads(512))?.to_vec(),
            "attn_sinks.weight" => cut_rows(&t.bytes, HEADS, heads(1))?.to_vec(),
            "attn_output_a.weight" => cut_rows(&t.bytes, HEADS * 128, heads(128))?.to_vec(),
            "attn_output_b.weight" => cut_columns(t.fmt, &t.bytes, HEADS * 128, heads(128))?,
            "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => cut_rows(&t.bytes, FF, self.shared.clone())?.to_vec(),
            "ffn_down_shexp.weight" => cut_columns(t.fmt, &t.bytes, FF, self.shared.clone())?,
            _ => return Ok(t),
        };
        Ok(Tensor { fmt: t.fmt, bytes })
    }

    /// Bytes of this card's part of an expert's gate, up and down matrix, of which the whole ones have `bytes`.
    pub fn expert_bytes(&self, bytes: [usize; 3]) -> [usize; 3] {
        bytes.map(|b| b / FF * self.units.len())
    }

    /// That part of the matrices `m`, one behind the other in `out`.
    pub fn expert(&self, fmt_down: u32, m: [&[u8]; 3], out: &mut [u8]) -> Result<(), String> {
        let at = self.expert_bytes(m.map(<[u8]>::len));
        if out.len() != at.iter().sum::<usize>() {
            return Err(format!("room of {} bytes for a part of {at:?}", out.len()));
        }
        let (g, rest) = out.split_at_mut(at[0]);
        let (u, d) = rest.split_at_mut(at[1]);
        g.copy_from_slice(cut_rows(m[0], FF, self.units.clone())?);
        u.copy_from_slice(cut_rows(m[1], FF, self.units.clone())?);
        let (row, c) = columns(fmt_down, m[2], FF, self.units.clone())?;
        d.chunks_exact_mut(c.len()).zip(m[2].chunks_exact(row)).for_each(|(d, r)| d.copy_from_slice(&r[c.clone()]));
        Ok(())
    }
}

/// Rows `r` of a matrix of `n` rows.
pub fn cut_rows(m: &[u8], n: usize, r: Range<usize>) -> Result<&[u8], String> {
    if m.len() % n != 0 || r.end > n {
        return Err(format!("rows {r:?} of a matrix of {n} rows and {} bytes", m.len()));
    }
    let b = m.len() / n;
    Ok(&m[r.start * b..r.end * b])
}

/// Columns `c` of a matrix with rows of `n` values; they must be whole blocks of the format (ggml type id).
pub fn cut_columns(fmt: u32, m: &[u8], n: usize, c: Range<usize>) -> Result<Vec<u8>, String> {
    let (row, c) = columns(fmt, m, n, c)?;
    Ok(m.chunks_exact(row).flat_map(|r| &r[c.clone()]).copied().collect())
}

/// Bytes of a row of `m`, and which of them are the columns `c`.
fn columns(fmt: u32, m: &[u8], n: usize, c: Range<usize>) -> Result<(usize, Range<usize>), String> {
    let (values, bytes) = crate::DqFmt::from_ggml(fmt).ok_or_else(|| format!("columns of ggml type {fmt}"))?.block();
    let row = n / values * bytes;
    if n % values != 0 || c.start % values != 0 || c.end % values != 0 || c.end > n || m.len() % row != 0 {
        return Err(format!("columns {c:?} of rows of {n} values in blocks of {values}, {} bytes", m.len()));
    }
    Ok((row, c.start / values * bytes..c.end / values * bytes))
}

/// Scalars and tables of one layer.
#[derive(Clone, Debug)]
pub struct LayerCfg {
    pub eps: f32,
    pub hc_eps: f32,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub hc_iters: i32,
    /// 32 rope frequencies of this layer (freqs_win for ratio 0, freqs_comp otherwise).
    pub freqs: Vec<f32>,
    /// Positions the KV memory holds.
    pub max_pos: usize,
    /// Compressed rows the source memory holds (0 for ratio 0 layers).
    pub max_comp: usize,
    pub fmt_exp_gu: u32,
    pub fmt_exp_down: u32,
    /// Type of the Engram table rows (0 when the layer has no Engram).
    pub fmt_engram_rows: u32,
    /// What of it this card computes; the caller always gives whole tensors.
    pub share: Share,
}

/// One tensor: ggml type id and its bytes.
pub struct Tensor {
    pub fmt: u32,
    pub bytes: Vec<u8>,
}

/// One trunk layer resident on the GPU.
pub struct LayerGpu {
    w: DslWeights,
    ws: *mut c_void,
    _bufs: Vec<DevBuf>,
    tensors: Vec<(String, DevTensor)>,
    comp: Option<crate::comp::CompGpu>, // compressor / indexer (keeps its buffers alive while the workspace points to them)
    /// Gate, up and down one behind the other, and where the last two begin.
    experts: HashMap<usize, (DevBuf, [usize; 2])>,
    /// Bytes of dense weights uploaded.
    pub dense_bytes: usize,
}

impl Drop for LayerGpu {
    fn drop(&mut self) {
        unsafe { dsl_ws_destroy(self.ws) };
    }
}

fn f32_of(t: &Tensor, name: &str) -> Result<(), String> {
    if t.fmt != 0 {
        return Err(format!("{name}: expected F32, found ggml type {}", t.fmt));
    }
    Ok(())
}

fn kv_fmt(b: Buf) -> Result<Fmt, String> {
    match b {
        Buf::Win => Ok(Fmt::Fp8),
        Buf::Comp => Ok(Fmt::Fp4),
        _ => Err(format!("{b:?} does not hold KV rows")),
    }
}

impl LayerGpu {
    /// `get(name)` returns the tensor `blk.N.<name>` (None when the layer has none).
    pub fn new(cfg: &LayerCfg, get: &mut dyn FnMut(&str) -> Result<Option<Tensor>, String>) -> Result<LayerGpu, String> {
        LayerGpu::new_in(cfg, &WsOpts { ring: 0, seats: 1, share: None }, get)
    }

    /// The same with the KV memory and work buffers of `o`. A layer whose buffers are shared must outlive the ones that use them.
    pub fn new_in(cfg: &LayerCfg, o: &WsOpts, get: &mut dyn FnMut(&str) -> Result<Option<Tensor>, String>) -> Result<LayerGpu, String> {
        let mut bufs: Vec<DevBuf> = Vec::new();
        let mut dense = 0usize;
        let mut tensors = Vec::new();
        let mut up = |name: &str, need: bool, bufs: &mut Vec<DevBuf>| -> Result<Option<(*const c_void, i32)>, String> {
            match get(name)? {
                None if need => Err(format!("tensor {name} missing")),
                None => Ok(None),
                Some(mut t) => {
                    // the router's F32 values are all exact as BF16, which is half as much to read in every window
                    if name == "ffn_gate_inp.weight" && t.fmt == 0 {
                        if let Ok(half) = crate::dspark::to_bf16(name, &t.bytes) {
                            t = Tensor { fmt: 30, bytes: half };
                        }
                    }
                    let t = cfg.share.of(name, t).map_err(|e| format!("{name}: {e}"))?;
                    let b = DevBuf::from_slice(&t.bytes).map_err(|e| e.to_string())?;
                    dense += t.bytes.len();
                    let p = b.ptr() as *const c_void;
                    tensors.push((name.to_string(), DevTensor { ptr: p, fmt: t.fmt }));
                    bufs.push(b);
                    Ok(Some((p, t.fmt as i32)))
                }
            }
        };
        let vecf = |p: (*const c_void, i32), name: &str| -> Result<*const f32, String> {
            f32_of(&Tensor { fmt: p.1 as u32, bytes: Vec::new() }, name)?;
            Ok(p.0 as *const f32)
        };
        let attn_norm = up("attn_norm.weight", true, &mut bufs)?.unwrap();
        let q_a = up("attn_q_a.weight", true, &mut bufs)?.unwrap();
        let q_a_norm = up("attn_q_a_norm.weight", true, &mut bufs)?.unwrap();
        let q_b = up("attn_q_b.weight", true, &mut bufs)?.unwrap();
        let kv = up("attn_kv.weight", true, &mut bufs)?.unwrap();
        let kv_norm = up("attn_kv_a_norm.weight", true, &mut bufs)?.unwrap();
        let sinks = up("attn_sinks.weight", true, &mut bufs)?.unwrap();
        let out_a = up("attn_output_a.weight", true, &mut bufs)?.unwrap();
        let out_b = up("attn_output_b.weight", true, &mut bufs)?.unwrap();
        let hc_attn_fn = up("hc_attn_fn.weight", true, &mut bufs)?.unwrap();
        let hc_attn_scale = up("hc_attn_scale.weight", true, &mut bufs)?.unwrap();
        let hc_attn_base = up("hc_attn_base.weight", true, &mut bufs)?.unwrap();
        let hc_ffn_fn = up("hc_ffn_fn.weight", true, &mut bufs)?.unwrap();
        let hc_ffn_scale = up("hc_ffn_scale.weight", true, &mut bufs)?.unwrap();
        let hc_ffn_base = up("hc_ffn_base.weight", true, &mut bufs)?.unwrap();
        let ffn_norm = up("ffn_norm.weight", true, &mut bufs)?.unwrap();
        let gate_inp = up("ffn_gate_inp.weight", true, &mut bufs)?.unwrap();
        let probs_b = up("exp_probs_b.bias", true, &mut bufs)?.unwrap();
        up("exp_probs_b_vl.bias", false, &mut bufs)?; // for the rows of a picture, which only the bulk reader sees
        let sh_gate = up("ffn_gate_shexp.weight", true, &mut bufs)?.unwrap();
        let sh_up = up("ffn_up_shexp.weight", true, &mut bufs)?.unwrap();
        let sh_down = up("ffn_down_shexp.weight", true, &mut bufs)?.unwrap();
        let engram_kv = up("engram_kv.weight", false, &mut bufs)?;
        let engram_gate = up("engram_gate.weight", false, &mut bufs)?;
        if sh_gate.1 != sh_up.1 {
            return Err("shared gate / up of different types".into());
        }
        let freqs = DevBuf::from_slice(&cfg.freqs).map_err(|e| e.to_string())?;
        let fp = freqs.ptr() as *const f32;
        bufs.push(freqs);
        let w = DslWeights {
            attn_norm: vecf(attn_norm, "attn_norm")?,
            q_a: q_a.0,
            fmt_q_a: q_a.1,
            q_a_norm: vecf(q_a_norm, "attn_q_a_norm")?,
            q_b: q_b.0,
            fmt_q_b: q_b.1,
            kv: kv.0,
            fmt_kv: kv.1,
            kv_norm: vecf(kv_norm, "attn_kv_a_norm")?,
            sinks: vecf(sinks, "attn_sinks")?,
            out_a: out_a.0,
            fmt_out_a: out_a.1,
            out_b: out_b.0,
            fmt_out_b: out_b.1,
            hc_attn_fn: hc_attn_fn.0,
            fmt_hc_attn_fn: hc_attn_fn.1,
            hc_attn_scale: vecf(hc_attn_scale, "hc_attn_scale")?,
            hc_attn_base: vecf(hc_attn_base, "hc_attn_base")?,
            hc_ffn_fn: hc_ffn_fn.0,
            fmt_hc_ffn_fn: hc_ffn_fn.1,
            hc_ffn_scale: vecf(hc_ffn_scale, "hc_ffn_scale")?,
            hc_ffn_base: vecf(hc_ffn_base, "hc_ffn_base")?,
            ffn_norm: vecf(ffn_norm, "ffn_norm")?,
            gate_inp: gate_inp.0,
            fmt_gate_inp: gate_inp.1,
            probs_b: vecf(probs_b, "exp_probs_b")?,
            sh_gate: sh_gate.0,
            sh_up: sh_up.0,
            fmt_sh_gu: sh_gate.1,
            sh_down: sh_down.0,
            fmt_sh_down: sh_down.1,
            fmt_exp_gu: cfg.fmt_exp_gu as i32,
            fmt_exp_down: cfg.fmt_exp_down as i32,
            engram_kv: engram_kv.map_or(std::ptr::null(), |v| v.0),
            fmt_engram_kv: engram_kv.map_or(0, |v| v.1),
            engram_gate: match engram_gate {
                Some(g) => vecf(g, "engram_gate")?,
                None => std::ptr::null(),
            },
            fmt_engram_rows: cfg.fmt_engram_rows as i32,
            freqs: fp,
            eps: cfg.eps,
            hc_eps: cfg.hc_eps,
            route_scale: cfg.route_scale,
            swiglu_limit: cfg.swiglu_limit,
            hc_iters: cfg.hc_iters,
            nh: cfg.share.heads.len() as i32,
            fs: cfg.share.shared.len() as i32,
            fe: cfg.share.units.len() as i32,
        };
        if engram_kv.is_some() != engram_gate.is_some() {
            return Err("engram_kv / engram_gate: only one present".into());
        }
        let mut ws = std::ptr::null_mut();
        let win_rows = if o.ring > 0 { o.ring } else { cfg.max_pos };
        let share = o.share.map_or(std::ptr::null_mut(), |l| l.ws);
        check(unsafe { dsl_ws_create2(cfg.max_pos as i32, win_rows as i32, (o.ring > 0) as i32, o.seats as i32, cfg.max_comp as i32, share, &mut ws) }).map_err(|e| e.to_string())?;
        Ok(LayerGpu { w, ws, _bufs: bufs, tensors, experts: HashMap::new(), comp: None, dense_bytes: dense }) // comp
    }

    /// Run the small steps with the fast kernels of trunk.cu instead of the simple ones of layer.cu, which those are checked against (the
    /// default). `once`: and the experts as with [`crate::stage::Sub::once`]. A stage decides it for its layers.
    pub fn set_fast(&self, on: bool, once: bool) -> Result<(), String> {
        let on = if once { 3 } else { on as i32 };
        check(unsafe { dsl_ws_fast(self.ws, &DslFast { on, left_nch: 0, chain: [0; 9] }) }).map_err(|e| e.to_string())
    }

    pub fn has_engram(&self) -> bool {
        !self.w.engram_kv.is_null()
    }

    /// run `c` inside part A and take the compressed rows of the attention from it (see kernels/comp.h).
    pub fn attach_comp(&mut self, c: crate::comp::CompGpu) -> Result<(), String> {
        check(unsafe { dsl_ws_set_comp(self.ws, c.raw()) }).map_err(|e| e.to_string())?;
        self.comp = Some(c);
        Ok(())
    }

    /// the attached compressor / indexer.
    pub fn comp(&self) -> Option<&crate::comp::CompGpu> {
        self.comp.as_ref()
    }

    /// Where the tensor `blk.N.<name>` lies, for the bulk reader (which reads the same bytes).
    pub fn tensor(&self, name: &str) -> Option<DevTensor> {
        self.tensors.iter().find(|t| t.0 == name).map(|t| t.1).or_else(|| self.comp.as_ref()?.tensor(name))
    }
    /// The 32 rope frequencies on the device.
    pub fn freqs(&self) -> *const f32 {
        self.w.freqs
    }
    /// The first KV row of a seat, for a layer made with `rows` KV rows per seat.
    pub fn window(&self, seat: usize, rows: usize) -> Result<*mut c_void, String> {
        let (p, n) = self.buf(Buf::Win).map_err(|e| e.to_string())?;
        let b = rows * Fmt::Fp8.row_bytes();
        if (seat + 1) * b > n {
            return Err(format!("no seat {seat} of {rows} rows in {n} bytes"));
        }
        // SAFETY: inside the buffer, as just checked.
        Ok(unsafe { (p as *mut u8).add(seat * b) } as *mut c_void)
    }

    /// For stage.rs: the weights struct (valid while self is neither moved nor dropped) and the workspace.
    pub(crate) fn raw(&self) -> (*const c_void, *mut c_void) {
        (&self.w as *const DslWeights as *const c_void, self.ws)
    }

    fn buf(&self, b: Buf) -> Result<(*mut c_void, usize), CudaError> {
        let mut p = std::ptr::null_mut();
        let mut n = 0u64;
        check(unsafe { dsl_ws_buf(self.ws, b as i32, &mut p, &mut n) })?;
        Ok((p, n as usize))
    }

    /// Copy host values into a workspace buffer at element offset `off` (elements of T).
    pub fn upload<T: Copy>(&self, b: Buf, off: usize, data: &[T]) -> Result<(), String> {
        let (p, n) = self.buf(b).map_err(|e| e.to_string())?;
        let bytes = std::mem::size_of_val(data);
        let o = off * std::mem::size_of::<T>();
        if o + bytes > n {
            return Err(format!("upload to {b:?}: {} bytes at {o} past the end ({n})", bytes));
        }
        extern "C" {
            fn dsc_h2d(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
        }
        check(unsafe { dsc_h2d((p as *mut u8).add(o) as *mut c_void, data.as_ptr() as *const c_void, bytes as u64) }).map_err(|e| e.to_string())
    }

    /// Copy `out.len()` elements of a workspace buffer (from element 0) to the host.
    pub fn download<T: Copy>(&self, b: Buf, out: &mut [T]) -> Result<(), String> {
        let (p, n) = self.buf(b).map_err(|e| e.to_string())?;
        let bytes = std::mem::size_of_val(out);
        if bytes > n {
            return Err(format!("download of {b:?}: {bytes} bytes past the end ({n})"));
        }
        extern "C" {
            fn dsc_d2h(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
        }
        check(unsafe { dsc_d2h(out.as_mut_ptr() as *mut c_void, p, bytes as u64) }).map_err(|e| e.to_string())
    }

    /// KV rows `first ..` of seat 0 from rounded values, `b` = [`Buf::Win`] or [`Buf::Comp`] (tests: history before a call).
    pub fn put_rows(&self, b: Buf, first: usize, v: &[f32]) -> Result<(), String> {
        let f = kv_fmt(b)?;
        self.upload(b, first * f.row_bytes(), &pack_rounded(f, v)?)
    }

    /// The first `n` KV rows of seat 0, unpacked.
    pub fn rows(&self, b: Buf, n: usize) -> Result<Vec<f32>, String> {
        let f = kv_fmt(b)?;
        let mut v = vec![0u8; n * f.row_bytes()];
        self.download(b, &mut v)?;
        Ok(unpack(f, &v))
    }

    /// Part A for rows `0..t` at positions `p0..p0+t`; `ncomp[r]` compressed rows (indices in [`Buf::CompIdx`]).
    pub fn part_a(&self, t: usize, p0: usize, ncomp: &[i32; TMAX]) -> Result<(), String> {
        check(unsafe { dsl_part_a(&self.w, self.ws, t as i32, p0 as i32, ncomp.as_ptr(), std::ptr::null_mut()) }).map_err(|e| e.to_string())?;
        check(unsafe { dsc_sync() }).map_err(|e| e.to_string())
    }

    /// Part A for any rows (several seats); the layer must have its compressor attached when it reads compressed rows.
    pub fn part_a_rows(&self, rows: &[Row]) -> Result<(), String> {
        check(unsafe { dsl_part_a_rows(&self.w, self.ws, rows.len() as i32, rows.as_ptr(), std::ptr::null(), std::ptr::null_mut()) }).map_err(|e| e.to_string())?;
        check(unsafe { dsc_sync() }).map_err(|e| e.to_string())
    }

    /// Make sure expert `e` is on the GPU (`get(e)` returns its gate, up, down bytes).
    pub fn ensure_expert(&mut self, e: usize, get: &mut dyn FnMut(usize) -> Result<[Vec<u8>; 3], String>) -> Result<(), String> {
        if self.experts.contains_key(&e) {
            return Ok(());
        }
        let m = get(e)?;
        let b = DevBuf::from_slice(&m.concat()).map_err(|e| e.to_string())?;
        self.experts.insert(e, (b, [m[0].len(), m[0].len() + m[1].len()]));
        Ok(())
    }

    pub fn has_expert(&self, e: usize) -> bool {
        self.experts.contains_key(&e)
    }

    pub fn experts_resident(&self) -> usize {
        self.experts.len()
    }

    /// Expert table for the given picks (`picks[r]` = 6 experts of row r); all must be resident.
    pub fn expert_table(&self, picks: &[[usize; 6]]) -> Result<DslExperts, String> {
        let mut ex = DslExperts { gate: [[std::ptr::null(); 6]; TMAX], up: [[std::ptr::null(); 6]; TMAX], down: [[std::ptr::null(); 6]; TMAX] };
        for (r, pk) in picks.iter().enumerate() {
            for (i, &e) in pk.iter().enumerate() {
                let (b, at) = self.experts.get(&e).ok_or_else(|| format!("expert {e} not resident"))?;
                ex.gate[r][i] = b.ptr();
                ex.up[r][i] = b.at(at[0]);
                ex.down[r][i] = b.at(at[1]);
            }
        }
        Ok(ex)
    }

    pub fn part_b(&self, t: usize, ex: &DslExperts) -> Result<(), String> {
        check(unsafe { dsl_part_b(&self.w, self.ws, t as i32, ex, std::ptr::null_mut()) }).map_err(|e| e.to_string())?;
        check(unsafe { dsc_sync() }).map_err(|e| e.to_string())
    }

    /// ms per replay of the whole layer (A + B) captured as one CUDA graph with the experts `ex`.
    pub fn time(&self, t: usize, p0: usize, ncomp: &[i32; TMAX], ex: &DslExperts, repeats: usize) -> Result<f64, String> {
        let mut ms = 0.0;
        check(unsafe { dsl_time(&self.w, self.ws, t as i32, p0 as i32, ncomp.as_ptr(), ex, repeats as i32, &mut ms) }).map_err(|e| e.to_string())?;
        Ok(ms)
    }
}
