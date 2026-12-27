//! The DSpark drafter on the GPU (kernels/dspark.cu, dspark.h): from the trunk's taps of the accepted positions it drafts the next
//! tokens with a confidence each. The weights are the GGUF bytes given by the caller (this crate reads no files); all three blocks
//! with all 128 experts stay resident. A draft cannot change the text, the trunk checks it.

use crate::pack::ring_parts;
use crate::short::{Raw as RawHead, ShortHead};
use crate::{check, CudaError, DevBuf};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{fence, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Rows of a draft block (the token to draft after + 4 noise positions) = most drafts per round.
pub const BLOCK: usize = 5;
/// Draft blocks.
pub const BLOCKS: usize = 3;
/// With a temperature a draft is drawn from so many tokens.
pub const TOP: usize = 64;
/// Most positions of one [`DraftGpu::seed`].
pub const SEED_MAX: usize = 8;
const D: usize = 5120;
/// Values of one position's taps.
pub const TAPS: usize = 3 * D;
/// A graph that has not finished after this long never will.
const STUCK: Duration = Duration::from_secs(5);

type P = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct DsdBlock {
    // order of DsdBlock in dspark.h; all pointers
    t: [P; 22],
}

#[repr(C)]
struct DsdWeights {
    blk: [DsdBlock; BLOCKS],
    fc: P,
    main_norm: P,
    norm: P,
    mk_embed: P,
    mk_head: P,
    conf_w: P,
    head: RawHead,
    near: f32,
    drafts: i32,
    noise: P,
    freqs: P,
    eps: f32,
    hc_eps: f32,
    route_scale: f32,
    swiglu_limit: f32,
    hc_iters: i32,
    seats: i32,
}

#[repr(C)]
struct DraftIn {
    p0: i32,
    y: i32,
    seat: i32,
    stop: f32,
    seq: u32,
    temp: f32,
    u: [f64; BLOCK],
    emb: [f32; D],
}

#[repr(C)]
struct SeedIn {
    pos: i32,
    seat: i32,
    /// Filled in by `dsd_seed`.
    n: i32,
    pad: i32,
    taps: [[f32; TAPS]; SEED_MAX],
}

#[repr(C)]
struct DraftOut {
    tok: [i32; BLOCK],
    conf: [f32; BLOCK],
    seq: u32,
    pad: [i32; 5],
    id: [[u32; TOP]; BLOCK],
    w: [[f32; TOP]; BLOCK],
}

#[repr(C)]
struct Host {
    draft: DraftIn,
    seed: SeedIn,
    out: DraftOut,
}

extern "C" {
    fn dsd_create(w: *const DsdWeights, out: *mut *mut c_void) -> i32;
    fn dsd_destroy(d: *mut c_void) -> i32;
    fn dsd_host(d: *mut c_void, out: *mut *mut Host, bytes: *mut u64) -> i32;
    fn dsd_buf(d: *mut c_void, id: i32, ptr: *mut *mut c_void, bytes: *mut u64) -> i32;
    fn dsd_seed(d: *mut c_void, n: i32) -> i32;
    fn dsd_draft(d: *mut c_void, drafts: i32) -> i32;
    fn dsd_sync(d: *mut c_void) -> i32;
    fn dsd_time(d: *mut c_void, n: i32, repeats: i32, out_ms: *mut f64) -> i32;
    fn dsc_d2h(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
    fn dsc_h2d(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
}

/// Bytes of a window row in one block.
const WINDOW_ROW: usize = 512 * 2;
/// Window rows per seat and block.
const WINDOW_ROWS: usize = 256;

/// Buffers the tests look at (enum DsdBuf in dspark.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Buf {
    /// BF16, seats x 3 x 256 x 512.
    Ring = 0,
    /// 4 x 5 x 4 x 5120: the embedded block, then the streams after each block (after the last one only the rows with a draft).
    H,
    /// i32, 3 x 5 x 3; of the last block only the rows with a draft count.
    Picks,
    /// 5 x vocabulary; of the rows whose draft was drawn, with the bias of the token before.
    Logits,
}

/// Scalars and tables.
#[derive(Clone, Debug)]
pub struct DraftCfg {
    pub eps: f32,
    pub hc_eps: f32,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub hc_iters: i32,
    /// 32 rope frequencies of the window (the trunk's).
    pub freqs: Vec<f32>,
    pub vocab: usize,
    /// Embedding row of the noise token.
    pub noise: Vec<f32>,
    /// Conversations, each with a window of its own.
    pub seats: usize,
    /// Drafts wanted, 1 ..= [`BLOCK`]. They are the same whatever this is; fewer cost less.
    pub drafts: usize,
    /// Tokens whose logit is so far below the best one of a row keep an approximate logit ([`ShortHead`]); 0: all logits are exact, which takes
    /// longer.
    pub near: f32,
    /// Of each block the experts that are loaded, the others are never picked; empty: all of them.
    pub kept: [Vec<usize>; BLOCKS],
}

/// One tensor: ggml type id and its bytes.
pub struct Tensor {
    pub fmt: u32,
    pub bytes: Vec<u8>,
}

/// One draft round.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Draft {
    /// Up to [`DraftCfg::drafts`] drafts, fewer when the confidence fell below `stop`.
    pub tokens: Vec<u32>,
    /// The confidence of each.
    pub conf: Vec<f32>,
    /// If they were drawn, what each was drawn from: the [`TOP`] best tokens in rising order, and their weights, whole numbers. A token's probability
    /// was exactly its share of the sum of the weights.
    pub from: Vec<Vec<(u32, f32)>>,
}

/// The drafter resident on the GPU, with its windows.
pub struct DraftGpu {
    d: *mut c_void,
    host: *mut Host,
    _bufs: Vec<DevBuf>,
    output: Arc<ShortHead>,
    /// Bytes of weights uploaded (without the trunk's output matrix).
    pub weight_bytes: usize,
    seq: u32,
    /// A seed graph may still read its input.
    seeding: bool,
    /// A draft was started and its result not taken.
    drafting: Option<Instant>,
}

// SAFETY: the raw pointers belong to this value; CUDA calls may come from any thread that uses the same device.
unsafe impl Send for DraftGpu {}

impl Drop for DraftGpu {
    fn drop(&mut self) {
        // SAFETY: made in new(), destroyed once, before the weights it reads.
        unsafe { dsd_destroy(self.d) };
    }
}

const F32: u32 = 0;
pub const Q5_K: u32 = 13;
const BF16: u32 = 30;
const MXFP4: u32 = 39;

/// Tensors on their way to the GPU.
struct Load<'a> {
    get: &'a mut dyn FnMut(&str) -> Result<Tensor, String>,
    bufs: Vec<DevBuf>,
    bytes: usize,
}

impl Load<'_> {
    fn read(&mut self, name: &str, fmt: u32, len: usize) -> Result<Vec<u8>, String> {
        let t = (self.get)(name)?;
        if t.fmt != fmt || t.bytes.len() != len {
            return Err(format!("{name}: type {} / {} bytes, expected type {fmt} / {len}", t.fmt, t.bytes.len()));
        }
        Ok(t.bytes)
    }
    /// One device buffer with the parts one after another.
    fn put<T: AsRef<[u8]>>(&mut self, parts: &[T]) -> Result<P, String> {
        let n = parts.iter().map(|p| p.as_ref().len()).sum();
        let b = DevBuf::new(n).map_err(|e| e.to_string())?;
        let mut at = 0;
        for p in parts {
            b.upload(at, p.as_ref()).map_err(|e| e.to_string())?;
            at += p.as_ref().len();
        }
        self.bytes += n;
        self.bufs.push(b);
        Ok(self.bufs[self.bufs.len() - 1].ptr())
    }
    fn tensor(&mut self, name: &str, fmt: u32, len: usize) -> Result<P, String> {
        let b = self.read(name, fmt, len)?;
        self.put(&[b])
    }
    /// A BF16 matrix of rows of `k` in 4 bits.
    fn in_4_bits(&mut self, name: &str, rows: usize, k: usize) -> Result<P, String> {
        let b = self.read(name, BF16, rows * k * 2)?;
        self.put(&[b4(name, &b, k)?])
    }
    fn floats(&mut self, v: &[f32]) -> Result<P, String> {
        self.put(&[v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()])
    }
}

/// F32 values that are BF16 numbers, as BF16.
pub(crate) fn to_bf16(name: &str, b: &[u8]) -> Result<Vec<u8>, String> {
    if b.chunks_exact(4).any(|c| c[0] != 0 || c[1] != 0) {
        return Err(format!("{name}: not exact in BF16"));
    }
    Ok(b.chunks_exact(4).flat_map(|c| [c[2], c[3]]).collect())
}

/// Place of value `v` of 32 among their codes (`nib` in dspark.cu).
fn nib(v: usize) -> usize {
    (v & 12) * 2 + (v & 3) * 2 + (v >> 4 & 1)
}

/// BF16 rows of `k` values in 4 bits: a signed code c per value, two in a byte, then a scale s (BF16) per 32 values of a row, value = 16 c s. The
/// matrices of the drafter are read for every draft; a draft that differs costs a draft, not the text.
fn b4(name: &str, b: &[u8], k: usize) -> Result<Vec<u8>, String> {
    let n = b.len() / 2;
    if k % 256 != 0 || n % k != 0 {
        return Err(format!("{name}: {n} values in rows of {k}"));
    }
    let mut out = vec![0u8; n / 2 + n / 32 * 2];
    let (codes, scales) = out.split_at_mut(n / 2);
    let part = (n / 32).div_ceil(16).max(1); // groups per thread
    std::thread::scope(|s| {
        for ((b, c), d) in b.chunks(part * 64).zip(codes.chunks_mut(part * 16)).zip(scales.chunks_mut(part * 2)) {
            s.spawn(move || {
                for ((b, c), d) in b.chunks_exact(64).zip(c.chunks_exact_mut(16)).zip(d.chunks_exact_mut(2)) {
                    let v: [f32; 32] = std::array::from_fn(|i| f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16));
                    let (s, q) = nearest(&v);
                    d.copy_from_slice(&s.to_le_bytes());
                    for (i, q) in q.iter().enumerate() {
                        let p = nib(i);
                        c[(p >> 3) * 4 + (p & 3)] |= ((*q as u8) & 15) << (p & 4);
                    }
                }
            });
        }
    });
    Ok(out)
}

/// The BF16 number s and codes q of -8 ..= 7 for which 16 q s is nearest to `v` (least squares).
fn nearest(v: &[f32; 32]) -> (u16, [i8; 32]) {
    let far = v.iter().fold(0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
    let mut best = (f32::MAX, 0u16, [0i8; 32]);
    if far == 0.0 {
        return (0, best.2);
    }
    // the largest value takes the code -8 (which has no opposite), or lies outside
    for k in 0..12 {
        let mut s = far / -(8.0 + 0.25 * k as f32);
        for _ in 0..3 {
            let (bits, short) = { let b = ((s / 16.0).to_bits() + 0x8000) >> 16; (b as u16, f32::from_bits(b << 16) * 16.0) };
            let q: [i8; 32] = std::array::from_fn(|i| (v[i] / short).round().clamp(-8.0, 7.0) as i8);
            let (mut e, mut xq, mut qq) = (0f32, 0f32, 0f32);
            for (x, &q) in v.iter().zip(&q) {
                let q = q as f32;
                e += (q * short - x) * (q * short - x);
                xq += x * q;
                qq += q * q;
            }
            if e < best.0 {
                best = (e, bits, q);
            }
            if qq == 0.0 || xq == 0.0 {
                break;
            }
            s = xq / qq;
        }
    }
    (best.1, best.2)
}

/// The same in 8 bits: a signed code c per value, then a scale s (f32) per 256 values of a row, value = c s.
fn b8(name: &str, b: &[u8], k: usize) -> Result<Vec<u8>, String> {
    let n = b.len() / 2;
    if k % 256 != 0 || n % k != 0 {
        return Err(format!("{name}: {n} values in rows of {k}"));
    }
    let mut out = vec![0u8; n + n / 256 * 4];
    let (codes, scales) = out.split_at_mut(n);
    let part = n.div_ceil(256).div_ceil(16).max(1); // groups per thread
    std::thread::scope(|s| {
        for ((b, c), d) in b.chunks(part * 512).zip(codes.chunks_mut(part * 256)).zip(scales.chunks_mut(part * 4)) {
            s.spawn(move || {
                for ((b, c), d) in b.chunks_exact(512).zip(c.chunks_exact_mut(256)).zip(d.chunks_exact_mut(4)) {
                    let mut v = [0f32; 256];
                    v.iter_mut().zip(b.chunks_exact(2)).for_each(|(v, b)| *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16));
                    let step = v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                    let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
                    v.iter().enumerate().for_each(|(i, x)| c[(i & !31) + nib(i & 31)] = (x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                    d.copy_from_slice(&step.to_le_bytes());
                }
            });
        }
    });
    Ok(out)
}

/// MXFP4 blocks (a scale byte, 16 bytes of nibbles) as the kernels read them: the nibbles of all blocks, and their scale bytes.
fn apart(b: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n = b.len() / 17;
    let (mut q, mut e) = (vec![0u8; n * 16], vec![0u8; n]);
    let part = n.div_ceil(8).max(1);
    std::thread::scope(|s| {
        for ((b, q), e) in b.chunks(part * 17).zip(q.chunks_mut(part * 16)).zip(e.chunks_mut(part)) {
            s.spawn(move || {
                for ((b, q), e) in b.chunks_exact(17).zip(q.chunks_exact_mut(16)).zip(e) {
                    *e = b[0];
                    q.copy_from_slice(&b[1..]);
                }
            });
        }
    });
    (q, e)
}

/// Experts of a block.
const NE: usize = 128;

/// The parts `of` a tensor of NE parts.
fn pick(b: &[u8], of: &[usize]) -> Vec<u8> {
    let n = b.len() / NE;
    of.iter().flat_map(|&e| &b[e * n..(e + 1) * n]).copied().collect()
}

/// All experts, those of `kept` first and in this order.
fn order(kept: &[usize]) -> Result<Vec<usize>, String> {
    let mut is = [false; NE];
    if !kept.iter().all(|&e| e < NE && !std::mem::replace(&mut is[e], true)) || (1..6).contains(&kept.len()) {
        return Err(format!("drafter: at least 6 different experts of {NE} a block are to be kept"));
    }
    Ok(kept.iter().copied().chain((0..NE).filter(|&e| !is[e])).collect())
}

fn block(l: &mut Load, b: usize, kept: &[usize]) -> Result<DsdBlock, String> {
    // An expert that is not loaded is behind all others: its number points past the ones that are there, and its bias keeps it from being picked.
    let order = order(kept)?;
    let here = &order[..if kept.is_empty() { NE } else { kept.len() }];
    let n = |s: &str| format!("blk.{b}.{s}");
    let q_kv = [l.read(&n("attn_q_a.weight"), BF16, 1280 * D * 2)?, l.read(&n("attn_kv.weight"), BF16, 512 * D * 2)?].concat();
    let router = pick(&l.read(&n("ffn_gate_inp.weight"), F32, NE * D * 4)?, &order);
    let mut bias = pick(&l.read(&n("exp_probs_b.bias"), F32, NE * 4)?, &order);
    bias[here.len() * 4..].chunks_exact_mut(4).for_each(|b| b.copy_from_slice(&f32::NEG_INFINITY.to_le_bytes()));
    let gates = [l.read(&n("ffn_gate_shexp.weight"), BF16, 2304 * D * 2)?, l.read(&n("ffn_up_shexp.weight"), BF16, 2304 * D * 2)?, to_bf16(&n("ffn_gate_inp.weight"), &router)?].concat();
    // gate and up of an expert lie side by side
    let mut experts = |s: &str, bytes: usize| -> Result<_, String> { Ok(apart(&pick(&l.read(&n(s), MXFP4, NE * bytes)?, here))) };
    let g = experts("ffn_gate_exps.weight", 2304 * 160 * 17)?;
    let u = experts("ffn_up_exps.weight", 2304 * 160 * 17)?;
    let d = experts("ffn_down_exps.weight", D * 72 * 17)?;
    let pair = |a: &[u8], b: &[u8]| -> Vec<Vec<u8>> { a.chunks(a.len() / here.len()).zip(b.chunks(b.len() / here.len())).map(|(a, b)| [a, b].concat()).collect() };
    let (gu_q, gu_e) = (l.put(&pair(&g.0, &u.0))?, l.put(&pair(&g.1, &u.1))?);
    let hc = |l: &mut Load, s: &str, len: usize| -> Result<[P; 2], String> {
        Ok([l.tensor(&n(&format!("hc_attn_{s}.weight")), F32, len * 4)?, l.tensor(&n(&format!("hc_ffn_{s}.weight")), F32, len * 4)?])
    };
    let (hf, hs, hb) = (hc(l, "fn", 24 * 4 * D)?, hc(l, "scale", 3)?, hc(l, "base", 24)?);
    Ok(DsdBlock {
        t: [
            l.tensor(&n("attn_norm.weight"), F32, D * 4)?,
            l.put(&[b4("q_kv", &q_kv, D)?])?,
            l.tensor(&n("attn_q_a_norm.weight"), F32, 1280 * 4)?,
            l.tensor(&n("attn_kv_a_norm.weight"), F32, 512 * 4)?,
            l.in_4_bits(&n("attn_q_b.weight"), 32768, 1280)?,
            l.tensor(&n("attn_sinks.weight"), F32, 64 * 4)?,
            l.in_4_bits(&n("attn_output_a.weight"), 8192, 4096)?,
            l.in_4_bits(&n("attn_output_b.weight"), D, 8192)?,
            hf[0],
            hf[1],
            hs[0],
            hs[1],
            hb[0],
            hb[1],
            l.tensor(&n("ffn_norm.weight"), F32, D * 4)?,
            l.put(&[b4("gates", &gates, D)?])?,
            l.put(&[bias])?,
            l.in_4_bits(&n("ffn_down_shexp.weight"), D, 2304)?,
            gu_q,
            gu_e,
            l.put(&[d.0])?,
            l.put(&[d.1])?,
        ],
    })
}

impl DraftGpu {
    /// `get(name)` returns a tensor of the drafter's GGUF; `output`: the trunk's output matrix.
    pub fn new(cfg: &DraftCfg, output: Arc<ShortHead>, get: &mut dyn FnMut(&str) -> Result<Tensor, String>) -> Result<DraftGpu, String> {
        let v = cfg.vocab;
        if cfg.freqs.len() != 32 || cfg.noise.len() != D || output.vocab() != v || !(1..=BLOCK).contains(&cfg.drafts) {
            return Err("drafter: 32 rope frequencies, an embedding row of 5120, the output matrix of its vocabulary and 1 to 5 drafts expected".into());
        }
        let mut l = Load { get, bufs: Vec::new(), bytes: 0 };
        let mut blk = [DsdBlock { t: [std::ptr::null(); 22] }; BLOCKS];
        for (b, out) in blk.iter_mut().enumerate() {
            *out = block(&mut l, b, &cfg.kept[b])?;
        }
        let w = DsdWeights {
            blk,
            fc: l.in_4_bits("fc.weight", D, TAPS)?,
            main_norm: l.tensor("enc.output_norm.weight", F32, D * 4)?,
            norm: l.tensor("output_norm.weight", F32, D * 4)?,
            mk_embed: l.tensor("markov_w1.weight", BF16, v * 256 * 2)?,
            mk_head: {
                let b = l.read("markov_w2.weight", BF16, v * 256 * 2)?;
                l.put(&[b8("markov_w2.weight", &b, 256)?])?
            },
            conf_w: l.tensor("conf_proj.weight", F32, (D + 256) * 4)?,
            head: output.raw(),
            near: cfg.near,
            drafts: cfg.drafts as i32,
            noise: l.floats(&cfg.noise)?,
            freqs: l.floats(&cfg.freqs)?,
            eps: cfg.eps,
            hc_eps: cfg.hc_eps,
            route_scale: cfg.route_scale,
            swiglu_limit: cfg.swiglu_limit,
            hc_iters: cfg.hc_iters,
            seats: cfg.seats as i32,
        };
        let e = |e: CudaError| e.to_string();
        let (mut d, mut host, mut bytes) = (std::ptr::null_mut(), std::ptr::null_mut(), 0u64);
        // SAFETY: `w` is copied by the call; what it points to lives in `l.bufs` and `output`, which this value keeps.
        check(unsafe { dsd_create(&w, &mut d) }).map_err(e)?;
        // SAFETY: plain query of the object made above.
        check(unsafe { dsd_host(d, &mut host, &mut bytes) }).map_err(e)?;
        let g = DraftGpu { d, host, _bufs: l.bufs, output, weight_bytes: l.bytes, seq: 0, seeding: false, drafting: None };
        if bytes as usize != std::mem::size_of::<Host>() {
            return Err(format!("dspark.h and dspark.rs disagree about DsdHost: {bytes} and {} bytes", std::mem::size_of::<Host>()));
        }
        Ok(g)
    }

    fn sync(&mut self) -> Result<(), String> {
        self.seeding = false;
        // SAFETY: plain call on the live object.
        check(unsafe { dsd_sync(self.d) }).map_err(|e| e.to_string())
    }

    /// Window rows of the positions `pos ..` of a conversation from the trunk's taps (n x 3 x 5120: the stream means entering its
    /// tapped layers, n <= 8). Returns at once. Positions the trunk throws away later may be seeded: seed them again then.
    pub fn seed(&mut self, seat: usize, pos: usize, taps: &[f32]) -> Result<(), String> {
        let n = taps.len() / TAPS;
        if n == 0 || n > SEED_MAX || taps.len() % TAPS != 0 {
            return Err(format!("seed: {} tap values", taps.len()));
        }
        if self.seeding {
            self.sync()?;
        }
        // SAFETY: no seed graph runs, so only this thread uses the block; n <= SEED_MAX rows.
        unsafe {
            let s = &raw mut (*self.host).seed;
            (*s).pos = pos as i32;
            (*s).seat = seat as i32;
            std::ptr::copy_nonoverlapping(taps.as_ptr(), (&raw mut (*s).taps).cast(), taps.len());
        }
        fence(SeqCst);
        self.seeding = true;
        // SAFETY: the input block is complete.
        check(unsafe { dsd_seed(self.d, n as i32) }).map_err(|e| e.to_string())
    }

    /// Start a draft after the token `y` (embedding row `emb`) at position `p0`; the positions before it are seeded. `stop`: no draft
    /// from the first one on whose confidence is below it. `most`: so many are enough; up to 3 take a tenth less time than 5, and are the
    /// same ones. Every draft is the best token of its row, or with `draw` one of the [`TOP`] best ones, drawn from their softmax at that temperature
    /// with these numbers of [0, 1); 1 + a token instead of a number: that token is the draft, and the ones behind it follow it.
    pub fn start(&mut self, seat: usize, p0: usize, y: u32, emb: &[f32], stop: f32, most: usize, draw: Option<(f32, [f64; BLOCK])>) -> Result<(), String> {
        if emb.len() != D {
            return Err("draft: an embedding row of 5120 expected".into());
        }
        let (temp, u) = draw.unwrap_or_default();
        if draw.is_some() && !(temp > 0.0 && temp.is_finite() && u.iter().all(|u| (0.0..1.0 + self.output.vocab() as f64).contains(u))) {
            return Err(format!("draft: drawn at temperature {temp} with {u:?}"));
        }
        if self.drafting.is_some() {
            self.wait()?;
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        // SAFETY: no draft graph runs, so only this thread uses the block.
        unsafe {
            let i = &raw mut (*self.host).draft;
            (*i).p0 = p0 as i32;
            (*i).y = y as i32;
            (*i).seat = seat as i32;
            (*i).stop = stop;
            (*i).seq = self.seq;
            (*i).temp = temp;
            (*i).u = u;
            std::ptr::copy_nonoverlapping(emb.as_ptr(), (&raw mut (*i).emb).cast(), D);
        }
        fence(SeqCst);
        self.drafting = Some(Instant::now());
        // SAFETY: the input block is complete.
        check(unsafe { dsd_draft(self.d, most.max(1) as i32) }).map_err(|e| e.to_string())
    }

    /// The result of the draft started last.
    pub fn wait(&mut self) -> Result<Draft, String> {
        loop {
            if let Some(d) = self.poll()? {
                return Ok(d);
            }
            std::hint::spin_loop();
        }
    }

    /// The result of the draft started last, once, when it is there.
    pub fn poll(&mut self) -> Result<Option<Draft>, String> {
        let Some(t0) = self.drafting else { return Err("no draft was started".into()) };
        // SAFETY: page-locked memory that lives as long as self; the GPU writes `seq` last, after a fence.
        let o = unsafe { &raw const (*self.host).out };
        if unsafe { (&raw const (*o).seq).read_volatile() } != self.seq {
            if t0.elapsed() > STUCK {
                self.drafting = None;
                self.sync()?;
                return Err("the draft graph left no result".into());
            }
            return Ok(None);
        }
        self.drafting = None;
        fence(SeqCst);
        // the draft came after every seed in the same stream
        self.seeding = false;
        // SAFETY: as above, the fields are complete; the input is this thread's until the next start.
        let (o, drawn) = unsafe { (&*o, (*self.host).draft.temp > 0.0) };
        let n = o.tok.iter().position(|&t| t < 0).unwrap_or(BLOCK);
        let from = |t: usize| o.id[t].iter().copied().zip(o.w[t].iter().copied()).collect();
        Ok(Some(Draft { tokens: o.tok[..n].iter().map(|&t| t as u32).collect(), conf: o.conf[..n].to_vec(), from: (0..if drawn { n } else { 0 }).map(from).collect() }))
    }

    /// Copy `out.len()` elements of a buffer, from element `off`, to the host.
    pub fn download<T: Copy>(&mut self, b: Buf, off: usize, out: &mut [T]) -> Result<(), String> {
        self.sync()?;
        let (mut p, mut n) = (std::ptr::null_mut(), 0u64);
        // SAFETY: plain query.
        check(unsafe { dsd_buf(self.d, b as i32, &mut p, &mut n) }).map_err(|e| e.to_string())?;
        let (o, bytes) = (off * std::mem::size_of::<T>(), std::mem::size_of_val(out));
        if o + bytes > n as usize {
            return Err(format!("download of {b:?}: past the end"));
        }
        // SAFETY: the range was checked.
        check(unsafe { dsc_d2h(out.as_mut_ptr() as *mut c_void, (p as *const u8).add(o) as P, bytes as u64) }).map_err(|e| e.to_string())
    }

    /// The parts of a seat's window that hold the positions `at`: address, first byte in a list of all rows (block after block),
    /// bytes.
    fn window_parts(&mut self, seat: usize, at: &Range<usize>) -> Result<Vec<(*mut c_void, usize, usize)>, String> {
        self.sync()?;
        let (mut p, mut n) = (std::ptr::null_mut(), 0u64);
        // SAFETY: plain query.
        check(unsafe { dsd_buf(self.d, Buf::Ring as i32, &mut p, &mut n) }).map_err(|e| e.to_string())?;
        let first = seat * BLOCKS * WINDOW_ROWS;
        if at.len() > WINDOW_ROWS || (first + BLOCKS * WINDOW_ROWS) * WINDOW_ROW > n as usize {
            return Err(format!("drafter: rows {at:?} of seat {seat}"));
        }
        let mut v = Vec::new();
        for b in 0..BLOCKS {
            for (slot, i, k) in ring_parts(at.clone(), WINDOW_ROWS) {
                // SAFETY: inside the buffer, as just checked.
                let q = unsafe { (p as *mut u8).add((first + b * WINDOW_ROWS + slot) * WINDOW_ROW) };
                v.push((q as *mut c_void, (b * at.len() + i) * WINDOW_ROW, k * WINDOW_ROW));
            }
        }
        Ok(v)
    }

    /// The window rows of the positions `at` (at most 256, the newest ones) of a conversation.
    pub fn window(&mut self, seat: usize, at: Range<usize>) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; BLOCKS * at.len() * WINDOW_ROW];
        for (p, i, n) in self.window_parts(seat, &at)? {
            // SAFETY: the part lies in the window, and the work before is done.
            check(unsafe { dsc_d2h(out[i..i + n].as_mut_ptr() as *mut c_void, p, n as u64) }).map_err(|e| e.to_string())?;
        }
        Ok(out)
    }

    /// Put back what [`DraftGpu::window`] gave for `at`.
    pub fn set_window(&mut self, seat: usize, at: Range<usize>, rows: &[u8]) -> Result<(), String> {
        if rows.len() != BLOCKS * at.len() * WINDOW_ROW {
            return Err(format!("drafter: {} bytes for the window rows {at:?}", rows.len()));
        }
        for (p, i, n) in self.window_parts(seat, &at)? {
            // SAFETY: as above.
            check(unsafe { dsc_h2d(p, rows[i..i + n].as_ptr() as *const c_void, n as u64) }).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// ms per replay of the draft graph (`rows` = 0) or the seed graph for `rows` positions, on the last inputs.
    pub fn time(&mut self, rows: usize, repeats: usize) -> Result<f64, String> {
        self.sync()?;
        let mut ms = 0.0;
        // SAFETY: plain call on the live object.
        check(unsafe { dsd_time(self.d, rows as i32, repeats as i32, &mut ms) }).map_err(|e| e.to_string())?;
        Ok(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_apart_and_exact_bf16() {
        let b: Vec<u8> = (0..17 * 1001u32).map(|i| (i * 7 % 251) as u8).collect();
        let (q, e) = apart(&b);
        assert_eq!((q.len(), e.len()), (16 * 1001, 1001));
        assert!((0..1001).all(|i| e[i] == b[17 * i] && q[16 * i..16 * i + 16] == b[17 * i + 1..17 * i + 17]));
        assert_eq!(to_bf16("x", &1.5f32.to_le_bytes()).unwrap(), [0xc0, 0x3f]);
        assert!(to_bf16("x", &1.1f32.to_le_bytes()).is_err());
    }

    /// The codes lie where the kernel looks for them, and the error is that of 16 steps for values as a normal distribution has them.
    #[test]
    fn four_bits() {
        let mut seed = 5u64;
        let mut unit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let v: Vec<f32> = (0..256 * 60).map(|_| f32::from_bits((((0..12).map(|_| unit()).sum::<f32>() - 6.0) * 0.01).to_bits() & 0xffff_0000)).collect();
        let b: Vec<u8> = v.iter().flat_map(|x| [x.to_le_bytes()[2], x.to_le_bytes()[3]]).collect();
        let q = b4("x", &b, 512).unwrap();
        assert_eq!(q.len(), v.len() / 2 + v.len() / 16);
        let (mut e, mut all) = (0f64, 0f64);
        for (i, x) in v.iter().enumerate() {
            let s = f32::from_bits((u16::from_le_bytes(q[v.len() / 2 + i / 32 * 2..][..2].try_into().unwrap()) as u32) << 16);
            // as k_dense does it: words of codes, the low nibbles for one word of x and the high ones for the next
            let p = (i & !31) + nib(i & 31);
            let (word, byte) = (p / 4, p % 4);
            let c = u32::from_le_bytes(q[word / 2 * 4..][..4].try_into().unwrap());
            let c = if word % 2 == 0 { c << 4 } else { c } & 0xf0f0f0f0;
            let y = c.to_le_bytes()[byte] as i8 as f32 * s;
            e += ((y - x) as f64).powi(2);
            all += (*x as f64).powi(2);
        }
        assert!(e / all < 0.009, "error {:.4} of the square of the values", e / all);
        assert!(b4("x", &b, 384).is_err() && b4("x", &[0u8; 512], 256).unwrap().iter().all(|&c| c == 0));
    }

    #[test]
    fn eight_bits_are_within_half_a_step() {
        let v: Vec<f32> = (0..512 * 40).map(|i| f32::from_bits((((i * 7919 % 2003) as f32 / 1000.0 - 1.0) * (1 + i / 256) as f32).to_bits() & 0xffff_0000)).collect();
        let b: Vec<u8> = v.iter().flat_map(|x| [x.to_le_bytes()[2], x.to_le_bytes()[3]]).collect();
        let q = b8("x", &b, 512).unwrap();
        assert_eq!(q.len(), v.len() + v.len() / 256 * 4);
        for (i, x) in v.iter().enumerate() {
            let s = f32::from_le_bytes(q[v.len() + i / 256 * 4..][..4].try_into().unwrap());
            assert!((q[(i & !31) + nib(i & 31)] as i8 as f32 * s - x).abs() <= 0.5001 * s, "value {i}: {x}");
        }
        assert!(b8("x", &b, 384).is_err() && b8("x", &[0u8; 512], 256).unwrap()[..256].iter().all(|&c| c == 0));
        let mut at: Vec<usize> = (0..32).map(nib).collect();
        assert_eq!(at[..6], [0, 2, 4, 6, 8, 10]);
        at.sort();
        assert!(at.into_iter().eq(0..32));
    }
}
