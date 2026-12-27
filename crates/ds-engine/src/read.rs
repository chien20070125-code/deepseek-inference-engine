//! Bulk reading: the new rows of a conversation through the layers of a stage, thousands at a time.
//!
//! Only the last row's output is wanted. Up to the last KV source (layer 20) every row passes every layer, because the later
//! layers look up its compressed rows. Behind it a row matters only as a window row of the 128 positions after it, so fewer rows
//! are needed from layer to layer ([`Span`]).
//!
//! The rows of a read are cut into blocks. A layer takes all rows of a block before the next layer starts: the dense half slice by
//! slice (ds_cuda::read), then the experts once over the block (ds_cuda::read_moe), so that an expert which is not in VRAM is copied
//! once per block. The work memory comes from the slots of the least used experts and goes back when the read ends.
//!
//! Two cards that share the layers read together: each computes its half of the attention and of the experts, and before a sum is used
//! each adds the other one's part to its own ([`Meet`]). Everything else both compute, and get the same bits.
//!
//! Between stages go: the streams and pre vectors of the rows the next stage needs, the packed rows and keys of the KV source it
//! reads, and, if it starts between an index source and that source's readers, their choice of compressed rows.
//!
//! On its way a read can take out states of the conversation (state.rs): the window rows of the layers up to the last KV source at every
//! [`POINT`]-th position.
//!
//! A read can also hold several texts, one behind the other, each for itself (whole.rs, [`Stage::texts`]). A slice is of one text then, and has the positions in it: a text finds only its own window rows,
//! because the rows of a layer are made text after text and a new text looks back to none, and only its own compressed rows, because it is given the place where they begin. Every row goes through every layer.

use crate::dense::Maker;
use crate::experts::{Experts, Locked, Places};
use crate::help::{self, ByCpu, Helper};
use crate::remote::CANCELLED;
use crate::rows::{Piece, Streams, Taken, PIECE};
use crate::PictureRows;
use crate::stage::{Card, Stage, D, HC, RING, TAPPED};
use ds_cuda::comp::KvSource;
use ds_cuda::layer::{LayerGpu, Share};
use ds_cuda::pack::Fmt;
use ds_cuda::read::{self, Cand, Choice, DevTensor, ReadCfg, ReadLayer, ReadWs, Slice, SourceRows, Val, BEHIND, ENGRAM_ROW, TOPK};
use ds_cuda::read_moe::{Few, Helped, MoeCfg, MoeIo, Next, ReadMoe};
use ds_cuda::stage::{set_device, Sub, KE, NEXPERTS, TAPS};
use ds_cuda::{DevBuf, HostBuf};
use ds_lane::Lane;
use ds_ref::Model;
use ds_store::RowReader;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

/// Window rows a position attends to.
const WINDOW: usize = 128;
/// Rows at the end of a prompt that the drafter gets: those it looks at, and 16 more for a state taken a little before the end.
pub(crate) const TAP_ROWS: usize = WINDOW + 16;
/// Rows of one slice of the dense half, best first: a slice needs about 220 KB a row, a row of a block 160 KB.
const SLICES: [usize; 5] = [4096, 2048, 1024, 512, 256];
/// A read passes a state every so many positions.
pub const POINT: usize = 2048;
/// Experts in the landing area.
const LANDING: [i32; 2] = [96, 128];
/// So many experts are copied ahead, and one more for each so many rows: what the bus can bring while the GPU does the dense half, and no more,
/// because some are copied in vain. One card (54 GB/s, 1 to 4 ms); two cards that share the layers (24 GB/s each, and they wait for each other's
/// sums: 3 to 13 ms).
const AHEAD: [(usize, usize); 2] = [(8, 32), (16, 8)];
const FEW_ROWS: usize = 200;
/// With rows in 8 bits ([`ds_cuda::stage::Sub::bytes`]) experts of more rows than this get theirs so; the others stay with the kernels for few rows.
const BYTES_FROM: i32 = 0;
/// The CPU helps with up to so many rows of a block: with more, the bus is no longer what a layer waits for.
const HELPED: usize = 8192;
/// Milliseconds for a copy of an expert: one card, or one of two for its half.
const COPY_MS: [f32; 2] = [0.18, 0.17];
/// The default stream.
const STREAM: *mut c_void = std::ptr::null_mut();
const ROW: usize = HC * D * 4;
const PRE: usize = HC * 4;
/// Host memory for a row of a sum that two cards exchange: fp16, a scale, and room up to 16 bytes.
const SUM_ROW: usize = D * 2 + 16;
const ENG: usize = 24 * ENGRAM_ROW;

/// Which positions of a read of `p0..end` each layer needs. `src`: the last KV source; `layers`: layers of the trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub p0: usize,
    pub end: usize,
    pub src: usize,
    pub layers: usize,
}

impl Span {
    /// First position whose window row layer `l` makes: its streams must enter the layer. Behind the last KV source these are the rows
    /// that later layers' rows look back to, and 128 more, so that the last layer too has 256 rows and the conversation can be cut back
    /// as after single windows.
    pub fn keeps(&self, l: usize) -> usize {
        if l < self.src {
            self.p0
        } else {
            self.p0.max(self.end.saturating_sub(WINDOW * (self.layers + 1 - l)))
        }
    }
    /// First position whose streams must leave layer `l`.
    pub fn makes(&self, l: usize) -> usize {
        if l < self.src {
            self.p0
        } else if l + 1 == self.layers {
            self.end - 1
        } else {
            self.keeps(l + 1)
        }
    }
}

/// `range` in pieces of `size` rows, a shorter one first.
pub fn cut(range: Range<usize>, size: usize) -> Vec<Range<usize>> {
    let mut a = range.start;
    let mut v = Vec::new();
    while a < range.end {
        let n = match (range.end - a) % size {
            0 => size,
            n => n,
        };
        v.push(a..a + n);
        a += n;
    }
    v
}

/// The same with borders at even positions, but for the ends: a conversation can stand there.
fn cut_even(range: Range<usize>, size: usize) -> Vec<Range<usize>> {
    let last = size - (range.end + size) % 2;
    if range.len() <= last || size < 2 {
        return cut(range, size);
    }
    let (from, end) = (range.end - last, range.end);
    let mut v = cut(range.start..from, size & !1);
    v.push(from..end);
    v
}

/// Where the slice of the `s` rows from `p` on takes states: at every multiple of [`POINT`] behind `p`, or a little later if the 128
/// window rows before it are not all in the slice.
fn points(p: usize, s: usize) -> impl Iterator<Item = usize> {
    let first = (p + WINDOW).next_multiple_of(2);
    ((p + 1).next_multiple_of(POINT)..=p + s).step_by(POINT).map(move |q| q.max(first)).filter(move |&q| q <= p + s)
}

/// Where the text of position `p` begins, and where the next one does. `texts`: first positions of the texts of a read; empty: it is all one conversation.
fn text_of(texts: &[usize], p: usize) -> (usize, usize) {
    let i = texts.partition_point(|&t| t <= p);
    (if i == 0 { 0 } else { texts[i - 1] }, texts.get(i).copied().unwrap_or(usize::MAX))
}

/// The rows from `from` to `to` in slices of at most `size`, each of one text.
fn slices(texts: &[usize], from: usize, to: usize, size: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut p = from;
    std::iter::from_fn(move || {
        let at = p;
        p = to.min(p + size).min(text_of(texts, p).1);
        (at < to).then(|| (at, p - at))
    })
}

/// Packed compressed rows and index keys of a KV source.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceBytes {
    /// Layer of the source.
    pub layer: usize,
    /// Number of the first compressed row.
    pub first: usize,
    pub rows: Vec<u8>,
    pub keys: Vec<u8>,
}

/// The compressed rows that an index source chose for each row: 512 places, how many are used, and the candidate block bits.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChoiceRows {
    pub idx: Vec<i32>,
    pub cnt: Vec<i32>,
    pub cand: Vec<u32>,
}

/// What the rows of a read leave behind a stage.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadOut {
    /// Streams and pre vectors of the rows from position `from` on that the next stage needs.
    pub from: usize,
    pub h: Streams,
    pub pre: Vec<f32>,
    pub sources: Vec<SourceBytes>,
    pub choice: ChoiceRows,
    /// At the end of the trunk: the last row's output before the final norm.
    pub x: Vec<f32>,
    /// The drafter's taps of the last [`TAP_ROWS`] rows of the read (fewer in a shorter read).
    pub taps: [Vec<f32>; TAPS],
    /// States: position, and the window rows there of the layers before the last KV source, layer after layer.
    pub points: Vec<(usize, Vec<u8>)>,
}

impl ReadOut {
    /// Put what later rows left behind this.
    pub fn append(&mut self, n: ReadOut) {
        if self.h.is_empty() {
            self.from = n.from;
        }
        self.h.append(n.h);
        self.pre.extend(n.pre);
        self.sources.extend(n.sources);
        self.choice.idx.extend(n.choice.idx);
        self.choice.cnt.extend(n.choice.cnt);
        self.choice.cand.extend(n.choice.cand);
        if !n.x.is_empty() {
            self.x = n.x;
        }
        self.taps.iter_mut().zip(n.taps).for_each(|(a, b)| a.extend(b));
        self.points.extend(n.points);
    }
}

/// The end of `stages`' part of a read: `o` is what the layers before them left. Every stage has begun the read.
pub(crate) fn read_on(stages: &mut [Stage], seat: usize, mut o: ReadOut, cancel: &AtomicBool) -> Result<ReadOut, String> {
    for s in stages {
        for c in &o.sources {
            s.put_source(seat, c.view())?;
        }
        crate::log(|| "    sources in place".into());
        if o.pre.is_empty() {
            continue;
        }
        let rows = o.from..o.from + o.pre.len() / HC;
        let (mut sources, taps, mut points) = (std::mem::take(&mut o.sources), std::mem::take(&mut o.taps), std::mem::take(&mut o.points));
        let mut n = s.read_rows(rows, Input::Rows(o), cancel)?;
        n.sources.append(&mut sources); // for the stages after this one
        n.taps.iter_mut().zip(taps).filter(|(n, _)| n.is_empty()).for_each(|(n, o)| *n = o);
        // a state needs the window rows of all layers: those of the layers here go behind those of the layers before
        if s.layers().start < s.last_source() {
            let mut here = std::mem::take(&mut n.points);
            points.retain_mut(|(at, v)| here.iter_mut().find(|h| h.0 == *at).map(|h| v.append(&mut h.1)).is_some());
        }
        n.points = points;
        o = n;
    }
    Ok(o)
}

/// Make ready for [`read_rest`] while the first layers of the read still run in another process. False: it is left to that.
pub(crate) fn read_soon(stages: &mut [Stage], seat: usize, tokens: &[u32]) -> Result<bool, String> {
    let r = stages.iter_mut().try_fold(true, |all, s| Ok(all && s.read_soon(seat, tokens, SLICES[0])?));
    if !matches!(r, Ok(true)) {
        stages.iter_mut().try_for_each(|s| s.read_end(false))?;
    }
    r
}

/// The last layers of a read whose first ones ran in another process and left `o`. None: [`rest_on`] goes on with it, layer by layer.
pub(crate) fn read_rest(stages: &mut [Stage], seat: usize, tokens: &[u32], mut o: ReadOut) -> Result<Option<ReadOut>, String> {
    let r = (|| {
        if !stages.iter().all(|s| s.read_waits(seat, tokens)) {
            let block = SLICES[0].max(o.pre.len() / HC);
            stages.iter_mut().try_for_each(|s| s.read_begin(seat, tokens, block, false).map(|_| ()))?;
        }
        if let [s] = &mut *stages {
            let rows = o.pre.len() / HC;
            if rows > 0 && rows <= s.read_most() {
                std::mem::take(&mut o.sources).iter().try_for_each(|c| s.put_source(seat, c.view()))?;
                s.read_enter(o.from..o.from + rows, Some(o))?;
                return Ok(None);
            }
        }
        read_on(stages, seat, o, &AtomicBool::new(false)).map(Some)
    })();
    if !matches!(r, Ok(None)) {
        stages.iter_mut().try_for_each(|s| s.read_end(r.is_ok()))?;
    }
    r
}

/// The next layer of such a read.
pub(crate) fn rest_on(stages: &mut [Stage]) -> Result<Option<ReadOut>, String> {
    let r = stages[0].read_layer(&AtomicBool::new(false));
    if !matches!(r, Ok(None)) {
        stages[0].read_end(r.is_ok())?;
    }
    r
}

/// What enters the first layer of a stage.
pub enum Input {
    /// The stage starts the trunk: the embedding of the tokens.
    Tokens,
    /// Streams, pre vectors and choice as the stage before left them.
    Rows(ReadOut),
}

/// Seconds per part of the reads, added up.
#[derive(Default, Clone, Copy, Debug)]
pub struct ReadTimes {
    pub embed: f64,
    /// Waiting for Engram table rows.
    pub engram: f64,
    /// From launching a layer's dense half until its experts are launched (the GPU is behind by about one expert half).
    pub layers: f64,
    /// Until the GPU was done and its results were here.
    pub out: f64,
    /// Lending the slots and giving them back.
    pub room: f64,
    pub rows: u64,
    pub blocks: u64,
    /// Experts copied from RAM; of these, those that were copied before their layer had chosen; and the bytes copied, with the experts
    /// that no row wanted.
    pub copied: u64,
    pub ahead: u64,
    pub copied_bytes: u64,
    /// Picks of the rows; of these, those that went to another expert, and those left out (both only with [`Sub::read`]).
    pub picks: u64,
    pub replaced: u64,
    pub left_out: u64,
}

impl ReadTimes {
    pub fn add(&mut self, o: &ReadTimes) {
        self.embed += o.embed;
        self.engram += o.engram;
        self.layers += o.layers;
        self.out += o.out;
        self.room += o.room;
        self.rows += o.rows;
        self.blocks += o.blocks;
        self.copied += o.copied;
        self.ahead += o.ahead;
        self.copied_bytes += o.copied_bytes;
        self.picks += o.picks;
        self.replaced += o.replaced;
        self.left_out += o.left_out;
    }
}

/// The layers of a stage as the reader sees them: the same weights and conversation rows as the graphs use.
pub(crate) struct Reader {
    layers: Vec<ReadLayer>,
    /// KV sources whose rows this stage holds.
    pub(crate) stores: Vec<(usize, Arc<KvSource>)>,
    /// The last KV source, when the next stage starts with it: this stage makes its compressed rows, so that not every row has to go
    /// to the next one.
    next: Option<(ReadLayer, Vec<DevBuf>)>,
    /// The next stage reads KV rows of this source, which it does not make itself (it starts behind the source).
    shared: Option<usize>,
    span: (usize, usize),
    /// Most candidate blocks a choice holds bits for, per compressed row, when the stage has layers that make or obey them.
    cand: Option<(usize, usize)>,
}

// SAFETY: device addresses of tensors and rows that the stage owns as well; the CUDA runtime is thread-safe.
unsafe impl Send for Reader {}

impl Reader {
    /// `gpu`: the stage's layers, which must stay alive as long as the reader; `share`: what of a layer they hold; `stores`: the KV
    /// sources they read.
    pub fn new(host: &Arc<Model>, layers: Range<usize>, share: &dyn Fn(usize) -> Share, gpu: &[LayerGpu], stores: Vec<(usize, Arc<KvSource>)>, topk: usize, cand_blocks: usize) -> Result<Reader, String> {
        let c = &host.cfg;
        let cfg = |l: usize, rows_only: bool| {
            let is_index = c.ix_src.contains(&l) && c.ratios[l] > 0;
            ReadCfg {
                eps: c.eps,
                hc_eps: c.hc_eps,
                route_scale: c.route_scale,
                swiglu_limit: c.swiglu_limit,
                hc_iters: c.hc_iters as i32,
                ratio: c.ratios[l],
                is_source: c.kv_src.contains(&l) && c.ratios[l] > 0,
                is_index,
                cand: if l == c.cand_src { Cand::Make } else if is_index && l > c.cand_src { Cand::Use } else { Cand::None },
                topk,
                cand_blocks,
                cand_block: c.cand_block,
                rows_only,
                share: share(l),
            }
        };
        let mut list = Vec::new();
        for (l, g) in layers.clone().zip(gpu) {
            // SAFETY: the tensors live in `gpu`, which the caller keeps.
            // what the file has and the layer has not loaded would be taken for a thing this model does without
            let mut get = |n: &str| match g.tensor(n) {
                None if host.set.tensor(&format!("blk.{l}.{n}")).is_some() => Err(format!("{n} is in the file, but not on the card")),
                t => Ok(t),
            };
            list.push(unsafe { ReadLayer::new(&cfg(l, false), g.freqs(), &mut get) }.map_err(|e| format!("blk.{l}: {e}"))?);
        }
        let src = c.kv_src.iter().copied().max().ok_or("a model without KV sources")?;
        let mut next = None;
        if layers.end == src {
            if c.ratios[src] != 1 {
                return Err(format!("the last KV source, layer {src}, compresses {} positions into one: not built", c.ratios[src]));
            }
            let mut bufs = vec![DevBuf::from_slice(&host.freqs_comp).map_err(|e| e.to_string())?];
            let freqs = bufs[0].ptr() as *const f32;
            // SAFETY: the buffers are kept next to the layer.
            let l = unsafe {
                ReadLayer::new(&cfg(src, true), freqs, &mut |n| {
                    let Some(t) = host.set.tensor(&format!("blk.{src}.{n}")) else { return Ok(None) };
                    let b = DevBuf::from_slice(&host.set.read_tensor(t).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                    let d = DevTensor { ptr: b.ptr(), fmt: t.ty.id() };
                    bufs.push(b);
                    Ok(Some(d))
                })?
            };
            next = Some((l, bufs));
        }
        let shared = if layers.end < c.n_layers { c.kv_src.iter().copied().filter(|&s| s <= layers.end).max().filter(|&s| s < layers.end && c.ratios[layers.end] > 0) } else { None };
        let cand = layers.clone().any(|l| c.ix_src.contains(&l) && l >= c.cand_src).then_some((cand_blocks, c.cand_block));
        Ok(Reader { layers: list, stores, next, shared, span: (src, c.n_layers), cand })
    }

    /// The last KV source of the trunk.
    pub fn last_source(&self) -> usize {
        self.span.0
    }

    fn store(&self, l: usize) -> Option<&(usize, Arc<KvSource>)> {
        self.stores.iter().filter(|s| s.0 <= l).max_by_key(|s| s.0)
    }
}

/// Table rows of one Engram layer for the positions to come, read while the GPU works on the ones before.
struct Ahead {
    rows: Receiver<Result<Vec<u8>, String>>,
    /// Rows that are here and not used yet.
    here: Vec<u8>,
    /// The thread that reads has the other one: it ends when it is alone.
    _wanted: Arc<()>,
}

impl Ahead {
    /// For each Engram layer number of `which`, the rows of the blocks of a read in order, each block in one piece: putting it together takes 0.1 s for
    /// 32,768 positions. The SSD first serves the layer that comes first: the next one waits until that one has the rows of the first block.
    fn start(host: &Arc<Model>, table: &Arc<RowReader>, which: &[usize], tokens: &Arc<Vec<u32>>, texts: &Arc<Vec<usize>>, blocks: &[Range<usize>]) -> Result<Vec<Ahead>, String> {
        const POSITIONS: usize = 1024;
        let mut gate: Option<Receiver<()>> = None;
        let mut start = |li: usize| {
            let (tx, rows) = sync_channel(1);
            let (open, next) = sync_channel::<()>(0);
            let before = gate.replace(next);
            let (host, table, tokens, texts, blocks) = (host.clone(), table.clone(), tokens.clone(), texts.clone(), blocks.to_vec());
            let _wanted = Arc::new(());
            let wanted = _wanted.clone();
            std::thread::Builder::new()
                .name("engram-rows".into())
                .spawn(move || {
                    before.map(|g| g.recv()); // an error: the layer before has dropped its end
                    let mut open = Some(open);
                    for b in blocks {
                        let mut all = Vec::with_capacity(b.len() * ENG);
                        let r = b.clone().step_by(POSITIONS).try_for_each(|a| {
                            let rows = |p: usize| {
                                let text = text_of(&texts, p).0;
                                host.hash.rows(li, &tokens[text..], p - text)
                            };
                            let some: Vec<_> = (a..(a + POSITIONS).min(b.end)).flat_map(rows).collect();
                            all.extend(table.start_bulk(&some).and_then(|t| table.wait(t)).map_err(|e| e.to_string())?);
                            if Arc::strong_count(&wanted) == 1 { Err(String::new()) } else { Ok(()) }
                        });
                        open = None;
                        let bad = r.is_err();
                        if tx.send(r.map(|_| all)).is_err() || bad {
                            return; // the read has ended, or it will now
                        }
                    }
                    drop(open);
                })
                .map_err(|e| e.to_string())?;
            Ok(Ahead { rows, here: Vec::new(), _wanted })
        };
        which.iter().map(|&li| start(li)).collect()
    }

    /// The rows of the next `n` positions.
    fn take(&mut self, n: usize) -> Result<Vec<u8>, String> {
        while self.here.len() < n * ENG {
            let r = self.rows.recv().map_err(|_| "read: more Engram rows wanted than the read has")??;
            if self.here.is_empty() {
                self.here = r;
            } else {
                self.here.extend(r);
            }
        }
        let rest = self.here.split_off(n * ENG);
        Ok(std::mem::replace(&mut self.here, rest))
    }
}

/// What [`embedding`] gives for the blocks of a read, each made while the one before it runs.
struct Entries(Receiver<(Range<usize>, Result<(Vec<f32>, Vec<u32>), String>)>);

impl Entries {
    fn start(host: &Arc<Model>, tokens: &Arc<Vec<u32>>, blocks: &[Range<usize>]) -> Result<Entries, String> {
        let (tx, rx) = sync_channel(0);
        let (host, tokens, blocks) = (host.clone(), tokens.clone(), blocks.to_vec());
        std::thread::Builder::new()
            .name("embedding".into())
            .spawn(move || {
                for b in blocks {
                    let e = embedding(&host, &tokens[b.clone()], b.start, &[]);
                    if tx.send((b, e)).is_err() {
                        return; // the read has ended
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Entries(rx))
    }

    /// None: the read goes on in other blocks than it began with.
    fn take(&self, b: &Range<usize>) -> Option<Result<(Vec<f32>, Vec<u32>), String>> {
        self.0.recv().ok().filter(|e| e.0 == *b).map(|e| e.1)
    }
}

/// Where the parts of the work memory lie.
#[derive(Clone, Copy)]
struct Room {
    h: *mut c_void,
    pre: *mut c_void,
    eng: *mut c_void,
    choice: Option<Choice>,
    /// Compressed rows and keys for the next stage.
    rows: *mut c_void,
    keys: *mut c_void,
    /// Window rows of the states in a block: state after state, layer after layer.
    points: *mut c_void,
    /// A byte per row: 1 = of a picture. None: the read has no picture.
    pictures: Option<*mut c_void>,
}

/// The work memory of a read on one card.
struct Side {
    ws: ReadWs,
    moe: ReadMoe,
    at: Room,
    /// The card's own memory for reads, when there were no slots to lend.
    own: Option<DevBuf>,
    /// Sums the card has shared with the other one.
    sums: usize,
}

/// A read in progress.
pub(crate) struct Job {
    seat: usize,
    span: Span,
    /// First positions of its texts, if it is several.
    texts: Arc<Vec<usize>>,
    /// Most rows of a block and of a slice.
    block: usize,
    slice: usize,
    /// One per card.
    sides: Vec<Side>,
    meet: Option<Meet>,
    /// The memory comes from expert slots.
    lent: bool,
    /// One per Engram layer of the stage.
    engram: Vec<Ahead>,
    /// For a read of several blocks from the start of the trunk, without pictures.
    entries: Option<Entries>,
    /// Layers whose window rows belong to a state on the way: those before the last KV source, or none.
    pointed: usize,
    /// The block that goes through the layers one by one ([`Stage::read_layer`]).
    going: Option<Going>,
    /// A layer has run, or tried to: rows of the seat may be overwritten.
    begun: bool,
    /// Kernels of the read may still be running, which look at experts in VRAM.
    pub(crate) running: bool,
}

/// A block between two layers.
struct Going {
    b: Range<usize>,
    input: Option<ReadOut>,
    /// Stage index of the layer that is next.
    next: usize,
    ran: Ran,
    out: ReadOut,
}

// SAFETY: as for the reader; a side belongs to one thread at a time.
unsafe impl Send for Side {}

/// Where the threads of two cards add up the parts of a sum.
struct Meet {
    /// Page-locked, for each card two places of `rows` x D fp16 with a scale per row, which it fills in turn: it comes back to a place only
    /// after the other card has waited for the work that reads it.
    mem: Arc<Locked>,
    rows: usize,
    state: Mutex<Met>,
    came: Condvar,
}

#[derive(Default)]
struct Met {
    /// Visits of both threads together.
    visits: usize,
    /// What each card brought to its last two visits.
    words: [[u64; 2]; 2],
    failed: bool,
}

/// What a card's thread says when the other one has failed.
const APART: &str = "read: the other card has stopped";

impl Meet {
    /// Wait until the other card's thread is here for the `nth` time too. Returns the word it brought.
    fn wait(&self, k: usize, nth: usize, word: u64) -> Result<u64, String> {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        s.words[k][nth % 2] = word;
        s.visits += 1;
        self.came.notify_all();
        let s = self.came.wait_while(s, |s| !s.failed && s.visits < 2 * (nth + 1)).unwrap_or_else(PoisonError::into_inner);
        if s.failed {
            return Err(APART.into());
        }
        Ok(s.words[1 - k][nth % 2])
    }

    /// Run a card's thread; if it fails or panics, the other one stops waiting.
    fn attend<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        struct Leave<'a>(&'a Meet, bool);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.state.lock().unwrap_or_else(PoisonError::into_inner).failed = true;
                    self.0.came.notify_all();
                }
            }
        }
        let mut l = Leave(self, false);
        let r = f();
        l.1 = r.is_ok();
        r
    }

    /// Add the other card's part of a sum to card `k`'s, the `rows` x D f32 at `y`. Both must bring the same `word`.
    ///
    /// # Safety
    /// `y` holds that much; everything that writes it is launched.
    unsafe fn add(&self, k: usize, j: &mut Side, y: *mut c_void, rows: usize, word: u64) -> Result<(), String> {
        if rows > self.rows {
            return Err(format!("read: a sum of {rows} rows, room for {}", self.rows));
        }
        // values, then the scales of the rows
        let place = |card: usize| self.mem.0.ptr().wrapping_add((2 * card + j.sums % 2) * self.rows * SUM_ROW).cast::<u16>();
        let scale = |card: usize| place(card).wrapping_add(self.rows * D).cast::<f32>();
        j.ws.sum_out(y, place(k), scale(k), rows, STREAM)?;
        read::wait(STREAM)?; // not for the experts that are being copied for the next layer
        if self.wait(k, j.sums, word)? != word {
            return Err("read: the two cards have different rows for their experts".into());
        }
        j.ws.sum_in(place(1 - k), scale(1 - k), y, rows, STREAM)?;
        j.sums += 1;
        Ok(())
    }
}

/// What the first card's thread tells the second one's.
enum Told {
    Engram(Arc<Vec<u8>>),
    /// Of the layer and of the one after it.
    Experts(Places, Option<Places>),
    /// The experts that the CPU computes for both cards.
    Taken(Vec<u8>),
}
// SAFETY: addresses in memory of the experts' cache, which holds still during a layer.
unsafe impl Send for Told {}

/// Who does what needs to be done once: the thread of the first card.
enum Role<'a> {
    First(First<'a>),
    Second(Receiver<Told>),
}

struct First<'a> {
    experts: &'a mut Experts,
    lane: &'a Arc<Mutex<Lane>>,
    helper: &'a mut Helper,
    engram: std::slice::IterMut<'a, Ahead>,
    cancel: &'a AtomicBool,
    out: &'a mut ReadOut,
    second: Option<Sender<Told>>,
}

impl First<'_> {
    fn tell(&self, t: impl FnOnce() -> Told) {
        // the second thread is gone: the next sum says so
        let _ = self.second.as_ref().map(|s| s.send(t()));
    }
}

impl Role<'_> {
    /// Table rows of the next Engram layer for the `n` positions of the block.
    fn engram(&mut self, n: usize) -> Result<Arc<Vec<u8>>, String> {
        match self {
            Role::First(f) => {
                let e = Arc::new(f.engram.next().ok_or("read: no Engram rows")?.take(n)?);
                f.tell(|| Told::Engram(e.clone()));
                Ok(e)
            }
            Role::Second(told) => match told.recv() {
                Ok(Told::Engram(e)) => Ok(e),
                _ => Err(APART.into()),
            },
        }
    }

    /// Where the experts of the stage's layer `i` lie for this card, and those of layer `i + 1` if there is one. `picks`: the experts
    /// that the rows picked.
    fn places(&mut self, i: usize, last: bool, picks: impl FnOnce() -> Result<Vec<u16>, String>) -> Result<(Places, Option<Places>), String> {
        match self {
            Role::First(f) => {
                let mut used = vec![false; NEXPERTS];
                if !f.experts.at_hand(i) {
                    picks()?.iter().for_each(|&e| used[(e as usize).min(NEXPERTS - 1)] = true);
                }
                let mut p = f.experts.places(i, &|e| used[e])?;
                // experts that are only in the files stay out: nobody has asked for them yet
                let mut n = if last { Vec::new() } else { f.experts.places(i + 1, &|_| false)? };
                if p.len() > 1 {
                    let second = (p.remove(1), (!last).then(|| n.remove(1)));
                    f.tell(|| Told::Experts(second.0, second.1));
                }
                Ok((p.remove(0), n.pop()))
            }
            Role::Second(told) => match told.recv() {
                Ok(Told::Experts(p, n)) => Ok((p, n)),
                _ => Err(APART.into()),
            },
        }
    }
}

/// One block of a read, the same for every card.
struct Pass<'a> {
    layers: Range<usize>,
    b: Range<usize>,
    /// First row of the input.
    first: usize,
    input: &'a Input,
    /// For the start of the trunk: embedding rows, and which of them each token has.
    start: Option<(Vec<f32>, Vec<u32>)>,
    /// By row: is it one of a picture?
    pictures: Vec<u8>,
    seat: usize,
    span: Span,
    texts: Arc<Vec<usize>>,
    /// Where all rows leave the taps, and the first one of the block.
    left: Option<(Arc<Taken>, usize)>,
    slice: usize,
    pointed: usize,
    /// For each card the hidden units of an expert, by layer.
    units: Vec<Vec<usize>>,
    formats: Vec<[u32; 3]>,
    meet: Option<&'a Meet>,
    maker: Option<(Arc<Maker>, Arc<Model>)>,
    sub: Sub,
}

/// What a card's thread reports.
#[derive(Default)]
struct Ran {
    /// First row that has a choice of compressed rows.
    choice_from: usize,
    embed: f64,
    engram: f64,
    layers: f64,
    copied: u64,
    ahead: u64,
    copied_bytes: u64,
    picks: u64,
    replaced: u64,
    left_out: u64,
}

impl Pass<'_> {
    fn slices(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        slices(&self.texts, from, to, self.slice)
    }

    /// Bring the block to the first layer. Returns the first row that comes with a choice.
    ///
    /// # Safety
    /// The side has room for the block.
    unsafe fn enter(&self, j: &Side) -> Result<usize, String> {
        let (a, z) = (self.b.start, self.b.end);
        let i = match self.input {
            Input::Rows(i) => i,
            Input::Tokens => {
                let (e, which) = self.start.as_ref().ok_or("read: no embedding rows")?;
                let (x, w) = (j.ws.val(Val::XFfn).0, j.ws.val(Val::Picks).0);
                read::put(x, e)?;
                read::put(w, which)?;
                read::embed(x, w as _, j.at.h, j.at.pre, z - a, STREAM)?;
                return Ok(z);
            }
        };
        let r = a - self.first..z - self.first;
        for (p, rows, at) in i.h.over(r.clone()) {
            if !p.locked() {
                return Err("read: no page-locked memory for the rows of the stage before".into());
            }
            let (v, s) = p.at(rows.start);
            read::rows_in(v, s, row(j.at.h, at, ROW), rows.len(), STREAM)?;
        }
        read::put(j.at.pre, &i.pre[r.start * HC..r.end * HC])?;
        let Some(c) = j.at.choice.as_ref().filter(|_| !i.choice.cnt.is_empty()) else { return Ok(z) };
        let w = c.cand_words;
        if i.choice.cnt.len() < r.end || i.choice.idx.len() < r.end * TOPK || i.choice.cand.len() < r.end * w {
            return Err("read: the choice of the stage before is too short".into());
        }
        read::put(c.idx, &i.choice.idx[r.start * TOPK..r.end * TOPK])?;
        read::put(c.cnt, &i.choice.cnt[r.clone()])?;
        read::put(c.cand, &i.choice.cand[r.start * w..r.end * w])?;
        Ok(a)
    }

    /// The block through the layers `which` (stage indices) on card `k`, whose device is the current one. `ran`: of the layers before.
    fn run(&self, k: usize, card: &mut Card, j: &mut Side, mut role: Role, which: Range<usize>, ran: &mut Ran) -> Result<(), String> {
        let (a, z, span) = (self.b.start, self.b.end, self.span);
        let n = z - a;
        // SAFETY of all calls below: the addresses are parts of the side's memory with room for `block` rows, or rows of the seat; the
        // work runs in order on the default stream, and the calls that bring results to the host wait for it.
        if which.start == 0 {
            let t0 = Instant::now();
            ran.choice_from = unsafe {
                if let Some(p) = j.at.pictures {
                    read::put(p, &self.pictures)?;
                }
                self.enter(j)?
            };
            ran.embed += t0.elapsed().as_secs_f64();
            crate::log(|| format!("    card {k}: {n} rows in the first layer"));
        }
        let t1 = Instant::now();
        let mut waited = 0.0;
        for i in which {
            let l = self.layers.start + i;
            if let Role::First(f) = &mut role {
                if f.cancel.load(SeqCst) {
                    return Err(CANCELLED.into());
                }
                let p = a.max(span.end.saturating_sub(TAP_ROWS)).min(z);
                let tap = TAPPED.iter().position(|&t| t == l);
                if let (Some(tap), Some((left, at))) = (tap, &self.left) {
                    let (x, (v, s)) = (j.ws.val(Val::XFfn).0, left.at(tap, *at));
                    unsafe {
                        read::tap(j.at.h, x, n, STREAM)?;
                        j.ws.sum_out(x, v, s, n, STREAM)?;
                    }
                }
                if let Some(tap) = tap.filter(|_| p < z) {
                    let x = j.ws.val(Val::XFfn).0;
                    f.out.taps[tap] = vec![0.0; (z - p) * D];
                    unsafe {
                        read::tap(row(j.at.h, p - a, ROW), x, z - p, STREAM)?;
                        read::get(x, &mut f.out.taps[tap])?;
                    }
                }
            }
            let layer = &card.reader.layers[i];
            let engram = layer.has_engram();
            if engram {
                let t = Instant::now();
                let e = role.engram(n)?;
                waited += t.elapsed().as_secs_f64();
                unsafe { read::put(j.at.eng, &e)? };
            }
            let ring = card.ring(i, self.seat)?;
            let ratio = layer.cfg.ratio;
            let src = if ratio > 0 { card.reader.store(l).map(|s| s.1.at(self.seat)) } else { None };
            let src = |p: usize| src.map(|s| s.from_row(text_of(&self.texts, p).0 / ratio));
            let at = j.at;
            let sl = |p: usize, s: usize| Slice {
                h: row(at.h, p - a, ROW),
                pre: row(at.pre, p - a, PRE),
                engram: if engram { row(at.eng, p - a, ENG) } else { std::ptr::null() },
                picture: at.pictures.map_or(std::ptr::null(), |f| row(f, p - a, 1) as _),
                s,
                p0: p - text_of(&self.texts, p).0,
                at: p - a,
            };
            let (keeps, makes) = (span.keeps(l).clamp(a, z), span.makes(l).clamp(a, z));
            unsafe {
                if l == span.src {
                    for (p, s) in self.slices(a, keeps) {
                        j.ws.rows_only(layer, std::ptr::null_mut(), src(p).as_ref(), &sl(p, s), STREAM)?;
                    }
                }
                for (p, s) in self.slices(keeps, makes) {
                    j.ws.rows_only(layer, ring, src(p).as_ref(), &sl(p, s), STREAM)?;
                }
                if makes == z {
                    continue;
                }
                if let Some((m, _)) = &self.maker {
                    m.begin(l, &j.ws)?;
                }
                for (p, s) in self.slices(makes, z) {
                    let (src, c) = (src(p), at.choice.map(|c| c.from_row(p - a)).filter(|_| ratio > 0));
                    match self.meet {
                        None => j.ws.part_a(layer, ring, src.as_ref(), c.as_ref(), &sl(p, s), STREAM)?,
                        Some(m) => {
                            j.ws.attention(layer, ring, src.as_ref(), c.as_ref(), &sl(p, s), STREAM)?;
                            let y = j.ws.val(Val::AttnOut).0;
                            m.add(k, j, y, s, l as u64)?;
                            j.ws.ffn(layer, ring, src.as_ref(), c.as_ref(), &sl(p, s), STREAM)?;
                        }
                    }
                    if i < self.pointed && k == 0 {
                        for q in points(p, s) {
                            let nth = (q / POINT - a / POINT - 1) * self.pointed + i;
                            let from = row(j.ws.val(Val::KvNew).0, q - WINDOW - p, Fmt::Fp8.row_bytes());
                            read::copy(row(at.points, nth, WINDOW * Fmt::Fp8.row_bytes()), from, WINDOW * Fmt::Fp8.row_bytes(), STREAM)?;
                        }
                    }
                }
                if layer.cfg.is_index {
                    ran.choice_from = makes;
                }
                let s = z - makes;
                // the experts of the next layer that its rows of this block will probably pick
                let next = card.reader.layers.get(i + 1);
                let wanted = span.makes(l + 1).clamp(a, z);
                let mut count = std::ptr::null();
                if let Some(n) = next.filter(|_| wanted < z) {
                    for (p, s) in self.slices(wanted, z) {
                        count = j.ws.guess(n, &sl(p, s), p > wanted, STREAM)?;
                    }
                }
                let val = |v: Val, p: usize, bytes: usize| row(j.ws.val(v).0, p - a, bytes);
                let picks = val(Val::Picks, makes, KE * 2);
                let ((host, vram), after) = role.places(i, next.is_none(), || {
                    let mut p = vec![0u16; s * KE];
                    read::get(picks, &mut p)?;
                    Ok(p)
                })?;
                let io = MoeIo { x: val(Val::XFfn, makes, D * 4) as _, picks: picks as _, weights: val(Val::Rw, makes, KE * 4) as _, y: val(Val::Moe, makes, D * 4) as _, s, stream: STREAM };
                j.moe.format(self.formats[i], self.units[k][i]).map_err(|e| e.to_string())?;
                let next = after.as_ref().filter(|_| !count.is_null()).map(|(host, resident)| Next {
                    host,
                    resident,
                    count,
                    format: self.formats[i + 1],
                    units: self.units[k][i + 1],
                    most: AHEAD[self.units.len() - 1].0 + (z - wanted) / AHEAD[self.units.len() - 1].1,
                });
                let few = (self.sub.read > 0.0).then(|| Few {
                    behind: val(Val::Behind, makes, BEHIND * 2) as _,
                    scores: val(Val::Scores, makes, (KE + BEHIND) * 4) as _,
                    rho: self.sub.rho,
                    skip: self.sub.skip,
                    share: self.sub.read,
                });
                let mut run = |help: Option<Helped>| j.moe.run_on(&io, &host, &vram, next.as_ref(), few.as_ref(), help);
                let st = match &mut role {
                    _ if s > HELPED => run(None),
                    Role::First(f) => {
                        let second = &f.second;
                        let tell = |take: &[u8]| {
                            let _ = second.as_ref().map(|s| s.send(Told::Taken(take.to_vec())));
                        };
                        let Helper { desk, room } = &mut *f.helper;
                        let mut cpu = ByCpu { experts: f.experts, l: i, desk, room: room.rows(), lane: f.lane, copy_ms: COPY_MS[self.units.len() - 1], tell: &tell };
                        run(Some(Helped { help: &mut cpu, room: Some(room) }))
                    }
                    Role::Second(told) => {
                        let hear = || match told.recv() {
                            Ok(Told::Taken(t)) => Ok(t),
                            _ => Err(APART.to_string()),
                        };
                        run(Some(Helped { help: &mut help::Told(&hear), room: None }))
                    }
                };
                let st = st.map_err(|e| format!("blk.{l}: {e}"))?;
                ran.ahead += st.ahead as u64;
                crate::log(|| format!("    card {k}: layer {l}, {s} rows, {} experts, {} copied, {} of them ahead, {} in vain, {} GEMV, {} by the CPU", st.experts, st.streamed, st.ahead, st.wasted, st.gemv_experts, st.helped));
                ran.copied += st.streamed as u64;
                ran.copied_bytes += st.copied_bytes;
                ran.picks += (s * KE) as u64;
                ran.replaced += st.replaced as u64;
                ran.left_out += st.left_out as u64;
                if let Role::First(f) = &mut role {
                    f.experts.count_read(i, &j.moe.rows, span.end - makes, span.end - z);
                }
                for (p, s) in self.slices(makes, z) {
                    if let Some(m) = self.meet {
                        let y = row(j.ws.val(Val::Moe).0, p - a, D * 4);
                        // the picks come from sums that both cards have: rows per expert must agree
                        let same = j.moe.rows.iter().chain([&st.experts, &st.replaced, &st.left_out]);
                        let word = same.fold(l as u64, |h, &r| (h ^ r as u64).wrapping_mul(0x100_0000_01b3));
                        m.add(k, j, y, s, word)?;
                    }
                    j.ws.part_b(layer, &sl(p, s), STREAM)?;
                }
                if let Some((m, host)) = &self.maker {
                    m.end(host, l, &j.ws)?;
                }
            }
        }
        ran.engram += waited;
        ran.layers += t1.elapsed().as_secs_f64() - waited;
        Ok(())
    }
}

/// Parts of the work memory of a read.
const PARTS: usize = 10;

/// Address `n` rows of `bytes` behind `p`.
fn row(p: *mut c_void, n: usize, bytes: usize) -> *mut c_void {
    (p as *mut u8).wrapping_add(n * bytes) as *mut c_void
}

impl Stage {
    /// `every`: every row goes through every layer.
    fn span(&self, p0: usize, end: usize, every: bool) -> Span {
        let (src, layers) = self.cards[0].reader.span;
        Span { p0, end, src: if every { layers } else { src }, layers }
    }

    /// Start to read `tokens` at the next positions of a seat, in blocks of at most `block` rows. Until [`Stage::read_end`] no window of
    /// this seat may run. Returns the rows that enter this stage in blocks; [`Stage::read_rows`] takes them in order, best cut like this.
    /// `points`: take states on the way.
    pub fn read_begin(&mut self, seat: usize, tokens: &[u32], block: usize, points: bool) -> Result<Vec<Range<usize>>, String> {
        self.begin(seat, tokens, block, points, false).map(Option::unwrap_or_default)
    }

    /// The same before the rows from the stage before are there, which takes from 70 ms to minutes. Windows of other seats run in that time, so the slots of the
    /// experts stay as they are: the work memory is the cards' own, and is made now if there is none. False: nothing is done, because a loan will do.
    fn read_soon(&mut self, seat: usize, tokens: &[u32], block: usize) -> Result<bool, String> {
        self.begin(seat, tokens, block, false, true).map(|cuts| cuts.is_some())
    }

    /// Has [`Stage::read_soon`] made ready for a read of these tokens, and nothing has come of it yet?
    fn read_waits(&self, seat: usize, tokens: &[u32]) -> bool {
        self.job.as_ref().is_some_and(|j| j.seat == seat && !j.begun && j.going.is_none() && self.seats[seat].tokens.get(j.span.p0..) == Some(tokens))
    }

    /// `soon`: as [`Stage::read_soon`], which gets None if nothing is done.
    fn begin(&mut self, seat: usize, tokens: &[u32], block: usize, points: bool, soon: bool) -> Result<Option<Vec<Range<usize>>>, String> {
        let texts = Arc::new(std::mem::take(&mut self.texts));
        let every = self.maker.is_some() || !texts.is_empty();
        let s = self.seats.get(seat).ok_or("no such seat")?;
        let (p0, end) = (s.pos, s.pos + tokens.len());
        if self.job.is_some() || tokens.is_empty() || block == 0 {
            return Err("one read at a time, of at least one row".into());
        }
        // two positions share a compressed row in some layers
        if texts.first().is_some_and(|&t| t != p0) || texts.windows(2).any(|t| t[0] >= t[1]) || texts.iter().any(|t| t % 2 == 1 || *t >= end) {
            return Err("the texts of a read begin at even positions, the first one where the read does".into());
        }
        if end > self.max_pos {
            return Err(format!("context full: position {end} of {}", self.max_pos));
        }
        let t0 = Instant::now();
        let span = self.span(p0, end, every);
        let src = span.src;
        self.left = None;
        if !texts.is_empty() && self.layers.end == span.layers {
            if self.layers.start > TAPPED[0] {
                return Err("a read of whole texts wants all taps from one stage".into());
            }
            self.left = Some(Arc::new(Taken::new(tokens.len())?));
        }
        // the rows that a layer makes look back 127 positions: to rows from before the read, or to ones the read itself keeps
        if self.layers.end > src && !s.sees(span.makes(self.layers.start.max(src))) {
            return Err(format!("a read of {} rows is too short for the state at position {p0}: window rows are missing", tokens.len()));
        }
        let reader = &self.cards[0].reader;
        let first = span.keeps(self.layers.start);
        let pointed = if points { self.layers.clone().filter(|&l| l < src).count() } else { 0 };
        let c = self.host.cfg.clone();
        // compressed rows of the longest source in a conversation up to `end`, and the candidate blocks it can have
        let rows = |end: usize| {
            let comp = self.layers.clone().filter(|&l| c.ratios[l] > 0).map(|l| end / c.ratios[l]).max();
            match (reader.cand, comp) {
                (Some((most, size)), Some(n)) if n > most * size => (comp, n.div_ceil(size)),
                _ => (comp, 0),
            }
        };
        let (comp, blocks) = rows(end);
        // the last stage makes its room for the end of the longest conversation
        let any = if self.layers.end > src { Span { p0: 0, end: self.max_pos, ..span } } else { span };
        let longest = rows(any.end);
        let engram: Vec<usize> = c.engram_layers.iter().enumerate().filter(|(_, l)| self.layers.contains(l)).map(|x| x.0).collect();
        let (f, slot) = (self.experts.formats(0), self.experts.slot_bytes());
        let units = (0..self.cards.len()).flat_map(|k| (0..self.layers.len()).map(move |i| (k, i))).map(|(k, i)| self.experts.units(k, i)).max().unwrap_or(0);
        let landing = if end - first < FEW_ROWS { LANDING[0] } else { LANDING[self.cards.len() - 1] };
        let (bytes, plain) = (self.sub.bytes, MoeCfg::new(f[0], f[1], f[2], 16));
        let few = if bytes { BYTES_FROM } else { plain.gemv_max_rows };
        let moe_cfg = |b: usize, slots: i32| MoeCfg { swiglu_limit: c.swiglu_limit, units: units as i32, slot_bytes: slot as u64, slots, q8: bytes as i32, gemv_max_rows: few, ..MoeCfg::new(f[0], f[1], f[2], b.max(16)) };
        let has_next = reader.next.is_some();
        let picture = tokens.iter().any(|&t| Some(t) == self.host.hash.picture);
        let parts = |b: usize, s: usize, g: i32, (comp, blocks): (Option<usize>, usize)| -> [usize; PARTS] {
            [
                b * ROW,
                b * PRE,
                if engram.is_empty() { 0 } else { b * ENG },
                if comp.is_some() { Choice::need(b, blocks) } else { 0 },
                if has_next { b * Fmt::Fp4.row_bytes() } else { 0 },
                if has_next { b * Fmt::Fp4p.row_bytes() } else { 0 },
                (b / POINT + 1) * pointed * WINDOW * Fmt::Fp8.row_bytes(),
                ReadWs::need(s, b, comp.unwrap_or(0)),
                ReadMoe::need(&moe_cfg(b, g)),
                if picture { b } else { 0 },
            ]
            .map(|n| n.next_multiple_of(4096))
        };
        self.rest();
        // (room for the row before an odd position too, or the first row would be a block of its own: [`cut_even`])
        let mut most = block.min(end - first + first % 2);
        let sizes = |b: usize| (b, b.min(SLICES[2]), LANDING[0]);
        let bytes = |(b, s, g): (usize, usize, i32)| parts(b, s, g, (comp, blocks)).iter().sum::<usize>();
        // Where some experts are only in the files, every block brings those anew, 9 MB each: a block should have many rows. A loan would be small, because only a tenth
        // of the slots can be lent (`Experts::new`).
        if !soon && self.layers.start < src && self.maker.is_none() && self.experts.any_in_files() {
            let all = |b: usize| {
                let (b, s, g) = sizes(b);
                parts(b, s, g, longest).iter().sum::<usize>()
            };
            let rows = block.min(self.max_pos);
            // one that a read has made just for its own few rows, when neither this one nor a loan was to be had, does not stay
            let least = all(1024.min(rows));
            self.cards.iter_mut().for_each(|c| c.room = c.room.take().filter(|r| r.len() >= least));
            let room = self.own_room(rows, all)?;
            if room > 0 && bytes(sizes(most)) > room {
                let (mut fits, mut over) = (1, most);
                while over - fits > 1 {
                    let m = (fits + over) / 2;
                    *if bytes(sizes(m)) <= room { &mut fits } else { &mut over } = m;
                }
                most = fits;
            }
        }
        let whole = sizes(most);
        // Memory of their own that the cards have kept from an earlier read is worth more than a loan: where host memory cannot hold every expert, some 250 of them
        // have to be written back before each loan (43 to 53 ms on the worker), and the slots that can be lent then do not even lie together.
        let kept = self.cards.iter().all(|c| c.room.as_ref().is_some_and(|r| r.len() >= bytes(whole)));
        if soon && !kept && self.experts.all_home() {
            return Ok(None);
        }
        let lend = !soon && !kept;
        // the largest block and slice that fit the slots which can be lent, but never more than half of the VRAM for experts
        let mut free = if lend { self.experts.lendable()?.min(self.experts.vram_bytes() / 2) } else { 0 };
        if every {
            free = 0; // the block gets memory of its own then, and stays in one piece: the maker of matrices needs that, and other blocks follow this one
        }
        let mut size = None;
        let mut b = most;
        while free > 0 && size.is_none() && b >= most.min(SLICES[4]) {
            // a block in one piece is worth more than room for experts of the next layer, and that more than slices of over 1,024 rows
            let fits = |s: usize, g: i32| bytes((b, s, g)) <= free;
            let way = |least: usize| (LANDING[0] / 2..=landing).rev().step_by(16).flat_map(move |g| SLICES.into_iter().filter(move |&s| s >= least).map(move |s| (s.min(b), g)));
            size = way(1024).chain(way(0)).find(|&(s, g)| fits(s, g)).map(|(s, g)| (b, s, g));
            if b == 1 {
                break;
            }
            b = b.div_ceil(2);
        }
        let lent = size.is_some();
        let (mems, (b, s, g)) = match size {
            Some(size) => (self.experts.lend(bytes(size))?, size),
            None => (vec![std::ptr::null_mut(); self.cards.len()], whole),
        };
        crate::log(|| {
            let (need, free) = (bytes((b, s, g)) as f64 / 1e6, free as f64 / 1e6);
            let from = match (lent, lend) {
                (true, _) => format!("{need:.0} of {free:.0} MB a card lent"),
                (_, true) => format!("{need:.0} MB a card of its own, {free:.0} could be lent"),
                _ => format!("{need:.0} MB a card of its own"),
            };
            format!("  blocks of {b} rows, slices of {s}, landing area of {g} experts; {from}")
        });
        if lend {
            self.set_table()?; // also when nothing was lent: experts have come
        }
        let n = parts(b, s, g, (comp, blocks));
        let need: usize = n.iter().sum();
        // room for the end of any prompt, with pictures or without, so that it need not grow: that takes 0.3 s, in which the worker answers nobody
        // (one row more for those that begin at an odd position)
        let ends = any.end - any.keeps(src) + 1;
        let largest = need.max(parts(ends, SLICES[2], LANDING[0], longest).iter().sum::<usize>() + ends.next_multiple_of(4096));
        let mut rooms: Vec<Option<DevBuf>> = if lent { Vec::new() } else { self.cards.iter_mut().map(|c| c.room.take()).collect() };
        let mut side = |(k, mem): (usize, *mut c_void)| -> Result<Side, String> {
            self.card(k)?;
            let mut own = rooms.get_mut(k).and_then(Option::take).filter(|m| m.len() >= need);
            if !lent && own.is_none() {
                let t = Instant::now();
                let m = DevBuf::new(largest).or_else(|_| DevBuf::new(need)).map_err(|e| format!("no room for a read of {most} rows: {e}"))?;
                crate::log(|| format!("    card {k}: {:.0} MB made in {:.3} ms", m.len() as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3));
                own = Some(m);
            }
            let mut at = [own.as_ref().map_or(mem, |m| m.ptr()); PARTS];
            for i in 1..PARTS {
                at[i] = row(at[i - 1], 1, n[i - 1]);
            }
            // SAFETY: the parts do not overlap and lie in memory nobody else uses until read_end.
            let (choice, ws, moe) = unsafe { (comp.map(|_| Choice::at(at[3], b, blocks)), ReadWs::at(at[7], n[7], s, b, comp.unwrap_or(0))?, ReadMoe::at(at[8], n[8], &moe_cfg(b, g)).map_err(|e| e.to_string())?) };
            Ok(Side { ws, moe, at: Room { h: at[0], pre: at[1], eng: at[2], choice, rows: at[4], keys: at[5], points: at[6], pictures: picture.then_some(at[9]) }, own, sums: 0 })
        };
        let made = mems.into_iter().enumerate().map(&mut side).collect::<Result<Vec<_>, _>>().and_then(|sides| {
            let meet = if sides.len() > 1 { Some(self.meet(s)?) } else { None };
            Ok((sides, meet))
        });
        self.card(0)?;
        let (sides, meet) = match made {
            Ok(m) => m,
            Err(e) => {
                if lent {
                    self.experts.take_back()?;
                    self.set_table()?;
                }
                return Err(e);
            }
        };
        let cuts = cut_even(first..end, b);
        let st = &mut self.seats[seat];
        st.tokens.extend_from_slice(tokens);
        let several = cuts.len() > 1 && self.layers.start == 0 && self.pictures.is_empty();
        let all = Arc::new(if several || !engram.is_empty() { st.tokens.clone() } else { Vec::new() });
        let engram = match &self.engram {
            Some(t) if !engram.is_empty() => Ahead::start(&self.host, t, &engram, &all, &texts, &cuts)?,
            _ => Vec::new(),
        };
        let entries = several.then(|| Entries::start(&self.host, &all, &cuts)).transpose()?;
        self.job = Some(Job { seat, span, texts, block: b, slice: s, sides, meet, lent, engram, entries, pointed, going: None, begun: false, running: false });
        self.read_times.room += t0.elapsed().as_secs_f64();
        Ok(Some(cuts))
    }

    /// Work memory of the cards' own, made at the first call for blocks of up to `rows` rows, or as many as there is VRAM for (`bytes`: what such a block takes). Returns
    /// how much each card has; 0: not even enough for 256 rows.
    fn own_room(&mut self, rows: usize, bytes: impl Fn(usize) -> usize) -> Result<usize, String> {
        /// VRAM that stays free: for the code of kernels that have not run yet, and for what else a card has to do.
        const LEAVE: usize = 600 << 20;
        if self.cards.iter().any(|c| c.room.is_none()) {
            let mut free = usize::MAX;
            for c in &self.cards {
                free = free.min((ds_cuda::device_info(c.device()).map_err(|e| e.to_string())?.free_mib as usize) << 20);
            }
            let fits = |b: usize| bytes(b) + LEAVE + self.leave_vram <= free;
            let (mut b, mut over) = (256.min(rows), rows + 1);
            if !fits(b) {
                return Ok(0);
            }
            while over - b > 1 {
                let m = (b + over) / 2;
                *if fits(m) { &mut b } else { &mut over } = m;
            }
            for k in 0..self.cards.len() {
                self.card(k)?;
                self.cards[k].room = Some(DevBuf::new(bytes(b)).map_err(|e| format!("no room for reads of {b} rows a block: {e}"))?);
            }
            self.card(0)?;
            crate::log(|| format!("  {:.0} MB a card for reads of up to {b} rows a block, of {:.0} MB free", bytes(b) as f64 / 1e6, free as f64 / 1e6));
        }
        Ok(self.cards.iter().filter_map(|c| c.room.as_ref()).map(|r| r.len()).min().unwrap_or(0))
    }

    /// A layer of the read is about to run. Before the first one: its tokens count from now on, and it finds the experts that have come since the last window.
    fn begin_layers(&mut self, j: &mut Job) -> Result<(), String> {
        if !std::mem::replace(&mut j.begun, true) {
            self.experts.begin_read(j.span.end - j.span.p0);
            self.enter_experts()?;
        }
        Ok(())
    }

    /// A place where two cards add up sums of at most `rows` rows. The memory stays for the reads after this one.
    fn meet(&mut self, rows: usize) -> Result<Meet, String> {
        let bytes = 4 * rows * SUM_ROW;
        let mem = match self.sums.take().filter(|m| m.0.len() >= bytes) {
            Some(m) => m,
            None => Arc::new(Locked(HostBuf::new(bytes).map_err(|e| format!("page-locked memory for the sums of two cards: {e}"))?)),
        };
        self.sums = Some(mem.clone());
        Ok(Meet { mem, rows, state: Mutex::default(), came: Condvar::new() })
    }

    /// The rows `range` of the read through the layers of this stage. For [`Input::Rows`] the range starts at its `from`.
    pub fn read_rows(&mut self, range: Range<usize>, input: Input, cancel: &AtomicBool) -> Result<ReadOut, String> {
        self.card(0)?;
        let mut j = self.job.take().ok_or("no read has begun")?;
        let first = range.start;
        let r = if let Input::Rows(i) = &input {
            let n = range.len();
            (i.from == first && i.h.rows() == n && i.pre.len() == n * HC).then_some(()).ok_or_else(|| format!("read: streams of {} rows for {n}", i.h.rows()))
        } else {
            Ok(())
        };
        let r = r.and_then(|_| {
            cut(range, j.block).into_iter().try_fold(ReadOut::default(), |mut o, b| {
                o.append(self.block(&mut j, b, first, &input, cancel)?);
                Ok(o)
            })
        });
        self.job = Some(j);
        r
    }

    /// What [`Pass::run`] needs for a block; `enters`: also what it needs for the first layer.
    fn pass<'a>(&self, j: &Job, meet: Option<&'a Meet>, b: Range<usize>, first: usize, input: &'a Input, enters: bool) -> Result<Pass<'a>, String> {
        let tokens = &self.seats[j.seat].tokens[b.clone()];
        let start = match input {
            Input::Tokens if enters => Some(j.entries.as_ref().and_then(|e| e.take(&b)).unwrap_or_else(|| embedding(&self.host, tokens, b.start, &self.pictures))?),
            _ => None,
        };
        let each = 0..self.layers.len();
        let picture = |&t: &u32| (Some(t) == self.host.hash.picture) as u8;
        let left = self.left.clone().map(|l| (l, b.start - j.span.p0));
        Ok(Pass {
            layers: self.layers.clone(),
            pictures: if enters { tokens.iter().map(picture).collect() } else { Vec::new() },
            b,
            first,
            input,
            start,
            seat: j.seat,
            span: j.span,
            texts: j.texts.clone(),
            left,
            slice: j.slice,
            pointed: j.pointed,
            units: (0..self.cards.len()).map(|k| each.clone().map(|i| self.experts.units(k, i)).collect()).collect(),
            formats: each.map(|i| self.experts.formats(i)).collect(),
            meet,
            maker: self.maker.as_ref().map(|m| (m.clone(), self.host.clone())),
            sub: self.sub,
        })
    }

    /// Begin with a block of the read, whose layers [`Stage::read_layer`] then runs. `input`: what the stage before left, all of it; none at
    /// the start of the trunk.
    pub fn read_enter(&mut self, b: Range<usize>, input: Option<ReadOut>) -> Result<(), String> {
        let fits = input.as_ref().is_none_or(|i| i.from == b.start && i.h.rows() == b.len() && i.pre.len() == b.len() * HC);
        let j = self.job.as_mut().filter(|j| fits && j.going.is_none() && b.len() <= j.block);
        j.ok_or("no read has begun, or the block does not fit")?.going = Some(Going { b, input, next: 0, ran: Ran::default(), out: ReadOut::default() });
        Ok(())
    }

    /// Which part of its layers the present block has gone through.
    pub fn read_share(&self) -> f64 {
        self.job.as_ref().and_then(|j| j.going.as_ref()).map_or(0.0, |g| g.next as f64 / self.layers.len() as f64)
    }

    /// First position of the read whose streams the layers from the last KV source on need: up to there it can be interrupted.
    pub fn read_keeps(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.span.keeps(j.span.src))
    }

    /// Most rows of a block of the read that has begun.
    pub fn read_most(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.block)
    }

    /// Is a block between two layers?
    pub fn read_goes(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.going.is_some())
    }

    /// The block through its next layer. Returns what it leaves after the last one. Between two layers, windows of other seats may run.
    pub fn read_layer(&mut self, cancel: &AtomicBool) -> Result<Option<ReadOut>, String> {
        self.card(0)?;
        let mut j = self.job.take().ok_or("no read has begun")?;
        let r = self.layer(&mut j, cancel);
        self.job = Some(j);
        r
    }

    fn layer(&mut self, j: &mut Job, cancel: &AtomicBool) -> Result<Option<ReadOut>, String> {
        let mut g = j.going.take().ok_or("no block has begun")?;
        let t0 = Instant::now();
        let input = g.input.take().map_or(Input::Tokens, Input::Rows);
        self.begin_layers(j)?;
        let pass = self.pass(j, j.meet.as_ref(), g.b.clone(), g.b.start, &input, g.next == 0)?;
        self.read_times.embed += t0.elapsed().as_secs_f64();
        let engrams = &self.cards[0].reader.layers;
        let before = engrams[..g.next].iter().filter(|l| l.has_engram()).count();
        j.running = true;
        self.through(&mut j.sides, &mut j.engram[before..], &pass, g.next..g.next + 1, cancel, &mut g.out, &mut g.ran)?;
        g.next += 1;
        if g.next < self.layers.len() {
            drop(pass);
            // Its page-locked rows may still be on their way to the card. Not after the second layer, whose experts have waited for all that came before them: whole texts are so many rows that the next
            // block should get their memory.
            g.input = match input {
                Input::Rows(o) if g.next < 2 || j.texts.is_empty() => Some(o),
                _ => None,
            };
            j.going = Some(g);
            return Ok(None);
        }
        let mut o = std::mem::take(&mut g.out);
        self.passed(j, &pass, g.ran, &mut o)?;
        Ok(Some(o))
    }

    /// A block through some layers, on one card or two.
    #[allow(clippy::too_many_arguments)]
    fn through(&mut self, sides: &mut [Side], engram: &mut [Ahead], pass: &Pass, which: Range<usize>, cancel: &AtomicBool, out: &mut ReadOut, ran: &mut Ran) -> Result<(), String> {
        let helper = match &mut self.helper {
            Some(h) => h,
            none => none.insert(Helper::new()?),
        };
        let mut role = First { experts: &mut self.experts, lane: &self.lane, helper, engram: engram.iter_mut(), cancel, out, second: None };
        match (&mut self.cards[..], sides, pass.meet) {
            ([c0, c1], [s0, s1], Some(meet)) => {
                let (tell, told) = channel();
                role.second = Some(tell);
                let (both, mut r1) = (which.clone(), Ran::default());
                let own = &mut r1;
                let ended = std::thread::scope(|s| {
                    let second = s.spawn(|| {
                        meet.attend(|| {
                            set_device(c1.device())?;
                            pass.run(1, c1, s1, Role::Second(told), both, own)
                        })
                    });
                    let first = meet.attend(|| pass.run(0, c0, s0, Role::First(role), which, ran));
                    (first, second.join().unwrap_or_else(|_| Err("read: the thread of the second card has ended".into())))
                });
                match ended {
                    (Ok(()), Ok(())) => ran.copied_bytes += r1.copied_bytes,
                    (Err(a), Err(b)) if a == APART => return Err(b),
                    (Err(a), _) => return Err(a),
                    (_, Err(b)) => return Err(b),
                }
                Ok(())
            }
            ([c], [s], _) => pass.run(0, c, s, Role::First(role), which, ran),
            _ => Err("read: as many cards as work memories are needed".into()),
        }
    }

    /// Wait until no kernel of a read looks at experts in VRAM: afterwards their slots may change hands. The read goes on to copy experts
    /// for its next layer, from host memory into memory of its own, unless their places in host memory may change hands as well.
    pub(crate) fn quiet(&mut self) -> Result<(), String> {
        if self.job.as_ref().is_some_and(|j| j.running) {
            for k in 0..self.cards.len() {
                self.card(k)?;
                // SAFETY: the default stream.
                unsafe { read::wait(STREAM)? };
            }
            self.card(0)?;
            let j = self.job.as_mut().unwrap();
            j.running = false;
            if !self.experts.all_home() {
                j.sides.iter_mut().try_for_each(|s| s.moe.pause()).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// On how many cards this stage computes.
    pub fn n_cards(&self) -> usize {
        self.cards.len()
    }

    /// One block through all layers.
    fn block(&mut self, j: &mut Job, b: Range<usize>, first: usize, input: &Input, cancel: &AtomicBool) -> Result<ReadOut, String> {
        let t0 = Instant::now();
        self.begin_layers(j)?;
        let pass = self.pass(j, j.meet.as_ref(), b, first, input, true)?;
        self.read_times.embed += t0.elapsed().as_secs_f64();
        let (mut o, mut ran) = (ReadOut::default(), Ran::default());
        self.through(&mut j.sides, &mut j.engram, &pass, 0..self.layers.len(), cancel, &mut o, &mut ran)?;
        self.passed(j, &pass, ran, &mut o)?;
        Ok(o)
    }

    /// A block is through all layers: bring out what it leaves.
    fn passed(&mut self, j: &Job, pass: &Pass, ran: Ran, o: &mut ReadOut) -> Result<(), String> {
        let t1 = Instant::now();
        crate::log(|| "    all layers launched".into());
        let (a, z) = (pass.b.start, pass.b.end);
        if j.pointed > 0 {
            let bytes = j.pointed * WINDOW * Fmt::Fp8.row_bytes();
            for q in pass.slices(a, z).flat_map(|(p, s)| points(p, s)) {
                let mut v = vec![0u8; bytes];
                // SAFETY: filled by the copies queued above.
                unsafe { read::get(row(j.sides[0].at.points, q / POINT - a / POINT - 1, bytes), &mut v)? };
                o.points.push((q, v));
            }
        }
        self.leave(j, pass.b.clone(), ran.choice_from, o)?;
        let t = &mut self.read_times;
        t.embed += ran.embed;
        t.engram += ran.engram;
        t.layers += ran.layers;
        t.out += t1.elapsed().as_secs_f64();
        t.rows += (z - a) as u64;
        t.blocks += 1;
        t.copied += ran.copied;
        t.ahead += ran.ahead;
        t.copied_bytes += ran.copied_bytes;
        t.picks += ran.picks;
        t.replaced += ran.replaced;
        t.left_out += ran.left_out;
        Ok(())
    }

    /// What a block leaves for the next stage, or at the end of the trunk. `choice_from`: first row with a choice.
    fn leave(&self, j: &Job, b: Range<usize>, choice_from: usize, o: &mut ReadOut) -> Result<(), String> {
        let (a, z, span) = (b.start, b.end, j.span);
        let next = self.layers.end;
        let reader = &self.cards[0].reader;
        let Side { ws, at, .. } = &j.sides[0];
        let get = |p: *mut c_void, first: usize, n: usize, width: usize| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; n * width];
            // SAFETY: rows of the job or of the seat, made by work launched before.
            unsafe { read::get(row(p, first, width), &mut v)? };
            Ok(v)
        };
        if next == span.layers {
            if let Some(left) = &self.left {
                let (x, (v, s)) = (ws.val(Val::XFfn).0, left.at(TAPS, a - span.p0));
                // SAFETY: all rows of the block, and room for them; the last layer is done with its input.
                unsafe {
                    read::mix(at.h, at.pre, x, z - a, STREAM)?;
                    ws.sum_out(x, v, s, z - a, STREAM)?;
                    read::wait(STREAM)?;
                }
            }
            if z == span.end {
                let (mut h, mut pre) = (vec![0f32; HC * D], [0f32; HC]);
                // SAFETY: the last row of the block.
                unsafe {
                    read::get(row(at.h, z - 1 - a, ROW), &mut h)?;
                    read::get(row(at.pre, z - 1 - a, PRE), &mut pre)?;
                }
                // the arithmetic of stage.cu's k_mix_out
                o.x = (0..D).map(|i| (0..HC).fold(0f32, |s, k| pre[k].mul_add(h[k * D + i], s))).collect();
            }
            return Ok(());
        }
        let from = span.keeps(next).clamp(a, z);
        if let Some((layer, _)) = reader.next.as_ref().filter(|_| a < from) {
            // compressed rows of the rows that stay here; positions count from the block's first row in this memory
            let (r, k) = (Fmt::Fp4.row_bytes(), Fmt::Fp4p.row_bytes());
            let back = |p: *mut c_void, width: usize| (p as *mut u8).wrapping_sub(a * width) as *mut c_void;
            let src = SourceRows { rows: back(at.rows, r), keys: back(at.keys, k), grp_kv: std::ptr::null_mut(), grp_gate: std::ptr::null_mut(), max_rows: z };
            for p in (a..from).step_by(j.slice) {
                let s = (from - p).min(j.slice);
                let sl = Slice { h: row(at.h, p - a, ROW), pre: row(at.pre, p - a, PRE), engram: std::ptr::null(), picture: std::ptr::null(), s, p0: p, at: p - a };
                // SAFETY: as in block().
                unsafe { ws.rows_only(layer, std::ptr::null_mut(), Some(&src), &sl, STREAM)? };
            }
            o.sources.push(SourceBytes { layer: next, first: a, rows: get(at.rows, 0, from - a, r)?, keys: get(at.keys, 0, from - a, k)? });
        }
        if let Some((l, store)) = reader.shared.and_then(|s| reader.stores.iter().find(|x| x.0 == s)) {
            let ratio = self.host.cfg.ratios[*l];
            let (first, n) = (a / ratio, z / ratio - a / ratio);
            let s = store.at(j.seat);
            o.sources.push(SourceBytes { layer: *l, first, rows: get(s.rows, first, n, Fmt::Fp4.row_bytes())?, keys: get(s.keys, first, n, Fmt::Fp4p.row_bytes())? });
        }
        if from < z {
            o.from = from;
            for p in (from..z).step_by(PIECE) {
                let to = Piece::new((z - p).min(PIECE));
                if !to.locked() {
                    return Err("read: no page-locked memory for the rows of the next stage".into());
                }
                let (v, s) = to.at(0);
                // SAFETY: rows of the block; the memory is waited for below, before anybody reads or drops it.
                unsafe { read::rows_out(row(at.h, p - a, ROW), v, s, to.rows(), STREAM)? };
                o.h.push(to);
            }
            // SAFETY: the default stream.
            unsafe { read::wait(STREAM)? };
            o.pre = vec![0f32; (z - from) * HC];
            // SAFETY: rows of the block.
            unsafe { read::get(row(at.pre, from - a, PRE), &mut o.pre)? };
            if let Some(c) = at.choice.filter(|_| reader.shared.is_some()) {
                if choice_from > from {
                    return Err(format!("read: rows from {from} go on, but the choice starts at {choice_from}"));
                }
                let c = c.from_row(from - a);
                let n = z - from;
                o.choice = ChoiceRows { idx: vec![0; n * TOPK], cnt: vec![0; n], cand: vec![0; n * c.cand_words] };
                // SAFETY: rows of the choice.
                unsafe {
                    read::get(c.idx, &mut o.choice.idx)?;
                    read::get(c.cnt, &mut o.choice.cnt)?;
                    read::get(c.cand, &mut o.choice.cand)?;
                }
            }
        }
        Ok(())
    }

    /// What a seat holds in layer `l`: its 256 window rows (packed; position p in row p % 256) and, in a KV source, its compressed rows.
    pub fn held(&self, seat: usize, l: usize) -> Result<(Vec<u8>, Option<SourceBytes>), String> {
        let card = self.card(0)?;
        let get = |p: *const c_void, n: usize| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; n];
            // SAFETY: inside the seat's part of the layer's rows.
            unsafe { read::get(p, &mut v)? };
            Ok(v)
        };
        let window = get(card.ring(l - self.layers.start, seat)?, RING * Fmt::Fp8.row_bytes())?;
        let source = match card.reader.stores.iter().find(|s| s.0 == l) {
            Some((_, s)) => {
                let (s, n) = (s.at(seat), self.seats[seat].pos / self.host.cfg.ratios[l]);
                Some(SourceBytes { layer: l, first: 0, rows: get(s.rows, n * Fmt::Fp4.row_bytes())?, keys: get(s.keys, n * Fmt::Fp4p.row_bytes())? })
            }
            None => None,
        };
        Ok((window, source))
    }

    /// End the read: the seat stands behind its last row (`ok`), or where it stood before, but empty if a layer has run and overwritten
    /// window rows it would need there. The experts come back to the lent slots.
    pub fn read_end(&mut self, ok: bool) -> Result<(), String> {
        let end = self.job.as_ref().map_or(0, |j| j.span.end);
        self.end_at(ok.then_some(end)).map(|_| ())
    }

    /// End the read behind its blocks up to position `at`. Only another read in bulk can go on from there, one that is long enough for the
    /// window rows of the layers from the last KV source on, which are missing now.
    pub fn read_cut(&mut self, at: usize) -> Result<(), String> {
        let seat = self.end_at(Some(at))?;
        if self.layers.end > self.cards[0].reader.span.0 {
            let s = &mut self.seats[seat.ok_or("no read has begun")?];
            (s.top, s.from, s.short, s.lost) = (at, at, true, [0; 2]);
        }
        Ok(())
    }

    /// Returns the seat of the read, if there was one.
    fn end_at(&mut self, at: Option<usize>) -> Result<Option<usize>, String> {
        let Some(j) = self.job.take() else { return Ok(None) };
        let t0 = Instant::now();
        let (seat, span, lent, begun) = (j.seat, j.span, j.lent, j.begun);
        for (k, side) in j.sides.into_iter().enumerate().rev() {
            self.card(k)?;
            read::sync().map_err(|e| e.to_string())?;
            let Side { ws, moe, own, .. } = side;
            drop((ws, moe));
            if own.is_some() {
                self.cards[k].room = own;
            }
        }
        let s = &mut self.seats[seat];
        if begun || at.is_some() {
            s.top = s.top.max(at.unwrap_or(span.end)); // also after a failure: some of its rows are written
        }
        if let Some(at) = at {
            s.tokens.truncate(at);
            s.pos = at;
        } else {
            s.tokens.truncate(span.p0);
            if begun && self.truncate(seat, span.p0).is_err() {
                self.truncate(seat, 0)?;
            }
        }
        if lent {
            self.experts.take_back()?;
            self.set_table()?;
        }
        self.read_times.room += t0.elapsed().as_secs_f64();
        Ok(Some(seat))
    }

    pub fn take_read_times(&mut self) -> ReadTimes {
        std::mem::take(&mut self.read_times)
    }
}

/// The rows that enter the trunk for `ids`, which stand at the positions from `at` on: the embedding rows of the different tokens and the rows
/// of the pictures, and for every position which of them it has.
fn embedding(host: &Model, ids: &[u32], at: usize, pictures: &[PictureRows]) -> Result<(Vec<f32>, Vec<u32>), String> {
    const THREADS: usize = 8;
    enum From<'a> {
        Token(u32),
        Picture(&'a [u16]),
    }
    let mut known: HashMap<u32, u32> = HashMap::new();
    let (mut list, mut which) = (Vec::new(), Vec::with_capacity(ids.len()));
    for (p, &id) in (at..).zip(ids) {
        let n = list.len() as u32;
        if host.hash.picture == Some(id) {
            let r = pictures.iter().find_map(|x| p.checked_sub(x.at).and_then(|k| x.rows.get(k * D..(k + 1) * D)));
            list.push(From::Picture(r.ok_or_else(|| format!("position {p}: a picture without its rows"))?));
            which.push(n);
        } else {
            which.push(*known.entry(id).or_insert_with(|| {
                list.push(From::Token(id));
                n
            }));
        }
    }
    let mut e = vec![0f32; list.len() * D];
    let part = list.len().div_ceil(THREADS).max(1);
    std::thread::scope(|s| {
        let work: Vec<_> = list
            .chunks(part)
            .zip(e.chunks_mut(part * D))
            .map(|(from, out)| {
                s.spawn(move || -> Result<(), String> {
                    for (f, r) in from.iter().zip(out.chunks_mut(D)) {
                        match f {
                            From::Token(id) => r.copy_from_slice(&host.embed(*id)?),
                            From::Picture(p) => r.iter_mut().zip(*p).for_each(|(r, &v)| *r = f32::from_bits((v as u32) << 16)),
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        work.into_iter().try_for_each(|w| w.join().map_err(|_| "embedding rows: a reader thread ended")?)
    })?;
    Ok((e, which))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layer_gets_the_rows_that_later_layers_look_back_to() {
        for (p0, end) in [(0, 1), (0, 100), (0, 5000), (3000, 5000), (4990, 5000), (0, 2688), (1, 2690)] {
            let s = Span { p0, end, src: 20, layers: 40 };
            for l in 0..40 {
                let (k, m) = (s.keeps(l), s.makes(l));
                assert!(p0 <= k && k <= m && m < end, "{p0}..{end} layer {l}: {k} {m}");
                // window rows of all positions that a made row attends to (older ones are in the ring already)
                assert!(k <= m.saturating_sub(WINDOW - 1).max(p0));
                // 256 rows in every ring, or all new ones
                assert!(end - k >= 256.min(end - p0));
                if l + 1 < 40 {
                    assert!(m <= s.keeps(l + 1), "layer {} needs rows that layer {l} does not make", l + 1);
                }
            }
            assert!((0..20).all(|l| s.makes(l) == p0) && s.makes(39) == end - 1);
        }
        assert_eq!(Span { p0: 0, end: 10_000, src: 20, layers: 40 }.keeps(20), 10_000 - 2688);
    }

    #[test]
    fn pieces_cover_the_range_and_the_last_one_is_full() {
        assert_eq!(cut(3..3, 4), Vec::<Range<usize>>::new());
        assert_eq!(cut(3..5, 4), [3..5]);
        assert_eq!(cut(0..10, 4), [0..2, 2..6, 6..10]);
        assert_eq!(cut(5..13, 4), [5..9, 9..13]);
        assert_eq!(cut_even(0..10, 4), [0..2, 2..6, 6..10]);
        assert_eq!(cut_even(0..11, 4), [0..4, 4..8, 8..11]);
        assert_eq!(cut_even(5..14, 4), [5..6, 6..10, 10..14]);
        assert_eq!((cut_even(3..6, 4), cut_even(3..7, 4)), (vec![3..6], vec![3..4, 4..7]));
        assert_eq!((cut_even(3..7, 5), cut_even(3..8, 6)), (vec![3..7], vec![3..8]));
        for (a, z, size) in (0..9).flat_map(|a| (a + 1..40).flat_map(move |z| (1..9).map(move |s| (a, z, s)))) {
            let v = cut_even(a..z, size);
            assert!(v[0].start == a && v[v.len() - 1].end == z && v.windows(2).all(|w| w[0].end == w[1].start), "{a}..{z} by {size}: {v:?}");
            assert!(v.iter().all(|b| !b.is_empty() && b.len() <= size) && (size < 2 || v[1..].iter().all(|b| b.start % 2 == 0)));
        }
    }

    #[test]
    fn a_slice_is_of_one_text() {
        let all = |texts: &[usize], from, to, size| slices(texts, from, to, size).collect::<Vec<_>>();
        assert_eq!(all(&[], 3, 12, 4), [(3, 4), (7, 4), (11, 1)]);
        assert_eq!(all(&[], 5, 5, 4), []);
        assert_eq!(all(&[0, 6, 8], 0, 20, 4), [(0, 4), (4, 2), (6, 2), (8, 4), (12, 4), (16, 4)]);
        // a block that begins in the middle of a text
        assert_eq!(all(&[0, 6, 8], 7, 9, 4), [(7, 1), (8, 1)]);
        assert_eq!([0, 5, 6, 7, 8, 100].map(|p| text_of(&[0, 6, 8], p)), [(0, 6), (0, 6), (6, 8), (6, 8), (8, usize::MAX), (8, usize::MAX)]);
        assert_eq!(text_of(&[], 100), (0, usize::MAX));
    }

    #[test]
    fn states_have_their_rows_in_one_slice() {
        let at = |p, s| points(p, s).collect::<Vec<_>>();
        assert_eq!(at(0, 8192), [2048, 4096, 6144, 8192]);
        assert_eq!(at(0, 2047), []);
        assert_eq!(at(1920, 128), [2048]);
        assert_eq!(at(1921, 128), []);
        assert_eq!(at(1921, 4000), [2050, 4096]);
        assert_eq!(at(2048, 2048), [4096]);
        // one for each multiple in a block, with a place of its own in the block's memory
        for (a, z) in [(0, 8192), (1920, 10112), (2048, 10240), (5000, 5001), (1999, 10191)] {
            for size in [4096, 2048, 1024, 256] {
                let q: Vec<usize> = (a..z).step_by(size).flat_map(|p| points(p, size.min(z - p))).collect();
                let nth: Vec<usize> = q.iter().map(|q| q / POINT - a / POINT - 1).collect();
                assert_eq!(nth, (0..z / POINT - a / POINT).collect::<Vec<_>>(), "{a}..{z} in slices of {size}: {q:?}");
                assert!(nth.len() <= (z - a) / POINT + 1 && q.iter().all(|q| q % 2 == 0));
            }
        }
    }
}
