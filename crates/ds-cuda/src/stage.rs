//! One stage of the trunk as one CUDA graph per window shape (kernels/stage.h). The graph runs from the streams entering the first
//! layer to the ones leaving the last; for every expert that is not in VRAM it asks the host, which answers while the graph runs.

use crate::comp::{DspPicks, DspStore, KvSource, Selection, MAX_TOPK};
use crate::layer::{LayerGpu, Row, ENG_ROW_SLOT, TMAX};
use crate::pack::Fmt;
use crate::{check, DevBuf, HostBuf};
use std::ffi::c_void;
use std::sync::atomic::{fence, Ordering::Acquire, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

const D: usize = 5120;
const HC: usize = 4;
pub const NEXPERTS: usize = 384;
pub const KE: usize = 6;
const MAX_LAYERS: usize = 40;
const MAX_UPD: usize = 1024;
/// Engram layers a stage can have.
pub const MAX_ENG: usize = 2;
/// Bytes of the Engram table rows of one window row: 24 slots of 1024.
pub const ENG_BYTES: usize = 24 * ENG_ROW_SLOT;
/// A guess is for so many layers after the one that makes it (DSS_AHEAD of kernels/stage.h).
pub const AHEAD: usize = 2;
/// The host gives up on a graph that shows no progress for this long.
const STUCK: Duration = Duration::from_secs(5);
/// DSS_ERR_SWAP and DSS_ERR_ENG of kernels/stage.h.
const ERR_SWAP: u32 = 1000;
const ERR_ENG: u32 = 2000;

#[repr(C)]
#[derive(Clone, Copy)]
struct Upd {
    entry: i32,
    pad: i32,
    base: *const c_void,
}

/// Candidate blocks per window row that can go from one stage to the next.
pub const MAX_BLOCKS: usize = 16384;

#[repr(C)]
struct Side {
    rows: [[u8; Fmt::Fp4.row_bytes()]; TMAX],
    keys: [[u8; Fmt::Fp4p.row_bytes()]; TMAX],
    idx: [[i32; MAX_TOPK]; TMAX],
    cnt: [i32; TMAX],
    cand: [[u8; MAX_BLOCKS]; TMAX],
}

#[repr(C)]
struct RawSide {
    store: DspStore,
    picks: DspPicks,
    ratio: i32,
    cand_block: i32,
}

/// The KV source and the choice that go from one stage to the next (kernels/stage.h, DssSide).
#[derive(Clone)]
pub struct SideSpec {
    pub store: Arc<KvSource>,
    pub sel: Arc<Selection>,
    pub ratio: usize,
    pub cand_block: usize,
}

impl SideSpec {
    fn raw(&self) -> RawSide {
        RawSide { store: self.store.raw(), picks: self.sel.raw(), ratio: self.ratio as i32, cand_block: self.cand_block as i32 }
    }
}

/// One card's end of the memory in which the two cards of a pair swap their sums (kernels/stage.h, DssPair).
#[derive(Clone)]
pub struct PairEnd {
    mem: Arc<HostBuf>,
    layers: usize,
    second: bool,
}

// SAFETY: only the graphs write the memory.
unsafe impl Send for PairEnd {}

impl PairEnd {
    /// For two stages with the same `layers` layers.
    pub fn both(layers: usize) -> Result<[PairEnd; 2], String> {
        // SAFETY: plain query.
        let mem = HostBuf::new(2 * unsafe { dss_pair_bytes(layers as i32) } as usize).map_err(|e| e.to_string())?;
        #[allow(clippy::arc_with_non_send_sync)] // see above
        let mem = Arc::new(mem);
        let ends = [false, true].map(|second| PairEnd { mem: mem.clone(), layers, second });
        ends[0].clear();
        Ok(ends)
    }
    /// Nothing has arrived anywhere. No graph of either end may run.
    fn clear(&self) {
        // SAFETY: the whole memory, and nobody else uses it now.
        unsafe { dss_pair_clear(self.mem.ptr().cast(), self.mem.len() as u64) }
    }
    fn raw(&self) -> RawPair {
        // SAFETY: the memory is twice this long.
        let half = |k: bool| unsafe { self.mem.ptr().add(if k { self.mem.len() / 2 } else { 0 }) }.cast();
        RawPair { mine: half(self.second), theirs: half(!self.second), second: self.second as i32 }
    }
}

#[repr(C)]
struct RawPair {
    mine: *mut f32,
    theirs: *mut f32,
    second: i32,
}

/// Make `device` the CUDA device of this thread: everything created or launched after it belongs there.
pub fn set_device(device: i32) -> Result<(), String> {
    // SAFETY: plain call.
    check(unsafe { dss_set_device(device) }).map_err(|e| e.to_string())
}

/// Shortcuts for experts that are not in VRAM (kernels/layer.h, DslSub). They change the output; 0 = off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sub {
    /// A pick gives way to the best expert in VRAM whose score is at least this many times its own.
    pub rho: f32,
    /// A pick with less than this share of the row's weight is left out.
    pub skip: f32,
    /// The two above are for windows. They are also for up to this share of the picks of a bulk read, of the experts that the fewest rows want ([`crate::read_moe::Few`]).
    pub read: f32,
    /// The experts of a bulk read take its rows in 8 bits ([`crate::read_moe::MoeCfg::q8`]), as the CPU does; else in fp16, or f32 for a few rows.
    pub bytes: bool,
    /// The experts of a window are read once each for all its rows, which they take in 16 bits (kernels/xs.cu); else once for every row that wants them, which has f32.
    pub once: bool,
}

#[repr(C)]
struct RawSub {
    rho: f32,
    skip: f32,
}

#[repr(C)]
struct In {
    seq: u32,
    t: i32,
    n_upd: i32,
    first: u32,
    sub: RawSub,
    pad2: [i32; 2],
    row: [Row; TMAX],
    pre: [f32; TMAX * HC],
    upd: [Upd; MAX_UPD],
    h: [f32; TMAX * HC * D],
    eng: [[u8; TMAX * ENG_BYTES]; MAX_ENG],
    side: Side,
}

/// The words of a request or of a guess ([`Word`]), for every row: of the six picks; of a request also of the copies that were there and of x.
type Words = [[u64; 8]; TMAX];

/// One of them, as the GPU writes it (kernels/stage.h, DssReq).
#[derive(Clone, Copy)]
struct Word(u64);

impl Word {
    /// It has come, for the window `seq`.
    fn is_of(self, seq: u32) -> bool {
        (self.0 >> 52) as u32 == 0x800 | (seq & 0x7ff)
    }
    fn low(self) -> u32 {
        self.0 as u32
    }
    fn expert(self) -> i32 {
        (self.0 >> 32) as i32 & 0x1ff
    }
    fn own(self) -> i32 {
        (self.0 >> 41) as i32 & 0x1ff
    }
    fn state(self) -> u8 {
        (self.0 >> 50) as u8 & 3
    }
}

#[repr(C)]
struct Rep {
    seq: u32,
    pad: [u32; 15],
}

#[repr(C)]
struct Out {
    h: [f32; TMAX * HC * D],
    pre: [f32; TMAX * HC],
    err: u32,
    seq: u32,
    pad: [u32; 30],
    side: Side,
    x: [f32; TMAX * D],
    tap: [[f32; TMAX * D]; TAPS],
}

#[repr(C)]
struct Host {
    inp: In,
    req: [Words; MAX_LAYERS],
    guess: [Words; MAX_LAYERS],
    x: [f32; TMAX * D],
    rep: [Rep; MAX_LAYERS],
    y: [f32; TMAX * D],
    out: Out,
    eng: [Rep; MAX_ENG],
}

#[repr(C)]
struct RawFeed {
    came: *mut c_void,
    arrived: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawLayer {
    w: *const c_void,
    ws: *mut c_void,
    ratio: i32,
    topk: i32,
    cand_blocks: i32,
    cand_block: i32,
    is_index: i32,
    makes_cand: i32,
    uses_cand: i32,
    up_off: u32,
    down_off: u32,
    blob_bytes: u32,
    tap: i32,
    last: i32,
    first: i32,
}

extern "C" {
    fn dss_set_device(device: i32) -> i32;
    fn dss_get_device(device: *mut i32) -> i32;
    fn dss_pair_bytes(n_layers: i32) -> u64;
    fn dss_pair_clear(mem: *mut c_void, bytes: u64);
    fn dss_create(layers: *const RawLayer, n: i32, side_in: *const RawSide, side_out: *const RawSide, fast: i32, pair: *const RawPair, out: *mut *mut c_void) -> i32;
    fn dss_set_feed(st: *mut c_void, f: *const RawFeed) -> i32;
    fn dss_guesses(st: *mut c_void, l: i32) -> i32;
    fn dss_feed_create(layers: i32, out: *mut *mut c_void) -> i32;
    fn dss_feed_destroy(f: *mut c_void) -> i32;
    fn dss_feed_raw(f: *mut c_void, out: *mut RawFeed) -> i32;
    fn dss_feed_send(f: *mut c_void, entry: i32, dst: *mut c_void, src: *const c_void, n: u64, no: u32) -> i32;
    fn dss_feed_wait(f: *mut c_void) -> i32;
    fn dss_destroy(st: *mut c_void) -> i32;
    fn dss_host(st: *mut c_void, out: *mut *mut Host, bytes: *mut u64) -> i32;
    fn dss_set_table(st: *mut c_void, bases: *const *const c_void) -> i32;
    fn dss_prepare(st: *mut c_void, t: i32, cap: i32, once: i32, ms: *mut f64) -> i32;
    fn dss_launch(st: *mut c_void, t: i32, cap: i32, once: i32) -> i32;
    fn dss_sync(st: *mut c_void) -> i32;
    fn dss_n_graphs(st: *mut c_void) -> i32;
    fn dss_time(st: *mut c_void, other: *mut c_void, devices: *const i32, t: i32, cap: i32, once: i32, repeats: i32, out_ms: *mut f64) -> i32;
    fn dss_mover_create(bytes: u64, out: *mut *mut c_void) -> i32;
    fn dss_mover_destroy(m: *mut c_void) -> i32;
    fn dss_mover_buf(m: *mut c_void) -> *mut u8;
    fn dss_mover_copy(m: *mut c_void, dst: *mut c_void, src: *const c_void, n: u64) -> i32;
}

/// Where the matrices of an expert's blob are (gate at 0), and the blob's size.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlobAt {
    pub up: usize,
    pub down: usize,
    pub bytes: usize,
}

/// Trunk layers whose entering streams the drafter reads.
pub const TAPS: usize = 3;

/// What is special about a layer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mark {
    /// The mean of the streams entering it is the drafter's tap `k`.
    pub tap: Option<usize>,
    /// The trunk ends with it: it leaves the output rows before the final norm instead of the streams.
    pub last: bool,
    /// The trunk begins with it: the four streams entering it are the same, so only the first of them goes to the GPU.
    pub first: bool,
}

/// What a window leaves.
#[derive(Clone, Debug, Default)]
pub struct WindowOut {
    /// Streams (t x 4 x 5120; empty at the trunk's end) and pre vectors (t x 4) leaving the last layer.
    pub h: Vec<f32>,
    pub pre: Vec<f32>,
    /// The trunk's output rows before the final norm (t x 5120); empty when the trunk goes on after this stage.
    pub x: Vec<f32>,
    /// The drafter's taps (t x 5120 each); empty where the layer is not in this stage.
    pub taps: [Vec<f32>; TAPS],
}

/// The experts of one layer the host has to compute for the running window.
pub struct Miss<'a> {
    /// Index of the layer in the stage.
    pub layer: usize,
    /// Rows of the window.
    pub t: usize,
    /// t x 6: the picked experts, largest biased score first.
    pub picks: &'a [i32],
    /// t x 6: their weights.
    pub weights: &'a [f32],
    /// t x 6: 1 = not in VRAM, to be computed (2 = left out).
    pub miss: &'a [u8],
    /// t x 5120: the input of the experts, of the rows that lack one.
    pub x: &'a [f32],
}

/// A layer of the running window has picked its experts.
pub struct Picked<'a> {
    /// Index of the layer in the stage.
    pub layer: usize,
    /// Rows of the window.
    pub t: usize,
    /// The experts copied through the [`Feed`] up to this one were there.
    pub came: u32,
    /// (row, expert) pairs that the host computes now.
    pub misses: usize,
    /// The likely picks of the layer [`AHEAD`] layers after it: t x 6 experts and their keys, the largest of a row first.
    pub guess: Option<(&'a [i32], &'a [f32])>,
}

/// What the caller does while a window runs. A closure is one that only computes.
pub trait Serve {
    /// Only with a [`Feed`]: every layer in turn.
    fn picked(&mut self, _: &Picked) -> Result<(), String> {
        Ok(())
    }
    /// Write the weighted sums of the missing experts of every row into `y` (t x 5120). Only those of rows that lack one are read.
    fn compute(&mut self, m: Miss, y: &mut [f32]) -> Result<(), String>;
    /// The graph goes on with what [`compute`](Self::compute) has left.
    fn answered(&mut self) {}
    /// Called every microsecond or so while the GPU has nothing to ask. What it does for long, the window may have to wait for.
    fn idle(&mut self) {}
}

impl<F: FnMut(Miss, &mut [f32]) -> Result<(), String>> Serve for F {
    fn compute(&mut self, m: Miss, y: &mut [f32]) -> Result<(), String> {
        self(m, y)
    }
}

/// Copies of experts into the VRAM of one card which a running window can use from the moment they are there ([`StageGpu::set_feed`]).
pub struct Feed {
    f: *mut c_void,
}

// SAFETY: runtime objects, whose calls may come from any thread.
unsafe impl Send for Feed {}
unsafe impl Sync for Feed {}

impl Feed {
    /// Copies that may be under way together.
    pub const MOST: usize = 64;

    /// For a stage of `layers` layers on the current device.
    pub fn new(layers: usize) -> Result<Feed, String> {
        let mut f = std::ptr::null_mut();
        // SAFETY: plain constructor.
        check(unsafe { dss_feed_create(layers as i32, &mut f) }).map_err(|e| e.to_string())?;
        Ok(Feed { f })
    }

    /// Start the copy of an expert; `no`: its number, one more than that of the copy before (the first one is 1).
    ///
    /// # Safety
    /// `src` is page-locked and stays as it is until the copy has come. No running window reads the `src.len()` bytes at `dst`, a place in
    /// this card's VRAM. One thread at a time sends.
    pub unsafe fn send(&self, layer: usize, expert: usize, src: &[u8], dst: *mut c_void, no: u32) -> Result<(), String> {
        check(dss_feed_send(self.f, (layer * NEXPERTS + expert) as i32, dst, src.as_ptr().cast(), src.len() as u64, no)).map_err(|e| e.to_string())
    }

    /// Until every copy has come.
    pub fn wait(&self) -> Result<(), String> {
        // SAFETY: plain call.
        check(unsafe { dss_feed_wait(self.f) }).map_err(|e| e.to_string())
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        // SAFETY: created in new(), destroyed once.
        unsafe { dss_feed_destroy(self.f) };
    }
}

/// Where the table rows of an Engram layer go while the window runs that needs them: on one card or on both of a pair.
pub struct RowsTo {
    at: Vec<(*mut u8, *mut u32)>,
    n: usize,
    seq: u32,
}

// SAFETY: page-locked memory that outlives the window ([`EngramRows`]); the rows are apart from each other, and `end` comes after them.
unsafe impl Send for RowsTo {}
unsafe impl Sync for RowsTo {}

impl RowsTo {
    /// Row number `at` of the t x 24; any thread, but each row from one.
    pub fn put(&self, at: usize, row: &[u8]) {
        assert!(at < self.n && row.len() <= ENG_ROW_SLOT, "Engram row {at} of {}, {} bytes", self.n, row.len());
        for &(to, _) in &self.at {
            // SAFETY: inside the block (checked above), which the GPU reads only after `end`.
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), to.add(at * ENG_ROW_SLOT), row.len()) };
        }
    }

    /// All rows are there.
    pub fn end(&self) {
        fence(SeqCst);
        for &(_, flag) in &self.at {
            // SAFETY: a field of the same block.
            unsafe { flag.write_volatile(self.seq) };
        }
    }
}

/// Brings a window the table rows of its Engram layers while its graph already runs.
///
/// # Safety
/// After `wait` nothing may use a [`RowsTo`] any more that `start` got.
pub unsafe trait EngramRows {
    /// Begin with the t x 24 rows of the stage's `k`-th Engram layer. `to.end()` has to come in any case, unless this fails.
    fn start(&mut self, k: usize, to: RowsTo) -> Result<(), String>;
    /// Return when all of them are there or have failed.
    fn wait(&mut self) -> Result<(), String>;
}

/// For a stage without Engram layers.
pub struct NoEngram;

// SAFETY: it keeps nothing.
unsafe impl EngramRows for NoEngram {
    fn start(&mut self, _: usize, _: RowsTo) -> Result<(), String> {
        Err("the stage has an Engram layer and got no rows for it".into())
    }
    fn wait(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// What the host sees of one window; times in seconds.
#[derive(Clone, Debug, Default)]
pub struct WindowTime {
    /// Filling the input block and the launch call.
    pub launch: f64,
    /// Asking for the Engram rows, and waiting for them after the graph's end (they are late or lost then).
    pub engram: f64,
    /// Waiting for a layer's request or the result.
    pub wait: f64,
    /// Inside [`Serve::compute`] and [`Serve::picked`].
    pub host: f64,
    pub feed: f64,
    /// Picks for the host, picks that gave way to an expert in VRAM, and picks left out ([`Sub`]).
    pub misses: u64,
    pub replaced: u64,
    pub left_out: u64,
    /// Of each of the router's own picks: would nobody have computed it, by [`Sub`], had it not been in VRAM?
    pub light: Vec<bool>,
}

pub struct StageGpu {
    st: *mut c_void,
    host: *mut Host,
    /// The CUDA device it is on, and its end of the pair when another card computes the rest of its layers.
    device: i32,
    pair: Option<PairEnd>,
    seq: u32,
    upd: Vec<Upd>,
    layers: Vec<LayerGpu>,
    /// Keep the buffers of the hand-over alive.
    side: [Option<SideSpec>; 2],
    marks: Vec<Mark>,
    /// For the windows from now on.
    pub sub: Sub,
    /// The copies of the [`Feed`] before this one do not count any more: what they brought is in the table, or gone.
    pub first: u32,
    feed: Option<Arc<Feed>>,
    /// The layers that leave a guess.
    guesses: Vec<bool>,
}

// SAFETY: the raw pointers belong to this value; CUDA calls may come from any thread that uses the same device.
unsafe impl Send for StageGpu {}

impl Drop for StageGpu {
    fn drop(&mut self) {
        // SAFETY: created in new(), destroyed once, before the layers it points to.
        unsafe { dss_destroy(self.st) };
    }
}

impl StageGpu {
    /// `layers` run in this order and share the work buffers of the first one (`WsOpts::share`); `at[l]` = blob layout of layer l,
    /// `marks[l]` = what else it leaves for the host.
    /// `side_in`: take over a KV source and a choice from the stage before (see [`StageGpu::take_side`]); `side_out`: leave them for
    /// the stage after. `pair`: these are the halves of the layers ([`crate::layer::Share`]) whose other ones a second stage has, on
    /// another card or on the same one; the two then run together ([`StageGpu::run_pair`]).
    pub fn new(layers: Vec<LayerGpu>, at: &[BlobAt], marks: &[Mark], side_in: Option<SideSpec>, side_out: Option<SideSpec>, pair: Option<PairEnd>) -> Result<StageGpu, String> {
        if layers.is_empty() || layers.len() != at.len() || layers.len() != marks.len() {
            return Err("a stage needs at least one layer, and one blob layout and mark per layer".into());
        }
        if pair.as_ref().is_some_and(|p| p.layers != layers.len()) {
            return Err("the memory of the pair is for another number of layers".into());
        }
        if marks[..marks.len() - 1].iter().any(|m| m.last) || marks[1..].iter().any(|m| m.first) || marks.iter().any(|m| m.tap.is_some_and(|k| k >= TAPS)) {
            return Err("only the first layer can begin the trunk, only the last one can end it, and there are three taps".into());
        }
        let raw: Vec<RawLayer> = layers
            .iter()
            .zip(at.iter().zip(marks))
            .map(|(l, (a, m))| {
                let (w, ws) = l.raw();
                let k = l.comp().map(|c| c.shape()).unwrap_or_default();
                RawLayer {
                    w,
                    ws,
                    ratio: k.ratio,
                    topk: k.topk,
                    cand_blocks: k.cand_blocks,
                    cand_block: k.cand_block,
                    is_index: k.is_index as i32,
                    makes_cand: k.makes_cand as i32,
                    uses_cand: k.uses_cand as i32,
                    up_off: a.up as u32,
                    down_off: a.down as u32,
                    blob_bytes: a.bytes as u32,
                    tap: m.tap.map_or(0, |k| k as i32 + 1),
                    last: m.last as i32,
                    first: m.first as i32,
                }
            })
            .collect();
        let mut st = std::ptr::null_mut();
        let e = |e: crate::CudaError| e.to_string();
        // SAFETY: `raw` is read during the call only; the weights it points to live in `layers`, which this value keeps.
        let (si, so) = (side_in.as_ref().map(|s| s.raw()), side_out.as_ref().map(|s| s.raw()));
        let p = |s: &Option<RawSide>| s.as_ref().map_or(std::ptr::null(), |s| s as *const RawSide);
        let end = pair.as_ref().map(|p| p.raw());
        let end = end.as_ref().map_or(std::ptr::null(), |e| e as *const RawPair);
        let mut device = 0;
        check(unsafe { dss_get_device(&mut device) }).map_err(e)?;
        check(unsafe { dss_create(raw.as_ptr(), raw.len() as i32, p(&si), p(&so), std::env::var_os("DSRS_PLAIN").is_none() as i32, end, &mut st) }).map_err(e)?;
        let (mut host, mut bytes) = (std::ptr::null_mut(), 0u64);
        // SAFETY: plain query of the object made above.
        check(unsafe { dss_host(st, &mut host, &mut bytes) }).map_err(e)?;
        let s = StageGpu { st, host, device, pair, seq: 0, upd: Vec::new(), layers, side: [side_in, side_out], marks: marks.to_vec(), sub: Sub::default(), first: 1, feed: None, guesses: Vec::new() };
        if bytes as usize != std::mem::size_of::<Host>() {
            return Err(format!("stage.h and stage.rs disagree about DssHost: {bytes} and {} bytes", std::mem::size_of::<Host>()));
        }
        Ok(s)
    }

    pub fn layers(&self) -> &[LayerGpu] {
        &self.layers
    }

    /// Before the first window: the graphs take the experts that come through `f` (made for the same layers and device), and tell the host
    /// what later layers will probably need. False: this stage cannot, it runs with the simple kernels.
    pub fn set_feed(&mut self, f: Arc<Feed>) -> Result<bool, String> {
        if std::env::var_os("DSRS_PLAIN").is_some() {
            return Ok(false);
        }
        let mut raw = RawFeed { came: std::ptr::null_mut(), arrived: std::ptr::null_mut() };
        // SAFETY: plain queries of live objects; self keeps the feed, whose memory the graphs use.
        unsafe {
            check(dss_feed_raw(f.f, &mut raw)).and_then(|_| check(dss_set_feed(self.st, &raw))).map_err(|e| e.to_string())?;
            self.guesses = (0..self.layers.len()).map(|l| dss_guesses(self.st, l as i32) != 0).collect();
        }
        self.feed = Some(f);
        Ok(true)
    }

    /// Before the window `rows` runs here: take what the stage before left when it ran the same window.
    pub fn take_side(&mut self, from: &StageGpu, rows: &[Row]) -> Result<(), String> {
        let (Some(to), Some(_)) = (&self.side[0], &from.side[1]) else { return Err("the two stages were not built for a hand-over".into()) };
        for (t, r) in rows.iter().enumerate() {
            let nb = ((r.pos as usize + 1) / to.ratio).div_ceil(to.cand_block).min(MAX_BLOCKS);
            // SAFETY: no graph runs on either side now; both blocks live as long as their stages, and t < TMAX.
            unsafe {
                let (s, d) = (&raw const (*from.host).out.side, &raw mut (*self.host).inp.side);
                std::ptr::copy_nonoverlapping(&raw const (*s).rows[t], &raw mut (*d).rows[t], 1);
                std::ptr::copy_nonoverlapping(&raw const (*s).keys[t], &raw mut (*d).keys[t], 1);
                std::ptr::copy_nonoverlapping(&raw const (*s).idx[t], &raw mut (*d).idx[t], 1);
                std::ptr::copy_nonoverlapping(&raw const (*s).cnt[t], &raw mut (*d).cnt[t], 1);
                std::ptr::copy_nonoverlapping((&raw const (*s).cand[t]).cast::<u8>(), (&raw mut (*d).cand[t]).cast::<u8>(), nb);
            }
        }
        Ok(())
    }

    /// The whole expert table at once: `bases[l * 384 + e]` = VRAM address of the expert's blob or null. Only between windows.
    pub fn set_table(&mut self, bases: &[*const c_void]) -> Result<(), String> {
        if bases.len() != self.layers.len() * NEXPERTS {
            return Err(format!("{} table entries for {} layers", bases.len(), self.layers.len()));
        }
        self.upd.clear();
        // SAFETY: the length was checked; the call copies the table.
        check(unsafe { dss_set_table(self.st, bases.as_ptr()) }).map_err(|e| e.to_string())
    }

    /// From the next window on expert `e` of layer index `l` is at `base` in VRAM (null: not in VRAM).
    pub fn set_expert(&mut self, l: usize, e: usize, base: *const c_void) {
        let entry = (l * NEXPERTS + e) as i32;
        // the graph makes the changes of a window in any order, so there is one for each expert
        match self.upd.iter_mut().find(|u| u.entry == entry) {
            Some(u) => u.base = base,
            None => self.upd.push(Upd { entry, pad: 0, base }),
        }
    }

    /// Table changes the next window takes along at most; more than that wait for the window after it.
    pub fn room(&self) -> usize {
        MAX_UPD.saturating_sub(self.upd.len())
    }

    /// Capture the graph for windows of `t` rows below position `cap` ahead of time; milliseconds spent (0 = was there).
    pub fn prepare(&mut self, t: usize, cap: usize) -> Result<f64, String> {
        let mut ms = 0.0;
        // SAFETY: plain call on the live object.
        check(unsafe { dss_prepare(self.st, t as i32, cap as i32, self.sub.once as i32, &mut ms) }).map_err(|e| e.to_string())?;
        Ok(ms)
    }

    pub fn graphs(&self) -> usize {
        // SAFETY: plain query.
        unsafe { dss_n_graphs(self.st) as usize }
    }

    /// A new number for the next window, of `t` rows, and no word of its requests has come. No graph runs.
    fn begin(&mut self, t: usize) {
        self.seq = self.seq.wrapping_add(1).max(1);
        // SAFETY: no graph runs now, so only this thread uses the block; t <= TMAX.
        unsafe {
            (&raw mut (*self.host).inp.seq).write_volatile(self.seq);
            for l in 0..self.layers.len() {
                (&raw mut (*self.host).req[l]).cast::<[u64; 8]>().write_bytes(0, t);
                (&raw mut (*self.host).guess[l]).cast::<[u64; 8]>().write_bytes(0, t);
            }
        }
    }

    /// Fill the input block for `rows`. `h`: t x 4 x 5120, `pre`: t x 4.
    fn fill(&mut self, rows: &[Row], h: &[f32], pre: &[f32]) -> Result<(), String> {
        let t = rows.len();
        if t == 0 || t > TMAX || h.len() != t * HC * D || pre.len() != t * HC {
            return Err(format!("stage window: {t} rows, {} stream values, {} pre values", h.len(), pre.len()));
        }
        self.begin(t);
        let n = self.upd.len().min(MAX_UPD);
        // of the four streams that begin the trunk one goes over the bus
        let first = self.marks[0].first;
        debug_assert!(!first || h.chunks_exact(HC * D).all(|h| h.chunks_exact(D).all(|s| s == &h[..D])));
        let values = if first { D } else { HC * D };
        // SAFETY: no graph runs now, so only this thread uses the block; every copy is inside its field (lengths checked above).
        unsafe {
            let i = &raw mut (*self.host).inp;
            (*i).t = t as i32;
            (*i).n_upd = n as i32;
            (*i).first = self.first;
            (*i).sub = RawSub { rho: self.sub.rho, skip: self.sub.skip };
            std::ptr::copy_nonoverlapping(rows.as_ptr(), (&raw mut (*i).row).cast(), t);
            std::ptr::copy_nonoverlapping(pre.as_ptr(), (&raw mut (*i).pre).cast(), pre.len());
            for (r, h) in h.chunks_exact(HC * D).enumerate() {
                std::ptr::copy_nonoverlapping(h.as_ptr(), (&raw mut (*i).h).cast::<f32>().add(r * values), values);
            }
            std::ptr::copy_nonoverlapping(self.upd.as_ptr(), (&raw mut (*i).upd).cast(), n);
        }
        self.upd.drain(..n);
        fence(SeqCst);
        Ok(())
    }

    /// Ask for the table rows of the window of `t` rows that was launched here, and on `other`, the other card of a pair.
    fn ask(&self, other: Option<&StageGpu>, t: usize, eng: &mut dyn EngramRows) -> Result<(), String> {
        let mut r = Ok(());
        for k in 0..self.layers.iter().filter(|l| l.has_engram()).count() {
            let to = || {
                // SAFETY: only addresses of fields of blocks that live as long as the stages.
                let at = |s: &StageGpu| unsafe { ((&raw mut (*s.host).inp.eng[k]).cast::<u8>(), &raw mut (*s.host).eng[k].seq) };
                RowsTo { at: std::iter::once(self).chain(other).map(at).collect(), n: t * ENG_BYTES / ENG_ROW_SLOT, seq: self.seq }
            };
            if let Err(e) = eng.start(k, to()) {
                to().end(); // the graph goes on without them, and its results are dropped
                r = r.and(Err(e));
            }
        }
        r
    }

    /// The window ended without its table rows, without the experts of a layer, or without the sums of the other card, which has waited for one of these: they took
    /// longer than the GPU waits.
    fn late(&self) -> bool {
        // SAFETY: read after the graph's end.
        unsafe { (*self.host).out.err != 0 }
    }

    /// Make the input block ready for the same window of `t` rows once more, now with its table rows.
    fn again(&mut self, t: usize) {
        self.begin(t);
        // SAFETY: as in fill().
        unsafe {
            for k in 0..MAX_ENG {
                (&raw mut (*self.host).eng[k].seq).write_volatile(self.seq);
            }
        }
        fence(SeqCst);
    }

    /// Run one window. `eng` brings the table rows of the stage's Engram layers. `serve` is called in layer order while the GPU goes on with
    /// the experts it has. `picks` receives layers x t x 6 expert ids: the router's own picks. After an error the KV rows of the window's positions are
    /// undefined.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        rows: &[Row],
        h: &[f32],
        pre: &[f32],
        eng: &mut dyn EngramRows,
        picks: &mut Vec<i32>,
        serve: &mut dyn Serve,
        time: &mut WindowTime,
    ) -> Result<WindowOut, String> {
        if self.pair.is_some() {
            return Err("half a layer runs with the other half".into());
        }
        let t0 = Instant::now();
        self.fill(rows, h, pre)?;
        self.launch(rows)?;
        let t1 = Instant::now();
        let asked = self.ask(None, rows.len(), eng);
        time.launch += (t1 - t0).as_secs_f64();
        time.engram += t1.elapsed().as_secs_f64();
        let (counted, before) = (time.light.len(), (time.misses, time.replaced, time.left_out));
        let out = self.serve(rows.len(), picks, serve, time);
        let t2 = Instant::now();
        let came = eng.wait();
        time.engram += t2.elapsed().as_secs_f64();
        asked.and(came)?;
        if self.late() {
            time.light.truncate(counted);
            (time.misses, time.replaced, time.left_out) = before;
            self.again(rows.len());
            self.launch(rows)?;
            return self.serve(rows.len(), picks, serve, time);
        }
        out
    }

    /// The same for the two halves of a pair, `self` made with the first end and `other` with the second one. An expert must be in VRAM on
    /// both or on neither; the host is asked once, for the whole expert.
    #[allow(clippy::too_many_arguments)]
    pub fn run_pair(
        &mut self,
        other: &mut StageGpu,
        rows: &[Row],
        h: &[f32],
        pre: &[f32],
        eng: &mut dyn EngramRows,
        picks: &mut Vec<i32>,
        serve: &mut dyn Serve,
        time: &mut WindowTime,
    ) -> Result<WindowOut, String> {
        self.check_pair(other)?;
        let t0 = Instant::now();
        other.seq = self.seq;
        other.sub = self.sub;
        other.first = self.first;
        self.fill(rows, h, pre)?;
        other.fill(rows, h, pre)?;
        other.launch(rows)?;
        if let Err(e) = self.launch(rows) {
            let _ = other.follow(self, 0); // it ends when it has waited long enough
            if let Some(p) = &self.pair {
                p.clear();
            }
            return Err(e);
        }
        let t1 = Instant::now();
        let asked = self.ask(Some(other), rows.len(), eng);
        time.launch += (t1 - t0).as_secs_f64();
        time.engram += t1.elapsed().as_secs_f64();
        let (counted, before) = (time.light.len(), (time.misses, time.replaced, time.left_out));
        let out = self.serve(rows.len(), picks, serve, time);
        let t2 = Instant::now();
        let same = other.follow(self, rows.len());
        let t3 = Instant::now();
        let came = eng.wait();
        time.wait += (t3 - t2).as_secs_f64();
        time.engram += t3.elapsed().as_secs_f64();
        let rows_came = asked.and(came);
        let again = rows_came.is_ok() && (self.late() || other.late());
        let mut out = rows_came.and(out).and_then(|o| same.map(|_| o));
        if again {
            time.light.truncate(counted);
            (time.misses, time.replaced, time.left_out) = before;
            self.pair.iter().for_each(|p| p.clear());
            self.again(rows.len());
            other.again(rows.len());
            // the second card is waited for in every case: the memory between the two may be cleared only when both graphs have ended
            out = other.launch(rows).and_then(|_| {
                let first = self.launch(rows).and_then(|_| self.serve(rows.len(), picks, serve, time));
                let second = other.follow(self, rows.len());
                first.and_then(|o| second.map(|_| o))
            });
        }
        if let (Err(_), Some(p)) = (&out, &self.pair) {
            p.clear(); // both graphs have ended, and one may have left sums nobody took
        }
        out
    }

    fn check_pair(&self, other: &StageGpu) -> Result<(), String> {
        match (&self.pair, &other.pair) {
            (Some(a), Some(b)) if Arc::ptr_eq(&a.mem, &b.mem) && !a.second && b.second => Ok(()),
            _ => Err("these two stages are not the two halves of a pair, first and second".into()),
        }
    }

    /// The second half of a pair behind the window that `first` ran: wait for its end, and see that both took the same experts.
    fn follow(&self, first: &StageGpu, t: usize) -> Result<(), String> {
        // SAFETY: as in serve().
        unsafe {
            let out = &raw const (*self.host).out;
            self.wait_for(&raw const (*out).seq, &mut || {})?;
            if (*out).err != 0 {
                return Err(self.what_failed((*out).err));
            }
            for l in 0..self.layers.len() {
                let of = |s: &StageGpu, i: usize| {
                    let w = Word((&raw const (*s.host).req[l][i / KE][i % KE]).read_volatile());
                    w.is_of(self.seq).then_some((w.expert(), w.state()))
                };
                if (0..t * KE).any(|i| of(self, i).is_none() || of(self, i) != of(first, i)) {
                    return Err(format!("the two cards took other experts in layer index {l}"));
                }
            }
        }
        Ok(())
    }

    fn what_failed(&self, err: u32) -> String {
        match err.checked_sub(ERR_SWAP) {
            None => format!("the GPU waited too long for the experts of layer index {}", err - 1),
            Some(_) if err >= ERR_ENG => format!("the GPU waited too long for the table rows of Engram layer {}", err - ERR_ENG),
            Some(k) => format!("a card waited too long for the other one's sums ({} of layer index {})", ["attention", "experts"][k as usize % 2], k / 2),
        }
    }

    fn launch(&self, rows: &[Row]) -> Result<(), String> {
        let cap = rows.iter().map(|r| r.pos + 1).max().unwrap_or(1);
        if self.pair.is_some() {
            set_device(self.device)?;
        }
        // SAFETY: the input block is complete.
        check(unsafe { dss_launch(self.st, rows.len() as i32, cap, self.sub.once as i32) }).map_err(|e| e.to_string())
    }

    /// Answer the requests of the running window and wait for its end.
    fn serve(&self, t: usize, picks: &mut Vec<i32>, serve: &mut dyn Serve, time: &mut WindowTime) -> Result<WindowOut, String> {
        picks.clear();
        let mut failed: Option<String> = None;
        let (mut pk, mut own, mut weights, mut miss) = ([0; TMAX * KE], [0; TMAX * KE], [0f32; TMAX * KE], [0u8; TMAX * KE]);
        let (pk, own, weights, miss) = (&mut pk[..t * KE], &mut own[..t * KE], &mut weights[..t * KE], &mut miss[..t * KE]);
        for l in 0..self.layers.len() {
            let t1 = Instant::now();
            // SAFETY: only addresses of fields of a block that lives as long as self.
            let word = |r: usize, k: usize| unsafe { &raw const (*self.host).req[l][r][k] };
            let mut came = 0u32;
            for r in 0..t {
                for (k, i) in (r * KE..).enumerate().take(KE) {
                    let w = self.word(word(r, k), &mut || serve.idle())?;
                    (pk[i], own[i], weights[i], miss[i]) = (w.expert(), w.own(), f32::from_bits(w.low()), w.state());
                }
                // the rows have looked one after the other: the latest count is as true as any
                let c = self.word(word(r, KE), &mut || serve.idle())?.low();
                came = if r == 0 || c.wrapping_sub(came) as i32 > 0 { c } else { came };
            }
            time.wait += t1.elapsed().as_secs_f64();
            let n_miss = miss.iter().filter(|&&m| m == 1).count();
            picks.extend_from_slice(own);
            for (k, w) in weights.chunks_exact(KE).enumerate() {
                let least = self.sub.skip * w.iter().sum::<f32>();
                time.light.extend((0..KE).map(|i| w[i] < least || pk[k * KE + i] != own[k * KE + i]));
            }
            time.misses += n_miss as u64;
            time.replaced += pk.iter().zip(&*own).filter(|(a, b)| a != b).count() as u64;
            time.left_out += miss.iter().filter(|&&m| m == 2).count() as u64;
            let mut t2 = Instant::now();
            if self.feed.is_some() && failed.is_none() {
                let (mut ids, mut keys) = ([0; TMAX * KE], [0f32; TMAX * KE]);
                if self.guesses[l] {
                    for i in 0..t * KE {
                        // SAFETY: as for the request.
                        let w = self.word(unsafe { &raw const (*self.host).guess[l][i / KE][i % KE] }, &mut || {})?;
                        (ids[i], keys[i]) = (w.expert(), f32::from_bits(w.low()));
                    }
                }
                let guess = self.guesses[l].then_some((&ids[..t * KE], &keys[..t * KE]));
                failed = serve.picked(&Picked { layer: l, t, came, misses: n_miss, guess }).err();
                let t3 = Instant::now();
                time.feed += (t3 - t2).as_secs_f64();
                t2 = t3;
            }
            if n_miss == 0 {
                continue;
            }
            for r in (0..t).filter(|r| miss[r * KE..][..KE].contains(&1)) {
                self.word(word(r, KE + 1), &mut || {})?;
            }
            // SAFETY: x: the GPU wrote it before those words, and the next layer's write waits for the reply below. y: read by the GPU only
            // after the reply.
            unsafe {
                let m = Miss {
                    layer: l,
                    t,
                    picks: pk,
                    weights,
                    miss,
                    x: std::slice::from_raw_parts((&raw const (*self.host).x).cast(), t * D),
                };
                let y = std::slice::from_raw_parts_mut((&raw mut (*self.host).y).cast::<f32>(), t * D);
                // the graph waits for this reply: if it has ended, it has given up on an earlier one
                let over = (&raw const (*self.host).out.seq).read_volatile() == self.seq;
                if failed.is_none() && !over {
                    failed = serve.compute(m, y).err();
                }
                // after a failure the graph still has to finish: its results are dropped
                fence(SeqCst);
                (&raw mut (*self.host).rep[l].seq).write_volatile(self.seq);
            }
            serve.answered();
            time.host += t2.elapsed().as_secs_f64();
        }
        let t1 = Instant::now();
        // SAFETY: as for the requests.
        let out = unsafe { &raw const (*self.host).out };
        self.wait_for(unsafe { &raw const (*out).seq }, &mut || serve.idle())?;
        time.wait += t1.elapsed().as_secs_f64();
        if let Some(e) = failed {
            return Err(e);
        }
        // SAFETY: the graph's last write is out.seq.
        unsafe {
            if (*out).err != 0 {
                return Err(self.what_failed((*out).err));
            }
        }
        Ok(self.output(t))
    }

    /// What the last window of `t` rows left. The second card of a pair leaves only the pre vectors.
    pub fn output(&self, t: usize) -> WindowOut {
        assert!(t <= TMAX);
        // SAFETY: no graph runs now, and every field holds TMAX rows.
        unsafe {
            let out = &raw const (*self.host).out;
            let get = |p: *const f32, n: usize| std::slice::from_raw_parts(p, n).to_vec();
            let mut o = WindowOut { pre: get((&raw const (*out).pre).cast(), t * HC), ..Default::default() };
            if self.pair.as_ref().is_some_and(|p| p.second) {
                return o;
            }
            if self.marks[self.marks.len() - 1].last {
                o.x = get((&raw const (*out).x).cast(), t * D);
            } else {
                o.h = get((&raw const (*out).h).cast(), t * HC * D);
            }
            for k in self.marks.iter().filter_map(|m| m.tap) {
                o.taps[k] = get((&raw const (*out).tap[k]).cast(), t * D);
            }
            o
        }
    }

    /// Spin until `*flag` is the current sequence number.
    fn wait_for(&self, flag: *const u32, idle: &mut dyn FnMut()) -> Result<(), String> {
        // SAFETY: `flag` points into the page-locked block, which lives as long as self.
        self.wait(|| (unsafe { flag.read_volatile() } == self.seq).then_some(()), idle)
    }

    /// The word at `at`, as soon as the GPU has written it for this window.
    fn word(&self, at: *const u64, idle: &mut dyn FnMut()) -> Result<Word, String> {
        // SAFETY: as in wait_for(). The CPU too reads 8 bytes as a whole.
        self.wait(|| Some(Word(unsafe { at.read_volatile() })).filter(|w| w.is_of(self.seq)), idle)
    }

    /// Spin until `there` gives something.
    fn wait<T>(&self, there: impl Fn() -> Option<T>, idle: &mut dyn FnMut()) -> Result<T, String> {
        let mut n = 0u32;
        let mut t0: Option<Instant> = None;
        loop {
            if let Some(v) = there() {
                fence(Acquire);
                return Ok(v);
            }
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            if n % 16 == 0 {
                idle();
            }
            if n % 65536 == 0 && t0.get_or_insert_with(Instant::now).elapsed() > STUCK {
                // the driver knows why (an error in a kernel, a lost device)
                // SAFETY: plain call.
                check(unsafe { dss_sync(self.st) }).map_err(|e| e.to_string())?;
                return there().ok_or("the stage graph ended without an answer".into());
            }
        }
    }

    /// GPU ms per window of the last window's inputs, `repeats` times back to back; every picked expert must be in VRAM.
    pub fn time(&mut self, rows: &[Row], repeats: usize) -> Result<f64, String> {
        self.time_with(None, rows, repeats)
    }

    /// The same for a pair: the time of the slower one.
    pub fn time_pair(&mut self, other: &mut StageGpu, rows: &[Row], repeats: usize) -> Result<f64, String> {
        self.check_pair(other)?;
        self.time_with(Some(other), rows, repeats)
    }

    fn time_with(&mut self, other: Option<&mut StageGpu>, rows: &[Row], repeats: usize) -> Result<f64, String> {
        let cap = rows.iter().map(|r| r.pos + 1).max().unwrap_or(1);
        let mut ms = 0.0;
        let (st, devices) = other.map_or((std::ptr::null_mut(), [self.device; 2]), |o| (o.st, [self.device, o.device]));
        // SAFETY: plain call on live objects.
        let r = check(unsafe { dss_time(self.st, st, devices.as_ptr(), rows.len() as i32, cap, self.sub.once as i32, repeats as i32, &mut ms) }).map_err(|e| e.to_string());
        if let (Err(_), Some(p)) = (&r, &self.pair) {
            p.clear();
        }
        r.map(|()| ms)
    }
}

/// Copies experts between host memory and VRAM on a stream of its own. Use it from one thread.
pub struct Mover {
    m: *mut c_void,
    bytes: usize,
}

// SAFETY: owned by the thread that uses it; the CUDA runtime is thread-safe.
unsafe impl Send for Mover {}

impl Mover {
    /// `bytes`: the largest copy.
    pub fn new(bytes: usize) -> Result<Mover, String> {
        let mut m = std::ptr::null_mut();
        // SAFETY: plain constructor.
        check(unsafe { dss_mover_create(bytes as u64, &mut m) }).map_err(|e| e.to_string())?;
        Ok(Mover { m, bytes })
    }

    /// Copy `src` to `dst` + `off`; the bytes are there when this returns. `locked`: `src` is page-locked memory, else it goes through
    /// a page-locked buffer.
    pub fn send(&mut self, src: &[u8], locked: bool, dst: &DevBuf, off: usize) -> Result<(), String> {
        if src.len() > self.bytes || off + src.len() > dst.len() {
            return Err(format!("copy of {} bytes to {off}: buffer {}, region {}", src.len(), self.bytes, dst.len()));
        }
        // SAFETY: the bounds were checked, and the staging buffer belongs to this value.
        unsafe {
            let buf = dss_mover_buf(self.m);
            if !locked {
                std::ptr::copy_nonoverlapping(src.as_ptr(), buf, src.len());
            }
            let from = if locked { src.as_ptr() } else { buf };
            check(dss_mover_copy(self.m, (dst.ptr() as *mut u8).add(off).cast(), from.cast(), src.len() as u64)).map_err(|e| e.to_string())
        }
    }

    /// The way back: `dst` gets the bytes at `src` + `off`.
    pub fn fetch(&mut self, src: &DevBuf, off: usize, dst: &mut [u8], locked: bool) -> Result<(), String> {
        if dst.len() > self.bytes || off + dst.len() > src.len() {
            return Err(format!("copy of {} bytes from {off}: buffer {}, region {}", dst.len(), self.bytes, src.len()));
        }
        // SAFETY: as in send().
        unsafe {
            let buf = dss_mover_buf(self.m);
            let to = if locked { dst.as_mut_ptr() } else { buf };
            check(dss_mover_copy(self.m, to.cast(), (src.ptr() as *const u8).add(off).cast(), dst.len() as u64)).map_err(|e| e.to_string())?;
            if !locked {
                std::ptr::copy_nonoverlapping(buf, dst.as_mut_ptr(), dst.len());
            }
        }
        Ok(())
    }
}

impl Drop for Mover {
    fn drop(&mut self) {
        // SAFETY: created in new(), destroyed once.
        unsafe { dss_mover_destroy(self.m) };
    }
}

#[cfg(test)]
mod tests {
    use super::Word;

    #[test]
    fn a_word_belongs_to_its_window() {
        let w = |seq: u32| Word(((0x800 | (seq & 0x7ff)) as u64) << 52 | 2 << 50 | 383 << 41 | 17 << 32 | 1.5f32.to_bits() as u64);
        assert_eq!((w(9).expert(), w(9).own(), w(9).state(), f32::from_bits(w(9).low())), (17, 383, 2, 1.5));
        assert!(w(9).is_of(9) && !w(9).is_of(10) && w(2048).is_of(2048));
        assert!([0, 9, 2048].into_iter().all(|seq| !Word(0).is_of(seq)), "a cleared word");
    }
}
