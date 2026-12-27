//! A stage: a contiguous range of trunk layers on one CUDA device, or on two that each compute half of every layer at the same time.
//! The layers run as one CUDA graph (ds_cuda::stage) on each, the experts that are not in VRAM are computed here while it runs
//! (experts.rs).
//!
//! What crosses the boundary between two stages: the first position, the number of rows T (1 to 8), the T token ids, the
//! streams leaving the last layer (T x 4 x 5120 f32) and its FFN `pre` vectors (T x 4 f32), which the next layer mixes its
//! attention input with. The stage that ends the trunk leaves the output rows and the drafter's taps instead. Nothing else,
//! provided the next stage starts at a layer that [`check_range`] accepts. For the split at layer 20 this holds because layer 20
//! is a KV source, an index source and the candidate source: the compressed rows and index keys of 20..39 come from layer 20
//! itself, and the chosen rows (`topk`) and the candidate blocks (`cand`) of ds-ref's `forward()` are locals of one token that
//! layer 20 sets anew. Every stage keeps its own copy of the token ids (the Engram layers 1 and 14 hash up to 3 earlier tokens).

use crate::experts::{CacheStats, Experts, Locked};
use crate::read::{Job, ReadTimes, Reader};
use crate::help::Helper;
use crate::rows::Taken;
use crate::PictureRows;
use ds_cuda::comp::{CandRole, CompCfg, CompGpu, CompWork, KvSource, Selection};
use ds_cuda::layer::{Buf, LayerCfg, LayerGpu, Row, Share, Tensor, WsOpts, ENG_ROW_SLOT};
use ds_cuda::stage::{set_device, EngramRows, Feed, Mark, Miss, PairEnd, Picked, RowsTo, Serve, SideSpec, StageGpu, Sub, WindowOut, WindowTime, KE, TAPS};
use ds_lane::{Isa, Lane, LaneConfig};
use crate::dense::{Dense, Maker};
use ds_ref::Model;
use ds_store::{RowReader, RowSink, RowTicket};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

pub const D: usize = 5120;
pub const HC: usize = 4;
const HD: usize = 512;
const Q_LORA: usize = 1280;
/// Trunk layers whose entering streams the drafter reads (dflash.target_layers in its file).
pub const TAPPED: [usize; TAPS] = [37, 38, 39];
/// Most compressed rows one token attends to (Buf::CompIdx holds this many per row).
const TOPK: usize = 512;

/// Can one stage hold the trunk layers `r` with only the stage boundary as input? Every layer with compressed attention needs its
/// KV source and the index source that picks its rows inside the range, and an index source after `cand_src` needs `cand_src`.
/// With the V4.1 layout the stage must start at 0, 1, 2, 8, 14 or 20.
pub fn check_range(r: &Range<usize>, ratios: &[usize], kv_src: &[usize], ix_src: &[usize], cand_src: usize) -> Result<(), String> {
    if r.is_empty() || r.end > ratios.len() {
        return Err(format!("stage layers {r:?}: outside 0..{}", ratios.len()));
    }
    let latest = |v: &[usize], l: usize| v.iter().copied().filter(|&s| s <= l).max();
    for l in r.clone().filter(|&l| ratios[l] > 0) {
        for (what, s) in [("KV source", latest(kv_src, l)), ("index source", latest(ix_src, l))] {
            match s {
                Some(s) if s >= r.start => {}
                s => return Err(format!("stage layers {r:?}: the {what} of layer {l} is {s:?}, before the first layer")),
            }
        }
        if ix_src.contains(&l) && l > cand_src && cand_src < r.start {
            return Err(format!("stage layers {r:?}: index source {l} needs the candidate blocks of layer {cand_src}"));
        }
    }
    Ok(())
}

/// The longest conversation that a stage of layers `r` can have if it begins behind `cand_src`, the layer that makes the candidate blocks, and has an index
/// source that must obey them (None: any): `free` positions, up to which every block is a candidate. The stage before hands over the blocks as flags, and the
/// kernels of a window want a list.
fn longest(r: &Range<usize>, ix_src: &[usize], cand_src: usize, free: usize) -> Option<usize> {
    (r.start > cand_src && ix_src.iter().any(|&l| l > cand_src && r.contains(&l))).then_some(free)
}

/// Seconds spent per part of [`Stage::run`], added up over the calls.
#[derive(Default, Clone, Copy, Debug)]
pub struct StageTimes {
    /// Engram table rows.
    pub engram: f64,
    /// Filling the input block and launching.
    pub launch: f64,
    /// Waiting for the GPU.
    pub gpu: f64,
    /// Computing experts on the CPU (the GPU works on its own share meanwhile).
    pub cpu: f64,
    /// Expert bookkeeping between windows, and starting copies while they run.
    pub experts: f64,
    pub calls: u64,
    pub rows: u64,
}

impl StageTimes {
    pub fn add(&mut self, o: &StageTimes) {
        self.engram += o.engram;
        self.launch += o.launch;
        self.gpu += o.gpu;
        self.cpu += o.cpu;
        self.experts += o.experts;
        self.calls += o.calls;
        self.rows += o.rows;
    }

    pub fn total(&self) -> f64 {
        self.engram + self.launch + self.gpu + self.cpu + self.experts
    }
}

/// How a stage is built.
#[derive(Clone, Debug)]
pub struct StageOpts {
    /// Positions of one conversation.
    pub max_pos: usize,
    /// Conversations.
    pub seats: usize,
    /// VRAM for expert slots on each device.
    pub expert_bytes: usize,
    /// Host RAM for expert copies.
    pub ram_bytes: usize,
    /// As in [`crate::EngineOpts`].
    pub leave_ram: u64,
    pub leave_vram: usize,
    /// Threads of the CPU expert kernels, see [`cpu_lane`].
    pub threads: usize,
    /// Tests: a graph per layer, so that [`Stage::trace`] and [`Stage::inputs`] work.
    pub per_layer: bool,
    /// CUDA device, or the two that share every layer.
    pub devices: Vec<i32>,
    /// `[layer][expert]` of the whole model: earlier uses, see [`Experts::new`].
    pub counts: Option<Arc<Vec<Vec<u64>>>>,
    /// Dense matrices instead of those of the model file.
    pub dense: Option<Arc<Dense>>,
}

/// The CPU expert kernels of a process. Its stages take turns: one expert on all threads is done sooner than two side by side. `threads`:
/// 0 = all CPUs but four, each thread on a CPU of its own; the four are left to the threads that launch, copy, read files and talk to
/// the other PC. Another number: that many, placed by the system, so that two processes can compute on one PC. Between two experts of a
/// window the threads stay awake.
pub(crate) fn cpu_lane(threads: usize, clamp: f32) -> Result<Arc<Mutex<Lane>>, String> {
    let (threads, cores) = match threads {
        0 => {
            let cores: Vec<usize> = ds_lane::cpu::cores().into_iter().map(|c| c.0).collect();
            let all = if cores.is_empty() { std::thread::available_parallelism().map_or(8, |n| n.get()) } else { cores.len() };
            // the caller computes too; the fastest CPU is left to it
            (all.saturating_sub(4).max(1), cores.into_iter().skip(1).collect())
        }
        n => (n, Vec::new()),
    };
    // DSRS_CPU_F32=1: the experts of a window with rows in f32 as before, not in 16 bits
    let isa = if std::env::var_os("DSRS_CPU_F32").is_some() { Isa::detect().min(Isa::Avx2) } else { Isa::detect() };
    let lane = Lane::new(LaneConfig { threads, cores, spin_us: 30_000, clamp, isa, ..Default::default() }).map_err(|e| e.to_string())?;
    Ok(Arc::new(Mutex::new(lane)))
}

/// Expert slots of a stage that are kept free for what a running window turns out to need.
const SPARE: usize = 32;

/// KV rows per seat and layer (a ring; the attention window is 128).
pub(crate) const RING: usize = 256;

/// What one layer produced in one pass (kept only while [`Stage::trace`] is on; for comparisons with a ds-ref dump).
pub struct LayerTrace {
    pub layer: usize,
    pub p0: usize,
    /// Streams leaving the layer, T x 4 x 5120.
    pub h: Vec<f32>,
    /// Pre vectors leaving the layer, T x 4.
    pub pre: Vec<f32>,
    /// Router picks, largest biased score first.
    pub picks: Vec<[usize; 6]>,
    /// Compressed rows attended (empty for window-only layers).
    pub comp: Vec<Vec<usize>>,
}

/// Tests: gives the inputs of layer `l` for positions `p0..p0+t` (streams t x 4 x 5120, pre vectors t x 4) in place of what the
/// layer before it produced, so every layer is checked on the reference's own inputs.
pub type InputHook = Arc<dyn Fn(usize, usize, usize) -> Result<(Vec<f32>, Vec<f32>), String> + Send + Sync>;

#[derive(Default)]
pub(crate) struct Seat {
    /// Positions held.
    pub pos: usize,
    /// One past the highest position written since the seat was empty: the KV rings hold the rows below it.
    pub top: usize,
    /// Positions before these have lost their window rows, and their compressor inputs: a conversation that was cut back since had written over
    /// them.
    pub lost: [usize; 2],
    /// Token ids of the positions (the Engram layers hash up to 3 earlier ones).
    pub tokens: Vec<u32>,
    /// The conversation goes on from a saved state at this position (0: from none); it cannot be cut back behind it.
    pub from: usize,
    /// That state had no window rows of the layers from the last KV source on.
    pub short: bool,
}

/// The rows one conversation adds in a window.
#[derive(Clone, Copy, Debug)]
pub struct Run<'a> {
    pub seat: usize,
    pub p0: usize,
    pub tokens: &'a [u32],
}

/// The table rows of the Engram layers of a window, read while it runs.
struct WindowRows<'a> {
    host: &'a Model,
    reader: Option<&'a RowReader>,
    seats: &'a [Seat],
    runs: &'a [Run<'a>],
    /// Which of the model's Engram layers the graph has.
    layers: Vec<usize>,
    started: Vec<RowTicket>,
}

struct Sink(RowsTo);

impl RowSink for Sink {
    fn put(&self, at: usize, row: &[u8]) {
        self.0.put(at, row);
    }
    fn end(&self) {
        self.0.end();
    }
}

// SAFETY: a batch does not use its sink after its end, and `wait` waits for the end of every batch.
unsafe impl EngramRows for WindowRows<'_> {
    fn start(&mut self, k: usize, to: RowsTo) -> Result<(), String> {
        let (Some(reader), Some(&li)) = (self.reader, self.layers.get(k)) else { return Err("no table rows for an Engram layer".into()) };
        let mut want = Vec::new();
        for r in self.runs {
            for p in r.p0..r.p0 + r.tokens.len() {
                want.extend(self.host.hash.rows(li, &self.seats[r.seat].tokens, p));
            }
        }
        self.started.push(reader.start_to(&want, Arc::new(Sink(to))).map_err(|e| e.to_string())?);
        Ok(())
    }

    fn wait(&mut self) -> Result<(), String> {
        let Some(reader) = self.reader else { return Ok(()) };
        self.started.drain(..).fold(Ok(()), |r, t| {
            let one = reader.wait(t).map(|_| ()).map_err(|e| e.to_string());
            r.and(one)
        })
    }
}

impl Drop for WindowRows<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// The picks of a window (layers x t x 6), which of them count less, and its t.
type Due = (Vec<i32>, Vec<bool>, usize);

/// The host's part of a running window; `l0`: the graph's first layer in the stage.
struct Serving<'a> {
    experts: &'a mut Experts,
    lane: &'a Mutex<Lane>,
    l0: usize,
    /// What else there is to do.
    idle: &'a mut dyn FnMut(),
    /// The bookkeeping that was put off until the graph has started ([`Stage::late`]), and of which window it is, unless there was time for that before.
    late: bool,
    due: Option<Due>,
    failed: &'a mut Option<String>,
    start: Instant,
    sub: Sub,
}

impl Serving<'_> {
    /// Tell the CPU's threads what they will probably compute soon, unless a read has them now.
    fn tell(&mut self) {
        if let Ok(mut lane) = self.lane.try_lock() {
            self.experts.tell(&mut lane);
        }
    }

    /// It comes before anything that this window does with the experts.
    fn count(&mut self) {
        if std::mem::take(&mut self.late) {
            let t0 = Instant::now();
            if let Err(e) = self.experts.beside(self.due.as_ref().map(|(picks, light, t)| (&picks[..], &light[..], *t))) {
                *self.failed = Some(e);
            }
            if self.due.is_some() {
                let [took, at] = [t0, self.start].map(|t| t.elapsed().as_secs_f64() * 1e3);
                crate::log(|| format!("  the window before counted in {took:.3} ms, {at:.3} after the start"));
            }
        }
    }
}

impl Serve for Serving<'_> {
    fn picked(&mut self, p: &Picked) -> Result<(), String> {
        self.count();
        self.experts.picked(p, self.sub)?; // only in a stage of one graph
        if p.misses == 0 {
            self.tell();
        }
        Ok(())
    }
    fn compute(&mut self, m: Miss, y: &mut [f32]) -> Result<(), String> {
        self.count();
        self.experts.serve(&mut self.lane.lock().unwrap_or_else(PoisonError::into_inner), self.l0, &m, y)
    }
    fn answered(&mut self) {
        self.tell();
    }
    fn idle(&mut self) {
        (self.idle)();
        self.count();
    }
}

/// What a CUDA device holds of a stage: all of it, or one of two halves.
pub(crate) struct Card {
    device: i32,
    /// One graph for all layers, or one per layer (tests).
    groups: Vec<StageGpu>,
    /// Per layer: the choice of compressed rows it reads.
    sel: Vec<Option<Arc<Selection>>>,
    pub(crate) reader: Reader,
    /// Work memory for reads when there are no expert slots to lend. It stays: making it takes 0.2 to 0.4 s.
    pub(crate) room: Option<ds_cuda::DevBuf>,
}

impl Card {
    pub(crate) fn device(&self) -> i32 {
        self.device
    }

    /// The window rows of a seat in the `i`-th layer.
    pub(crate) fn ring(&self, i: usize, seat: usize) -> Result<*mut std::ffi::c_void, String> {
        let per_group = self.groups[0].layers().len();
        self.groups[i / per_group].layers()[i % per_group].window(seat, RING)
    }
}

/// The layers of a stage on a device, before their graphs exist.
struct Loaded {
    gpu: Vec<LayerGpu>,
    /// KV sources whose rows the layers read, and the choice of rows they share.
    stores: Vec<(usize, Arc<KvSource>)>,
    choice: Option<Arc<Selection>>,
    reader: Reader,
    dense_bytes: usize,
}

/// The trunk layers `layers`.
pub struct Stage {
    pub(crate) host: Arc<Model>,
    pub(crate) layers: Range<usize>,
    /// One or two.
    pub(crate) cards: Vec<Card>,
    /// Layers of a graph.
    per_group: usize,
    pub(crate) experts: Experts,
    pub(crate) lane: Arc<Mutex<Lane>>,
    /// The CPU's part of a read, from the first one on.
    pub(crate) helper: Option<Helper>,
    pub(crate) engram: Option<Arc<RowReader>>,
    pub(crate) seats: Vec<Seat>,
    pub(crate) max_pos: usize,
    /// VRAM that a read leaves free for others.
    pub(crate) leave_vram: usize,
    /// Pictures of the conversation that is read now or next ([`crate::Engine::show`]).
    pub(crate) pictures: Vec<PictureRows>,
    /// The read that runs now.
    pub(crate) job: Option<Job>,
    /// Where two cards give each other their parts of a sum while they read.
    pub(crate) sums: Option<Arc<Locked>>,
    pub(crate) read_times: ReadTimes,
    pub(crate) sub: Sub,
    pub times: StageTimes,
    /// Bytes of dense weights on the GPU.
    pub dense_bytes: usize,
    /// Some = append a [`LayerTrace`] per layer and pass (needs `per_layer`).
    pub trace: Option<Vec<LayerTrace>>,
    /// While a long text is read: makes dense matrices from what the layers see.
    pub(crate) maker: Option<Arc<Maker>>,
    /// First positions of the texts of the next read, if it is several, each for itself (whole.rs). In the stage that ends the trunk, `left` has what all of their rows left.
    pub(crate) texts: Vec<usize>,
    pub(crate) left: Option<Arc<Taken>>,
    pub inputs: Option<InputHook>,
    follows: bool,
    /// Of the last window, until [`Stage::rest`].
    due: Option<Due>,
    /// DSRS_LATE=1: a window that finds this undone does not do it first, but while its graph runs: 0.1 ms that the graph would have waited for.
    pub(crate) late: bool,
    /// Why that failed; the next window tells.
    failed: Option<String>,
}

/// What a window leaves after `next` ran on what `before` left.
pub(crate) fn merge(before: Option<WindowOut>, mut next: WindowOut) -> WindowOut {
    if let Some(b) = before {
        for (n, b) in next.taps.iter_mut().zip(b.taps) {
            if n.is_empty() {
                *n = b;
            }
        }
    }
    next
}

impl Stage {
    /// `head`: first layer of the chain of stages this one belongs to (its own first layer for a stage on its own). A stage that
    /// starts between a KV source and its readers takes them over from the stage before it; that one gets `next` = the first layer
    /// of this one. `lane`: the CPU expert kernels, shared by the stages of a process.
    pub(crate) fn new(host: Arc<Model>, head: usize, layers: Range<usize>, next: Option<usize>, o: &StageOpts, lane: Arc<Mutex<Lane>>, progress: &mut dyn FnMut(&str)) -> Result<Stage, String> {
        let c = &host.cfg;
        check_range(&(head..layers.end), &c.ratios, &c.kv_src, &c.ix_src, c.cand_src)?;
        let alone = |r: Range<usize>| check_range(&r, &c.ratios, &c.kv_src, &c.ix_src, c.cand_src).is_ok();
        let follows = !alone(layers.clone());
        let followed = next.is_some_and(|n| !alone(n..c.n_layers));
        if o.per_layer && (follows || followed) {
            return Err("a graph per layer needs stages that start at a source layer".into());
        }
        if (c.dim, c.hc, c.head_dim, c.q_lora) != (D, HC, HD, Q_LORA) || c.ix_topk > TOPK || c.window != 128 {
            return Err("model shape differs from the one the kernels are built for".into());
        }
        if o.seats == 0 || o.max_pos == 0 {
            return Err("a stage needs at least one conversation of one position".into());
        }
        if let Some(n) = longest(&layers, &c.ix_src, c.cand_src, c.ratios[c.cand_src] * c.cand_blocks * c.cand_block).filter(|&n| o.max_pos > n) {
            return Err(format!("a stage that begins at layer {}, behind layer {}, can have conversations of up to {n} tokens, not {}", layers.start, c.cand_src, o.max_pos));
        }
        let pair = match o.devices.len() {
            1 => false,
            2 if follows || followed => return Err("two cards share a stage only if it begins and ends at a source layer".into()),
            2 => true,
            n => return Err(format!("a stage on {n} devices")),
        };
        let t0 = Instant::now();
        let mut loaded = Vec::new();
        for (k, &d) in o.devices.iter().enumerate() {
            set_device(d)?;
            loaded.push(Stage::load(&host, &layers, o, |l| if pair { Share::halves(l)[k].clone() } else { Share::WHOLE })?);
        }
        progress(&format!("layers {layers:?}: dense weights read and on the card in {:.1} s", t0.elapsed().as_secs_f64()));
        let latest = |v: &[usize], l: usize| v.iter().copied().filter(|&s| s <= l).max();
        let spare = if o.per_layer { 0 } else { std::env::var("DSRS_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(SPARE) };
        let mut experts = Experts::new(&host, layers.clone(), &o.devices, o.expert_bytes, o.ram_bytes, o.leave_ram, o.counts.as_ref().map(|c| &c[..]), spare, progress)?;
        let per_group = if o.per_layer { 1 } else { layers.len() };
        let marks: Vec<Mark> = layers.clone().map(|l| Mark { tap: TAPPED.iter().position(|&t| t == l), last: l + 1 == c.n_layers, first: l == 0 }).collect();
        let ends = (0..if pair { layers.len() / per_group } else { 0 }).map(|_| PairEnd::both(per_group)).collect::<Result<Vec<_>, _>>()?;
        let end = |g: usize, k: usize| ends.get(g).map(|e| e[k].clone());
        let (mut cards, mut dense_bytes) = (Vec::new(), 0);
        for (k, (&device, Loaded { gpu, stores, choice, reader, dense_bytes: dense })) in o.devices.iter().zip(loaded).enumerate() {
            set_device(device)?;
            let side = |l: usize| -> Option<SideSpec> {
                let src = latest(&c.kv_src, l)?;
                let store = stores.iter().find(|x| x.0 == src)?.1.clone();
                Some(SideSpec { store, sel: choice.clone()?, ratio: c.ratios[src], cand_block: c.cand_block })
            };
            let blobs = experts.blobs(k);
            let mut groups = Vec::new();
            if o.per_layer {
                for (i, ((g, b), m)) in gpu.into_iter().zip(&blobs).zip(&marks).enumerate() {
                    groups.push(StageGpu::new(vec![g], std::slice::from_ref(b), std::slice::from_ref(m), None, None, end(i, k))?);
                }
            } else {
                groups.push(StageGpu::new(gpu, &blobs, &marks, side(layers.start).filter(|_| follows), next.and_then(side).filter(|_| followed), end(0, k))?);
            }
            let sel = layers.clone().map(|l| choice.clone().filter(|_| c.ratios[l] > 0)).collect();
            cards.push(Card { device, groups, sel, reader, room: None });
            dense_bytes += dense;
        }
        let t0 = Instant::now();
        experts.fill_all()?;
        if spare > 0 && experts.can_feed() {
            let mut feeds = Vec::new();
            for c in cards.iter_mut().rev() {
                set_device(c.device)?;
                let f = Arc::new(Feed::new(layers.len())?);
                if c.groups[0].set_feed(f.clone())? {
                    feeds.insert(0, f);
                }
            }
            if feeds.len() == cards.len() {
                experts.set_feeds(feeds)?;
            }
        }
        progress(&format!("layers {layers:?}: experts copied into VRAM in {:.1} s", t0.elapsed().as_secs_f64()));
        let engram = if layers.clone().any(|l| c.engram_layers.contains(&l)) {
            let mut r = RowReader::for_tensor(&host.set, &host.engram_table).map_err(|e| e.to_string())?;
            // the rows of long reads through a mapping of the file, with so many threads (0: with those of the windows)
            let n = std::env::var("DSRS_ROW_MAP").map_or(Ok(8), |n| n.parse::<usize>().map_err(|_| format!("DSRS_ROW_MAP is a number of threads, not {n:?}")))?;
            if n > 0 {
                r.map_bulk(n).map_err(|e| e.to_string())?;
            }
            if r.row_bytes() > ENG_ROW_SLOT {
                return Err(format!("Engram rows of {} bytes", r.row_bytes()));
            }
            Some(Arc::new(r))
        } else {
            None
        };
        let seats = (0..o.seats).map(|_| Seat::default()).collect();
        let late = std::env::var_os("DSRS_LATE").is_some() && experts.has_feeds();
        let mut s = Stage { host, layers, cards, per_group, experts, lane, helper: None, engram, seats, max_pos: o.max_pos, leave_vram: o.leave_vram, pictures: Vec::new(), job: None, sums: None, read_times: ReadTimes::default(), sub: Sub::default(), times: StageTimes::default(), dense_bytes, trace: None, maker: None, texts: Vec::new(), left: None, inputs: None, follows, due: None, late, failed: None };
        s.set_table()?;
        Ok(s)
    }

    /// Dense weights and conversation rows of `layers` on the current device; `share`: what of each layer this device computes.
    fn load(host: &Arc<Model>, layers: &Range<usize>, o: &StageOpts, share: impl Fn(usize) -> Share) -> Result<Loaded, String> {
        let c = &host.cfg;
        let topk = host.opts.ix_topk.unwrap_or(c.ix_topk);
        let cand_blocks = host.opts.cand_blocks.unwrap_or(c.cand_blocks);
        let latest = |v: &[usize], l: usize| v.iter().copied().filter(|&s| s <= l).max();
        let comp_rows = |l: usize| o.max_pos.div_ceil(c.ratios[l]);
        let blocks = |rows: usize| rows.div_ceil(c.cand_block);
        // compressed rows, keys and choices, shared between the layers that make and read them
        let most = layers.clone().filter(|&l| c.ratios[l] > 0).map(comp_rows).max();
        let work = match most {
            Some(n) => Some(CompWork::new(n, blocks(n))?),
            None => None,
        };
        let mut stores: Vec<(usize, Arc<KvSource>)> = Vec::new();
        for l in layers.clone().filter(|&l| c.ratios[l] > 0) {
            let src = latest(&c.kv_src, l).unwrap(); // before the first layer: filled by the stage before
            if stores.iter().all(|x| x.0 != src) {
                stores.push((src, KvSource::with_seats(comp_rows(src), o.seats)?));
            }
        }
        // one choice after the other in one place: a layer reads the choice of the last index source before it
        let choice = match most {
            Some(n) => Some(Selection::new(blocks(n))?),
            None => None,
        };
        let engram_type = host.engram_table.ty.id();
        let mut gpu: Vec<LayerGpu> = Vec::with_capacity(layers.len());
        let mut dense_bytes = 0;
        for l in layers.clone() {
            let ratio = c.ratios[l];
            let engram = c.engram_layers.contains(&l);
            let name = |s: &str| format!("blk.{l}.{s}");
            let ty = |s: &str| host.set.require_tensor(&name(s)).map(|t| t.ty.id()).map_err(|e| e.to_string());
            let cfg = LayerCfg {
                eps: c.eps,
                hc_eps: c.hc_eps,
                route_scale: c.route_scale,
                swiglu_limit: c.swiglu_limit,
                hc_iters: c.hc_iters as i32,
                freqs: if ratio > 0 { host.freqs_comp.clone() } else { host.freqs_win.clone() },
                max_pos: o.max_pos,
                max_comp: 0, // the rows are in the KvSource
                fmt_exp_gu: ty("ffn_gate_exps.weight")?,
                fmt_exp_down: ty("ffn_down_exps.weight")?,
                fmt_engram_rows: if engram { engram_type } else { 0 },
                share: share(l),
            };
            let mut get = |s: &str| match host.set.tensor(&name(s)) {
                None => Ok(None),
                Some(t) => match o.dense.as_ref().map_or(Ok(None), |d| d.get(&name(s)))? {
                    Some(d) => Ok(Some(d)),
                    None => Ok(Some(Tensor { fmt: t.ty.id(), bytes: host.set.read_tensor(t).map_err(|e| e.to_string())? })),
                },
            };
            let ws = WsOpts { ring: RING, seats: o.seats, share: if o.per_layer { None } else { gpu.first() } };
            let mut g = LayerGpu::new_in(&cfg, &ws, &mut get).map_err(|e| format!("blk.{l}: {e}"))?;
            if g.has_engram() != engram {
                return Err(format!("blk.{l}: Engram tensors and the Engram layer list disagree"));
            }
            if ratio > 0 {
                let src = latest(&c.kv_src, l).unwrap();
                let store = stores.iter().find(|x| x.0 == src).unwrap().1.clone();
                let pick = choice.clone().unwrap();
                let is_index = c.ix_src.contains(&l);
                let cc = CompCfg {
                    eps: c.eps,
                    ratio,
                    is_source: src == l,
                    is_index,
                    cand: if l == c.cand_src { CandRole::Make } else if is_index && l > c.cand_src { CandRole::Use } else { CandRole::None },
                    topk,
                    cand_blocks,
                    cand_block: c.cand_block,
                    freqs: host.freqs_comp.clone(),
                };
                let k = CompGpu::new_in(&cc, store, pick, work.clone(), &mut get).map_err(|e| format!("blk.{l}: {e}"))?;
                dense_bytes += k.weight_bytes;
                g.attach_comp(k)?;
            }
            dense_bytes += g.dense_bytes;
            gpu.push(g);
        }
        let reader = Reader::new(host, layers.clone(), &share, &gpu, stores.clone(), topk, cand_blocks)?;
        Ok(Loaded { gpu, stores, choice, reader, dense_bytes })
    }

    /// Give the graphs the addresses of all experts that are in VRAM now. Only between windows.
    pub(crate) fn set_table(&mut self) -> Result<(), String> {
        let per_group = self.per_group * ds_cuda::stage::NEXPERTS;
        for (k, c) in self.cards.iter_mut().enumerate().rev() {
            set_device(c.device)?;
            c.groups.iter_mut().zip(self.experts.table(k).chunks(per_group)).try_for_each(|(g, t)| g.set_table(t))?;
        }
        Ok(())
    }

    /// A card, with its device the current one.
    pub(crate) fn card(&self, k: usize) -> Result<&Card, String> {
        set_device(self.cards[k].device)?;
        Ok(&self.cards[k])
    }

    /// The last KV source of the trunk.
    pub(crate) fn last_source(&self) -> usize {
        self.cards[0].reader.last_source()
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// Positions a seat holds (= the position its next rows must start at).
    pub fn pos(&self, seat: usize) -> usize {
        self.seats[seat].pos
    }

    pub fn seats(&self) -> usize {
        self.seats.len()
    }

    /// Expert slots: (slots, slots in use).
    pub fn cache_fill(&self) -> (usize, usize) {
        self.experts.fill()
    }

    pub fn take_cache_stats(&mut self) -> CacheStats {
        std::mem::take(&mut self.experts.stats)
    }

    /// Graphs captured so far.
    pub fn graphs(&self) -> usize {
        self.cards.iter().flat_map(|c| &c.groups).map(|g| g.graphs()).sum()
    }

    /// Shortcuts for experts that are not in VRAM, for the windows and reads from now on. A stage starts without.
    pub fn set_sub(&mut self, s: Sub) {
        self.sub = s;
        self.cards.iter_mut().flat_map(|c| &mut c.groups).for_each(|g| g.sub = s);
    }

    /// Keep the first `n` positions of a seat. The KV rows are a ring of 256, so in a longer conversation only the last 128 positions
    /// can be taken back, and a cut through a compressor group (odd `n`) only within the last 15; `n` = 0 always works.
    pub fn truncate(&mut self, seat: usize, n: usize) -> Result<(), String> {
        let s = self.seats.get_mut(seat).ok_or("no such seat")?;
        if n > s.pos {
            return Err(format!("truncate to {n}: the seat holds {} positions", s.pos));
        }
        if !s.holds(n) {
            return Err(format!("truncate from {} to {n}: the KV rows of that position are gone, start again or use a saved state", s.pos));
        }
        s.cut(n);
        Ok(())
    }

    /// Start new conversations (the expert slots stay: they hold weights only).
    pub fn reset(&mut self) {
        let _ = self.read_end(false);
        for s in &mut self.seats {
            *s = Seat::default();
        }
    }

    /// Run the next positions of one or more seats (at most 8 rows together) through the layers of this stage: `h` = the
    /// streams entering the first layer (T x 4 x 5120), `pre` = the lagged pre vectors (T x 4). Returns both as they leave the last
    /// layer (or the output rows, at the trunk's end) and the taps. After an error every seat stands where it was. `before`: the
    /// stage before this one in the same process, which has just run the same window.
    pub fn run(&mut self, runs: &[Run], h: &[f32], pre: &[f32], before: Option<&Stage>, idle: &mut dyn FnMut()) -> Result<WindowOut, String> {
        for (i, r) in runs.iter().enumerate() {
            let s = self.seats.get(r.seat).ok_or("no such seat")?;
            if r.p0 != s.pos {
                return Err(format!("stage run at position {}, seat {} holds {}", r.p0, r.seat, s.pos));
            }
            if r.p0 + r.tokens.len() > self.max_pos {
                return Err(format!("context full: position {} of {}", r.p0 + r.tokens.len(), self.max_pos));
            }
            if r.tokens.is_empty() || runs[..i].iter().any(|q| q.seat == r.seat) {
                return Err("every seat of a window needs its own rows".into());
            }
            if !s.sees(r.p0) {
                return Err(format!("position {} of seat {}: only a bulk read can go on from its saved state", r.p0, r.seat));
            }
        }
        for r in runs {
            let s = &mut self.seats[r.seat];
            s.tokens.extend_from_slice(r.tokens);
            s.top = s.top.max(r.p0 + r.tokens.len()); // also when the window fails: its rows may be written
        }
        let out = self.window(runs, h, pre, before, idle);
        for r in runs {
            let s = &mut self.seats[r.seat];
            match out {
                Ok(_) => s.pos += r.tokens.len(),
                Err(_) => s.tokens.truncate(r.p0),
            }
        }
        out
    }

    fn window(&mut self, runs: &[Run], h: &[f32], pre: &[f32], before: Option<&Stage>, idle: &mut dyn FnMut()) -> Result<WindowOut, String> {
        let shape: Vec<(usize, usize, usize)> = runs.iter().map(|r| (r.seat, r.p0, r.tokens.len())).collect();
        let t: usize = shape.iter().map(|s| s.2).sum();
        let rows = Row::seats(&shape)?;
        let rows = &rows[..t];
        if h.len() != t * HC * D || pre.len() != t * HC {
            return Err(format!("stage run: T = {t}, {} stream values, {} pre values", h.len(), pre.len()));
        }
        self.quiet()?;
        if !self.late {
            self.rest();
        }
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        self.card(0)?;
        if self.follows {
            let b = &before.ok_or("this stage needs the one before it")?.cards[0];
            self.cards[0].groups[0].take_side(&b.groups[b.groups.len() - 1], rows)?;
        }
        let t0 = Instant::now();
        let (cards, per_group) = (&mut self.cards, self.per_group);
        let mut set = |k: usize, l: usize, e: usize, p| cards[k].groups[l / per_group].set_expert(l % per_group, e, p);
        let (mut late, mut due) = (self.late, self.due.take());
        self.experts.before(due.as_ref().map(|d| (&d.0[..], d.2)), &mut set)?;
        let first = self.experts.first();
        self.cards.iter_mut().flat_map(|c| &mut c.groups).for_each(|g| g.first = first);
        self.times.experts += t0.elapsed().as_secs_f64();
        let mut o: Option<WindowOut> = None;
        let mut all = Vec::with_capacity(self.layers.len() * t * KE);
        let mut picks = Vec::new();
        let mut wt = WindowTime::default();
        for g in 0..self.cards[0].groups.len() {
            let l0 = g * self.per_group;
            let given;
            let (h, pre) = match &self.inputs {
                Some(_) if self.per_group != 1 => return Err("layer inputs need a stage built with per_layer".into()),
                Some(f) => {
                    given = f(self.layers.start + l0, runs[0].p0, t)?;
                    (&given.0[..], &given.1[..])
                }
                None => o.as_ref().map_or((h, pre), |o| (&o.h[..], &o.pre[..])),
            };
            let at = self.layers.start + l0;
            let mut eng = WindowRows { host: &self.host, reader: self.engram.as_deref(), seats: &self.seats, runs, layers: engram_layers(&self.host, at..at + self.per_group), started: Vec::new() };
            let (late, due) = (std::mem::take(&mut late), due.take());
            let mut serve = Serving { experts: &mut self.experts, lane: &self.lane, l0, idle: &mut *idle, late, due, failed: &mut self.failed, start: t0, sub: self.sub };
            let out = match &mut self.cards[..] {
                [a, b] => a.groups[g].run_pair(&mut b.groups[g], rows, h, pre, &mut eng, &mut picks, &mut serve, &mut wt)?,
                c => c[0].groups[g].run(rows, h, pre, &mut eng, &mut picks, &mut serve, &mut wt)?,
            };
            serve.count(); // if the graph has never kept the host waiting
            if let Some(tr) = &mut self.trace {
                if self.per_group != 1 {
                    return Err("a trace needs a stage built with per_layer".into());
                }
                let comp = (0..t).map(|r| self.cards[0].sel[l0].as_ref().map_or(Ok(Vec::new()), |s| s.rows(r))).collect::<Result<Vec<_>, _>>()?;
                let mut h = out.h.clone();
                if h.is_empty() {
                    h.resize(t * HC * D, 0.0); // behind the last layer they stay on the card
                    self.cards[0].groups[g].layers()[0].download(Buf::HOut, &mut h)?;
                }
                tr.push(LayerTrace {
                    layer: self.layers.start + l0,
                    p0: runs[0].p0,
                    h,
                    pre: out.pre.clone(),
                    picks: picks.chunks(KE).map(|p| std::array::from_fn(|i| p[i] as usize)).collect(),
                    comp: comp.into_iter().map(|v| v.into_iter().map(|x| x as usize).collect()).collect(),
                });
            }
            all.extend_from_slice(&picks);
            o = Some(merge(o, out));
        }
        crate::log(|| {
            let [all, launch, engram, host, feed] = [t0.elapsed().as_secs_f64(), wt.launch, wt.engram, wt.host, wt.feed].map(|s| s * 1e3);
            format!("  graph {all:.3} ms, launch {launch:.3}, Engram {engram:.3}, {} experts here {host:.3}, copies {feed:.3}", wt.misses)
        });
        self.experts.count(all.len(), &wt);
        self.due = Some((all, std::mem::take(&mut wt.light), t));
        self.times.launch += wt.launch;
        self.times.engram += wt.engram;
        self.times.gpu += wt.wait;
        self.times.cpu += wt.host;
        self.times.experts += wt.feed;
        self.times.calls += 1;
        self.times.rows += t as u64;
        o.ok_or_else(|| "a stage without layers".into())
    }

    /// What is left to do after a window, once its output is on its way: count the experts it used, and start copies for the next ones. The
    /// next window or read does it first if nobody has called this (a window with DSRS_LATE: while its graph runs).
    pub fn rest(&mut self) {
        let Some((picks, light, t)) = self.due.take() else { return };
        let t0 = Instant::now();
        // copies into the slots of experts that a read looks at must wait for it
        if let Err(e) = self.quiet() {
            self.failed = Some(e);
            return;
        }
        let (cards, per_group) = (&mut self.cards, self.per_group);
        if let Err(e) = self.experts.after(&picks, &light, t, &mut |k, l, e, p| cards[k].groups[l / per_group].set_expert(l % per_group, e, p)) {
            self.failed = Some(e);
        }
        self.times.experts += t0.elapsed().as_secs_f64();
    }

    /// Before a read: experts that have come since the last window.
    pub(crate) fn enter_experts(&mut self) -> Result<(), String> {
        let (cards, per_group) = (&mut self.cards, self.per_group);
        self.experts.before_read(&mut |k, l, e, p| cards[k].groups[l / per_group].set_expert(l % per_group, e, p))
    }

    /// GPU milliseconds of the window that ran last (its shape: `r`), `repeats` times back to back. Every expert it used must be in VRAM.
    pub fn graph_ms(&mut self, r: Run, repeats: usize) -> Result<f64, String> {
        self.card(0)?;
        let rows = Row::seats(&[(r.seat, r.p0, r.tokens.len())])?;
        let rows = &rows[..r.tokens.len()];
        match &mut self.cards[..] {
            [a, b] => a.groups.iter_mut().zip(&mut b.groups).map(|(a, b)| a.time_pair(b, rows, repeats)).sum(),
            c => c[0].groups.iter_mut().map(|g| g.time(rows, repeats)).sum(),
        }
    }

    /// Who reads the table rows of the Engram layers here ahead of a window.
    pub(crate) fn table(&self) -> Option<Table> {
        Some(Table { reader: self.engram.clone()?, layers: engram_layers(&self.host, self.layers.clone()) })
    }
}

/// The table rows of the Engram layers of a stage.
pub(crate) struct Table {
    reader: Arc<RowReader>,
    /// Which of the model's Engram layers.
    layers: Vec<usize>,
}

impl Table {
    /// The last of `tokens` will soon be in a window: read its rows ahead.
    pub(crate) fn expect(&self, host: &Model, tokens: &[u32]) -> Result<(), String> {
        let Some(p) = tokens.len().checked_sub(1) else { return Ok(()) };
        let rows: Vec<u64> = self.layers.iter().flat_map(|&li| host.hash.rows(li, tokens, p)).collect();
        self.reader.fetch(&rows).map_err(|e| e.to_string())
    }
}

/// Which of the model's Engram layers are among the trunk layers `r`.
fn engram_layers(host: &Model, r: Range<usize>) -> Vec<usize> {
    host.cfg.engram_layers.iter().enumerate().filter(|(_, l)| r.contains(l)).map(|(i, _)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::{check_range, longest};

    /// The V4.1 Flash layout (GGUF metadata: compress ratios, KV sources, index sources, candidate source).
    fn ok(r: std::ops::Range<usize>) -> Result<(), String> {
        let ratios: Vec<usize> = [0, 0].into_iter().chain([2; 18]).chain([1; 20]).collect();
        check_range(&r, &ratios, &[2, 8, 14, 20], &[2, 8, 14, 20, 24, 28, 32, 36], 20)
    }

    #[test]
    fn only_source_layers_can_start_a_stage() {
        let good: Vec<usize> = (0..40).filter(|&s| ok(s..40).is_ok()).collect();
        assert_eq!(good, vec![0, 1, 2, 8, 14, 20]);
        assert!(ok(0..20).is_ok() && ok(20..40).is_ok());
        // layers 24, 28, 32 and 36 are index sources but read the KV rows and candidate blocks of layer 20
        assert!(ok(24..40).unwrap_err().contains("KV source"));
        assert!(ok(0..41).is_err() && ok(5..5).is_err());
    }

    /// Layer 20 makes the candidate blocks, 24, 28, 32 and 36 obey them.
    #[test]
    fn a_stage_behind_the_candidate_blocks_has_short_conversations() {
        let of = |r| longest(&r, &[2, 8, 14, 20, 24, 28, 32, 36], 20, 16_384);
        assert_eq!([of(0..20), of(20..40), of(14..30), of(37..40)], [None; 4]);
        assert_eq!([of(21..40), of(30..40), of(36..37)], [Some(16_384); 3]);
    }
}
