//! The routed experts of a stage: their bytes in host RAM (as many as `ram_bytes` holds, the rest stays in the GGUF files), the
//! most used ones in VRAM slots, and threads that copy newly popular ones into slots while windows run. An expert that is not
//! in VRAM when a window picks it is computed on the CPU. When RAM is too small for all of them, most of those in VRAM have no copy
//! there; the threads write those that are used least back to RAM, over the copies of others that are in VRAM. When two cards share
//! the layers, a slot has a half on each: one half of the expert's hidden units, as the cards compute them (ds_cuda::layer::Share).
//!
//! While a window runs, every layer also tells which experts the layer after the next one will probably pick (ds_cuda::stage::Picked). Those
//! that are not in VRAM and can still come in time are copied into slots that are kept free for them. Of the others the CPU's threads fetch the likeliest into their caches.
//!
//! What a running graph uses stays as it is, by three rules. An expert loses its slot only between two windows, and the next graph drops its address before its first
//! layer. While a graph runs, copies go only into slots that were free when it began, which its table does not name. A host copy is overwritten only after its expert
//! has lost its `home`, by the thread that also serves the graph.

use ds_cuda::layer::Share;
use ds_cuda::read_moe::ExpertPtrs;
use ds_cuda::layer::TMAX;
use ds_cuda::stage::{set_device, BlobAt, Feed, Miss, Mover, Picked, Sub, WindowTime, AHEAD, KE, NEXPERTS};
use ds_cuda::{DevBuf, HostBuf};
use ds_lane::{Arith, Expert, Lane, Pick, MAX_ROWS};
use ds_quant::QuantFormat;
use ds_ref::Model;
use ds_store::{layer_experts, BlobLayout, CacheConfig, ExpertArena, ExpertCache, ExpertFiles, Held, HostMem, LoadOpts, PageMem, NO_SLOT};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Experts on their way at the same time: into VRAM, and back to host memory.
const IN_FLIGHT: usize = 16;
const SAVES: usize = 8;
/// Back to host memory where some experts are only in the files: those that a conversation uses come from there one after the other.
const SAVES_SHORT: usize = 16;
/// What a use of an expert counts for its place in VRAM if the shortcuts ([`ds_cuda::stage::Sub`]) would have done without it: a miss costs no
/// time then, but some quality.
const LIGHT: f32 = 0.3;
/// Threads for each card and direction: while one wakes up after its copy, the next copy runs already.
const MOVERS: usize = 2;
/// Bytes of one allocation of host memory for experts.
const PIECE: usize = 1 << 30;
/// Threads that put the host copies into the order of two cards.
const CUTTERS: usize = 8;
/// Threads that read experts from the files while the engine runs: more than a disk answers at once does not help.
const READERS: usize = 16;
/// Experts from the files that stay in ordinary memory, for the next windows and for the threads that copy them: as many as there is room for beside `ROOM` bytes that
/// stay free, within these bounds. (A read of a prompt takes as many as a layer lacks.)
const PLACES: std::ops::RangeInclusive<usize> = 64..=1024;
const ROOM: u64 = 6 << 30;

/// Counters since the last take.
#[derive(Default, Clone, Copy, Debug)]
pub struct CacheStats {
    /// (row, expert) picks.
    pub lookups: u64,
    /// Picks that were in VRAM.
    pub hits: u64,
    /// Picks that gave way to an expert in VRAM, and picks left out ([`crate::EngineOpts::sub`]).
    pub replaced: u64,
    pub left_out: u64,
    /// Experts computed on the CPU (one that several rows of a window share counts once).
    pub cpu_experts: u64,
    /// Of those, experts whose bytes were read from the files.
    pub file_experts: u64,
    /// Seconds in the CPU kernels, and in reading files for them.
    pub cpu_s: f64,
    pub read_s: f64,
    /// Experts copied into VRAM, and back to host memory.
    pub copies: u64,
    pub saves: u64,
    /// Experts sent for because a later layer of the window would probably pick them, and those that the window did use.
    pub ahead: u64,
    pub used: u64,
}

impl CacheStats {
    pub fn add(&mut self, o: &CacheStats) {
        self.lookups += o.lookups;
        self.hits += o.hits;
        self.replaced += o.replaced;
        self.left_out += o.left_out;
        self.cpu_experts += o.cpu_experts;
        self.file_experts += o.file_experts;
        self.cpu_s += o.cpu_s;
        self.read_s += o.read_s;
        self.copies += o.copies;
        self.saves += o.saves;
        self.ahead += o.ahead;
        self.used += o.used;
    }
}

/// What a card holds of an expert.
struct Part {
    share: Share,
    /// Where it begins in the host copy.
    from: usize,
    at: BlobAt,
    /// Bytes of its gate, up and down matrix.
    len: [usize; 3],
}

impl Part {
    /// Its bytes in the host copy `b`.
    fn of<'a>(&self, b: &'a [u8]) -> &'a [u8] {
        &b[self.from..self.from + self.at.bytes]
    }

    fn ptrs(&self, p: *const u8) -> ExpertPtrs {
        ExpertPtrs { gate: p, up: p.wrapping_add(self.at.up), down: p.wrapping_add(self.at.down) }
    }
}

struct LayerFmt {
    /// An expert as it is read from the files.
    at: BlobLayout,
    gate_up: QuantFormat,
    down: QuantFormat,
    /// One per card. In the host copies they lie one behind the other.
    parts: Vec<Part>,
}

impl LayerFmt {
    fn new(l: usize, at: BlobLayout, gate_up: QuantFormat, down: QuantFormat, cards: usize) -> LayerFmt {
        let len = at.parts().map(|p| p.1);
        let mut parts = vec![Part { share: Share::WHOLE, from: 0, at: BlobAt { up: at.up_offset(), down: at.down_offset(), bytes: at.bytes() }, len }];
        if cards == 2 {
            parts.clear();
            for share in Share::halves(l) {
                let len = share.expert_bytes(len);
                let from = parts.last().map_or(0, |p: &Part| p.from + p.at.bytes);
                parts.push(Part { share, from, at: BlobAt { up: len[0], down: len[0] + len[1], bytes: len.iter().sum() }, len });
            }
        }
        LayerFmt { at, gate_up, down, parts }
    }

    /// Bring an expert from the order of the files into that of the host copies.
    fn cut(&self, b: &mut [u8], scratch: &mut Vec<u8>) -> Result<(), String> {
        if self.parts.len() == 1 {
            return Ok(());
        }
        scratch.clear();
        scratch.extend_from_slice(b);
        self.cut_into(scratch, b)
    }

    fn cut_into(&self, from: &[u8], to: &mut [u8]) -> Result<(), String> {
        let m = self.at.parts().map(|(o, n)| &from[o..o + n]);
        self.parts.iter().try_for_each(|p| p.share.expert(self.down.ggml_type(), m, &mut to[p.from..p.from + p.at.bytes]))
    }

    /// The matrices with the lengths `len` that lie at `at` in `b`.
    fn view<'a>(&self, b: &'a [u8], at: [usize; 3], len: [usize; 3]) -> Expert<'a> {
        let [gate, up, down] = std::array::from_fn(|i| &b[at[i]..at[i] + len[i]]);
        Expert { gate, up, down, gate_up: self.gate_up, down_fmt: self.down }
    }

    /// An expert for the CPU, from its host copy or as it was read from the files (`file`). Both give the same bits.
    fn pick<'a>(&self, b: &'a [u8], file: bool, w: &[f32]) -> Pick<'a> {
        let whole = || self.view(b, self.at.parts().map(|p| p.0), self.at.parts().map(|p| p.1));
        let part = |p: &Part| self.view(p.of(b), [0, p.at.up, p.at.down], p.len);
        match &self.parts[..] {
            [a, _] if file => Pick::cut(whole(), a.share.units.len(), w),
            [a, b] => Pick::split(part(a), part(b), w),
            _ => Pick::new(whole(), w),
        }
    }
}

/// Page-locked host memory: the GPU copies from it at the full speed of the bus.
pub(crate) struct Locked(pub HostBuf);
// SAFETY: the value owns its allocation, which stays in place until it is dropped; access goes through its owner.
unsafe impl Send for Locked {}
unsafe impl Sync for Locked {}
// SAFETY: as above.
unsafe impl HostMem for Locked {
    fn ptr(&self) -> *mut u8 {
        self.0.ptr()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// The expert slots of a card.
struct Slots {
    mem: DevBuf,
    /// Of each class of the cache: its first slot, where that lies, and the bytes of a slot on this card.
    classes: Vec<(u32, usize, usize)>,
}
// SAFETY: only an address; the copies into it are ordered by the owner (a slot being filled is in no table).
unsafe impl Send for Slots {}
unsafe impl Sync for Slots {}

impl Slots {
    /// On the current device; `classes`: slots and bytes of a slot.
    fn new(classes: impl Iterator<Item = (u32, usize)>) -> Result<Slots, String> {
        let (mut first, mut at) = (0, 0);
        let classes: Vec<_> = classes
            .map(|(n, bytes)| {
                let c = (first, at, bytes);
                first += n;
                at += n as usize * bytes;
                c
            })
            .collect();
        let mem = DevBuf::new(at.max(16)).map_err(|e| format!("{first} expert slots ({:.2} GB): {e}", at as f64 / 1e9))?;
        Ok(Slots { mem, classes })
    }

    /// Where a slot lies; one past the last one: the end of the last one.
    fn offset(&self, slot: u32) -> usize {
        // a class without slots begins where the next one does
        let (first, at, bytes) = self.classes.iter().rfind(|c| c.0 <= slot).expect("a slot belongs to a class");
        at + (slot - first) as usize * bytes
    }

    fn at(&self, slot: u32) -> *mut c_void {
        self.mem.at(self.offset(slot))
    }
}

/// Bring an expert from one memory to the other, or from the files (what is None).
#[derive(Clone, Copy, PartialEq)]
struct Job {
    id: u32,
    slot: Option<u32>,
    /// Its place in host memory.
    blob: Option<u32>,
    /// To host memory.
    save: bool,
}

const HOME: &str = "an expert without a copy in host memory, and no files are open";

/// These experts of a layer, from the files.
fn from_files(files: &Option<Arc<ExpertFiles>>, layer: usize, experts: &[usize]) -> Result<Vec<Held>, String> {
    let want: Vec<_> = experts.iter().map(|&e| (layer, e)).collect();
    files.as_ref().ok_or(HOME)?.get(&want).map_err(|e| e.to_string())
}

/// An expert to be sent through the feeds: layer in the stage, expert, number, and for each card its bytes in host memory and their place.
struct Load {
    layer: usize,
    expert: usize,
    no: u32,
    parts: Vec<(*const u8, usize, *mut c_void)>,
}
// SAFETY: addresses that hold until the copy has come (see `Experts::fly`).
unsafe impl Send for Load {}

/// The feeds of a stage, one per card, with a thread that makes the calls: the driver takes 10 to 30 us for an expert, and the thread that
/// answers the graph has no time for that.
struct Feeder {
    feeds: Vec<Arc<Feed>>,
    /// None: it is to end.
    queue: Option<Sender<Load>>,
    /// Number of the last copy the driver knows.
    known: Arc<AtomicU32>,
    failed: Arc<Mutex<Option<String>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Feeder {
    /// After a copy the thread stays awake for this long, since windows follow each other.
    const AWAKE: Duration = Duration::from_millis(10);

    fn new(feeds: Vec<Arc<Feed>>) -> Result<Feeder, String> {
        let (tx, rx) = channel::<Load>();
        let (known, failed) = (Arc::new(AtomicU32::new(0)), Arc::new(Mutex::new(None)));
        let (f, k, e) = (feeds.clone(), known.clone(), failed.clone());
        let work = move || {
            let mut last = Instant::now();
            loop {
                let j = match rx.try_recv() {
                    Ok(j) => j,
                    Err(TryRecvError::Empty) if last.elapsed() < Self::AWAKE => {
                        std::hint::spin_loop();
                        continue;
                    }
                    Err(_) => match rx.recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    },
                };
                for (f, &(from, n, to)) in f.iter().zip(&j.parts) {
                    // SAFETY: as `Load` says.
                    let r = unsafe { f.send(j.layer, j.expert, std::slice::from_raw_parts(from, n), to, j.no) };
                    if let Err(x) = r {
                        e.lock().unwrap().get_or_insert(x);
                    }
                }
                k.store(j.no, Ordering::Release);
                last = Instant::now();
            }
        };
        let thread = std::thread::Builder::new().name("expert-feeder".into()).spawn(work).map_err(|e| e.to_string())?;
        Ok(Feeder { feeds, queue: Some(tx), known, failed, thread: Some(thread) })
    }

    fn send(&self, l: Load) -> Result<(), String> {
        self.queue.as_ref().and_then(|q| q.send(l).ok()).ok_or_else(|| "the expert feeder has ended".into())
    }

    /// Until the copies up to number `no`, the last one, have come.
    fn wait(&self, no: u32) -> Result<(), String> {
        while self.known.load(Ordering::Acquire) != no {
            if self.thread.as_ref().is_none_or(|t| t.is_finished()) {
                return Err("the expert feeder has ended".into());
            }
            std::thread::yield_now();
        }
        self.check()?;
        self.feeds.iter().try_for_each(|f| f.wait())
    }

    fn check(&self) -> Result<(), String> {
        self.failed.lock().unwrap().clone().map_or(Ok(()), Err)
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        self.queue = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// When the copies into VRAM will have come and when the layers pick, as far as one can tell: only a copy that comes in time is of use.
/// Times are seconds since `start`.
struct Bus {
    start: Instant,
    /// For a byte of the card that has more of an expert. Learnt while windows run: an idle card copies much more slowly.
    byte: f64,
    /// The copies that were sent will have come by then.
    free: f64,
    /// From one layer's picks to the next one's, by the rows of the window.
    layer: [f64; TMAX + 1],
    /// What an expert that the host computes adds to that.
    expert: f64,
    /// The last picks: when, and how many experts the host then computed.
    last: Option<(f64, usize)>,
}

impl Bus {
    /// Between the call and the start of a copy, and what a time may be off before it counts as wrong.
    const LAG: f64 = 15e-6;

    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// A layer has picked. `misses`: what the host computes for it.
    fn picked(&mut self, now: f64, p: &Picked) {
        if let Some((then, misses)) = self.last.filter(|_| p.layer > 0) {
            let (dt, layer) = (now - then, &mut self.layer[p.t]);
            match misses {
                0 => *layer += 0.1 * (dt.min(4.0 * *layer) - *layer),
                n => self.expert += 0.1 * (((dt - *layer) / n as f64).clamp(0.0, 1e-3) - self.expert),
            }
        }
        self.last = Some((now, p.misses));
    }
}

/// A copy on its way through the feeds: the expert, and when it should come.
struct Flight {
    id: u32,
    due: f64,
}

/// An expert that a layer of the running window will probably pick.
struct Wish {
    id: u32,
    layer: usize,
    chance: f64,
}

/// Experts with less than this chance to be picked are not sent for. A copy is not free: the graph gets slower while it comes, by about 12 us, and
/// it takes from the CPU kernels as much of the host memory's bandwidth as computing the expert there would.
const LEAST: f64 = 0.65;
/// The same for an expert that is read ahead from the files. What is read in vain keeps the disk from what is needed: with 0.45 replies were a third slower than with 0.65
/// to 0.8, without reading ahead a tenth.
const SEEK: f64 = 0.8;

/// Experts of a layer that the CPU's threads are told of ahead, at most: a layer takes them about as long as fetching one or two.
const SOON: usize = 2;

/// How often a guess is right whose key is so much larger than the 6th one of its row, measured on 4,000 tokens of text.
fn chance(margin: f32) -> f64 {
    const AT: [f64; 7] = [0.42, 0.69, 0.82, 0.89, 0.93, 0.95, 0.97];
    let x = (10.0 * margin as f64).clamp(0.0, 6.0);
    let i = (x as usize).min(5);
    AT[i] + (x - i as f64) * (AT[i + 1] - AT[i])
}

pub struct Experts {
    layers: Range<usize>,
    fmt: Arc<Vec<LayerFmt>>,
    arena: Arc<ExpertArena>,
    /// Where each expert is in the arena.
    home: Vec<Option<u32>>,
    cache: ExpertCache,
    /// One per card.
    vram: Arc<Vec<Slots>>,
    /// For each card the queue into VRAM and the one back; the threads end when they are gone.
    jobs: Vec<[Sender<Job>; 2]>,
    /// A card's part of a job is done.
    done: Receiver<Result<Job, String>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// The experts on their way, with the number of parts still to come.
    way: Vec<(Job, usize)>,
    /// A second way into VRAM, for windows that take what comes while they run. Copies have numbers there: of the last one sent, the last
    /// one that has come, and the last one that is in the cache's table. `flying`: the ones after that.
    feeder: Option<Feeder>,
    sent: u32,
    came: u32,
    merged: u32,
    flying: VecDeque<Flight>,
    bus: Bus,
    wishes: Vec<Wish>,
    /// What each layer's router adds to its scores (a key is a score with that), and experts (layer, number) that the host will probably compute.
    bias: Vec<Vec<f32>>,
    soon: Vec<(usize, usize)>,
    /// What this window has sent for, and what it has begun to read from the files.
    fetched: Vec<u32>,
    sought: Vec<u32>,
    /// What the slots start with; taken by `fill_all`.
    first_fill: Vec<ds_store::Copy>,
    /// None: every expert has a copy in host memory.
    files: Option<Arc<ExpertFiles>>,
    /// See [`Experts::any_in_files`].
    short: bool,
    /// What [`Experts::places`] has brought from the files, layer and number: as it is there for one card, in the order of two for two.
    read: Vec<(usize, usize)>,
    held: Vec<Held>,
    halves: Vec<Vec<u8>>,
    slots: usize,
    /// Host memory is page-locked.
    locked: bool,
    pub stats: CacheStats,
}

/// Where the experts of a layer lie for one card: in host memory and in VRAM.
pub type Places = (Vec<ExpertPtrs>, Vec<ExpertPtrs>);

/// Tells the graphs where an expert is in VRAM from the next window on (null: nowhere): card, layer of the stage, expert, address.
pub type SetExpert<'a> = &'a mut dyn FnMut(usize, usize, usize, *const c_void);

/// Has a window of `t` rows with these picks (layers x t x 6) used expert `e` (a cache id of a stage of `n_layers`)?
fn used(picks: &[i32], t: usize, n_layers: usize, e: u32) -> bool {
    let l = e as usize % n_layers;
    picks[l * t * KE..(l + 1) * t * KE].contains(&(e as i32 / n_layers as i32))
}

/// The experts `inside` VRAM, hottest first, in the order in which they lose the right to their slot: the last tenth holds the coolest tenth of every class. By heat alone a class of
/// hot experts only has no slot that can change, and what its layers lack is computed by the host in every window (layers 21, 38 and 39 did).
fn by_share(inside: &[u32], class_of: &[u8], classes: usize) -> Vec<u32> {
    let class = |i: u32| class_of[i as usize] as usize;
    let (mut size, mut seen) = (vec![0u32; classes], vec![0u32; classes]);
    inside.iter().for_each(|&i| size[class(i)] += 1);
    let mut v: Vec<(f64, u32)> = Vec::with_capacity(inside.len());
    for &i in inside {
        let c = class(i);
        v.push((seen[c] as f64 / size[c] as f64, i));
        seen[c] += 1;
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable: the hotter one first
    v.into_iter().map(|x| x.1).collect()
}

/// Cache ids go round the layers first, so experts nobody has picked yet fill the slots evenly.
fn id(n_layers: usize, l: usize, e: usize) -> u32 {
    (e * n_layers + l) as u32
}

impl Experts {
    /// For the cards `devices`, one or two. `vram_bytes` for the slots of each, `ram_bytes` for host copies (both at most what the
    /// layers have). `counts[layer][expert]`: how often each expert of the model was used before; the most used ones start in VRAM.
    /// When RAM cannot hold every expert, most of those stay there without a host copy, and the least used experts of all are read
    /// from the files when they are needed. `leave_ram`: see [`crate::EngineOpts`]. `spare`: slots to keep free for [`Experts::set_feeds`]. The first card's device is the current
    /// one afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn new(host: &Arc<Model>, layers: Range<usize>, devices: &[i32], vram_bytes: usize, ram_bytes: usize, leave_ram: u64, counts: Option<&[Vec<u64>]>, spare: usize, progress: &mut dyn FnMut(&str)) -> Result<Experts, String> {
        let n = layers.len();
        let s = |e: ds_store::Error| e.to_string();
        if host.cfg.n_experts != NEXPERTS || host.cfg.top_k != KE {
            return Err("experts per layer / per token differ from the ones the kernels are built for".into());
        }
        let mut fmt = Vec::with_capacity(n);
        for l in layers.clone() {
            let (ts, at) = layer_experts(&host.set, l as u32).map_err(s)?;
            let q = |i: usize| QuantFormat::from_ggml_type(ts[i].ty.id()).map_err(|e| format!("blk.{l}: {e}"));
            if ts[0].ty.id() != ts[1].ty.id() {
                return Err(format!("blk.{l}: expert gate and up of different types"));
            }
            fmt.push(LayerFmt::new(l, at, q(0)?, q(2)?, devices.len()));
        }
        let bias = |l: usize| {
            let b = host.set.read_tensor(host.set.require_tensor(&format!("blk.{l}.exp_probs_b.bias"))?)?;
            Ok(b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        let bias = layers.clone().map(bias).collect::<Result<Vec<Vec<f32>>, ds_gguf::Error>>().map_err(|e| e.to_string())?;
        // slots by what an expert takes on each card
        let size = |f: &LayerFmt| f.parts.iter().map(|p| p.at.bytes).collect::<Vec<_>>();
        let mut sizes: Vec<Vec<usize>> = fmt.iter().map(size).collect();
        sizes.sort_unstable();
        sizes.dedup();
        let class = |l: usize| sizes.iter().position(|b| *b == size(&fmt[l])).unwrap();
        let mut class_of = vec![0u8; n * NEXPERTS];
        let mut count = vec![0u32; sizes.len()];
        for l in 0..n {
            for e in 0..NEXPERTS {
                class_of[id(n, l, e) as usize] = class(l) as u8;
            }
            count[class(l)] += NEXPERTS as u32;
        }
        let all: Vec<u64> = sizes.iter().map(|s| s.iter().sum::<usize>() as u64).collect();
        let mut budget = (vram_bytes * devices.len()) as u64;
        let classes = loop {
            let classes = ExpertCache::split_budget(budget, &all, &count, &vec![0; sizes.len()]).map_err(s)?;
            let on = |k: usize| classes.iter().zip(&sizes).map(|(c, s)| c.slots as usize * s[k]).sum::<usize>();
            match (0..devices.len()).map(on).max().unwrap_or(0).saturating_sub(vram_bytes) {
                0 => break classes,
                over => budget -= over.max(1 << 20) as u64, // the halves of an expert are not equal
            }
        };
        let slots: usize = classes.iter().map(|c| c.slots as usize).sum();
        let cfg = CacheConfig::default();
        // what a long text with these counts would have left
        let seed: Vec<f32> = counts.map_or(Vec::new(), |c| {
            let rows = layers.clone().map(|l| c[l].iter().sum::<u64>()).max().unwrap_or(0) as f32 / KE as f32;
            let k = 1.0 / (1.0 - cfg.keep) / rows.max(1.0);
            (0..n * NEXPERTS).map(|i| c[layers.start + i % n][i / n] as f32 * k).collect()
        });
        let spare: Vec<u32> = count.iter().map(|&c| (spare * c as usize).div_ceil(n * NEXPERTS) as u32).collect();
        let start = |front: &[u32]| {
            let mut c = ExpertCache::new(cfg, &classes, front, &class_of);
            c.keep_free(&spare);
            c.seed(&seed);
            c
        };
        let mut cache = start(&vec![0; classes.len()]);
        // host copies: what is not in VRAM, the hottest first, after the part of VRAM that may change; then the rest of VRAM
        let bytes = |i: u32| fmt[i as usize % n].at.bytes();
        let mut inside: Vec<u32> = cache.plan(usize::MAX).iter().map(|c| c.expert).collect();
        let hot = |a: &u32, b: &u32| cache.heat(*b).total_cmp(&cache.heat(*a)).then(a.cmp(b));
        inside.sort_unstable_by(hot);
        let inside = by_share(&inside, &class_of, sizes.len());
        let mut is_in = vec![false; n * NEXPERTS];
        inside.iter().for_each(|&i| is_in[i as usize] = true);
        let mut outside: Vec<u32> = (0..(n * NEXPERTS) as u32).filter(|&i| !is_in[i as usize]).collect();
        outside.sort_unstable_by(hot);
        let all: usize = (0..(n * NEXPERTS) as u32).map(bytes).sum();
        // DSRS_LOAN: per cent of the slots that a read can borrow. None is worth it where all reads have work memory of their own (whole.rs): RAM then holds more of the others
        let loan = std::env::var("DSRS_LOAN").ok().and_then(|v| v.parse().ok()).unwrap_or(10).min(100);
        let movable = if all <= ram_bytes { inside.len() } else { (inside.len() * loan).div_ceil(100) };
        let order = inside[inside.len() - movable..].iter().chain(&outside).chain(inside[..inside.len() - movable].iter().rev());
        let mut list = Vec::new();
        let mut left = ram_bytes;
        for &i in order {
            if bytes(i) > left {
                break;
            }
            left -= bytes(i);
            is_in[i as usize] = false; // now: in VRAM only
            list.push(((layers.start + i as usize % n) as u32, (i as usize / n) as u32));
        }
        let only_vram: Vec<u32> = inside.iter().copied().filter(|&i| is_in[i as usize]).collect();
        let nowhere = n * NEXPERTS - list.len() - only_vram.len();
        // The slots of those come first, so that the others lie behind them in one piece, which a read can borrow. The slots start with the
        // same experts as above: the most used ones, which are those without a host copy, get the first slots.
        let front: Vec<u32> = (0..sizes.len()).map(|c| only_vram.iter().filter(|&&i| class_of[i as usize] == c as u8).count() as u32).collect();
        let mut cache = start(&front);
        let first_fill = cache.plan(usize::MAX);
        let mut vram = Vec::with_capacity(devices.len());
        for (k, &d) in devices.iter().enumerate() {
            set_device(d)?;
            let back = classes.iter().zip(&front).map(|(c, n)| c.slots - n);
            vram.push(Slots::new(front.iter().copied().chain(back).zip(sizes.iter().chain(&sizes)).map(|(n, s)| (n, s[k])))?);
        }
        list.sort_unstable();
        let t0 = Instant::now();
        let mut locked = true;
        let (mut arena, locked_s) = ExpertArena::new_loaded(&host.set, &list, PIECE, LoadOpts::default(), |n| {
            if locked {
                match HostBuf::new(n) {
                    Ok(b) => return Ok(Box::new(Locked(b))),
                    Err(_) => locked = false, // more than the system locks: ordinary memory from here on
                }
            }
            Ok(Box::new(PageMem::new(n)?))
        })
        .map_err(s)?;
        let read_s = t0.elapsed().as_secs_f64();
        if devices.len() > 1 {
            arena.rewrite(CUTTERS, |l, b, scratch| fmt[l as usize - layers.start].cut(b, scratch))?;
        }
        progress(&format!(
            "layers {}..{}: {} of {} experts in {} RAM ({:.1} GB in {:.1} s: the memory there after {locked_s:.1} s, filled after {read_s:.1} s), {slots} VRAM slots ({:.1} GB), {} of them fixed; {nowhere} experts only in the files",
            layers.start,
            layers.end,
            list.len(),
            n * NEXPERTS,
            if locked { "page-locked" } else { "pageable" },
            arena.bytes() as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            vram.iter().map(|v| v.mem.len()).sum::<usize>() as f64 / 1e9,
            only_vram.len()
        ));
        let home: Vec<Option<u32>> = (0..n * NEXPERTS).map(|i| arena.id((layers.start + i % n) as u32, (i / n) as u32)).collect();
        (0..home.len()).filter(|&i| home[i].is_none()).for_each(|i| cache.not_in_host(i as u32));
        let files = if list.len() < n * NEXPERTS {
            let largest = fmt.iter().map(|f| f.at.bytes()).max().unwrap_or(1);
            // two cards want the experts of a layer in halves as well while a prompt is read (`halves`)
            let room = ROOM + leave_ram + if devices.len() > 1 { 200 * largest as u64 } else { 0 };
            // (if all are in host memory or VRAM, only the movers want some, at the start)
            let places = if nowhere > 0 { (ds_store::available_ram().saturating_sub(room) as usize / largest).clamp(*PLACES.start(), *PLACES.end()) } else { 8 };
            if nowhere > 0 {
                progress(&format!("layers {}..{}: up to {places} experts from the files stay in other RAM", layers.start, layers.end));
            }
            Some(Arc::new(ExpertFiles::new(&host.set, layers.clone(), READERS, places).map_err(s)?))
        } else {
            None
        };
        let (arena, fmt, vram) = (Arc::new(arena), Arc::new(fmt), Arc::new(vram));
        let (dtx, done) = channel();
        let (mut jobs, mut threads) = (Vec::with_capacity(devices.len()), Vec::new());
        for (k, &d) in devices.iter().enumerate().rev() {
            set_device(d)?;
            let mut queue = || {
                let (tx, rx) = channel::<Job>();
                let rx = Arc::new(Mutex::new(rx));
                for _ in 0..MOVERS {
                    let mut m = Mover::new(sizes.iter().map(|s| s[k]).max().unwrap_or(0))?;
                    let (files, arena, fmt, vram, first) = (files.clone(), arena.clone(), fmt.clone(), vram.clone(), layers.start);
                    let (rx, done) = (rx.clone(), dtx.clone());
                    let work = move || {
                        let mut halves = Vec::new();
                        let mut copy = |j: &Job| {
                            let (l, e) = (j.id as usize % n, j.id as usize / n);
                            let (part, mem) = (&fmt[l].parts[k], &vram[k].mem);
                            let held = match j.slot.is_none() || j.blob.is_none() {
                                true => files.as_ref().ok_or(HOME)?.get(&[(first + l, e)]).map_err(|e| e.to_string())?.pop(),
                                false => None,
                            };
                            let mut file: &[u8] = held.as_deref().unwrap_or(&[]);
                            if held.is_some() && fmt[l].parts.len() > 1 {
                                halves.resize(fmt[l].at.bytes(), 0);
                                fmt[l].cut_into(file, &mut halves)?;
                                file = &halves;
                            }
                            if let (true, Some(i)) = (j.save, j.blob) {
                                // SAFETY: the part lies inside the blob. The expert whose copy this was has lost its home, and the new one gets it
                                // when all parts are done: nobody reads here, and nobody else writes this part.
                                let to = unsafe { std::slice::from_raw_parts_mut(arena.blob_ptr(i).add(part.from), part.at.bytes) };
                                match j.slot {
                                    Some(s) => m.fetch(mem, vram[k].offset(s), to, locked)?,
                                    None => to.copy_from_slice(part.of(file)),
                                }
                            } else if let Some(s) = j.slot {
                                match j.blob {
                                    Some(i) => m.send(part.of(arena.blob(i)), locked, mem, vram[k].offset(s))?,
                                    None => m.send(part.of(file), false, mem, vram[k].offset(s))?,
                                }
                            }
                            Ok(())
                        };
                        if let Err(e) = set_device(d) {
                            let _ = done.send(Err(e));
                            return;
                        }
                        loop {
                            let j = rx.lock().unwrap().recv();
                            let Ok(j) = j else { return };
                            if done.send(copy(&j).map(|_| j)).is_err() {
                                return;
                            }
                        }
                    };
                    threads.push(std::thread::Builder::new().name("expert-mover".into()).spawn(work).map_err(|e| e.to_string())?);
                }
                Ok::<_, String>(tx)
            };
            jobs.insert(0, [queue()?, queue()?]);
        }
        if !locked {
            cache.keep_free(&vec![0; classes.len()]); // see can_feed
        }
        let bus = Bus { start: Instant::now(), byte: 0.0, free: 0.0, layer: std::array::from_fn(|t| 1e-4 * (1.0 + 0.5 * t as f64)), expert: 1.2e-4, last: None };
        Ok(Experts {
            layers,
            fmt,
            arena,
            home,
            cache,
            vram,
            jobs,
            done,
            threads,
            way: Vec::new(),
            feeder: None,
            sent: 0,
            came: 0,
            merged: 0,
            flying: VecDeque::new(),
            bus,
            wishes: Vec::new(),
            bias,
            soon: Vec::new(),
            fetched: Vec::new(),
            sought: Vec::new(),
            first_fill,
            files,
            short: nowhere > 0,
            read: Vec::new(),
            held: Vec::new(),
            halves: Vec::new(),
            slots,
            stats: CacheStats::default(),
            locked,
        })
    }

    /// Is host memory page-locked, so that a feed can copy from it, and are there slots?
    pub fn can_feed(&self) -> bool {
        self.locked && self.slots > 0
    }

    /// After [`fill_all`](Self::fill_all): copies go through these from now on, one per card, which the graphs know. The table must be set
    /// afterwards.
    pub fn set_feeds(&mut self, feeds: Vec<Arc<Feed>>) -> Result<(), String> {
        self.feeder = Some(Feeder::new(feeds)?);
        // about how long a copy takes
        self.cache.make_room();
        let some: Vec<u32> = (0..self.home.len() as u32).filter(|&e| self.cache.lacks(e)).take(8).collect();
        let (t0, mut bytes) = (Instant::now(), 0);
        for c in some.into_iter().map_while(|e| self.cache.take(e)).collect::<Vec<_>>() {
            bytes += self.largest_part(c.expert);
            self.send(c)?;
        }
        self.settle()?;
        self.bus.byte = t0.elapsed().as_secs_f64() / bytes.max(1 << 20) as f64;
        self.cache.make_room();
        self.stats = CacheStats::default();
        Ok(())
    }

    /// Can copies come while a window runs?
    pub fn has_feeds(&self) -> bool {
        self.feeder.is_some()
    }

    /// Bytes of an expert on the card that has more of it.
    fn largest_part(&self, id: u32) -> usize {
        self.fmt[id as usize % self.layers.len()].parts.iter().map(|p| p.at.bytes).max().unwrap_or(0)
    }

    /// Blob layouts of the layers on card `k`, for its graphs.
    pub fn blobs(&self, k: usize) -> Vec<BlobAt> {
        self.fmt.iter().map(|f| f.parts[k].at).collect()
    }

    /// (slots, slots in use)
    pub fn fill(&self) -> (usize, usize) {
        (self.slots, self.cache.table().iter().filter(|&&s| s != NO_SLOT).count())
    }

    fn send(&mut self, c: ds_store::Copy) -> Result<(), String> {
        match self.home[c.expert as usize] {
            Some(blob) if self.feeder.is_some() && self.flying.len() < Feed::MOST => self.fly(c, blob),
            blob => self.job(Job { id: c.expert, slot: Some(c.slot), blob, save: false }),
        }
    }

    /// Send an expert through the feeds from its place in host memory.
    fn fly(&mut self, c: ds_store::Copy, blob: u32) -> Result<(), String> {
        let n = self.layers.len();
        let (layer, expert) = (c.expert as usize % n, c.expert as usize / n);
        self.sent = self.sent.wrapping_add(1);
        // The addresses hold: the cache gives a host copy or a slot to another expert only when this one has come. The slot was free when
        // the running window began, so its table does not have it.
        let part = |(p, v): (&Part, &Slots)| {
            let b = p.of(self.arena.blob(blob));
            (b.as_ptr(), b.len(), v.at(c.slot))
        };
        let parts = self.fmt[layer].parts.iter().zip(&*self.vram).map(part).collect();
        self.feeder.as_ref().ok_or("no feeder")?.send(Load { layer, expert, no: self.sent, parts })?;
        self.bus.free = self.bus.free.max(self.bus.now()) + self.largest_part(c.expert) as f64 * self.bus.byte;
        self.flying.push_back(Flight { id: c.expert, due: self.bus.free });
        Ok(())
    }

    /// Enter what has come through the feeds into the cache's table.
    fn merge(&mut self, set: SetExpert) -> Result<(), String> {
        while self.merged != self.came {
            let f = self.flying.pop_front().ok_or("an expert arrived that was not sent")?;
            self.merged = self.merged.wrapping_add(1);
            self.stats.copies += 1;
            self.cache.copy_done(f.id);
            let (l, e) = (f.id as usize % self.layers.len(), f.id as usize / self.layers.len());
            (0..self.vram.len()).for_each(|k| set(k, l, e, self.address(k, l, e)));
        }
        Ok(())
    }

    /// The first copy of the feeds that the graphs have to look for, because it may not be in their tables.
    pub fn first(&self) -> u32 {
        self.merged.wrapping_add(1)
    }

    /// A layer of the running window has picked: send for what a later one will probably need, the surest first, if it comes in time. `sub`: the shortcuts of the window.
    pub fn picked(&mut self, p: &Picked, sub: Sub) -> Result<(), String> {
        let now = self.bus.now();
        self.came = p.came;
        self.bus.picked(now, p);
        // was the last copy that has come expected later, or the next one earlier?
        let come = p.came.wrapping_sub(self.merged) as usize;
        let due = |i: usize| self.flying.get(i).map_or(now, |f| f.due);
        let off = match (now - due(come), due(come.wrapping_sub(1)) - now) {
            (late, _) if late > Bus::LAG => late,
            (_, early) if early > Bus::LAG => -early,
            _ => 0.0,
        };
        if off != 0.0 {
            self.bus.byte = (self.bus.byte * if off > 0.0 { 1.02 } else { 0.98 }).clamp(1e-11, 1e-9);
            self.flying.iter_mut().skip(come).for_each(|f| f.due += off);
            self.bus.free += off;
        }
        self.wishes.retain(|w| p.layer > 0 && w.layer > p.layer);
        if p.layer == 0 {
            self.sought.clear();
        }
        if let Some((ids, keys)) = p.guess {
            let layer = p.layer + AHEAD;
            for (ids, keys) in ids.chunks(KE).zip(keys.chunks(KE)) {
                for (&e, k) in ids.iter().zip(keys) {
                    let (id, c) = (id(self.layers.len(), layer, e as usize), chance(k - keys[KE - 1]));
                    match self.wishes.iter_mut().find(|w| w.id == id) {
                        Some(w) => w.chance = 1.0 - (1.0 - w.chance) * (1.0 - c),
                        None if self.cache.lacks(id) => {
                            if c >= LEAST {
                                self.wishes.push(Wish { id, layer, chance: c });
                            }
                        }
                        None if c < SEEK => {}
                        // the disk begins now: the window will be at that layer in a millisecond or two, about what an expert takes
                        None => {
                            if let Some(f) = self.files.as_ref().filter(|_| self.home[id as usize].is_none() && self.cache.table()[id as usize] == NO_SLOT) {
                                if !self.sought.contains(&id) {
                                    self.sought.push(id);
                                    f.fetch(self.layers.start + layer, e as usize);
                                }
                            }
                        }
                    }
                }
            }
        }
        let layer = self.bus.layer[p.t];
        let next = now + layer + p.misses as f64 * self.bus.expert;
        while self.bus.free < next - Bus::LAG {
            let from = self.bus.free.max(now + Bus::LAG);
            let comes = |w: &Wish| from + self.largest_part(w.id) as f64 * self.bus.byte <= next + (w.layer - p.layer - 1) as f64 * layer;
            let Some(i) = (0..self.wishes.len()).filter(|&i| comes(&self.wishes[i])).max_by(|&a, &b| self.wishes[a].chance.total_cmp(&self.wishes[b].chance)) else { break };
            let w = self.wishes.swap_remove(i);
            if let Some(c) = self.cache.take(w.id) {
                self.send(c)?;
                self.fetched.push(w.id);
            }
        }
        self.foresee(p, sub);
        Ok(())
    }

    /// Which experts of the guessed layer the host will probably compute: those that will not be in VRAM by then, have too much weight to be left out, and stand out so far that
    /// none of the guessed ones could stand in for them.
    fn foresee(&mut self, p: &Picked, sub: Sub) {
        self.soon.clear();
        let Some((ids, keys)) = p.guess else { return };
        let layer = p.layer + AHEAD;
        let then = self.bus.now() + AHEAD as f64 * self.bus.layer[p.t] + p.misses as f64 * self.bus.expert;
        let mut found: Vec<(f32, usize)> = Vec::new();
        for (ids, keys) in ids.chunks(KE).zip(keys.chunks(KE)) {
            let score: [f32; KE] = std::array::from_fn(|i| keys[i] - self.bias[layer][ids[i] as usize]);
            let all: f32 = score.iter().sum();
            for (&e, &s) in ids.iter().zip(&score) {
                let id = id(self.layers.len(), layer, e as usize);
                let comes = self.cache.table()[id as usize] != NO_SLOT || self.flying.iter().any(|f| f.id == id && f.due <= then);
                let alone = sub.rho == 0.0 || s * sub.rho >= score[KE - 1];
                if !comes && alone && s >= sub.skip * all && self.home[id as usize].is_some() && !found.iter().any(|x| x.1 == e as usize) {
                    found.push((s / all, e as usize));
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.soon.extend(found.into_iter().take(SOON).map(|x| (layer, x.1)));
    }

    /// Let the CPU's threads fetch what [`foresee`](Self::foresee) has found.
    pub fn tell(&mut self, lane: &mut Lane) {
        for (l, e) in std::mem::take(&mut self.soon) {
            if let Some(i) = self.home[id(self.layers.len(), l, e) as usize] {
                lane.ahead(&self.fmt[l].pick(self.arena.blob(i), false, &[1.0]));
            }
        }
    }

    fn save(&mut self, s: ds_store::Save) -> Result<(), String> {
        let blob = self.home[s.instead_of as usize].take();
        self.job(Job { id: s.expert, slot: s.slot, blob, save: true })
    }

    fn job(&mut self, j: Job) -> Result<(), String> {
        self.way.push((j, self.jobs.len()));
        self.jobs.iter().try_for_each(|q| q[j.save as usize].send(j)).map_err(|_| "the expert movers have ended".into())
    }

    /// How many experts are on their way into VRAM (`save`: into host memory).
    fn under_way(&self, save: bool) -> usize {
        self.way.iter().filter(|w| w.0.save == save).count() + if save { 0 } else { self.flying.len() }
    }

    /// A card's part of a job is done. The layer and number of an expert that is now in VRAM.
    fn arrived(&mut self, r: Result<Job, String>) -> Result<Option<(usize, usize)>, String> {
        let j = r?;
        let i = self.way.iter().position(|w| w.0 == j).ok_or("an expert arrived that was not sent")?;
        self.way[i].1 -= 1;
        if self.way[i].1 > 0 {
            return Ok(None);
        }
        self.way.swap_remove(i);
        if j.save {
            self.stats.saves += 1;
            self.home[j.id as usize] = j.blob;
            self.cache.saved(j.id);
            return Ok(None);
        }
        self.stats.copies += 1;
        self.cache.copy_done(j.id);
        Ok(Some((j.id as usize % self.layers.len(), j.id as usize / self.layers.len())))
    }

    /// Fill every slot and wait.
    pub fn fill_all(&mut self) -> Result<(), String> {
        for c in std::mem::take(&mut self.first_fill) {
            self.send(c)?;
        }
        self.settle()?;
        self.stats = CacheStats::default();
        Ok(())
    }

    /// Wait for the copies on their way. The graphs' tables must be set again.
    fn settle(&mut self) -> Result<(), String> {
        while !self.way.is_empty() {
            let r = self.done.recv().map_err(|_| "the expert movers have ended")?;
            self.arrived(r)?;
        }
        if let Some(f) = &self.feeder {
            f.wait(self.sent)?;
        }
        self.came = self.sent;
        self.merge(&mut |_, _, _, _| {})
    }

    /// The table of card `k`: layers x 384 addresses, null = not in VRAM.
    pub fn table(&self, k: usize) -> Vec<*const c_void> {
        let n = self.layers.len();
        (0..n * NEXPERTS).map(|i| self.address(k, i / NEXPERTS, i % NEXPERTS)).collect()
    }

    fn address(&self, k: usize, l: usize, e: usize) -> *const c_void {
        match self.cache.table()[id(self.layers.len(), l, e) as usize] {
            NO_SLOT => std::ptr::null(),
            s => self.vram[k].at(s as u32),
        }
    }

    /// VRAM for expert slots on each card.
    pub fn vram_bytes(&self) -> usize {
        self.vram.iter().map(|v| v.mem.len()).min().unwrap_or(0)
    }

    /// Bytes of the largest slot on a card.
    pub fn slot_bytes(&self) -> usize {
        self.vram.iter().flat_map(|v| &v.classes).map(|c| c.2).max().unwrap_or(0)
    }

    /// Write back what has no host copy in the place that a read borrows.
    fn clear(&mut self) -> Result<(), String> {
        self.settle()?;
        for s in self.cache.plan_loan() {
            self.save(s)?;
        }
        self.settle()
    }

    /// Bytes on each card that [`lend`](Self::lend) could give now. Only between windows.
    pub fn lendable(&mut self) -> Result<usize, String> {
        self.clear()?;
        let least = |r: Range<u32>| self.vram.iter().map(|v| v.offset(r.end) - v.offset(r.start)).min().unwrap_or(0);
        Ok(self.cache.lendable().into_iter().map(least).max().unwrap_or(0))
    }

    /// VRAM in one piece on each card for a read, taken from the slots of the least used experts. The stage's table must be set again
    /// afterwards.
    pub fn lend(&mut self, bytes: usize) -> Result<Vec<*mut c_void>, String> {
        self.clear()?;
        let vram = &self.vram;
        let place = self.cache.lend(|first, end| vram.iter().all(|v| v.offset(end) - v.offset(first) >= bytes));
        let place = place.ok_or_else(|| format!("no {bytes} bytes of expert slots free to lend"))?;
        Ok(vram.iter().map(|v| v.at(place.start)).collect())
    }

    /// The read is over: its slots get the most used experts that are not in VRAM. The stage's table must be set again.
    pub fn take_back(&mut self) -> Result<(), String> {
        self.cache.take_back();
        for c in self.cache.plan(usize::MAX) {
            self.send(c)?;
        }
        Ok(())
    }

    /// The ggml types (gate, up, down) of a layer's experts.
    pub fn formats(&self, l: usize) -> [u32; 3] {
        let f = &self.fmt[l];
        [f.gate_up, f.gate_up, f.down].map(|q| q.ggml_type())
    }

    /// Hidden units of an expert of layer `l` that card `k` computes.
    pub fn units(&self, k: usize, l: usize) -> usize {
        self.fmt[l].parts[k].share.units.len()
    }

    /// Where the experts of layer `l` lie, for each card. Of the experts `used`, those that are neither in host memory nor in VRAM are read
    /// from the files first; their addresses hold until the next call.
    pub fn places(&mut self, l: usize, used: &dyn Fn(usize) -> bool) -> Result<Vec<Places>, String> {
        let layer = self.layers.start + l;
        let f = &self.fmt[l];
        let mut out = vec![(vec![ExpertPtrs::NONE; NEXPERTS], vec![ExpertPtrs::NONE; NEXPERTS]); f.parts.len()];
        let mut files = Vec::new();
        for e in 0..NEXPERTS {
            for (k, p) in f.parts.iter().enumerate() {
                let at = self.address(k, l, e);
                if !at.is_null() {
                    out[k].1[e] = p.ptrs(at.cast());
                }
            }
            let b = match self.home[id(self.layers.len(), l, e) as usize] {
                Some(i) => self.arena.blob(i).as_ptr(),
                None if self.address(0, l, e).is_null() && used(e) => {
                    files.push(e);
                    continue;
                }
                None => continue,
            };
            f.parts.iter().zip(&mut out).for_each(|(p, o)| o.0[e] = p.ptrs(b.wrapping_add(p.from)));
        }
        if files.is_empty() {
            return Ok(out);
        }
        let t0 = Instant::now();
        self.held.clear(); // those of the layer before
        let held = from_files(&self.files, layer, &files)?;
        if f.parts.len() > 1 {
            // the cards want halves
            self.halves.resize_with(self.halves.len().max(files.len()), Vec::new);
            let part = files.len().div_ceil(CUTTERS);
            std::thread::scope(|s| {
                let cut = |(from, to): (&[Held], &mut [Vec<u8>])| {
                    from.iter().zip(to).try_for_each(|(h, b)| {
                        b.resize(f.at.bytes(), 0);
                        f.cut_into(h, b)
                    })
                };
                let cutters: Vec<_> = held.chunks(part).zip(self.halves.chunks_mut(part)).map(|x| s.spawn(move || cut(x))).collect();
                cutters.into_iter().try_for_each(|t| t.join().unwrap_or_else(|_| Err("a thread that cuts experts has ended".into())))
            })?;
        } else {
            self.held = held;
        }
        for (i, &e) in files.iter().enumerate() {
            let b = self.held.get(i).map_or_else(|| self.halves[i].as_ptr(), |h| h.as_ptr());
            f.parts.iter().zip(&mut out).for_each(|(p, o)| o.0[e] = p.ptrs(b.wrapping_add(p.from)));
        }
        let dt = t0.elapsed().as_secs_f64();
        self.stats.read_s += dt;
        crate::log(|| format!("    layer {layer}: {} experts from the files in {:.3} ms for a read", files.len(), dt * 1e3));
        self.stats.file_experts += files.len() as u64;
        self.read = files.into_iter().map(|e| (l, e)).collect();
        Ok(out)
    }

    /// So many tokens are read in bulk. (The cache counts all conversations together, as [`after`](Self::after) does.)
    pub fn begin_read(&mut self, tokens: usize) {
        self.cache.begin_read(tokens as u32);
    }

    /// How often each expert of layer `l` was used by the tokens from `far` to `near` before the end of the read.
    pub fn count_read(&mut self, l: usize, uses: &[i32], far: usize, near: usize) {
        let n = self.layers.len();
        self.cache.count_read(uses.iter().enumerate().map(|(e, &k)| (id(n, l, e), k as u32)), far as u32, near as u32);
    }

    /// Expert `e` of layer `l` for the CPU's kernels, with a weight for each of their rows: one that is not in VRAM, after
    /// [`Experts::places`] for its layer has brought what was only in the files.
    pub(crate) fn pick(&self, l: usize, e: usize, w: &[f32]) -> Result<Pick<'_>, String> {
        let f = &self.fmt[l];
        match self.home[id(self.layers.len(), l, e) as usize] {
            Some(i) => Ok(f.pick(self.arena.blob(i), false, w)),
            None => {
                let i = self.read.iter().position(|&x| x == (l, e)).ok_or_else(|| format!("expert {e} of layer {} is not in host memory", self.layers.start + l))?;
                Ok(f.pick(self.held.get(i).map_or_else(|| &self.halves[i][..], |h| &h[..]), false, w)) // it is laid out as in RAM
            }
        }
    }

    /// Is every expert of layer `l` in RAM or in VRAM?
    pub fn at_hand(&self, l: usize) -> bool {
        (0..NEXPERTS).all(|e| self.home[id(self.layers.len(), l, e) as usize].is_some() || !self.address(0, l, e).is_null())
    }

    /// Does every expert keep its place in host memory, because there is one for each?
    pub fn all_home(&self) -> bool {
        self.home.iter().all(|h| h.is_some())
    }

    /// Are there experts that are neither in host memory nor in VRAM? (So many as at the start: one that gets a place in host memory takes it from another one that is in
    /// VRAM as well, or that is then in the files only.)
    pub fn any_in_files(&self) -> bool {
        self.short
    }

    /// Before a window: experts that have arrived in VRAM since the last one, and those that leave because of what [`Experts::beside`] has started. `last`: the picks of
    /// the last window and its rows, if they are not counted yet.
    pub fn before(&mut self, last: Option<(&[i32], usize)>, set: SetExpert) -> Result<(), String> {
        self.feeder.as_ref().map_or(Ok(()), |f| f.check())?;
        self.enter(set)?;
        let n = self.layers.len();
        let gone = self.cache.leave(|e| last.is_some_and(|(picks, t)| used(picks, t, n, e)));
        self.forget(gone, set);
        Ok(())
    }

    /// Before a read: experts that have arrived since the last window. Those that are still on their way it does without.
    pub fn before_read(&mut self, set: SetExpert) -> Result<(), String> {
        // no graph has told how far the feeds are, but all of it should be there by now
        if let Some(f) = self.feeder.as_ref().filter(|_| self.bus.free < self.bus.now()) {
            f.wait(self.sent)?;
            self.came = self.sent;
        }
        self.enter(set)
    }

    /// Experts that are known to have arrived are in VRAM from now on.
    fn enter(&mut self, set: SetExpert) -> Result<(), String> {
        while let Ok(r) = self.done.try_recv() {
            if let Some((l, e)) = self.arrived(r)? {
                (0..self.vram.len()).for_each(|k| set(k, l, e, self.address(k, l, e)));
            }
        }
        self.merge(set)
    }

    /// The next graph drops the addresses of these experts before its first layer.
    fn forget(&self, gone: impl IntoIterator<Item = u32>, set: SetExpert) {
        let n = self.layers.len();
        gone.into_iter().for_each(|e| (0..self.vram.len()).for_each(|k| set(k, e as usize % n, e as usize / n, std::ptr::null())));
    }

    /// After a window of `t` rows with the picks of every layer (layers x t x 6): count them and start copies. `light`: those that nobody
    /// would have computed had they not been in VRAM, by the shortcuts; they count less. No graph runs now.
    pub fn after(&mut self, picks: &[i32], light: &[bool], t: usize, set: SetExpert) -> Result<(), String> {
        self.merge(set)?;
        self.uses(picks, light, t);
        for c in self.cache.plan(IN_FLIGHT.saturating_sub(self.under_way(false))) {
            self.forget(c.evicted, set);
            self.send(c)?;
        }
        let gone = self.cache.make_room();
        self.forget(gone, set);
        self.write_back()
    }

    /// The same for the window before the one that runs now, if it is not done yet (`last`). The one that runs may use any expert in VRAM, so none goes: they are chosen,
    /// and [`Experts::before`] drops them.
    pub fn beside(&mut self, last: Option<(&[i32], &[bool], usize)>) -> Result<(), String> {
        if let Some((picks, light, t)) = last {
            self.uses(picks, light, t);
        }
        for c in self.cache.plan_beside(IN_FLIGHT.saturating_sub(self.under_way(false))) {
            self.send(c)?;
        }
        self.write_back()
    }

    fn uses(&mut self, picks: &[i32], light: &[bool], t: usize) {
        let n = self.layers.len();
        let ids: Vec<u32> = picks.iter().enumerate().map(|(i, &e)| id(n, i / (t * KE), e as usize)).collect();
        self.stats.ahead += self.fetched.len() as u64;
        self.stats.used += self.fetched.drain(..).filter(|e| ids.contains(e)).count() as u64;
        // no copy comes in time for the first layers, for which there is no guess: their experts count twice
        let first = if self.feeder.is_some() { AHEAD.min(n) * t * KE } else { 0 };
        let uses = ids.iter().zip(light).enumerate().map(|(i, (&e, &l))| (e, (if l { LIGHT } else { 1.0 }) * (if i < first { 2.0 } else { 1.0 })));
        self.cache.count_weighed(uses, t as u32);
    }

    /// Start copies back to host memory. To choose them takes as long as all the rest, so it comes when the copies into VRAM are on their way.
    fn write_back(&mut self) -> Result<(), String> {
        let most = if self.short { SAVES_SHORT } else { SAVES };
        for s in self.cache.plan_saves(most.saturating_sub(self.under_way(true))) {
            self.save(s)?;
        }
        Ok(())
    }

    /// The weighted sums of the experts of `m` that are not in VRAM; `l0` = stage index of the group's first layer.
    pub fn serve(&mut self, lane: &mut Lane, l0: usize, m: &Miss, y: &mut [f32]) -> Result<(), String> {
        let l = l0 + m.layer;
        let mut want: Vec<(usize, [f32; MAX_ROWS])> = Vec::with_capacity(m.t * KE);
        for (i, (&e, &w)) in m.picks.iter().zip(m.weights).enumerate() {
            if m.miss[i] != 1 {
                continue;
            }
            if e < 0 || e as usize >= NEXPERTS {
                return Err(format!("layer {}: the router picked expert {e}", self.layers.start + l));
            }
            let k = want.iter().position(|x| x.0 == e as usize).unwrap_or_else(|| {
                want.push((e as usize, [0.0; MAX_ROWS]));
                want.len() - 1
            });
            want[k].1[i / KE] = w;
        }
        // the sum of a row must not depend on the other rows of the window
        want.sort_unstable_by_key(|x| x.0);
        let layer = self.layers.start + l;
        let f = &self.fmt[l];
        // experts that are not in RAM
        self.read.clear();
        self.held.clear();
        let files: Vec<usize> = want.iter().map(|x| x.0).filter(|&e| self.home[id(self.layers.len(), l, e) as usize].is_none()).collect();
        let mut held = Vec::new();
        if !files.is_empty() {
            let t0 = Instant::now();
            held = from_files(&self.files, layer, &files)?;
            let (dt, sought) = (t0.elapsed().as_secs_f64(), &self.sought);
            self.stats.read_s += dt;
            let n = self.layers.len();
            crate::log(|| format!("    layer {layer}: {} of {} experts from the files in {:.3} ms, {} of them read ahead", files.len(), want.len(), dt * 1e3, files.iter().filter(|&&e| sought.contains(&id(n, l, e))).count()));
        }
        let t1 = Instant::now();
        let mut next = held.iter();
        let picks: Vec<Pick> = want
            .iter()
            .map(|(e, w)| {
                match self.home[id(self.layers.len(), l, *e) as usize] {
                    Some(i) => f.pick(self.arena.blob(i), false, &w[..m.t]),
                    None => f.pick(next.next().unwrap(), true, &w[..m.t]),
                }
            })
            .collect();
        lane.run(m.x, &picks, Arith::Fine, y).map_err(|e| e.to_string())?;
        self.stats.cpu_s += t1.elapsed().as_secs_f64();
        self.stats.cpu_experts += want.len() as u64;
        self.stats.file_experts += files.len() as u64;
        Ok(())
    }

    /// A window with so many picks is done.
    pub fn count(&mut self, picks: usize, w: &WindowTime) {
        self.stats.lookups += picks as u64;
        self.stats.hits += picks as u64 - w.misses - w.replaced - w.left_out;
        self.stats.replaced += w.replaced;
        self.stats.left_out += w.left_out;
    }
}

impl Drop for Experts {
    fn drop(&mut self) {
        if let Some(f) = self.feeder.take() {
            let _ = f.wait(self.sent); // before the memory it copies from and to goes
        }
        self.jobs.clear(); // ends the threads
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    //! The bookkeeping without a GPU: the cache decides, and the test keeps the bytes (here an expert's number) in VRAM and in host memory.
    use super::*;
    use ds_store::ClassCfg;

    const LAYERS: usize = 20;
    const ALL: usize = LAYERS * NEXPERTS;
    /// Of the worker: slots, the ones among them that cannot be lent, host copies.
    const SLOTS: u32 = 2626;
    const FIXED: usize = 2328;

    struct Memory {
        cache: ExpertCache,
        vram: Vec<Option<u32>>,
        host: Vec<Option<u32>>,
        home: Vec<Option<usize>>,
        /// Copies on their way: expert, slot, place in host memory, back to it, and the moment when it is there.
        way: Vec<(u32, u32, usize, bool, usize)>,
        /// The moment when the bus is free.
        bus: usize,
        /// The table of the graph that runs.
        table: Vec<i32>,
    }

    impl Memory {
        /// Three classes of experts, by layer. The most used ones are in VRAM, most of them without a host copy.
        fn new() -> Memory {
            let class_of: Vec<u8> = (0..ALL).map(|i| (i % LAYERS / 7) as u8).collect();
            let of = |k: u8| class_of.iter().filter(|&&c| c == k).count();
            let classes = [0, 1, 2].map(|k| ClassCfg { slot_bytes: 1, slots: (of(k) * SLOTS as usize / ALL) as u32 });
            let mut cache = ExpertCache::new(CacheConfig::default(), &classes, &[0; 3], &class_of);
            cache.keep_free(&[0, 1, 2].map(|k| (32 * of(k)).div_ceil(ALL) as u32));
            let mut m = Memory { cache, vram: vec![None; SLOTS as usize], host: Vec::new(), home: vec![None; ALL], way: Vec::new(), bus: 0, table: Vec::new() };
            for c in m.cache.plan(usize::MAX) {
                m.vram[c.slot as usize] = Some(c.expert);
                m.cache.copy_done(c.expert);
            }
            m.cache.make_room();
            let mut fixed = 0;
            for e in 0..ALL as u32 {
                if m.cache.table()[e as usize] != NO_SLOT && fixed < FIXED {
                    m.cache.not_in_host(e);
                    fixed += 1;
                } else {
                    m.home[e as usize] = Some(m.host.len());
                    m.host.push(Some(e));
                }
            }
            m
        }

        fn copy(&mut self, c: ds_store::Copy, now: usize, runs: bool) {
            assert!(!runs || (c.evicted.is_none() && !self.table.contains(&(c.slot as i32))), "{c:?}: the running graph uses this slot");
            self.vram[c.slot as usize] = None;
            self.bus = self.bus.max(now) + 1;
            self.way.push((c.expert, c.slot, self.home[c.expert as usize].expect("no host copy to send"), false, self.bus));
        }

        /// What [`Experts::after`] does, or [`Experts::beside`] while a graph runs. Returns how many copies into VRAM.
        fn change(&mut self, now: usize, runs: bool) -> usize {
            let [most, saves] = [IN_FLIGHT, SAVES].map(|n| n.saturating_sub(self.way.iter().filter(|w| w.3 == (n == SAVES)).count()));
            let copies = if runs { self.cache.plan_beside(most) } else { self.cache.plan(most) };
            let n = copies.len();
            copies.into_iter().for_each(|c| self.copy(c, now, runs));
            if !runs {
                self.cache.make_room();
            }
            for s in self.cache.plan_saves(saves) {
                // the graph has the expert whose host copy goes, and does not ask for it
                assert!(!runs || (self.table[s.instead_of as usize] != NO_SLOT && self.table[s.expert as usize] != NO_SLOT), "{s:?}");
                let at = self.home[s.instead_of as usize].take().expect("no host copy to give away");
                self.host[at] = None;
                self.way.push((s.expert, s.slot.expect("no expert is in the files only"), at, true, now + 2));
            }
            n
        }

        /// The bytes that are there by now. What has come into VRAM the cache hears only between windows.
        fn land(&mut self, now: usize) -> Vec<(u32, bool)> {
            let mut came = Vec::new();
            for (e, slot, at, back, when) in std::mem::take(&mut self.way) {
                if when > now {
                    self.way.push((e, slot, at, back, when));
                    continue;
                }
                let (from, to) = if back { (self.vram[slot as usize], &mut self.host[at]) } else { (self.host[at], &mut self.vram[slot as usize]) };
                assert_eq!((from, *to), (Some(e), None), "a copy whose bytes have changed on the way");
                *to = from;
                if back {
                    self.home[e as usize] = Some(at);
                }
                came.push((e, back));
            }
            came
        }
    }

    /// 3,000 windows, half of them without a pause before them. Returns the misses, and the copies beside a window. `late`: as with DSRS_LATE.
    fn windows(late: bool) -> (usize, usize) {
        let mut x = 88172645463325252u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        let mut m = Memory::new();
        let (mut now, mut misses, mut beside) = (0, 0, 0);
        let mut last: Option<Vec<i32>> = None;
        let mut came: Vec<(u32, bool)> = Vec::new();
        for w in 0..3000 {
            // a few experts of a layer are used often; which ones they are changes slowly
            let mut picks: Vec<i32> = Vec::with_capacity(LAYERS * KE);
            for l in 0..LAYERS {
                while picks.len() < (l + 1) * KE {
                    let r = (below(1 << 20) as f64 / (1 << 20) as f64).powi(9);
                    let e = (((r * NEXPERTS as f64) as usize + w / 60) * 95 % NEXPERTS) as i32;
                    if !picks[l * KE..].contains(&e) {
                        picks.push(e);
                    }
                }
            }
            let ids = |p: &[i32]| p.iter().enumerate().map(|(i, &e)| id(LAYERS, i / KE, e as usize)).collect::<Vec<_>>();
            let waits = below(2) == 0;
            let tell = |m: &mut Memory, came: &mut Vec<(u32, bool)>| came.drain(..).for_each(|(e, back)| if back { m.cache.saved(e) } else { m.cache.copy_done(e) });
            tell(&mut m, &mut came);
            if let Some(p) = last.take_if(|_| !(late && waits)) {
                m.cache.count(&ids(&p), 1);
                m.change(now, false);
            }
            if !waits {
                now += 6;
                came = m.land(now);
                tell(&mut m, &mut came);
            }
            for e in m.cache.leave(|e| last.as_ref().is_some_and(|p| used(p, 1, LAYERS, e))) {
                assert!(late && !last.as_ref().is_some_and(|p| ids(p).contains(&e)), "expert {e} goes right after it was used");
            }
            // a graph starts
            m.table = m.cache.table().to_vec();
            for l in 0..LAYERS {
                if late && l == 0 {
                    if let Some(p) = last.take() {
                        m.cache.count(&ids(&p), 1);
                    }
                    beside += m.change(now, true);
                }
                now += 1;
                came.extend(m.land(now));
                for &e in &picks[l * KE..(l + 1) * KE] {
                    let e = id(LAYERS, l, e as usize);
                    if m.table[e as usize] != NO_SLOT {
                        assert_eq!(m.vram[m.table[e as usize] as usize], Some(e), "window {w}, layer {l}");
                    } else if !came.contains(&(e, false)) {
                        misses += 1;
                        assert_eq!(m.host[m.home[e as usize].expect("a missing expert without a host copy")], Some(e), "window {w}, layer {l}");
                    }
                }
                // half of what a later layer will pick is guessed
                for &e in picks.get((l + AHEAD) * KE..(l + AHEAD) * KE + KE / 2).unwrap_or(&[]) {
                    let c = if m.bus < now + AHEAD { m.cache.take(id(LAYERS, l + AHEAD, e as usize)) } else { None };
                    c.into_iter().for_each(|c| m.copy(c, now, true));
                }
            }
            for (e, &s) in m.table.iter().enumerate().filter(|x| *x.1 != NO_SLOT) {
                assert_eq!(m.vram[s as usize], Some(e as u32), "window {w}: slot {s} has changed under the graph");
            }
            last = Some(picks);
        }
        (misses, beside)
    }

    #[test]
    fn a_graph_keeps_its_experts_while_the_window_before_it_is_counted() {
        let (between, none) = windows(false);
        let (late, beside) = windows(true);
        println!("{} picks: {between} misses, {late} with the bookkeeping beside the next window, which started {beside} copies", 3000 * LAYERS * KE);
        assert!(none == 0 && beside > 1000);
        assert!(late as f64 <= 1.03 * between as f64, "{late} misses, {between} without");
    }

    #[test]
    fn every_class_has_slots_that_can_change() {
        // class 0: 40 experts, all hotter than the 160 of class 1
        let class_of: Vec<u8> = (0..200).map(|i| (i >= 40) as u8).collect();
        let v = super::by_share(&(0..200).collect::<Vec<u32>>(), &class_of, 2);
        let last = |c: u8| v[180..].iter().copied().filter(|&i| class_of[i as usize] == c).collect::<Vec<u32>>();
        assert_eq!((last(0), last(1)), ((36..40).collect(), (184..200).collect()));
        // within a class the hottest still come first: they get the first slots, those that never change
        assert!((0..2).all(|c| v.iter().filter(|&&i| class_of[i as usize] == c).is_sorted()));
        assert_eq!(v.iter().collect::<std::collections::HashSet<_>>().len(), 200);
    }

    #[test]
    fn who_was_used_by_a_window() {
        // two layers, two rows
        let picks: Vec<i32> = (0..2 * 2 * KE as i32).map(|i| 10 * i).collect();
        let all: Vec<u32> = picks.iter().enumerate().map(|(i, &e)| id(2, i / (2 * KE), e as usize)).collect();
        for e in 0..(2 * NEXPERTS) as u32 {
            assert_eq!(used(&picks, 2, 2, e), all.contains(&e), "{e}");
        }
    }
}
