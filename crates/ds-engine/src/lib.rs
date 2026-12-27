//! ds-engine: the whole DeepSeek V4.1 Flash model on one GPU.
//!
//! - [`stage::Stage`]: a contiguous range of trunk layers on one CUDA device, run as one CUDA graph per window; the experts live in
//!   RAM and VRAM ([`experts`]), and the CPU computes the ones that are not in VRAM. A second stage runs in another process.
//! - [`Engine`]: embedding -> stages -> final norm + head, and the drafter; one conversation per seat.
//! - [`write::Writer`]: replies written with drafts, one or more at a time.
//! - [`sessions::Sessions`]: which conversations are kept, and where a new prompt can go on ([`state`] moves their rows).
//! - [`whole`]: texts whose every position goes through all layers, for what it leaves there.

mod chances;
mod draft;
pub mod experts;
pub mod dense;
pub mod far;
mod help;
pub mod read;
pub mod remote;
pub mod rows;
pub mod sessions;
pub mod stage;
pub mod state;
pub mod whole;
pub mod write;

pub use experts::CacheStats;
pub use read::ReadTimes;
pub use ds_link::RowFmt;
pub use remote::{Remote, RemoteOpts};
pub use stage::{InputHook, LayerTrace, Run, Stage, StageOpts, StageTimes};

use ds_cuda::dspark::DraftGpu;
use ds_cuda::dspark::SEED_MAX;
use ds_cuda::layer::whole::Head;
use ds_cuda::short::{ShortHead, TopHead};
pub use ds_cuda::stage::Sub;
use ds_cuda::stage::{WindowOut, TAPS};
use ds_ref::{Model, Options};
use read::{read_on, ReadOut};
use stage::{merge, D, HC};
use state::{Left, State};
use std::collections::VecDeque;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The trunk shards of a model directory: `*-NNNNN-of-MMMMM.gguf` sorted by NNNNN (the names differ between the shards of the
/// some re-packed sets, so the directory scan of ds-gguf does not find them all).
pub fn shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let num = name.strip_suffix(".gguf").and_then(|n| n.rfind("-of-").map(|i| n[..i].to_string()));
        if let Some(n) = num.and_then(|n| n.rsplit('-').next().and_then(|x| x.parse::<u32>().ok())) {
            v.push((n, p));
        }
    }
    v.sort();
    if v.is_empty() {
        return Err(format!("no *-NNNNN-of-MMMMM.gguf files in {}", dir.display()));
    }
    Ok(v.into_iter().map(|x| x.1).collect())
}

/// The token that stands at every position of a picture.
pub const PICTURE_TOKEN: &str = "<｜deepseek_image｜>";

/// The CPU side of the model: metadata, embedding and Engram table access, rope tables. No weights in RAM. Of ds-ref's options only
/// `ix_topk` and `cand_blocks` (tests) are supported.
pub fn host_model(paths: &[PathBuf], opts: Options) -> Result<Model, String> {
    if opts.no_engram || opts.no_compressed {
        return Err("the GPU engine always runs the Engram layers and the compressed rows".into());
    }
    let mut m = Model::load_filtered(paths, opts, &|_| false, &mut |_| {})?;
    let tokens = m.set.read_string_array("tokenizer.ggml.tokens").map_err(|e| e.to_string())?;
    m.hash.picture = tokens.iter().position(|t| t == PICTURE_TOKEN).map(|i| i as u32);
    Ok(m)
}

/// Rows of a picture (the encoder's: BF16, 5120 values each) in a conversation, for the positions from `at` on.
#[derive(Clone, Debug)]
pub struct PictureRows {
    pub at: usize,
    pub rows: Arc<Vec<u16>>,
}

/// Settings of [`Engine::load`].
#[derive(Clone, Debug)]
pub struct EngineOpts {
    /// First layers of the second, third, ... stage (empty: one stage with all layers).
    pub split: Vec<usize>,
    /// VRAM for the expert caches of all stages together, shared out by the number of layers.
    pub expert_bytes: usize,
    /// Longest conversation in positions.
    pub max_pos: usize,
    /// Conversations held at the same time.
    pub seats: usize,
    /// Load the drafter (`*DSpark.gguf` in the model directory, about 8 GB of VRAM).
    pub draft: bool,
    /// Tensors of the drafter that are taken from this file (safetensors) instead: one that was trained further.
    pub draft_changes: Option<std::path::PathBuf>,
    /// Test only: replace the indexer's top-k (512), so its scoring path runs on short prompts.
    pub ix_topk: Option<usize>,
    /// The layers from `first_layer` on run in another process (`dsrs worker`). `split` then cuts only the layers here, and
    /// `expert_bytes` is the cache of this process alone.
    pub remote: Option<RemoteOpts>,
    /// Host RAM for expert copies of all stages together, shared out like `expert_bytes`.
    pub ram_bytes: usize,
    /// What the caller will still take for itself after the engine has loaded, of the RAM and of the VRAM of the first card (`dsrs serve`: conversations and pictures). It
    /// counts only where some experts are only in the files: then the engine takes most of what is free, for experts that were read last and for work memory.
    pub leave_ram: u64,
    pub leave_vram: usize,
    /// Threads of the CPU expert kernels; 0 = all CPUs but four, and each thread keeps its CPU.
    pub threads: usize,
    /// Tests: a graph per layer, needed for traces and layer inputs.
    pub per_layer: bool,
    /// The CUDA device of the stages here, or two that each compute half of every layer; `expert_bytes` then counts for each.
    pub devices: Vec<i32>,
    /// `[layer][expert]` of the whole model: how often each expert was used before. The most used ones start in VRAM.
    pub counts: Option<Arc<Vec<Vec<u64>>>>,
    /// [`Engine::feed`] reads this many tokens or more in bulk ([`Engine::read`]). On both PCs that is faster than windows from about
    /// 70 tokens on.
    pub read_from: usize,
    /// Most rows of a block of a bulk read: every block has the experts copied into VRAM once more, but its steps take the longer the more
    /// rows it has ([`Engine::read_block`] can be changed between reads).
    pub read_block: usize,
    /// Shortcuts for experts that are not in VRAM, here and on the worker, while replies are written ([`Engine::feed`] reads without
    /// them). They change the output. Default: none.
    pub sub: Sub,
    /// Matrices that are taken from here instead of the model file ([`dense`]); they change the output. For the layers of this process.
    pub dense: Option<Arc<dense::Dense>>,
}

impl Default for EngineOpts {
    fn default() -> Self {
        EngineOpts { split: Vec::new(), expert_bytes: 16_000_000_000, max_pos: 4096, seats: 1, draft: false, draft_changes: None, ix_topk: None, remote: None, ram_bytes: 80_000_000_000, leave_ram: 0, leave_vram: 0, threads: 0, per_layer: false, devices: vec![0], counts: None, read_from: 80, read_block: 32768, sub: Sub::default(), dense: None }
    }
}

/// Everything around the stages, in seconds since the last [`Engine::take_times`].
#[derive(Default, Clone, Copy, Debug)]
pub struct Times {
    pub embed: f64,
    pub head: f64,
    /// Waiting for drafts.
    pub draft: f64,
    /// Waiting for the worker.
    pub worker: f64,
    pub stages: StageTimes,
    pub cache: CacheStats,
    pub read: ReadTimes,
}

/// A read in bulk that is under way.
struct Reading {
    seat: usize,
    p0: usize,
    /// Its number at the worker.
    number: Option<u32>,
    /// All layers here are done, and the worker does the rest since then.
    waits: Option<Instant>,
    /// The blocks that are not through the layers here.
    blocks: VecDeque<Range<usize>>,
    out: ReadOut,
}

/// The model as this process sees it: its own stages, the worker's behind `remote`.
pub struct Engine {
    host: Arc<Model>,
    stages: Vec<Stage>,
    head: Head,
    /// The same with only the likely tokens, for writing.
    top: TopHead,
    drafter: Option<DraftGpu>,
    remote: Option<Remote>,
    cancel: Arc<AtomicBool>,
    max_pos: usize,
    /// As in [`EngineOpts`].
    pub read_from: usize,
    pub read_block: usize,
    /// Bulk reads leave states and rows for the store in `left`.
    keep_states: bool,
    left: Option<Left>,
    reading: Option<Reading>,
    /// Seats that got a state without the window rows of the later layers: a bulk read has to come next.
    blind: Vec<bool>,
    /// As in [`EngineOpts`].
    sub: Sub,
    times: Times,
}

/// A token whose logit is so far below the best one, with less than two millionths of its probability, is not a likely one ([`write::Next`]).
const LIKELY: f32 = 13.0;

/// A line for the timeline on stderr, if DSRS_LOG is set: milliseconds since the first line, and what has just happened.
pub fn log(what: impl FnOnce() -> String) {
    static T: std::sync::OnceLock<Option<Instant>> = std::sync::OnceLock::new();
    if let Some(t) = T.get_or_init(|| std::env::var_os("DSRS_LOG").map(|_| Instant::now())) {
        eprintln!("LOG {:.3} {}", t.elapsed().as_secs_f64() * 1e3, what());
    }
}

/// The stages of one process over `cuts` (first layer of the whole run, then the end of each stage). `devices`: the CUDA device of
/// each stage, or the two that share its layers, `o.expert_bytes` of slots on each; empty = all on `o.devices`, which they share by the
/// number of layers.
pub fn build_stages(host: &Arc<Model>, cuts: &[usize], devices: &[Vec<i32>], o: &StageOpts, progress: &mut dyn FnMut(&str)) -> Result<Vec<Stage>, String> {
    let (head, last) = (cuts[0], *cuts.last().unwrap());
    let mut stages = Vec::new();
    let lane = stage::cpu_lane(o.threads, host.cfg.swiglu_limit)?;
    for (i, w) in cuts.windows(2).enumerate() {
        let (first, end) = (w[0], w[1]);
        if end <= first || end > host.cfg.n_layers {
            return Err(format!("stage cuts {cuts:?}: the first layers must rise and stay below {}", host.cfg.n_layers));
        }
        let share = |b: usize| (b as f64 * (end - first) as f64 / (last - head) as f64) as usize;
        let t0 = Instant::now();
        // a device of its own has the whole VRAM budget
        let (devices, vram) = devices.get(i).map_or((&o.devices, share(o.expert_bytes)), |d| (d, o.expert_bytes));
        let so = StageOpts { devices: devices.clone(), expert_bytes: vram, ram_bytes: share(o.ram_bytes), ..o.clone() };
        let s = Stage::new(host.clone(), head, first..end, (end < last).then_some(end), &so, lane.clone(), progress)?;
        progress(&format!(
            "stage {first}..{end}: {:.2} GB dense weights, expert cache {} slots, {:.1} s",
            s.dense_bytes as f64 / 1e9,
            s.cache_fill().0,
            t0.elapsed().as_secs_f64()
        ));
        stages.push(s);
    }
    Ok(stages)
}

/// One window through the stages in order; after an error all of them stand at `r.p0` again. `idle` is called again and again while the GPU
/// works.
pub fn run_stages(stages: &mut [Stage], r: Run, h: &[f32], pre: &[f32], idle: &mut dyn FnMut()) -> Result<WindowOut, String> {
    let mut o: Option<WindowOut> = None;
    for i in 0..stages.len() {
        let (before, rest) = stages.split_at_mut(i);
        let (h, pre) = o.as_ref().map_or((h, pre), |o| (&o.h[..], &o.pre[..]));
        match rest[0].run(&[r], h, pre, before.last(), idle) {
            Ok(n) => o = Some(merge(o, n)),
            Err(e) => {
                // the stages that already took this window go back
                for s in before {
                    s.truncate(r.seat, r.p0).map_err(|t| format!("{e}; {t}"))?;
                }
                return Err(e);
            }
        }
    }
    o.ok_or_else(|| "no stage".into())
}

impl Engine {
    pub fn load(dir: &Path, o: &EngineOpts, progress: &mut dyn FnMut(&str)) -> Result<Engine, String> {
        // a line for each part with its seconds: what the start takes
        let mut last = Instant::now();
        let mut took = move || std::mem::replace(&mut last, Instant::now()).elapsed().as_secs_f64();
        let host = Arc::new(host_model(&shards(dir)?, Options { ix_topk: o.ix_topk, ..Default::default() })?);
        let n = host.cfg.n_layers;
        let end = o.remote.as_ref().map_or(n, |r| r.first_layer);
        let mut cuts = vec![0];
        cuts.extend_from_slice(&o.split);
        cuts.push(end);
        // the worker is asked first: a refusal shows before the weights are loaded here. If it may still be loading, both load at once
        let (mut remote, mut later) = (None, None);
        if let Some(r) = o.remote.clone() {
            let id = remote::identity(&host.set, r.first_layer..n)?;
            if r.wait.is_zero() {
                remote = Some(Remote::connect(r, id)?);
            } else {
                later = Some(std::thread::spawn(move || Remote::connect(r, id)));
            }
        }
        progress(&format!("model headers{}: {:.1} s", if remote.is_some() { " and the worker's answer" } else { "" }, took()));
        let stages = build_stages(&host, &cuts, &[], &StageOpts { max_pos: o.max_pos, seats: o.seats, expert_bytes: o.expert_bytes, ram_bytes: o.ram_bytes, leave_ram: o.leave_ram, leave_vram: o.leave_vram, threads: o.threads, per_layer: o.per_layer, devices: o.devices.clone(), counts: o.counts.clone(), dense: o.dense.clone() }, progress)?;
        took();
        let out = host.set.require_tensor("output.weight").map_err(|e| e.to_string())?;
        let norm = host.set.require_tensor("output_norm.weight").map_err(|e| e.to_string())?;
        if norm.ty.id() != 0 {
            return Err("output_norm.weight: expected F32".into());
        }
        let norm: Vec<f32> = host.set.read_tensor(norm).map_err(|e| e.to_string())?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let head = Head::new(&host.set.read_tensor(out).map_err(|e| e.to_string())?, out.ty.id(), out.n_rows() as usize, &norm, host.cfg.eps)?;
        let short = Arc::new(ShortHead::new(head.matrix(), out.n_rows() as usize)?);
        let top = TopHead::new(short.clone(), &norm, host.cfg.eps, LIKELY)?;
        progress(&format!("output head and its 2-bit copy: {:.1} s", took()));
        let drafter = if o.draft { Some(draft::load(dir, o.draft_changes.as_deref(), &host, short, o.seats)?) } else { None };
        if drafter.is_some() {
            progress(&format!("drafter: {:.1} s", took()));
        }
        if let Some(t) = later {
            remote = Some(t.join().map_err(|_| "the thread that connects to the worker has ended")??);
            progress(&format!("waited {:.1} s more for the worker", took()));
        }
        let mut e = Engine { host, stages, head, top, drafter, remote, cancel: Arc::new(AtomicBool::new(false)), max_pos: o.max_pos, read_from: o.read_from, read_block: o.read_block, keep_states: false, left: None, reading: None, blind: vec![false; o.seats], sub: Sub::default(), times: Times::default() };
        e.set_sub(o.sub);
        Ok(e)
    }

    pub fn host(&self) -> &Model {
        &self.host
    }

    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// The folder that the worker offers for conversations, if there is a worker ([`far`]).
    pub fn worker_folder(&self) -> Option<far::Far> {
        self.remote.as_ref().map(|r| r.folder())
    }

    /// Positions a conversation holds.
    pub fn pos(&self, seat: usize) -> usize {
        self.stages[0].pos(seat)
    }

    /// Most positions of a conversation.
    pub fn max_pos(&self) -> usize {
        self.max_pos
    }

    /// Rows of a seat through the layers here.
    fn here(&mut self, r: Run) -> Result<WindowOut, String> {
        let (h, pre) = self.enter(r.tokens)?;
        run_stages(&mut self.stages, r, &h, &pre, &mut || {})
    }

    /// The streams and the pre vectors that enter the first layer: a token's embedding row (BF16-rounded f32) in all four streams, and
    /// 1, 0, 0, 0 (ds-ref forward()).
    fn enter(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let t0 = Instant::now();
        let mut h = Vec::with_capacity(tokens.len() * HC * D);
        for &id in tokens {
            let e = self.host.embed(id)?;
            (0..HC).for_each(|_| h.extend_from_slice(&e));
        }
        self.times.embed += t0.elapsed().as_secs_f64();
        Ok((h, [1.0, 0.0, 0.0, 0.0].repeat(tokens.len())))
    }

    /// GPU milliseconds of a window of `ids` in every stage here: the graph alone, `repeats` times, without the host's part. Experts that
    /// are not in VRAM give way to some that are.
    pub fn graph_ms(&mut self, seat: usize, ids: &[u32], repeats: usize) -> Result<Vec<f64>, String> {
        let r = Run { seat, p0: self.pos(seat), tokens: ids };
        self.stages.iter_mut().for_each(|s| s.set_sub(Sub { rho: f32::MIN_POSITIVE, once: self.sub.once, ..Sub::default() }));
        let out = self.here(r);
        let ms = out.and_then(|_| self.stages.iter_mut().map(|s| s.graph_ms(r, repeats)).collect());
        self.set_sub(self.sub);
        self.truncate(seat, r.p0)?;
        ms
    }

    /// The worker's answer to a window.
    fn answer(&mut self, window: u32) -> Result<WindowOut, String> {
        self.stages.iter_mut().for_each(|s| s.rest());
        let t0 = Instant::now();
        log(|| format!("wait {window}"));
        let o = self.remote.as_mut().ok_or("no worker")?.recv(window, &self.cancel);
        if let Some(t) = self.remote.as_ref().and_then(|r| r.times.last()) {
            log(|| format!("got {window}: worker {:.3} ms, link {:.3}, waited there {:.3}, here {:.3}", t.worker_us / 1e3, t.link_us / 1e3, t.queue_us / 1e3, t.late_us / 1e3));
        }
        self.times.worker += t0.elapsed().as_secs_f64();
        o
    }

    /// The drafter's window rows for the first `n` positions that left `taps`, from `p0` on.
    fn seed(&mut self, seat: usize, p0: usize, taps: &[Vec<f32>; TAPS], n: usize) -> Result<(), String> {
        self.drafter.as_mut().map_or(Ok(()), |d| draft::seed(d, seat, p0, taps, n))
    }

    /// Logits (rows x vocab) of the trunk's output rows.
    fn logits(&mut self, x: &[f32]) -> Result<&[f32], String> {
        let t0 = Instant::now();
        let l = self.head.run(x);
        self.times.head += t0.elapsed().as_secs_f64();
        l
    }

    /// Feed `ids` at the next positions of a seat, `window` (1 to 8) rows per pass, or in bulk if there are enough of them; returns
    /// the logits after the last one. After an error the seat stands after the last window that is complete (after a bulk read: see
    /// [`Engine::read`]).
    pub fn feed(&mut self, seat: usize, ids: &[u32], window: usize) -> Result<Vec<f32>, String> {
        if self.in_bulk(seat, ids) {
            return self.read(seat, ids);
        }
        let sub = self.sub;
        let exact = Sub { once: sub.once, ..Sub::default() };
        if sub != exact {
            self.set_sub(exact);
        }
        let x = self.windows(seat, ids, window, false);
        self.set_sub(sub);
        let x = x?.x;
        Ok(self.logits(&x[x.len() - D..])?.to_vec())
    }

    /// The shortcuts of the windows from now on, here and on the worker.
    pub fn set_sub(&mut self, s: Sub) {
        self.sub = s;
        self.stages.iter_mut().for_each(|x| x.set_sub(s));
        if let Some(r) = &mut self.remote {
            r.set_sub(s);
        }
    }

    /// Feed `ids` in windows; returns the log-probability of each of them after the first, given everything before it.
    pub fn score(&mut self, seat: usize, ids: &[u32], window: usize) -> Result<Vec<f32>, String> {
        let x = self.windows(seat, ids, window, true)?.x;
        self.logprobs(&x[..x.len() - D], &ids[1..])
    }

    /// Feed `last`, the token that follows what a seat holds, and all of `ids` but the last one; returns the log-probability of each of `ids`,
    /// which somebody else has chosen.
    pub fn told(&mut self, seat: usize, last: u32, ids: &[u32]) -> Result<Vec<f32>, String> {
        let Some((_, fed)) = ids.split_last() else { return Ok(Vec::new()) };
        let x = self.windows(seat, &[&[last], fed].concat(), SEED_MAX, true)?.x;
        self.logprobs(&x, ids)
    }

    /// The log-probabilities of `ids`, each after its row of the trunk's output.
    fn logprobs(&mut self, x: &[f32], ids: &[u32]) -> Result<Vec<f32>, String> {
        let v = self.head.vocab();
        if let Some(id) = ids.iter().find(|&&id| id as usize >= v) {
            return Err(format!("token {id} is outside the vocabulary of {v}"));
        }
        let mut out = Vec::with_capacity(ids.len());
        for (x, next) in x.chunks(SEED_MAX * D).zip(ids.chunks(SEED_MAX)) {
            for (l, &id) in self.logits(x)?.chunks_exact(v).zip(next) {
                let top = l.iter().copied().fold(f32::MIN, f32::max);
                let sum: f64 = l.iter().map(|&y| ((y - top) as f64).exp()).sum();
                out.push(((l[id as usize] - top) as f64 - sum.ln()) as f32);
            }
        }
        Ok(out)
    }

    /// Does [`Engine::feed`] read these ids in bulk? (Beside a read that is under way there can only be windows.)
    pub fn in_bulk(&self, seat: usize, ids: &[u32]) -> bool {
        (ids.len() >= self.read_from && self.reading.is_none()) || self.blind.get(seat) == Some(&true) || self.host.hash.picture.is_some_and(|p| ids.contains(&p))
    }

    /// The pictures of the conversation that is read next: every position with [`PICTURE_TOKEN`] needs its row.
    pub fn show(&mut self, pictures: Vec<PictureRows>) {
        self.stages[0].pictures = pictures;
    }

    /// Read `ids` at the next positions of a seat in bulk (read.rs); returns the logits after the last one. After an error the seat
    /// stands where it was, or it is empty if the read has overwritten rows it would need there.
    pub fn read(&mut self, seat: usize, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.begin_read(seat, ids)?;
        loop {
            if let Some(l) = self.step_read(Duration::from_millis(5))? {
                return Ok(l);
            }
        }
    }

    /// Round the large dense matrices of all layers, which must be in this process, to `bits` bits (q_b, output_a, output_b, the shared expert's gate and up, its
    /// down) by what they see in `texts`, each of them at most one
    /// block of a read, and write them to `out` for [`dense::Dense`]. With `test` nothing is written: it prints how good the matrices of that file are for these texts.
    /// Eight layers at a time, since a layer's second moments take 0.94 GB of host memory.
    pub fn make_dense(&mut self, texts: &[Vec<u32>], out: Option<&std::path::Path>, test: Option<Arc<dense::Dense>>, bits: [u32; 5]) -> Result<(), String> {
        if self.remote.is_some() || self.stages.len() != 1 || texts.is_empty() {
            return Err("this needs all layers in one stage here, and a text".into());
        }
        let maker = Arc::new(dense::Maker::new(out, test, bits)?);
        let n = self.host.cfg.n_layers;
        let mut all = || {
            for l in (0..n).step_by(8) {
                for (i, t) in texts.iter().enumerate() {
                    maker.text(l..(l + 8).min(n), i == 0, i + 1 == texts.len());
                    self.reset();
                    self.stages[0].maker = Some(maker.clone());
                    match self.read(0, t) {
                        Err(e) if !e.contains(dense::ENOUGH) => return Err(e),
                        _ => {}
                    }
                }
            }
            Ok(())
        };
        let r = all();
        self.stages[0].maker = None;
        self.reset();
        r
    }

    /// Begin what [`Engine::read`] does; [`Engine::step_read`] goes on with it. Until it is over, windows of other seats may run, but no other
    /// read.
    pub fn begin_read(&mut self, seat: usize, ids: &[u32]) -> Result<(), String> {
        if ids.is_empty() || seat >= self.stages[0].seats() || self.reading.is_some() {
            return Err("read: at least one token, a seat that exists, one read at a time".into());
        }
        log(|| format!("read of {}", ids.len()));
        let p0 = self.pos(seat);
        self.left = self.keep_states.then(|| Left { seat, rows: p0..p0, ..Default::default() });
        match self.first_steps(seat, p0, ids) {
            Ok(r) => {
                self.reading = Some(r);
                Ok(())
            }
            Err(e) => self.after_failed_read(seat, p0).and(Err(e)),
        }
    }

    fn first_steps(&mut self, seat: usize, p0: usize, ids: &[u32]) -> Result<Reading, String> {
        let number = match &mut self.remote {
            Some(m) => Some(m.read(seat, p0, ids)?),
            None => None,
        };
        log(|| "  the worker knows the tokens".into());
        let mut blocks = Vec::new();
        for s in self.stages.iter_mut().rev() {
            blocks = s.read_begin(seat, ids, self.read_block, self.keep_states)?;
        }
        log(|| format!("  begun: {blocks:?}"));
        Ok(Reading { seat, p0, number, waits: None, blocks: blocks.into(), out: ReadOut::default() })
    }

    /// Go on with the read that is under way, by about one layer; returns the logits after its last row when it is over. After an error it
    /// is over too, as [`Engine::read`] says. `wait`: when only the worker has something left to do, wait so long for it.
    pub fn step_read(&mut self, wait: Duration) -> Result<Option<Vec<f32>>, String> {
        let mut r = self.reading.take().ok_or("no read is under way")?;
        let (seat, p0) = (r.seat, r.p0);
        let (x, taps) = match self.next_step(&mut r, wait) {
            Ok(Some(o)) => o,
            Ok(None) => {
                self.reading = Some(r);
                return Ok(None);
            }
            Err(e) => return self.after_failed_read(seat, p0).and(Err(e)),
        };
        self.blind[seat] = false;
        let n = taps[0].len() / D;
        self.seed(seat, self.pos(seat) - n, &taps, n)?;
        log(|| "seeded".into());
        let l = self.logits(&x)?.to_vec();
        log(|| "logits".into());
        Ok(Some(l))
    }

    /// Up to where the read that is under way has come, about.
    pub fn read_reached(&self) -> usize {
        let part = |b: &Range<usize>| b.start + (b.len() as f64 * self.stages[0].read_share()) as usize;
        self.reading.as_ref().map_or(0, |r| r.blocks.front().map_or(self.pos(r.seat), part))
    }

    /// Rows of the block that a read has under way here.
    pub fn read_rows(&self) -> usize {
        self.reading.as_ref().and_then(|r| r.blocks.front()).map_or(0, |b| b.len())
    }

    /// Of a read from position 0 whose first block is under way here: the rows of that block, and about which share of its time is over. Nothing else would be
    /// lost with it by [`Engine::stop_read`].
    pub fn read_begun(&self) -> Option<(usize, f64)> {
        let r = self.reading.as_ref()?;
        let b = r.blocks.front().filter(|b| b.start == 0)?;
        let first = &self.stages[0];
        Some((b.len(), first.read_share() * first.layers().len() as f64 / self.host.cfg.n_layers as f64))
    }

    /// Give up the read that is under way, if there is one: its seat stands as after a read that failed.
    pub fn stop_read(&mut self) -> Result<(), String> {
        let Some(r) = self.reading.take() else { return Ok(()) };
        if let (Some(m), Some(w)) = (&mut self.remote, r.number) {
            m.forget(w);
        }
        self.after_failed_read(r.seat, r.p0)
    }

    /// Interrupt the read that is under way, if it is between two blocks and far enough from its end: its seat then stands behind the
    /// blocks that are done, and another read in bulk may go on from there at any time. Returns that position.
    pub fn pause_read(&mut self) -> Result<Option<usize>, String> {
        let first = &self.stages[0];
        let free = |r: &&Reading| !first.read_goes() && r.blocks.front().is_some_and(|b| b.start > r.p0 && b.start <= first.read_keeps());
        let Some(r) = self.reading.as_ref().filter(free) else { return Ok(None) };
        let (seat, p0, at, number) = (r.seat, r.p0, r.blocks[0].start, r.number);
        self.reading = None;
        self.stages.iter_mut().try_for_each(|s| s.read_cut(at))?;
        if let (Some(m), Some(w)) = (&mut self.remote, number) {
            m.cut_read(w, seat, p0, at - p0)?;
        }
        self.blind[seat] = true;
        log(|| format!("read interrupted at {at}"));
        Ok(Some(at))
    }

    fn after_failed_read(&mut self, seat: usize, p0: usize) -> Result<(), String> {
        self.cancel.store(false, SeqCst);
        self.stages.iter_mut().try_for_each(|s| s.read_end(false))?;
        // the rows of the finished blocks are still in VRAM
        if let Some(l) = self.left.take().filter(|l| !l.rows.is_empty()) {
            self.left = Some(self.rest_of(seat, l)?);
        }
        let at = self.stages.iter().map(|s| s.pos(seat)).min().unwrap().min(p0);
        if self.truncate(seat, at).is_err() {
            self.truncate(seat, 0)?;
        }
        Ok(())
    }

    /// The next layer of a read, or what comes after the last one; at its end the last row's output and the taps of the last rows.
    fn next_step(&mut self, r: &mut Reading, wait: Duration) -> Result<Option<(Vec<f32>, [Vec<f32>; TAPS])>, String> {
        if let Some(b) = r.blocks.front().cloned() {
            let end = b.end;
            let (first, rest) = self.stages.split_first_mut().unwrap();
            if !first.read_goes() {
                first.read_enter(b, None)?;
            }
            let Some(n) = first.read_layer(&self.cancel)? else { return Ok(None) };
            r.blocks.pop_front();
            let mut n = read_on(rest, r.seat, n, &self.cancel)?;
            log(|| format!("  block up to {end}"));
            let points = std::mem::take(&mut n.points);
            // so far the rows of every KV source are made here: the worker makes those of the streams it gets
            let made = if r.number.is_some() && !n.pre.is_empty() { n.from } else { end };
            match (&mut self.remote, r.number) {
                (Some(m), Some(w)) => {
                    m.part(w, &n)?;
                    log(|| "  handed over".into());
                }
                _ => r.out.append(std::mem::take(&mut n)),
            }
            if let Some(l) = &mut self.left {
                if r.number.is_none() || !n.sources.is_empty() {
                    l.rows.end = made;
                    l.sources.append(&mut n.sources);
                }
                l.points.extend(points.into_iter().map(|(pos, here)| State { pos, here, ..Default::default() }));
            }
            if !r.blocks.is_empty() {
                return Ok(None);
            }
        }
        if r.waits.is_none() {
            // the experts come back to their slots here while the worker does its part
            self.stages.iter_mut().try_for_each(|s| s.read_end(true))?;
            log(|| "  ended here".into());
            r.waits = Some(Instant::now());
        }
        match (&mut self.remote, r.number) {
            (Some(m), Some(w)) => {
                if !m.comes(w, wait, r.waits.unwrap(), &self.cancel) {
                    return Ok(None);
                }
                self.answer(w).map(|a| Some((a.x, a.taps)))
            }
            _ => Ok(Some((std::mem::take(&mut r.out.x), std::mem::take(&mut r.out.taps)))),
        }
    }

    /// Run `ids` in windows; returns the output rows and the taps of all of them, or of the last window only.
    pub(crate) fn windows(&mut self, seat: usize, ids: &[u32], window: usize, all: bool) -> Result<WindowOut, String> {
        if ids.is_empty() || window == 0 || window > SEED_MAX || seat >= self.stages[0].seats() {
            return Err("feed: at least one token, 1 to 8 rows per pass, a seat that exists".into());
        }
        let mut done = self.pos(seat);
        let r = self.feed_windows(seat, ids, window, all, &mut done);
        if let Err(e) = &r {
            for s in &mut self.stages {
                s.truncate(seat, done).map_err(|t| format!("{e}; {t}"))?;
            }
            self.cancel.store(false, SeqCst);
        }
        r
    }

    /// As [`Engine::windows`]. The next window runs here while the worker has the one before.
    fn feed_windows(&mut self, seat: usize, ids: &[u32], window: usize, all: bool, done: &mut usize) -> Result<WindowOut, String> {
        let end = *done + ids.len();
        let mut p0 = *done;
        let mut out: VecDeque<(usize, usize, Option<u32>, WindowOut)> = VecDeque::new();
        let mut last = WindowOut::default();
        let mut windows = ids.chunks(window);
        loop {
            let next = windows.next();
            if let Some(w) = next {
                if self.cancel.load(SeqCst) {
                    return Err(remote::CANCELLED.into());
                }
                let r = Run { seat, p0, tokens: w };
                let o = self.here(r)?;
                let id = match &mut self.remote {
                    Some(m) => Some(m.send(r, &o.h, &o.pre)?),
                    None => None,
                };
                out.push_back((p0, w.len(), id, o));
                p0 += w.len();
            }
            if out.len() == 2 || next.is_none() {
                let Some((at, t, id, mut o)) = out.pop_front() else { return Ok(last) };
                if let Some(id) = id {
                    let a = self.answer(id)?;
                    o = merge(Some(o), a);
                }
                if at + t + read::TAP_ROWS > end {
                    self.seed(seat, at, &o.taps, t)?;
                }
                *done = at + t;
                if all {
                    last.x.extend(o.x);
                    last.taps.iter_mut().zip(o.taps).for_each(|(a, b)| a.extend(b));
                } else {
                    last = o;
                }
            }
        }
    }

    /// Keep the first `n` positions of a conversation, if the seat can still go back that far.
    pub fn go_back(&mut self, seat: usize, n: usize) -> Result<bool, String> {
        Ok(n == self.pos(seat) || self.holds(seat, n) && self.truncate(seat, n).map(|_| true)?)
    }

    /// Keep the first `n` positions of a conversation. (The worker follows with the next window.)
    pub fn truncate(&mut self, seat: usize, n: usize) -> Result<(), String> {
        if let Some(b) = self.blind.get_mut(seat).filter(|_| n == 0) {
            *b = false;
        }
        self.stages.iter_mut().try_for_each(|s| s.truncate(seat, n))
    }

    /// Set the returned flag (from any thread) to stop [`Engine::feed`]: it returns an error with the conversation standing
    /// after the last finished window.
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// Link and worker time of every window that ran remotely since the last call.
    pub fn take_remote_times(&mut self) -> Vec<remote::WindowTime> {
        self.remote.as_mut().map(|r| std::mem::take(&mut r.times)).unwrap_or_default()
    }

    /// Empty every seat.
    pub fn reset(&mut self) {
        self.reading = None;
        self.stages.iter_mut().for_each(|s| s.reset());
        self.blind.fill(false);
        self.cancel.store(false, SeqCst);
    }

    /// Keep every layer's output from now on (slow; for comparisons with a reference dump), or stop.
    pub fn set_trace(&mut self, on: bool) {
        for s in &mut self.stages {
            s.trace = on.then(Vec::new);
        }
    }

    /// Tests: feed every layer the inputs `f` gives (see [`InputHook`]), or stop.
    pub fn set_inputs(&mut self, f: Option<InputHook>) {
        for s in &mut self.stages {
            s.inputs = f.clone();
        }
    }

    /// The traces since the last call, in layer order per pass.
    pub fn take_trace(&mut self) -> Vec<LayerTrace> {
        self.stages.iter_mut().flat_map(|s| s.trace.as_mut().map(std::mem::take).unwrap_or_default()).collect()
    }

    /// Times and expert cache counters since the last call, all stages added up; resets them.
    pub fn take_times(&mut self) -> Times {
        let mut t = std::mem::take(&mut self.times);
        for s in &mut self.stages {
            t.stages.add(&std::mem::take(&mut s.times));
            t.cache.add(&s.take_cache_stats());
            t.read.add(&s.take_read_times());
        }
        t
    }
}
