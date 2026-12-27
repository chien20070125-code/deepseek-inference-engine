//! Conversations kept between requests: ds-state's store decides where a prompt can go on, state.rs moves the
//! rows. Everything is kept in this process, the worker keeps nothing.
//!
//! A request: [`Sessions::open`] takes a seat and puts it behind the longest beginning of the prompt that costs least to go on from,
//! [`Sessions::read`] reads the rest, or [`Sessions::read_on`] part after part, the reply is written, [`Sessions::close`]. States are taken
//! - a few tokens before the end of every prompt: the next prompt of the conversation may leave out the thinking that follows here,
//!   and then differs from the last token or two on;
//! - at the end of every reply, for the clients that send it back as it was;
//! - on the way of a bulk read, for prompts that change in the middle, and for a read that is cancelled and comes again. These are parts of states, of use for
//!   prompts that are some thousand tokens longer;
//! - where stored conversations go on in several ways, as behind a system prompt ([`Open::fork`]).
//!
//! With [`Sessions::keep_on_disk`] what goes into the store goes to the disk too ([`ds_state::Keep`]), of this PC or of the worker's, and comes back
//! when a prompt begins like it, also after a restart.

use crate::read::SourceBytes;
use crate::remote::CANCELLED;
use crate::state::{Left, SourceRef, State};
use crate::{Engine, EngineOpts};
pub use ds_state::keep::{Files, Local};
pub use ds_state::{units_from_tokens, Keep, Unit};
use ds_state::{lcp, Blob, Key128, KvPage, NewPoint, PageCodec, PointKind, PointPolicy, Restore, RestoreKind, Resume, RowsCommit, StateError, Store, StoreConfig};
use std::any::Any;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The state of a prompt is taken this many tokens before its end or a little earlier (at most 16, see `read::TAP_ROWS`).
const BEFORE_END: usize = 8;

/// A state where conversations part is worth its time when it spares the later ones this many tokens.
const FORK: usize = 512;

/// Does position `p` lie in a picture, behind its first row? No conversation goes on from there.
fn inside(units: &[Unit], p: usize) -> bool {
    matches!(units.get(p), Some(Unit::Pic { idx, .. }) if *idx > 0)
}

/// Where the state of a prompt is taken: [`BEFORE_END`] tokens before its end, or near that. 0: nowhere, as in a prompt that is soon read again.
fn near_end(units: &[Unit]) -> usize {
    let (n, want) = (units.len(), units.len().saturating_sub(BEFORE_END) & !7);
    let near = (0..16).flat_map(|k| [want.saturating_sub(k), want + k]);
    near.into_iter().find(|&p| want > 0 && p > 0 && p < n && p + 16 >= n && p % 2 == 0 && !inside(units, p)).unwrap_or(0)
}

/// Compressed rows of every KV source for a run of positions. A row that several positions share belongs to the last of them.
#[derive(Clone, Debug)]
struct Page {
    /// Per source: positions per compressed row, and its rows.
    all: Arc<Vec<(usize, SourceBytes)>>,
    at: Range<usize>,
}

impl Page {
    fn views(&self) -> impl Iterator<Item = SourceRef<'_>> {
        self.all.iter().map(|(r, s)| s.view().part(self.at.start / r..self.at.end / r))
    }
}

impl Blob for Page {
    fn bytes(&self) -> usize {
        self.views().map(|s| s.rows.len() + s.keys.len()).sum()
    }
    fn encode(&self, out: &mut Vec<u8>) {
        let mut word = |v: usize| out.extend_from_slice(&(v as u32).to_le_bytes());
        word(self.at.start);
        word(self.all.len());
        for ((r, _), s) in self.all.iter().zip(self.views()) {
            [*r, s.layer, s.first, s.rows.len(), s.keys.len()].into_iter().for_each(&mut word);
        }
        for s in self.views() {
            out.extend_from_slice(s.rows);
            out.extend_from_slice(s.keys);
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl KvPage for Page {
    fn rows(&self) -> usize {
        self.at.len()
    }
    fn slice(&self, from: usize, to: usize) -> Arc<dyn KvPage> {
        Arc::new(Page { all: self.all.clone(), at: self.at.start + from..self.at.start + to })
    }
}

impl Blob for State {
    fn bytes(&self) -> usize {
        State::bytes(self)
    }
    fn encode(&self, out: &mut Vec<u8>) {
        for v in [self.pos, self.here.len(), self.worker.len(), self.drafter.len()] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        [&self.here, &self.worker, &self.drafter].into_iter().for_each(|v| out.extend_from_slice(v));
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reads what the two types above wrote.
struct Codec;

/// `N` words, then byte strings.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn words<const N: usize>(&mut self) -> Option<[usize; N]> {
        let (w, rest) = self.0.split_at_checked(N * 4)?;
        self.0 = rest;
        Some(std::array::from_fn(|i| u32::from_le_bytes([w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]]) as usize))
    }
    fn bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b.to_vec())
    }
}

impl PageCodec for Codec {
    fn decode_page(&self, rows: usize, bytes: &[u8]) -> Option<Arc<dyn KvPage>> {
        let mut b = Bytes(bytes);
        let [start, n] = b.words()?;
        let heads: Vec<[usize; 5]> = (0..n.min(64)).map(|_| b.words()).collect::<Option<_>>()?;
        let at = start..start + rows;
        let mut all = Vec::new();
        for [r, layer, first, x, y] in heads {
            let s = SourceBytes { layer, first, rows: b.bytes(x)?, keys: b.bytes(y)? };
            let v = s.view();
            if r == 0 || first != at.start / r || v.len() != at.end / r - first || v.len() * ds_cuda::pack::Fmt::Fp4p.row_bytes() != y {
                return None;
            }
            all.push((r, s));
        }
        b.0.is_empty().then(|| Arc::new(Page { all: Arc::new(all), at }) as _)
    }
    fn decode_blob(&self, bytes: &[u8]) -> Option<Arc<dyn Blob>> {
        let mut b = Bytes(bytes);
        let [pos, h, w, d] = b.words()?;
        let s = State { pos, here: b.bytes(h)?, worker: b.bytes(w)?, drafter: b.bytes(d)? };
        b.0.is_empty().then(|| Arc::new(s) as _)
    }
}

/// Changes with what [`Page`] and [`State`] write, and with what their bytes mean: rows kept by an older build are then not taken.
const CODEC: u32 = 1;

/// Of what the stored bytes mean, for the conversations on the disk: the model files of `dir` (what the two PCs compare, and the sizes and times of all
/// GGUF files there: weights, drafter, picture encoder), which layers' rows lie where, and whether a state has the drafter's window.
///
/// Not of options that only move the answers a little: the shortcuts, the trunk in 4 bits, rows in 8 bits, the size of a read's blocks. Rows of both kinds stand side by side
/// in one conversation anyway, some from reads and some from windows. A folder belongs to one identity, so each such change stopped the keeping.
pub fn identity(dir: &Path, o: &EngineOpts) -> Result<Key128, String> {
    let shards = crate::shards(dir)?;
    let set = ds_gguf::GgufSet::open_paths(&shards).map_err(|e| e.to_string())?;
    let model = crate::remote::identity(&set, 0..0)?.model_id;
    let mut files = Vec::new();
    for f in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let path = f.path();
        if path.extension().is_some_and(|x| x == "gguf") {
            let m = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let time = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            files.push(format!("{} {} {time}", f.file_name().to_string_lossy(), m.len()));
        }
    }
    files.sort();
    Ok(settings(&model, &files, o))
}

fn settings(model: &[u8], files: &[String], o: &EngineOpts) -> Key128 {
    let first = o.remote.as_ref().map_or(0, |r| r.first_layer);
    let all = format!("{CODEC} {files:?} {first} {} {}", o.devices.len(), o.draft);
    let mut h = ds_state::Hasher128::new(Key128::ZERO);
    h.write_bytes(model);
    h.write_bytes(all.as_bytes());
    h.finish()
}

/// How a prompt got its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// Nothing of it was there.
    New,
    /// The seat still held its beginning.
    Seat,
    /// From a saved state.
    State,
}

/// A read in bulk that is under way.
struct Going {
    seat: usize,
    /// Where the seat stood before.
    from: usize,
    /// The conversation up to where it reads.
    units: Vec<Unit>,
    /// Take the whole state at this position, near where it ends (0: none).
    state: usize,
    /// And go on with this: the tokens behind it, and the conversation up to their end.
    then: Option<(Vec<u32>, Vec<Unit>, usize)>,
}

/// A prompt in its seat.
#[derive(Clone, Copy, Debug)]
pub struct Open {
    pub seat: usize,
    /// The seat stands here: the prompt is to be read from this position on.
    pub pos: usize,
    pub how: How,
    /// Length of the longest beginning of the prompt that is stored.
    pub matched: usize,
    /// Several stored conversations have this much in common with the prompt and then go on in ways of their own, and none has left its state there: this one will (0: no).
    pub fork: usize,
}

pub struct Sessions {
    store: Store,
    /// The conversations on the disk, if they are kept there.
    disk: Option<Keep>,
    /// What the rows of each seat belong to.
    held: Vec<Vec<Unit>>,
    /// The read that is under way ([`Sessions::step`]).
    going: Option<Going>,
    t0: Instant,
    /// Seconds spent on copying rows and states out of VRAM.
    pub save_s: f64,
}

fn text(e: StateError) -> String {
    format!("conversation store: {e}")
}

impl Sessions {
    /// Keep up to `max_bytes` of conversations of `e`.
    pub fn new(e: &mut Engine, max_bytes: u64) -> Sessions {
        e.keep_states(true);
        let seats = e.stages()[0].seats();
        // the states of a bulk read are far enough from each other already
        let points = PointPolicy { thin: false, ..PointPolicy::design() };
        let cfg = StoreConfig { seats, max_bytes, points, dir: None, ..Default::default() };
        Sessions { store: Store::with_codec(cfg, Arc::new(Codec)), disk: None, held: vec![Vec::new(); seats], going: None, t0: Instant::now(), save_s: 0.0 }
    }

    /// Keep the conversations in a folder too, at most `max_bytes` of them, for after a restart: a [`Local`] one, or the worker's
    /// ([`Engine::worker_folder`]). `identity`: as [`identity`] gives it. The text of the conversations then lies on the disk. Returns what was
    /// found there.
    pub fn keep_on_disk(&mut self, files: Arc<dyn Files>, identity: Key128, max_bytes: u64) -> Result<String, String> {
        let t0 = Instant::now();
        let (keep, r) = Keep::open_in(files.clone(), identity, max_bytes, Arc::new(Codec))?;
        self.disk = Some(keep);
        let found = format!("{} files, {:.2} GB ({} damaged and {} old ones removed)", r.files, r.bytes as f64 / 1e9, r.damaged, r.old);
        Ok(format!("conversations are kept in {}: {found}, {:.2} s", files.place(), t0.elapsed().as_secs_f64()))
    }

    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Take a seat for a prompt. `ids`: its tokens, as the model sees them. The seat then holds its first [`Open::pos`] positions, at most
    /// all but the last.
    pub fn open(&mut self, e: &mut Engine, units: &[Unit], ids: &[u32]) -> Result<Open, String> {
        if units.is_empty() || units.len() > e.max_pos() || ids.len() != units.len() {
            return Err(format!("a prompt of {} tokens; 1 to {} are possible", units.len(), e.max_pos()));
        }
        let now = self.now();
        if let Some(d) = &mut self.disk {
            let t0 = Instant::now();
            let n = d.bring(&mut self.store, units, now);
            if n > 0 {
                crate::log(|| format!("from the disk: up to position {n} in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3));
            }
        }
        let plan = self.store.plan(units);
        let seat = self.store.open_seat(&plan, now).map_err(text)?.seat;
        let r = self.place(e, seat, units, ids, &plan);
        if r.is_err() {
            self.held[seat].clear();
            self.store.cancel(seat, now).and_then(|_| self.store.release_seat(seat)).map_err(text)?;
        }
        r
    }

    fn place(&mut self, e: &mut Engine, seat: usize, units: &[Unit], ids: &[u32], plan: &Resume) -> Result<Open, String> {
        let same = lcp(&self.held[seat], units);
        // the last token has to run in any case, for its logits
        let most = same.min(units.len() - 1).min(plan.match_len);
        let stay = [most, most.saturating_sub(1)].into_iter().find(|&p| p > 0 && e.holds(seat, p));
        let (to, fork) = self.way(plan, units);
        let open = |pos: usize, how: How| Open { seat, pos, how, matched: plan.match_len, fork: if fork >= pos + FORK { fork } else { 0 } };
        let o = match (stay, &to.page) {
            (Some(p), _) if p >= to.pos => {
                e.truncate(seat, p)?;
                let now = self.now();
                self.store.advance(seat, plan, p, now).map_err(text)?;
                open(p, How::Seat)
            }
            (_, Some(state)) if to.pos > 0 => {
                let state = state.as_any().downcast_ref::<State>().ok_or("a state of another kind")?;
                let mut pages: Vec<Page> = Vec::new();
                for r in self.store.kv_for(plan, to.pos) {
                    let p = r.page.as_any().downcast_ref::<Page>().ok_or("a page of another kind")?;
                    match pages.last_mut() {
                        Some(l) if Arc::ptr_eq(&l.all, &p.all) && l.at.end == p.at.start => l.at.end = p.at.end,
                        _ => pages.push(p.clone()),
                    }
                }
                let whole = pages.iter().try_fold(0, |at, p| (p.at.start == at).then_some(p.at.end));
                if whole != Some(to.pos) {
                    return Err(format!("the stored rows up to position {} are not whole", to.pos));
                }
                e.put_back(seat, ids, same, &pages.iter().flat_map(|p| p.views()).collect::<Vec<_>>(), state)?;
                open(to.pos, How::State)
            }
            _ => {
                e.truncate(seat, 0)?;
                open(0, How::New)
            }
        };
        self.held[seat] = units[..o.pos].to_vec();
        Ok(o)
    }

    /// What a prompt goes on from, and where it leaves a state because stored conversations part there (0: nowhere).
    fn way(&self, plan: &Resume, units: &[Unit]) -> (Restore, usize) {
        let (to, part) = (plan.restore.clone(), plan.match_len & !1);
        if part >= units.len() || inside(units, part) || self.store.ways(plan) < 2 {
            return (to, 0);
        }
        if to.kind != RestoreKind::M {
            return (to, part);
        }
        // The read stops there, and the state of a read on its way serves only one that is some thousand tokens long: what suits a prompt that ends there? That may be
        // further back. It costs this prompt more, once; the later ones save what lies between that state and the fork.
        let there = self.store.plan(&units[..part]).restore;
        if to.pos.saturating_sub(there.pos) <= 4 * part.saturating_sub(to.pos) {
            (there, part)
        } else {
            (to, 0)
        }
    }

    /// Read the rest of the prompt; returns the logits after its last token. After an error the request is over, and what was read of
    /// the prompt is kept as far as a later one can use it. The rows of its pictures are shown before ([`Engine::show`]).
    pub fn read(&mut self, e: &mut Engine, o: &Open, units: &[Unit], ids: &[u32]) -> Result<Vec<f32>, String> {
        self.read_on(e, &mut o.clone(), units, ids, units.len())
    }

    /// Read the prompt on up to position `to`, where the seat stands then ([`Open::pos`]); returns the logits after the last token read.
    /// Errors as for [`Sessions::read`].
    pub fn read_on(&mut self, e: &mut Engine, o: &mut Open, units: &[Unit], ids: &[u32], to: usize) -> Result<Vec<f32>, String> {
        let mut l = self.begin(e, o, units, ids, to)?;
        while l.is_none() {
            l = self.step(e, Duration::from_millis(5))?;
        }
        o.pos = to;
        Ok(l.unwrap_or_default())
    }

    /// Begin what [`Sessions::read_on`] does. None: it is a read in bulk, and [`Sessions::step`] goes on with it. Meanwhile there may be
    /// windows in other seats, and prompts opened and closed there. (Move [`Open::pos`] when it is over.)
    pub fn begin(&mut self, e: &mut Engine, o: &Open, units: &[Unit], ids: &[u32], to: usize) -> Result<Option<Vec<f32>>, String> {
        let read = units.get(..to).filter(|u| u.len() > o.pos).ok_or_else(|| format!("nothing to read from position {} to {to}", o.pos))?;
        let new = ids.get(o.pos..to).unwrap_or_default();
        let state = if to == units.len() { near_end(units) } else { 0 };
        let mut going = Going { seat: o.seat, from: o.pos, units: read.to_vec(), state, then: None };
        // up to the fork first, if that is a read in bulk too
        let first = match o.fork.checked_sub(o.pos) {
            Some(n) if n > 0 && o.fork < to && to - o.pos == new.len() && e.in_bulk(o.seat, &new[..n]) => &new[..n],
            _ => new,
        };
        if first.len() < new.len() {
            let all = std::mem::replace(&mut going.units, units[..o.fork].to_vec());
            (going.state, going.then) = (o.fork, Some((new[first.len()..].to_vec(), all, state)));
        }
        self.start(e, going, first)
    }

    /// Begin a read of `ids`; the logits after the last one, if it was a short one.
    fn start(&mut self, e: &mut Engine, going: Going, ids: &[u32]) -> Result<Option<Vec<f32>>, String> {
        let (r, left) = if ids.len() != going.units.len() - going.from {
            (Err("fewer tokens than positions".to_string()), None)
        } else if e.in_bulk(going.seat, ids) {
            match e.begin_read(going.seat, ids) {
                Ok(()) => {
                    self.going = Some(going);
                    return Ok(None);
                }
                Err(err) => (Err(err), e.take_left()),
            }
        } else {
            // (what a read has left that is under way in another seat is not of this conversation)
            (e.feed(going.seat, ids, ds_cuda::dspark::SEED_MAX), None)
        };
        self.was_read(e, going, r, left).map(Some)
    }

    /// Go on with the read that is under way; returns the logits after its last token when it is over. `wait`: see [`Engine::step_read`].
    pub fn step(&mut self, e: &mut Engine, wait: Duration) -> Result<Option<Vec<f32>>, String> {
        let r = match e.step_read(wait) {
            Ok(None) => return Ok(None),
            Ok(Some(l)) => Ok(l),
            Err(err) => Err(err),
        };
        let mut g = self.going.take().ok_or("no read is under way")?;
        let left = e.take_left();
        let (seat, from, then) = (g.seat, g.units.len(), g.then.take());
        let l = self.was_read(e, g, r, left)?;
        match then {
            Some((ids, units, state)) => self.start(e, Going { seat, from, units, state, then: None }, &ids),
            None => Ok(Some(l)),
        }
    }

    /// Interrupt the read that is under way, if this is a good moment: see [`Engine::pause_read`]. The prompt keeps its seat; [`Sessions::begin`]
    /// goes on with it from the position that is returned.
    pub fn pause(&mut self, e: &mut Engine) -> Result<Option<usize>, String> {
        let Some(at) = e.pause_read()? else { return Ok(None) };
        let mut g = self.going.take().ok_or("no read is under way")?;
        g.units.truncate(at);
        g.state = 0;
        let left = e.take_left();
        self.was_read(e, g, Ok(Vec::new()), left).map(|_| Some(at))
    }

    /// Give up the read that is under way; the request is over, as after an error.
    pub fn stop(&mut self, e: &mut Engine) -> Result<(), String> {
        let Some(g) = self.going.take() else { return Ok(()) };
        e.stop_read()?;
        let left = e.take_left();
        match self.was_read(e, g, Err(CANCELLED.into()), left) {
            Err(err) if err != CANCELLED => Err(err),
            _ => Ok(()),
        }
    }

    /// A part of a prompt is read, or not: keep what there is of it. `left`: by a read in bulk.
    fn was_read(&mut self, e: &mut Engine, g: Going, r: Result<Vec<f32>, String>, left: Option<Left>) -> Result<Vec<f32>, String> {
        let (seat, units) = (g.seat, &g.units[..]);
        let n = if r.is_ok() { units.len() } else { e.pos(seat) };
        self.held[seat] = units[..n].to_vec();
        match r {
            // the end of a prompt is where the next one of the conversation goes on; between two parts the states of the bulk read are enough, but for a fork
            Ok(logits) => match self.keep(e, seat, units, g.state, left) {
                Ok(()) => Ok(logits),
                // the worker is gone, and the rows it held with it
                Err(err) => self.over(seat).and(Err(err)),
            },
            Err(err) => {
                let kept = match left {
                    Some(l) if l.rows.start == g.from => self.commit(&e.host().cfg.ratios, seat, &units[..l.rows.end], l.sources, l.points, None),
                    _ => self.keep(e, seat, &units[..n], if inside(units, n & !1) { 0 } else { n & !1 }, None),
                };
                self.over(seat)?;
                kept.map_err(|k| format!("{err}; {k}"))?;
                Err(err)
            }
        }
    }

    /// The request in a seat is over. `units`: what the seat holds, the prompt and the reply but for its last token.
    pub fn close(&mut self, e: &mut Engine, seat: usize, units: &[Unit]) -> Result<(), String> {
        if e.pos(seat) != units.len() {
            return Err(format!("the seat holds {} positions, not {}", e.pos(seat), units.len()));
        }
        self.held[seat] = units.to_vec();
        let kept = self.keep(e, seat, units, units.len() & !1, None);
        self.over(seat)?;
        kept
    }

    /// The request in a seat is over, and nobody knows what the seat holds.
    pub fn give_up(&mut self, e: &mut Engine, seat: usize) -> Result<(), String> {
        let now = self.now();
        self.held[seat].clear();
        // the request may be over already
        let _ = self.store.cancel(seat, now);
        self.store.release_seat(seat).map_err(text)?;
        e.truncate(seat, 0)
    }

    fn over(&mut self, seat: usize) -> Result<(), String> {
        let now = self.now();
        self.store.end_request(seat, now).map(|_| ()).map_err(text)
    }

    /// Store what a seat holds behind its stored rows, `units` in all, and its state at `pos`. `left`: of the bulk read before.
    fn keep(&mut self, e: &mut Engine, seat: usize, units: &[Unit], pos: usize, left: Option<Left>) -> Result<(), String> {
        let from = self.store.seat_pos(seat).map_err(text)?;
        if units.len() <= from {
            return Ok(());
        }
        let pos = if pos > from { pos } else { 0 };
        let t0 = Instant::now();
        let (sources, state) = e.save(seat, from..units.len(), pos, left.as_ref())?;
        self.save_s += t0.elapsed().as_secs_f64();
        let points = left.map_or(Vec::new(), |l| l.points);
        self.commit(&e.host().cfg.ratios, seat, units, sources, points, (pos > 0).then_some(state))
    }

    /// The units behind the stored rows of a seat (`units`: the conversation up to their end), with their compressed rows, the states of
    /// a bulk read, and a whole state. `ratios`: of the model, positions per compressed row by layer.
    fn commit(&mut self, ratios: &[usize], seat: usize, units: &[Unit], sources: Vec<SourceBytes>, points: Vec<State>, whole: Option<State>) -> Result<(), String> {
        let from = self.store.seat_pos(seat).map_err(text)?;
        // a read can begin behind the stored rows (at a fork) and stop before it has passed them
        if units.len() <= from {
            return Ok(());
        }
        let at = from..units.len();
        let all = sources.into_iter().map(|s| (ratios[s.layer], s)).collect();
        let page = Arc::new(Page { all: Arc::new(all), at: at.clone() });
        let new = |kind: PointKind| move |s: State| NewPoint { pos: s.pos, kind, page: Arc::new(s) };
        let part = points.into_iter().filter(|p| p.pos > at.start && p.pos <= at.end && !inside(units, p.pos)).map(new(PointKind::M));
        let points: Vec<NewPoint> = part.chain(whole.into_iter().map(new(PointKind::F))).collect();
        let now = self.now();
        let copy = |p: &NewPoint| NewPoint { pos: p.pos, kind: p.kind, page: p.page.clone() };
        let disk = self.disk.is_some().then(|| (page.clone(), points.iter().map(copy).collect()));
        self.store.commit_rows(seat, RowsCommit { units: &units[from..], page, points }, now).map_err(text)?;
        if let (Some(d), Some((page, points))) = (&mut self.disk, disk) {
            d.add(units, from, page, points);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_cuda::pack::Fmt;

    #[test]
    fn a_state_is_not_taken_in_a_picture() {
        // so many tokens, a picture of so many rows, and tokens again
        let prompt = |a: usize, pic: u32, b: usize| -> Vec<Unit> {
            let key = ds_state::Key128(7, 7);
            let t = |n: usize| (0..n).map(|i| Unit::Tok(i as u32));
            t(a).chain((0..pic).map(|idx| Unit::Pic { key, idx })).chain(t(b)).collect()
        };
        for n in 1..60 {
            let p = near_end(&prompt(n, 0, 0));
            assert_eq!(p, n.saturating_sub(BEFORE_END) & !7, "{n} tokens");
        }
        let (mut nowhere, mut moved) = (0, 0);
        for (a, pic, b) in (0..12).flat_map(|a| [1, 3, 14, 15, 184].into_iter().flat_map(move |p| (0..24).map(move |b| (a, p, b)))) {
            let u = prompt(a, pic, b);
            let (n, p) = (u.len(), near_end(&u));
            let fits = |p: usize| p > 0 && p < n && p + 16 >= n && p % 2 == 0 && !(a + 1..a + pic as usize).contains(&p);
            assert!(if p == 0 { n < 16 || !(1..n).any(fits) } else { fits(p) }, "{a} + {pic} + {b}: {p}");
            nowhere += (p == 0) as usize;
            moved += (p != 0 && p != n.saturating_sub(BEFORE_END) & !7) as usize;
        }
        assert!(nowhere > 50 && moved > 50, "{nowhere} {moved}");
    }

    fn page(at: Range<usize>) -> Page {
        let source = |layer: usize, r: usize| {
            let (a, z) = (at.start / r, at.end / r);
            let fill = |w: usize| (a..z).flat_map(|i| vec![i as u8; w]).collect();
            (r, SourceBytes { layer, first: a, rows: fill(Fmt::Fp4.row_bytes()), keys: fill(Fmt::Fp4p.row_bytes()) })
        };
        Page { all: Arc::new(vec![source(2, 2), source(20, 1)]), at: at.clone() }
    }

    #[test]
    fn slices_of_a_page_have_every_row_once() {
        let p = page(3..200);
        for cuts in [vec![0, 197], vec![0, 1, 2, 3, 197], vec![0, 64, 65, 129, 197]] {
            let parts: Vec<_> = cuts.windows(2).map(|w| p.slice(w[0], w[1])).collect();
            for (k, (r, s)) in p.all.iter().enumerate() {
                let mut at = 3 / r;
                for q in &parts {
                    let v = q.as_any().downcast_ref::<Page>().unwrap().views().nth(k).unwrap();
                    assert_eq!((v.layer, v.first, v.keys.len()), (s.layer, at, v.len() * 80));
                    assert!(v.rows.chunks(288).enumerate().all(|(i, x)| x[0] == (at + i) as u8));
                    at += v.len();
                }
                assert_eq!(at, 200 / r);
            }
            assert_eq!(parts.iter().map(|q| q.bytes()).sum::<usize>(), p.bytes());
        }
    }

    #[test]
    fn pages_and_states_come_back_from_their_bytes() {
        for at in [0..256, 5..8, 7..8, 6..7] {
            let whole = page(1..300);
            let p = whole.slice(at.start, at.end);
            let mut b = Vec::new();
            p.encode(&mut b);
            let q = Codec.decode_page(at.len(), &b).unwrap();
            let (p, q) = (p.as_any().downcast_ref::<Page>().unwrap(), q.as_any().downcast_ref::<Page>().unwrap());
            assert!(p.at == q.at && p.views().eq(q.views()));
            assert!(Codec.decode_page(at.len() + 2, &b).is_none() && Codec.decode_page(at.len(), &b[..b.len() - 1]).is_none());
        }
        let s = State { pos: 2048, here: vec![1; 9], worker: vec![2; 5], drafter: vec![3; 2] };
        let mut b = Vec::new();
        Blob::encode(&s, &mut b);
        assert_eq!(Codec.decode_blob(&b).unwrap().as_any().downcast_ref::<State>(), Some(&s));
        b.push(0);
        assert!(Codec.decode_blob(&b).is_none() && Codec.decode_blob(&[1, 2]).is_none());
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("dsrs-sessions-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Sessions without an engine: what [`Sessions::commit`] needs.
    fn sessions(keep: Option<Keep>) -> Sessions {
        let cfg = StoreConfig { seats: 2, dir: None, ..Default::default() };
        Sessions { store: Store::with_codec(cfg, Arc::new(Codec)), disk: keep, held: vec![Vec::new(); 2], going: None, t0: Instant::now(), save_s: 0.0 }
    }

    /// [`Sessions::commit`] of the rows `from..` of a conversation, with whole states.
    fn commit(s: &mut Sessions, units: &[Unit], from: usize, states: &[State]) {
        let p = s.store.plan(units);
        let seat = s.store.open_seat(&p, 0.0).unwrap().seat;
        s.store.advance(seat, &p, from, 0.0).unwrap();
        let mut ratios = vec![0; 21];
        [(2, 2), (8, 2), (14, 2), (20, 1)].into_iter().for_each(|(l, r)| ratios[l] = r);
        let sources = page(from..units.len()).all.iter().map(|s| s.1.clone()).collect();
        let (whole, rest) = states.split_last().unwrap();
        // (all but the last are of a read on its way, as far as the commit can tell)
        s.commit(&ratios, seat, units, sources, rest.to_vec(), Some(whole.clone())).unwrap();
        s.store.check_invariants().unwrap();
        s.store.end_request(seat, 0.0).unwrap();
        s.store.release_seat(seat).unwrap();
    }

    /// The bytes of the rows of every source up to the restore point, and those of the state there.
    fn restored(store: &mut Store, units: &[Unit]) -> (usize, Vec<Vec<u8>>, State) {
        let p = store.plan(units);
        let seat = store.open_seat(&p, 0.0).unwrap().seat;
        let runs = store.kv_for(&p, p.restore.pos);
        let pages: Vec<&Page> = runs.iter().map(|r| r.page.as_any().downcast_ref::<Page>().unwrap()).collect();
        let of = |k: usize| pages.iter().map(move |q| q.views().nth(k).unwrap());
        let sources = (0..pages[0].all.len()).map(|k| of(k).flat_map(|s| [s.rows, s.keys].concat()).collect()).collect();
        let state = p.restore.page.as_ref().unwrap().as_any().downcast_ref::<State>().unwrap().clone();
        store.cancel(seat, 0.0).unwrap();
        (p.restore.pos, sources, state)
    }

    #[test]
    fn a_conversation_comes_back_from_the_disk_as_the_store_had_it() {
        let d = folder("round");
        let open = || Keep::open(&d, Key128(1, 1), 1 << 30, Arc::new(Codec)).unwrap().0;
        let units = units_from_tokens(&(0..1500).collect::<Vec<_>>());
        let state = |pos: usize| State { pos, here: vec![pos as u8; 3000], worker: vec![2; 500], drafter: vec![3; 70] };
        let mut s = sessions(Some(open()));
        // a turn with its reply, and a second one that leaves the last tokens of the reply out
        commit(&mut s, &units[..1000], 0, &[state(512), state(992)]);
        commit(&mut s, &units[..1101], 992, &[state(1100)]);
        commit(&mut s, &units, 1100, &[state(1492)]);
        let want = restored(&mut s.store, &units);
        drop(s);
        let mut again = sessions(None);
        let mut keep = open();
        assert_eq!(keep.bring(&mut again.store, &units, 0.0), 1500);
        again.store.check_invariants().unwrap();
        assert_eq!(restored(&mut again.store, &units), want);
        assert_eq!(want.0, 1492);
        drop(keep);
        assert_eq!(Keep::forget(&d), Ok(3));
        std::fs::remove_dir(&d).unwrap();
    }

    /// The seat stands at its stored rows, and a read that began before them is given up before it has got there.
    #[test]
    fn a_read_that_stops_before_the_stored_rows_adds_nothing() {
        let mut s = sessions(None);
        let units = units_from_tokens(&(0..1000).collect::<Vec<_>>());
        commit(&mut s, &units, 0, &[State { pos: 992, here: vec![1; 10], worker: Vec::new(), drafter: Vec::new() }]);
        let p = s.store.plan(&units);
        let seat = s.store.open_seat(&p, 0.0).unwrap().seat;
        let had = s.store.ram_bytes();
        s.commit(&[], seat, &units[..500], Vec::new(), Vec::new(), None).unwrap();
        assert_eq!((s.store.seat_pos(seat), s.store.ram_bytes()), (Ok(992), had));
    }

    /// Made-up conversations of the real size: 3 sources with a row for 2 tokens and one with a row for each, 3 MB for a state. How long
    /// the start takes with them, and bringing one back. `cargo test --release -p ds-engine --lib loading_scales -- --ignored --nocapture`
    #[test]
    #[ignore = "writes 3 GB to the temporary folder"]
    fn loading_scales() {
        let d = folder("scale");
        let real = |at: Range<usize>| {
            let source = |layer: usize, r: usize| {
                let (a, n) = (at.start / r, at.end / r - at.start / r);
                let fill = |w: usize| (0..n * w).map(|i| (i * 31 + layer) as u8).collect();
                (r, SourceBytes { layer, first: a, rows: fill(Fmt::Fp4.row_bytes()), keys: fill(Fmt::Fp4p.row_bytes()) })
            };
            Page { all: Arc::new(vec![source(2, 2), source(8, 2), source(14, 2), source(20, 1)]), at: at.clone() }
        };
        let state = |pos: usize| State { pos, here: vec![1; 2_000_000], worker: vec![2; 900_000], drafter: vec![3; 100_000] };
        const N: usize = 300_000;
        let talk = |k: u32| units_from_tokens(&(0..N as u32).map(|i| k * 1_000_000 + i).collect::<Vec<_>>());
        let mut keep = Keep::open(&d, Key128(1, 1), 1 << 40, Arc::new(Codec)).unwrap().0;
        for k in 0..8u32 {
            // one conversation of one read with its states on the way, and then in twenty turns
            let (units, mut from) = (talk(k), 0);
            for end in std::iter::once(N - 20_000).chain((1..=20).map(|t| N - 20_000 + 1000 * t)) {
                let states: Vec<State> = if from == 0 { (1..=8).map(|j| state(j * 32_768)).collect() } else { vec![state(end - 8)] };
                let p = Arc::new(real(from..end));
                let t0 = Instant::now();
                keep.add(&units[..end], from, p, states.into_iter().map(|s| NewPoint { pos: s.pos, kind: PointKind::F, page: Arc::new(s) as _ }).collect());
                if k == 0 && (from == 0 || end == N) {
                    println!("add at {end}: {:.2} ms on the caller's thread", t0.elapsed().as_secs_f64() * 1e3);
                }
                from = end;
                keep.sync();
            }
        }
        drop(keep);
        for round in 0..2 {
            let t0 = Instant::now();
            let (mut keep, r) = Keep::open(&d, Key128(1, 1), 1 << 40, Arc::new(Codec)).unwrap();
            println!("start {round}: {} files, {:.2} GB, {:.3} s", r.files, r.bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
            let mut store = Store::with_codec(StoreConfig { seats: 2, max_bytes: 8 << 30, ..Default::default() }, Arc::new(Codec));
            let units = talk(3);
            let t1 = Instant::now();
            assert_eq!(keep.bring(&mut store, &units, 0.0), N);
            println!("one conversation of {N} tokens brought back in {:.3} s; {:.2} GB in the store", t1.elapsed().as_secs_f64(), store.ram_bytes() as f64 / 1e9);
        }
        assert_eq!(Keep::forget(&d), Ok(8 * 21));
        std::fs::remove_dir(&d).unwrap();
    }

    #[test]
    fn the_identity_is_of_the_model_and_the_layout_and_not_of_the_settings() {
        let id = |files: &[&str], change: &dyn Fn(&mut EngineOpts)| {
            let mut o = EngineOpts::default();
            change(&mut o);
            settings(b"model", &files.iter().map(|s| s.to_string()).collect::<Vec<_>>(), &o)
        };
        let plain = id(&["a 1 2"], &|_| {});
        assert_eq!(plain, id(&["a 1 2"], &|o| (o.expert_bytes, o.max_pos, o.seats) = (1, 2, 3)));
        assert_eq!(plain, id(&["a 1 2"], &|o| (o.sub.rho, o.sub.skip, o.sub.read, o.sub.bytes, o.sub.once, o.read_block, o.read_from) = (0.5, 0.01, 0.1, true, true, 100, 7)));
        let changes: [&dyn Fn(&mut EngineOpts); 2] = [&|o| o.draft = true, &|o| o.devices = vec![0, 1]];
        let mut all: Vec<Key128> = changes.iter().map(|c| id(&["a 1 2"], *c)).collect();
        all.extend([plain, id(&["a 1 3"], &|_| {})]);
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 4);
    }
}
