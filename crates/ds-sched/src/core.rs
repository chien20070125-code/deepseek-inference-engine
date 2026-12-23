//! The scheduler without its thread: the queue, the seats and one backend call per step.

use crate::backend::{Backend, BackendError, Fed, Lane, Limits, Load, Row};
use crate::Config;
use ds_core::engine::{Control, DoneReason, Event, Job, JobHandle, JobStats, PromptUnit, SubmitError, TokenOut};
use ds_sample::Sampler;
use ds_state::sha256::Sha256;
use ds_state::{picture_key, Key128, NewPoint, Point, RowsCommit, Store, Unit};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Part of every picture's identity in the store; raise it when the encoder or the resizing changes.
const ENCODER: u32 = 1;

/// Seed of the draw for token `k` (0 = first) of a reply.
pub fn token_seed(seed: u64, k: usize) -> u64 {
    let mut z = seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Default)]
pub(crate) struct Counts {
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
}

/// A job from submit to its last event.
pub(crate) struct Live {
    job: Job,
    /// Prompt, then the reply: what the store sees.
    units: Vec<Unit>,
    pic_keys: Vec<Key128>,
    pictures: Vec<Arc<ds_core::engine::Picture>>,
    reply: Vec<u32>,
    sampler: Sampler,
    events: Sender<Event>,
    control: Receiver<Control>,
    forced: VecDeque<u32>,
    /// Positions in the seat. While the job runs, `fed < units.len()`.
    fed: usize,
    /// Positions of this conversation the store has for the seat.
    committed: usize,
    /// Restore points not yet in the store.
    points: Vec<(usize, Point)>,
    stats: JobStats,
    admitted: Instant,
    first_token: Option<Instant>,
    /// The last event is sent.
    closed: bool,
}

/// A job dropped on any other path (a panic, a dropped scheduler) still gets its last event.
impl Drop for Live {
    fn drop(&mut self) {
        if !self.closed {
            self.failed("the scheduler stopped".into());
        }
    }
}

/// Check a job and make its channels. `context` = the backend's.
pub(crate) fn prepare(job: Job, context: usize, id: u64) -> Result<(Live, JobHandle), SubmitError> {
    let n = job.prompt.len();
    if n == 0 {
        return Err(SubmitError::Bad("empty prompt".into()));
    }
    if n >= context {
        return Err(SubmitError::TooLong { got: n.min(u32::MAX as usize) as u32, max: context.saturating_sub(1) as u32 });
    }
    let sampler = Sampler::new(job.sampling.clone()).map_err(|e| SubmitError::Bad(e.to_string()))?;
    let pictures: Vec<_> = job.pictures.iter().map(|p| Arc::new(p.clone())).collect();
    let pic_keys: Vec<Key128> = pictures.iter().map(|p| picture_key(&p.rgb, p.w, p.h, ENCODER)).collect();
    let mut units = Vec::with_capacity(n);
    for u in &job.prompt {
        units.push(match *u {
            PromptUnit::Tok(t) => Unit::Tok(t),
            PromptUnit::Pic { pic, idx, tok } => {
                let p = pictures.get(pic as usize).ok_or_else(|| SubmitError::Bad(format!("picture {pic} is not there")))?;
                if idx >= p.span {
                    return Err(SubmitError::Bad(format!("picture {pic}: position {idx} of {}", p.span)));
                }
                // the token the model sees there is part of the position's identity
                let mut h = Sha256::new();
                h.update(&pic_keys[pic as usize].to_bytes());
                h.update(&p.span.to_le_bytes());
                h.update(&tok.to_le_bytes());
                Unit::Pic { key: Key128::from_bytes(&h.finish()[..16]), idx }
            }
        });
    }
    let (etx, erx) = channel();
    let (ctx, crx) = channel();
    let live = Live {
        stats: JobStats { prompt: n as u32, ..Default::default() },
        job,
        units,
        pic_keys,
        pictures,
        reply: Vec::new(),
        sampler,
        events: etx,
        control: crx,
        forced: VecDeque::new(),
        fed: 0,
        committed: 0,
        points: Vec::new(),
        admitted: Instant::now(),
        first_token: None,
        closed: false,
    };
    Ok((live, JobHandle { id, events: erx, control: ctx }))
}

impl Live {
    fn n(&self) -> usize {
        self.job.prompt.len()
    }

    fn send(&self, e: Event) {
        let _ = self.events.send(e);
    }

    fn failed(&mut self, why: String) {
        self.closed = true;
        self.send(Event::Failed(why));
    }

    fn row(&self, p: usize) -> Row {
        match self.job.prompt.get(p) {
            Some(&PromptUnit::Tok(t)) => Row::Tok(t),
            Some(&PromptUnit::Pic { pic, idx, tok }) => Row::Pic { picture: self.pictures[pic as usize].clone(), key: self.pic_keys[pic as usize], idx, tok },
            None => Row::Tok(self.reply[p - self.n()]),
        }
    }

    /// No restore point inside a picture.
    fn mid_picture(&self, p: usize) -> bool {
        matches!(self.units.get(p), Some(Unit::Pic { idx, .. }) if *idx > 0)
    }

    fn done(&mut self, reason: DoneReason) {
        let mut stats = self.stats;
        stats.written = self.reply.len() as u32;
        match self.first_token {
            Some(t) => {
                stats.read_s = (t - self.admitted).as_secs_f64();
                stats.write_s = t.elapsed().as_secs_f64();
            }
            None => stats.read_s = self.admitted.elapsed().as_secs_f64(),
        }
        self.closed = true;
        self.send(Event::Done { reason, stats });
    }

    /// Choose the next token from the logits after the last position, and send it.
    fn write(&mut self, logits: &[f32]) -> Result<u32, String> {
        let k = self.reply.len();
        let id = match self.forced.pop_front() {
            Some(id) => id,
            None => {
                self.sampler.reseed(token_seed(self.job.sampling.seed, k));
                self.sampler.sample(logits, &self.reply).map_err(|e| e.to_string())?.id
            }
        };
        let (logprob, top) = logprobs(logits, id, self.job.top_logprobs as usize)?;
        self.units.push(Unit::Tok(id));
        self.reply.push(id);
        self.first_token.get_or_insert_with(Instant::now);
        self.send(Event::Token(TokenOut { id, logprob, top }));
        Ok(id)
    }

    /// Why the reply ends after its last token, if it does.
    fn ended(&self, id: u32, context: usize) -> Option<DoneReason> {
        if self.job.stop_ids.contains(&id) {
            Some(DoneReason::Stop)
        } else if self.reply.len() >= self.job.max_tokens as usize {
            Some(DoneReason::MaxTokens)
        } else if self.units.len() >= context {
            Some(DoneReason::ContextFull)
        } else {
            None
        }
    }
}

/// `ln p(id)` and the `n` best tokens of the plain softmax.
fn logprobs(logits: &[f32], id: u32, n: usize) -> Result<(f32, Vec<(u32, f32)>), String> {
    let clean = |x: f32| if x.is_nan() { f64::NEG_INFINITY } else { (x as f64).min(f32::MAX as f64) };
    let own = *logits.get(id as usize).ok_or_else(|| format!("token {id} is outside the vocabulary of {}", logits.len()))?;
    let max = logits.iter().map(|&x| clean(x)).fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return Err("the logits hold no number".into());
    }
    let ln_z = logits.iter().map(|&x| (clean(x) - max).exp()).sum::<f64>().ln();
    let lp = |x: f32| (clean(x) - max - ln_z) as f32;
    let mut top = Vec::new();
    if n > 0 {
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let by = |a: &u32, b: &u32| clean(logits[*b as usize]).total_cmp(&clean(logits[*a as usize])).then(a.cmp(b));
        if n < order.len() {
            order.select_nth_unstable_by(n - 1, by);
            order.truncate(n);
        }
        order.sort_unstable_by(by);
        top = order.into_iter().map(|i| (i, lp(logits[i as usize]))).collect();
    }
    Ok((lp(own), top))
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn soft(what: impl std::fmt::Display) -> BackendError {
    BackendError { what: what.to_string(), dead: false }
}

/// The scheduler, run by its caller: [`Core::submit`], then [`Core::step`] while [`Core::busy`].
pub struct Core<B: Backend> {
    backend: B,
    store: Store,
    cfg: Config,
    limits: Limits,
    queue: VecDeque<Live>,
    /// By seat.
    run: Vec<Option<Live>>,
    /// Rows the backend's seat really holds of the conversation the store has bound to it.
    held: Vec<usize>,
    counts: Arc<Counts>,
    /// Writing windows since the last read slice, while both kinds are there.
    since_read: u32,
    last_write: usize,
    last_read: usize,
    next_id: u64,
    down: Option<String>,
}

impl<B: Backend> Core<B> {
    pub fn new(backend: B, store: Store, cfg: Config) -> Result<Core<B>, String> {
        Core::with_counts(backend, store, cfg, Arc::default())
    }

    pub(crate) fn with_counts(backend: B, store: Store, cfg: Config, counts: Arc<Counts>) -> Result<Core<B>, String> {
        let limits = backend.limits();
        if limits.seats == 0 || limits.lanes == 0 || limits.window == 0 || limits.slice == 0 || limits.context < 2 {
            return Err(format!("unusable backend limits {limits:?}"));
        }
        if store.cfg.seats != limits.seats {
            return Err(format!("the store has {} seats, the backend {}", store.cfg.seats, limits.seats));
        }
        Ok(Core {
            backend,
            store,
            cfg,
            limits,
            queue: VecDeque::new(),
            run: (0..limits.seats).map(|_| None).collect(),
            held: vec![0; limits.seats],
            counts,
            since_read: 0,
            last_write: 0,
            last_read: 0,
            next_id: 0,
            down: None,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }
    pub fn store(&self) -> &Store {
        &self.store
    }
    pub fn running(&self) -> usize {
        self.counts.running.load(SeqCst)
    }
    pub fn waiting(&self) -> usize {
        self.counts.waiting.load(SeqCst)
    }
    /// Why the backend is dead, if it is.
    pub fn down(&self) -> Option<&str> {
        self.down.as_deref()
    }
    /// Some job has not had its last event.
    pub fn busy(&self) -> bool {
        !self.queue.is_empty() || self.run.iter().any(Option::is_some)
    }

    pub fn submit(&mut self, job: Job) -> Result<JobHandle, SubmitError> {
        if let Some(why) = &self.down {
            return Err(SubmitError::Down(why.clone()));
        }
        let (live, handle) = prepare(job, self.limits.context, self.next_id + 1)?;
        let free = self.limits.seats - self.running();
        if self.waiting() >= self.cfg.queue + free {
            return Err(SubmitError::Busy { waiting: self.waiting() as u32 });
        }
        self.next_id += 1;
        self.counts.waiting.fetch_add(1, SeqCst);
        self.queue.push_back(live);
        Ok(handle)
    }

    /// A job that was checked and counted by the caller.
    pub(crate) fn push(&mut self, live: Live) {
        self.queue.push_back(live);
    }

    /// Fail every job; the store keeps what it has.
    pub fn shutdown(&mut self, why: &str) {
        for seat in 0..self.run.len() {
            if let Some(live) = self.run[seat].take() {
                self.fail(seat, live, soft(why));
            }
        }
        while let Some(mut live) = self.queue.pop_front() {
            self.counts.waiting.fetch_sub(1, SeqCst);
            live.failed(why.to_string());
        }
    }

    /// Mark the backend dead and fail every job.
    pub(crate) fn kill(&mut self, why: String) {
        let why = self.down.get_or_insert(why).clone();
        self.shutdown(&why);
        // a panic can leave a job counted that is in no seat any more
        self.counts.running.store(0, SeqCst);
    }

    /// Read the controls, seat waiting jobs and make one window or read slice. Returns `false` when there is
    /// nothing to do.
    pub fn step(&mut self) -> bool {
        self.controls();
        self.admit();
        if let Some(why) = self.down.clone() {
            self.shutdown(&why);
            return false;
        }
        let (mut writers, mut readers) = (Vec::new(), Vec::new());
        for (seat, live) in self.run.iter().enumerate() {
            if let Some(l) = live {
                if l.units.len() - l.fed > 1 {
                    readers.push(seat);
                } else {
                    writers.push(seat);
                }
            }
        }
        if writers.is_empty() && readers.is_empty() {
            return !self.queue.is_empty();
        }
        if !writers.is_empty() && (readers.is_empty() || self.since_read < self.cfg.answers_per_read.max(1)) {
            self.since_read = if readers.is_empty() { 0 } else { self.since_read + 1 };
            self.write_window(writers);
        } else {
            self.since_read = 0;
            let seat = readers.iter().copied().find(|&s| s > self.last_read).unwrap_or(readers[0]);
            self.last_read = seat;
            self.read_slice(seat);
        }
        if let Some(why) = self.down.clone() {
            self.shutdown(&why);
        }
        true
    }

    fn controls(&mut self) {
        let mut i = 0;
        while i < self.queue.len() {
            let live = &mut self.queue[i];
            let end = loop {
                match live.control.try_recv() {
                    // nothing is written yet, so the forced ids are the start of the reply
                    Ok(Control::Force { after, ids }) => {
                        live.forced = ids.into();
                        live.send(Event::Rewound { after });
                    }
                    Ok(Control::End { .. }) => break Some(DoneReason::Stop),
                    Ok(Control::Cancel) | Err(TryRecvError::Disconnected) => break Some(DoneReason::Cancelled),
                    Err(TryRecvError::Empty) => break None,
                }
            };
            match end {
                Some(reason) => {
                    let mut live = self.queue.remove(i).expect("index in range");
                    self.counts.waiting.fetch_sub(1, SeqCst);
                    live.done(reason);
                }
                None => i += 1,
            }
        }
        for seat in 0..self.run.len() {
            let Some(mut live) = self.run[seat].take() else { continue };
            let end = loop {
                match live.control.try_recv() {
                    Ok(Control::Force { after, ids }) => match self.take_back(seat, &mut live, after, false) {
                        Ok(()) => {
                            live.forced = ids.into();
                            live.send(Event::Rewound { after });
                        }
                        Err(e) => break Err(e),
                    },
                    Ok(Control::End { after }) => break self.take_back(seat, &mut live, after, true).map(|()| Some(DoneReason::Stop)),
                    Ok(Control::Cancel) | Err(TryRecvError::Disconnected) => break Ok(Some(DoneReason::Cancelled)),
                    Err(TryRecvError::Empty) => break Ok(None),
                }
            };
            match end {
                Ok(Some(reason)) => self.finish(seat, live, reason),
                Ok(None) => self.run[seat] = Some(live),
                Err(e) => self.fail(seat, live, e),
            }
        }
    }

    /// Keep the first `after` tokens of the reply. When the reply goes on (`!ends`), the seat must stop before
    /// the last kept position, so that it is fed again and gives the logits.
    fn take_back(&mut self, seat: usize, live: &mut Live, after: u32, ends: bool) -> Result<(), BackendError> {
        let after = after as usize;
        if after >= live.reply.len() {
            return Ok(());
        }
        let keep = live.n() + after;
        live.reply.truncate(after);
        live.units.truncate(keep);
        live.points.retain(|p| p.0 <= keep);
        let rows = if ends { keep } else { keep - 1 };
        if live.fed > rows {
            live.fed = self.truncate(seat, rows)?;
        }
        Ok(())
    }

    fn truncate(&mut self, seat: usize, n: usize) -> Result<usize, BackendError> {
        let at = self.backend.truncate(seat, n)?;
        if at > n {
            return Err(soft(format!("the backend stands at {at} after being cut to {n}")));
        }
        Ok(at)
    }

    fn admit(&mut self) {
        while self.down.is_none() && self.run.iter().any(Option::is_none) {
            let Some(mut live) = self.queue.pop_front() else { return };
            self.counts.waiting.fetch_sub(1, SeqCst);
            let plan = self.store.plan(&live.units);
            let open = match self.store.open_seat(&plan, now()) {
                Ok(o) => o,
                Err(e) => {
                    live.failed(format!("store: {e}"));
                    continue;
                }
            };
            let (seat, pos) = (open.seat, plan.restore.pos);
            let keep = open.seat_reuse.min(pos).min(self.held[seat]);
            let runs = self.store.kv_for(&plan, pos);
            self.counts.running.fetch_add(1, SeqCst);
            live.admitted = Instant::now();
            if let Err(e) = self.backend.restore(seat, Load { keep, pos, runs: &runs, point: plan.restore.page.as_ref() }) {
                self.fail(seat, live, e);
                continue;
            }
            live.fed = pos;
            live.committed = pos;
            live.stats.reused = pos as u32;
            live.send(Event::Reading { done: pos as u32, reused: pos as u32, total: live.n() as u32 });
            self.run[seat] = Some(live);
        }
    }

    /// Positions in `(at, at + rows]` where a restore point is wanted.
    fn wanted(&self, live: &Live, at: usize, rows: usize) -> Vec<usize> {
        let tail = live.units.len();
        (at + 1..=at + rows).filter(|&p| (p == live.n() || self.store.cfg.points.wants_point(p, tail)) && !live.mid_picture(p)).collect()
    }

    fn feed(&mut self, lanes: &[Lane]) -> Result<Vec<Fed>, BackendError> {
        let out = self.backend.feed(lanes)?;
        let shape = out.len() == lanes.len() && out.iter().zip(lanes).all(|(o, l)| o.logits.len() == l.rows.len() - l.logits_from);
        if !shape {
            return Err(soft("the backend answered with the wrong number of logit rows"));
        }
        Ok(out)
    }

    fn write_window(&mut self, mut writers: Vec<usize>) {
        // take turns when not all of them fit
        let first = writers.iter().position(|&s| s > self.last_write).unwrap_or(0);
        writers.rotate_left(first);
        writers.truncate(self.limits.lanes.min(self.limits.window));
        self.last_write = *writers.last().expect("a writer");
        let budget = (self.limits.window - writers.len()) / writers.len();
        let mut lanes = Vec::new();
        let mut lives = Vec::new();
        for &seat in &writers {
            let live = self.run[seat].take().expect("seated");
            let mut guess = Vec::new();
            // no guesses before the first token or while ids are forced; none past the reply's or context's end
            let room = (live.job.max_tokens as usize).saturating_sub(live.reply.len() + 1).min(self.limits.context - live.units.len());
            if live.forced.is_empty() && budget.min(room) > 0 {
                if let Some(&last) = live.reply.last() {
                    guess = self.backend.draft(seat, last, budget.min(room));
                    guess.truncate(budget.min(room));
                }
            }
            let mut rows = vec![live.row(live.fed)];
            rows.extend(guess.iter().map(|&t| Row::Tok(t)));
            let points = self.wanted(&live, live.fed, rows.len());
            lanes.push(Lane { seat, at: live.fed, rows, logits_from: 0, points, ahead: 0 });
            lives.push((live, guess));
        }
        match self.feed(&lanes) {
            Ok(out) => {
                for ((lane, (live, guess)), fed) in lanes.iter().zip(lives).zip(out) {
                    self.take_rows(lane.seat, live, lane.at, &guess, fed);
                }
            }
            Err(e) => {
                for (lane, (live, _)) in lanes.iter().zip(lives) {
                    self.fail(lane.seat, live, e.clone());
                }
            }
        }
    }

    fn read_slice(&mut self, seat: usize) {
        let mut live = self.run[seat].take().expect("seated");
        let (at, pending) = (live.fed, live.units.len() - live.fed);
        let n = pending.min(self.limits.slice);
        let lane = Lane {
            seat,
            at,
            rows: (at..at + n).map(|p| live.row(p)).collect(),
            logits_from: if n == pending { n - 1 } else { n },
            points: self.wanted(&live, at, n),
            ahead: live.n().saturating_sub(at + n),
        };
        let fed = match self.feed(std::slice::from_ref(&lane)) {
            Ok(mut out) => out.pop().expect("one lane"),
            Err(e) => return self.fail(seat, live, e),
        };
        live.fed = at + n;
        // not again when a take-back makes the backend read the prompt's end a second time
        if live.first_token.is_none() {
            live.send(Event::Reading { done: live.fed.min(live.n()) as u32, reused: live.stats.reused, total: live.n() as u32 });
        }
        if n == pending {
            // the last row gives the next token, as in a writing window of one row
            self.take_rows(seat, live, at + n - 1, &[], fed);
        } else {
            live.points.extend(fed.points);
            match self.commit_read(seat, &mut live) {
                Ok(()) => self.run[seat] = Some(live),
                Err(e) => self.fail(seat, live, e),
            }
        }
    }

    /// The rows from `at` were computed: the last position of the conversation and then the guesses. Write a
    /// token from each row that turned out right, take the others back, and end or keep the job.
    fn take_rows(&mut self, seat: usize, mut live: Live, at: usize, guess: &[u32], fed: Fed) {
        let mut used = 0;
        let mut end = (live.job.max_tokens == 0).then_some(DoneReason::MaxTokens);
        while end.is_none() && used < fed.logits.len() {
            let id = match live.write(&fed.logits[used]) {
                Ok(id) => id,
                Err(e) => return self.fail(seat, live, soft(e)),
            };
            used += 1;
            end = live.ended(id, self.limits.context);
            if guess.get(used - 1) != Some(&id) {
                break;
            }
        }
        let rows = 1 + guess.len();
        let good = used.max(1);
        live.stats.drafted += guess.len() as u32;
        live.stats.accepted += (good - 1) as u32;
        live.fed = at + rows;
        live.points.extend(fed.points.into_iter().filter(|p| p.0 <= at + good));
        if good < rows {
            match self.truncate(seat, at + good) {
                Ok(p) => live.fed = p,
                Err(e) => return self.fail(seat, live, e),
            }
        }
        match end {
            Some(reason) => self.finish(seat, live, reason),
            None => match self.commit_read(seat, &mut live) {
                Ok(()) => self.run[seat] = Some(live),
                Err(e) => self.fail(seat, live, e),
            },
        }
    }

    /// Prompt rows are final: put them in the store at block ends and at the end of the prompt.
    fn commit_read(&mut self, seat: usize, live: &mut Live) -> Result<(), BackendError> {
        let limit = live.fed.min(live.n());
        let block = self.store.cfg.block;
        let upto = if limit == live.n() {
            limit
        } else {
            let p = live.points.iter().map(|p| p.0).filter(|&p| p <= limit).max().unwrap_or(0);
            if p / block == live.committed / block {
                return Ok(());
            }
            p
        };
        self.commit(seat, live, upto)
    }

    fn commit(&mut self, seat: usize, live: &mut Live, upto: usize) -> Result<(), BackendError> {
        let from = live.committed;
        if upto <= from {
            return Ok(());
        }
        let page = self.backend.kv(seat, from, upto)?;
        let (now_in, later): (Vec<_>, Vec<_>) = std::mem::take(&mut live.points).into_iter().partition(|p| p.0 <= upto);
        live.points = later;
        let points = now_in.into_iter().filter(|p| p.0 > from).map(|(pos, p)| NewPoint { pos, kind: p.kind, page: p.page }).collect();
        self.store.commit_rows(seat, RowsCommit { units: &live.units[from..upto], page, points }, now()).map_err(|e| soft(format!("store: {e}")))?;
        live.committed = upto;
        Ok(())
    }

    /// Put what the seat holds into the store, with a restore point at its end.
    fn keep_state(&mut self, seat: usize, live: &mut Live) -> Result<(), BackendError> {
        if live.fed <= live.committed {
            return Ok(());
        }
        if !live.mid_picture(live.fed) {
            let p = self.backend.save(seat)?;
            live.points.retain(|q| q.0 != live.fed);
            live.points.push((live.fed, p));
        }
        self.commit(seat, live, live.fed)
    }

    fn finish(&mut self, seat: usize, mut live: Live, reason: DoneReason) {
        if let Err(e) = self.keep_state(seat, &mut live) {
            return self.fail(seat, live, e);
        }
        // the seat was opened for this job, so this cannot fail
        let _ = self.store.end_request(seat, now());
        self.held[seat] = live.fed;
        self.counts.running.fetch_sub(1, SeqCst);
        live.done(reason);
    }

    fn fail(&mut self, seat: usize, mut live: Live, e: BackendError) {
        let _ = self.store.cancel(seat, now());
        // what the seat holds now is unknown: forget it
        let _ = self.store.release_seat(seat);
        self.held[seat] = 0;
        self.counts.running.fetch_sub(1, SeqCst);
        if e.dead {
            self.down.get_or_insert_with(|| e.what.clone());
        }
        live.failed(e.what);
    }
}
