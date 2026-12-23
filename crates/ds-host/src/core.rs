//! The host without its thread: the queue, the jobs in their seats, one thing at a time.

use crate::line::{look, Line};
use crate::{Config, Model, Shown, Talk};
use ds_core::engine::{Control, DoneReason, Event, Job, JobHandle, JobStats, Picture, PromptUnit, SubmitError, TokenOut};
use ds_engine::write::{Counts, Next};
use ds_sample::Sampler;
use ds_spec::{check, Dist};
use ds_state::{picture_key, sha256::Sha256, Key128, Unit};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Part of every picture's identity in the store; raise it when the encoder or the resizing changes.
const ENCODER: u32 = 1;

#[derive(Default)]
pub(crate) struct Load {
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
}

enum Phase {
    /// Read up to here.
    Reading(usize),
    Writing,
    /// The last event was sent then.
    Over(Instant),
}

/// A job from submit until its seat is free again.
pub(crate) struct Live {
    job: Job,
    /// Prompt and reply, as the store sees them and as token ids.
    units: Vec<Unit>,
    ids: Vec<u32>,
    pictures: Vec<Shown>,
    /// Tokens that were taken back, while the seat may still hold them.
    behind: Vec<Unit>,
    sampler: Sampler,
    events: Sender<Event>,
    control: Receiver<Control>,
    phase: Phase,
    /// To be written when everything in `units` has been read.
    forced: Vec<u32>,
    /// What the model said about the tokens of the window that is checked now.
    lines: VecDeque<Line>,
    /// What went wrong when a token of this reply was drawn: no reason to end the other replies.
    bad: Option<String>,
    stats: JobStats,
    admitted: Option<Instant>,
    /// When its prompt was last read, or began to wait for that.
    turn: Instant,
    first_token: Option<Instant>,
    /// The last event is sent.
    closed: bool,
}

/// A job dropped on any other path (a panic, a dropped host) still gets its last event.
impl Drop for Live {
    fn drop(&mut self) {
        if !self.closed {
            self.failed("the engine stopped".into());
        }
    }
}

/// Check a job and make its channels. `context` = the model's.
pub(crate) fn prepare(job: Job, context: usize, id: u64) -> Result<(Live, JobHandle), SubmitError> {
    let n = job.prompt.len();
    if n == 0 {
        return Err(SubmitError::Bad("empty prompt".into()));
    }
    if n >= context {
        return Err(SubmitError::TooLong { got: n.min(u32::MAX as usize) as u32, max: context.saturating_sub(1) as u32 });
    }
    let sampler = Sampler::new(job.sampling.clone()).map_err(|e| SubmitError::Bad(e.to_string()))?;
    let key_of = |p: &Picture| Key128::from_bytes(p.key.get_or_init(|| picture_key(&p.rgb, p.w, p.h, ENCODER).to_bytes()));
    let keys: Vec<Key128> = job.pictures.iter().map(key_of).collect();
    let (mut units, mut ids, mut pictures) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::new());
    // the position of a picture that comes next, if one is not at its end
    let mut open = None;
    for u in &job.prompt {
        match *u {
            PromptUnit::Tok(t) => {
                units.push(Unit::Tok(t));
                ids.push(t);
                open = None;
            }
            PromptUnit::Pic { pic, idx, tok } => {
                let p = job.pictures.get(pic as usize).ok_or_else(|| SubmitError::Bad(format!("picture {pic} is not there")))?;
                if idx >= p.span {
                    return Err(SubmitError::Bad(format!("picture {pic}: position {idx} of {}", p.span)));
                }
                if idx == 0 {
                    pictures.push(Shown { at: ids.len(), key: keys[pic as usize], picture: p.clone() });
                } else if open != Some((pic, idx)) {
                    return Err(SubmitError::Bad(format!("picture {pic}: position {idx} is not behind the one before")));
                }
                open = Some((pic, idx + 1));
                // the token the model sees there is part of the position's identity
                let mut h = Sha256::new();
                h.update(&keys[pic as usize].to_bytes());
                h.update(&p.span.to_le_bytes());
                h.update(&tok.to_le_bytes());
                units.push(Unit::Pic { key: Key128::from_bytes(&h.finish()[..16]), idx });
                ids.push(tok);
            }
        }
    }
    let ((events, erx), (ctx, control)) = (channel(), channel());
    let stats = JobStats { prompt: n as u32, ..Default::default() };
    let live = Live { stats, job, units, ids, pictures, behind: Vec::new(), sampler, events, control, phase: Phase::Reading(0), forced: Vec::new(), lines: VecDeque::new(), bad: None, admitted: None, turn: Instant::now(), first_token: None, closed: false };
    Ok((live, JobHandle { id, events: erx, control: ctx }))
}

impl Live {
    fn talk(&self) -> Talk<'_> {
        Talk { units: &self.units, ids: &self.ids, pictures: &self.pictures }
    }

    fn prompt(&self) -> usize {
        self.job.prompt.len()
    }

    fn written(&self) -> usize {
        self.ids.len() - self.prompt()
    }

    fn send(&self, e: Event) {
        let _ = self.events.send(e);
    }

    fn failed(&mut self, why: String) {
        self.closed = true;
        self.send(Event::Failed(why));
    }

    fn done(&mut self, reason: DoneReason) {
        let mut s = self.stats;
        s.written = self.written() as u32;
        if let Some(from) = self.admitted {
            match self.first_token {
                Some(t) => (s.read_s, s.write_s) = ((t - from).as_secs_f64(), t.elapsed().as_secs_f64()),
                None => s.read_s = from.elapsed().as_secs_f64(),
            }
        }
        self.closed = true;
        self.send(Event::Done { reason, stats: s });
    }

    /// The next token of the reply.
    fn put(&mut self, id: u32, logprob: f32, top: Vec<(u32, f32)>) {
        self.units.push(Unit::Tok(id));
        self.ids.push(id);
        self.first_token.get_or_insert_with(Instant::now);
        self.send(Event::Token(TokenOut { id, logprob, top }));
    }

    /// Why the reply ends here, if it does.
    fn ended(&self, context: usize) -> Option<DoneReason> {
        if self.written() > 0 && self.job.stop_ids.contains(self.ids.last().unwrap()) {
            Some(DoneReason::Stop)
        } else if self.written() >= self.job.max_tokens as usize {
            Some(DoneReason::MaxTokens)
        } else if self.ids.len() >= context {
            Some(DoneReason::ContextFull)
        } else {
            None
        }
    }

    /// The prompt is read up to `done`.
    fn reads(&mut self, done: usize) {
        if self.written() == 0 && self.first_token.is_none() {
            self.send(Event::Reading { done: done as u32, reused: self.stats.reused, total: self.prompt() as u32 });
        }
    }

    /// Keep the first `after` tokens of the reply.
    fn back(&mut self, after: usize) {
        let keep = (self.prompt() + after).min(self.ids.len());
        self.ids.truncate(keep);
        let mut gone = self.units.split_off(keep);
        gone.append(&mut self.behind);
        self.behind = gone;
    }

    /// Go on behind token `after` with `ids`.
    fn rewind(&mut self, after: usize, ids: Vec<u32>) {
        self.back(after);
        self.forced = ids;
        self.closed = false;
        self.send(Event::Rewound { after: after as u32 });
    }

    fn count(&mut self, c: Counts) {
        self.stats.drafted += (c.drafts + c.guesses) as u32;
        self.stats.accepted += (c.accepted + c.hits) as u32;
    }
}

/// So many positions are quickly read: they need not wait for a long read that is under way.
const QUICK: usize = 512;
/// They are read so many at a time.
const QUICK_PART: usize = 64;
/// How long a read may stand still for the worker while nothing else is to be done.
const WAIT: Duration = Duration::from_millis(2);

/// The host, run by its caller: [`Core::submit`], then [`Core::step`] while [`Core::busy`].
pub struct Core<M: Model> {
    model: M,
    cfg: Config,
    context: usize,
    queue: VecDeque<Live>,
    /// By seat.
    run: Vec<Option<Live>>,
    load: Arc<Load>,
    /// Seconds of writing that the replies are still to get before the next step of a read.
    owed: f64,
    /// The seat of the read that is under way, and up to where it goes.
    part: Option<(usize, usize)>,
    next_id: u64,
    down: Option<String>,
}

impl<M: Model> Core<M> {
    pub fn new(model: M, cfg: Config) -> Core<M> {
        Core::with_load(model, cfg, Arc::default())
    }

    pub(crate) fn with_load(model: M, cfg: Config, load: Arc<Load>) -> Core<M> {
        let run = (0..model.seats()).map(|_| None).collect();
        Core { context: model.context(), model, cfg, queue: VecDeque::new(), run, load, owed: 0.0, part: None, next_id: 0, down: None }
    }

    pub fn model(&self) -> &M {
        &self.model
    }
    pub fn running(&self) -> usize {
        self.load.running.load(SeqCst)
    }
    pub fn waiting(&self) -> usize {
        self.load.waiting.load(SeqCst)
    }
    /// Why the model is dead, if it is.
    pub fn down(&self) -> Option<&str> {
        self.down.as_deref()
    }
    /// Some job is not over yet.
    pub fn busy(&self) -> bool {
        !self.queue.is_empty() || self.run.iter().any(Option::is_some)
    }

    pub fn submit(&mut self, job: Job) -> Result<JobHandle, SubmitError> {
        if let Some(why) = &self.down {
            return Err(SubmitError::Down(why.clone()));
        }
        let (live, handle) = prepare(job, self.context, self.next_id + 1)?;
        if self.waiting() >= self.cfg.queue + self.run.len() - self.running() {
            return Err(SubmitError::Busy { waiting: self.waiting() as u32 });
        }
        self.next_id += 1;
        self.load.waiting.fetch_add(1, SeqCst);
        self.queue.push_back(live);
        Ok(handle)
    }

    /// A job that was checked and counted by the caller.
    pub(crate) fn push(&mut self, live: Live) {
        self.queue.push_back(live);
    }

    /// Fail every job; the conversations are kept.
    pub fn shutdown(&mut self, why: &str) {
        for seat in 0..self.run.len() {
            self.fail(seat, why);
        }
        while let Some(mut live) = self.queue.pop_front() {
            self.load.waiting.fetch_sub(1, SeqCst);
            live.failed(why.to_string());
        }
    }

    /// Mark the model dead and fail every job.
    pub(crate) fn kill(&mut self, why: String) {
        let why = self.down.get_or_insert(why).clone();
        self.part = None;
        for seat in 0..self.run.len() {
            if let Some(mut live) = self.run[seat].take() {
                if !live.closed {
                    live.failed(why.clone());
                }
            }
        }
        self.load.running.store(0, SeqCst);
        self.shutdown(&why);
    }

    /// Obey the controls, seat waiting jobs, then go on with a prompt or write a window. False if there was nothing to do but to wait
    /// for the serving side. Once the model is dead ([`Core::down`]) every job fails with the next step.
    pub fn step(&mut self) -> bool {
        if let Some(why) = self.down.clone() {
            self.kill(why);
            return false;
        }
        self.controls();
        self.admit();
        let writing = self.run.iter().flatten().any(|l| matches!(l.phase, Phase::Writing));
        let reading = |s: &usize| matches!(&self.run[*s], Some(Live { phase: Phase::Reading(_), .. }));
        let readers: Vec<usize> = (0..self.run.len()).filter(reading).collect();
        // beside a read that is under way only what is quickly read
        let busy = self.part.map(|p| p.0);
        let quick = busy.and_then(|b| readers.iter().copied().find(|&s| s != b && self.quick(s)));
        let reader = quick.or(busy).or_else(|| self.first(&readers));
        let t0 = Instant::now();
        match reader {
            Some(seat) if !writing || self.owed <= 0.0 => {
                let left = |l: &Live| if let Phase::Reading(pos) = l.phase { l.units.len() - pos } else { usize::MAX };
                let short = self.run[seat].as_ref().is_some_and(|l| left(l) <= self.cfg.short);
                if busy != Some(seat) {
                    self.read(seat, if busy.is_some() { QUICK_PART } else { usize::MAX });
                } else if (self.first(&readers) == busy && !self.model.read_anew()) || !self.pause(seat) {
                    let r = self.model.read_on(if writing { Duration::ZERO } else { WAIT });
                    self.after_read(seat, r);
                }
                let share = if short { self.cfg.short_share } else { self.cfg.share };
                self.owed = if writing { t0.elapsed().as_secs_f64() * share } else { 0.0 };
            }
            _ if writing => {
                self.write();
                self.owed = if reader.is_some() { self.owed - t0.elapsed().as_secs_f64() } else { 0.0 };
            }
            _ => return false,
        }
        if self.model.dead() {
            self.down = Some("the model cannot be used any more".into());
        }
        true
    }

    /// Whose prompt is read first: one that has waited too long, else the one of which the least is left.
    fn first(&self, readers: &[usize]) -> Option<usize> {
        let left = |s: usize| match &self.run[s] {
            Some(Live { phase: Phase::Reading(pos), units, .. }) => units.len() - pos,
            _ => usize::MAX,
        };
        let turn = |s: usize| self.run[s].as_ref().map_or_else(Instant::now, |l| l.turn);
        let waited = readers.iter().copied().filter(|&s| turn(s).elapsed() >= self.cfg.turn).min_by_key(|&s| turn(s));
        waited.or_else(|| readers.iter().copied().min_by_key(|&s| left(s)))
    }

    /// Interrupt the read that is under way, if that is possible now.
    fn pause(&mut self, seat: usize) -> bool {
        match self.model.read_pause() {
            Ok(None) => false,
            Ok(Some(at)) => {
                self.part = None;
                self.run[seat].as_mut().unwrap().phase = Phase::Reading(at);
                true
            }
            Err(e) => {
                self.after_read(seat, Err(e));
                true
            }
        }
    }

    /// Is there so little left to read in a seat that it need not wait for the read that is under way?
    fn quick(&self, seat: usize) -> bool {
        let Some(Live { phase: Phase::Reading(pos), units, .. }) = &self.run[seat] else { return false };
        units.len() - pos <= QUICK && self.model.quick(seat, self.run[seat].as_ref().unwrap().talk())
    }

    fn controls(&mut self) {
        let mut i = 0;
        while i < self.queue.len() {
            let live = &mut self.queue[i];
            let end = loop {
                match live.control.try_recv() {
                    // the ids come first when everything is read
                    Ok(Control::Force { after, ids }) => live.rewind(after as usize, ids),
                    Ok(Control::End { .. }) => break Some(DoneReason::Stop),
                    Ok(Control::Cancel) | Err(TryRecvError::Disconnected) => break Some(DoneReason::Cancelled),
                    Err(TryRecvError::Empty) => break None,
                }
            };
            match end {
                Some(reason) => {
                    let mut live = self.queue.remove(i).expect("index in range");
                    self.load.waiting.fetch_sub(1, SeqCst);
                    live.done(reason);
                }
                None => i += 1,
            }
        }
        for seat in 0..self.run.len() {
            loop {
                let Some(live) = &mut self.run[seat] else { break };
                let over = matches!(live.phase, Phase::Over(_));
                match live.control.try_recv() {
                    Ok(Control::Force { after, ids }) => self.force(seat, after as usize, ids),
                    Ok(Control::End { after }) => {
                        self.halt(seat);
                        if let Some(live) = &mut self.run[seat] {
                            live.back(after as usize);
                            if !over {
                                live.done(DoneReason::Stop);
                            }
                        }
                        self.free(seat);
                    }
                    Ok(Control::Cancel) | Err(TryRecvError::Disconnected) => {
                        if !over {
                            self.halt(seat);
                            if let Some(live) = &mut self.run[seat] {
                                live.done(DoneReason::Cancelled);
                            }
                        }
                        self.free(seat);
                    }
                    Err(TryRecvError::Empty) => {
                        if matches!(live.phase, Phase::Over(t) if t.elapsed() >= self.cfg.linger) {
                            self.free(seat);
                        }
                        break;
                    }
                }
            }
        }
    }

    /// Write no more in a seat.
    fn halt(&mut self, seat: usize) {
        let Some(live) = &mut self.run[seat] else { return };
        if matches!(live.phase, Phase::Writing) {
            live.phase = Phase::Over(Instant::now());
            // a window may be checked that nobody has been told of
            live.lines.clear();
            live.bad = None;
            match self.model.stop(seat) {
                Ok(c) => live.count(c),
                Err(e) => self.fail(seat, &e),
            }
        }
    }

    fn force(&mut self, seat: usize, after: usize, ids: Vec<u32>) {
        self.halt(seat);
        let Some(live) = &mut self.run[seat] else { return };
        live.rewind(after, ids);
        if let Phase::Reading(pos) = live.phase {
            // nothing is written yet, or a reply is being read again
            let n = live.units.len();
            if pos >= n || self.part.is_some_and(|(s, to)| s == seat && to > n) {
                self.again(seat);
            }
            return;
        }
        if live.ended(self.context).is_some() {
            return self.over(seat);
        }
        // the seat has to stand before the last token that stays
        let want = live.ids.len() - 1;
        if self.model.held(seat) >= want && self.model.cut(seat, want).unwrap_or(false) {
            live.behind.clear();
            self.go_on(seat);
        } else {
            self.again(seat);
        }
    }

    /// The seat cannot go back to where the reply goes on: the job is seated anew, and what the store does not have of the conversation is
    /// read again.
    fn again(&mut self, seat: usize) {
        self.away(seat);
        let mut live = self.run[seat].take().unwrap();
        self.load.running.fetch_sub(1, SeqCst);
        self.load.waiting.fetch_add(1, SeqCst);
        live.phase = Phase::Reading(0);
        self.queue.push_front(live);
    }

    /// Write the forced ids, as many as the reply has room for, and then on. The seat holds all tokens but the last.
    fn go_on(&mut self, seat: usize) {
        let Core { model, run, context, .. } = self;
        let live = run[seat].as_mut().unwrap();
        let r = (|| {
            let mut ids = std::mem::take(&mut live.forced);
            if live.ended(*context).is_none() && !ids.is_empty() {
                ids.truncate((live.job.max_tokens as usize - live.written()).min(*context - live.ids.len()));
                for (&id, lp) in ids.iter().zip(model.told(seat, *live.ids.last().unwrap(), &ids)?) {
                    if live.ended(*context).is_none() {
                        live.put(id, lp, Vec::new());
                    }
                }
            }
            if live.ended(*context).is_none() {
                let room = (live.job.max_tokens as usize - live.written()).min(*context - live.ids.len());
                model.write(seat, live.ids.clone(), room, &live.job.sampling)?;
                live.phase = Phase::Writing;
                return Ok(false);
            }
            Ok::<_, String>(true)
        })();
        match r {
            Ok(false) => {}
            Ok(true) => self.over(seat),
            Err(e) => self.fail(seat, &e),
        }
    }

    /// The reply has come to its end. The job stays until the serving side lets it go.
    fn over(&mut self, seat: usize) {
        let live = self.run[seat].as_mut().unwrap();
        let reason = live.ended(self.context).unwrap_or(DoneReason::Stop);
        live.phase = Phase::Over(Instant::now());
        live.done(reason);
    }

    fn admit(&mut self) {
        while self.down.is_none() && self.run.iter().any(Option::is_none) {
            let Some(mut live) = self.queue.pop_front() else { return };
            self.load.waiting.fetch_sub(1, SeqCst);
            let (seat, pos) = match self.model.open(live.talk()) {
                Ok(o) => o,
                Err(e) => {
                    live.failed(e);
                    continue;
                }
            };
            self.load.running.fetch_add(1, SeqCst);
            live.phase = Phase::Reading(pos);
            if live.admitted.is_none() {
                live.admitted = Some(Instant::now());
                live.stats.reused = pos as u32;
                live.send(Event::Reading { done: pos as u32, reused: pos as u32, total: live.prompt() as u32 });
            }
            self.run[seat] = Some(live);
        }
    }

    /// Read a part of what is not in the seat yet.
    fn read(&mut self, seat: usize, part: usize) {
        let live = self.run[seat].as_mut().unwrap();
        let Phase::Reading(pos) = live.phase else { return };
        live.turn = Instant::now();
        let to = live.units.len().min(pos.saturating_add(part));
        let r = self.model.read(seat, live.talk(), to);
        if matches!(r, Ok(None)) {
            self.part = Some((seat, to));
            return;
        }
        self.read_up_to(seat, to, r);
    }

    /// The read that is under way has gone on.
    fn after_read(&mut self, seat: usize, r: Result<Option<Vec<f32>>, String>) {
        if !matches!(r, Ok(None)) {
            let (_, to) = self.part.take().unwrap();
            return self.read_up_to(seat, to, r);
        }
        let done = self.model.read_reached();
        let live = self.run[seat].as_mut().unwrap();
        live.turn = Instant::now();
        live.reads(done);
    }

    fn read_up_to(&mut self, seat: usize, to: usize, r: Result<Option<Vec<f32>>, String>) {
        let live = self.run[seat].as_mut().unwrap();
        let all = live.units.len();
        match r.map(Option::unwrap_or_default) {
            Ok(logits) => {
                live.phase = Phase::Reading(to);
                live.reads(to);
                if to == all {
                    self.begin(seat, logits);
                }
            }
            Err(e) => {
                // the model has freed the seat
                let mut live = self.run[seat].take().unwrap();
                self.load.running.fetch_sub(1, SeqCst);
                live.failed(e);
            }
        }
    }

    /// Everything is read: write the next token, or the first of the forced ones, from the logits, and go on.
    fn begin(&mut self, seat: usize, logits: Vec<f32>) {
        let live = self.run[seat].as_mut().unwrap();
        live.phase = Phase::Over(Instant::now()); // not reading any more, and not writing yet
        if live.ended(self.context).is_some() {
            return self.over(seat);
        }
        let r = (|| {
            let (n, top) = (live.prompt(), live.job.top_logprobs as usize);
            let (d, line) = look(&Next::All(&logits), &mut live.sampler, &live.ids[n..], top)?;
            let forced = !live.forced.is_empty();
            let id = if forced { live.forced.remove(0) } else { check(&d, None, live.job.sampling.seed, live.ids.len() as u64) };
            let (lp, top) = line.logprob(id, top)?;
            live.put(id, lp, top);
            Ok::<_, String>(())
        })();
        match r {
            Ok(()) => self.go_on(seat),
            Err(e) => self.fail(seat, &e),
        }
    }

    /// Write until some tokens of a reply are certain.
    fn write(&mut self) {
        let Core { model, run, context, .. } = self;
        let r = model.step(&mut |seat, next, before| {
            let live = run[seat].as_mut().ok_or("a reply that nobody wants")?;
            let n = live.prompt();
            match look(next, &mut live.sampler, &before[n..], live.job.top_logprobs as usize) {
                Ok((d, line)) => {
                    live.lines.push_back(line);
                    Ok(d)
                }
                Err(e) => {
                    live.bad.get_or_insert(e);
                    Ok(Dist::point(0))
                }
            }
        });
        let (seat, tokens) = match r {
            Ok(o) => o,
            Err(e) => {
                for seat in 0..self.run.len() {
                    if let Some(live) = self.run[seat].as_mut().filter(|l| matches!(l.phase, Phase::Writing)) {
                        live.phase = Phase::Over(Instant::now());
                        self.fail(seat, &e);
                    }
                }
                return;
            }
        };
        let Some(live) = run[seat].as_mut() else { return };
        let r = tokens.into_iter().try_for_each(|id| {
            if live.ended(*context).is_some() {
                return Ok(());
            }
            if let (None, Some(e)) = (live.lines.front(), &live.bad) {
                return Err(e.clone());
            }
            let line = live.lines.pop_front().ok_or("a token that nobody has chosen")?;
            let (lp, top) = line.logprob(id, live.job.top_logprobs as usize)?;
            live.put(id, lp, top);
            Ok::<_, String>(())
        });
        live.lines.clear();
        let end = live.ended(*context).is_some();
        match r {
            Err(e) => {
                self.halt(seat);
                self.fail(seat, &e);
            }
            Ok(()) if end => {
                self.halt(seat);
                if self.run[seat].is_some() {
                    self.over(seat);
                }
            }
            Ok(()) => {}
        }
    }

    /// Leave a seat; what it holds of the conversation is kept.
    fn away(&mut self, seat: usize) {
        if self.part.take_if(|p| p.0 == seat).is_some() {
            // the model keeps what is read, and frees the seat
            let _ = self.model.read_stop();
            if let Some(live) = &mut self.run[seat] {
                live.behind.clear();
            }
            return;
        }
        let Some(live) = &mut self.run[seat] else { return };
        let (held, n) = (self.model.held(seat), live.units.len());
        let mut at = Some(held.min(n));
        if held > n && !self.model.cut(seat, n).unwrap_or(false) {
            // with what was taken back it is a conversation as well; a few tokens more may be there that nobody was told of
            live.units.append(&mut live.behind);
            let most = held.min(live.units.len());
            at = (held == most || self.model.cut(seat, most).unwrap_or(false)).then_some(most);
        }
        if at.is_none_or(|at| self.model.close(seat, &live.units[..at]).is_err()) {
            let _ = self.model.give_up(seat);
        }
        live.units.truncate(n);
        live.behind.clear();
    }

    /// The job is over, and its seat is free.
    fn free(&mut self, seat: usize) {
        self.away(seat);
        if self.run[seat].take().is_some() {
            self.load.running.fetch_sub(1, SeqCst);
        }
    }

    fn fail(&mut self, seat: usize, why: &str) {
        self.halt_quietly(seat);
        let Some(live) = &mut self.run[seat] else { return };
        if !live.closed {
            live.failed(why.to_string());
        }
        self.free(seat);
    }

    fn halt_quietly(&mut self, seat: usize) {
        if let Some(live) = self.run[seat].as_mut().filter(|l| matches!(l.phase, Phase::Writing)) {
            live.phase = Phase::Over(Instant::now());
            let _ = self.model.stop(seat);
        }
    }
}
