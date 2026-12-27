//! Writing replies. A round of a reply is one window: its last token and the drafts that are sure enough go through the trunk, and the
//! longest right part stays (ds-spec). The text is the one written token by token.
//!
//! Three things go on at the same time. The trunk's layers here work on one window. The worker has the one before it. And beside both,
//! the output head, the check and the drafter take what comes back from the worker and make the next window ready: this thread sees to
//! them whenever the GPU has nothing to ask it ([`Writer::look`]).
//!
//! While the worker has a window of the only reply, the trunk runs the window that follows if the drafter is right. It goes to the worker
//! at once, which so finds its next work when it ends the one before; if the drafter was wrong, the worker did in vain what it would have
//! waited for, and the next window takes the rows back. With several replies the window of another one fills the time.
//!
//! Drafts are the drafter's best tokens, or, for a sampled reply and if the rules say so (`Config::draft_temp`), drawn from its distribution: more
//! of them are right then. A number that a draft is drawn with belongs to the position that it is drafted for, and so does the draft.

use crate::stage::{Run, Table};
use crate::{draft, run_stages, Engine, Remote, Times};
use ds_cuda::dspark::{DraftGpu, BLOCK};
pub use ds_cuda::short::Top;
use ds_cuda::short::TopHead;
use ds_cuda::stage::{WindowOut, TAPS};
use ds_ref::Model;
use ds_sample::{Sampler, SamplerConfig};
use ds_spec::{uniform, Block, Config, Dist, Draft, Guess, Outcome, Rounds, Stream, Window};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What the trunk says about a token.
pub enum Next<'a> {
    /// All logits.
    All(&'a [f32]),
    /// The likely tokens with their logits (None: there are very many), a slower way to get all logits, and how many that are.
    Likely(Option<&'a Top>, &'a dyn Fn() -> Result<Vec<f32>, String>, usize),
}

impl Next<'_> {
    pub fn all(&self) -> Result<Cow<'_, [f32]>, String> {
        match self {
            Next::All(l) => Ok(Cow::Borrowed(l)),
            Next::Likely(_, all, _) => all().map(Cow::Owned),
        }
    }

    /// What `sampler` draws the token from; `before`: all tokens before it. Fast if the likely tokens are enough.
    pub fn dist(&self, sampler: &mut Sampler, before: &[u32]) -> Result<Dist, String> {
        let e = |e: ds_sample::SampleError| e.to_string();
        if let Next::Likely(Some(t), _, vocab) = self {
            if let Some(d) = Dist::from_likely(sampler, &t.best, t.limit, t.rest, *vocab, before).map_err(e)? {
                return Ok(d);
            }
        }
        Dist::from_logits(sampler, &self.all()?, before).map_err(e)
    }

    /// The most likely token, the lower one on a tie.
    pub fn best(&self) -> Result<u32, String> {
        if let Next::Likely(Some(t), ..) = self {
            if let Some(b) = t.best.first() {
                return Ok(b.0);
            }
        }
        let (mut at, mut top) = (None, f32::NEG_INFINITY);
        for (i, &l) in self.all()?.iter().enumerate() {
            if l > top {
                (at, top) = (Some(i as u32), l);
            }
        }
        at.ok_or_else(|| "no finite logit".into())
    }
}

/// The model's distribution at a position of the conversation in a seat, from what the trunk says and all tokens before it (prompt and reply).
/// Asked once for every token written, in their order.
pub type Choose<'a> = dyn FnMut(usize, &Next, &[u32]) -> Result<Dist, String> + 'a;

/// What the drafter did for a reply.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    pub windows: usize,
    pub tokens: usize,
    /// Drafts checked, and right ones.
    pub drafts: usize,
    pub accepted: usize,
    /// Windows run ahead, and right ones.
    pub guesses: usize,
    pub hits: usize,
    /// Rows checked against a draft (or the first token of a window run ahead) that was drawn; how likely it was to be right, added up; and how likely
    /// the drafter's best token would have been.
    pub drawn: usize,
    pub keeps: f64,
    pub best_keeps: f64,
    /// Rows for which the likely tokens were not enough and all logits were asked for, and the seconds that took.
    pub all: usize,
    pub all_s: f64,
    /// Windows run for all replies meanwhile, and the experts that the CPUs computed for them, here and on the worker (by who has asked the engine for it).
    pub meanwhile: usize,
    pub on_cpu: [usize; 2],
}

impl Counts {
    pub fn add(&mut self, o: &Counts) {
        for (x, y) in [
            (&mut self.windows, o.windows),
            (&mut self.tokens, o.tokens),
            (&mut self.drafts, o.drafts),
            (&mut self.accepted, o.accepted),
            (&mut self.guesses, o.guesses),
            (&mut self.hits, o.hits),
            (&mut self.drawn, o.drawn),
            (&mut self.all, o.all),
            (&mut self.meanwhile, o.meanwhile),
        ] {
            *x += y;
        }
        (0..2).for_each(|i| self.on_cpu[i] += o.on_cpu[i]);
        for (x, y) in [(&mut self.keeps, o.keeps), (&mut self.best_keeps, o.best_keeps), (&mut self.all_s, o.all_s)] {
            *x += y;
        }
    }
}

/// How far a window is.
enum Job {
    /// To be run here.
    Due,
    /// The trunk here has it.
    Running,
    /// The worker has it.
    Sent(u32),
    /// Its output.
    Done(WindowOut),
}

/// A window that is not checked yet.
struct Flight {
    window: Window,
    job: Job,
    /// Drafted after its first token. Behind a right guess: at first what is left of the block that the guess was from.
    block: Option<Block>,
    /// The window after it, if the drafter is right.
    guess: Option<(Guess, Job)>,
    /// That window is there, or there will be none.
    settled: bool,
}

enum At {
    Idle,
    /// The next window has drafts: the drafter is at work, or will be.
    Drafting,
    Out(Flight),
}

/// A reply being written in a seat.
pub struct Reply {
    pub seat: usize,
    /// Prompt and reply; the last token is not fed yet.
    pub tokens: Vec<u32>,
    /// Tokens it may still get.
    pub room: usize,
    pub counts: Counts,
    seed: u64,
    /// The drafts are drawn at this temperature (0: they are the best tokens).
    temp: f32,
    rounds: Rounds,
    at: At,
    /// What the drafter has not got yet of the window checked last: the position of its first row, the taps, and how many rows of it stay.
    taps: Option<(usize, [Vec<f32>; TAPS], usize)>,
    /// A draft after the last token is wanted.
    wish: bool,
    /// Since when it waits for the trunk or the drafter ([`Writer::clock`]).
    since: u64,
}

impl Reply {
    /// `tokens`: all tokens the seat holds and the first one of the reply. `sampling`: what its tokens are chosen by, with the seed of the draws.
    pub fn new(seat: usize, tokens: Vec<u32>, room: usize, sampling: &SamplerConfig, config: Config) -> Reply {
        let (seed, temp) = (sampling.seed, config.draws_at(sampling));
        Reply { seat, tokens, room, counts: Counts::default(), seed, temp, rounds: Rounds::new(config), at: At::Idle, taps: None, wish: false, since: 0 }
    }

    /// Position of the last token.
    fn pos(&self) -> usize {
        self.tokens.len() - 1
    }

    /// Begin a round. `ahead`: what became of the window that was right, and the rest of the block it was from.
    fn begin(&mut self, s: &mut Side, ahead: Option<(Job, Option<Block>)>, shared: bool) {
        let room = self.room.min(s.max_pos.saturating_sub(self.pos()));
        let plan = self.rounds.begin(room, shared);
        let quiet = shared || s.drafter.is_none() || s.remote.is_none();
        let out = |window, job, block| At::Out(Flight { window, job, block, guess: None, settled: quiet });
        self.at = match (plan.ahead, ahead) {
            // all rows of the guess, unless the reply has less room than when it was made
            (Some(w), Some((job, rest))) if plan.discard == 0 => out(w, job, rest),
            (_, ahead) => {
                s.forget(ahead.map(|a| a.0));
                if plan.draft && s.drafter.is_some() { At::Drafting } else { out(Window::default(), Job::Due, None) }
            }
        };
        self.wish = matches!(self.at, At::Drafting) || !quiet;
        // ([`Reply::drafted`] makes it then: from the rest of the old block, if the new one follows other tokens than the window)
        if !self.rounds.config.solo || shared {
            self.guess(room);
        }
    }

    /// The window that follows if the block is right.
    fn guess(&mut self, room: usize) {
        let At::Out(f) = &mut self.at else { return };
        if !f.settled {
            f.guess = f.block.as_ref().and_then(|b| self.rounds.guess(&f.window, b, room, false)).map(|g| (g, Job::Due));
            f.settled = f.guess.is_some();
        }
    }

    /// The drafter's block after the last token is there.
    fn drafted(&mut self, b: Block, s: &Side, shared: bool) {
        let room = self.room.min(s.max_pos.saturating_sub(self.pos()));
        let quiet = shared || s.remote.is_none();
        match &mut self.at {
            At::Idle => return,
            at @ At::Drafting => *at = At::Out(Flight { window: self.rounds.window(&b, room, shared), job: Job::Due, block: Some(b), guess: None, settled: quiet }),
            At::Out(f) => {
                if matches!(f.guess, Some((_, Job::Due))) {
                    (f.guess, f.settled) = (None, quiet); // this block knows more than the one it was from
                }
                // a block that disagrees with a guess under way does not say what comes after it
                let rows = f.guess.iter().flat_map(|g| &g.0.rows);
                if f.window.drafts.iter().chain(rows).enumerate().all(|(i, d)| b.drafts.get(i).is_some_and(|x| x.tok == d.tok)) {
                    f.block = Some(b);
                }
            }
        }
        self.guess(room);
        if let At::Out(f) = &mut self.at {
            f.settled = true;
        }
    }
}

/// What works beside the trunk's layers.
struct Side<'a> {
    host: &'a Model,
    top: &'a mut TopHead,
    drafter: &'a mut Option<DraftGpu>,
    remote: &'a mut Option<Remote>,
    cancel: &'a AtomicBool,
    tables: &'a [Table],
    max_pos: usize,
}

impl Side<'_> {
    /// The output of a window will not be asked for.
    fn forget(&mut self, j: Option<Job>) {
        if let (Some(Job::Sent(w)), Some(m)) = (j, self.remote.as_mut()) {
            m.forget(w);
        }
    }

    fn answer(&mut self, window: u32) -> Result<WindowOut, String> {
        let m = self.remote.as_mut().ok_or("no worker")?;
        let o = m.recv(window, self.cancel);
        if let (Ok(_), Some(t)) = (&o, m.times.last()) {
            crate::log(|| format!("got {window}: worker {:.3} ms, link {:.3}, waited there {:.3}, here {:.3}", t.worker_us / 1e3, t.link_us / 1e3, t.queue_us / 1e3, t.late_us / 1e3));
        }
        o
    }
}

/// The parts of the engine: the trunk's layers here, the times, and all that works beside them.
fn parts<'a>(e: &'a mut Engine, tables: &'a [Table]) -> (&'a mut Vec<crate::Stage>, &'a mut Times, Side<'a>) {
    let side = Side { host: &e.host, top: &mut e.top, drafter: &mut e.drafter, remote: &mut e.remote, cancel: &e.cancel, tables, max_pos: e.max_pos };
    (&mut e.stages, &mut e.times, side)
}

/// The replies written together.
#[derive(Default)]
pub struct Writer {
    replies: Vec<Reply>,
    /// Checked windows that [`Writer::step`] has not told of, at most one for each reply.
    told: VecDeque<(usize, Outcome)>,
    /// The seat whose output rows the head has.
    head: Option<usize>,
    /// The seat whose draft is being made, and the position of the token that it goes on from.
    draft: Option<(usize, usize)>,
    tables: Vec<Table>,
    clock: u64,
}

/// So long this thread asks again and again for what has to come; after that it sleeps until the worker's answer is there.
const SPIN: Duration = Duration::from_millis(20);

impl Writer {
    pub fn add(&mut self, e: &Engine, r: Reply) -> Result<(), String> {
        if r.tokens.is_empty() || r.seat >= e.stages()[0].seats() || e.pos(r.seat) != r.pos() || self.replies.iter().any(|q| q.seat == r.seat) {
            return Err(format!("seat {} does not hold the tokens before the reply, or is in use", r.seat));
        }
        self.tables = e.stages.iter().filter_map(|s| s.table()).collect();
        self.replies.push(r);
        Ok(())
    }

    pub fn replies(&self) -> &[Reply] {
        &self.replies
    }

    /// Take a reply out. Its seat holds all of its tokens but the last.
    pub fn end(&mut self, e: &mut Engine, seat: usize) -> Result<Reply, String> {
        let i = self.replies.iter().position(|r| r.seat == seat).ok_or_else(|| format!("no reply in seat {seat}"))?;
        let mut r = self.replies.remove(i);
        crate::log(|| format!("reply of seat {seat} ends: {:?}", r.counts));
        // what the head and the drafter still do for it nobody will look at
        self.head.take_if(|s| *s == seat);
        self.draft.take_if(|d| d.0 == seat);
        self.told.retain(|t| t.0 != seat);
        if let At::Out(f) = std::mem::replace(&mut r.at, At::Idle) {
            let mut s = parts(e, &self.tables).2;
            s.forget(Some(f.job));
            s.forget(f.guess.map(|g| g.1));
        }
        if let Some((pos, taps, n)) = r.taps.take() {
            e.seed(seat, pos, &taps, n)?;
        }
        e.truncate(seat, r.pos())?;
        Ok(r)
    }

    /// Go on until a window is checked; returns its seat and what came out. After an error no reply is left, and every seat holds what
    /// was checked before.
    pub fn step(&mut self, e: &mut Engine, choose: &mut Choose) -> Result<(usize, Outcome), String> {
        let r = self.go(e, choose);
        if r.is_err() {
            while let Some(r) = self.replies.first() {
                self.end(e, r.seat)?;
            }
            e.cancel.store(false, SeqCst);
        }
        r
    }

    fn go(&mut self, e: &mut Engine, choose: &mut Choose) -> Result<(usize, Outcome), String> {
        if self.replies.is_empty() {
            return Err("no reply is being written".into());
        }
        let tables = std::mem::take(&mut self.tables);
        let r = self.rounds(e, &tables, choose);
        self.tables = tables;
        r
    }

    fn rounds(&mut self, e: &mut Engine, tables: &[Table], choose: &mut Choose) -> Result<(usize, Outcome), String> {
        let shared = self.replies.len() > 1;
        for r in self.replies.iter_mut().filter(|r| matches!(r.at, At::Idle) && r.room > 0) {
            r.begin(&mut parts(e, tables).2, None, shared);
        }
        // since when there is nothing to run, and is it for want of a draft
        let mut waiting: Option<(Instant, bool)> = None;
        loop {
            self.look(&mut parts(e, tables).2, choose)?;
            let told = self.told.pop_front();
            let due = self.due();
            if told.is_some() || due.is_some() {
                if let Some((t, for_draft)) = waiting.take() {
                    *(if for_draft { &mut e.times.draft } else { &mut e.times.worker }) += t.elapsed().as_secs_f64();
                }
            }
            if let Some(t) = told {
                return Ok(t);
            }
            if e.cancel.load(SeqCst) {
                return Err(crate::remote::CANCELLED.into());
            }
            if let Some((i, guess)) = due {
                self.run(e, tables, i, guess, choose)?;
                continue;
            }
            let Some((t, _)) = waiting else {
                waiting = Some((Instant::now(), self.replies.iter().any(|r| matches!(r.at, At::Drafting))));
                e.stages.iter_mut().for_each(|s| s.rest());
                continue;
            };
            // nothing here has to do with anything but the worker
            if self.head.is_none() && self.draft.is_none() {
                let Some(f) = self.replies.iter_mut().find_map(|r| match &mut r.at {
                    At::Out(f) if matches!(f.job, Job::Sent(_)) => Some(f),
                    _ => None,
                }) else {
                    return Err("every reply is at its end".into());
                };
                if let (Job::Sent(w), true) = (&f.job, t.elapsed() > SPIN) {
                    f.job = Job::Done(parts(e, tables).2.answer(*w)?);
                }
            }
            std::hint::spin_loop();
        }
    }

    /// The next window for the trunk here: one that is to be checked, or else one that may be right, while the worker has the one before it.
    fn due(&self) -> Option<(usize, bool)> {
        let of = |guess: bool| {
            let is = move |r: &Reply| match &r.at {
                At::Out(f) if guess => matches!((&f.job, &f.guess), (Job::Sent(_), Some((_, Job::Due)))),
                At::Out(f) => matches!(f.job, Job::Due),
                _ => false,
            };
            self.replies.iter().enumerate().filter(|(_, r)| is(r)).min_by_key(|(_, r)| r.since).map(|(i, _)| (i, guess))
        };
        of(false).or_else(|| of(true))
    }

    /// Run a window through the layers here and send it on. What it was run for may have come to an end meanwhile.
    fn run(&mut self, e: &mut Engine, tables: &[Table], i: usize, guess: bool, choose: &mut Choose) -> Result<(), String> {
        let r = &mut self.replies[i];
        let (seat, pos, y) = (r.seat, r.pos(), r.tokens.last().copied());
        let At::Out(f) = &mut r.at else { return Err("no window is due".into()) };
        let (p0, ids) = match &mut f.guess {
            Some((g, job)) if guess => {
                *job = Job::Running;
                (pos + 1 + f.window.drafts.len(), tokens(None, &g.rows))
            }
            _ => {
                f.job = Job::Running;
                (pos, tokens(y, &f.window.drafts))
            }
        };
        if !guess {
            e.truncate(seat, pos)?;
        }
        crate::log(|| format!("window at {p0} of {} rows", ids.len()));
        let (h, pre) = e.enter(&ids)?;
        let run = Run { seat, p0, tokens: &ids };
        let mut failed = None;
        let (stages, _, mut side) = parts(e, tables);
        let o = run_stages(stages, run, &h, &pre, &mut || {
            if failed.is_none() {
                failed = self.look(&mut side, choose).err();
            }
        });
        if let Some(f) = failed {
            return Err(f);
        }
        let o = o?;
        crate::log(|| "  done".into());
        // a right guess has become the window to be checked
        let job = self.replies.iter_mut().find(|r| r.seat == seat).and_then(|r| match &mut r.at {
            At::Out(Flight { job: job @ Job::Running, .. }) => Some(job),
            At::Out(Flight { guess: Some((_, job @ Job::Running)), .. }) => Some(job),
            _ => None,
        });
        match (job, side.remote) {
            (Some(job), Some(m)) => {
                let w = m.send(run, &o.h, &o.pre)?;
                *job = Job::Sent(w);
                crate::log(|| format!("  sent {w}"));
            }
            (Some(job), None) => *job = Job::Done(o),
            (None, _) => crate::log(|| "  in vain".into()),
        }
        Ok(())
    }

    /// Take what the drafter, the worker and the output head have ready, and give them their next work. Never waits.
    fn look(&mut self, s: &mut Side, choose: &mut Choose) -> Result<(), String> {
        let shared = self.replies.len() > 1;
        if let (Some((seat, pos)), Some(d)) = (self.draft, s.drafter.as_mut()) {
            if let Some(b) = d.poll()? {
                crate::log(|| format!("drafted for seat {seat}"));
                self.draft = None;
                self.clock += 1;
                // a reply may have gone on meanwhile: these are no drafts for the positions that come next then, and if they were drawn, their numbers
                // have been used
                if let Some(r) = self.replies.iter_mut().find(|r| r.seat == seat && r.pos() == pos) {
                    r.drafted(block(b), s, shared);
                    r.since = self.clock;
                } else {
                    crate::log(|| "  too late".into());
                }
            }
        }
        for r in &mut self.replies {
            if let At::Out(Flight { job, .. }) = &mut r.at {
                if let Job::Sent(w) = *job {
                    if s.remote.as_mut().is_some_and(|m| m.ready(w)) {
                        *job = Job::Done(s.answer(w)?);
                    }
                }
            }
        }
        if let Some(seat) = self.head {
            if let Some(next) = s.top.poll()? {
                self.head = None;
                if let Some(i) = self.replies.iter().position(|r| r.seat == seat) {
                    self.check(i, &next, s, choose, shared)?;
                }
            }
        }
        if self.head.is_none() {
            // the oldest one, unless nobody has been told of the reply's last window yet
            let told = |seat| self.told.iter().any(|t| t.0 == seat);
            let r = self.replies.iter().filter(|r| matches!(&r.at, At::Out(f) if matches!(f.job, Job::Done(_))) && !told(r.seat)).min_by_key(|r| r.since);
            if let Some(Reply { seat, at: At::Out(Flight { job: Job::Done(o), .. }), .. }) = r {
                s.top.start(&o.x)?;
                self.head = Some(*seat);
            }
        }
        if let (None, Some(d)) = (self.draft, s.drafter.as_mut()) {
            if let Some(r) = self.replies.iter_mut().filter(|r| r.wish || r.taps.is_some()).min_by_key(|r| r.since) {
                if let Some((pos, taps, n)) = r.taps.take() {
                    draft::seed(d, r.seat, pos, &taps, n)?;
                }
                if std::mem::take(&mut r.wish) {
                    let (y, c, pos) = (*r.tokens.last().unwrap(), r.rounds.config, r.pos());
                    // a window alone, or a text whose drafts are often wrong, uses no more than the first ones; guesses use the others
                    let most = if shared || c.guess_rows == 0 || r.rounds.first_ok() < c.skip_below { c.max_drafts } else { BLOCK };
                    let draw = (r.temp > 0.0).then(|| (r.temp, std::array::from_fn(|i| uniform(r.seed, (pos + 1 + i) as u64, Stream::Draft))));
                    d.start(r.seat, pos, y, &s.host.embed(y)?, c.least(shared), most, draw)?;
                    self.draft = Some((r.seat, pos));
                    crate::log(|| format!("draft for seat {}", r.seat));
                }
            }
        }
        Ok(())
    }

    /// Check a window whose output the head has read, and begin the next round.
    fn check(&mut self, i: usize, next: &[Option<Top>], s: &mut Side, choose: &mut Choose, shared: bool) -> Result<(), String> {
        let r = &mut self.replies[i];
        let (pos, vocab) = (r.pos(), s.top.vocab());
        let At::Out(Flight { window, job: Job::Done(o), guess, block, .. }) = std::mem::replace(&mut r.at, At::Idle) else { return Err("no output to check".into()) };
        // a guess that nobody has begun with is none
        let (guess, ahead) = match guess {
            Some((g, job)) if !matches!(job, Job::Due) => (Some(g), Some(job)),
            _ => (None, None),
        };
        r.counts.guesses += guess.is_some() as usize;
        r.counts.drafts += window.drafts.len();
        let mut failed = None;
        let (tokens, counts, top, seat) = (&mut r.tokens, &mut r.counts, &*s.top, r.seat);
        let last = guess.as_ref().map(|g| g.rows[0].clone());
        let out = r.rounds.finish(&window, guess, r.seed, pos as u64 + 1, |row| {
            tokens.truncate(pos + 1);
            tokens.extend(window.drafts[..row].iter().map(|d| d.tok));
            let (asked, t0) = (Cell::new(false), Instant::now());
            let every = || {
                asked.set(true);
                all(top, row)
            };
            let p = choose(seat, &Next::Likely(next[row].as_ref(), &every, vocab), tokens).unwrap_or_else(|e| {
                failed = Some(e);
                Dist::point(0)
            });
            if asked.get() {
                counts.all += 1;
                counts.all_s += t0.elapsed().as_secs_f64();
            }
            if let Some(q) = window.drafts.get(row).or(last.as_ref()).and_then(|d| d.q.as_ref()) {
                counts.drawn += 1;
                counts.keeps += p.keeps(q);
                counts.best_keeps += p.prob(q.best());
            }
            p
        });
        r.tokens.truncate(pos + 1);
        if let Some(e) = failed {
            s.forget(ahead);
            return Err(e);
        }
        r.tokens.extend_from_slice(&out.tokens);
        r.room -= out.tokens.len().min(r.room);
        r.counts.windows += 1;
        r.counts.tokens += out.tokens.len();
        r.counts.accepted += out.accepted;
        r.counts.hits += out.guess_hit as usize;
        crate::log(|| format!("checked: {} tokens, guess {}", out.tokens.len(), if out.guess_hit { "right" } else { "wrong" }));
        r.taps = s.drafter.is_some().then(|| (pos, o.taps, out.keep_rows));
        let ahead = if out.guess_hit { ahead } else { s.forget(ahead); None };
        self.clock += 1;
        r.since = self.clock;
        if r.room > 0 {
            // the block goes on behind the guess, whose first token is the last one of the reply now
            let rest = block.map(|b| (b, window.drafts.len() + 1)).filter(|(b, n)| b.drafts.len() > *n).map(|(b, n)| Block { drafts: b.drafts[n..].to_vec(), conf: b.conf[n..].to_vec() });
            r.begin(s, ahead.map(|j| (j, rest)), shared);
            // its table rows are needed next, if they are not in a window already
            if matches!(r.at, At::Drafting) {
                s.tables.iter().try_for_each(|t| t.expect(s.host, &r.tokens))?;
            }
        } else {
            s.forget(ahead);
        }
        self.told.push_back((r.seat, out));
        Ok(())
    }
}

/// All logits of a row, for the few choices that need more than the likely tokens.
fn all(top: &ds_cuda::short::TopHead, row: usize) -> Result<Vec<f32>, String> {
    let t0 = Instant::now();
    let r = top.all(row);
    crate::log(|| format!("  all logits of row {row}: {:.3} ms", t0.elapsed().as_secs_f64() * 1e3));
    r
}

/// What the drafter gave, with the distributions that the drafts were drawn from, if they were.
fn block(b: ds_cuda::dspark::Draft) -> Block {
    let mut from = b.from.iter();
    // no token has a weight if the drafter's logits are no numbers: a wrong draft then, but no reason to end the engine
    let q = |f: &Vec<(u32, f32)>| f.iter().any(|x| x.1 > 0.0).then(|| Arc::new(Dist::from_pairs(f)));
    let drafts = b.tokens.iter().map(|&tok| Draft { tok, q: from.next().and_then(q) }).collect();
    Block { drafts, conf: b.conf }
}

fn tokens(y: Option<u32>, drafts: &[Draft]) -> Vec<u32> {
    y.into_iter().chain(drafts.iter().map(|d| d.tok)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_knows_what_its_drafts_were_drawn_from() {
        let b = ds_cuda::dspark::Draft { tokens: vec![7, 9], conf: vec![0.5, 0.25], from: Vec::new() };
        assert_eq!(block(b.clone()), Block { drafts: vec![Draft::certain(7), Draft::certain(9)], conf: vec![0.5, 0.25] });
        // a token with weight 0 is in no distribution
        let b = block(ds_cuda::dspark::Draft { from: vec![vec![(3, 0.0), (7, 16777216.0)], vec![(2, 1.0), (9, 3.0)]], ..b });
        let q = |i: usize| b.drafts[i].q.as_ref().unwrap().iter().collect::<Vec<_>>();
        assert_eq!((b.drafts[0].tok, q(0), b.drafts[1].tok, q(1)), (7, vec![(7, 1.0)], 9, vec![(2, 0.25), (9, 0.75)]));
        // and logits that are no numbers leave none
        let b = block(ds_cuda::dspark::Draft { tokens: vec![0], conf: vec![0.5], from: vec![vec![(u32::MAX, 0.0); 64]] });
        assert_eq!(b.drafts, [Draft::certain(0)]);
    }

    #[test]
    fn counts_add_up() {
        let c = Counts { windows: 1, tokens: 2, drafts: 3, accepted: 4, guesses: 5, hits: 6, drawn: 7, keeps: 0.5, best_keeps: 0.25, all: 8, all_s: 1.5, meanwhile: 9, on_cpu: [10, 11] };
        let mut sum = Counts::default();
        sum.add(&c);
        assert_eq!(sum, c);
        sum.add(&c);
        assert_eq!(sum, Counts { windows: 2, tokens: 4, drafts: 6, accepted: 8, guesses: 10, hits: 12, drawn: 14, keeps: 1.0, best_keeps: 0.5, all: 16, all_s: 3.0, meanwhile: 18, on_cpu: [20, 22] });
    }
}
