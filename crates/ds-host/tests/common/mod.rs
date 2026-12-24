//! A model without a network, and the text that a job has to get from it.
//!
//! The logits after a position are a hash of the seat's whole history, so a lost, repeated or foreign token changes the text. Replies come in
//! windows of one to four tokens. The model can fail, take a seat back only a short way, and be ahead of what it has told.
#![allow(dead_code)]

use ds_core::engine::{DoneReason, Event, Job, JobHandle, PromptUnit, TokenOut};
use ds_engine::write::{Choose, Counts, Next, Top};
use ds_host::{Model, Talk};
use ds_sample::rng::Xoshiro256StarStar as Rng;
use ds_sample::{Sampler, SamplerConfig};
use ds_spec::{check, Dist};
use ds_state::Unit;
use std::time::Duration;

pub const VOCAB: usize = 32;

pub fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x2545_F491_4F6C_DD1D);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn after(state: u64, u: &Unit) -> u64 {
    match u {
        Unit::Tok(t) => mix(state, *t as u64),
        Unit::Pic { key, idx } => key.to_bytes().iter().fold(mix(state, *idx as u64 + 1000), |s, &b| mix(s, b as u64)),
    }
}

pub fn logits(state: u64) -> Vec<f32> {
    (0..VOCAB).map(|v| (mix(state, v as u64) % 4000) as f32 / 250.0).collect()
}

#[derive(Clone, Debug)]
pub struct FakeCfg {
    pub seats: usize,
    pub context: usize,
    /// Positions that `cut` can take back.
    pub back: usize,
    /// Chance that a call fails.
    pub fail: f64,
    /// Sleep of every read, step of a read, and window.
    pub slow: Duration,
    /// A read takes so many steps (0: it is done at once), but for one of at most `quick` positions.
    pub steps: usize,
    pub quick: usize,
    /// A read would now and then rather begin anew.
    pub anew: bool,
    /// Every read is one block: it is never interrupted, and nothing of it is kept if it is given up.
    pub one_block: bool,
    pub seed: u64,
}

impl Default for FakeCfg {
    fn default() -> Self {
        FakeCfg { seats: 2, context: 4096, back: usize::MAX, fail: 0.0, slow: Duration::ZERO, steps: 0, quick: 0, anew: false, one_block: false, seed: 1 }
    }
}

struct Reply {
    seat: usize,
    tokens: Vec<u32>,
    room: usize,
    seed: u64,
}

/// A read that is under way: its seat, the conversation up to where it goes, and the steps that are left.
struct Going {
    seat: usize,
    units: Vec<Unit>,
    left: usize,
}

pub struct Fake {
    pub cfg: FakeCfg,
    going: Option<Going>,
    rng: Rng,
    /// What each seat holds: the state after every position. None: free.
    seats: Vec<Option<Vec<u64>>>,
    replies: Vec<Reply>,
    /// Tokens that are certain and that nobody has been told of.
    ahead: Option<(usize, Vec<u32>)>,
    /// Conversations that were closed.
    pub kept: Vec<Vec<Unit>>,
    /// Every read (seat, from, to), and every seat a window was written for.
    pub reads: Vec<(usize, usize, usize)>,
    pub windows: Vec<usize>,
    pub failures: usize,
    pub pauses: usize,
    pub given_up: usize,
    pub dead: bool,
}

impl Fake {
    pub fn new(cfg: FakeCfg) -> Fake {
        Fake { going: None, seats: vec![None; cfg.seats], rng: Rng::new(cfg.seed), replies: vec![], ahead: None, kept: vec![], reads: vec![], windows: vec![], failures: 0, pauses: 0, given_up: 0, dead: false, cfg }
    }

    fn fault(&mut self) -> Result<(), String> {
        std::thread::sleep(self.cfg.slow);
        if self.dead || self.rng.next_f64() < self.cfg.fail {
            self.failures += 1;
            return Err("fake: refused".into());
        }
        Ok(())
    }

    /// Nothing may be done to a seat in which a read is under way.
    fn alone(&self, seat: usize) {
        assert!(self.going.as_ref().is_none_or(|g| g.seat != seat), "bug: a read is under way in seat {seat}");
    }

    fn enter(&mut self, seat: usize, units: &[Unit]) -> Vec<f32> {
        let s = self.seats[seat].as_mut().unwrap();
        units[s.len()..].iter().for_each(|u| s.push(after(s.last().copied().unwrap_or(0), u)));
        logits(*s.last().unwrap())
    }

    fn feed(&mut self, seat: usize, ids: &[u32]) {
        self.alone(seat);
        let s = self.seats[seat].as_mut().expect("bug: a free seat is fed");
        for &id in ids {
            s.push(after(s.last().copied().unwrap_or(0), &Unit::Tok(id)));
        }
        assert!(s.len() <= self.cfg.context, "bug: past the context");
    }

    /// A window of reply `i`.
    fn window(&mut self, i: usize, choose: &mut Choose) -> Result<(usize, Vec<u32>), String> {
        let n = (1 + self.rng.next_u64() as usize % 4).min(self.replies[i].room);
        assert!(n > 0, "bug: a reply at its end is written on");
        let (seat, mut out) = (self.replies[i].seat, Vec::new());
        for _ in 0..n {
            let last = *self.replies[i].tokens.last().unwrap();
            self.feed(seat, &[last]);
            let l = logits(*self.seats[seat].as_ref().unwrap().last().unwrap());
            let r = &mut self.replies[i];
            // the likely tokens, or all
            let mut best: Vec<(u32, f32)> = l.iter().enumerate().filter(|x| *x.1 > 3.0).map(|(i, &l)| (i as u32, l)).collect();
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let rest = l.iter().filter(|&&x| x <= 3.0).map(|&x| ((x - best[0].1) as f64).exp()).sum();
            let top = Top { best, limit: 3.0, rest };
            let whole = || Ok(l.clone());
            let next = if self.rng.next_u64() % 2 == 0 { Next::All(&l) } else { Next::Likely(Some(&top), &whole, VOCAB) };
            let d = match choose(seat, &next, &r.tokens) {
                Ok(d) => d,
                Err(e) => {
                    self.replies.clear();
                    return Err(e);
                }
            };
            let id = check(&d, None, r.seed, r.tokens.len() as u64);
            r.tokens.push(id);
            r.room -= 1;
            out.push(id);
        }
        self.windows.push(seat);
        Ok((seat, out))
    }

    pub fn free(&self) -> usize {
        self.seats.iter().filter(|s| s.is_none()).count()
    }
}

impl Model for Fake {
    fn seats(&self) -> usize {
        self.cfg.seats
    }
    fn context(&self) -> usize {
        self.cfg.context
    }
    fn open(&mut self, talk: Talk) -> Result<(usize, usize), String> {
        let units = talk.units;
        assert!(units.len() == talk.ids.len() && units.iter().zip(talk.ids).all(|(u, i)| matches!(u, Unit::Pic { .. }) || *u == Unit::Tok(*i)));
        assert!(!units.is_empty() && units.len() < self.cfg.context);
        let seat = self.seats.iter().position(Option::is_none).expect("bug: no seat is free");
        self.fault()?;
        let same = |k: &Vec<Unit>| k.iter().zip(units).take_while(|(a, b)| a == b).count();
        // it goes on a few positions before the end of what it has kept
        let best = self.kept.iter().map(same).max().unwrap_or(0).saturating_sub(self.rng.next_u64() as usize % 3).min(units.len() - 1);
        let mut s = 0;
        self.seats[seat] = Some(units[..best].iter().map(|u| { s = after(s, u); s }).collect());
        Ok((seat, best))
    }
    fn read(&mut self, seat: usize, talk: Talk, to: usize) -> Result<Option<Vec<f32>>, String> {
        let units = talk.units;
        let at = self.held(seat);
        self.alone(seat);
        assert!(at < to && to <= units.len(), "bug: read from {at} to {to} of {}", units.len());
        assert!(self.replies.iter().all(|r| r.seat != seat), "bug: read in a seat that is written in");
        assert!(self.going.is_none() || units.len() - at <= self.cfg.quick, "bug: two long reads at a time");
        if let Err(e) = self.fault() {
            self.seats[seat] = None;
            return Err(e);
        }
        self.reads.push((seat, at, to));
        if self.cfg.steps > 0 && units.len() - at > self.cfg.quick {
            self.going = Some(Going { seat, units: units[..to].to_vec(), left: self.cfg.steps });
            return Ok(None);
        }
        Ok(Some(self.enter(seat, &units[..to])))
    }
    fn read_on(&mut self, _: Duration) -> Result<Option<Vec<f32>>, String> {
        let mut g = self.going.take().expect("bug: no read is under way");
        if let Err(e) = self.fault() {
            self.seats[g.seat] = None;
            return Err(e);
        }
        g.left -= 1;
        if g.left > 0 {
            self.going = Some(g);
            return Ok(None);
        }
        Ok(Some(self.enter(g.seat, &g.units)))
    }
    fn read_reached(&self) -> usize {
        let g = self.going.as_ref().expect("bug: no read is under way");
        let (from, n) = (self.held(g.seat), g.units.len());
        from + (n - from) * (self.cfg.steps - g.left) / self.cfg.steps
    }
    fn read_pause(&mut self) -> Result<Option<usize>, String> {
        let at = self.read_reached();
        let g = self.going.as_ref().unwrap();
        if self.cfg.one_block || self.rng.next_u64() % 2 == 0 || at == self.held(g.seat) {
            return Ok(None);
        }
        let g = self.going.take().unwrap();
        if let Err(e) = self.fault() {
            self.seats[g.seat] = None;
            return Err(e);
        }
        self.enter(g.seat, &g.units[..at]);
        self.pauses += 1;
        Ok(Some(at))
    }
    fn read_anew(&self) -> bool {
        self.cfg.anew && self.going.as_ref().is_some_and(|g| g.left % 3 == 1)
    }
    fn read_begun(&self) -> Option<(usize, f64)> {
        let g = self.going.as_ref().expect("bug: no read is under way");
        (self.cfg.one_block && self.held(g.seat) == 0).then(|| (g.units.len(), (self.cfg.steps - g.left) as f64 / self.cfg.steps as f64))
    }
    fn read_stop(&mut self) -> Result<(), String> {
        self.given_up += 1;
        // what was read is kept
        let read = self.read_reached();
        let g = self.going.take().unwrap();
        self.kept.push(g.units[..if self.cfg.one_block { self.held(g.seat) } else { read }].to_vec());
        self.seats[g.seat] = None;
        Ok(())
    }
    fn quick(&self, seat: usize, talk: Talk) -> bool {
        self.alone(seat);
        talk.units.len() - self.held(seat) <= self.cfg.quick
    }
    fn write(&mut self, seat: usize, tokens: Vec<u32>, room: usize, sampling: &SamplerConfig) -> Result<(), String> {
        assert!(room > 0 && self.held(seat) + 1 == tokens.len(), "bug: {} tokens, the seat holds {}", tokens.len(), self.held(seat));
        assert!(self.replies.iter().all(|r| r.seat != seat));
        self.fault()?;
        self.replies.push(Reply { seat, tokens, room, seed: sampling.seed });
        Ok(())
    }
    fn step(&mut self, choose: &mut Choose) -> Result<(usize, Vec<u32>), String> {
        assert!(!self.replies.is_empty(), "bug: nothing to write");
        if let Err(e) = self.fault() {
            self.replies.clear();
            self.ahead = None;
            return Err(e);
        }
        if let Some(a) = self.ahead.take() {
            return Ok(a);
        }
        let i = self.rng.next_u64() as usize % self.replies.len();
        let out = self.window(i, choose);
        if out.is_ok() && self.replies.len() > 1 && self.rng.next_u64() % 3 == 0 {
            let j = (i + 1) % self.replies.len();
            self.ahead = Some(self.window(j, choose)?);
        }
        out
    }
    fn stop(&mut self, seat: usize) -> Result<Counts, String> {
        let i = self.replies.iter().position(|r| r.seat == seat).ok_or("bug: nothing is written there")?;
        let r = self.replies.remove(i);
        self.ahead.take_if(|a| a.0 == seat);
        assert_eq!(self.held(seat) + 1, r.tokens.len());
        Ok(Counts { tokens: r.tokens.len(), ..Default::default() })
    }
    fn held(&self, seat: usize) -> usize {
        self.seats[seat].as_ref().expect("bug: a free seat").len()
    }
    fn cut(&mut self, seat: usize, n: usize) -> Result<bool, String> {
        self.alone(seat);
        assert!(self.replies.iter().all(|r| r.seat != seat), "bug: cut while it is written in");
        let back = self.cfg.back;
        let s = self.seats[seat].as_mut().unwrap();
        assert!(n <= s.len(), "bug: cut to more than there is");
        let can = s.len() - n <= back;
        if can {
            s.truncate(n);
        }
        Ok(can)
    }
    fn told(&mut self, seat: usize, last: u32, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.fault()?;
        if ids.iter().any(|&i| i as usize >= VOCAB) {
            return Err("outside the vocabulary".into());
        }
        let mut fed = last;
        Ok(ids
            .iter()
            .map(|&id| {
                self.feed(seat, &[fed]);
                fed = id;
                logprob(*self.seats[seat].as_ref().unwrap().last().unwrap(), id)
            })
            .collect())
    }
    fn close(&mut self, seat: usize, units: &[Unit]) -> Result<(), String> {
        self.alone(seat);
        let mut s = 0;
        let want: Vec<u64> = units.iter().map(|u| { s = after(s, u); s }).collect();
        assert!(self.seats[seat].as_deref() == Some(&want[..]), "bug: the seat holds something else than it is said to");
        assert!(self.replies.iter().all(|r| r.seat != seat));
        self.fault()?;
        self.seats[seat] = None;
        self.kept.push(units.to_vec());
        Ok(())
    }
    fn give_up(&mut self, seat: usize) -> Result<(), String> {
        self.alone(seat);
        assert!(self.seats[seat].is_some());
        self.seats[seat] = None;
        Ok(())
    }
    fn dead(&self) -> bool {
        self.dead
    }
}

fn logprob(state: u64, id: u32) -> f32 {
    let l = logits(state);
    let z: f64 = l.iter().map(|&x| (x as f64).exp()).sum();
    (l[id as usize] as f64 - z.ln()) as f32
}

pub fn job(prompt: impl IntoIterator<Item = u32>, max_tokens: u32) -> Job {
    Job { prompt: prompt.into_iter().map(PromptUnit::Tok).collect(), pictures: Vec::new(), sampling: SamplerConfig::greedy(), max_tokens, stop_ids: Vec::new(), top_logprobs: 0 }
}

/// The reply that a job gets alone, with `fixed[k]` forced as token `k`. (Prompts of tokens only.)
pub fn expected(job: &Job, fixed: &[Option<u32>], context: usize) -> (Vec<(u32, f32)>, DoneReason) {
    let mut ids: Vec<u32> = job.prompt.iter().map(|u| if let PromptUnit::Tok(t) = u { *t } else { panic!("a picture") }).collect();
    let n = ids.len();
    let mut s = ids.iter().fold(0, |s, &t| after(s, &Unit::Tok(t)));
    let mut sampler = Sampler::new(job.sampling.clone()).unwrap();
    let mut out = Vec::new();
    if job.max_tokens == 0 {
        return (out, DoneReason::MaxTokens);
    }
    loop {
        let id = fixed.get(ids.len() - n).copied().flatten().unwrap_or_else(|| {
            let d = Dist::from_logits(&mut sampler, &logits(s), &ids[n..]).unwrap();
            check(&d, None, job.sampling.seed, ids.len() as u64)
        });
        out.push((id, logprob(s, id)));
        ids.push(id);
        if job.stop_ids.contains(&id) {
            return (out, DoneReason::Stop);
        }
        if out.len() >= job.max_tokens as usize {
            return (out, DoneReason::MaxTokens);
        }
        if ids.len() >= context {
            return (out, DoneReason::ContextFull);
        }
        s = after(s, &Unit::Tok(id));
    }
}

pub fn matches(got: &[TokenOut], want: &[(u32, f32)]) -> bool {
    got.len() <= want.len() && got.iter().zip(want).all(|(g, w)| g.id == w.0 && (g.logprob - w.1).abs() < 1e-3)
}

pub fn ids(t: &[TokenOut]) -> Vec<u32> {
    t.iter().map(|t| t.id).collect()
}

/// What a client has seen of its job.
#[derive(Default)]
pub struct Seen {
    pub got: Vec<TokenOut>,
    pub reading: Vec<(u32, u32)>,
    /// Forces that the engine has not answered yet: everything until then is void.
    pub open: Vec<u32>,
    pub last: Option<Event>,
}

impl Seen {
    /// Take what has come; true once the job has ended and no force is open.
    pub fn take(&mut self, h: &JobHandle) -> bool {
        while let Ok(e) = h.events.try_recv() {
            match e {
                Event::Rewound { after } => {
                    assert_eq!(self.open.remove(0), after);
                    self.last = None;
                }
                Event::Failed(why) => {
                    self.open.clear();
                    self.last = Some(Event::Failed(why));
                }
                _ if !self.open.is_empty() => {}
                Event::Token(t) => {
                    assert!(self.last.is_none(), "a token after the end");
                    self.got.push(t);
                }
                Event::Reading { done, reused, .. } => self.reading.push((done, reused)),
                e => self.last = Some(e),
            }
        }
        self.open.is_empty() && self.last.is_some()
    }
}
