//! The flow of ds-engine/src/write.rs for a single reply, event by event: the trunk's layers here work on one window, the worker on the one before it, and the head, the
//! check and the drafter beside both. The rules are the engine's own ([`Rounds`]).

use crate::chances::{Place, B};
use crate::seen::Seen;
use crate::times::Times;
use ds_sample::rng::Xoshiro256StarStar;
use ds_spec::*;

/// A block of drafts after the token at position `at`, or what is left of it. The draft of position n is the token 8 n if it stands, else 8 n + 1 .. 7.
#[derive(Clone, Debug)]
struct Drafted {
    at: usize,
    b: Block,
}

impl Drafted {
    /// Without its first `n` drafts.
    fn from(&self, n: usize) -> Option<Drafted> {
        (self.b.drafts.len() > n).then(|| Drafted { at: self.at, b: Block { drafts: self.b.drafts[n..].to_vec(), conf: self.b.conf[n..].to_vec() } })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Job {
    Due,
    Running,
    /// When its answer comes.
    Sent(f64),
    Done,
}

/// A window run ahead, and where the block began that it is from.
#[derive(Clone, Debug)]
struct Ahead {
    g: Guess,
    of: usize,
    job: Job,
}

struct Flight {
    window: Window,
    /// Where the block began that its drafts are from.
    of: usize,
    job: Job,
    block: Option<Drafted>,
    guess: Option<Ahead>,
    settled: bool,
}

enum At {
    Drafting,
    Out(Flight),
}

/// What the trunk here does.
struct Run {
    /// Work left, as if nothing ran beside it.
    left: f64,
    rows: usize,
    /// The layers are done, and the window is handed over: [`Job::Sent`] then.
    sends: Option<Job>,
}

struct Sim<'a> {
    t: &'a Times,
    text: &'a [Place],
    rng: Xoshiro256StarStar,
    now: f64,
    /// Of the last token.
    pos: usize,
    room: usize,
    rounds: Rounds,
    at: At,
    wish: bool,
    trunk: Option<Run>,
    /// The trunk, and the worker, can begin with a window from now on.
    free: f64,
    worker: f64,
    /// Work left, and the position drafted after.
    draft: Option<(f64, usize)>,
    /// When the head has read the output that it was given.
    head: Option<f64>,
    seen: Seen,
}

impl<'a> Sim<'a> {
    fn u(&mut self) -> f64 {
        (self.rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn case(&mut self, v: &[f64]) -> f64 {
        v[(self.u() * v.len() as f64) as usize]
    }

    /// The block that the drafter makes now after the token at `p`.
    fn block(&mut self, p: usize) -> Drafted {
        let place = &self.text[p];
        // the drafts under way behind that token, and where their blocks began
        let mut under: Vec<(u32, usize)> = Vec::new();
        if let At::Out(f) = &self.at {
            under.extend(f.window.drafts.iter().map(|d| (d.tok, f.of)));
            under.extend(f.guess.iter().filter(|a| a.job != Job::Due).flat_map(|a| a.g.rows.iter().map(|d| (d.tok, a.of))));
        }
        let c = self.rounds.config;
        let few = c.guess_rows == 0 || self.rounds.first_ok() < c.skip_below;
        let (mut wrong, mut b) = (None, Block::default());
        for i in 0..if few { c.max_drafts.min(B) } else { B } {
            let conf = wrong.map_or(place.conf[i], |w: usize| place.off[w][i]);
            if conf < c.least(false) {
                break;
            }
            let n = 8 * (p + 1 + i) as u32;
            let u = self.u() as f32;
            let tok = match under.get(i) {
                _ if wrong.is_some() => n + 7,
                Some(&(tok, of)) => if u < place.same.get(p - of).map_or(0.0, |s| s[i]) { tok } else { n + 6 },
                None => if u < place.keep[i] { n } else { n + 1 + (p % 5) as u32 },
            };
            if tok != n {
                wrong = wrong.or(Some(i));
            }
            b.drafts.push(Draft::certain(tok));
            b.conf.push(conf);
        }
        Drafted { at: p, b }
    }

    /// As `Reply::begin`. `ahead`: the right guess, and the rest of its block.
    fn begin(&mut self, ahead: Option<(Ahead, Option<Drafted>)>) {
        let plan = self.rounds.begin(self.room, false);
        let out = |window, of, job, block| At::Out(Flight { window, of, job, block, guess: None, settled: false });
        self.at = match (plan.ahead, ahead) {
            (Some(w), Some((a, rest))) => out(w, a.of, a.job, rest),
            _ if plan.draft => At::Drafting,
            _ => out(Window::default(), self.pos, Job::Due, None),
        };
        self.wish = true;
        if !self.rounds.config.solo {
            self.guess();
        }
    }

    fn guess(&mut self) {
        let At::Out(f) = &mut self.at else { return };
        if !f.settled {
            f.guess = f.block.as_ref().and_then(|d| Some(Ahead { g: self.rounds.guess(&f.window, &d.b, self.room, false)?, of: d.at, job: Job::Due }));
            f.settled = f.guess.is_some();
        }
    }

    /// As `Reply::drafted`.
    fn drafted(&mut self, d: Drafted) {
        match &mut self.at {
            At::Drafting => {
                let window = self.rounds.window(&d.b, self.room, false);
                self.at = At::Out(Flight { window, of: d.at, job: Job::Due, block: Some(d), guess: None, settled: false });
                self.free = self.free.max(self.now + 0.02);
            }
            At::Out(f) => {
                if f.guess.as_ref().is_some_and(|a| a.job == Job::Due) {
                    (f.guess, f.settled) = (None, false);
                }
                let mut under = f.window.drafts.iter().chain(f.guess.iter().flat_map(|a| &a.g.rows)).enumerate();
                if under.all(|(i, x)| d.b.drafts.get(i).is_some_and(|y| y.tok == x.tok)) {
                    f.block = Some(d);
                }
            }
        }
        self.guess();
        if let At::Out(f) = &mut self.at {
            f.settled = true;
        }
    }

    /// As `Writer::check`.
    fn check(&mut self) {
        let At::Out(f) = std::mem::replace(&mut self.at, At::Drafting) else { unreachable!() };
        let guess = f.guess.filter(|a| a.job != Job::Due);
        let p = self.pos;
        let out = self.rounds.finish(&f.window, guess.as_ref().map(|a| a.g.clone()), 0, 0, |i| Dist::point(8 * (p + 1 + i) as u32));
        self.pos += out.tokens.len();
        self.room -= out.tokens.len().min(self.room);
        self.seen.round(self.now, out.tokens.len(), out.guess_hit);
        self.free = self.free.max(self.now + self.t.start);
        if self.room == 0 {
            return;
        }
        if let Some(a) = guess.filter(|_| out.guess_hit) {
            let rest = f.block.and_then(|b| b.from(f.window.drafts.len() + 1));
            return self.begin(Some((a, rest)));
        }
        self.begin(None);
    }

    /// As `Writer::look`: what is there now, and the next work for the head and the drafter.
    fn look(&mut self) {
        if let Some((left, p)) = self.draft {
            if left <= 1e-9 {
                self.draft = None;
                if p == self.pos {
                    let d = self.block(p);
                    self.drafted(d);
                }
            }
        }
        let now = self.now;
        if let At::Out(f) = &mut self.at {
            if matches!(f.job, Job::Sent(t) if t <= now) {
                f.job = Job::Done;
            }
        }
        if self.head.is_some_and(|t| t <= now) {
            self.head = None;
            self.check();
        }
        if self.head.is_none() && matches!(&self.at, At::Out(f) if f.job == Job::Done) {
            let all = if self.u() < self.t.all[0] { self.t.all[1] } else { 0.0 };
            self.head = Some(now + self.t.check + all);
        }
        if self.draft.is_none() && self.wish {
            self.wish = false;
            self.draft = Some((self.t.seed + self.t.draft, self.pos));
        }
    }

    /// As `Writer::due`: the next window for the trunk begins, if there is one.
    fn run(&mut self) {
        let At::Out(f) = &mut self.at else { return };
        let rows = match (f.job, &mut f.guess) {
            (Job::Due, _) => {
                f.job = Job::Running;
                1 + f.window.drafts.len()
            }
            (Job::Sent(..), Some(a)) if a.job == Job::Due => {
                a.job = Job::Running;
                a.g.rows.len()
            }
            _ => return,
        };
        let left = self.case(&self.t.here[rows - 1]);
        self.trunk = Some(Run { left, rows, sends: None });
    }

    /// The trunk's layers here are done, or the window is on its way.
    fn ran(&mut self) {
        let (r, t) = (self.trunk.take().unwrap(), self.t);
        let mut wanted = None;
        if let At::Out(f) = &mut self.at {
            wanted = std::iter::once(&mut f.job).chain(f.guess.iter_mut().map(|a| &mut a.job)).find(|j| **j == Job::Running);
        }
        match (r.sends, wanted) {
            (Some(sent), job) => {
                job.map(|j| *j = sent);
                self.free = self.now + 0.015;
            }
            // nobody waits for it any more
            (None, None) => self.free = self.free.max(self.now + 0.03),
            (None, Some(_)) => {
                let way = 0.5 * t.link[r.rows - 1];
                let end = self.worker.max(self.now + way) + self.case(&t.there[r.rows - 1]);
                self.worker = end + t.turn;
                self.trunk = Some(Run { left: t.send, sends: Some(Job::Sent(end + way)), ..r });
            }
        }
    }

    /// Go on to the next event.
    fn step(&mut self) {
        let mut next = f64::INFINITY;
        if self.trunk.is_none() && self.free <= self.now + 1e-9 {
            self.run();
        }
        // how fast the trunk and the drafter go now
        let (mut trunk, mut drafter) = (1.0, 1.0);
        if let (Some(r), Some(_)) = (self.trunk.as_ref().filter(|r| r.sends.is_none()), &self.draft) {
            (trunk, drafter) = (1.0 - self.t.slow[r.rows - 1], 1.0 / self.t.beside);
        }
        let now = self.now;
        let mut at = |t: f64| next = next.min(t);
        match &self.trunk {
            Some(r) => at(now + r.left / trunk),
            None if self.free > now => at(self.free),
            None => {}
        }
        self.draft.iter().for_each(|d| at(now + d.0 / drafter));
        self.head.iter().for_each(|t| at(*t));
        if let At::Out(Flight { job: Job::Sent(t), .. }) = &self.at {
            at(*t);
        }
        assert!(next.is_finite(), "nothing goes on");
        let d = (next - now).max(0.0);
        self.now = next;
        self.draft.iter_mut().for_each(|x| x.0 -= d * drafter);
        if let Some(r) = &mut self.trunk {
            r.left -= d * trunk;
            if r.left <= 1e-9 {
                self.ran();
            }
        }
    }
}

/// `seeds` times every reply, each time with other draws.
pub fn simulate(t: &Times, replies: &[Vec<Place>], config: Config, seeds: u64) -> Seen {
    let mut all = Seen::default();
    for (i, text) in (0..seeds).flat_map(|s| replies.iter().enumerate().map(move |(i, r)| (1 + 1000 * s + i as u64, r))) {
        let mut s = Sim {
            t, text, rng: Xoshiro256StarStar::new(i), now: 0.0, pos: 0, room: text.len().saturating_sub(B + 1), rounds: Rounds::new(config), at: At::Drafting, wish: false, trunk: None, free: 0.0,
            worker: 0.0, draft: None, head: None, seen: Seen::default(),
        };
        s.begin(None);
        while s.room > 0 {
            s.look();
            if s.room > 0 {
                s.step();
            }
        }
        s.seen.end(0.0);
        all.add(&s.seen);
    }
    all
}
