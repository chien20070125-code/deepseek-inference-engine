//! A backend without a model, for tests. The logits after a position are a hash of the whole history of the
//! seat, so a lost, repeated or foreign row changes the text. The history is kept in two parts, as in a real
//! engine: KV rows (checked through the pages) and a running state (checked through the restore points). It
//! can be slow, fail (leaving the named seats garbled), die, take rows back only a short way, and draft.

use crate::backend::{Backend, BackendError, Fed, Lane, Limits, Load, Row};
use ds_sample::rng::Xoshiro256StarStar as Rng;
use ds_state::page::fake::{row_hashes, FakeBlob, FakePage};
use ds_state::{Blob, KvPage, Point, PointKind};
use std::sync::Arc;
use std::time::Duration;

fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x2545_F491_4F6C_DD1D);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn value(row: &Row) -> u64 {
    match row {
        Row::Tok(t) => *t as u64,
        Row::Pic { picture, idx, tok, .. } => {
            let px = picture.rgb.iter().fold(mix(picture.w as u64, picture.h as u64), |a, &b| mix(a, b as u64));
            mix(px, (*idx as u64) << 32 | *tok as u64)
        }
    }
}

/// The fake model over one history: also what a test computes its expected text with.
#[derive(Clone, Default)]
pub struct Model {
    /// Per position: (state after it, checksum of the KV rows up to it).
    rows: Vec<(u64, u64)>,
    /// The running state the next position starts from.
    state: u64,
}

impl Model {
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    fn kv_sum(&self) -> u64 {
        self.rows.last().map_or(1, |r| r.1)
    }
    pub fn push(&mut self, row: &Row) {
        self.state = mix(mix(self.state, value(row)), self.rows.len() as u64);
        self.rows.push((self.state, mix(self.kv_sum(), self.state)));
    }
    /// Next-token logits after the last position.
    pub fn logits(&self, vocab: usize) -> Vec<f32> {
        let h = mix(self.state, self.kv_sum());
        (0..vocab).map(|v| (mix(h, v as u64) % 4000) as f32 / 1000.0).collect()
    }
    fn cut(&mut self, n: usize) {
        self.rows.truncate(n);
        self.state = self.rows.last().map_or(0, |r| r.0);
    }
    fn garble(&mut self, rng: &mut Rng) {
        self.state = rng.next_u64();
        self.rows.truncate(self.rows.len() / 2);
        self.rows.push((rng.next_u64(), rng.next_u64()));
    }
}

#[derive(Clone, Debug)]
pub struct FakeCfg {
    pub limits: Limits,
    pub vocab: usize,
    /// Rows `truncate` can take back exactly; further and the seat starts over.
    pub take_back: usize,
    /// Chance that a call fails.
    pub fail: f64,
    /// Chance that a call kills the backend.
    pub die: f64,
    pub draft: bool,
    /// Sleep of every `feed`.
    pub slow: Duration,
    pub seed: u64,
}

impl Default for FakeCfg {
    fn default() -> Self {
        FakeCfg {
            limits: Limits { seats: 2, lanes: 2, window: 2, slice: 16, context: 4096 },
            vocab: 32,
            take_back: usize::MAX,
            fail: 0.0,
            die: 0.0,
            draft: false,
            slow: Duration::ZERO,
            seed: 1,
        }
    }
}

pub struct Fake {
    pub cfg: FakeCfg,
    seats: Vec<Model>,
    rng: Rng,
    dead: bool,
    /// Every `feed` call: (seat, position, rows) per lane.
    pub feeds: Vec<Vec<(usize, usize, usize)>>,
    /// Calls that failed on purpose.
    pub failures: u64,
}

fn err(what: impl Into<String>) -> BackendError {
    BackendError { what: what.into(), dead: false }
}

impl Fake {
    pub fn new(cfg: FakeCfg) -> Fake {
        Fake { seats: vec![Model::default(); cfg.limits.seats], rng: Rng::new(cfg.seed), dead: false, feeds: Vec::new(), failures: 0, cfg }
    }

    /// Rows computed so far.
    pub fn rows(&self) -> usize {
        self.feeds.iter().flatten().map(|l| l.2).sum()
    }

    fn fault(&mut self, seats: &[usize]) -> Result<(), BackendError> {
        if !self.dead && self.rng.next_f64() < self.cfg.die {
            self.dead = true;
        }
        if self.dead {
            return Err(BackendError { what: "fake: dead".into(), dead: true });
        }
        if self.rng.next_f64() < self.cfg.fail {
            for &s in seats {
                self.seats[s].garble(&mut self.rng);
            }
            self.failures += 1;
            return Err(err("fake: refused"));
        }
        Ok(())
    }
}

impl Backend for Fake {
    fn limits(&self) -> Limits {
        self.cfg.limits
    }

    fn restore(&mut self, seat: usize, load: Load<'_>) -> Result<(), BackendError> {
        self.fault(&[seat])?;
        let m = &mut self.seats[seat];
        if load.keep > load.pos || load.keep > m.len() {
            return Err(err(format!("bug: keep {} of {} held, pos {}", load.keep, m.len(), load.pos)));
        }
        m.cut(load.keep);
        let mut at = 0;
        for run in load.runs {
            if run.from != at || run.page.rows() != run.to - run.from {
                return Err(err("bug: the KV runs have a gap"));
            }
            let states = row_hashes(run.page.as_ref());
            for p in run.from.max(load.keep)..run.to.min(load.pos) {
                let state = states[p - run.from];
                m.rows.push((state, mix(m.kv_sum(), state)));
            }
            at = run.to;
        }
        if m.len() != load.pos {
            return Err(err(format!("bug: {} rows for position {}", m.len(), load.pos)));
        }
        m.state = 0;
        if let Some(blob) = load.point {
            let mut b = Vec::new();
            blob.encode(&mut b);
            let word = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().expect("16 bytes"));
            if word(0) != load.pos as u64 {
                return Err(err(format!("bug: point of position {} at {}", word(0), load.pos)));
            }
            m.state = word(8);
        } else if load.pos != 0 {
            return Err(err("bug: no point"));
        }
        Ok(())
    }

    fn feed(&mut self, lanes: &[Lane]) -> Result<Vec<Fed>, BackendError> {
        let named: Vec<usize> = lanes.iter().map(|l| l.seat).collect();
        self.fault(&named)?;
        if !self.cfg.slow.is_zero() {
            std::thread::sleep(self.cfg.slow);
        }
        let l = self.cfg.limits;
        let total: usize = lanes.iter().map(|x| x.rows.len()).sum();
        let too_big = if lanes.len() == 1 { total > l.window.max(l.slice) } else { total > l.window };
        if lanes.is_empty() || lanes.len() > l.lanes || too_big || (lanes.len() > 1 && named[0] == named[1]) {
            return Err(err(format!("bug: {} lanes, {total} rows", lanes.len())));
        }
        self.feeds.push(lanes.iter().map(|x| (x.seat, x.at, x.rows.len())).collect());
        let mut out = Vec::new();
        for lane in lanes {
            let m = &mut self.seats[lane.seat];
            if m.len() != lane.at || lane.at + lane.rows.len() > l.context {
                return Err(err(format!("bug: rows at {} of a seat at {}", lane.at, m.len())));
            }
            let mut fed = Fed { logits: Vec::new(), points: Vec::new() };
            let mut wanted = lane.points.iter().peekable();
            for (i, row) in lane.rows.iter().enumerate() {
                m.push(row);
                if i >= lane.logits_from {
                    fed.logits.push(m.logits(self.cfg.vocab));
                }
                if wanted.next_if(|&&p| p == m.len()).is_some() {
                    fed.points.push((m.len(), point(m, PointKind::M)));
                }
            }
            if wanted.next().is_some() {
                return Err(err("bug: a point outside the lane"));
            }
            out.push(fed);
        }
        Ok(out)
    }

    fn truncate(&mut self, seat: usize, n: usize) -> Result<usize, BackendError> {
        self.fault(&[seat])?;
        let m = &mut self.seats[seat];
        if m.len() > n {
            let back = m.len() - n;
            m.cut(if back > self.cfg.take_back { 0 } else { n });
        }
        Ok(m.len().min(n))
    }

    fn kv(&mut self, seat: usize, from: usize, to: usize) -> Result<Arc<dyn KvPage>, BackendError> {
        self.fault(&[seat])?;
        let rows = self.seats[seat].rows.get(from..to).ok_or_else(|| err("bug: KV rows the seat does not hold"))?;
        Ok(Arc::new(FakePage { row_bytes: 8, data: rows.iter().flat_map(|r| r.0.to_le_bytes()).collect() }))
    }

    fn save(&mut self, seat: usize) -> Result<Point, BackendError> {
        self.fault(&[seat])?;
        Ok(point(&self.seats[seat], PointKind::F))
    }

    fn draft(&mut self, seat: usize, last: u32, max: usize) -> Vec<u32> {
        if !self.cfg.draft || self.dead {
            return Vec::new();
        }
        // mostly the greedy continuation, so that some guesses are accepted and some are not
        let mut m = self.seats[seat].clone();
        let mut next = last;
        let mut out = Vec::new();
        for _ in 0..self.rng.next_u64() % (max as u64 + 1) {
            m.push(&Row::Tok(next));
            next = ds_sample::argmax(&m.logits(self.cfg.vocab)).unwrap_or(0) as u32;
            if self.rng.next_f64() < 0.3 {
                next = (self.rng.next_u64() % self.cfg.vocab as u64) as u32;
            }
            out.push(next);
        }
        out
    }
}

fn point(m: &Model, kind: PointKind) -> Point {
    let blob: Arc<dyn Blob> = Arc::new(FakeBlob([(m.len() as u64).to_le_bytes(), m.state.to_le_bytes()].concat()));
    Point { kind, page: blob }
}
