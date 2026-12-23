//! The check of one row: a drafted token against the model's own distribution.
//!
//! `p` is what plain sampling would draw from, `q` what the draft was drawn from. The draft is kept with probability
//! `min(1, p/q)`; a refused row draws from the rest, `max(0, p - q)`. The row's token is then distributed exactly as `p`,
//! whatever the drafter is. Greedy needs no separate path: `p` is a point, so the draft is kept when it is the argmax
//! and replaced by the argmax when it is not.

use ds_sample::rng::SplitMix64;
use ds_sample::{SampleError, Sampler};
use std::sync::Arc;

/// A distribution over token ids: the final one of a sampler chain, only the ids with mass.
#[derive(Clone, Debug, PartialEq)]
pub struct Dist {
    ids: Vec<u32>, // rising
    p: Vec<f64>,   // sums to 1
}

impl Dist {
    /// All mass on `id`.
    pub fn point(id: u32) -> Self {
        Self { ids: vec![id], p: vec![1.0] }
    }

    /// From `(id, weight)` pairs with distinct ids. Panics when no weight is above zero.
    pub fn from_pairs(pairs: &[(u32, f32)]) -> Self {
        let mut v: Vec<(u32, f32)> = pairs.iter().copied().filter(|x| x.1 > 0.0).collect();
        v.sort_unstable_by_key(|x| x.0);
        let z: f64 = v.iter().map(|x| x.1 as f64).sum();
        assert!(z > 0.0, "a distribution needs mass");
        Self { ids: v.iter().map(|x| x.0).collect(), p: v.iter().map(|x| x.1 as f64 / z).collect() }
    }

    /// The distribution `sampler.sample(logits, history)` draws from (every step of its chain).
    pub fn from_logits(sampler: &mut Sampler, logits: &[f32], history: &[u32]) -> Result<Self, SampleError> {
        let mut v = Vec::new();
        sampler.top_n(logits, history, usize::MAX, &mut v)?;
        Ok(Self::from_pairs(&v))
    }

    /// The same from the likely tokens alone ([`Sampler::of_likely`]); None if it takes all logits.
    pub fn from_likely(sampler: &mut Sampler, best: &[(u32, f32)], limit: f32, rest: f64, vocab: usize, history: &[u32]) -> Result<Option<Self>, SampleError> {
        let mut v = Vec::new();
        Ok(sampler.of_likely(best, limit, rest, vocab, history, &mut v)?.then(|| Self::from_pairs(&v)))
    }

    pub fn prob(&self, id: u32) -> f64 {
        self.ids.binary_search(&id).map_or(0.0, |i| self.p[i])
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.ids.iter().copied().zip(self.p.iter().copied())
    }

    /// The most likely token, the lower one on a tie.
    pub fn best(&self) -> u32 {
        self.iter().fold((0, 0.0), |b, x| if x.1 > b.1 { x } else { b }).0
    }

    /// How likely a draft drawn from `q` is kept if this is the model's distribution: the sum of min(p, q).
    pub fn keeps(&self, q: &Dist) -> f64 {
        q.iter().map(|(id, x)| x.min(self.prob(id))).sum()
    }

    /// The token for a uniform `u` in `[0, 1)`.
    pub fn draw(&self, u: f64) -> u32 {
        pick(self.iter(), u)
    }
}

/// Inverse transform over weights; the last one with mass when rounding leaves the sum under `u`.
fn pick(w: impl Iterator<Item = (u32, f64)>, u: f64) -> u32 {
    let (mut acc, mut last) = (0.0, 0);
    for (id, x) in w {
        if x > 0.0 {
            acc += x;
            last = id;
            if u < acc {
                break;
            }
        }
    }
    last
}

/// What the uniform is used for. Each use has its own stream, so no decision shares a random number with another.
#[derive(Clone, Copy, Debug)]
pub enum Stream {
    Plain = 1,
    Accept = 2,
    Rest = 3,
    Draft = 4,
}

/// The uniform in `[0, 1)` of output position `pos`. Keyed, not counted: a round that is dropped, repeated or drafted
/// again has nothing to roll back, and the drafter drafting a position again under the same context repeats itself.
pub fn uniform(seed: u64, pos: u64, stream: Stream) -> f64 {
    let a = SplitMix64::new(seed).next_u64();
    let b = SplitMix64::new(a ^ pos).next_u64();
    (SplitMix64::new(b ^ stream as u64).next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// One drafted token and how it was drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    pub tok: u32,
    /// The distribution `tok` was drawn from. `None`: the drafter gives this token for certain (its argmax).
    pub q: Option<Arc<Dist>>,
}

impl Draft {
    pub fn certain(tok: u32) -> Self {
        Self { tok, q: None }
    }

    /// Draws the draft of position `pos` from `q`.
    pub fn drawn(q: Dist, seed: u64, pos: u64) -> Self {
        Self { tok: q.draw(uniform(seed, pos, Stream::Draft)), q: Some(Arc::new(q)) }
    }

    /// From the drafter's logits of position `pos`, as Strata drafts: greedy requests and requests with
    /// penalties take the drafter's argmax (the drafter has no history), others draw from the request's chain.
    /// `sampler` is the request's; its random stream is not advanced.
    pub fn propose(sampler: &mut Sampler, logits: &[f32], seed: u64, pos: u64) -> Result<Self, SampleError> {
        let c = sampler.config();
        let certain = c.temperature == 0.0 || c.repeat_penalty != 1.0 || c.frequency_penalty != 0.0 || c.presence_penalty != 0.0;
        if certain {
            let mut top = Vec::new();
            sampler.top_n(logits, &[], 1, &mut top)?;
            return top.first().map(|t| Self::certain(t.0)).ok_or(SampleError::NoCandidates);
        }
        Ok(Self::drawn(Dist::from_logits(sampler, logits, &[])?, seed, pos))
    }
}

/// The token of output position `pos`: `p` the model's distribution there, `draft` the draft being checked (`None`:
/// a plain draw). The draft stands when the token returned is its token.
pub fn check(p: &Dist, draft: Option<&Draft>, seed: u64, pos: u64) -> u32 {
    if let Some(d) = draft {
        let q = |id: u32| match &d.q {
            Some(q) => q.prob(id),
            None => (id == d.tok) as u32 as f64,
        };
        let qd = q(d.tok);
        if qd > 0.0 {
            if uniform(seed, pos, Stream::Accept) * qd < p.prob(d.tok) {
                return d.tok;
            }
            let rest = |(id, x): (u32, f64)| (id, (x - q(id)).max(0.0));
            let z: f64 = p.iter().map(|e| rest(e).1).sum();
            if z > 0.0 {
                return pick(p.iter().map(rest), uniform(seed, pos, Stream::Rest) * z);
            }
            // p == q: a refusal has probability zero
        }
    }
    p.draw(uniform(seed, pos, Stream::Plain))
}
