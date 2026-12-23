//! The sampler: penalties, logit bias, temperature, top-k, top-p, min-p and a
//! seeded draw. See the crate documentation for the fixed order of steps.

use crate::error::SampleError;
use crate::rng::Xoshiro256StarStar;
use std::cmp::Ordering;

/// Settings for a [`Sampler`]. Every field has a neutral value that turns
/// the corresponding step off; [`SamplerConfig::default`] is temperature 1
/// with all other steps off.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    /// Softmax temperature. `0.0` selects greedy decoding (argmax, lowest
    /// index wins ties). Must be finite and `>= 0`.
    pub temperature: f32,
    /// Keep only the `top_k` highest logits. `0` disables the filter.
    pub top_k: usize,
    /// Nucleus mass: keep the smallest prefix (by probability, after top-k
    /// and renormalisation) whose cumulative probability reaches `top_p`.
    /// `1.0` disables the filter. Must be in `(0, 1]`.
    pub top_p: f32,
    /// Keep tokens whose probability is at least `min_p` times the most
    /// likely token's probability. `0.0` disables the filter. Must be in `[0, 1]`.
    pub min_p: f32,
    /// Multiplicative repetition penalty (HF / llama.cpp convention: a
    /// positive logit is divided by it, a negative one multiplied). `1.0`
    /// disables it. Must be finite and `> 0`.
    pub repeat_penalty: f32,
    /// Subtracted from a logit once per occurrence in the penalty window.
    /// `0.0` disables it. Must be finite.
    pub frequency_penalty: f32,
    /// Subtracted from a logit once if the token occurs in the penalty window.
    /// `0.0` disables it. Must be finite.
    pub presence_penalty: f32,
    /// Number of most recent history tokens the penalties look at. `0` means
    /// the whole history slice.
    pub penalty_window: usize,
    /// Additive logit biases `(token id, bias)`. Biases on the same id add up.
    /// A bias must not be NaN or `+inf`; `-inf` bans the token.
    pub logit_bias: Vec<(u32, f32)>,
    /// Seed of the generator used for the draw. Equal seeds and equal inputs
    /// give equal outputs.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_window: 0,
            logit_bias: Vec::new(),
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// A configuration that always picks the argmax (temperature 0, no other steps).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            ..Self::default()
        }
    }
}

/// One token drawn by [`Sampler::sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampled {
    /// Chosen token id (index into the logits slice).
    pub id: u32,
    /// Probability of `id` under the final distribution (after every step of
    /// the chain, renormalised over the kept tokens). `1.0` for greedy.
    pub prob: f32,
}

/// A candidate token in the working pool.
#[derive(Debug, Clone, Copy)]
struct Cand {
    id: u32,
    /// Logit after penalties, bias and temperature scaling (f64).
    logit: f64,
    /// `exp(logit - max logit)` over the kept pool, filled last.
    weight: f64,
}

/// Descending by logit, ties broken by ascending id. A total order, so
/// selection and sorting are deterministic.
fn cmp_desc(a: &Cand, b: &Cand) -> Ordering {
    b.logit.total_cmp(&a.logit).then_with(|| a.id.cmp(&b.id))
}

/// Maps NaN to `-inf` (token excluded) and `+inf` to `f32::MAX`. Finite
/// values and `-inf` are returned unchanged.
#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_nan() {
        f32::NEG_INFINITY
    } else if x == f32::INFINITY {
        f32::MAX
    } else {
        x
    }
}

/// Returns the index of the largest logit. NaN entries are skipped, and ties
/// go to the lowest index. Returns `None` when no entry is greater than
/// `-inf` (empty slice, all NaN, or all `-inf`).
pub fn argmax(logits: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = Some(i);
        }
    }
    best
}

/// A stateful sampler. It keeps its settings, a seeded generator and scratch
/// buffers, so after the first call no further allocation happens for the
/// same vocabulary size.
///
/// Chain applied to every call, in this order:
/// 1. NaN logits become `-inf`; `+inf` logits become `f32::MAX`.
/// 2. Repetition, frequency and presence penalties over the penalty window.
/// 3. Logit bias.
/// 4. If `temperature == 0`: argmax of the result and stop (no random draw).
/// 5. Temperature: logits are divided by `temperature`.
/// 6. Top-k: keep the `k` largest.
/// 7. Top-p: keep the smallest prefix whose probability (renormalised over the
///    top-k set) reaches `top_p`.
/// 8. Min-p: keep tokens with probability `>= min_p * p_max`.
/// 9. Draw one token with probability proportional to the kept weights, using
///    one `next_f64` from the generator.
///
/// Tokens whose logit is `-inf` are never kept. Top-k selection and top-p use
/// partial selection, so a 250,000-entry vocabulary with small `top_k` does
/// not need a full sort.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: Xoshiro256StarStar,
    work: Vec<f32>,
    counts: Vec<u32>,
    touched: Vec<u32>,
    pool: Vec<Cand>,
    z: f64,
}

impl Sampler {
    /// Validates `config` and creates a sampler seeded with `config.seed`.
    ///
    /// Errors with [`SampleError::InvalidConfig`] when temperature is not
    /// finite or is negative, `top_p` is outside `(0, 1]`, `min_p` is outside
    /// `[0, 1]`, `repeat_penalty` is not finite or not positive, a penalty is
    /// not finite, or a logit bias is NaN or `+inf`.
    pub fn new(config: SamplerConfig) -> Result<Self, SampleError> {
        validate(&config)?;
        let rng = Xoshiro256StarStar::new(config.seed);
        Ok(Self {
            config,
            rng,
            work: Vec::new(),
            counts: Vec::new(),
            touched: Vec::new(),
            pool: Vec::new(),
            z: 1.0,
        })
    }

    /// The settings this sampler was built with.
    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Restarts the random stream from `seed` (the stored config is unchanged).
    pub fn reseed(&mut self, seed: u64) {
        self.rng = Xoshiro256StarStar::new(seed);
    }

    /// Applies the chain to `logits` and draws one token.
    ///
    /// `history` holds the ids of tokens already generated. Ids outside the
    /// logits slice are ignored by the penalties.
    ///
    /// Errors: [`SampleError::EmptyLogits`] for an empty slice,
    /// [`SampleError::BiasOutOfRange`] when a bias id is not inside the slice,
    /// and [`SampleError::NoCandidates`] when no token has a logit above `-inf`.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<Sampled, SampleError> {
        self.prepare(logits, history)?;
        if self.config.temperature == 0.0 {
            let c = self.pool.first().copied().ok_or(SampleError::NoCandidates)?;
            return Ok(Sampled { id: c.id, prob: 1.0 });
        }
        self.draw()
    }

    /// Runs the chain like [`Sampler::sample`] but draws nothing. Writes into
    /// `out` (cleared first) the up-to-`n` most likely tokens with their final
    /// probabilities, sorted by probability descending (ties: lower id first).
    /// Tokens with zero probability are omitted, so `out` can be shorter than `n`.
    /// This does not advance the random stream.
    pub fn top_n(
        &mut self,
        logits: &[f32],
        history: &[u32],
        n: usize,
        out: &mut Vec<(u32, f32)>,
    ) -> Result<(), SampleError> {
        self.prepare(logits, history)?;
        self.give(n, out);
        Ok(())
    }

    /// The final distribution as [`Sampler::top_n`] gives it with every kept token, from the likely tokens alone: `best` holds `(id, logit)` of the
    /// ones with the largest logits, each once; `limit` is above the logits of all others, and `rest` the sum of `exp(logit - largest logit)`
    /// over them. `vocab`: number of tokens.
    ///
    /// Returns false, and leaves `out` empty, when others could matter: a bias or penalty that raises them, or more than a thousandth of the
    /// probability on them after every step of the chain. Then the caller has to use all logits.
    pub fn of_likely(
        &mut self,
        best: &[(u32, f32)],
        limit: f32,
        rest: f64,
        vocab: usize,
        history: &[u32],
        out: &mut Vec<(u32, f32)>,
    ) -> Result<bool, SampleError> {
        /// The most probability that may be lost.
        const LOST: f64 = 1e-3;
        out.clear();
        let c = &self.config;
        if let Some(&(token, _)) = c.logit_bias.iter().find(|(t, _)| *t as usize >= vocab) {
            return Err(SampleError::BiasOutOfRange { token, vocab });
        }
        let raises = c.repeat_penalty < 1.0 || c.frequency_penalty < 0.0 || c.presence_penalty < 0.0;
        let inside = |t: u32| best.iter().any(|b| b.0 == t);
        if best.is_empty() || raises || c.logit_bias.iter().any(|&(t, b)| b > 0.0 && !inside(t)) {
            return Ok(false);
        }
        let top = best.iter().map(|b| b.1).fold(f32::NEG_INFINITY, f32::max);
        if !(top.is_finite() && limit.is_finite()) {
            return Ok(false);
        }
        // penalties and bias, as `fill_work`
        let w = c.penalty_window;
        let window = if w == 0 || w >= history.len() { history } else { &history[history.len() - w..] };
        let penalize = c.repeat_penalty != 1.0 || c.frequency_penalty != 0.0 || c.presence_penalty != 0.0;
        self.pool.clear();
        self.pool.extend(best.iter().map(|&(id, l)| Cand { id, logit: l as f64, weight: 0.0 }));
        if penalize && !window.is_empty() {
            self.pool.sort_unstable_by_key(|p| p.id);
            for t in window {
                if let Ok(i) = self.pool.binary_search_by_key(t, |p| p.id) {
                    self.pool[i].weight += 1.0;
                }
            }
            for p in self.pool.iter_mut().filter(|p| p.weight > 0.0) {
                let (n, mut v) = (p.weight as f32, p.logit as f32);
                if c.repeat_penalty != 1.0 {
                    v = if v > 0.0 { v / c.repeat_penalty } else { v * c.repeat_penalty };
                }
                v -= c.frequency_penalty * n;
                if c.presence_penalty != 0.0 {
                    v -= c.presence_penalty;
                }
                p.logit = sanitize(v) as f64;
            }
        }
        for &(t, b) in &c.logit_bias {
            if let Some(p) = self.pool.iter_mut().find(|p| p.id == t) {
                p.logit = sanitize(p.logit as f32 + b) as f64;
            }
        }
        self.pool.retain(|p| p.logit > f64::NEG_INFINITY);
        let now = self.pool.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.logit));
        // how far below the best one the others are now, at least
        let below = now - limit as f64;
        if !(below > 0.0) {
            return Ok(false);
        }
        let temperature = c.temperature as f64;
        if temperature == 0.0 {
            let best = self.pool.iter().copied().min_by(cmp_desc).ok_or(SampleError::NoCandidates)?;
            out.push((best.id, 1.0));
            return Ok(true);
        }
        // What the others weigh against the best one at this temperature, at most: below 1 all of them lose at least as much as the first one,
        // above 1 it is the power mean of `vocab` numbers that bounds it.
        let rest = rest.max(0.0) * (top as f64 - now).exp();
        let hot = temperature > 1.0;
        let others = if hot { (vocab as f64).powf(1.0 - 1.0 / temperature) * rest.powf(1.0 / temperature) } else { rest * (-below * (1.0 / temperature - 1.0)).exp() };
        let min_p = c.min_p as f64;
        let cut = min_p > 0.0 && (-below / temperature).exp() < min_p;
        let few = c.top_k > 0 && self.pool.iter().filter(|p| p.logit >= limit as f64).count() >= c.top_k;
        self.pool.iter_mut().for_each(|p| p.logit /= temperature);
        let whole = self.keep(if few { 0.0 } else { others });
        if !(few || cut || others <= LOST || whole && !hot) {
            return Ok(false);
        }
        self.give(usize::MAX, out);
        Ok(true)
    }

    /// The `n` most likely ones of the kept tokens go to `out`.
    fn give(&mut self, n: usize, out: &mut Vec<(u32, f32)>) {
        out.clear();
        let k = n.min(self.pool.len());
        if k == 0 {
            return;
        }
        if k < self.pool.len() {
            self.pool.select_nth_unstable_by(k - 1, cmp_desc);
        }
        self.pool[..k].sort_unstable_by(cmp_desc);
        let z = self.z;
        out.extend(
            self.pool[..k]
                .iter()
                .filter(|c| c.weight > 0.0)
                .map(|c| (c.id, (c.weight / z) as f32)),
        );
    }

    /// Steps 1 to 8 of the chain. Leaves the kept tokens in `self.pool` with
    /// their weights and the weight total in `self.z`.
    fn prepare(&mut self, logits: &[f32], history: &[u32]) -> Result<(), SampleError> {
        if logits.is_empty() {
            return Err(SampleError::EmptyLogits);
        }
        let vocab = logits.len();
        if let Some(&(token, _)) = self
            .config
            .logit_bias
            .iter()
            .find(|(t, _)| *t as usize >= vocab)
        {
            return Err(SampleError::BiasOutOfRange { token, vocab });
        }

        self.fill_work(logits, history);
        self.pool.clear();

        let temperature = self.config.temperature;
        if temperature == 0.0 {
            let i = argmax(&self.work).ok_or(SampleError::NoCandidates)?;
            self.pool.push(Cand {
                id: i as u32,
                logit: 0.0,
                weight: 1.0,
            });
            self.z = 1.0;
            return Ok(());
        }

        let t = temperature as f64;
        for (i, &v) in self.work.iter().enumerate() {
            if v > f32::NEG_INFINITY {
                self.pool.push(Cand {
                    id: i as u32,
                    logit: v as f64 / t,
                    weight: 0.0,
                });
            }
        }
        if self.pool.is_empty() {
            return Err(SampleError::NoCandidates);
        }
        self.keep(0.0);
        Ok(())
    }

    /// Top-k, top-p and min-p on the pool, and the weights. `others`: what tokens weigh that are not in the pool, against the best one, for
    /// top-p. True if top-p ended inside the pool.
    fn keep(&mut self, others: f64) -> bool {
        let mut whole = false;
        // Top-k: partial selection, then keep the first k.
        let k = self.config.top_k;
        if k > 0 && k < self.pool.len() {
            self.pool.select_nth_unstable_by(k - 1, cmp_desc);
            self.pool.truncate(k);
        }
        // The largest logit is always inside the pool, so this is the global max.
        let lmax = self
            .pool
            .iter()
            .fold(f64::NEG_INFINITY, |m, c| m.max(c.logit));

        // Top-p: grow a sorted prefix until it reaches the nucleus mass.
        let top_p = self.config.top_p;
        if top_p < 1.0 {
            let total: f64 = self.pool.iter().map(|c| (c.logit - lmax).exp()).sum::<f64>() + others;
            let target = top_p as f64 * total;
            let len = self.pool.len();
            let mut m = len.min(64);
            loop {
                if m < len {
                    self.pool.select_nth_unstable_by(m - 1, cmp_desc);
                }
                self.pool[..m].sort_unstable_by(cmp_desc);
                let mut cum = 0.0f64;
                let mut keep = None;
                for (j, c) in self.pool[..m].iter().enumerate() {
                    cum += (c.logit - lmax).exp();
                    if cum >= target {
                        keep = Some(j + 1);
                        break;
                    }
                }
                if let Some(n) = keep {
                    self.pool.truncate(n);
                    whole = true;
                    break;
                }
                if m >= len {
                    // Rounding left the total just short of the target: keep all.
                    break;
                }
                m = (m * 4).min(len);
            }
        }

        // Min-p: a logit threshold, because p_i / p_max = exp(l_i - l_max).
        let min_p = self.config.min_p;
        if min_p > 0.0 {
            let thr = lmax + (min_p as f64).ln();
            self.pool.retain(|c| c.logit >= thr);
        }

        let mut z = 0.0f64;
        for c in self.pool.iter_mut() {
            c.weight = (c.logit - lmax).exp();
            z += c.weight;
        }
        self.z = z;
        whole
    }

    /// Copies the logits into `work`, sanitised, then applies penalties and bias.
    fn fill_work(&mut self, logits: &[f32], history: &[u32]) {
        let vocab = logits.len();
        self.work.clear();
        self.work.extend(logits.iter().map(|&x| sanitize(x)));

        let rp = self.config.repeat_penalty;
        let fp = self.config.frequency_penalty;
        let pp = self.config.presence_penalty;
        let w = self.config.penalty_window;
        let window = if w == 0 || w >= history.len() {
            history
        } else {
            &history[history.len() - w..]
        };
        let penalize = rp != 1.0 || fp != 0.0 || pp != 0.0;
        if penalize && !window.is_empty() {
            if self.counts.len() < vocab {
                self.counts.resize(vocab, 0);
            }
            self.touched.clear();
            for &t in window {
                let i = t as usize;
                if i < vocab {
                    if self.counts[i] == 0 {
                        self.touched.push(t);
                    }
                    self.counts[i] += 1;
                }
            }
            for &t in &self.touched {
                let i = t as usize;
                let count = self.counts[i] as f32;
                self.counts[i] = 0;
                let mut v = self.work[i];
                if rp != 1.0 {
                    v = if v > 0.0 { v / rp } else { v * rp };
                }
                v -= fp * count;
                if pp != 0.0 {
                    v -= pp;
                }
                self.work[i] = sanitize(v);
            }
        }

        for &(token, bias) in &self.config.logit_bias {
            let i = token as usize;
            self.work[i] = sanitize(self.work[i] + bias);
        }
    }

    /// Step 9: one draw from the kept weights.
    fn draw(&mut self) -> Result<Sampled, SampleError> {
        let u = self.rng.next_f64() * self.z;
        let mut acc = 0.0f64;
        for c in &self.pool {
            acc += c.weight;
            if c.weight > 0.0 && u < acc {
                return Ok(Sampled {
                    id: c.id,
                    prob: (c.weight / self.z) as f32,
                });
            }
        }
        // Rounding left u at or above the total: take the most likely token.
        let best = self
            .pool
            .iter()
            .copied()
            .max_by(|a, b| a.weight.total_cmp(&b.weight).then(b.id.cmp(&a.id)))
            .ok_or(SampleError::NoCandidates)?;
        Ok(Sampled {
            id: best.id,
            prob: (best.weight / self.z) as f32,
        })
    }
}

fn validate(c: &SamplerConfig) -> Result<(), SampleError> {
    if !(c.temperature.is_finite() && c.temperature >= 0.0) {
        return Err(SampleError::InvalidConfig("temperature must be finite and >= 0"));
    }
    if !(c.top_p.is_finite() && c.top_p > 0.0 && c.top_p <= 1.0) {
        return Err(SampleError::InvalidConfig("top_p must be in (0, 1]"));
    }
    if !(c.min_p.is_finite() && (0.0..=1.0).contains(&c.min_p)) {
        return Err(SampleError::InvalidConfig("min_p must be in [0, 1]"));
    }
    if !(c.repeat_penalty.is_finite() && c.repeat_penalty > 0.0) {
        return Err(SampleError::InvalidConfig("repeat_penalty must be finite and > 0"));
    }
    if !c.frequency_penalty.is_finite() {
        return Err(SampleError::InvalidConfig("frequency_penalty must be finite"));
    }
    if !c.presence_penalty.is_finite() {
        return Err(SampleError::InvalidConfig("presence_penalty must be finite"));
    }
    for &(_, b) in &c.logit_bias {
        if b.is_nan() || b == f32::INFINITY {
            return Err(SampleError::InvalidConfig("logit bias must not be NaN or +inf"));
        }
    }
    Ok(())
}
