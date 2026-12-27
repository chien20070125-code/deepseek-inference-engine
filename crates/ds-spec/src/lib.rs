//! Rules for drafts and guesses. No GPU. (tools/flow finds the best thresholds for other kernels or another drafter.)
//!
//! One round of one conversation, with `y` the last token written and `pos` the position of the next one:
//!
//! 1. [`Rounds::begin`]: a right guess is this round's window already; else draft the drafter's block, or skip it.
//! 2. [`Rounds::window`]: how many of the block's drafts the window `[y, drafts]` checks.
//! 3. While the window runs elsewhere, [`Rounds::guess`]: the window that follows if every draft stands and the model's
//!    next token is the drafter's. Its rows go into side buffers.
//! 4. [`Rounds::finish`]: the check, row by row; what to keep and what to throw away.
//!
//! Exactness rests on one rule: WHETHER a token is checked never depends on that token. So
//! * `Block::conf[i]` may depend on the context and drafts `0..i`, never on draft `i` (DSpark's confidence head reads
//!   the token before, so this holds);
//! * a caller never cuts a window because of a draft's value (stop ids, grammar): cut the output after the check.
//!
//! One round:
//!
//! ```
//! use ds_sample::{Sampler, SamplerConfig};
//! use ds_spec::*;
//!
//! let mut sampler = Sampler::new(SamplerConfig::default()).unwrap(); // the request's
//! let mut rounds = Rounds::new(Config::default()); // one per reply
//! let (seed, pos, room, shared) = (7u64, 100u64, 500usize, false); // pos: of the next token
//! let model = |_history_len: u64| vec![0.0f32, 2.0, 1.0]; // stand-ins for the two networks
//! let drafter = |sampler: &mut Sampler| Block {
//!     drafts: (0..5).map(|i| Draft::propose(sampler, &model(i), seed, pos + i).unwrap()).collect(),
//!     conf: vec![0.9; 5],
//! };
//!
//! let plan = rounds.begin(room, shared); // roll back plan.discard rows of a guess it could not use
//! let mut block = None;
//! let window = match plan.ahead {
//!     Some(w) => w, // already computed: send it at once
//!     None if plan.draft => rounds.window(block.insert(drafter(&mut sampler)), room, shared),
//!     None => Window::default(),
//! };
//! // send [y, window.drafts] on; while it runs, make the guessed window into side buffers
//! let guess = if shared {
//!     None
//! } else {
//!     let b = block.get_or_insert_with(|| drafter(&mut sampler));
//!     rounds.guess(&window, b, room, shared)
//! };
//! // the window's logits are back
//! let out = rounds.finish(&window, guess, seed, pos, |row| {
//!     Dist::from_logits(&mut sampler, &model(pos + row as u64), &[/* history + drafts[..row] */]).unwrap()
//! });
//! // write out.tokens (the last one is the next y); keep out.keep_rows rows of the window, roll back out.drop_rows,
//! // throw away out.discard guessed rows; out.guess_hit: the next begin() returns the guessed window
//! assert_eq!(out.keep_rows, out.accepted + 1);
//! ```

mod check;

pub use check::{check, uniform, Dist, Draft, Stream};
use ds_sample::SamplerConfig;
use std::borrow::Borrow;

/// The settings. [`Config::default`] is what was best for a single reply with the kernels of 2026-12-27 (tools/flow); pairs have the cuts of the engine before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// A draft is checked while its own confidence is at least this ...
    pub conf_min: f32,
    /// ... and the product of the confidences up to it is at least this,
    pub cum_min: f32,
    /// and at most this many.
    pub max_drafts: usize,
    /// No block is drafted before a window while the running share of right first drafts is below this (0: never skip).
    pub skip_below: f32,
    /// After a round that offered no draft, the next one drafts none before its window either.
    pub cool_down: bool,
    /// Most rows of a guessed window (0: no guess).
    pub guess_rows: usize,
    /// Least confidence of the guessed token.
    pub guess_min: f32,
    /// The guessed window's further drafts: least confidence, and least product.
    pub guess_floor: f32,
    pub guess_cum: f32,
    /// While another conversation writes too, both cuts are this (0: those above).
    pub duo_draft: f32,
    /// Keep the two skips while another conversation writes too (false: every round drafts).
    pub shared_skips: bool,
    /// The drafts of a sampled reply are drawn from the drafter's distribution, at so many times the temperature of the reply (0: the drafter's best
    /// tokens). A drawn one is kept with the sum of min(p, q) over all tokens, the best one with its p. See [`Config::draws_at`].
    pub draft_temp: f32,
    /// Behind a right guess of a single reply the drafter has the card alone, and the next guess is from its new block; else from the rest of the old one, beside the draft.
    pub solo: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            conf_min: 0.27,
            cum_min: 0.52,
            max_drafts: 3,
            skip_below: 0.02,
            cool_down: false,
            guess_rows: 3,
            guess_min: 0.0,
            guess_floor: 0.11,
            guess_cum: 0.63,
            duo_draft: 0.4,
            shared_skips: false,
            draft_temp: 0.0,
            solo: true,
        }
    }
}

impl Config {
    /// Neither a window nor a guess uses a block from the first draft on whose confidence is below this, so the drafter may stop there.
    /// `shared`: while another conversation writes too, without guesses.
    pub fn least(&self, shared: bool) -> f32 {
        match shared {
            true if self.duo_draft > 0.0 => self.duo_draft,
            false if self.guess_rows > 0 => self.conf_min.min(self.guess_min),
            _ => self.conf_min,
        }
    }

    /// The temperature at which the drafts for a request are drawn; 0: they are the drafter's best tokens. So it is for a greedy request (also by
    /// `top_k` 1), and for one with penalties or biases, of which the drafter knows nothing.
    pub fn draws_at(&self, s: &SamplerConfig) -> f32 {
        let plain = s.top_k != 1 && s.repeat_penalty == 1.0 && s.frequency_penalty == 0.0 && s.presence_penalty == 0.0 && s.logit_bias.is_empty();
        if plain { self.draft_temp * s.temperature } else { 0.0 }
    }
}

/// How many drafts are checked: the longest prefix with every confidence at least `floor` and the running product at
/// least `cum_min`, at most `cap`.
pub fn keep_drafts(conf: &[f32], floor: f32, cum_min: f32, cap: usize) -> usize {
    let (mut k, mut cum) = (0, 1.0f32);
    while k < conf.len() && k < cap && conf[k] >= floor {
        cum *= conf[k];
        if cum < cum_min {
            break;
        }
        k += 1;
    }
    k
}

/// Rows of the guessed window, `conf` starting at the guessed token (0: no guess). The guessed token's own confidence is
/// not part of the product.
pub fn guess_len(conf: &[f32], c: &Config, cap: usize) -> usize {
    let cap = cap.min(c.guess_rows);
    if cap == 0 || conf.first().map_or(true, |&x| x < c.guess_min) {
        return 0;
    }
    1 + keep_drafts(&conf[1..], c.guess_floor, c.guess_cum, cap - 1)
}

/// The drafter's block of a round: `drafts[i]` proposes the token of position `pos + i`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Block {
    pub drafts: Vec<Draft>,
    pub conf: Vec<f32>,
}

/// The drafts a window checks; its rows are `y` and these.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Window {
    pub drafts: Vec<Draft>,
    /// It was the guess of the round before: its first rows are computed, it goes out at once.
    pub from_guess: bool,
}

/// A guessed window: `rows[0]` is the guessed token (its `y`), the rest its drafts.
#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    pub rows: Vec<Draft>,
}

/// What a round does first.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The window, when the guess of the round before was right.
    pub ahead: Option<Window>,
    /// Else: whether to draft a block and take [`Rounds::window`] (false: the window is `Window::default()`).
    pub draft: bool,
    /// Rows of a right guess to throw away: all of them with no `ahead` (another conversation writes, no room left), else
    /// its last ones, past `room` (less than it was when the guess was made, as when a budget closes).
    pub discard: usize,
}

/// What the check gave.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The accepted drafts, then the model's next token (the next round's `y`). Never more than `room`.
    pub tokens: Vec<u32>,
    pub accepted: usize,
    /// The guessed window stands: the next [`Rounds::begin`] returns it.
    pub guess_hit: bool,
    /// Rows of this window whose state stays (`accepted + 1`), and rows to roll back.
    pub keep_rows: usize,
    pub drop_rows: usize,
    /// Rows of a wrong guess to throw away.
    pub discard: usize,
}

/// The rules' state of one conversation's reply.
#[derive(Clone, Debug)]
pub struct Rounds {
    pub config: Config,
    first_ok: f32,
    cooled: bool,
    tried: bool,
    next: Option<Guess>,
}

impl Rounds {
    pub fn new(config: Config) -> Self {
        Self { config, first_ok: 0.5, cooled: false, tried: false, next: None }
    }

    /// Running share of right first drafts (or right guesses behind a window without drafts).
    pub fn first_ok(&self) -> f32 {
        self.first_ok
    }

    /// Forgets a right guess that was not yet used (tokens forced or taken back, cancel): the rows to throw away.
    pub fn drop_guess(&mut self) -> usize {
        self.next.take().map_or(0, |g| g.rows.len())
    }

    /// `room`: tokens the reply may still write (the smaller of the request's and the context's). `shared`: another
    /// conversation writes too.
    pub fn begin(&mut self, room: usize, shared: bool) -> Plan {
        let c = self.config;
        let skips = !shared || c.shared_skips || c.duo_draft <= 0.0;
        self.tried = !(skips && self.cooled);
        if !shared && room > 0 {
            if let Some(g) = self.next.take() {
                let rows = g.rows.len().min(room);
                let ahead = Window { drafts: g.rows[1..rows].to_vec(), from_guess: true };
                return Plan { ahead: Some(ahead), draft: false, discard: g.rows.len() - rows };
            }
        }
        let discard = self.drop_guess();
        let draft = room > 1 && self.tried && !(skips && self.first_ok < c.skip_below);
        Plan { ahead: None, draft, discard }
    }

    /// The window over a block drafted for it.
    pub fn window(&self, block: &Block, room: usize, shared: bool) -> Window {
        let c = self.config;
        let (mut floor, mut cum) = (c.conf_min, c.cum_min);
        if shared && c.duo_draft > 0.0 {
            (floor, cum) = (c.duo_draft, c.duo_draft);
        }
        let k = keep_drafts(&block.conf, floor, cum, c.max_drafts.min(room.saturating_sub(1)).min(block.drafts.len()));
        Window { drafts: block.drafts[..k].to_vec(), from_guess: false }
    }

    /// While `window` runs: the next window, from this round's block (the one `window` came from, or one drafted now
    /// at the same `pos` when the round drafted none). Nothing while another conversation writes: its windows fill the
    /// wait. The block's first drafts must be the window's, or the block follows other tokens.
    pub fn guess(&self, window: &Window, block: &Block, room: usize, shared: bool) -> Option<Guess> {
        let k = window.drafts.len();
        if shared || k >= block.drafts.len() || window.drafts.iter().zip(&block.drafts).any(|(a, b)| a.tok != b.tok) {
            return None;
        }
        let left = room.saturating_sub(k + 1);
        let n = guess_len(&block.conf[k..], &self.config, left.min(block.drafts.len() - k));
        (n > 0).then(|| Guess { rows: block.drafts[k..k + n].to_vec() })
    }

    /// The check. `p(i)` is the model's distribution at position `pos + i`, from row `i` of the window (history: the
    /// reply so far and drafts `0..i`); it is asked for only as far as the drafts stand. A guess is checked as one draft
    /// more, on the row after the last.
    pub fn finish<D: Borrow<Dist>>(
        &mut self,
        window: &Window,
        guess: Option<Guess>,
        seed: u64,
        pos: u64,
        mut p: impl FnMut(usize) -> D,
    ) -> Outcome {
        let k = window.drafts.len();
        let mut tokens = Vec::with_capacity(k + 1);
        let mut accepted = 0;
        loop {
            let i = accepted;
            let draft = if i < k { Some(&window.drafts[i]) } else { guess.as_ref().map(|g| &g.rows[0]) };
            let t = check(p(i).borrow(), draft, seed, pos + i as u64);
            tokens.push(t);
            if i < k && t == window.drafts[i].tok {
                accepted += 1;
            } else {
                break;
            }
        }
        let guess_hit = accepted == k && guess.as_ref().map_or(false, |g| g.rows[0].tok == tokens[k]);
        if k > 0 || guess.is_some() {
            let ok = if k > 0 { accepted > 0 } else { guess_hit };
            self.first_ok += 0.1 * if ok { 1.0 - self.first_ok } else { -self.first_ok };
        }
        self.cooled = self.config.cool_down && self.tried && k == 0 && !window.from_guess;
        let discard = if guess_hit { 0 } else { guess.as_ref().map_or(0, |g| g.rows.len()) };
        self.next = guess.filter(|_| guess_hit);
        Outcome { tokens, accepted, guess_hit, keep_rows: accepted + 1, drop_rows: k - accepted, discard }
    }
}
