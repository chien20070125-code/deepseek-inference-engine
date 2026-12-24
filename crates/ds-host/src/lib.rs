//! ds-host: the engine as the serving side sees it ([`ds_core::engine::Engine`]).
//!
//! [`Host`] has one thread. It owns a [`Model`], which holds conversations in seats, and serves the jobs with it. [`Core`] is the same
//! without the thread: the caller runs it step by step (tests).
//!
//! A job waits for a seat. Its prompt is read, its reply is written, and then it keeps its seat until the serving side drops the handle:
//! a [`Control::Force`](ds_core::engine::Control::Force) that crossed the end of the reply still counts.
//! - A prompt is read step by step (a step is one layer of the model for some thousand positions). After each step the replies get as much
//!   time as it took ([`Config::share`]), and a prompt of which little is left to read goes first.
//! - Of several long prompts the shortest goes first: a read can be interrupted now and then. None waits for much longer than
//!   [`Config::turn`].
//! - All replies are written together, window by window, as the model likes ([`Model::step`]).
//! - The draw for a token depends on the job's seed and the token's position alone, so neither drafts nor other jobs change a text.

mod core;
mod deepseek;
mod eyes;
mod host;
mod line;

pub use crate::core::Core;
pub use deepseek::DeepSeek;
pub use eyes::Eyes;
pub use host::Host;

use ds_core::engine::Picture;
use ds_engine::write::{Choose, Counts};
use ds_sample::SamplerConfig;
use ds_state::{Key128, Unit};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Config {
    /// Name reported by `status()`.
    pub model: String,
    /// Jobs that may wait for a seat; one more gets `SubmitError::Busy`.
    pub queue: usize,
    /// Time for writing after a step of a read, as a share of the time that it took.
    pub share: f64,
    /// And after a step of a short read, of at most so many positions. All in all the replies lose no more time by it, and the prompt waits half as long.
    pub short: usize,
    pub short_share: f64,
    /// A prompt that has waited so long while others were read has its turn.
    pub turn: Duration,
    /// So long a job that has ended waits for its handle to be dropped.
    pub linger: Duration,
    /// So long at most a job of a few tokens waits until the others have their replies, if it came together with one of them or has given way to it. (Beside a reply its read
    /// would take longer, and slow the reply down.)
    pub hold: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config { model: "model".into(), queue: 16, share: 1.0, short: 4096, short_share: 0.2, turn: Duration::from_secs(15), linger: Duration::from_secs(1), hold: Duration::from_secs(20) }
    }
}

/// A picture that stands at the positions from `at` on.
#[derive(Clone, Debug)]
pub struct Shown {
    pub at: usize,
    /// Of its pixels.
    pub key: Key128,
    pub picture: Picture,
}

/// A conversation: by what the store knows its positions, the ids that the model sees there, and its pictures.
#[derive(Clone, Copy)]
pub struct Talk<'a> {
    pub units: &'a [Unit],
    pub ids: &'a [u32],
    pub pictures: &'a [Shown],
}

/// A model that holds conversations in seats. All calls come from one thread. A seat is taken by [`Model::open`] and free again after
/// [`Model::close`], [`Model::give_up`] or a failed [`Model::read`].
pub trait Model {
    fn seats(&self) -> usize;

    /// Longest conversation in positions.
    fn context(&self) -> usize;

    /// Take a seat for a prompt. Returns the seat and how many of the prompt's first positions it holds then, at most all but the last.
    fn open(&mut self, talk: Talk) -> Result<(usize, usize), String>;

    /// Read `talk` from where the seat stands up to position `to`; returns the logits after the last one read. None: that takes a while, and
    /// [`Model::read_on`] goes on with it. Until it is over, replies may be written in other seats, seats be opened and closed, and prompts
    /// read that are [`Model::quick`], but nothing else happens in this seat. After an error the seat is free.
    fn read(&mut self, seat: usize, talk: Talk, to: usize) -> Result<Option<Vec<f32>>, String>;

    /// Go on for a moment with the read that is under way; the logits when it is over. `wait`: how long it may stand still for others.
    fn read_on(&mut self, wait: Duration) -> Result<Option<Vec<f32>>, String>;

    /// Up to where the read that is under way has come, about.
    fn read_reached(&self) -> usize;

    /// Interrupt the read that is under way, if this is a good moment for it. The seat holds its prompt then up to the position that is
    /// returned, and [`Model::read`] goes on from there. After an error the seat is free.
    fn read_pause(&mut self) -> Result<Option<usize>, String>;

    /// Replies have come or gone since the read that is under way began: would it be worth while to interrupt it and to begin anew behind
    /// what is read?
    fn read_anew(&self) -> bool {
        false
    }

    /// The first block of the read that is under way, if it began at position 0 and is not through: its rows, and about which share of its time is over. That is what
    /// would be lost by giving the read up now ([`Model::read_stop`]).
    fn read_begun(&self) -> Option<(usize, f64)> {
        None
    }

    /// Give up the read that is under way. Its seat is free then.
    fn read_stop(&mut self) -> Result<(), String>;

    /// Can the rest of `talk` be read at once, beside a read that is under way?
    fn quick(&self, seat: usize, talk: Talk) -> bool;

    /// Write a reply in a seat that holds all of `tokens` but the last one, together with the other replies: up to `room` tokens more. `sampling`:
    /// what [`Model::step`]'s `choose` chooses them by, with the seed of the draws.
    fn write(&mut self, seat: usize, tokens: Vec<u32>, room: usize, sampling: &SamplerConfig) -> Result<(), String>;

    /// Go on with the replies until some tokens of one are certain; returns its seat and these tokens. After an error no reply is being
    /// written any more.
    fn step(&mut self, choose: &mut Choose) -> Result<(usize, Vec<u32>), String>;

    /// Write no more in a seat. It then holds every token that [`Model::step`] has told of but the last, or more.
    fn stop(&mut self, seat: usize) -> Result<Counts, String>;

    /// Positions the seat holds.
    fn held(&self, seat: usize) -> usize;

    /// Keep the first `n` positions of a seat in which nothing is written; false if it cannot go back so far (then nothing has changed).
    fn cut(&mut self, seat: usize, n: usize) -> Result<bool, String>;

    /// Feed `last`, the token after what the seat holds, and all of `ids` but the last one; the log-probability of each of `ids`.
    fn told(&mut self, seat: usize, last: u32, ids: &[u32]) -> Result<Vec<f32>, String>;

    /// The conversation in a seat, `units`, is over for now; a later prompt may go on with it.
    fn close(&mut self, seat: usize, units: &[Unit]) -> Result<(), String>;

    /// Free a seat about whose contents nothing is known.
    fn give_up(&mut self, seat: usize) -> Result<(), String>;

    /// Can the model not be used any more?
    fn dead(&self) -> bool {
        false
    }
}
