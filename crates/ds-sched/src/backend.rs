//! What the scheduler needs from one model on its devices.

use ds_core::engine::Picture;
use ds_state::{Blob, Key128, KvPage, KvRun, Point};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Conversations that can be held at once. The store must have the same number of seats.
    pub seats: usize,
    /// Conversations one `feed` call can take while writing (1 or more).
    pub lanes: usize,
    /// Most rows of one writing `feed` call, all lanes together (draft rows included).
    pub window: usize,
    /// Most rows of one reading `feed` call (one lane). A read slice delays the answers beside it by its
    /// whole length, so choose about the time of one window.
    pub slice: usize,
    /// Longest conversation in positions.
    pub context: usize,
}

/// One position to compute.
#[derive(Clone, Debug)]
pub enum Row {
    Tok(u32),
    /// Position `idx` of a picture. `key` identifies the pixels (for a cache of encoder outputs).
    Pic { picture: Arc<Picture>, key: Key128, idx: u32, tok: u32 },
}

/// The rows of one conversation in one `feed` call.
#[derive(Debug)]
pub struct Lane {
    pub seat: usize,
    /// Position of `rows[0]`; the seat holds exactly the positions before it.
    pub at: usize,
    pub rows: Vec<Row>,
    /// Logits are wanted for `rows[logits_from..]` (`rows.len()` = none).
    pub logits_from: usize,
    /// Positions `p` (`at < p <= at + rows.len()`, rising) at which a restore point is wanted: the state after
    /// the rows before `p`.
    pub points: Vec<usize>,
    /// Prompt positions that still follow these rows in this read (0 while writing). A backend that runs early
    /// rows of a long read on some of its layers only decides by this.
    pub ahead: usize,
}

/// What a `feed` call gives for one lane.
pub struct Fed {
    /// One vector per row from `logits_from`: the next-token logits after that row.
    pub logits: Vec<Vec<f32>>,
    /// The points asked for, as `(position, state)`. A backend may leave some out.
    pub points: Vec<(usize, Point)>,
}

/// How to put a seat at position `pos` of a stored conversation.
pub struct Load<'a> {
    /// The seat already holds the rows of positions `0..keep` of this conversation (`keep <= pos`).
    pub keep: usize,
    pub pos: usize,
    /// KV rows of positions `0..pos`, in order, without gaps.
    pub runs: &'a [KvRun],
    /// The restore point taken at `pos`; `None` when `pos == 0` (a new conversation).
    pub point: Option<&'a Arc<dyn Blob>>,
}

#[derive(Clone, Debug)]
pub struct BackendError {
    pub what: String,
    /// The backend cannot be used any more.
    pub dead: bool,
}

/// One model on its devices. All calls come from one thread. After a call failed, the seats it named may be in
/// any state (the scheduler loads them again); other seats must be unchanged.
pub trait Backend {
    fn limits(&self) -> Limits;

    fn restore(&mut self, seat: usize, load: Load<'_>) -> Result<(), BackendError>;

    /// Compute the rows of `lanes` (each another seat); one `Fed` per lane.
    fn feed(&mut self, lanes: &[Lane]) -> Result<Vec<Fed>, BackendError>;

    /// Take rows back: keep at most the first `n` positions. Returns where the seat stands now: `n`, or less
    /// when the backend cannot go back exactly that far (the scheduler then feeds the rows again). The rows
    /// before the returned position stay. A seat that holds less than `n` stays as it is.
    fn truncate(&mut self, seat: usize, n: usize) -> Result<usize, BackendError>;

    /// The KV rows of positions `[from, to)` of the seat, as a copy that outlives the seat.
    fn kv(&mut self, seat: usize, from: usize, to: usize) -> Result<Arc<dyn KvPage>, BackendError>;

    /// A restore point at the seat's current position, as a copy.
    fn save(&mut self, seat: usize) -> Result<Point, BackendError>;

    /// Guesses for the tokens that follow `last`, the token about to be fed to `seat`; at most `max`. The
    /// scheduler feeds `last` and the guesses in one lane, keeps the rows that match the sampled tokens and
    /// takes the rest back with `truncate`.
    fn draft(&mut self, _seat: usize, _last: u32, _max: usize) -> Vec<u32> {
        Vec::new()
    }
}
