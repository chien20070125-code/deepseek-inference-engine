//! ds-sched: from jobs to windows.
//!
//! [`Sched`] is the [`ds_core::engine::Engine`]: one thread that owns a [`Backend`] (one model on its devices),
//! a [`ds_state::Store`] (conversations, restore points, seats) and the queue. [`Core`] is the same scheduler
//! without the thread: the caller runs it step by step (tests, simulations).
//!
//! One step is one backend call. Rules:
//! - A job is *reading* while more than one position of its conversation is not in its seat, else *writing*.
//! - Writing goes first. While both kinds are there, one read slice runs after every
//!   [`Config::answers_per_read`] writing windows. Two readers take turns.
//! - Up to [`Limits::lanes`] writers share one window; with fewer lanes they take turns.
//! - The prompt's rows go into the store while they are read (at block ends and at the end of the prompt), the
//!   reply's rows when the job ends: until then `Force` / `End` may take them back.
//! - The draw for token `k` of a reply uses [`token_seed`]`(seed, k)`, so tokens taken back, draft rows and the
//!   window shape do not change the text.

mod backend;
mod core;
pub mod fake;
mod sched;

pub use crate::core::{token_seed, Core};
pub use backend::{Backend, BackendError, Fed, Lane, Limits, Load, Row};
pub use sched::Sched;

/// Settings of the scheduler.
#[derive(Clone, Debug)]
pub struct Config {
    /// Name reported by `status()`.
    pub model: String,
    /// Jobs that may wait for a seat; one more gets `SubmitError::Busy`.
    pub queue: usize,
    /// Writing windows between two read slices while answers and reads are both there (at least 1). With
    /// slices as long as a window, an answer runs at `n / (n + 1)` of its speed beside a read.
    pub answers_per_read: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config { model: "model".into(), queue: 16, answers_per_read: 4 }
    }
}
