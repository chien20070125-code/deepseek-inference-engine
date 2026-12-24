//! The contract between the serving side (`ds-serve`), the scheduler (`ds-sched`) and an engine.
//!
//! One [`Job`] is one reply. The serving side builds it, [`Engine::submit`] queues it, and the reply comes
//! back as [`Event`]s on a channel. Dropping the [`JobHandle`] cancels the job; the engine keeps the
//! conversation state it has computed so far, so a retry does not read the same rows again.

use ds_sample::SamplerConfig;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, OnceLock};

/// One position of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PromptUnit {
    /// A token id.
    Tok(u32),
    /// Row `idx` of picture `pic` (an index into [`Job::pictures`]). `tok` is the id the model sees there.
    Pic { pic: u32, idx: u32, tok: u32 },
}

/// A picture after decoding and resizing, ready for the vision encoder: `h` rows of `w` RGB pixels, 8 bit.
#[derive(Clone, Debug)]
pub struct Picture {
    pub rgb: Arc<Vec<u8>>,
    pub w: u32,
    pub h: u32,
    /// Prompt positions the picture takes.
    pub span: u32,
    /// The content key an engine derives from the pixels, shared by the copies: a picture sent again is not hashed again.
    pub key: Arc<OnceLock<[u8; 16]>>,
}

/// By what the picture is: whether an engine has hashed it yet is no part of that.
impl PartialEq for Picture {
    fn eq(&self, o: &Picture) -> bool {
        (self.w, self.h, self.span) == (o.w, o.h, o.span) && self.rgb == o.rgb
    }
}

impl Eq for Picture {}

/// One reply to write.
#[derive(Clone, Debug)]
pub struct Job {
    pub prompt: Vec<PromptUnit>,
    pub pictures: Vec<Picture>,
    pub sampling: SamplerConfig,
    /// Most tokens to write (thinking included).
    pub max_tokens: u32,
    /// The reply ends after one of these is written; it is reported as a [`TokenOut`] first.
    pub stop_ids: Vec<u32>,
    /// Report the `n` best tokens with every token written; 0 = none.
    pub top_logprobs: u32,
}

/// One token written.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenOut {
    pub id: u32,
    /// Natural-log probability under the model at temperature 1, before any filter.
    pub logprob: f32,
    /// The best tokens in falling order, [`Job::top_logprobs`] of them.
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    /// A stop id was written, or the serving side sent [`Control::End`].
    Stop,
    MaxTokens,
    /// The conversation reached the longest context.
    ContextFull,
    Cancelled,
}

/// Counts of one finished job.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JobStats {
    pub prompt: u32,
    /// Prompt positions whose state was already there.
    pub reused: u32,
    pub written: u32,
    pub read_s: f64,
    pub write_s: f64,
    /// Draft tokens checked, and accepted.
    pub drafted: u32,
    pub accepted: u32,
    /// Windows checked for it, windows run meanwhile for all replies, and the experts that the CPUs computed for those: on this PC, and on the other one.
    pub windows: u32,
    pub meanwhile: u32,
    pub on_cpu: [u32; 2],
    /// The read of its prompt was given up for another one, and begun anew later.
    pub gave_way: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Progress of the prompt: `done` of `total` positions are in the state, `reused` of them were there before.
    Reading { done: u32, reused: u32, total: u32 },
    Token(TokenOut),
    /// The answer to a [`Control::Force`], before its ids: the reply goes on behind token number `after`. Every event between the `Force`
    /// and this one is void, a [`Event::Done`] too.
    Rewound { after: u32 },
    /// Last event of a job that worked, or was cancelled. The reply is over when the handle is dropped: until then, or for a second or so,
    /// a `Force` or an `End` that crossed this event still counts.
    Done { reason: DoneReason, stats: JobStats },
    /// Last event of a job that did not work.
    Failed(String),
}

/// What the serving side can tell a running job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Control {
    /// Write these ids next instead of sampling (for example the end of a thinking block). They come back as
    /// [`Event::Token`]s behind an [`Event::Rewound`]. Tokens already sent stay: the ids follow the last token the serving side has seen
    /// when `after` is that token's number (1 = first token of the reply); later tokens are taken back.
    Force { after: u32, ids: Vec<u32> },
    /// The reply ends after token number `after`; the state is kept up to there.
    End { after: u32 },
    /// Stop now. The state is kept.
    Cancel,
}

/// A queued or running job.
pub struct JobHandle {
    pub id: u64,
    pub events: Receiver<Event>,
    pub control: Sender<Control>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SubmitError {
    /// The model is not loaded yet.
    Loading,
    /// The queue is full.
    Busy { waiting: u32 },
    /// The prompt has `got` positions, the engine takes `max`.
    TooLong { got: u32, max: u32 },
    Bad(String),
    /// The engine does not run any more.
    Down(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct EngineStatus {
    pub ready: bool,
    /// 0 to 1 while the model loads.
    pub loaded: f32,
    pub model: String,
    pub context: u32,
    pub running: u32,
    pub waiting: u32,
}

pub trait Engine: Send + Sync {
    fn submit(&self, job: Job) -> Result<JobHandle, SubmitError>;
    fn status(&self) -> EngineStatus;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hashed_picture_equals_the_same_one_not_yet_hashed() {
        let of = |byte| Picture { rgb: Arc::new(vec![byte; 3]), w: 1, h: 1, span: 1, key: Default::default() };
        let hashed = of(7);
        hashed.key.set([1; 16]).unwrap();
        assert_eq!(hashed, of(7));
        assert_ne!(hashed, of(8));
    }
}
