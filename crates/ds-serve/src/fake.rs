//! An engine that writes scripted replies at a set speed, with a byte tokenizer and a toy chat format: for the
//! tests and for trying the server by hand. No model is involved.
//!
//! The toy format: a reply is `thinking</think>answer<call NAME>{json}</call>` followed by [`STOP`].

use crate::chat::{ApiError, ChatInput, Effort, Piece, Prompt, ReplyParser, Template};
use ds_core::engine::{Control, DoneReason, Engine, EngineStatus, Event, Job, JobHandle, JobStats, PromptUnit, SubmitError, TokenOut};
use ds_core::Json;
use ds_tok::{byte_to_char, Tokenizer, TokenizerConfig, TYPE_CONTROL, TYPE_NORMAL};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, SyncSender, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const STOP: &str = "<|im_end|>";
pub const THINK_END: &str = "</think>";

/// The 256 byte tokens (id = byte), then [`STOP`] and [`THINK_END`].
pub fn byte_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    let mut types = vec![TYPE_NORMAL; tokens.len()];
    for t in [STOP, THINK_END] {
        tokens.push(t.to_string());
        types.push(TYPE_CONTROL);
    }
    let merges: [&str; 0] = [];
    Tokenizer::new(&tokens, &types, &merges, &TokenizerConfig::new("qwen35")).expect("the byte tokenizer builds")
}

/// What one job writes.
#[derive(Clone, Debug, Default)]
pub struct Script {
    pub ids: Vec<u32>,
    /// Written after forced ids.
    pub after_force: Vec<u32>,
    /// The job fails with this once `ids` are out.
    pub fail: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FakeCfg {
    pub context: u32,
    /// 0 = as fast as they go.
    pub tokens_per_s: f64,
    /// `Reading` events before the first token, this far apart.
    pub reading_steps: u32,
    pub reading_step: Duration,
    pub reused: u32,
    /// Jobs that write at once; the others wait.
    pub max_running: u32,
    pub max_waiting: u32,
    /// Nothing is written until the reader has dealt with the last token, so a [`Control`] sent for it is
    /// obeyed as by an engine that is never ahead. The barrier is an extra `Reading` event after each token.
    pub lockstep: bool,
}

impl Default for FakeCfg {
    fn default() -> FakeCfg {
        FakeCfg {
            context: 32_768,
            tokens_per_s: 0.0,
            reading_steps: 0,
            reading_step: Duration::ZERO,
            reused: 0,
            max_running: 256,
            max_waiting: 1024,
            lockstep: false,
        }
    }
}

#[derive(Default)]
struct Counts {
    /// Running and waiting.
    seats: Mutex<(u32, u32)>,
    free: Condvar,
    submitted: AtomicU64,
    ended: AtomicU64,
    cancelled: AtomicU64,
}

type Scripter = dyn Fn(&Job) -> Script + Send + Sync;

pub struct FakeEngine {
    pub cfg: FakeCfg,
    pub ready: AtomicBool,
    script: Box<Scripter>,
    counts: Arc<Counts>,
    last: Mutex<Option<Job>>,
}

impl FakeEngine {
    pub fn new(cfg: FakeCfg, script: impl Fn(&Job) -> Script + Send + Sync + 'static) -> FakeEngine {
        FakeEngine { cfg, ready: AtomicBool::new(true), script: Box::new(script), counts: Arc::default(), last: Mutex::new(None) }
    }

    /// Jobs submitted and not yet over.
    pub fn open_jobs(&self) -> u64 {
        self.counts.submitted.load(Ordering::SeqCst) - self.counts.ended.load(Ordering::SeqCst)
    }

    pub fn submitted(&self) -> u64 {
        self.counts.submitted.load(Ordering::SeqCst)
    }

    pub fn cancelled(&self) -> u64 {
        self.counts.cancelled.load(Ordering::SeqCst)
    }

    pub fn last_job(&self) -> Option<Job> {
        self.last.lock().unwrap().clone()
    }
}

impl Engine for FakeEngine {
    fn submit(&self, job: Job) -> Result<JobHandle, SubmitError> {
        if !self.ready.load(Ordering::SeqCst) {
            return Err(SubmitError::Loading);
        }
        if job.prompt.len() as u64 > self.cfg.context as u64 {
            return Err(SubmitError::TooLong { got: job.prompt.len() as u32, max: self.cfg.context });
        }
        {
            let mut seats = self.counts.seats.lock().unwrap();
            if seats.0 + seats.1 >= self.cfg.max_running.saturating_add(self.cfg.max_waiting) {
                return Err(SubmitError::Busy { waiting: seats.1 });
            }
            seats.1 += 1;
        }
        let script = (self.script)(&job);
        *self.last.lock().unwrap() = Some(job.clone());
        let id = self.counts.submitted.fetch_add(1, Ordering::SeqCst) + 1;
        let (events_tx, events) = if self.cfg.lockstep {
            let (tx, rx) = sync_channel(0);
            (Out::Step(tx), rx)
        } else {
            let (tx, rx) = channel();
            (Out::Free(tx), rx)
        };
        let (control, control_rx) = channel();
        let (cfg, counts) = (self.cfg.clone(), self.counts.clone());
        thread::spawn(move || run(cfg, counts, job, script, events_tx, control_rx));
        Ok(JobHandle { id, events, control })
    }

    fn status(&self) -> EngineStatus {
        let (running, waiting) = *self.counts.seats.lock().unwrap();
        let ready = self.ready.load(Ordering::SeqCst);
        EngineStatus { ready, loaded: if ready { 1.0 } else { 0.5 }, model: "fake".into(), context: self.cfg.context, running, waiting }
    }
}

enum Out {
    Free(Sender<Event>),
    Step(SyncSender<Event>),
}

impl Out {
    fn send(&self, e: Event) -> bool {
        match self {
            Out::Free(tx) => tx.send(e).is_ok(),
            Out::Step(tx) => tx.send(e).is_ok(),
        }
    }
}

struct Writer {
    control: Receiver<Control>,
    queue: VecDeque<u32>,
    after_force: Vec<u32>,
    written: u32,
    /// Forces that have no answer yet.
    rewound: VecDeque<u32>,
}

impl Writer {
    /// Takes one control message; `Some` = the job is over.
    fn apply(&mut self, c: Control) -> Option<DoneReason> {
        match c {
            Control::Cancel => return Some(DoneReason::Cancelled),
            Control::End { .. } => return Some(DoneReason::Stop),
            Control::Force { after, ids } => {
                self.written = after.min(self.written);
                self.rewound.push_back(after);
                self.queue = ids.into_iter().chain(self.after_force.drain(..)).collect();
            }
        }
        None
    }

    /// Waits until `due`, obeying what arrives.
    fn wait(&mut self, due: Instant) -> Option<DoneReason> {
        loop {
            let left = due.saturating_duration_since(Instant::now());
            let got = if left.is_zero() {
                self.control.try_recv().map_err(|e| match e {
                    TryRecvError::Empty => RecvTimeoutError::Timeout,
                    TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
                })
            } else {
                self.control.recv_timeout(left)
            };
            match got {
                Ok(c) => {
                    if let Some(r) = self.apply(c) {
                        return Some(r);
                    }
                }
                Err(RecvTimeoutError::Timeout) => return None,
                Err(RecvTimeoutError::Disconnected) => return Some(DoneReason::Cancelled),
            }
        }
    }
}

fn run(cfg: FakeCfg, counts: Arc<Counts>, job: Job, script: Script, events: Out, control: Receiver<Control>) {
    let mut w = Writer { control, queue: script.ids.into(), after_force: script.after_force, written: 0, rewound: VecDeque::new() };
    let total = job.prompt.len() as u32;
    let reused = cfg.reused.min(total);
    let mut seated = false;
    let mut stats = JobStats { prompt: total, reused, ..JobStats::default() };
    let reason = 'job: {
        {
            let mut seats = counts.seats.lock().unwrap();
            while seats.0 >= cfg.max_running {
                seats = counts.free.wait_timeout(seats, Duration::from_millis(10)).unwrap().0;
                if let Some(r) = w.wait(Instant::now()) {
                    break 'job Some(r);
                }
            }
            seats.0 += 1;
            seats.1 -= 1;
            seated = true;
        }
        let read_from = Instant::now();
        for k in 1..=cfg.reading_steps {
            if let Some(r) = w.wait(Instant::now() + cfg.reading_step) {
                break 'job Some(r);
            }
            let done = reused + ((total - reused) as u64 * k as u64 / cfg.reading_steps as u64) as u32;
            events.send(Event::Reading { done, reused, total });
        }
        stats.read_s = read_from.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut paced = 0u64;
        loop {
            paced += 1;
            let due = match cfg.tokens_per_s {
                s if s > 0.0 => start + Duration::from_secs_f64(paced as f64 / s),
                _ => start,
            };
            if let Some(r) = w.wait(due) {
                break 'job Some(r);
            }
            w.rewound.drain(..).for_each(|after| {
                events.send(Event::Rewound { after });
            });
            stats.write_s = start.elapsed().as_secs_f64();
            if w.written >= job.max_tokens {
                break 'job Some(DoneReason::MaxTokens);
            }
            let Some(id) = w.queue.pop_front() else { break 'job script.fail.is_none().then_some(DoneReason::Stop) };
            w.written += 1;
            let top = (0..job.top_logprobs).map(|k| (if k == 0 { id } else { 64 + k }, -0.5 - k as f32)).collect();
            events.send(Event::Token(TokenOut { id, logprob: -0.5, top }));
            if cfg.lockstep {
                events.send(Event::Reading { done: total, reused, total });
                if let Some(r) = w.wait(Instant::now()) {
                    break 'job Some(r);
                }
            }
            if job.stop_ids.contains(&id) {
                break 'job Some(DoneReason::Stop);
            }
        }
    };
    {
        let mut seats = counts.seats.lock().unwrap();
        if seated {
            seats.0 -= 1;
        } else {
            seats.1 -= 1;
        }
    }
    counts.free.notify_all();
    if reason == Some(DoneReason::Cancelled) {
        counts.cancelled.fetch_add(1, Ordering::SeqCst);
    }
    counts.ended.fetch_add(1, Ordering::SeqCst);
    stats.written = w.written;
    events.send(match reason {
        Some(reason) => Event::Done { reason, stats },
        None => Event::Failed(script.fail.unwrap_or_default()),
    });
}

/// The toy chat format. The prompt is `role: text` lines; a picture takes its span of positions.
pub struct FakeTemplate;

impl Template for FakeTemplate {
    fn encode(&self, tok: &Tokenizer, chat: &ChatInput) -> Result<Prompt, ApiError> {
        let mut units = Vec::new();
        let mut pic = 0;
        let text = |units: &mut Vec<PromptUnit>, s: &str| units.extend(tok.encode(s, false).into_iter().map(PromptUnit::Tok));
        for m in &chat.messages {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("");
            text(&mut units, &format!("{role}: "));
            match m.get("content") {
                Some(Json::Str(s)) => text(&mut units, s),
                Some(Json::Arr(parts)) => {
                    for p in parts {
                        if let Some(s) = p.get("text").and_then(Json::as_str) {
                            text(&mut units, s);
                        } else if matches!(p.get("type").and_then(Json::as_str), Some("image_url" | "input_image" | "image")) {
                            let span = chat.picture_spans.get(pic as usize).copied().unwrap_or(0);
                            units.extend((0..span).map(|idx| PromptUnit::Pic { pic, idx, tok: 0 }));
                            pic += 1;
                        }
                    }
                }
                _ => {}
            }
            text(&mut units, "\n");
        }
        Ok(Prompt { units, in_thinking: chat.effort.is_some_and(|e| e != Effort::Off) })
    }

    fn parser(&self, _chat: &ChatInput, in_thinking: bool) -> Box<dyn ReplyParser> {
        Box::new(FakeParser { state: if in_thinking { State::Thinking } else { State::Text }, held: String::new(), calls: 0 })
    }

    fn stop_ids(&self, tok: &Tokenizer) -> Vec<u32> {
        tok.token_id(STOP).into_iter().collect()
    }

    fn close_thinking(&self, tok: &Tokenizer) -> Vec<u32> {
        tok.encode(THINK_END, true)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Thinking,
    Text,
    Args,
}

struct FakeParser {
    state: State,
    held: String,
    calls: u32,
}

/// Bytes of `s` that cannot be the start of `marker`.
fn safe(s: &str, marker: &str) -> usize {
    let from = (1..marker.len()).rev().find(|&k| s.ends_with(&marker[..k])).unwrap_or(0);
    s.len() - from
}

impl FakeParser {
    fn part(&self, text: String) -> Piece {
        match self.state {
            State::Thinking => Piece::Thinking(text),
            State::Text => Piece::Text(text),
            State::Args => Piece::CallArgs { index: self.calls - 1, json: text },
        }
    }

    fn cut(&mut self, to: usize, out: &mut Vec<Piece>) {
        if to > 0 {
            let text = self.held.drain(..to).collect();
            out.push(self.part(text));
        }
    }
}

impl ReplyParser for FakeParser {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held += text;
        let mut out = Vec::new();
        loop {
            let marker = match self.state {
                State::Thinking => THINK_END,
                State::Text => "<call ",
                State::Args => "</call>",
            };
            let Some(at) = self.held.find(marker) else {
                self.cut(safe(&self.held, marker), &mut out);
                return out;
            };
            if self.state == State::Text {
                let Some(end) = self.held[at..].find('>') else {
                    self.cut(at, &mut out);
                    return out;
                };
                self.cut(at, &mut out);
                let name = self.held[marker.len()..end].to_string();
                self.held.drain(..=end);
                out.push(Piece::CallStart { index: self.calls, id: format!("call_{}", self.calls), name });
                self.calls += 1;
                self.state = State::Args;
            } else {
                self.cut(at, &mut out);
                self.held.drain(..marker.len());
                if self.state == State::Args {
                    out.push(Piece::CallEnd { index: self.calls - 1 });
                }
                self.state = State::Text;
            }
        }
    }

    fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        self.cut(self.held.len(), &mut out);
        out
    }

    fn in_thinking(&self) -> bool {
        self.state == State::Thinking
    }

    fn has_calls(&self) -> bool {
        self.calls > 0 && self.state != State::Args
    }
}
