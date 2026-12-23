//! Edge inputs: clients that do not listen, controls that come late or twice, the smallest and the fullest
//! prompts, a long queue.

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Engine, Event, Job, JobHandle, JobStats, PromptUnit, SubmitError, TokenOut};
use ds_sample::rng::Xoshiro256StarStar as Rng;
use ds_sched::fake::{Fake, FakeCfg, Model};
use ds_sched::{Backend, BackendError, Config, Core, Fed, Lane, Limits, Load, Row, Sched};
use ds_state::{KvPage, Point};
use std::collections::VecDeque;
use std::sync::Arc;

fn limits(context: usize) -> Limits {
    Limits { seats: 2, lanes: 2, window: 6, slice: 4, context }
}

fn core(context: usize, queue: usize, draft: bool, seed: u64) -> Core<Fake> {
    let fake = Fake::new(FakeCfg { limits: limits(context), draft, seed, ..Default::default() });
    Core::new(fake, store(2, 16, 8), Config { queue, ..Default::default() }).unwrap()
}

/// Greedy reply to `prompt` computed from the model alone, with `forced` as the tokens from number `at` on.
fn greedy(prompt: &[u32], n: usize, at: usize, forced: &[u32]) -> Vec<u32> {
    let mut m = Model::default();
    prompt.iter().for_each(|&t| m.push(&Row::Tok(t)));
    let mut out = Vec::new();
    for k in 0..n {
        let best = ds_sample::argmax(&m.logits(32)).unwrap() as u32;
        let id = k.checked_sub(at).and_then(|i| forced.get(i).copied()).unwrap_or(best);
        out.push(id);
        m.push(&Row::Tok(id));
    }
    out
}

fn text(prompt: &[u32], max: u32) -> Job {
    job(toks(prompt.iter().copied()), max)
}

/// All events of a job whose scheduler has nothing left to do.
fn all(h: &JobHandle) -> (Vec<u32>, Vec<Event>) {
    let events: Vec<Event> = h.events.try_iter().collect();
    let ids = events.iter().filter_map(|e| if let Event::Token(t) = e { Some(t.id) } else { None }).collect();
    (ids, events)
}

fn done(events: &[Event]) -> (DoneReason, JobStats) {
    let ends = events.iter().filter(|e| matches!(e, Event::Done { .. } | Event::Failed(_))).count();
    assert_eq!(ends, 1, "{events:?}");
    match events.last() {
        Some(Event::Done { reason, stats }) => (*reason, *stats),
        e => panic!("{e:?}"),
    }
}

fn settle(c: &mut Core<Fake>) {
    let mut steps = 0;
    while c.busy() {
        c.step();
        steps += 1;
        assert!(steps < 100_000);
    }
}

#[test]
fn a_client_that_never_reads_blocks_nobody() {
    let mut c = core(4096, 4, false, 1);
    let mut j = text(&[1, 2, 3], 500);
    j.top_logprobs = u32::MAX;
    let silent = c.submit(j).unwrap();
    for k in 0..5 {
        let p = [k, 4, 5];
        let h = c.submit(text(&p, 20)).unwrap();
        settle(&mut c);
        assert_eq!(all(&h).0, greedy(&p, 20, 99, &[]));
    }
    // what is held for it is bounded by its own reply
    let (got, events) = all(&silent);
    assert_eq!(got, greedy(&[1, 2, 3], 500, 999, &[]));
    assert!(events.len() <= 500 + 3, "{}", events.len());
    assert!(events.iter().all(|e| !matches!(e, Event::Token(t) if t.top.len() != 32)));
}

#[test]
fn a_control_after_the_end_does_nothing() {
    let mut c = core(4096, 4, false, 1);
    let h = c.submit(text(&[1, 2, 3], 4)).unwrap();
    settle(&mut c);
    for control in [Control::Force { after: 1, ids: vec![5] }, Control::End { after: 0 }, Control::Cancel] {
        assert!(h.control.send(control).is_err());
    }
    assert!(!c.step());
    assert_eq!(done(&all(&h).1).0, DoneReason::MaxTokens);
    assert_eq!((c.running(), c.waiting(), c.store().seats_in_use()), (0, 0, 0));
}

/// Runs `prompt` until 6 tokens are out, sends `controls` together, runs to the end.
fn controlled(controls: Vec<Control>, draft: bool) -> (Vec<u32>, Vec<u32>, DoneReason) {
    let mut c = core(4096, 4, draft, 7);
    let h = c.submit(text(&[1, 2, 3, 4, 5], 12)).unwrap();
    let mut got = Vec::new();
    while got.len() < 6 {
        c.step();
        drain(&h, &mut got, &mut Vec::new());
    }
    let seen = ids(&got);
    controls.into_iter().for_each(|x| h.control.send(x).unwrap());
    settle(&mut c);
    let (more, events) = all(&h);
    (seen, more, done(&events).0)
}

#[test]
fn force_on_tokens_already_taken_back() {
    let p = [1, 2, 3, 4, 5];
    for draft in [false, true] {
        // the second Force names a token the first one has taken back: nothing more goes, its ids replace the first's
        let (seen, more, _) = controlled(vec![Control::Force { after: 2, ids: vec![11, 12, 13] }, Control::Force { after: 5, ids: vec![9] }], draft);
        let want = greedy(&p, 12, 2, &[9]);
        assert_eq!(more, want[2..], "draft {draft}");
        assert_eq!(seen[..2], want[..2]);
        // End past what a Force left ends at the Force's cut, with the forced ids not yet written dropped
        let (_, more, reason) = controlled(vec![Control::Force { after: 3, ids: vec![9] }, Control::End { after: 5 }], draft);
        assert_eq!((more.len(), reason), (0, DoneReason::Stop));
        // taken back to nothing: the whole reply is written again from the prompt's last position
        let (_, more, _) = controlled(vec![Control::Force { after: 0, ids: vec![] }], draft);
        assert_eq!(more, greedy(&p, 12, 99, &[]), "draft {draft}");
    }
}

#[test]
fn a_forced_id_outside_the_vocabulary_fails_that_job_only() {
    let mut c = core(4096, 4, false, 1);
    let a = c.submit(text(&[1, 2, 3], 9)).unwrap();
    let b = c.submit(text(&[4, 5, 6], 9)).unwrap();
    a.control.send(Control::Force { after: 0, ids: vec![1_000_000] }).unwrap();
    settle(&mut c);
    assert!(matches!(all(&a).1.last(), Some(Event::Failed(_))));
    assert_eq!(all(&b).0, greedy(&[4, 5, 6], 9, 99, &[]));
    assert_eq!((c.running(), c.store().seats_in_use()), (0, 0));
}

#[test]
fn a_prompt_with_nothing_new() {
    let mut c = core(4096, 4, false, 1);
    let first: Vec<u32> = (0..40).map(|i| i % 32).collect();
    let h = c.submit(text(&first, 6)).unwrap();
    settle(&mut c);
    let reply = all(&h).0;
    let turn: Vec<u32> = first.iter().chain(&reply).copied().collect();
    // the conversation as it stands, then the same again, then its beginning
    for (p, reused) in [(&turn[..], 45), (&turn[..], 45), (&first[..], 40 - 1)] {
        let h = c.submit(text(p, 6)).unwrap();
        settle(&mut c);
        let (got, events) = all(&h);
        assert_eq!(got, greedy(p, 6, 99, &[]));
        let stats = done(&events).1;
        assert!(stats.reused as usize <= reused && stats.reused as usize + 8 > reused, "{} of {}", stats.reused, p.len());
    }
}

#[test]
fn a_prompt_of_one_token() {
    let mut c = core(4096, 4, true, 3);
    for max in [8, 8, 1, 0] {
        let h = c.submit(text(&[7], max)).unwrap();
        settle(&mut c);
        let (got, events) = all(&h);
        assert_eq!(got, greedy(&[7], max as usize, 99, &[]));
        assert_eq!((done(&events).0, done(&events).1.reused), (DoneReason::MaxTokens, 0));
    }
}

#[test]
fn the_context_exactly_full() {
    let context = 32;
    for seed in 0..50 {
        let mut c = core(context, 4, true, seed);
        for n in [31, 30, 27, 26, 25, 1] {
            let p: Vec<u32> = (0..n as u32).map(|i| (i + seed as u32) % 32).collect();
            let h = c.submit(text(&p, 1000)).unwrap();
            let h2 = c.submit(text(&p[..n.max(2) - 1], 1000)).unwrap();
            settle(&mut c);
            let (got, events) = all(&h);
            assert_eq!(got, greedy(&p, context - n, 99, &[]), "seed {seed} n {n}");
            assert_eq!(done(&events).0, DoneReason::ContextFull);
            assert_eq!(done(&all(&h2).1).0, DoneReason::ContextFull);
        }
        let too_long = vec![1; context];
        assert_eq!(c.submit(text(&too_long, 1)).err(), Some(SubmitError::TooLong { got: 32, max: 31 }));
    }
}

#[test]
fn a_thousand_jobs_queued_and_cancelled() {
    let mut c = core(4096, 1000, false, 1);
    let mut jobs: Vec<Option<JobHandle>> = (0..1002).map(|k| Some(c.submit(text(&[k % 32, 2, 3], 4)).unwrap())).collect();
    assert_eq!(c.submit(text(&[1], 1)).err(), Some(SubmitError::Busy { waiting: 1002 }));
    for (k, j) in jobs.iter_mut().enumerate() {
        if k % 2 == 0 {
            j.as_ref().unwrap().control.send(Control::Cancel).unwrap();
        } else {
            *j = None;
        }
    }
    let rows = c.backend().rows();
    c.step();
    assert_eq!((c.running(), c.waiting(), c.backend().rows() - rows), (0, 0, 0));
    for j in jobs.iter().flatten() {
        assert_eq!(done(&all(j).1).0, DoneReason::Cancelled);
    }
    let h = c.submit(text(&[5, 6], 3)).unwrap();
    settle(&mut c);
    assert_eq!(all(&h).0, greedy(&[5, 6], 3, 99, &[]));
}

#[test]
fn a_thousand_jobs_on_the_thread() {
    let s = Sched::start(Config { queue: 1000, ..Default::default() }, |_| Ok((Fake::new(FakeCfg { limits: limits(4096), ..Default::default() }), store(2, 16, 8))));
    while !s.status().ready {
        std::thread::yield_now();
    }
    let jobs: Vec<JobHandle> = (0..1002).filter_map(|k| s.submit(job((0..50).map(|i| PromptUnit::Tok((i + k) % 32)).collect(), 100)).ok()).collect();
    assert!(jobs.len() >= 1000);
    for h in &jobs {
        let _ = h.control.send(Control::Cancel);
    }
    for h in &jobs {
        loop {
            match h.events.recv_timeout(std::time::Duration::from_secs(60)).expect("a last event") {
                Event::Done { .. } => break,
                Event::Failed(why) => panic!("{why}"),
                _ => {}
            }
        }
    }
    assert_eq!((s.status().running, s.status().waiting), (0, 0));
}

#[test]
fn dropping_the_handle_of_a_running_job_stops_it() {
    for steps in [1, 8] {
        let mut c = core(4096, 4, false, 1);
        let h = c.submit(text(&[3; 30], 1000)).unwrap();
        (0..steps).for_each(|_| {
            c.step();
        });
        assert_eq!(c.running(), 1);
        drop(h);
        let rows = c.backend().rows();
        c.step();
        assert_eq!((c.running(), c.busy(), c.backend().rows() - rows), (0, false, 0));
    }
}

/// Refuses its `after`th `feed` call once.
struct Refuses(Fake, u32);

impl Backend for Refuses {
    fn limits(&self) -> Limits {
        self.0.limits()
    }
    fn restore(&mut self, seat: usize, load: Load<'_>) -> Result<(), BackendError> {
        self.0.restore(seat, load)
    }
    fn feed(&mut self, lanes: &[Lane]) -> Result<Vec<Fed>, BackendError> {
        self.1 = self.1.wrapping_sub(1);
        if self.1 == 0 {
            return Err(BackendError { what: "refused".into(), dead: false });
        }
        self.0.feed(lanes)
    }
    fn truncate(&mut self, seat: usize, n: usize) -> Result<usize, BackendError> {
        self.0.truncate(seat, n)
    }
    fn kv(&mut self, seat: usize, from: usize, to: usize) -> Result<Arc<dyn KvPage>, BackendError> {
        self.0.kv(seat, from, to)
    }
    fn save(&mut self, seat: usize) -> Result<Point, BackendError> {
        self.0.save(seat)
    }
}

#[test]
fn a_failed_read_keeps_its_finished_blocks() {
    // slices of 4, blocks of 16: the 12th slice fails with 44 rows read, 32 of them in finished blocks
    let fake = Fake::new(FakeCfg { limits: limits(4096), ..Default::default() });
    let mut c = Core::new(Refuses(fake, 12), store(2, 16, 8), Config::default()).unwrap();
    let p: Vec<u32> = (0..100).map(|i| (i * 5) % 32).collect();
    let h = c.submit(text(&p, 4)).unwrap();
    while c.busy() {
        c.step();
    }
    assert!(matches!(all(&h).1.last(), Some(Event::Failed(_))));
    let h = c.submit(text(&p, 4)).unwrap();
    while c.busy() {
        c.step();
    }
    let (got, events) = all(&h);
    assert_eq!((got, done(&events).1.reused), (greedy(&p, 4, 99, &[]), 32));
}

#[test]
fn the_prompts_end_is_a_restore_point() {
    let mut c = core(4096, 4, false, 1);
    // 101 is off every stride: a next turn that does not repeat the reply must still start there
    let p: Vec<u32> = (0..101).map(|i| (i * 3) % 32).collect();
    let h = c.submit(text(&p, 10)).unwrap();
    settle(&mut c);
    let other = (all(&h).0[0] + 1) % 32;
    let next: Vec<u32> = p.iter().copied().chain([other, 2, 3]).collect();
    let h = c.submit(text(&next, 1)).unwrap();
    settle(&mut c);
    let (got, events) = all(&h);
    assert_eq!((got, done(&events).1.reused), (greedy(&next, 1, 99, &[]), 101));
}

struct Behind {
    h: JobHandle,
    job: Job,
    /// The reply as it stands in the engine: every step is followed by reading all events.
    got: Vec<TokenOut>,
    fixed: Vec<Option<u32>>,
    forced: VecDeque<u32>,
    /// Sent since the last step.
    sent: Vec<Control>,
}

/// Several controls between two steps, `after` anywhere (stale or ahead of the reply), Force on queued jobs,
/// short rings, drafts, pictures at the prompt's end. The contract, applied here by hand, says which tokens stay
/// and which ids are forced; the rest must be a fresh run's.
#[test]
fn controls_from_a_client_that_is_behind() {
    let (mut jobs, mut controls, mut stale) = (0, 0, 0);
    for seed in 0..1500u64 {
        let mut rng = Rng::new(seed);
        let mut below = move |n: u64| rng.next_u64() % n;
        let l = Limits { seats: 2, lanes: 1 + below(2) as usize, window: 1 + below(5) as usize, slice: 1 + below(9) as usize, context: 96 };
        let take_back = [usize::MAX, 3, 1][below(3) as usize];
        let fake = Fake::new(FakeCfg { limits: l, draft: below(2) == 0, take_back, seed, ..Default::default() });
        let mut c = Core::new(fake, store(2, 8, 4), Config { queue: 8, ..Default::default() }).unwrap();
        let mut talks: Vec<Vec<PromptUnit>> = vec![toks(0..20)];
        let mut open: Vec<Behind> = Vec::new();
        let mut left = 16;
        while left > 0 || !open.is_empty() {
            if left > 0 && (open.is_empty() || below(8) == 0) {
                let mut p = talks[below(talks.len() as u64) as usize].clone();
                p.truncate(1 + below(p.len() as u64) as usize);
                (0..below(12)).for_each(|_| p.push(PromptUnit::Tok(below(32) as u32)));
                if below(5) == 0 {
                    p.extend((0..5).map(|idx| PromptUnit::Pic { pic: 0, idx, tok: 30 }));
                }
                p.truncate(80);
                let mut j = job(p, below(20) as u32);
                j.pictures = vec![picture(1, 5)];
                if let Ok(h) = c.submit(j.clone()) {
                    open.push(Behind { h, job: j, got: vec![], fixed: vec![], forced: VecDeque::new(), sent: vec![] });
                    left -= 1;
                    jobs += 1;
                }
            }
            c.step();
            c.store().check_invariants().unwrap();
            let mut i = 0;
            while i < open.len() {
                let b = &mut open[i];
                // what was sent before this step was applied before anything was written in it
                let mut over = None;
                for control in std::mem::take(&mut b.sent) {
                    if over.is_some() {
                        break;
                    }
                    match control {
                        Control::Force { after, ids } => {
                            b.got.truncate(after as usize);
                            b.fixed.truncate(b.got.len());
                            b.forced = ids.into();
                        }
                        Control::End { after } => {
                            b.got.truncate(after as usize);
                            over = Some((DoneReason::Stop, b.got.len()));
                        }
                        Control::Cancel => over = Some((DoneReason::Cancelled, b.got.len())),
                    }
                }
                let mut last = None;
                for e in b.h.events.try_iter() {
                    assert!(last.is_none(), "seed {seed}: an event after the last one");
                    match e {
                        Event::Token(t) => {
                            let forced = b.forced.pop_front();
                            assert!(forced.is_none_or(|f| f == t.id), "seed {seed}: forced {forced:?}, got {}", t.id);
                            b.fixed.resize(b.got.len(), None);
                            b.fixed.push(forced);
                            b.got.push(t);
                        }
                        Event::Reading { .. } | Event::Rewound { .. } => {}
                        e => last = Some(e),
                    }
                }
                let want = expected(&b.job, &b.fixed, 32, l.context);
                assert!(matches(&b.got, &want.0), "seed {seed}: {:?} against {:?}", ids(&b.got), want.0);
                if let Some(e) = last {
                    let Event::Done { reason, stats } = e else { panic!("seed {seed}: {e:?}") };
                    assert_eq!(stats.written as usize, b.got.len(), "seed {seed}");
                    match over {
                        Some(o) => assert_eq!((reason, b.got.len()), o, "seed {seed}"),
                        None => assert_eq!((reason, b.got.len()), (want.1, want.0.len()), "seed {seed}"),
                    }
                    let mut talk = b.job.prompt.clone();
                    talk.extend(b.got.iter().map(|t| PromptUnit::Tok(t.id)));
                    talks.push(talk);
                    open.swap_remove(i);
                    continue;
                }
                assert!(over.is_none(), "seed {seed}: {over:?} was sent and the job goes on");
                while below(10) == 0 || (!b.sent.is_empty() && below(2) == 0) {
                    let after = below(b.got.len() as u64 + 4) as u32;
                    let control = match below(12) {
                        0 => Control::Cancel,
                        1 => Control::End { after },
                        _ => Control::Force { after, ids: (0..below(4)).map(|_| below(32) as u32).collect() },
                    };
                    controls += 1;
                    stale += (!b.sent.is_empty()) as usize;
                    b.h.control.send(control.clone()).unwrap();
                    b.sent.push(control);
                }
                i += 1;
            }
        }
        assert_eq!((c.running(), c.waiting(), c.store().seats_in_use()), (0, 0, 0), "seed {seed}");
    }
    println!("{jobs} jobs, {controls} controls, {stale} of them behind another one in the same step");
    assert!(jobs == 24_000 && controls > 5_000 && stale > 1_000);
}
