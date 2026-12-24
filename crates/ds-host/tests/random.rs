//! Many jobs over many seeds, each against its text alone: conversations that go on, edits, cancels, Force and End with tokens taken back, two at
//! once, a model that goes back only a short way, and one that fails. `DS_HOST_SEEDS` sets the number of seeds (40 jobs each).

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Event, Job, JobHandle, SubmitError};
use ds_host::{Config, Core, Model};
use ds_sample::rng::Xoshiro256StarStar as Rng;
use ds_sample::SamplerConfig;
use std::time::Duration;

const JOBS: usize = 40;

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}
fn chance(rng: &mut Rng, p: f64) -> bool {
    rng.next_f64() < p
}
fn pick<T: Copy>(rng: &mut Rng, v: &[T]) -> T {
    v[below(rng, v.len())]
}
fn fresh(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| below(rng, VOCAB) as u32).collect()
}

struct Client {
    handle: JobHandle,
    job: Job,
    prompt: Vec<u32>,
    seen: Seen,
    fixed: Vec<Option<u32>>,
    cancelled: bool,
    ended: Option<usize>,
}

#[derive(Default, Debug)]
struct Tally {
    jobs: usize,
    stop: usize,
    max: usize,
    full: usize,
    cancel: usize,
    dropped: usize,
    end: usize,
    force: usize,
    revived: usize,
    failed: usize,
    busy: usize,
    reused: u64,
    prompt: u64,
    windows: usize,
    gave_way: usize,
}

fn run_seed(seed: u64, clean: bool, t: &mut Tally) {
    let rng = &mut Rng::new(seed);
    let context = pick(rng, &[48, 128, 400]);
    let fake = FakeCfg {
        seats: 1 + below(rng, 3),
        context,
        back: if clean { usize::MAX } else { pick(rng, &[usize::MAX, 8, 3, 0]) },
        fail: if !clean && chance(rng, 0.4) { pick(rng, &[0.001, 0.01, 0.05]) } else { 0.0 },
        steps: pick(rng, &[0, 1, 3, 12]),
        quick: pick(rng, &[0, 2, 9, 40]),
        anew: pick(rng, &[false, true]),
        one_block: pick(rng, &[false, true]),
        seed,
        ..Default::default()
    };
    let (faults, seats) = (fake.fail > 0.0, fake.seats);
    let cfg = Config { queue: below(rng, 7), share: pick(rng, &[0.0, 1.0]), turn: pick(rng, &[Duration::ZERO, Duration::from_micros(200), Duration::from_secs(9)]), linger: Duration::from_secs(3600), hold: pick(rng, &[Duration::ZERO, Duration::from_micros(300), Duration::from_secs(9)]), ..Default::default() };
    let queue = cfg.queue;
    let mut core = Core::new(Fake::new(fake), cfg);
    let mut talks: Vec<Vec<u32>> = Vec::new();
    let mut clients: Vec<Client> = Vec::new();
    let (mut submitted, mut steps) = (0, 0);
    while submitted < JOBS || core.busy() || !clients.is_empty() {
        steps += 1;
        assert!(steps < 1_000_000, "seed {seed}: the host does not come to an end");
        if submitted < JOBS && (chance(rng, 0.15) || !core.busy()) {
            let mut prompt = match below(rng, 10) {
                0..=4 if !talks.is_empty() => talks[below(rng, talks.len())].clone(),
                5 if !talks.is_empty() => {
                    let p = &talks[below(rng, talks.len())];
                    p[..below(rng, p.len())].to_vec()
                }
                _ => Vec::new(),
            };
            let n = 1 + below(rng, 30);
            prompt.extend(fresh(rng, n));
            if prompt.len() >= context && chance(rng, 0.9) {
                prompt.drain(..prompt.len() - (1 + below(rng, context - 1)));
            }
            let mut j = job(prompt.iter().copied(), pick(rng, &[0, 1, 2, 5, 12, 30, 60, 130]));
            if chance(rng, 0.5) {
                j.sampling = SamplerConfig { temperature: 0.8, top_k: 6, repeat_penalty: 1.1, seed: below(rng, 3) as u64, ..Default::default() };
            }
            j.stop_ids = (0..pick(rng, &[0, 0, 1, 3])).map(|_| below(rng, VOCAB) as u32).collect();
            j.top_logprobs = pick(rng, &[0, 0, 3]);
            let free = seats - core.running();
            match core.submit(j.clone()) {
                Ok(handle) => {
                    submitted += 1;
                    t.jobs += 1;
                    clients.push(Client { handle, job: j, prompt, seen: Seen::default(), fixed: vec![], cancelled: false, ended: None });
                }
                Err(SubmitError::Busy { waiting }) => {
                    assert!(waiting as usize >= queue + free, "seed {seed}: busy with {waiting} waiting");
                    t.busy += 1;
                }
                Err(SubmitError::TooLong { .. }) => assert!(prompt.len() >= context),
                Err(e) => panic!("seed {seed}: {e:?}"),
            }
        }
        core.step();
        let mut i = 0;
        while i < clients.len() {
            let c = &mut clients[i];
            let over = c.seen.take(&c.handle);
            let id = c.handle.id;
            let (want, reason) = expected(&c.job, &c.fixed, context);
            assert!(matches(&c.seen.got, &want), "seed {seed} job {id}: {:?} instead of {:?}", ids(&c.seen.got), want.iter().map(|x| x.0).collect::<Vec<_>>());
            assert!(c.seen.got.iter().all(|t| t.top.len() <= c.job.top_logprobs as usize));
            // everything written so far has been seen: act on it, also when the reply has come to its end by itself
            let failed = matches!(c.seen.last, Some(Event::Failed(_)));
            if !clean && !failed && !c.cancelled && c.ended.is_none() && c.seen.open.is_empty() {
                let n = c.seen.got.len();
                let after = if chance(rng, 0.5) || n == 0 { n } else { below(rng, n + 1) };
                let x = rng.next_f64();
                if x < 0.006 {
                    c.handle.control.send(Control::Cancel).unwrap();
                    c.cancelled = true;
                    c.seen.last = if over { c.seen.last.take() } else { None };
                } else if x < 0.008 {
                    clients.swap_remove(i);
                    t.dropped += 1;
                    continue;
                } else if x < 0.018 {
                    c.seen.got.truncate(after);
                    c.handle.control.send(Control::End { after: after as u32 }).unwrap();
                    c.ended = Some(after);
                } else if x < if over { 0.3 } else { 0.06 } {
                    let n = below(rng, 4);
                    let forced = fresh(rng, n);
                    c.seen.got.truncate(after);
                    c.seen.open.push(after as u32);
                    c.fixed.resize(after, None);
                    c.fixed.extend(forced.iter().map(|&x| Some(x)));
                    c.handle.control.send(Control::Force { after: after as u32, ids: forced }).unwrap();
                    t.force += 1;
                    t.revived += over as usize;
                    i += 1;
                    continue;
                }
            }
            if !over {
                i += 1;
                continue;
            }
            let c = clients.swap_remove(i);
            assert!(c.seen.reading.windows(2).all(|w| w[0].0 <= w[1].0) && c.seen.reading.iter().all(|r| r.1 == c.seen.reading[0].1), "seed {seed} job {id}: {:?}", c.seen.reading);
            match c.seen.last.as_ref().unwrap() {
                Event::Done { reason: r, stats } => {
                    t.reused += stats.reused as u64;
                    t.prompt += stats.prompt as u64;
                    t.gave_way += stats.gave_way as usize;
                    assert!(stats.reused < stats.prompt && stats.prompt as usize == c.prompt.len());
                    match (r, c.ended) {
                        (DoneReason::Cancelled, _) => {
                            assert!(c.cancelled);
                            t.cancel += 1;
                        }
                        // it may have come to its end by itself before
                        (_, Some(n)) => {
                            assert_eq!(c.seen.got.len(), n, "seed {seed} job {id}");
                            t.end += 1;
                        }
                        (&r, None) => {
                            assert_eq!((c.seen.got.len(), r), (want.len(), reason), "seed {seed} job {id}");
                            assert_eq!(stats.written as usize, want.len());
                            match r {
                                DoneReason::Stop => t.stop += 1,
                                DoneReason::MaxTokens => t.max += 1,
                                _ => t.full += 1,
                            }
                        }
                    }
                }
                Event::Failed(why) => {
                    assert!(faults && why.starts_with("fake:"), "seed {seed} job {id}: failed: {why}");
                    t.failed += 1;
                }
                _ => unreachable!(),
            }
            let mut talk = c.prompt;
            talk.extend(c.seen.got.iter().map(|t| t.id));
            talks.push(talk);
        }
    }
    assert_eq!((core.running(), core.waiting(), core.model().free()), (0, 0, seats), "seed {seed}");
    assert!(core.model().seats() == seats);
    t.windows += core.model().windows.len();
}

fn seeds() -> u64 {
    std::env::var("DS_HOST_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(400)
}

#[test]
fn every_job_gets_its_own_text() {
    let mut t = Tally::default();
    (0..seeds()).for_each(|s| run_seed(s, false, &mut t));
    println!("{t:?}");
    assert!([t.stop, t.max, t.full, t.cancel, t.dropped, t.end, t.force, t.revived, t.failed, t.busy, t.gave_way].iter().all(|&n| n > 0), "{t:?}");
}

#[test]
fn undisturbed_jobs_all_work() {
    let mut t = Tally::default();
    (0..seeds()).for_each(|s| run_seed(1_000_000 + s, true, &mut t));
    println!("{t:?}");
    assert_eq!((t.failed, t.cancel, t.end), (0, 0, 0));
    assert!(t.reused * 5 > t.prompt, "conversations are taken up again: {t:?}");
}
