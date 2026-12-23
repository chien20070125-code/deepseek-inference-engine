//! Many jobs over many seeds against a fresh run of each: shared prefixes, edits, pictures, cancels, Force and
//! End with take-back, two at once, drafts, a backend that takes back only a short way, fails and dies.
//! `DS_SCHED_SEEDS` sets the number of seeds (40 jobs each).

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Event, Job, JobHandle, PromptUnit, SubmitError, TokenOut};
use ds_sample::rng::Xoshiro256StarStar as Rng;
use ds_sample::SamplerConfig;
use ds_sched::fake::{Fake, FakeCfg};
use ds_sched::{Config, Core, Limits};
use ds_state::{PointPolicy, Store, StoreConfig};

const VOCAB: usize = 32;
const PICS: u32 = 4;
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
fn span(pic: u32) -> u32 {
    3 + 3 * pic
}

/// Fresh text of `n` positions, pictures included (picture indices are global here).
fn fresh(rng: &mut Rng, n: usize, out: &mut Vec<PromptUnit>) {
    let end = out.len() + n;
    while out.len() < end {
        if chance(rng, 0.03) {
            let pic = below(rng, PICS as usize) as u32;
            let tok = if chance(rng, 0.9) { 30 } else { 31 };
            out.extend((0..span(pic)).map(|idx| PromptUnit::Pic { pic, idx, tok }));
        } else {
            out.push(PromptUnit::Tok(below(rng, VOCAB) as u32));
        }
    }
}

fn prompt(rng: &mut Rng, asked: &[Vec<PromptUnit>], talks: &[Vec<PromptUnit>], systems: &[Vec<PromptUnit>], context: usize) -> Vec<PromptUnit> {
    let kind = below(rng, 20);
    let mut p = match kind {
        0..=7 if !talks.is_empty() => {
            // the next turn of a conversation
            let mut p = talks[below(rng, talks.len())].clone();
            let n = 1 + below(rng, 12);
            fresh(rng, n, &mut p);
            p
        }
        8..=11 if !talks.is_empty() => {
            // an edit in the middle
            let mut p = talks[below(rng, talks.len())].clone();
            let at = below(rng, p.len());
            if chance(rng, 0.5) {
                p.truncate(at);
                let n = 1 + below(rng, 20);
                fresh(rng, n, &mut p);
            } else {
                p[at] = PromptUnit::Tok(below(rng, VOCAB) as u32);
            }
            p
        }
        12..=13 if !asked.is_empty() => asked[below(rng, asked.len())].clone(),
        14 if !asked.is_empty() => {
            let p = &asked[below(rng, asked.len())];
            p[..1 + below(rng, p.len())].to_vec()
        }
        _ => {
            let mut p = systems[below(rng, systems.len())].clone();
            let n = 1 + below(rng, 60);
            let n = if chance(rng, 0.1) { n * 4 } else { n };
            fresh(rng, n, &mut p);
            p
        }
    };
    // a too long prompt is refused; keep most of them inside
    if p.len() >= context {
        p.drain(..p.len() - (1 + below(rng, context - 1)));
    }
    p
}

/// The job with its own picture list, rotated: the store has to know pictures by content.
fn to_job(rng: &mut Rng, global: &[PromptUnit]) -> Job {
    let r = below(rng, PICS as usize) as u32;
    let mut j = job(
        global
            .iter()
            .map(|&u| match u {
                PromptUnit::Pic { pic, idx, tok } => PromptUnit::Pic { pic: (pic + r) % PICS, idx, tok },
                t => t,
            })
            .collect(),
        pick(rng, &[0, 1, 2, 5, 12, 30, 60]),
    );
    j.pictures = (0..PICS).map(|i| picture(((i + PICS - r) % PICS) as u8, span((i + PICS - r) % PICS))).collect();
    if chance(rng, 0.5) {
        j.sampling = SamplerConfig { temperature: 0.8, top_k: 6, repeat_penalty: 1.1, seed: below(rng, 3) as u64, ..Default::default() };
    }
    j.stop_ids = (0..pick(rng, &[0, 0, 1, 3])).map(|_| below(rng, VOCAB) as u32).collect();
    j.top_logprobs = pick(rng, &[0, 0, 3]);
    j
}

struct Client {
    handle: JobHandle,
    job: Job,
    global: Vec<PromptUnit>,
    got: Vec<TokenOut>,
    reading: Vec<(u32, u32)>,
    fixed: Vec<Option<u32>>,
    cancelled: bool,
    ended: Option<usize>,
    taken_back: bool,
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
    take_back: usize,
    failed: usize,
    busy: usize,
    dead_seeds: usize,
    reused: u64,
    prompt: u64,
    drafted: u64,
    accepted: u64,
    pairs: usize,
    windows: usize,
    rows: u64,
    /// Without controls and faults: what the jobs' own counts say was computed.
    rows_due: u64,
}

fn check_text(seed: u64, c: &Client, context: usize) -> (Vec<(u32, f32)>, DoneReason) {
    let want = expected(&c.job, &c.fixed, VOCAB, context);
    assert!(matches(&c.got, &want.0), "seed {seed} job {}: got {:?}, a fresh run gives {:?}", c.handle.id, ids(&c.got), want.0.iter().map(|x| x.0).collect::<Vec<_>>());
    want
}

fn finish(seed: u64, c: Client, last: Event, context: usize, faults: bool, t: &mut Tally) {
    let (want, reason_wanted) = check_text(seed, &c, context);
    let id = c.handle.id;
    let n = c.job.prompt.len();
    assert!(c.reading.windows(2).all(|w| w[0].0 <= w[1].0), "seed {seed} job {id}: reading went back {:?}", c.reading);
    assert!(c.reading.iter().all(|r| r.0 as usize <= n && r.1 == c.reading[0].1), "seed {seed} job {id}: {:?}", c.reading);
    match last {
        Event::Done { reason, stats } => {
            assert_eq!(stats.written as usize, c.got.len(), "seed {seed} job {id}");
            assert_eq!(stats.prompt as usize, n);
            assert!((stats.reused as usize) < n, "seed {seed} job {id}: reused {} of {n}", stats.reused);
            assert!(stats.accepted <= stats.drafted);
            t.reused += stats.reused as u64;
            t.prompt += n as u64;
            t.drafted += stats.drafted as u64;
            t.accepted += stats.accepted as u64;
            match reason {
                DoneReason::Cancelled => {
                    assert!(c.cancelled, "seed {seed} job {id}: nobody cancelled");
                    t.cancel += 1;
                }
                DoneReason::Stop if c.ended.is_some() => {
                    assert_eq!(c.got.len(), c.ended.unwrap(), "seed {seed} job {id}");
                    t.end += 1;
                }
                r => {
                    assert!(!c.cancelled && c.ended.is_none(), "seed {seed} job {id}: {r:?} after cancel or end");
                    assert_eq!((c.got.len(), r), (want.len(), reason_wanted), "seed {seed} job {id}");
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
}

/// Longest start of `p` that an earlier job has had in its conversation.
fn known(p: &[PromptUnit], before: &[Vec<PromptUnit>]) -> usize {
    before.iter().map(|b| p.iter().zip(b).take_while(|(x, y)| x == y).count()).max().unwrap_or(0)
}

/// `clean`: no controls and no faults, so that every row can be accounted for.
fn run_seed(seed: u64, clean: bool, t: &mut Tally) {
    let rng = &mut Rng::new(seed);
    let seats = 1 + below(rng, 2);
    let limits = Limits {
        seats,
        lanes: 1 + below(rng, seats),
        window: pick(rng, &[1, 2, 3, 6]),
        slice: pick(rng, &[1, 3, 8, 32]),
        context: pick(rng, &[48, 128, 400]),
    };
    let context = limits.context;
    let fake = FakeCfg {
        limits,
        vocab: VOCAB,
        take_back: if clean { usize::MAX } else { pick(rng, &[usize::MAX, usize::MAX, 4, 1]) },
        fail: if !clean && chance(rng, 0.4) { pick(rng, &[0.001, 0.01, 0.05]) } else { 0.0 },
        die: if !clean && chance(rng, 0.08) { 0.001 } else { 0.0 },
        draft: chance(rng, 0.5),
        seed,
        ..Default::default()
    };
    let faults = fake.fail > 0.0 || fake.die > 0.0;
    let block = pick(rng, &[4, 8, 16]);
    let mut store_cfg = StoreConfig {
        seats,
        block,
        points: if chance(rng, 0.5) {
            PointPolicy::uniform(pick(rng, &[2, 4, 5, 16]))
        } else {
            PointPolicy { recent_span: 24, recent_stride: 4, old_stride: 16, thin: true }
        },
        // some stores are so small that conversations are evicted all the time
        max_bytes: pick(rng, &[8 << 30, 8 << 30, 20_000, 3_000]),
        ..Default::default()
    };
    store_cfg.cost.tail_rows = pick(rng, &[0, 7, 40]);
    let cfg = Config { queue: below(rng, 7), answers_per_read: 1 + below(rng, 4) as u32, ..Default::default() };
    let queue = cfg.queue;
    let mut core = Core::new(Fake::new(fake), Store::new(store_cfg), cfg).unwrap();

    let systems: Vec<Vec<PromptUnit>> = (0..2)
        .map(|_| {
            let mut p = Vec::new();
            let n = 1 + below(rng, 30);
            fresh(rng, n, &mut p);
            p
        })
        .collect();
    let (mut asked, mut talks): (Vec<Vec<PromptUnit>>, Vec<Vec<PromptUnit>>) = (Vec::new(), Vec::new());
    let mut clients: Vec<Client> = Vec::new();
    let mut submitted = 0;
    let mut steps = 0;
    while submitted < JOBS || core.busy() || !clients.is_empty() {
        steps += 1;
        assert!(steps < 1_000_000, "seed {seed}: the scheduler does not come to an end");
        if submitted < JOBS && (chance(rng, 0.15) || !core.busy()) {
            let global = prompt(rng, &asked, &talks, &systems, context);
            let job = to_job(rng, &global);
            let free = seats - core.running();
            match core.submit(job.clone()) {
                Ok(handle) => {
                    submitted += 1;
                    t.jobs += 1;
                    if clean {
                        talks.push(global.clone());
                    }
                    asked.push(global.clone());
                    clients.push(Client { handle, job, global, got: vec![], reading: vec![], fixed: vec![], cancelled: false, ended: None, taken_back: false });
                }
                Err(SubmitError::Busy { waiting }) => {
                    assert!(waiting as usize >= queue + free, "seed {seed}: busy with {waiting} waiting");
                    t.busy += 1;
                }
                Err(SubmitError::TooLong { .. }) => assert!(global.len() >= context),
                Err(SubmitError::Down(_)) => {
                    assert!(faults && core.down().is_some());
                    submitted = JOBS;
                }
                Err(e) => panic!("seed {seed}: {e:?}"),
            }
        }
        core.step();
        core.store().check_invariants().unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let mut i = 0;
        while i < clients.len() {
            let c = &mut clients[i];
            if let Some(last) = drain(&c.handle, &mut c.got, &mut c.reading) {
                let mut c = clients.swap_remove(i);
                if clean {
                    let Event::Done { stats, .. } = &last else { panic!("seed {seed}: {last:?}") };
                    // nothing is reused that no earlier job computed
                    assert!(stats.reused as usize <= known(&c.global, &talks), "seed {seed}: reused {} of {:?}", stats.reused, c.global);
                    t.rows_due += (stats.prompt - stats.reused + stats.written.saturating_sub(1) + stats.drafted - stats.accepted) as u64;
                }
                // the conversation as the next turn would send it
                let mut talk = std::mem::take(&mut c.global);
                talk.extend(c.got.iter().map(|t| PromptUnit::Tok(t.id)));
                talks.push(talk);
                finish(seed, c, last, context, faults, t);
                continue;
            }
            // everything written so far has been seen: act on it
            if !clean && !c.cancelled && c.ended.is_none() {
                let seen = c.got.len();
                let after = if chance(rng, 0.5) || seen == 0 { seen } else { below(rng, seen + 1) };
                let x = rng.next_f64();
                if x < 0.006 {
                    let _ = c.handle.control.send(Control::Cancel);
                    c.cancelled = true;
                } else if x < 0.008 {
                    // the client goes away
                    clients.swap_remove(i);
                    t.dropped += 1;
                    continue;
                } else if x < 0.018 {
                    check_text(seed, c, context);
                    c.got.truncate(after);
                    c.handle.control.send(Control::End { after: after as u32 }).unwrap();
                    c.ended = Some(after);
                    t.take_back += (after < seen) as usize;
                } else if x < 0.06 {
                    check_text(seed, c, context);
                    let forced: Vec<u32> = (0..below(rng, 4)).map(|_| below(rng, VOCAB) as u32).collect();
                    c.got.truncate(after);
                    c.fixed.resize(after, None);
                    c.fixed.extend(forced.iter().map(|&x| Some(x)));
                    c.handle.control.send(Control::Force { after: after as u32, ids: forced }).unwrap();
                    c.taken_back |= after < seen;
                    t.force += 1;
                    t.take_back += (after < seen) as usize;
                }
            }
            i += 1;
        }
    }
    t.rows += core.backend().rows() as u64;
    t.windows += core.backend().feeds.len();
    t.pairs += core.backend().feeds.iter().filter(|f| f.len() == 2).count();
    t.dead_seeds += core.down().is_some() as usize;
    assert_eq!((core.running(), core.waiting(), core.store().seats_in_use()), (0, 0, 0), "seed {seed}");
}

#[test]
fn every_job_gets_the_text_of_a_fresh_run() {
    let seeds: u64 = std::env::var("DS_SCHED_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(700);
    let mut t = Tally::default();
    for seed in 0..seeds {
        run_seed(seed, false, &mut t);
    }
    println!("{t:#?}");
    if seeds >= 700 {
        assert!(t.jobs >= 20_000, "{}", t.jobs);
        for (what, n) in [("stop", t.stop), ("max", t.max), ("full", t.full), ("cancel", t.cancel), ("end", t.end), ("take back", t.take_back), ("failed", t.failed), ("busy", t.busy), ("dead", t.dead_seeds), ("pairs", t.pairs)] {
            assert!(n > 50 || (what == "dead" && n > 5), "too few of {what}: {n}");
        }
        assert!(t.accepted > 1000 && t.drafted > t.accepted && t.reused > t.prompt / 10);
    }
}

/// Every row computed is one the job's counts name: the prompt after what was reused, the reply without its
/// last token, and the guesses that were wrong. Nothing else is read again.
#[test]
fn no_row_is_computed_twice_without_need() {
    let mut t = Tally::default();
    for seed in 0..100 {
        run_seed(1_000_000 + seed, true, &mut t);
    }
    assert_eq!((t.rows, t.failed, t.cancel, t.end), (t.rows_due, 0, 0, 0));
    assert!(t.jobs == 4000 && t.reused > t.prompt / 5, "{t:?}");
    println!("{} jobs: {} rows computed, {} of {} prompt positions reused", t.jobs, t.rows, t.reused, t.prompt);
}
