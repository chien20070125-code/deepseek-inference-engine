//! One rule each.

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Engine, Event, JobHandle, SubmitError};
use ds_host::{Config, Core, Host};
use ds_sample::SamplerConfig;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn core(fake: FakeCfg, cfg: Config) -> Core<Fake> {
    Core::new(Fake::new(fake), cfg)
}

/// Until the job has ended, or the steps are at an end.
fn run(c: &mut Core<Fake>, h: &JobHandle, s: &mut Seen) {
    for _ in 0..100_000 {
        if s.take(h) {
            return;
        }
        c.step();
    }
    panic!("no end: {} tokens", s.got.len());
}

fn done(s: &Seen) -> DoneReason {
    match &s.last {
        Some(Event::Done { reason, .. }) => *reason,
        e => panic!("{e:?}"),
    }
}

fn long(tag: u32, n: u32) -> impl Iterator<Item = u32> {
    (0..n).map(move |i| (i * i + tag) % VOCAB as u32)
}

/// Of two long prompts the shorter one goes first, whichever came first, and the other one goes on where it was interrupted. A prompt that has
/// waited too long has its turn all the same.
#[test]
fn the_shorter_prompt_goes_first() {
    let fake = FakeCfg { seats: 3, slow: Duration::from_millis(1), steps: 40, quick: 10, ..Default::default() };
    for turn in [Duration::from_secs(60), Duration::from_millis(12)] {
        let mut c = core(fake.clone(), Config { turn, ..Default::default() });
        let (a, b) = (job(long(1, 3000), 4), job(long(2, 500), 4));
        let ha = c.submit(a.clone()).unwrap();
        for _ in 0..8 {
            c.step();
        }
        let hb = c.submit(b.clone()).unwrap();
        let (mut sa, mut sb) = (Seen::default(), Seen::default());
        run(&mut c, &hb, &mut sb);
        assert!(!sa.take(&ha) && sa.got.is_empty(), "the long prompt was read first");
        run(&mut c, &ha, &mut sa);
        for (j, s) in [(&a, &sa), (&b, &sb)] {
            assert_eq!(ids(&s.got), expected(j, &[], 4096).0.iter().map(|w| w.0).collect::<Vec<_>>());
            // what the client is told of its prompt never goes back, and ends with all of it
            assert!(s.reading.windows(2).all(|w| w[0].0 <= w[1].0) && s.reading.last().unwrap().0 as usize == j.prompt.len());
        }
        let r = &c.model().reads;
        let of_a: Vec<_> = r.iter().filter(|r| r.2 == 3000).collect();
        assert!(of_a.len() > 1 && of_a.windows(2).all(|w| w[0].1 < w[1].1), "{r:?}");
        if turn.as_secs() > 0 {
            assert_eq!((r.len(), c.model().pauses), (3, 1), "{r:?}");
        } else {
            assert!(c.model().pauses > 2, "nobody had to wait less: {r:?}");
        }
    }
}

/// A read of 30 steps, beside a reply, a short prompt that comes later, and a client that leaves.
#[test]
fn a_long_read_leaves_room_for_the_others() {
    let fake = FakeCfg { seats: 3, slow: Duration::from_millis(1), steps: 30, quick: 40, ..Default::default() };
    let mut c = core(fake, Config { share: 1.0, ..Default::default() });
    let a = c.submit(job(long(1, 30), 4000)).unwrap();
    let mut reply = Seen::default();
    while reply.got.is_empty() {
        c.step();
        reply.take(&a);
    }
    // one step of the read, one window
    let before = c.model().windows.len();
    let b = c.submit(job(long(2, 1000), 1)).unwrap();
    run(&mut c, &b, &mut Seen::default());
    let w = c.model().windows.len() - before;
    assert!((20..=45).contains(&w), "{w} windows beside 30 steps of the same length");
    // the longest that the reply waited: no two steps without a window between them
    drop(b);
    c.step();

    // a short prompt that comes while a long one is read has its reply first
    let b = c.submit(job(long(3, 1000), 5)).unwrap();
    for _ in 0..6 {
        c.step();
    }
    let short = job(long(4, 25), 3);
    let s = c.submit(short.clone()).unwrap();
    let (mut seen_long, mut seen_short) = (Seen::default(), Seen::default());
    run(&mut c, &s, &mut seen_short);
    assert!(!seen_long.take(&b) && seen_long.got.is_empty(), "the short prompt waited for the long one");
    assert_eq!(ids(&seen_short.got), expected(&short, &[], 4096).0.iter().map(|w| w.0).collect::<Vec<_>>());
    drop(s);

    // the client of the long one leaves: its seat is free with the next step, and what was read is kept
    let kept = c.model().kept.len();
    b.control.send(Control::Cancel).unwrap();
    c.step();
    assert!(seen_long.take(&b) && done(&seen_long) == DoneReason::Cancelled);
    let k = &c.model().kept;
    assert!(k[kept..].iter().any(|u| (33..1000).contains(&u.len())), "{:?}", k[kept..].iter().map(Vec::len).collect::<Vec<_>>());
    assert_eq!(c.running(), 1);
    // and the reply was not disturbed by any of this
    reply.take(&a);
    let (want, _) = expected(&job(long(1, 30), 4000), &[], 4096);
    assert!(reply.got.len() > 50 && matches(&reply.got, &want));
}

#[test]
fn a_force_that_crosses_the_end_brings_the_reply_back() {
    let mut c = core(FakeCfg::default(), Config { linger: Duration::from_secs(3600), ..Default::default() });
    let mut j = job(long(3, 20), 100);
    let (want, _) = expected(&j, &[], 4096);
    j.stop_ids = vec![want[9].0];
    let end = want.iter().position(|w| w.0 == want[9].0).unwrap() + 1;
    let h = c.submit(j.clone()).unwrap();
    let mut s = Seen::default();
    run(&mut c, &h, &mut s);
    assert_eq!((s.got.len(), done(&s)), (end, DoneReason::Stop));
    // the serving side has found out about something at the third token only now
    s.got.truncate(3);
    s.open.push(3);
    h.control.send(Control::Force { after: 3, ids: vec![5, 6, 7] }).unwrap();
    let fixed = [None, None, None, Some(5), Some(6), Some(7)];
    run(&mut c, &h, &mut s);
    let (want, reason) = expected(&j, &fixed, 4096);
    assert_eq!((ids(&s.got), done(&s)), (want.iter().map(|w| w.0).collect(), reason));
    // an end that crosses the end: what is kept of the conversation stops there
    h.control.send(Control::End { after: 4 }).unwrap();
    c.step();
    assert!(!c.busy() && c.model().kept.last().unwrap().len() == 24, "{}", c.model().kept.last().unwrap().len());
    assert!(!s.take(&h) || done(&s) == reason, "one end is enough");
}

#[test]
fn a_seat_is_free_when_the_handle_is_dropped_or_after_a_while() {
    let mut c = core(FakeCfg { seats: 1, ..Default::default() }, Config { linger: Duration::from_millis(30), ..Default::default() });
    let a = c.submit(job(long(4, 9), 5)).unwrap();
    let b = c.submit(job(long(5, 9), 5)).unwrap();
    run(&mut c, &a, &mut Seen::default());
    assert!(!c.step() && c.waiting() == 1, "the first job may still be wanted");
    drop(a);
    c.step();
    assert_eq!((c.waiting(), c.running()), (0, 1));
    run(&mut c, &b, &mut Seen::default());
    assert!(!c.step() && c.busy());
    std::thread::sleep(Duration::from_millis(40));
    c.step();
    assert!(!c.busy() && c.model().free() == 1);
    drop(b);
}

#[test]
fn a_seat_that_cannot_go_back_is_read_again() {
    let mut c = core(FakeCfg { back: 2, ..Default::default() }, Config::default());
    let j = job(long(6, 40), 60);
    let h = c.submit(j.clone()).unwrap();
    let mut s = Seen::default();
    while s.got.len() < 30 {
        c.step();
        s.take(&h);
    }
    let reads = c.model().reads.len();
    s.got.truncate(10);
    s.open.push(10);
    h.control.send(Control::Force { after: 10, ids: vec![1, 2] }).unwrap();
    run(&mut c, &h, &mut s);
    let fixed: Vec<_> = (0..10).map(|_| None).chain([Some(1), Some(2)]).collect();
    assert_eq!(ids(&s.got), expected(&j, &fixed, 4096).0.iter().map(|w| w.0).collect::<Vec<_>>());
    let again = &c.model().reads[reads..];
    assert!(again.len() == 1 && again[0].2 == 50 && again[0].1 >= 47, "only what is not kept: {again:?}");
    assert_eq!(s.reading, [(0, 0), (40, 0)], "the client is told of the prompt once");
}

/// One request bans every token: the reply beside it goes on.
#[test]
fn a_reply_that_cannot_go_on_ends_alone() {
    let mut c = core(FakeCfg::default(), Config::default());
    let good = job(long(7, 12), 200);
    let a = c.submit(good.clone()).unwrap();
    let mut bad = job(long(8, 12), 50);
    // the ban begins with the second token: the first one is drawn when the prompt has been read
    bad.sampling = SamplerConfig { logit_bias: (0..VOCAB as u32).map(|i| (i, f32::NEG_INFINITY)).collect(), ..Default::default() };
    let b = c.submit(bad).unwrap();
    let (mut s, mut t) = (Seen::default(), Seen::default());
    run(&mut c, &b, &mut t);
    assert!(matches!(&t.last, Some(Event::Failed(_))), "{:?}", t.last);
    run(&mut c, &a, &mut s);
    assert_eq!(ids(&s.got), expected(&good, &[], 4096).0.iter().map(|w| w.0).collect::<Vec<_>>());
    // a forced id that does not exist
    let h = c.submit(job(long(9, 12), 50)).unwrap();
    h.control.send(Control::Force { after: 0, ids: vec![3, 9999] }).unwrap();
    let mut s = Seen { open: vec![0], ..Default::default() };
    run(&mut c, &h, &mut s);
    assert!(matches!(&s.last, Some(Event::Failed(e)) if e.contains("vocabulary")), "{:?}", s.last);
}

#[test]
fn small_and_full_prompts() {
    let mut c = core(FakeCfg { context: 40, ..Default::default() }, Config::default());
    for (n, max) in [(1, 5), (39, 5), (38, 5), (30, 100), (5, 0)] {
        let j = job(long(n, n), max);
        let h = c.submit(j.clone()).unwrap();
        let mut s = Seen::default();
        run(&mut c, &h, &mut s);
        let (want, reason) = expected(&j, &[], 40);
        assert_eq!((ids(&s.got), done(&s)), (want.iter().map(|w| w.0).collect(), reason), "{n} positions, {max} tokens");
    }
    assert!(matches!(c.submit(job([], 5)), Err(SubmitError::Bad(_))));
    assert!(matches!(c.submit(job(long(0, 40), 5)), Err(SubmitError::TooLong { got: 40, max: 39 })));
}

#[test]
fn many_clients_on_the_thread() {
    let host = Arc::new(Host::start(Config { queue: 100, ..Default::default() }, |_| Ok(Fake::new(FakeCfg { seats: 3, ..Default::default() }))));
    let clients: Vec<_> = (0..40u32)
        .map(|k| {
            let host = host.clone();
            std::thread::spawn(move || {
                let mut j = job(long(k, 5 + k), 30);
                j.sampling = SamplerConfig { temperature: 0.9, seed: k as u64, ..Default::default() };
                let h = loop {
                    match host.submit(j.clone()) {
                        Ok(h) => break h,
                        Err(SubmitError::Loading) => std::thread::sleep(Duration::from_millis(1)),
                        Err(e) => panic!("{e:?}"),
                    }
                };
                if k % 7 == 3 {
                    return; // the client goes away
                }
                let (mut s, t0) = (Seen::default(), Instant::now());
                let mut fixed = Vec::new();
                if k % 5 == 0 {
                    h.control.send(Control::Force { after: 0, ids: vec![1, 2, 3] }).unwrap();
                    s.open.push(0);
                    s.got.clear();
                    fixed = vec![Some(1), Some(2), Some(3)];
                }
                while !s.take(&h) {
                    assert!(t0.elapsed() < Duration::from_secs(60), "client {k}");
                    std::thread::sleep(Duration::from_millis(1));
                }
                let (want, reason) = expected(&j, &fixed, 4096);
                assert_eq!((ids(&s.got), done(&s)), (want.iter().map(|w| w.0).collect(), reason), "client {k}");
            })
        })
        .collect();
    clients.into_iter().for_each(|c| c.join().unwrap());
    let t0 = Instant::now();
    while (host.status().running, host.status().waiting) != (0, 0) {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn loading_busy_and_shutdown() {
    let go = Arc::new(AtomicBool::new(false));
    let g = go.clone();
    let cfg = Config { queue: 2, model: "m".into(), ..Default::default() };
    let host = Host::start(cfg, move |progress| {
        progress(0.25);
        while !g.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(Fake::new(FakeCfg { seats: 1, slow: Duration::from_millis(1), ..Default::default() }))
    });
    let wait = |f: &dyn Fn() -> bool| {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    wait(&|| host.status().loaded == 0.25);
    assert!(!host.status().ready && matches!(host.submit(job([1], 1)), Err(SubmitError::Loading)));
    go.store(true, SeqCst);
    wait(&|| host.status().ready);
    assert_eq!((host.status().context, host.status().model), (4096, "m".into()));
    let a = host.submit(job(long(0, 9), 4000)).unwrap();
    wait(&|| host.status().running == 1);
    let more = [host.submit(job([1], 5)).unwrap(), host.submit(job([2], 5)).unwrap()];
    assert!(matches!(host.submit(job([3], 5)), Err(SubmitError::Busy { waiting: 2 })));
    drop(host);
    for h in [&a, &more[0], &more[1]] {
        let last = h.events.iter().last();
        assert!(matches!(last, Some(Event::Failed(_))), "{last:?}");
    }
    // a model that cannot be loaded, and one that panics
    for host in [Host::start(Config::default(), |_| Err::<Fake, _>("no such file".into())), Host::start(Config::default(), |_| -> Result<Fake, String> { panic!("oh") })] {
        wait(&|| host.down().is_some());
        assert!(matches!(host.submit(job([1], 1)), Err(SubmitError::Down(_))));
    }
}

#[test]
fn a_dead_model_fails_every_job_and_says_so() {
    struct Dies(Fake, usize);
    impl ds_host::Model for Dies {
        fn seats(&self) -> usize { self.0.seats() }
        fn context(&self) -> usize { self.0.context() }
        fn open(&mut self, t: ds_host::Talk) -> Result<(usize, usize), String> { self.0.open(t) }
        fn read(&mut self, s: usize, t: ds_host::Talk, to: usize) -> Result<Option<Vec<f32>>, String> { self.0.read(s, t, to) }
        fn read_on(&mut self, w: Duration) -> Result<Option<Vec<f32>>, String> { self.0.read_on(w) }
        fn read_reached(&self) -> usize { self.0.read_reached() }
        fn read_pause(&mut self) -> Result<Option<usize>, String> { self.0.read_pause() }
        fn read_stop(&mut self) -> Result<(), String> { self.0.read_stop() }
        fn quick(&self, s: usize, t: ds_host::Talk) -> bool { self.0.quick(s, t) }
        fn write(&mut self, s: usize, t: Vec<u32>, room: usize, c: &ds_sample::SamplerConfig) -> Result<(), String> { self.0.write(s, t, room, c) }
        fn step(&mut self, c: &mut ds_engine::write::Choose) -> Result<(usize, Vec<u32>), String> {
            self.1 -= 1;
            self.0.dead = self.1 == 0;
            self.0.step(c)
        }
        fn stop(&mut self, s: usize) -> Result<ds_engine::write::Counts, String> { self.0.stop(s) }
        fn held(&self, s: usize) -> usize { self.0.held(s) }
        fn cut(&mut self, s: usize, n: usize) -> Result<bool, String> { self.0.cut(s, n) }
        fn told(&mut self, s: usize, l: u32, i: &[u32]) -> Result<Vec<f32>, String> { self.0.told(s, l, i) }
        fn close(&mut self, s: usize, u: &[ds_state::Unit]) -> Result<(), String> { self.0.close(s, u) }
        fn give_up(&mut self, s: usize) -> Result<(), String> { self.0.give_up(s) }
        fn dead(&self) -> bool { self.0.dead }
    }
    let host = Host::start(Config::default(), |_| Ok(Dies(Fake::new(FakeCfg::default()), 5)));
    let t0 = Instant::now();
    while !host.status().ready {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    let jobs: Vec<_> = (0..4).map(|k| host.submit(job(long(k, 9), 1000)).unwrap()).collect();
    for h in &jobs {
        let last = h.events.iter().last();
        assert!(matches!(last, Some(Event::Failed(_))), "{last:?}");
    }
    assert!(host.down().is_some() && !host.status().ready && matches!(host.submit(job([1], 1)), Err(SubmitError::Down(_))));
}
