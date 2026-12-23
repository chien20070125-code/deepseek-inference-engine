//! `Sched`, the scheduler on its own thread, under several clients at once.

mod common;

use common::*;
use ds_core::engine::{Control, Engine, Event, Job, SubmitError};
use ds_sample::SamplerConfig;
use ds_sched::fake::{Fake, FakeCfg};
use ds_sched::{Backend, BackendError, Config, Fed, Lane, Limits, Load, Sched};
use ds_state::{KvPage, Point, Store};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::Duration;

const CONTEXT: usize = 4096;

fn cfg() -> FakeCfg {
    FakeCfg { draft: true, limits: Limits { seats: 2, lanes: 2, window: 4, slice: 8, context: CONTEXT }, ..Default::default() }
}

fn start<B: Backend + 'static>(queue: usize, make: impl FnOnce() -> B + Send + 'static) -> Sched {
    let s = Sched::start(Config { queue, ..Default::default() }, move |progress| {
        progress(0.5);
        let b = make();
        let seats = b.limits().seats;
        Ok((b, store(seats, 16, 8)))
    });
    while s.status().loaded < 1.0 {
        std::thread::yield_now();
    }
    s
}

fn last(events: &std::sync::mpsc::Receiver<Event>) -> (Vec<u32>, Event) {
    let mut got = Vec::new();
    loop {
        match events.recv_timeout(Duration::from_secs(60)).expect("a last event") {
            Event::Token(t) => got.push(t.id),
            Event::Reading { .. } | Event::Rewound { .. } => {}
            e => return (got, e),
        }
    }
}

fn some_job(k: u32) -> Job {
    // the clients share the first 40 positions
    let mut p = toks((0..40).map(|i| i % 32));
    p.extend(toks((0..1 + k * 7 % 60).map(|i| (k + i * 3) % 32)));
    let mut j = job(p, 1 + k % 40);
    j.sampling = SamplerConfig { temperature: 0.7, top_k: 5, seed: k as u64 % 4, ..Default::default() };
    j
}

#[test]
fn clients_at_once_get_their_own_texts() {
    let s = start(64, || Fake::new(FakeCfg { slow: Duration::from_micros(200), ..cfg() }));
    assert!(s.status().ready);
    std::thread::scope(|scope| {
        for client in 0..8u32 {
            let s = &s;
            scope.spawn(move || {
                for turn in 0..25u32 {
                    let k = client * 100 + turn;
                    let job = some_job(k);
                    let h = loop {
                        match s.submit(job.clone()) {
                            Ok(h) => break h,
                            Err(SubmitError::Busy { .. }) => std::thread::yield_now(),
                            Err(e) => panic!("{e:?}"),
                        }
                    };
                    let want: Vec<u32> = expected(&job, &[], 32, CONTEXT).0.iter().map(|x| x.0).collect();
                    match k % 5 {
                        // goes away without reading
                        3 => drop(h),
                        4 => {
                            std::thread::sleep(Duration::from_micros(k as u64 * 3 % 2000));
                            let _ = h.control.send(Control::Cancel);
                            let (got, e) = last(&h.events);
                            assert!(matches!(e, Event::Done { .. }), "{e:?}");
                            assert_eq!(got, want[..got.len()]);
                        }
                        _ => {
                            let (got, e) = last(&h.events);
                            assert!(matches!(e, Event::Done { .. }), "{e:?}");
                            assert_eq!(got, want, "job {k}");
                        }
                    }
                }
            });
        }
    });
    // the dropped ones finish too
    while s.status().running + s.status().waiting > 0 {
        std::thread::yield_now();
    }
}

#[test]
fn loading_busy_too_long_and_shutdown() {
    let (go, wait) = channel::<()>();
    let s = Sched::start(Config { queue: 1, model: "m".into(), ..Default::default() }, move |_| {
        wait.recv().unwrap();
        Ok((Fake::new(FakeCfg { slow: Duration::from_millis(5), ..cfg() }), store(2, 16, 8)))
    });
    assert_eq!(s.submit(some_job(1)).err(), Some(SubmitError::Loading));
    assert!(!s.status().ready);
    go.send(()).unwrap();
    while !s.status().ready {
        std::thread::yield_now();
    }
    assert_eq!((s.status().model.as_str(), s.status().context), ("m", CONTEXT as u32));
    let long = job(toks((0..CONTEXT as u32).map(|i| i % 32)), 1);
    assert_eq!(s.submit(long).err(), Some(SubmitError::TooLong { got: CONTEXT as u32, max: CONTEXT as u32 - 1 }));
    assert!(matches!(s.submit(job(vec![], 1)).err(), Some(SubmitError::Bad(_))));
    let endless = || job(toks(0..8), 100_000);
    // two seats and one to wait
    let jobs: Vec<_> = (0..3).map(|_| s.submit(endless()).unwrap()).collect();
    while (s.status().running, s.status().waiting) != (2, 1) {
        std::thread::yield_now();
    }
    assert!(matches!(s.submit(endless()).err(), Some(SubmitError::Busy { waiting: 1 })));
    drop(s);
    for h in jobs {
        assert!(matches!(last(&h.events).1, Event::Failed(_)));
    }
}

/// Panics in its fifth `feed`.
struct Panics(Fake, u32);

impl Backend for Panics {
    fn limits(&self) -> Limits {
        self.0.limits()
    }
    fn restore(&mut self, seat: usize, load: Load<'_>) -> Result<(), BackendError> {
        self.0.restore(seat, load)
    }
    fn feed(&mut self, lanes: &[Lane]) -> Result<Vec<Fed>, BackendError> {
        self.1 += 1;
        assert!(self.1 < 5, "on purpose");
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
fn a_dead_backend_fails_every_job_and_says_so() {
    let dies: Box<dyn FnOnce() -> Sched> = Box::new(|| start(8, || Fake::new(FakeCfg { die: 1.0, ..cfg() })));
    let panics: Box<dyn FnOnce() -> Sched> = Box::new(|| start(8, || Panics(Fake::new(cfg()), 0)));
    for make in [dies, panics] {
        let s = make();
        let jobs: Vec<_> = (0..4).filter_map(|_| s.submit(job(toks(0..8), 100_000)).ok()).collect();
        assert!(!jobs.is_empty());
        for h in jobs {
            assert!(matches!(last(&h.events).1, Event::Failed(_)));
        }
        while s.status().ready {
            std::thread::yield_now();
        }
        assert!(matches!(s.submit(some_job(1)), Err(SubmitError::Down(_))));
        assert_eq!((s.status().running, s.status().waiting), (0, 0));
    }
    let s = Sched::start(Config::default(), |_| Err::<(Fake, Store), _>("no weights".into()));
    while !matches!(s.submit(some_job(1)), Err(SubmitError::Down(_))) {
        std::thread::yield_now();
    }
    assert!(!s.status().ready);
}
