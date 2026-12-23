//! The scheduling rules, counted in windows and rows on the fake backend.

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Event, Job, JobHandle, JobStats, TokenOut};
use ds_sched::fake::{Fake, FakeCfg};
use ds_sched::{Config, Core, Limits};

fn limits() -> Limits {
    Limits { seats: 2, lanes: 2, window: 2, slice: 4, context: 4096 }
}

fn core(limits: Limits, share: u32, draft: bool) -> Core<Fake> {
    let fake = Fake::new(FakeCfg { limits, draft, ..Default::default() });
    Core::new(fake, store(limits.seats, 16, 8), Config { answers_per_read: share, ..Default::default() }).unwrap()
}

struct Run {
    h: JobHandle,
    got: Vec<TokenOut>,
    reading: Vec<(u32, u32)>,
    done: Option<(DoneReason, JobStats)>,
}

impl Run {
    fn submit(core: &mut Core<Fake>, job: Job) -> Run {
        Run { h: core.submit(job).unwrap(), got: vec![], reading: vec![], done: None }
    }
    fn poll(&mut self) {
        if self.done.is_none() {
            if let Some(Event::Done { reason, stats }) = drain(&self.h, &mut self.got, &mut self.reading) {
                self.done = Some((reason, stats));
            }
        }
    }
}

fn run(core: &mut Core<Fake>, job: Job) -> (Vec<TokenOut>, JobStats, usize) {
    let before = core.backend().rows();
    let mut r = Run::submit(core, job);
    while core.busy() {
        core.step();
    }
    r.poll();
    (r.got, r.done.unwrap().1, core.backend().rows() - before)
}

fn prompt(tag: u32, n: usize) -> Vec<ds_core::engine::PromptUnit> {
    toks((0..n as u32).map(|i| (tag + i * 7 + i / 5) % 32))
}

/// Seats of the feeds from the first to the last one that `reader` is in.
fn while_reading(core: &Core<Fake>, from: usize, reader: usize) -> Vec<Vec<(usize, usize, usize)>> {
    let feeds = &core.backend().feeds[from..];
    let first = feeds.iter().position(|f| f.iter().any(|l| l.0 == reader)).unwrap();
    let last = feeds.iter().rposition(|f| f.iter().any(|l| l.0 == reader && l.2 > 1)).unwrap();
    feeds[first..=last].to_vec()
}

#[test]
fn a_read_beside_an_answer_takes_its_share_and_no_more() {
    for share in [1u32, 3, 7] {
        let mut c = core(limits(), share, false);
        let mut a = Run::submit(&mut c, job(prompt(1, 10), 1000));
        for _ in 0..5 {
            c.step();
        }
        let from = c.backend().feeds.len();
        let mut b = Run::submit(&mut c, job(prompt(9, 201), 5));
        while b.got.is_empty() {
            a.poll();
            let n = a.got.len();
            c.step();
            a.poll();
            b.poll();
            // the answer writes one token in each window it is in, and none while a slice runs
            let writes = c.backend().feeds.last().unwrap().iter().any(|l| l.0 == 0);
            assert_eq!(a.got.len() - n, writes as usize);
        }
        let feeds = while_reading(&c, from, 1);
        // 201 positions in slices of 4: 50 slices; the last position goes into a writing window
        let slices = feeds.iter().filter(|f| f[0].0 == 1).count();
        let answers = feeds.iter().filter(|f| f[0].0 == 0).count();
        assert_eq!(slices + answers, feeds.len());
        assert!(feeds.iter().all(|f| f.len() == 1), "a read slice runs alone");
        assert_eq!((slices, answers), (50, 49 * share as usize));
        for w in feeds.split(|f| f[0].0 == 1).filter(|w| !w.is_empty()) {
            assert_eq!(w.len(), share as usize, "answers between two slices");
        }
        println!("share {share}: {answers} answer windows, {slices} read slices");
    }
}

#[test]
fn two_answers_share_windows_or_take_turns() {
    for lanes in [2, 1] {
        let mut c = core(Limits { lanes, ..limits() }, 4, false);
        let mut a = Run::submit(&mut c, job(prompt(1, 4), 50));
        let mut b = Run::submit(&mut c, job(prompt(9, 4), 50));
        while a.got.is_empty() || b.got.is_empty() {
            c.step();
            a.poll();
            b.poll();
        }
        let from = c.backend().feeds.len();
        for _ in 0..20 {
            c.step();
        }
        let feeds = &c.backend().feeds[from..];
        if lanes == 2 {
            assert!(feeds.iter().all(|f| f.len() == 2), "{feeds:?}");
        } else {
            assert!(feeds.windows(2).all(|w| w[0].len() == 1 && w[0][0].0 != w[1][0].0), "{feeds:?}");
        }
    }
}

#[test]
fn two_reads_take_turns() {
    let mut c = core(limits(), 4, false);
    let mut a = Run::submit(&mut c, job(prompt(1, 100), 1));
    let mut b = Run::submit(&mut c, job(prompt(9, 100), 1));
    for _ in 0..20 {
        c.step();
    }
    assert!(c.backend().feeds.windows(2).all(|w| w[0][0].0 != w[1][0].0));
    while c.busy() {
        c.step();
    }
    a.poll();
    b.poll();
    assert!(a.done.is_some() && b.done.is_some());
}

#[test]
fn rows_are_read_again_only_from_the_last_usable_point() {
    let mut c = core(limits(), 4, false);
    let p = prompt(3, 100);
    let (got, s, rows) = run(&mut c, job(p.clone(), 10));
    assert_eq!((s.reused, rows), (0, 100 + 9));

    // the next turn: everything up to the reply's last token is there (that token was never fed)
    let mut next = p.clone();
    next.extend(toks(ids(&got)));
    next.extend(prompt(5, 6));
    let (_, s, rows) = run(&mut c, job(next.clone(), 3));
    assert_eq!((s.reused, rows), (109, next.len() - 109 + 2));

    // the same prompt again: from the last point before its end (the point of the earlier reply's end is at 109)
    let (_, s, rows) = run(&mut c, job(next.clone(), 1));
    assert_eq!((s.reused, rows), (112, next.len() - 112));

    // an edit at position 45: from the point at 40
    let mut edited = next.clone();
    edited[45] = toks([31])[0];
    let (_, s, rows) = run(&mut c, job(edited, 1));
    assert_eq!((s.reused, rows), (40, next.len() - 40));
    println!("seats: {:?}", c.store().stats);
}

#[test]
fn a_cancelled_read_keeps_what_it_read() {
    let mut c = core(limits(), 4, false);
    let p = prompt(3, 100);
    let mut r = Run::submit(&mut c, job(p.clone(), 1));
    for _ in 0..7 {
        c.step();
    }
    let read = c.backend().rows();
    r.h.control.send(Control::Cancel).unwrap();
    c.step();
    r.poll();
    assert_eq!(r.done.unwrap().0, DoneReason::Cancelled);
    assert_eq!(read, 7 * 4);
    let (got, s, rows) = run(&mut c, job(p.clone(), 4));
    assert_eq!((s.reused as usize, rows), (read, p.len() - read + 3));
    // and the text is that of a fresh run
    let fresh = expected(&job(p, 4), &[], 32, 4096).0;
    assert!(matches(&got, &fresh) && got.len() == fresh.len());
}

#[test]
fn drafts_save_windows_and_change_no_text() {
    let l = Limits { seats: 1, lanes: 1, window: 6, slice: 16, context: 4096 };
    let text = |draft| {
        let mut c = core(l, 4, draft);
        let (got, s, _) = run(&mut c, job(prompt(3, 20), 200));
        (ids(&got), s, c.backend().feeds.len())
    };
    let (plain, s0, w0) = text(false);
    let (drafted, s1, w1) = text(true);
    assert_eq!(plain, drafted);
    assert_eq!(s0.drafted, 0);
    assert!(s1.accepted > 40 && s1.drafted > s1.accepted && w1 < w0, "{s1:?}: {w1} against {w0} feeds");
    println!("drafts: {w1} feeds against {w0}, {} of {} accepted", s1.accepted, s1.drafted);
}
