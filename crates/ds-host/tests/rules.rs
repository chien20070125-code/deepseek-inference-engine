//! One rule each.

mod common;

use common::*;
use ds_core::engine::{Control, DoneReason, Engine, Event, Job, JobHandle, SubmitError};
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

/// A new prompt of 500 tokens, whose read has just begun, and another request that comes then. If it goes on with a conversation, it comes first; the new one is read
/// again behind it, and does not give way another time. If the new one can only write a few tokens, a title, it gives way to any prompt, and waits without a seat until the
/// others have their replies, but no longer than `hold`.
#[test]
fn a_new_prompt_gives_way() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Other {
        GoesOn,
        /// With so little that it could be read beside the new one.
        Quick,
        Long,
        Title,
    }
    use Other::*;
    let (hold, brief) = (Duration::from_secs(60), Duration::from_millis(40));
    // tokens that the new one may write; steps before the other one comes; that one; does the new one give way, and is it held
    for (n, steps, other, hold, gives_way, held) in [
        (4, 5, GoesOn, hold, true, true),
        (4, 5, GoesOn, brief, true, true),
        (4, 5, GoesOn, Duration::ZERO, true, false),
        (4, 5, Long, hold, true, true),
        (4, 5, Quick, hold, true, true),
        (4, 20, GoesOn, hold, false, false),
        (4, 9, Long, hold, false, false),
        (4, 5, Title, hold, false, false),
        (200, 5, GoesOn, hold, true, false),
        (200, 20, Quick, hold, false, false),
        (200, 5, Long, hold, false, false),
    ] {
        let what = format!("{n} tokens, {steps} steps, {other:?}, {hold:?}");
        let mut c = core(FakeCfg { seats: 2, steps: 30, quick: 5, one_block: true, seed: 7, ..Default::default() }, Config { hold, ..Default::default() });
        let mut talk: Vec<u32> = long(1, 600).collect();
        let mut turn = |c: &mut Core<Fake>, new: u32| {
            talk.extend(long(new, if other == Quick && new == 4 { 2 } else { 30 }));
            let j = job(talk.clone(), 200);
            (c.submit(j.clone()).unwrap(), j)
        };
        let (h, _) = turn(&mut c, 3);
        run(&mut c, &h, &mut Seen::default());
        drop(h);
        c.step();

        let small = job(long(2, 500), n);
        let hs = c.submit(small.clone()).unwrap();
        (0..steps).for_each(|_| assert!(c.step()));
        let mut ask = |j: Job| (c.submit(j.clone()).unwrap(), j);
        let (h, next) = match other {
            GoesOn | Quick => turn(&mut c, 4),
            Long => ask(job(long(5, 2000), 200)),
            Title => ask(job(long(5, 100), 4)),
        };
        let mut hn = Some(h);
        let (mut of_small, mut of_next, from) = (Seen::default(), Seen::default(), c.model().given_up);
        let mut times = gives_way as usize;
        if !gives_way && other == Quick {
            // it is read beside the new one
            while of_next.got.is_empty() {
                c.step();
                of_next.take(hn.as_ref().unwrap());
            }
            assert!(!of_small.take(&hs) && of_small.got.is_empty(), "{what}: it waited");
        } else if !gives_way {
            while of_small.got.is_empty() {
                c.step();
                of_small.take(&hs);
            }
            assert!(!of_next.take(hn.as_ref().unwrap()) && of_next.got.is_empty(), "{what}: the other one came first");
        } else {
            while of_next.got.is_empty() {
                c.step();
                of_next.take(hn.as_ref().unwrap());
            }
            assert!(!of_small.take(&hs) && of_small.got.is_empty(), "{what}: the new one came first");
            // told of the 4 steps behind the first one, and of nothing more until it is further than that
            assert_eq!(of_small.reading.last().unwrap().0, 500 * 4 / 30, "{what}: {:?}", of_small.reading);
            c.step();
            assert_eq!((c.running(), c.waiting()), if held { (1, 1) } else { (2, 0) }, "{what}");
        }
        if held && hold == brief {
            // it has waited long enough: it is read beside the reply
            std::thread::sleep(hold);
            c.step();
            assert_eq!((c.running(), c.waiting()), (2, 0), "{what}");
        } else if held {
            // its seat is free for others as long as the reply is written
            let (third, mut s) = (c.submit(job(long(6, 20), 200)).unwrap(), Seen::default());
            while s.got.is_empty() {
                c.step();
                s.take(&third);
            }
            drop(third);
            run(&mut c, hn.as_ref().unwrap(), &mut of_next);
            assert!(!of_small.take(&hs) && of_small.got.is_empty(), "{what}: it did not wait for the reply");
            // now it begins anew; the conversation goes on once more, and it gives way again
            (0..3).for_each(|_| assert!(c.step()));
            assert_eq!((c.running(), c.waiting()), (2, 0), "{what}");
            if other == GoesOn {
                hn = None;
                let (again, _) = turn(&mut c, 6);
                run(&mut c, &again, &mut Seen::default());
                assert!(!of_small.take(&hs) && of_small.got.is_empty(), "{what}: it did not give way again");
                times = 2;
            }
        }
        run(&mut c, &hs, &mut of_small);
        if let Some(h) = &hn {
            run(&mut c, h, &mut of_next);
        }
        assert_eq!(c.model().given_up - from, times, "{what}");
        for (j, s, gave_way) in [(&small, &of_small, gives_way), (&next, &of_next, false)] {
            assert_eq!(ids(&s.got), expected(j, &[], 4096).0.iter().map(|w| w.0).collect::<Vec<_>>());
            assert!(s.reading.windows(2).all(|w| w[0].0 <= w[1].0) && s.reading.last().unwrap().0 as usize == j.prompt.len(), "{:?}", s.reading);
            assert!(matches!(&s.last, Some(Event::Done { stats, .. }) if stats.gave_way == gave_way), "{:?}", s.last);
        }
    }
}

/// A title that a client asks for a moment after a message waits for the reply to that, one that comes alone or much later does not; and of those that wait for a seat it
/// comes last.
#[test]
fn a_title_waits_for_the_reply_to_the_message_it_came_with() {
    let mut c = core(FakeCfg { seats: 2, ..Default::default() }, Config { hold: Duration::from_millis(1500), ..Default::default() });
    let (message, title) = (|n: u32| job(long(n, 50), 3000), |n: u32| job(long(n, 40), 5));
    let m = c.submit(message(1)).unwrap();
    let t = c.submit(title(2)).unwrap();
    (0..50).for_each(|_| assert!(c.step()));
    assert_eq!((c.running(), c.waiting()), (1, 1), "the title is read beside the reply");
    // much later: at once, though the first one still waits
    std::thread::sleep(Duration::from_millis(1100));
    let late = c.submit(title(3)).unwrap();
    run(&mut c, &late, &mut Seen::default());
    assert!(!Seen::default().take(&t) && !Seen::default().take(&m));
    drop(late);
    // and that one when it has waited long enough
    std::thread::sleep(Duration::from_millis(450));
    run(&mut c, &t, &mut Seen::default());
    assert!(!Seen::default().take(&m), "the reply was too short for this test");
    drop((t, m));
    c.step();
    // alone; and behind two messages that came after it when there is no seat for it
    let alone = c.submit(title(4)).unwrap();
    run(&mut c, &alone, &mut Seen::default());
    drop(alone);
    c.step();
    let (t, _a, _b) = (c.submit(title(5)).unwrap(), c.submit(message(6)).unwrap(), c.submit(message(7)).unwrap());
    (0..20).for_each(|_| assert!(c.step()));
    assert!(Seen::default().take(&t) == false && (c.running(), c.waiting()) == (2, 1));
}

/// A title whose read has just begun in the last seat makes room for a message that has none.
#[test]
fn a_title_leaves_the_last_seat_to_a_message() {
    let mut c = core(FakeCfg { seats: 2, steps: 30, quick: 5, one_block: true, ..Default::default() }, Config { hold: Duration::from_secs(60), ..Default::default() });
    let reply = c.submit(job(long(1, 5), 4000)).unwrap();
    let mut s = Seen::default();
    while s.got.is_empty() {
        c.step();
        s.take(&reply);
    }
    std::thread::sleep(Duration::from_millis(1050));
    let t = c.submit(job(long(2, 500), 5)).unwrap();
    while c.model().reads.last().unwrap().2 != 500 {
        c.step();
    }
    let m = c.submit(job(long(3, 700), 200)).unwrap();
    let mut of_m = Seen::default();
    while of_m.got.is_empty() {
        c.step();
        of_m.take(&m);
    }
    assert!(!Seen::default().take(&t) && c.model().given_up == 1);
    assert_eq!((c.running(), c.waiting()), (2, 1));
    // the time without a seat is not time of reading
    drop(m);
    drop(reply);
    let mut of_t = Seen::default();
    run(&mut c, &t, &mut of_t);
    assert!(matches!(&of_t.last, Some(Event::Done { stats, .. }) if stats.gave_way && stats.read_s < 0.5), "{:?}", of_t.last);
}

/// A title never interrupts the read of a message, nor is it begun only to be given up; and a message does not give way to one that goes on.
#[test]
fn a_message_is_not_kept_waiting_by_a_title() {
    for one_block in [false, true] {
        let mut c = core(FakeCfg { seats: 2, steps: 30, quick: 5, one_block, ..Default::default() }, Config { hold: Duration::from_secs(60), ..Default::default() });
        let h = c.submit(job(long(1, 600), 200)).unwrap();
        run(&mut c, &h, &mut Seen::default());
        drop(h);
        c.step();
        let (from, stopped) = (c.model().pauses, c.model().given_up);
        let m = c.submit(job(long(2, 3000), 200)).unwrap();
        (0..3).for_each(|_| assert!(c.step()));
        std::thread::sleep(Duration::from_millis(1050));
        // it goes on with the first conversation, and is far shorter
        let t = c.submit(job(long(1, 600).chain(long(4, 40)), 5)).unwrap();
        let mut s = Seen::default();
        while s.got.is_empty() {
            c.step();
            s.take(&m);
        }
        assert!(!Seen::default().take(&t));
        assert_eq!((c.model().pauses, c.model().given_up), (from, stopped), "one block: {one_block}");
        run(&mut c, &t, &mut Seen::default());
    }
}

/// What is quickly read beside a long read goes in parts, the last of which is long enough for the state near the end of the prompt; more than 512 positions wait.
#[test]
fn parts_beside_a_long_read_leave_no_short_rest() {
    for (n, parts) in [(40, vec![40]), (80, vec![80]), (81, vec![64, 17]), (200, vec![64, 64, 72]), (512, vec![64, 64, 64, 64, 64, 64, 64, 64]), (513, vec![])] {
        let mut c = core(FakeCfg { seats: 2, steps: 60, quick: 1000, one_block: true, ..Default::default() }, Config { hold: Duration::ZERO, ..Default::default() });
        let l = c.submit(job(long(1, 3000), 1)).unwrap();
        (0..3).for_each(|_| assert!(c.step()));
        let h = c.submit(job(long(2, n), 1)).unwrap();
        let before = c.model().reads.len();
        run(&mut c, &h, &mut Seen::default());
        let r = &c.model().reads[before..];
        if parts.is_empty() {
            assert!(r.len() == 1 && Seen::default().take(&l), "{n} positions did not wait: {r:?}");
        } else {
            assert_eq!(r.iter().map(|r| r.2 - r.1).collect::<Vec<_>>(), parts, "{n} positions");
        }
    }
}

/// A read of 30 steps, beside a reply, a short prompt that comes later, and a client that leaves.
#[test]
fn a_long_read_leaves_room_for_the_others() {
    let fake = FakeCfg { seats: 3, slow: Duration::from_millis(1), steps: 30, quick: 40, ..Default::default() };
    let mut c = core(fake, Config { share: 1.0, hold: Duration::ZERO, ..Default::default() });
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

/// It is no title any more when something is written: beside a message that came with it, it does not lose its seat for long.
fn a_reply_of_few_tokens_is_read_again_at_once() {
    let mut c = core(FakeCfg { seats: 2, back: 0, ..Default::default() }, Config { hold: Duration::from_secs(60), ..Default::default() });
    let a = c.submit(job(long(3, 20), 100)).unwrap();
    let mut s = Seen::default();
    while s.got.len() < 20 {
        c.step();
        s.take(&a);
    }
    let _b = c.submit(job(long(4, 20), 4000)).unwrap();
    c.step();
    a.control.send(Control::Force { after: 3, ids: vec![5, 6] }).unwrap();
    s.got.truncate(3);
    s.open.push(3);
    while s.got.len() < 30 {
        assert!(c.step() && c.running() == 2, "it waits for the other reply");
        s.take(&a);
    }
}

#[test]
fn a_seat_that_cannot_go_back_is_read_again() {
    a_reply_of_few_tokens_is_read_again_at_once();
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
