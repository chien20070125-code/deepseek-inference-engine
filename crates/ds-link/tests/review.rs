//! What a review of 2026-12-27 found in the handling of connections: acknowledgements that die with one, a server that has another link by now,
//! and ends that cross. In a file of its own, as `goodbye.rs`.

use ds_link::testutil::*;
use ds_link::wire::*;
use ds_link::*;
use std::io::Write;
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

const S: Duration = Duration::from_secs(1);
const MS: Duration = Duration::from_millis(1);

/// A link of `n` paths, each behind a proxy or none.
fn pair(n: usize, proxied: bool, tweak: impl Fn(&mut LinkConfig)) -> (TempDir, Listener, Link, Link, Vec<Proxy>) {
    let (d, key) = create_tempdir_key();
    let mut cfg = test_config(key);
    tweak(&mut cfg);
    let l = Listener::bind(&vec![loopback0(); n], cfg.clone()).unwrap();
    let proxies: Vec<Proxy> = l.local_addrs().iter().filter(|_| proxied).map(|a| Proxy::start(*a)).collect();
    let to = |i: usize| proxies.get(i).map_or(l.local_addrs()[i], |p| p.addr);
    let paths = (0..n).map(|i| PathSpec::new("p", to(i), true)).collect();
    let c = thread::spawn(move || Link::connect(paths, cfg).unwrap());
    let s = l.accept(5 * S).unwrap();
    let c = c.join().unwrap();
    assert!(c.wait_paths(n, 5 * S) && s.wait_paths(n, 5 * S));
    (d, l, c, s, proxies)
}

fn window(c: &Link, window: u32) {
    c.send_run(1, &RunRef { window, spec: false, p0: 0, tokens: &[7], fmt: RowFmt::F32, vals_per_row: 4, rows: &[1.0; 4], pre_per_row: 0, pre: &[] }).unwrap();
}

/// How many messages come until none has for `quiet`.
fn drain(s: &Link, quiet: Duration) -> usize {
    std::iter::from_fn(|| s.recv_timeout(quiet).ok()).count()
}

fn until(what: &str, limit: Duration, f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < limit, "{what}: not within {limit:?}");
        thread::sleep(2 * MS);
    }
}

/// The receiver closes as soon as it has taken the last message.
#[test]
fn a_goodbye_does_not_overtake_an_acknowledgement() {
    for _ in 0..20 {
        let (_d, _l, c, s, _) = pair(2, false, |_| {});
        let t = thread::spawn(move || {
            s.recv_timeout(5 * S).unwrap();
            s.close();
        });
        c.send(1, &Message::Control(vec![1])).unwrap();
        let t0 = Instant::now();
        assert!(c.close(), "it was received");
        assert!(t0.elapsed() < S, "{:?}", t0.elapsed());
        t.join().unwrap();
    }
}

/// The server's link ends, with a goodbye or without, and the listener goes on: the client's link has ended too, and nothing of it gets into a new one.
#[test]
fn a_link_does_not_go_on_with_another_one() {
    for bye in [true, false] {
        let (_d, l, c, s, _) = pair(1, false, |_| {});
        c.send(1, &Message::Control(vec![1])).unwrap();
        s.recv_timeout(S).unwrap();
        thread::sleep(50 * MS);
        if bye {
            s.close();
        }
        drop(s);
        assert!(matches!(c.recv_timeout(3 * S), Err(LinkError::Closed)), "goodbye {bye}");
        until("sending is refused", S, || matches!(c.send(1, &Message::Control(vec![2])), Err(LinkError::Closed)));
        assert!(l.accept(S).is_err(), "goodbye {bye}: no link for the old numbers");
        let t0 = Instant::now();
        c.close();
        assert!(t0.elapsed() < S, "nothing to wait for");
    }
}

/// The server has closed its link and still holds it.
#[test]
fn nobody_joins_a_closed_link() {
    let (_d, l, c, s, _) = pair(1, false, |_| {});
    c.send(1, &Message::Control(vec![1])).unwrap();
    s.recv_timeout(S).unwrap();
    s.close();
    assert!(l.accept(S).is_err());
    assert!(matches!(c.recv_timeout(S), Err(LinkError::Closed)) && c.path_info()[0].status == PathStatus::Down);
    let t = thread::spawn(move || drop(s));
    until("the closed link is dropped", S, || t.is_finished());
}

/// What the server says on one of two paths is lost, acknowledgements among it, while messages pass on both.
#[test]
fn acknowledgements_that_died_with_a_connection_are_sent_again() {
    let (_d, _l, c, s, p) = pair(2, true, |_| {});
    for k in 0..2 {
        p[k].set_blackhole_s2c(true); // found out after 240 ms
        for i in 0..40u8 {
            c.send_bulk(1, vec![i; 1000]).unwrap();
        }
        let n = drain(&s, 100 * MS);
        thread::sleep(S);
        p[k].set_blackhole_s2c(false);
        c.wait_paths(2, 3 * S);
        assert_eq!(n + drain(&s, 200 * MS), 40, "path {k}: each once");
        assert!(c.wait_idle(3 * S), "path {k}: {} pending", c.pending_messages());
    }
    assert!(c.close());
}

/// Bulk messages go beside the path for windows, their acknowledgements over it, and that one dies.
#[test]
fn acknowledgements_that_died_on_the_path_for_windows() {
    let (_d, _l, c, s, p) = pair(2, true, |_| {});
    for round in 0..5 {
        assert!(c.wait_paths(2, 5 * S) && s.wait_paths(2, 5 * S));
        thread::sleep(400 * MS);
        window(&c, round);
        for i in 0..40u8 {
            c.send_bulk(1, vec![i; 1000]).unwrap();
        }
        thread::sleep(30 * MS);
        let lat = c.latency_path().unwrap();
        p[lat].set_blackhole_s2c(true);
        let n = drain(&s, 50 * MS);
        thread::sleep(S);
        p[lat].set_blackhole_s2c(false);
        assert_eq!(n + drain(&s, 200 * MS), 41, "round {round}");
        assert!(c.wait_idle(3 * S), "round {round}: {} pending", c.pending_messages());
    }
    assert!(c.close());
}

#[test]
fn much_at_once_both_ways() {
    let (_d, _l, c, s, _) = pair(1, false, |_| {});
    thread::scope(|sc| {
        for l in [&c, &s] {
            sc.spawn(move || (0..100).all(|_| l.send_bulk(1, vec![3; 4 << 20]).unwrap() > 0));
            sc.spawn(move || (0..100).for_each(|_| drop(l.recv_timeout(20 * S).unwrap())));
        }
    });
    assert_eq!((c.stats().path_drops, s.stats().path_drops, c.stats().resent, s.stats().resent), (0, 0, 0, 0));
}

/// A peer that falls silent, or takes nothing more, while a window is awaited: the thread that waits comes back in time.
#[test]
fn waiting_ends_though_the_peer_is_silent() {
    let (_d, _l, c, s, p) = pair(1, true, |_| {});
    for (w, stall) in [(0, false), (1, true)] {
        window(&c, w);
        if stall { p[0].set_stall(true) } else { p[0].set_blackhole_s2c(true) }
        let t0 = Instant::now();
        assert!(matches!(c.recv_timeout(500 * MS), Err(LinkError::Timeout)));
        assert!(t0.elapsed() < S, "{:?}", t0.elapsed());
    }
    drop(s);
}

#[test]
fn both_close_at_once() {
    for _ in 0..10 {
        let (_d, _l, c, s, _) = pair(2, false, |_| {});
        let b = Arc::new(Barrier::new(2));
        let close = |l: Link, b: Arc<Barrier>| {
            b.wait();
            let t0 = Instant::now();
            assert!(l.close());
            t0.elapsed()
        };
        let b2 = b.clone();
        let t = thread::spawn(move || close(s, b2));
        let (a, b) = (close(c, b), t.join().unwrap());
        // (the thread for acknowledgements looks up every 200 ms)
        assert!(a.max(b) < 300 * MS, "{a:?} {b:?}");
    }
}

/// A program of the version before this one is told so.
#[test]
fn an_older_version_is_refused() {
    let (_d, l, _c, _s, _) = pair(1, false, |_| {});
    let h = ds_link::hs::Hello { version: PROTO_VERSION - 1, ..ds_link::hs::Hello::new(0, 0, 1, test_identity()) };
    let (mut s, b) = (TcpStream::connect(l.local_addrs()[0]).unwrap(), h.to_bytes());
    write_frame(&mut s, &mut Tagger::plain(), &mut vec![], &Header { ty: T_HELLO, flags: 0, conv: 0, seq: 0, len: b.len() as u32, aux: 0 }, &b).unwrap();
    let f = read_frame(&mut s, &mut Tagger::plain(), 4096).unwrap();
    assert_eq!((f.hdr.ty, &f.payload[..]), (T_REFUSE, &[RefuseCode::Version as u8][..]));
}

/// One byte now and then does not keep a handshake alive.
#[test]
fn a_handshake_has_one_deadline() {
    let (_d, key) = create_tempdir_key();
    let mut cfg = test_config(key);
    cfg.hello_timeout = 300 * MS;
    let l = Listener::bind(&[loopback0()], cfg).unwrap();
    let mut s = TcpStream::connect(l.local_addrs()[0]).unwrap();
    let t0 = Instant::now();
    let b = Header { ty: T_HELLO, flags: 0, conv: 0, seq: 0, len: 76, aux: 0 }.to_bytes();
    let sent = b.iter().cycle().take_while(|b| {
        thread::sleep(50 * MS);
        s.write_all(&[**b]).is_ok() && t0.elapsed() < 4 * S
    });
    assert!(sent.count() < 40, "{:?}", t0.elapsed());
}
