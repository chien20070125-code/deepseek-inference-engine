//! Loopback tests of the link layer. Every socket is 127.0.0.1 with a port the OS chose.

use ds_link::hs::{Hello, CAP_F16};
use ds_link::raw::RawPeer;
use ds_link::rows::{f16_to_f32, f32_to_f16};
use ds_link::siphash::siphash24;
use ds_link::testutil::*;
use ds_link::wire::*;
use ds_link::*;
use std::collections::HashSet;
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ helpers

#[derive(Default)]
struct WorkerLog {
    runs: Vec<u32>,
    spec_buffers: HashSet<u32>,
    discards: Vec<u32>,
    commits: Vec<(u32, u32)>,
    controls: Vec<Vec<u8>>,
    bulk: Vec<(usize, u64)>,
    order: Vec<String>,
}

fn bulk_sum(b: &[u8]) -> u64 {
    siphash24(&[7u8; 16], b)
}

/// The "worker application": answers RUN with RUN_OK (rows echoed), keeps side buffers for
/// speculative windows, answers ABORT, logs everything. Ends when the link is closed.
fn spawn_worker(server: Arc<Link>, log: Arc<Mutex<WorkerLog>>) -> JoinHandle<()> {
    thread::spawn(move || loop {
        let m = match server.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => m,
            Err(LinkError::Timeout) => continue,
            Err(_) => return,
        };
        let mut l = log.lock().unwrap();
        match &m.message {
            Message::Run(r) => {
                l.runs.push(r.window);
                l.order.push(format!("run{}", r.window));
                if r.spec {
                    l.spec_buffers.insert(r.window);
                }
                let ok = Message::RunOk(RunOk {
                    window: r.window,
                    fmt: r.fmt,
                    vals_per_row: r.vals_per_row,
                    rows: r.rows.clone(),
                    tap_fmt: r.fmt,
                    taps: vec![],
                    more: vec![],
                });
                drop(l);
                server.reply(&m, &ok).unwrap();
            }
            Message::Discard { window } => {
                l.discards.push(*window);
                l.order.push(format!("discard{window}"));
                l.spec_buffers.remove(window);
            }
            Message::Commit { window, n_keep } => {
                l.commits.push((*window, *n_keep));
                l.order.push(format!("commit{window}"));
                l.spec_buffers.remove(window);
            }
            Message::Abort { window } => {
                l.order.push(format!("abort{window}"));
                drop(l);
                server.reply(&m, &Message::AbortOk { window: *window, valid_len: 5 }).unwrap();
            }
            Message::Control(b) => l.controls.push(b.clone()),
            Message::Bulk(b) => l.bulk.push((b.len(), bulk_sum(b))),
            Message::RunOk(_) | Message::AbortOk { .. } => {}
        }
    })
}

struct Env {
    _dir: TempDir,
    listener: Listener,
    client: Arc<Link>,
    server: Arc<Link>,
    proxies: Vec<Proxy>,
}

/// `proxied[i]`: path i goes through a fault-injecting forwarder.
fn setup(proxied: &[bool], tweak: impl Fn(&mut LinkConfig)) -> Env {
    let dir = TempDir::new("env");
    let key = make_key(&dir, "link.key");
    let mut cfg = test_config(key.clone());
    tweak(&mut cfg);
    let n = proxied.len();
    let listener = Listener::bind(&vec![loopback0(); n], cfg.clone()).unwrap();
    let mut proxies = Vec::new();
    let mut specs = Vec::new();
    for (i, p) in proxied.iter().enumerate() {
        let target = listener.local_addrs()[i];
        let addr = if *p {
            let px = Proxy::start(target);
            let a = px.addr;
            proxies.push(px);
            a
        } else {
            target
        };
        specs.push(PathSpec::new(&format!("path{i}"), addr, i == 0));
    }
    let c = thread::spawn(move || Link::connect(specs, cfg).unwrap());
    let server = Arc::new(listener.accept(Duration::from_secs(5)).unwrap());
    let client = Arc::new(c.join().unwrap());
    assert!(client.wait_paths(n, Duration::from_secs(5)), "client paths up");
    assert!(server.wait_paths(n, Duration::from_secs(5)), "server paths up");
    Env { _dir: dir, listener, client, server, proxies }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
    }
}

fn make_run(rng: &mut Rng, window: u32, t: usize, vals: usize, fmt: RowFmt, spec: bool) -> Run {
    Run {
        window,
        spec,
        p0: window * 3,
        tokens: (0..t as u32).map(|i| window + i).collect(),
        fmt,
        vals_per_row: vals as u32,
        rows: (0..t * vals).map(|_| rng.f32()).collect(),
        pre_per_row: 8,
        pre: (0..t * 8).map(|_| rng.f32()).collect(),
    }
}

fn expect_rows(r: &Run) -> Vec<f32> {
    match r.fmt {
        RowFmt::F32 => r.rows.clone(),
        RowFmt::F16 => r.rows.iter().map(|v| f16_to_f32(f32_to_f16(*v))).collect(),
    }
}

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + timeout;
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for: {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

fn recv_ok(link: &Link) -> Incoming {
    link.recv_timeout(Duration::from_secs(10)).expect("message in time")
}

// -------------------------------------------------------------------- tests

#[test]
fn key_file_is_read_from_a_path_and_never_printed() {
    let dir = TempDir::new("key");
    let p = dir.0.join("k.key");
    create_key_file(&p).unwrap();
    assert!(create_key_file(&p).is_err(), "an existing key file is not overwritten");
    let text = std::fs::read_to_string(&p).unwrap();
    let k = load_key(&p).unwrap();
    let dbg = format!("{k:?}");
    assert!(!dbg.contains(text.trim()) && dbg.contains("hidden"));
    // too short is refused
    std::fs::write(dir.0.join("short.key"), b"abc").unwrap();
    assert!(load_key(&dir.0.join("short.key")).is_err());
    // two generated keys differ
    create_key_file(&dir.0.join("k2.key")).unwrap();
    assert_ne!(std::fs::read(&p).unwrap(), std::fs::read(dir.0.join("k2.key")).unwrap());
}

#[test]
fn wrong_key_is_refused() {
    let dir = TempDir::new("wk");
    let good = make_key(&dir, "a.key");
    let bad = make_key(&dir, "b.key");
    let listener = Listener::bind(&[loopback0()], test_config(good)).unwrap();
    let spec = PathSpec::new("p0", listener.local_addrs()[0], true);
    let r = Link::connect(vec![spec], test_config(bad));
    assert!(matches!(r, Err(LinkError::AuthFailed)), "got {:?}", r.err());
    // the server never produced a session for it
    assert!(matches!(listener.accept(Duration::from_millis(300)), Err(LinkError::Timeout)));
    wait_until("server counts the failed authentication", Duration::from_secs(2), || listener.refused_counts().1 >= 1);
}

#[test]
fn other_model_settings_or_version_is_refused() {
    let dir = TempDir::new("id");
    let key = make_key(&dir, "k.key");
    let listener = Listener::bind(&[loopback0()], test_config(key.clone())).unwrap();
    let addr = listener.local_addrs()[0];
    // another model identity
    let mut cfg = test_config(key.clone());
    cfg.identity.model_id[0] ^= 1;
    let r = Link::connect(vec![PathSpec::new("p", addr, true)], cfg);
    assert!(matches!(r, Err(LinkError::Refused(RefuseCode::Model))), "got {:?}", r.err());
    // other settings fingerprint
    let mut cfg = test_config(key.clone());
    cfg.identity.settings += 1;
    let r = Link::connect(vec![PathSpec::new("p", addr, true)], cfg);
    assert!(matches!(r, Err(LinkError::Refused(RefuseCode::Settings))), "got {:?}", r.err());
    // another protocol version: craft the hello by hand
    let id = test_identity();
    let mut h = Hello::new(0, 0, 1234, id);
    h.version = PROTO_VERSION + 1;
    h.caps = CAP_F16;
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let mut t = Tagger::plain();
    let mut sc = Vec::new();
    let b = h.to_bytes();
    write_frame(&mut s, &mut t, &mut sc, &Header { ty: T_HELLO, flags: 0, conv: 0, seq: 0, len: b.len() as u32, aux: 0 }, &b).unwrap();
    let f = read_frame(&mut s, &mut Tagger::plain(), 4096).unwrap();
    assert_eq!(f.hdr.ty, T_REFUSE);
    assert_eq!(f.payload[0], RefuseCode::Version as u8);
    wait_until("refusals counted", Duration::from_secs(2), || listener.refused_counts().0 >= 3);
    assert!(matches!(listener.accept(Duration::from_millis(200)), Err(LinkError::Timeout)));
}

/// Two who serve sessions of different kinds share a port: each gets its own, with its own settings, whoever comes first.
#[test]
fn two_kinds_of_sessions_share_a_port() {
    let dir = TempDir::new("kinds");
    let key = make_key(&dir, "k.key");
    let cfg = |kind: u8| LinkConfig { kind, max_msg: if kind == 1 { 1000 } else { 1 << 20 }, ..test_config(key.clone()) };
    let listener = Listener::bind(&[loopback0()], cfg(0)).unwrap();
    let addr = listener.local_addrs()[0];
    let connect = |kind: u8, paths: usize| {
        let l = Link::connect(vec![PathSpec::new("p", addr, true); paths], cfg(kind)).unwrap();
        l.send(1, &Message::Control(vec![kind; 100])).unwrap();
        l
    };
    // nobody has accepted anything yet
    let clients = thread::scope(|s| {
        let c = [1, 0, 1].map(|kind| {
            let h = s.spawn(move || connect(kind, 3));
            thread::sleep(Duration::from_millis(100));
            h
        });
        let one = listener.accept(Duration::from_secs(5)).unwrap();
        assert!(matches!(listener.accept(Duration::from_millis(100)), Err(LinkError::Timeout)), "a session of the other kind");
        let two = [0, 1].map(|_| listener.accept_as(&cfg(1), Duration::from_secs(5)).unwrap());
        assert!(matches!(listener.accept_as(&cfg(1), Duration::from_millis(100)), Err(LinkError::Timeout)));
        for (l, kind) in [(&one, 0u8), (&two[0], 1), (&two[1], 1)] {
            assert!(matches!(recv_ok(l).message, Message::Control(b) if b == vec![kind; 100]));
            assert!(l.wait_paths(3, Duration::from_secs(5)), "all connections of a session come together");
            assert_eq!(l.send(1, &Message::Control(vec![9; 5000])).is_ok(), kind == 0, "the settings of the other kind");
        }
        let clients = c.map(|h| h.join().unwrap());
        (clients, one, two)
    });
    // a kind that there is not
    let mut other = cfg(1);
    other.kind = 2;
    assert!(Link::connect(vec![PathSpec::new("p", addr, false)], other).is_err());
    drop(clients);
}

#[test]
fn required_path_missing_means_no_link() {
    let dir = TempDir::new("req");
    let key = make_key(&dir, "k.key");
    let dead = {
        let l = std::net::TcpListener::bind(loopback0()).unwrap();
        l.local_addr().unwrap()
    }; // closed again: nothing listens there
    let mut cfg = test_config(key);
    cfg.connect_deadline = Duration::from_millis(300);
    cfg.connect_timeout = Duration::from_millis(200);
    let r = Link::connect(vec![PathSpec::new("2.5G", dead, true)], cfg);
    assert!(matches!(r, Err(LinkError::Io(_))), "got {:?}", r.err());
}

#[test]
fn run_round_trip_keeps_rows_exact_f32_and_fp16() {
    let env = setup(&[false], |_| {});
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    let mut rng = Rng(11);
    for (i, fmt) in [RowFmt::F32, RowFmt::F16].into_iter().enumerate() {
        let run = make_run(&mut rng, i as u32, 2, 20480, fmt, false);
        env.client.send(1, &Message::Run(run.clone())).unwrap();
        let m = recv_ok(&env.client);
        let Message::RunOk(ok) = m.message else { panic!("not RUN_OK") };
        assert_eq!(ok.window, run.window);
        let want = expect_rows(&run);
        assert_eq!(ok.rows.len(), want.len());
        assert!(ok.rows.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{fmt:?} rows differ");
    }
    env.client.close();
    w.join().unwrap();
}

#[test]
fn duplicate_sequence_is_ignored_and_reanswered_once() {
    let dir = TempDir::new("dup");
    let key = make_key(&dir, "k.key");
    let listener = Listener::bind(&[loopback0()], test_config(key.clone())).unwrap();
    let addr = listener.local_addrs()[0];
    let k2 = key.clone();
    let raw_t = thread::spawn(move || RawPeer::connect(addr, &k2, test_identity(), 777, 0).unwrap());
    let server = Arc::new(listener.accept(Duration::from_secs(5)).unwrap());
    let mut raw = raw_t.join().unwrap();
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(server.clone(), log.clone());

    let mut rng = Rng(5);
    let frame = |seq: u64, window: u32, rng: &mut Rng| {
        let run = make_run(rng, window, 1, 16, RowFmt::F32, false);
        let (ty, fl, body) = Message::Run(run).encode().unwrap();
        (Header { ty, flags: fl | F_FIRST | F_LAST, conv: 9, seq, len: 0, aux: 0 }, body)
    };
    // seq 1 sent twice in a row
    let (h1, b1) = frame(1, 100, &mut rng);
    raw.send(h1, &b1).unwrap();
    raw.send(h1, &b1).unwrap();
    // seq 3 before seq 2: must be held back and delivered in order
    let (h3, b3) = frame(3, 102, &mut rng);
    let (h2, b2) = frame(2, 101, &mut rng);
    raw.send(h3, &b3).unwrap();
    thread::sleep(Duration::from_millis(50));
    assert_eq!(log.lock().unwrap().runs, vec![100], "seq 3 must wait for seq 2");
    raw.send(h2, &b2).unwrap();
    wait_until("three windows seen", Duration::from_secs(3), || log.lock().unwrap().runs.len() >= 3);
    assert_eq!(log.lock().unwrap().runs, vec![100, 101, 102], "once each, in sequence order");

    // collect the answers: exactly one RUN_OK per request so far
    let mut ok_seqs = Vec::new();
    let mut acked = HashSet::new();
    while let Ok(Some(f)) = raw.recv_timeout(Duration::from_millis(400)) {
        match f.hdr.ty {
            T_RUN_OK => ok_seqs.push(f.hdr.seq),
            T_ACK => {
                for e in f.payload.chunks_exact(16) {
                    acked.insert(u64::from_le_bytes(e[8..16].try_into().unwrap()));
                }
            }
            _ => {}
        }
    }
    ok_seqs.sort();
    ok_seqs.dedup(); // a replay of the stored answer to the back-to-back duplicate carries the same seq
    assert_eq!(ok_seqs, vec![1, 2, 3], "one answer per request");
    assert!(acked.contains(&1) && acked.contains(&2) && acked.contains(&3));

    // the request seq 1 arrives AGAIN after it was answered: not delivered, acked again,
    // the stored answer is sent again (same sequence number), nothing is recomputed
    // review fix: the two back-to-back copies of seq 1 at the top of this test can themselves produce a
    // replay when the worker answers between them (1 failure in 20 runs), so count from here
    let replays_before = server.stats().reply_replays;
    raw.send(h1, &b1).unwrap();
    let mut replay = None;
    let mut reack = false;
    while let Ok(Some(f)) = raw.recv_timeout(Duration::from_millis(400)) {
        match f.hdr.ty {
            T_RUN_OK => replay = Some(f.hdr.seq),
            T_ACK => reack |= f.payload.chunks_exact(16).any(|e| u64::from_le_bytes(e[8..16].try_into().unwrap()) == 1),
            _ => {}
        }
    }
    assert_eq!(replay, Some(1));
    assert!(reack);
    assert_eq!(log.lock().unwrap().runs, vec![100, 101, 102], "the worker never saw the duplicate");
    let st = server.stats();
    assert!(st.duplicates_ignored >= 2, "{st:?}");
    assert_eq!(st.reply_replays - replays_before, 1);
    server.close();
    w.join().unwrap();
}

#[test]
fn path_drop_in_the_middle_of_a_bulk_transfer_loses_nothing() {
    // path 0 is the faster one and carries the bulk; it is cut after 1.5 MiB of an 8 MiB message
    let env = setup(&[true, true], |_| {});
    env.proxies[1].set_delay(Duration::from_millis(3));
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    wait_until("path 1 measured slow", Duration::from_secs(6), || {
        let i = env.client.path_info();
        i[1].rtt_p50.map_or(false, |d| d > Duration::from_millis(2)) && i[0].rtt_p50.map_or(false, |d| d < Duration::from_millis(1))
    });
    let mut rng = Rng(3);
    let data: Vec<u8> = (0..8 << 20).map(|_| rng.next() as u8).collect();
    let want = (data.len(), bulk_sum(&data));
    env.proxies[0].cut_c2s_after(3 << 19);
    env.client.send(1, &Message::Bulk(data)).unwrap();
    assert!(env.client.wait_idle(Duration::from_secs(20)), "everything consumed in the end");
    {
        let l = log.lock().unwrap();
        assert_eq!(l.bulk, vec![want], "the bulk message arrived once and intact");
    }
    let st = env.client.stats();
    assert!(st.path_drops >= 1 && st.resent >= 1, "{st:?} {:?} lat {:?}", env.client.path_info(), env.client.latency_path());
    assert!(env.client.path_info()[0].drops >= 1);
    // the cut path comes back by itself and needs the probes first
    assert!(env.client.wait_paths(2, Duration::from_secs(5)), "path 0 rejoined");
    assert!(env.server.wait_paths(2, Duration::from_secs(5)), "server side too");
    env.client.close();
    w.join().unwrap();
}

#[test]
fn path_drop_during_a_stream_of_windows_loses_nothing() {
    let env = setup(&[true, true], |_| {});
    env.proxies[1].set_delay(Duration::from_millis(2));
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    wait_until("RTT samples", Duration::from_secs(3), || env.client.path_info().iter().all(|p| p.rtt_samples >= 4));
    let n = 600u32;
    let client = env.client.clone();
    let sender = thread::spawn(move || {
        let mut rng = Rng(21);
        let mut sent = Vec::new();
        for w in 0..n {
            let run = make_run(&mut rng, w, 1 + (w % 2) as usize, 20480, if w % 3 == 0 { RowFmt::F16 } else { RowFmt::F32 }, false);
            client.send(2, &Message::Run(run.clone())).unwrap();
            sent.push(run);
            if w % 50 == 49 {
                thread::sleep(Duration::from_millis(2));
            }
        }
        sent
    });
    // pull the cable on path 0 while windows are in flight, plug it back later
    thread::sleep(Duration::from_millis(60));
    env.proxies[0].set_down(true);
    let mut got: Vec<RunOk> = Vec::new();
    let mut plugged = false;
    let t0 = Instant::now();
    while got.len() < n as usize {
        if !plugged && t0.elapsed() > Duration::from_millis(600) {
            env.proxies[0].set_down(false);
            plugged = true;
        }
        let m = env.client.recv_timeout(Duration::from_secs(15)).expect("answer in time");
        let Message::RunOk(ok) = m.message else { panic!() };
        got.push(ok);
    }
    let sent = sender.join().unwrap();
    for (i, (ok, run)) in got.iter().zip(&sent).enumerate() {
        assert_eq!(ok.window, i as u32, "answers arrive in order, none missing, none twice");
        let want = expect_rows(run);
        assert!(ok.rows.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "window {i} rows");
    }
    assert!(env.client.recv_timeout(Duration::from_millis(300)).is_err(), "no extra answer");
    assert_eq!(log.lock().unwrap().runs, (0..n).collect::<Vec<_>>(), "worker saw every window exactly once, in order");
    let st = env.client.stats();
    assert!(st.path_drops >= 1, "{st:?}");
    env.client.close();
    w.join().unwrap();
}

#[test]
fn speculative_window_survives_a_resend_and_discard_works() {
    let env = setup(&[true, true], |_| {});
    env.proxies[1].set_delay(Duration::from_millis(3));
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    wait_until("path 0 is the latency path", Duration::from_secs(8), || {
        env.client.path_info()[1].rtt_p50.map_or(false, |d| d > Duration::from_millis(2))
            && env.client.latency_path() == Some(0)
            // review fix: the WORKER picks its own latency path for RUN_OK; if it still prefers path 1
            // the answer bypasses the black hole and the test sees no re-send (1 failure in 20 runs)
            && env.server.path_info()[1].rtt_p50.map_or(false, |d| d > Duration::from_millis(2))
            && env.server.latency_path() == Some(0)
    });
    // path 0 stops carrying anything from the worker to us (a silent black hole): the RUN
    // reaches the worker, its acknowledgement and answer never come back on path 0, the
    // watchdog declares path 0 dead after 3 missed heartbeats and the RUN is re-sent on path 1
    let mut rng = Rng(8);
    let run = make_run(&mut rng, 7, 1, 64, RowFmt::F32, true);
    env.proxies[0].set_blackhole_s2c(true);
    env.client.send(5, &Message::Run(run.clone())).unwrap();
    let m = recv_ok(&env.client);
    let Message::RunOk(ok) = m.message else { panic!() };
    assert_eq!(ok.window, 7);
    assert_eq!(ok.rows, run.rows);
    env.proxies[0].set_blackhole_s2c(false);
    assert!(env.client.recv_timeout(Duration::from_millis(400)).is_err(), "answered exactly once");
    {
        let l = log.lock().unwrap();
        assert_eq!(l.runs, vec![7], "the re-sent RUN was not run twice");
        assert!(l.spec_buffers.contains(&7), "the speculative window's side buffers are still there after the re-send");
    }
    let (cs, ss) = (env.client.stats(), env.server.stats());
    assert!(cs.resent >= 1, "{cs:?}");
    assert!(ss.duplicates_ignored >= 1, "{ss:?}");
    // DISCARD: ordered after the RUN it refers to, drops the buffers; a second window is
    // discarded before it is committed, a third is committed
    let r2 = make_run(&mut rng, 8, 1, 64, RowFmt::F16, true);
    let r3 = make_run(&mut rng, 9, 1, 64, RowFmt::F16, true);
    env.client.send(5, &Message::Run(r2)).unwrap();
    env.client.send(5, &Message::Discard { window: 8 }).unwrap();
    env.client.send(5, &Message::Run(r3)).unwrap();
    env.client.send(5, &Message::Commit { window: 9, n_keep: 1 }).unwrap();
    env.client.send(5, &Message::Discard { window: 7 }).unwrap();
    env.client.send(5, &Message::Abort { window: 7 }).unwrap();
    let mut oks = 0;
    let mut abort_ok = false;
    while !(oks == 2 && abort_ok) {
        match recv_ok(&env.client).message {
            Message::RunOk(_) => oks += 1,
            Message::AbortOk { window: 7, valid_len: 5 } => abort_ok = true,
            other => panic!("unexpected {other:?}"),
        }
    }
    let l = log.lock().unwrap();
    assert_eq!(l.order, ["run7", "run8", "discard8", "run9", "commit9", "discard7", "abort7"]);
    assert!(l.spec_buffers.is_empty());
    assert_eq!((l.discards.clone(), l.commits.clone()), (vec![8, 7], vec![(9, 1)]));
    drop(l);
    env.client.close();
    w.join().unwrap();
}

#[test]
fn corrupted_frame_on_the_wire_is_rejected_and_the_message_still_arrives_once() {
    let env = setup(&[true], |_| {});
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    let mut rng = Rng(77);
    // flip a bit inside the next message's payload (offset counted from now)
    env.proxies[0].flip_c2s_at(40_000);
    let run = make_run(&mut rng, 1, 2, 20480, RowFmt::F32, false);
    env.client.send(1, &Message::Run(run.clone())).unwrap();
    let m = recv_ok(&env.client);
    let Message::RunOk(ok) = m.message else { panic!() };
    assert_eq!(ok.rows, run.rows, "the data that arrived is the data that was sent");
    assert!(env.client.recv_timeout(Duration::from_millis(300)).is_err());
    assert_eq!(log.lock().unwrap().runs, vec![1]);
    assert!(env.server.stats().corrupt_frames >= 1, "{:?}", env.server.stats());
    assert!(env.client.stats().path_drops >= 1);
    env.client.close();
    w.join().unwrap();
}

#[test]
fn back_pressure_blocks_the_sender_until_the_receiver_reads() {
    let env = setup(&[false], |c| {
        c.window_bytes = 300_000;
        c.send_timeout = Duration::from_millis(400);
    });
    let blob = Message::Bulk(vec![1u8; 100_000]);
    for _ in 0..3 {
        env.client.try_send(1, &blob).unwrap();
    }
    assert!(matches!(env.client.try_send(1, &blob), Err(LinkError::WouldBlock)));
    let t0 = Instant::now();
    assert!(matches!(env.client.send(1, &blob), Err(LinkError::Timeout)));
    assert!(t0.elapsed() >= Duration::from_millis(350));
    // the receiver reads one: the window opens (the acknowledgement is the credit)
    let _ = recv_ok(&env.server);
    wait_until("window opens", Duration::from_secs(3), || env.client.try_send(1, &blob).is_ok());
    // all messages are still intact: 3 more to read (2 unread + the one just sent)
    for _ in 0..3 {
        let m = recv_ok(&env.server);
        assert!(matches!(m.message, Message::Bulk(ref b) if b.len() == 100_000 && b.iter().all(|x| *x == 1)));
    }
    assert!(env.client.close());
}

#[test]
fn clean_shutdown_delivers_everything_then_reports_closed() {
    let env = setup(&[false, false], |_| {});
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let server = env.server.clone();
    let w = spawn_worker(server.clone(), log.clone());
    for i in 0..50u32 {
        env.client.send(3, &Message::Control(vec![i as u8; 100])).unwrap();
        env.client.send(4, &Message::Bulk(vec![i as u8; 50_000])).unwrap();
    }
    assert!(env.client.close(), "everything was consumed before the goodbye");
    w.join().unwrap(); // worker loop ends on LinkError::Closed
    let l = log.lock().unwrap();
    assert_eq!(l.controls.len(), 50);
    assert_eq!(l.bulk.len(), 50);
    assert!(l.controls.iter().enumerate().all(|(i, c)| c == &vec![i as u8; 100]), "control messages in order");
    drop(l);
    assert!(matches!(server.recv_timeout(Duration::from_millis(100)), Err(LinkError::Closed)));
    assert!(matches!(env.client.send(1, &Message::Control(vec![])), Err(LinkError::Closed)));
    assert!(server.close());
    drop(env.listener);
}

/// The path with the shorter round trips came up later and has not been measured: that alone does not make it the one for bulk messages.
#[test]
fn a_path_that_is_not_measured_gets_no_bulk() {
    let env = setup(&[true, true], |_| {});
    env.proxies[0].set_delay(Duration::from_millis(1));
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    env.client.probe_path(0, 8, 4, 2).unwrap();
    let sent = |to: usize| {
        let before = env.client.path_info();
        env.client.send(1, &Message::Bulk(vec![7; 2 << 20])).unwrap();
        assert!(env.client.wait_idle(Duration::from_secs(10)));
        let after = env.client.path_info();
        let by = [0, 1].map(|i| after[i].tx_bytes - before[i].tx_bytes);
        assert!(by[to] >= 2 << 20 && by[1 - to] < 1 << 20, "by path: {by:?}, wanted {to}: {:?}", after.iter().map(|p| p.goodput_mb_s).collect::<Vec<_>>());
    };
    sent(0);
    env.client.measure();
    let info = env.client.path_info();
    assert!(info[1].goodput_mb_s > info[0].goodput_mb_s, "{info:?}");
    sent(1);
    env.client.close();
    w.join().unwrap();
}

#[test]
fn faster_path_carries_latency_messages_and_bulk_goes_to_the_other_path() {
    let env = setup(&[true, true], |c| c.busy_share = 0.0);
    env.proxies[0].set_delay(Duration::from_millis(3)); // path 0 slow
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    wait_until("latency path moves to the faster path 1", Duration::from_secs(5), || env.client.latency_path() == Some(1));
    let before = env.client.path_info();
    let mut rng = Rng(4);
    let blob: Vec<u8> = (0..3 << 20).map(|_| rng.next() as u8).collect();
    let want = (blob.len(), bulk_sum(&blob));
    let t0 = Instant::now();
    let mut windows = 0;
    let mut bulk_sent = false;
    while t0.elapsed() < Duration::from_millis(1200) {
        if !bulk_sent && t0.elapsed() > Duration::from_millis(200) {
            env.client.send(1, &Message::Bulk(blob.clone())).unwrap();
            bulk_sent = true;
        }
        let run = make_run(&mut rng, windows, 1, 1024, RowFmt::F32, false);
        env.client.send(2, &Message::Run(run)).unwrap();
        let _ = recv_ok(&env.client);
        windows += 1;
        thread::sleep(Duration::from_millis(2));
    }
    assert!(env.client.wait_idle(Duration::from_secs(10)));
    let after = env.client.path_info();
    let tx0 = after[0].tx_bytes - before[0].tx_bytes;
    let tx1 = after[1].tx_bytes - before[1].tx_bytes;
    println!("bytes sent: slow path 0: {tx0}, fast path 1: {tx1}; windows {windows}");
    assert!(tx0 >= 2 << 20, "the bulk message used the slow path while latency traffic was running");
    assert!(tx1 > 0 && tx1 < tx0, "latency traffic stayed on the fast path");
    assert_eq!(log.lock().unwrap().bulk, vec![want]);
    assert_eq!(env.client.latency_path(), Some(1));
    env.client.close();
    w.join().unwrap();
}

#[test]
fn bulk_stays_on_the_faster_path_when_the_other_one_is_much_slower() {
    let env = setup(&[true, true], |_| {});
    env.proxies[0].set_delay(Duration::from_millis(3));
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    wait_until("latency path moves to the faster path 1", Duration::from_secs(5), || env.client.latency_path() == Some(1));
    // the round trips from before the delay are still among those that rank the paths, and the first ones of all, which can take ms on both
    wait_until("the delay shows", Duration::from_secs(10), || {
        let rtt = env.client.path_info().iter().map(|p| p.rtt_p50.unwrap_or_default()).collect::<Vec<_>>();
        rtt[0] > Duration::from_micros(2500) && rtt[1] < Duration::from_micros(1000)
    });
    let before = env.client.path_info();
    let mut rng = Rng(5);
    env.client.send(2, &Message::Run(make_run(&mut rng, 0, 1, 1024, RowFmt::F32, false))).unwrap(); // the fast path is busy now
    env.client.send(1, &Message::Bulk(vec![7; 2 << 20])).unwrap();
    let _ = recv_ok(&env.client);
    assert!(env.client.wait_idle(Duration::from_secs(10)));
    let after = env.client.path_info();
    let (slow, fast) = (after[0].tx_bytes - before[0].tx_bytes, after[1].tx_bytes - before[1].tx_bytes);
    assert!(fast >= 2 << 20 && slow < 1 << 20, "slow path {slow} bytes, fast path {fast}");
    env.client.close();
    w.join().unwrap();
}

#[test]
fn probes_report_round_trip_and_goodput() {
    let env = setup(&[false], |_| {});
    let rep = env.client.probe_path(0, 256, 40, 8).unwrap();
    println!(
        "probe: 64 B p50 {:?} p99 {:?}; 80 KB p50 {:?}; goodput 1 stream {:.0} MB/s, 4 streams {:.0} MB/s",
        rep.rtt_64b.p50, rep.rtt_64b.p99, rep.rtt_80kb.p50, rep.goodput_1_stream_mb_s, rep.goodput_4_streams_mb_s
    );
    assert!(rep.rtt_64b.n == 256 && rep.rtt_80kb.n == 40);
    assert!(rep.goodput_1_stream_mb_s > 1.0 && rep.goodput_4_streams_mb_s > 1.0);
    assert!(env.client.path_info()[0].goodput_mb_s.is_some());
    env.client.close();
}

fn round_trips(fmt: RowFmt, count: usize) -> Summary {
    let env = setup(&[false], |_| {});
    let log = Arc::new(Mutex::new(WorkerLog::default()));
    let w = spawn_worker(env.server.clone(), log.clone());
    let mut rng = Rng(1234);
    let mut samples = Vec::with_capacity(count);
    let mut rows_sent = 0usize;
    // mean window of 1.26 rows: 13 of every 50 windows have 2 rows, the others 1
    for i in 0..(count + 300) {
        let t = if i % 50 < 13 { 2 } else { 1 };
        let run = make_run(&mut rng, i as u32, t, 20480, fmt, false);
        let t0 = Instant::now();
        env.client.send(1, &Message::Run(run.clone())).unwrap();
        let m = env.client.recv_timeout(Duration::from_secs(10)).expect("answer");
        let dt = t0.elapsed();
        let Message::RunOk(ok) = m.message else { panic!() };
        assert_eq!(ok.window, i as u32);
        let want = expect_rows(&run);
        assert!(ok.rows.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "window {i}");
        if i >= 300 {
            samples.push(dt);
            rows_sent += t;
        }
    }
    assert_eq!(samples.len(), count);
    assert!(env.client.recv_timeout(Duration::from_millis(100)).is_err());
    assert_eq!(log.lock().unwrap().runs.len(), count + 300, "no window lost, none run twice");
    let st = env.client.stats();
    assert_eq!((st.path_drops, st.resent), (0, 0), "{st:?}");
    let s = Summary::of(&samples).unwrap();
    println!(
        "{count} round trips, {fmt:?}, {:.2} rows per window ({} B/window out): min {:?}  p50 {:?}  p90 {:?}  p99 {:?}  max {:?}  mean {:?}",
        rows_sent as f64 / count as f64,
        fmt.row_bytes(20480) * 126 / 100 + 32 * 126 / 100,
        s.min, s.p50, s.p90, s.p99, s.max, s.mean
    );
    env.client.close();
    w.join().unwrap();
    s
}

#[test]
fn ten_thousand_round_trips_f32() {
    let s = round_trips(RowFmt::F32, 10_000);
    assert!(s.p99 < Duration::from_millis(500), "p99 {:?}", s.p99);
}

#[test]
fn ten_thousand_round_trips_fp16() {
    let s = round_trips(RowFmt::F16, 10_000);
    assert!(s.p99 < Duration::from_millis(500), "p99 {:?}", s.p99);
}

#[test]
fn the_way_is_kept_warm_only_while_windows_pass() {
    let env = setup(&[false], |c| {
        c.heartbeat = Duration::from_secs(20);
        c.awake = Duration::from_millis(100);
        c.warm = Duration::from_micros(500);
    });
    let sent = |l: &Link| l.path_info()[0].tx_bytes;
    let w = spawn_worker(env.server.clone(), Arc::new(Mutex::new(WorkerLog::default())));
    thread::sleep(Duration::from_millis(100));
    let before = (sent(&env.client), sent(&env.server));
    thread::sleep(Duration::from_millis(100));
    let frame = (HDR + TAG) as u64;
    // (a ping may pass)
    let quiet = |a: (u64, u64), b: (u64, u64)| b.0 - a.0 < 10 * frame && b.1 - a.1 < 10 * frame;
    assert!(quiet(before, (sent(&env.client), sent(&env.server))), "no window yet");
    let mut rng = Rng(3);
    // the first answer; the worker waits for the next window awake
    for window in 0..2 {
        env.client.send(1, &Message::Run(make_run(&mut rng, window, 1, 16, RowFmt::F32, false))).unwrap();
        assert!(matches!(env.client.recv_timeout(Duration::from_secs(2)).unwrap().message, Message::RunOk(_)));
    }
    let a = (sent(&env.client), sent(&env.server));
    thread::sleep(Duration::from_millis(50));
    let b = (sent(&env.client), sent(&env.server));
    assert!(b.0 - a.0 >= 10 * frame && b.1 - a.1 >= 10 * frame, "both ways: {a:?} {b:?}");
    thread::sleep(Duration::from_millis(200));
    let c = (sent(&env.client), sent(&env.server));
    thread::sleep(Duration::from_millis(200));
    assert!(quiet(c, (sent(&env.client), sent(&env.server))), "quiet again");
    env.client.close();
    w.join().unwrap();
}
