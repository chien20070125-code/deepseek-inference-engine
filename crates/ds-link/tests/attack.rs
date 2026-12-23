//! Review attack tests for ds-link. Every socket is 127.0.0.1 with an OS-chosen port; keys live in a temp folder.

use ds_link::hs::Hello;
use ds_link::raw::RawPeer;
use ds_link::rows::{f16_to_f32, f32_to_f16};
use ds_link::testutil::*;
use ds_link::wire::*;
use ds_link::*;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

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

fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + timeout;
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for: {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

/// Listener with `n` paths + a first raw peer on path 0 of session `session`; returns the server link.
fn raw_env(n: usize, session: u64) -> (TempDir, Key, Listener, Arc<Link>, Vec<RawPeer>) {
    let dir = TempDir::new("atk");
    let key = make_key(&dir, "k.key");
    let listener = Listener::bind(&vec![loopback0(); n], test_config(key.clone())).unwrap();
    let addr0 = listener.local_addrs()[0];
    let k2 = key.clone();
    let t = thread::spawn(move || RawPeer::connect(addr0, &k2, test_identity(), session, 0).unwrap());
    let server = Arc::new(listener.accept(Duration::from_secs(5)).unwrap());
    let p0 = t.join().unwrap();
    (dir, key, listener, server, vec![p0])
}

fn ctl_frame(conv: u32, seq: u64, body: &[u8]) -> (Header, Vec<u8>) {
    (Header { ty: T_CONTROL, flags: F_FIRST | F_LAST, conv, seq, len: 0, aux: 0 }, body.to_vec())
}

fn drain(link: &Link, ms: u64) -> Vec<Incoming> {
    let mut v = Vec::new();
    while let Ok(m) = link.recv_timeout(Duration::from_millis(ms)) {
        v.push(m);
    }
    v
}

// ------------------------------------------------------------ 1. frame cut at every byte

#[test]
fn atk_frame_cut_at_every_byte_position_wire_level() {
    let key = [3u8; 16];
    let payload: Vec<u8> = (0..60u8).collect();
    let mut tx = Tagger::keyed(key);
    let mut sc = Vec::new();
    let mut good = Vec::new();
    let h = Header { ty: T_RUN, flags: F_LAST, conv: 1, seq: 1, len: payload.len() as u32, aux: 0 };
    write_frame(&mut good, &mut tx, &mut sc, &h, &payload).unwrap();
    for n in 0..good.len() {
        let mut rx = Tagger::keyed(key);
        let r = read_frame(&mut std::io::Cursor::new(&good[..n]), &mut rx, 1 << 20);
        assert!(r.is_err(), "a frame cut to {n} bytes was accepted");
    }
}

#[test]
fn atk_frame_cut_at_every_byte_position_on_a_live_link() {
    let (_d, key, listener, server, _keep) = raw_env(1, 4001);
    let addr = listener.local_addrs()[0];
    let body: Vec<u8> = (0..40u8).collect();
    let (h, b) = ctl_frame(2, 1, &body);
    let total = HDR + body.len() + TAG;
    for n in 0..total {
        let p = RawPeer::connect(addr, &key, test_identity(), 4001, 0).unwrap();
        p.send_prefix_and_close(h, &b, n).unwrap();
    }
    assert!(server.try_recv().is_none(), "a partial frame produced a message");
    // now the whole frame on a fresh connection: exactly one message
    let mut p = RawPeer::connect(addr, &key, test_identity(), 4001, 0).unwrap();
    p.send(h, &b).unwrap();
    let m = server.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(matches!(&m.message, Message::Control(x) if *x == body));
    assert!(drain(&server, 200).is_empty(), "delivered more than once");
    assert_eq!(server.stats().msgs_received, 1);
}

// ------------------------------------------------------------ 2. lying length field

#[test]
fn atk_length_field_of_four_gigabytes() {
    let (_d, key, listener, server, mut keep) = raw_env(1, 4002);
    let addr = listener.local_addrs()[0];
    for len in [u32::MAX, 0x8000_0000, 0x1000_0000, 4 * 1024 * 1024 + 1] {
        let mut p = RawPeer::connect(addr, &key, test_identity(), 4002, 0).unwrap();
        let h = Header { ty: T_BULK, flags: F_LAST | F_BULK, conv: 1, seq: 1, len, aux: 0 };
        let mut b = h.to_bytes().to_vec();
        b.extend_from_slice(&[0u8; 100]); // far less than it claims
        let t0 = Instant::now();
        p.send_bytes(&b).unwrap();
        assert!(p.is_closed_by_peer(Duration::from_secs(3)), "len {len:#x}: connection kept open");
        eprintln!("len {len:#x}: dropped after {:?}", t0.elapsed());
    }
    assert!(server.stats().corrupt_frames >= 4);
    // link still works afterwards
    let mut p = RawPeer::connect(addr, &key, test_identity(), 4002, 0).unwrap();
    let (h, b) = ctl_frame(1, 1, b"ok");
    p.send(h, &b).unwrap();
    assert!(server.recv_timeout(Duration::from_secs(3)).is_ok());
    keep.clear();
}

// ------------------------------------------------------------ 3. replay

struct Recorder {
    addr: std::net::SocketAddr,
    c2s: Arc<Mutex<Vec<u8>>>,
}

fn recorder(target: std::net::SocketAddr) -> Recorder {
    let l = TcpListener::bind(loopback0()).unwrap();
    let addr = l.local_addr().unwrap();
    let c2s = Arc::new(Mutex::new(Vec::new()));
    let rec = c2s.clone();
    thread::spawn(move || {
        let Ok((client, _)) = l.accept() else { return };
        let server = TcpStream::connect(target).unwrap();
        let (mut cr, mut sw) = (client.try_clone().unwrap(), server.try_clone().unwrap());
        let (mut sr, mut cw) = (server, client);
        thread::spawn(move || {
            let mut b = vec![0u8; 8192];
            while let Ok(n) = sr.read(&mut b) {
                if n == 0 || cw.write_all(&b[..n]).is_err() {
                    break;
                }
            }
        });
        let mut b = vec![0u8; 8192];
        while let Ok(n) = cr.read(&mut b) {
            if n == 0 {
                break;
            }
            rec.lock().unwrap().extend_from_slice(&b[..n]);
            if sw.write_all(&b[..n]).is_err() {
                break;
            }
        }
    });
    Recorder { addr, c2s }
}

#[test]
fn atk_replay_of_an_old_authenticated_message() {
    let (_d, key, listener, server, _keep) = raw_env(1, 4003);
    let addr = listener.local_addrs()[0];
    // (a) a data frame recorded on one connection, replayed on a NEW connection (same session)
    let mut a = RawPeer::connect(addr, &key, test_identity(), 4003, 0).unwrap();
    let (h, b) = ctl_frame(1, 1, b"pay-once");
    a.send(h, &b).unwrap();
    assert!(matches!(server.recv_timeout(Duration::from_secs(3)).unwrap().message, Message::Control(_)));
    let log = a.sent_log.clone();
    let mut c = RawPeer::connect(addr, &key, test_identity(), 4003, 0).unwrap();
    c.send_bytes(&log).unwrap();
    assert!(c.is_closed_by_peer(Duration::from_secs(3)), "replayed frame on a new connection was not rejected");
    assert!(drain(&server, 300).is_empty(), "replayed frame was delivered");
    // (b) the same bytes again on the SAME connection
    let mut d = RawPeer::connect(addr, &key, test_identity(), 4003, 0).unwrap();
    let (h2, b2) = ctl_frame(1, 2, b"second");
    d.send(h2, &b2).unwrap();
    assert!(server.recv_timeout(Duration::from_secs(3)).is_ok());
    let again = d.sent_log.clone();
    d.send_bytes(&again).unwrap();
    assert!(d.is_closed_by_peer(Duration::from_secs(3)), "same-connection replay not rejected");
    assert!(drain(&server, 300).is_empty());
    assert!(server.stats().corrupt_frames >= 2);
}

#[test]
fn atk_replay_of_a_recorded_handshake() {
    let dir = TempDir::new("hsr");
    let key = make_key(&dir, "k.key");
    let listener = Listener::bind(&[loopback0()], test_config(key.clone())).unwrap();
    let rec = recorder(listener.local_addrs()[0]);
    let spec = PathSpec::new("p", rec.addr, true);
    let cfg = test_config(key);
    let c = thread::spawn(move || Link::connect(vec![spec], cfg).unwrap());
    let _server = listener.accept(Duration::from_secs(5)).unwrap();
    let _client = c.join().unwrap();
    wait_until("recorded bytes", Duration::from_secs(2), || rec.c2s.lock().unwrap().len() >= 172);
    let rec_bytes = rec.c2s.lock().unwrap().clone();
    let before = listener.refused_counts().1;
    // replay HELLO (108 B) + AUTH (64 B) of the recorded session on a new connection
    let mut s = TcpStream::connect(listener.local_addrs()[0]).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s.write_all(&rec_bytes[..108]).unwrap();
    let reply = read_frame(&mut s, &mut Tagger::plain(), 4096).unwrap();
    assert_eq!(reply.hdr.ty, T_HELLO_REPLY);
    s.write_all(&rec_bytes[108..172]).unwrap();
    let mut buf = [0u8; 64];
    let r = s.read(&mut buf);
    assert!(matches!(r, Ok(0) | Err(_)), "server answered a replayed AUTH: {r:?}");
    wait_until("auth failure counted", Duration::from_secs(2), || listener.refused_counts().1 > before);
    let _ = Hello::new(0, 0, 1, test_identity()); // (hello nonce is fresh each time: checked in hs unit tests)
}

// ------------------------------------------------------------ 4. racing re-sends

/// Piece `i` of three pieces of one length.
fn bulk_chunk(conv: u32, seq: u64, i: u32, last: bool, data: &[u8]) -> (Header, Vec<u8>) {
    let ends = if i == 0 { F_FIRST } else { 0 } | if last { F_LAST } else { 0 };
    (Header { ty: T_BULK, flags: F_BULK | ends, conv, seq, len: 0, aux: (2 - i) * data.len() as u32 }, data.to_vec())
}

#[test]
fn atk_two_resends_racing_the_original_on_one_connection() {
    // the same 3-chunk message written three times at once on one connection: chunks interleave
    let (_d, _key, _l, server, mut keep) = raw_env(1, 4004);
    let mut p = keep.pop().unwrap();
    let data: Vec<Vec<u8>> = (0..3u8).map(|c| (0..1000u32).map(|i| (i as u8) ^ (c * 77)).collect()).collect();
    let want: Vec<u8> = data.concat();
    for i in 0..3u32 {
        for _copy in 0..2 {
            let (h, b) = bulk_chunk(7, 1, i, i == 2, &data[i as usize]);
            p.send(h, &b).unwrap();
        }
    }
    let got = drain(&server, 500);
    let delivered: Vec<&Incoming> = got.iter().collect();
    for m in &delivered {
        let Message::Bulk(b) = &m.message else { panic!() };
        assert_eq!(b.len(), want.len(), "BULK DELIVERED WITH WRONG LENGTH {}", b.len());
        assert_eq!(*b, want, "BULK DELIVERED CORRUPTED");
    }
    assert!(delivered.len() <= 1, "delivered {} times", delivered.len());
}

#[test]
fn atk_original_and_resend_race_across_two_paths() {
    let (_d, key, listener, server, mut keep) = raw_env(2, 4005);
    let mut p0 = keep.pop().unwrap();
    let mut p1 = RawPeer::connect(listener.local_addrs()[1], &key, test_identity(), 4005, 1).unwrap();
    let data: Vec<Vec<u8>> = (0..3u8).map(|c| vec![c + 1; 500]).collect();
    let want: Vec<u8> = data.concat();
    // original starts on path 0 ...
    let (h, b) = bulk_chunk(7, 1, 0, false, &data[0]);
    p0.send(h, &b).unwrap();
    // ... the re-send completes on path 1 ...
    for i in 0..3u32 {
        let (h, b) = bulk_chunk(7, 1, i, i == 2, &data[i as usize]);
        p1.send(h, &b).unwrap();
    }
    // ... then the original finishes
    for i in 1..3u32 {
        let (h, b) = bulk_chunk(7, 1, i, i == 2, &data[i as usize]);
        p0.send(h, &b).unwrap();
    }
    let got = drain(&server, 500);
    assert_eq!(got.len(), 1, "delivered {} times", got.len());
    let Message::Bulk(b) = &got[0].message else { panic!() };
    assert_eq!(*b, want);
    assert!(server.stats().duplicates_ignored >= 1);
}

// ------------------------------------------------------------ 7. out of order across two paths

#[test]
fn atk_out_of_order_arrival_across_two_paths() {
    let (_d, key, listener, server, mut keep) = raw_env(2, 4006);
    let mut p0 = keep.pop().unwrap();
    let mut p1 = RawPeer::connect(listener.local_addrs()[1], &key, test_identity(), 4006, 1).unwrap();
    let send = |p: &mut RawPeer, seq: u64| {
        let (h, b) = ctl_frame(9, seq, &seq.to_le_bytes());
        p.send(h, &b).unwrap();
    };
    send(&mut p1, 3);
    send(&mut p0, 5);
    send(&mut p1, 2);
    send(&mut p0, 2); // duplicate of 2 on the other path
    thread::sleep(Duration::from_millis(100));
    assert!(server.try_recv().is_none(), "something delivered before seq 1 arrived");
    send(&mut p0, 1);
    send(&mut p1, 4);
    send(&mut p1, 5);
    send(&mut p0, 3);
    let got = drain(&server, 400);
    let seqs: Vec<u64> = got.iter().map(|m| m.seq).collect();
    assert_eq!(seqs, vec![1, 2, 3, 4, 5], "order or multiplicity wrong");
}

// ------------------------------------------------------------ 6. hello cut / peer closes

#[test]
fn atk_peer_closes_in_the_middle_of_the_hello() {
    let dir = TempDir::new("hc");
    let key = make_key(&dir, "k.key");
    let listener = Listener::bind(&[loopback0()], test_config(key.clone())).unwrap();
    let addr = listener.local_addrs()[0];
    // a well-formed HELLO frame, cut at every byte, then closed
    let hello = Hello::new(0, 0, 55, test_identity()).to_bytes();
    let mut framed = Vec::new();
    let h = Header { ty: T_HELLO, flags: 0, conv: 0, seq: 0, len: hello.len() as u32, aux: 0 };
    write_frame(&mut framed, &mut Tagger::plain(), &mut Vec::new(), &h, &hello).unwrap();
    for n in 0..=framed.len() {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(&framed[..n]).unwrap();
        if n == framed.len() {
            // full hello then hang up before AUTH
            let _ = read_frame(&mut s, &mut Tagger::plain(), 4096);
        }
    }
    let t0 = Instant::now();
    let c = thread::spawn({
        let k = key.clone();
        move || Link::connect(vec![PathSpec::new("p", addr, true)], test_config(k))
    });
    let _srv = listener.accept(Duration::from_secs(5)).unwrap();
    let cl = c.join().unwrap().unwrap();
    eprintln!("real connect after {} half-hellos took {:?}", framed.len() + 1, t0.elapsed());
    drop(cl);
}

#[test]
fn atk_server_closes_in_the_middle_of_its_reply_or_says_nothing() {
    let dir = TempDir::new("hc2");
    let key = make_key(&dir, "k.key");
    // fake server: for each connection read the HELLO, write k bytes of garbage-but-framed reply, close
    let l = TcpListener::bind(loopback0()).unwrap();
    let addr = l.local_addr().unwrap();
    let mode = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (m2, s2) = (mode.clone(), stop.clone());
    l.set_nonblocking(true).unwrap();
    let t = thread::spawn(move || {
        let mut held = Vec::new();
        while !s2.load(SeqCst) {
            match l.accept() {
                Ok((mut s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let mut b = [0u8; 108];
                    let _ = s.read_exact(&mut b);
                    let m = m2.load(SeqCst);
                    if m == 0 {
                        let mut f = Vec::new();
                        let pl = vec![0u8; 108];
                        let h = Header { ty: T_HELLO_REPLY, flags: 0, conv: 0, seq: 0, len: 108, aux: 0 };
                        write_frame(&mut f, &mut Tagger::plain(), &mut Vec::new(), &h, &pl).unwrap();
                        let n = (held.len() * 7) % f.len();
                        let _ = s.write_all(&f[..n]);
                        held.push(0);
                    } else {
                        held.push(1); // keep it open, say nothing
                        std::mem::forget(s);
                    }
                }
                Err(_) => thread::sleep(Duration::from_millis(2)),
            }
        }
    });
    let mut cfg = test_config(key.clone());
    cfg.connect_deadline = Duration::from_millis(600);
    let t0 = Instant::now();
    let r = Link::connect(vec![PathSpec::new("p", addr, true)], cfg.clone());
    eprintln!("cut reply: {:?} after {:?}", r.as_ref().err().map(|e| e.to_string()), t0.elapsed());
    assert!(r.is_err());
    assert!(t0.elapsed() < Duration::from_secs(4));
    mode.store(1, SeqCst);
    cfg.hello_timeout = Duration::from_millis(400);
    let t0 = Instant::now();
    let r = Link::connect(vec![PathSpec::new("p", addr, true)], cfg);
    eprintln!("silent server: {:?} after {:?}", r.as_ref().err().map(|e| e.to_string()), t0.elapsed());
    assert!(r.is_err());
    assert!(t0.elapsed() < Duration::from_secs(4), "connect hung for {:?}", t0.elapsed());
    stop.store(true, SeqCst);
    t.join().unwrap();
}

#[test]
fn atk_sixteen_silent_connections_lock_out_a_real_peer() {
    // informational: the listener allows 16 half-open handshakes, each held for hello_timeout
    let dir = TempDir::new("dos");
    let key = make_key(&dir, "k.key");
    let mut cfg = test_config(key.clone());
    cfg.hello_timeout = Duration::from_secs(2);
    let listener = Listener::bind(&[loopback0()], cfg.clone()).unwrap();
    let addr = listener.local_addrs()[0];
    let _silent: Vec<TcpStream> = (0..16).map(|_| TcpStream::connect(addr).unwrap()).collect();
    thread::sleep(Duration::from_millis(200));
    let mut c2 = cfg.clone();
    c2.connect_deadline = Duration::from_millis(500);
    let t0 = Instant::now();
    let r = Link::connect(vec![PathSpec::new("p", addr, true)], c2);
    eprintln!("connect during 16 silent half-open handshakes: ok={} after {:?}", r.is_ok(), t0.elapsed());
}

// ------------------------------------------------------------ 5/8. stall and random drops

fn echo_worker(server: Arc<Link>, runs: Arc<Mutex<Vec<u32>>>) -> thread::JoinHandle<()> {
    thread::spawn(move || loop {
        let m = match server.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => m,
            Err(LinkError::Timeout) => continue,
            Err(_) => return,
        };
        if let Message::Run(r) = &m.message {
            runs.lock().unwrap().push(r.window);
            let ok = Message::RunOk(RunOk { window: r.window, fmt: r.fmt, vals_per_row: r.vals_per_row, rows: r.rows.clone(), tap_fmt: r.fmt, taps: vec![], more: vec![] });
            if server.reply(&m, &ok).is_err() {
                return;
            }
        }
    })
}

struct Pair {
    _dir: TempDir,
    _listener: Listener,
    client: Arc<Link>,
    server: Arc<Link>,
    proxies: Vec<Proxy>,
}

fn pair(n: usize, tweak: impl Fn(&mut LinkConfig)) -> Pair {
    let dir = TempDir::new("pair");
    let key = make_key(&dir, "k.key");
    let mut cfg = test_config(key);
    tweak(&mut cfg);
    let listener = Listener::bind(&vec![loopback0(); n], cfg.clone()).unwrap();
    let mut proxies = Vec::new();
    let mut specs = Vec::new();
    for i in 0..n {
        let px = Proxy::start(listener.local_addrs()[i]);
        specs.push(PathSpec::new(&format!("p{i}"), px.addr, i == 0));
        proxies.push(px);
    }
    let c = thread::spawn(move || Link::connect(specs, cfg).unwrap());
    let server = Arc::new(listener.accept(Duration::from_secs(5)).unwrap());
    let client = Arc::new(c.join().unwrap());
    assert!(client.wait_paths(n, Duration::from_secs(5)));
    assert!(server.wait_paths(n, Duration::from_secs(5)));
    Pair { _dir: dir, _listener: listener, client, server, proxies }
}

fn run_of(rng: &mut Rng, window: u32, t: usize, vals: usize, fmt: RowFmt) -> Run {
    Run {
        window,
        spec: false,
        p0: window,
        tokens: (0..t as u32).collect(),
        fmt,
        vals_per_row: vals as u32,
        rows: (0..t * vals).map(|_| rng.f32()).collect(),
        pre_per_row: 0,
        pre: vec![],
    }
}

#[test]
fn atk_stalled_path_failover_time() {
    stall_case(4, 8 << 20);
}

#[test]
fn atk_stalled_path_failover_time_writer_blocked_in_write() {
    // 64 KiB socket buffers: 4 windows of 1.3 MB in flight are more than they hold, so the sender
    // is blocked inside write() on the stalled path, holding that connection's tx lock
    stall_case(4, 64 << 10);
}

fn stall_case(inflight: u32, sockbuf: usize) {
    // path 1 slower so path 0 carries the latency class; then path 0 STALLS (stops reading,
    // stays open). Large windows fill the kernel buffers so the writer blocks inside write().
    let p = pair(2, |c| c.sockbuf = sockbuf);
    p.proxies[1].set_delay(Duration::from_millis(3));
    wait_until("path 0 is latency path on both sides", Duration::from_secs(8), || {
        p.client.path_info()[1].rtt_p50.map_or(false, |d| d > Duration::from_millis(2))
            && p.server.path_info()[1].rtt_p50.map_or(false, |d| d > Duration::from_millis(2))
            && p.client.latency_path() == Some(0)
            && p.server.latency_path() == Some(0)
    });
    let runs = Arc::new(Mutex::new(Vec::new()));
    let w = echo_worker(p.server.clone(), runs.clone());
    let mut rng = Rng(21);
    let n = if sockbuf < (1 << 20) { 40u32 } else { 120u32 };
    let stall_at = 30u32;
    let mut sent_at = Vec::new();
    let mut max_gap = Duration::ZERO;
    let mut stalled_at: Option<Instant> = None;
    let mut last = Instant::now();
    let mut first_after_stall = None;
    // pipelined: keep up to 4 windows in flight
    let mut next = 0u32;
    let mut got = 0u32;
    let t_all = Instant::now();
    while got < n {
        while next < n && next - got < inflight {
            if next == stall_at {
                p.proxies[0].set_stall(true);
                stalled_at = Some(Instant::now());
            }
            let fmt = RowFmt::F32;
            let r = run_of(&mut rng, next, 16, 20480, fmt);
            sent_at.push(r.rows.clone());
            p.client.send(1, &Message::Run(r)).unwrap();
            next += 1;
        }
        let m = match p.client.recv_timeout(Duration::from_secs(40)) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("TIMEOUT at window {got} (sent {next}): {e}\nclient paths {:#?}\nserver paths {:#?}\nclient {:?}\nserver {:?}\nclient pending {} server pending {}",
                    p.client.path_info(), p.server.path_info(), p.client.stats(), p.server.stats(), p.client.pending_messages(), p.server.pending_messages());
                panic!("answer in time");
            }
        };
        let Message::RunOk(ok) = m.message else { panic!() };
        assert_eq!(ok.window, got, "order");
        assert!(ok.rows.iter().zip(&sent_at[got as usize]).all(|(a, b)| a.to_bits() == b.to_bits()));
        let now = Instant::now();
        let gap = now - last;
        last = now;
        if got >= stall_at {
            max_gap = max_gap.max(gap);
            if first_after_stall.is_none() && stalled_at.is_some() && gap > Duration::from_millis(150) {
                first_after_stall = Some(gap);
            }
        }
        got += 1;
    }
    eprintln!("sockbuf {sockbuf}: stalled path: max gap between answers after the stall {:?} (design: ~240 ms), total {:?}", max_gap, t_all.elapsed());
    eprintln!("client stats {:?}", p.client.stats());
    p.proxies[0].set_stall(false);
    assert_eq!(*runs.lock().unwrap(), (0..n).collect::<Vec<_>>(), "worker ran every window exactly once, in order");
    assert!(max_gap < Duration::from_secs(2), "failover took {max_gap:?}");
    p.client.close();
    w.join().unwrap();
}

fn chaos(seed: u64) {
    let p = pair(2, |_| {});
    let runs = Arc::new(Mutex::new(Vec::new()));
    let w = echo_worker(p.server.clone(), runs.clone());
    let stop = Arc::new(AtomicBool::new(false));
    let px0: &Proxy = &p.proxies[0];
    let px1: &Proxy = &p.proxies[1];
    let n = 1000u32;
    let mut rng = Rng(seed);
    let mut want: Vec<Vec<f32>> = Vec::new();
    thread::scope(|sc| {
        let stop2 = stop.clone();
        sc.spawn(move || {
            let mut r = Rng(seed ^ 0xABCDEF);
            while !stop2.load(SeqCst) {
                thread::sleep(Duration::from_millis(10 + r.next() % 60));
                match r.next() % 6 {
                    0 => px0.kill_all(),
                    1 => px0.cut_c2s_after((r.next() % 40_000) as i64),
                    2 => px0.cut_s2c_after((r.next() % 40_000) as i64),
                    3 => px0.flip_c2s_at((r.next() % 30_000) as i64),
                    4 => {
                        px0.set_down(true);
                        thread::sleep(Duration::from_millis(30 + r.next() % 150));
                        px0.set_down(false);
                    }
                    _ => {
                        if r.next() % 4 == 0 {
                            px1.kill_all(); // occasionally the other path too
                        }
                    }
                }
            }
        });
        let mut next = 0u32;
        let mut got = 0u32;
        while got < n {
            while next < n && next - got < 6 {
                let (t, fmt) = match rng.next() % 10 {
                    0 => (16, RowFmt::F32),
                    1..=4 => (2, RowFmt::F16),
                    _ => (1, RowFmt::F32),
                };
                let r = run_of(&mut rng, next, t, 4096, fmt);
                want.push(match r.fmt {
                    RowFmt::F32 => r.rows.clone(),
                    RowFmt::F16 => r.rows.iter().map(|v| f16_to_f32(f32_to_f16(*v))).collect(),
                });
                p.client.send(3, &Message::Run(r)).unwrap();
                next += 1;
            }
            let m = p.client.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|e| panic!("window {got} not answered: {e}"));
            let Message::RunOk(ok) = m.message else { panic!() };
            assert_eq!(ok.window, got, "answer order");
            assert!(ok.rows.iter().zip(&want[got as usize]).all(|(a, b)| a.to_bits() == b.to_bits()), "window {got} rows differ");
            got += 1;
        }
        stop.store(true, SeqCst);
    });
    px0.set_down(false);
    thread::sleep(Duration::from_millis(300));
    assert!(p.client.recv_timeout(Duration::from_millis(300)).is_err(), "an extra answer arrived");
    assert_eq!(*runs.lock().unwrap(), (0..n).collect::<Vec<_>>(), "seed {seed}: every window run exactly once, in order");
    let (cs, ss) = (p.client.stats(), p.server.stats());
    eprintln!("seed {seed}: client {cs:?}\n          server {ss:?}");
    p.client.close();
    w.join().unwrap();
}

#[test]
fn atk_thousand_windows_with_random_drops_seed_1() {
    chaos(1);
}
#[test]
fn atk_thousand_windows_with_random_drops_seed_2() {
    chaos(0x5EED);
}
#[test]
fn atk_thousand_windows_with_random_drops_seed_3() {
    chaos(987654321);
}

// ------------------------------------------------------------ hang hunt (the original suite hung once in 6 runs)

#[test]
fn atk_cable_pull_stream_repeat_with_watchdog() {
    use std::sync::atomic::AtomicUsize;
    let reps: usize = std::env::var("ATK_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    for rep in 0..reps {
        let p = pair(2, |_| {});
        p.proxies[1].set_delay(Duration::from_millis(2));
        let runs = Arc::new(Mutex::new(Vec::new()));
        let w = echo_worker(p.server.clone(), runs.clone());
        wait_until("RTT samples", Duration::from_secs(3), || p.client.path_info().iter().all(|x| x.rtt_samples >= 4));
        let n = 600u32;
        let progress = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        {
            let (pr, dn, cl, sv) = (progress.clone(), done.clone(), p.client.clone(), p.server.clone());
            thread::spawn(move || {
                let mut last = (usize::MAX, Instant::now());
                while !dn.load(SeqCst) {
                    thread::sleep(Duration::from_millis(500));
                    let cur = pr.load(SeqCst);
                    if cur != last.0 {
                        last = (cur, Instant::now());
                    } else if last.1.elapsed() > Duration::from_secs(20) {
                        eprintln!(
                            "WATCHDOG rep {rep}: no progress for 20 s at stage/count {cur}\nclient paths {:#?}\nserver paths {:#?}\nclient {:?}\nserver {:?}\nclient pending {} server pending {}",
                            cl.path_info(), sv.path_info(), cl.stats(), sv.stats(), cl.pending_messages(), sv.pending_messages()
                        );
                        std::process::exit(3);
                    }
                }
            });
        }
        let client = p.client.clone();
        let pr2 = progress.clone();
        let sender = thread::spawn(move || {
            let mut rng = Rng(21);
            for w in 0..n {
                let run = run_of(&mut rng, w, 1 + (w % 2) as usize, 20480, if w % 3 == 0 { RowFmt::F16 } else { RowFmt::F32 });
                client.send(2, &Message::Run(run)).unwrap();
                pr2.fetch_add(1, SeqCst);
                if w % 50 == 49 {
                    thread::sleep(Duration::from_millis(2));
                }
            }
        });
        thread::sleep(Duration::from_millis(60));
        p.proxies[0].set_down(true);
        let mut got = 0u32;
        thread::scope(|sc| {
            // the cable goes back after 600 ms by the clock, not "when the next answer arrives"
            sc.spawn(|| {
                thread::sleep(Duration::from_millis(600));
                p.proxies[0].set_down(false);
            });
        while got < n {
            let m = p.client.recv_timeout(Duration::from_secs(40)).expect("answer in time");
            let Message::RunOk(ok) = m.message else { panic!() };
            assert_eq!(ok.window, got);
            got += 1;
            progress.fetch_add(1, SeqCst);
        }
        });
        sender.join().unwrap();
        assert_eq!(*runs.lock().unwrap(), (0..n).collect::<Vec<_>>());
        progress.store(1_000_000 + rep, SeqCst);
        let t_close = Instant::now();
        p.client.close();
        w.join().unwrap();
        eprintln!("rep {rep} ok, close took {:?}", t_close.elapsed());
        done.store(true, SeqCst);
    }
}
