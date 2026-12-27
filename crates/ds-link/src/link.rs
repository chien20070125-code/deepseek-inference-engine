//! The multi-path link: sessions, paths, probes, classes, idempotent re-send,
//! fallback, back-pressure, shutdown.
//!
//! Model
//! * A **session** joins one `Link` on each PC. It has one TCP connection per path.
//! * Every message gets a sequence number in `(conversation, namespace)`; the
//!   ordered namespace carries latency + control messages (delivered in sequence
//!   order, gaps held back), the bulk namespace carries bulk messages (any order).
//! * A message stays in the sender's `pending` table until the receiver has
//!   **consumed** it (an ACK is sent when `recv` hands it to the application;
//!   that is also the back-pressure: the in-flight window only drains as fast as
//!   the peer's application reads). A path that dies re-sends every pending
//!   message of that path on another path with the same sequence number.
//! * The receiver ignores duplicates (it re-acks them and, for a request that
//!   has been answered with `reply`, re-sends the stored answer, so a re-sent
//!   request is answered once and nothing is recomputed).

use crate::hs::{self, Identity};
use crate::msg::{Class, Message, RunOkRef, RunRef};
use crate::util::{random_u64, set_socket_buffers, Key, Summary};
use crate::wire::*;
use crate::{LinkError, Result};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::BufReader;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

const NO_PATH: usize = usize::MAX;
/// Connections of a session, at most.
const MAX_PATHS: usize = 16;
/// Bytes of a window of two rows and its answer, in fp32: what the path for windows is chosen by.
const WINDOW_BYTES: f64 = 330e3;
/// Kinds of sessions ([`LinkConfig::kind`]).
const KINDS: usize = 2;
const HB_ID_BIT: u64 = 1 << 63;

#[derive(Clone)]
pub struct LinkConfig {
    pub key: Key,
    pub identity: Identity,
    /// What the session is for, 0 or 1. A listener keeps new sessions of the two kinds apart, for two who serve them at the same time
    /// ([`Listener::accept_as`]).
    pub kind: u8,
    /// heartbeat / path RTT sample interval; a path with nothing received for
    /// `heartbeat * missed_to_dead` is dead (3 missed heartbeats, 250 ms)
    pub heartbeat: Duration,
    pub missed_to_dead: u32,
    /// good probe replies needed before a (re)joined path carries traffic
    pub probes_to_up: u32,
    /// bytes of sent-but-not-consumed messages allowed (back-pressure)
    pub window_bytes: usize,
    pub max_msg: usize,
    /// most bytes of a message in a frame: bulk messages (latency frames interleave between them) ...
    pub chunk: usize,
    /// ... and others: the first bytes are on their way while the next ones are being copied. (All of a window in one frame: 3 rows take 70 us longer.)
    pub chunk_small: usize,
    pub max_frame: usize,
    pub send_timeout: Duration,
    pub connect_timeout: Duration,
    /// how long `Link::connect` keeps trying a required path
    pub connect_deadline: Duration,
    pub reconnect_interval: Duration,
    pub hello_timeout: Duration,
    pub io_timeout: Duration,
    pub close_timeout: Duration,
    pub sockbuf: usize,
    /// latency path switch needs the other path to be this much faster (0.2 = 20 %) ...
    pub hysteresis: f64,
    /// ... for this many heartbeat readings in a row
    pub hysteresis_readings: u32,
    /// bulk goes to another path than the latency path while a latency message was sent within this time ...
    pub busy_window: Duration,
    /// ... unless all others have less than this part of its goodput
    pub busy_share: f64,
    pub reply_cache_bytes: usize,
    /// So long after the last window or answer a thread that waits for the next one in [`Link::recv_timeout`] stays awake: one that sleeps takes 20 to 100 us
    /// to come back. (The threads that read the sockets sleep: awake beside others that are, they wait for their turn, and 1 window in 7 for more than 1 ms.)
    pub awake: Duration,
    /// Meanwhile it, or whoever calls [`Link::try_recv`] again and again, sends an empty frame there and back so often: after some ms of quiet the first
    /// message takes 0.1 to 0.3 ms longer on its way. Zero: never.
    pub warm: Duration,
}

impl LinkConfig {
    pub fn new(key: Key, identity: Identity) -> LinkConfig {
        LinkConfig {
            key,
            identity,
            kind: 0,
            heartbeat: Duration::from_millis(80),
            missed_to_dead: 3,
            probes_to_up: 3,
            window_bytes: 64 << 20,
            max_msg: 512 << 20,
            chunk: 256 << 10,
            chunk_small: 32 << 10,
            max_frame: 4 << 20,
            send_timeout: Duration::from_secs(30),
            connect_timeout: Duration::from_secs(2),
            connect_deadline: Duration::from_secs(5),
            reconnect_interval: Duration::from_millis(200),
            hello_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(10),
            close_timeout: Duration::from_secs(5),
            sockbuf: 8 << 20,
            hysteresis: 0.2,
            hysteresis_readings: 3,
            busy_window: Duration::from_millis(20),
            busy_share: 0.5,
            reply_cache_bytes: 64 << 20,
            awake: Duration::from_millis(20),
            warm: Duration::from_micros(200),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PathSpec {
    pub name: String,
    pub addr: SocketAddr,
    /// `Link::connect` fails if a required path cannot be brought up
    /// (2.5 GbE is the control path, the service refuses to start without it)
    pub required: bool,
}

impl PathSpec {
    pub fn new(name: &str, addr: SocketAddr, required: bool) -> PathSpec {
        PathSpec { name: name.to_string(), addr, required }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathStatus {
    Down,
    /// connected, collecting good probe replies
    Probing,
    Up,
}

#[derive(Clone, Debug)]
pub struct PathInfo {
    pub name: String,
    pub status: PathStatus,
    pub rtt_p50: Option<Duration>,
    pub rtt_p99: Option<Duration>,
    pub rtt_samples: usize,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub drops: u64,
    pub goodput_mb_s: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct LinkStats {
    pub msgs_sent: u64,
    pub msgs_received: u64,
    pub duplicates_ignored: u64,
    pub resent: u64,
    pub path_drops: u64,
    pub corrupt_frames: u64,
    pub reply_replays: u64,
    pub held_out_of_order: u64,
}

#[derive(Debug, Clone)]
pub struct Incoming {
    pub conv: u32,
    pub seq: u64,
    /// index of the path it arrived on
    pub path: usize,
    /// when all of it was here
    pub at: Instant,
    pub message: Message,
}

#[derive(Default)]
struct Counters {
    msgs_sent: AtomicU64,
    msgs_received: AtomicU64,
    duplicates: AtomicU64,
    resent: AtomicU64,
    path_drops: AtomicU64,
    corrupt: AtomicU64,
    reply_replays: AtomicU64,
    held: AtomicU64,
}

// ---------------------------------------------------------------- connection

struct TxState {
    stream: TcpStream,
    tag: Tagger,
    scratch: Vec<u8>,
}

struct Conn {
    idx: usize,
    gen: u64,
    sock: TcpStream,
    tx: Mutex<TxState>,
    last_rx_us: AtomicU64,
    tx_bytes: AtomicU64,
    rx_bytes: AtomicU64,
    dead: AtomicBool,
    /// Bytes of bulk messages that were given to this connection and are not written yet.
    waiting: AtomicU64,
    /// review fix R2: small control frames (PING, PONG) that could not take the tx lock; the lock
    /// holder sends them between two of its frames, so neither the heartbeat thread nor a reader
    /// thread ever waits behind a writer that is blocked inside write()
    deferred: Mutex<Vec<(Header, Vec<u8>)>>,
    has_deferred: AtomicBool,
    /// Acknowledgements written here of which nobody knows whether they were read, with the first ping that was sent after them: its answer tells.
    /// If the connection ends before, they go over another one.
    acked: Mutex<Vec<(u64, Vec<AckItem>)>>,
}

/// Reads with a short socket timeout so that a reader thread notices `dead` even when the
/// operating system does not wake a blocked `recv` after `shutdown` (observed on Windows with
/// a peer that stays silent). Partial reads are never lost: timeouts are retried in here.
struct RetryRead<'a> {
    inner: BufReader<TcpStream>,
    dead: &'a AtomicBool,
}

impl std::io::Read for RetryRead<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.dead.load(SeqCst) {
                return Err(std::io::ErrorKind::ConnectionAborted.into());
            }
            match self.inner.read(buf) {
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
                r => return r,
            }
        }
    }
}

impl Conn {
    fn write(&self, hdr: &Header, payload: &[u8]) -> std::io::Result<()> {
        let mut g = lock(&self.tx);
        self.write_locked(&mut g, hdr, payload)
    }

    /// Frame, then whatever small frames were deferred meanwhile, under the same lock.
    fn write_locked(&self, g: &mut TxState, hdr: &Header, payload: &[u8]) -> std::io::Result<()> {
        let TxState { stream, tag, scratch } = g;
        write_frame(stream, tag, scratch, hdr, payload)?;
        self.tx_bytes.fetch_add((HDR + payload.len() + TAG) as u64, Relaxed);
        if self.has_deferred.swap(false, SeqCst) {
            let list = std::mem::take(&mut *lock(&self.deferred));
            for (h, b) in list {
                write_frame(stream, tag, scratch, &h, &b)?;
                self.tx_bytes.fetch_add((HDR + b.len() + TAG) as u64, Relaxed);
            }
        }
        Ok(())
    }

    /// Review fix R2: write without ever blocking on the tx lock. If another thread holds it, the
    /// frame is deferred (that thread sends it after its current frame; a path that is truly
    /// stalled is caught by the watchdog, which does not depend on this frame being sent).
    /// A plain "skip the ping" would starve the peer of liveness traffic on a saturated path.
    fn write_or_defer(&self, hdr: &Header, payload: &[u8]) -> std::io::Result<()> {
        match self.tx.try_lock() {
            Ok(mut g) => self.write_locked(&mut g, hdr, payload),
            Err(std::sync::TryLockError::Poisoned(e)) => self.write_locked(&mut e.into_inner(), hdr, payload),
            Err(std::sync::TryLockError::WouldBlock) => {
                lock(&self.deferred).push((*hdr, payload.to_vec()));
                self.has_deferred.store(true, SeqCst);
                // the holder may have finished between our try_lock and the push
                if let Ok(mut g) = self.tx.try_lock() {
                    if self.has_deferred.swap(false, SeqCst) {
                        let list = std::mem::take(&mut *lock(&self.deferred));
                        let TxState { stream, tag, scratch } = &mut *g;
                        for (h, b) in list {
                            write_frame(stream, tag, scratch, &h, &b)?;
                            self.tx_bytes.fetch_add((HDR + b.len() + TAG) as u64, Relaxed);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    /// Unless something else is being sent, which does as well.
    fn keep_warm(&self, flags: u16) -> std::io::Result<()> {
        match self.tx.try_lock() {
            Ok(mut g) => self.write_locked(&mut g, &Header { ty: T_WARM, flags, conv: 0, seq: 0, len: 0, aux: 0 }, &[]),
            Err(_) => Ok(()),
        }
    }

    fn kill(&self) {
        self.dead.store(true, SeqCst);
        let _ = self.sock.shutdown(Shutdown::Both);
    }
}

struct PathState {
    name: String,
    addr: Option<SocketAddr>,
    conn: Option<Arc<Conn>>,
    status: PathStatus,
    good_probes: u32,
    rtts: VecDeque<u32>, // microseconds, last 32 heartbeat round trips
    goodput_mb_s: Option<f64>,
    drops: u64,
    next_retry: Instant,
    connecting: bool,
    tx_total: u64,
    rx_total: u64,
}

impl PathState {
    fn new(name: String, addr: Option<SocketAddr>) -> PathState {
        PathState {
            name,
            addr,
            conn: None,
            status: PathStatus::Down,
            good_probes: 0,
            rtts: VecDeque::new(),
            goodput_mb_s: None,
            drops: 0,
            next_retry: Instant::now(),
            connecting: false,
            tx_total: 0,
            rx_total: 0,
        }
    }
}

fn percentile(v: &VecDeque<u32>, p: f64) -> Option<u32> {
    if v.is_empty() {
        return None;
    }
    let mut s: Vec<u32> = v.iter().copied().collect();
    s.sort_unstable();
    Some(s[(((s.len() - 1) as f64) * p).round() as usize])
}

// ------------------------------------------------------------------- sending

type PKey = (u32, bool, u64); // conversation, bulk namespace, seq

struct Pending {
    ty: u16,
    flags: u16,
    conv: u32,
    seq: u64,
    body: Arc<Vec<u8>>,
    class: Class,
    last_path: usize,
}

#[derive(Default)]
struct SendState {
    next_seq: HashMap<(u32, bool), u64>,
    pending: BTreeMap<PKey, Pending>,
    inflight: usize,
}

#[derive(Clone)]
struct Cached {
    ty: u16,
    flags: u16,
    conv: u32,
    seq: u64,
    body: Arc<Vec<u8>>,
}

#[derive(Default)]
struct ReplyCache {
    map: HashMap<(u32, u64), Cached>,
    order: VecDeque<(u32, u64)>,
    bytes: usize,
}

// ----------------------------------------------------------------- receiving

#[derive(Default)]
struct RecvState {
    expect: HashMap<u32, u64>,
    held: BTreeMap<(u32, u64), Incoming>,
    bulk_seen: HashSet<(u32, u64)>,
    bulk_order: VecDeque<(u32, u64)>,
    ordered: VecDeque<Incoming>,
    bulk: VecDeque<Incoming>,
}

#[derive(Clone, Copy)]
struct AckItem {
    conv: u32,
    bulk: bool,
    seq: u64,
}

// --------------------------------------------------------------------- inner

struct Inner {
    cfg: LinkConfig,
    server: bool,
    session: u64,
    epoch: Instant,
    paths: Mutex<Vec<PathState>>,
    lat_path: AtomicUsize,
    lat_cnt: AtomicU64,
    /// The server has not measured its paths: once it has been asked for a window, it answers on the path on which the last one came.
    led: AtomicBool,
    last_lat_us: AtomicU64,
    gen: AtomicU64,
    send: Mutex<SendState>,
    send_cv: Condvar,
    recv: Mutex<RecvState>,
    recv_cv: Condvar,
    replies: Mutex<ReplyCache>,
    closed: AtomicBool,
    peer_bye: AtomicBool,
    tick: Mutex<bool>,
    tick_cv: Condvar,
    /// review fix R3: re-sends run on their own thread (see `resend_loop`)
    resend_q: Mutex<VecDeque<PKey>>,
    resend_queued: Mutex<HashSet<PKey>>,
    /// review fix R1b: keys being written right now; a second thread asked to write the same key
    /// returns at once (two writers interleave the chunks of one message on one connection)
    transmitting: Mutex<HashSet<PKey>>,
    resend_cv: Condvar,
    replay_q: Mutex<VecDeque<Cached>>,
    acks: Mutex<Sender<AckItem>>,
    /// Acknowledgements that are not written yet.
    acks_open: AtomicUsize,
    /// Windows that the worker has not answered.
    open: AtomicUsize,
    /// Until when (`now_us`) the next message of a window is waited for without sleeping, see [`LinkConfig::awake`].
    awake_until: AtomicU64,
    /// Messages that were put into `recv`, and ends of the link.
    arrived: AtomicU64,
    /// When the last frame was sent that keeps the way warm.
    warmed: AtomicU64,
    probes: Mutex<HashMap<u64, Sender<Duration>>>,
    probe_id: AtomicU64,
    hb_id: AtomicU64,
    ctr: Counters,
    threads: Mutex<Vec<JoinHandle<()>>>,
    _listener: Option<Arc<ListenerShared>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Inner {
    fn now_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    fn spawn(self: &Arc<Self>, name: &str, f: impl FnOnce() + Send + 'static) {
        let h = thread::Builder::new().name(name.to_string()).spawn(f).expect("spawn thread");
        let mut all = lock(&self.threads);
        all.retain(|h| !h.is_finished());
        all.push(h);
    }

    fn ack(&self, a: AckItem) {
        self.acks_open.fetch_add(1, SeqCst);
        let _ = lock(&self.acks).send(a);
    }

    /// A connection has ended: the acknowledgements that the other side may not have read. (One that comes twice does no harm.)
    fn ack_again(&self, c: &Conn) {
        let all = std::mem::take(&mut *lock(&c.acked));
        all.into_iter().flat_map(|a| a.1).for_each(|a| self.ack(a));
    }

    /// The other side has said goodbye, on every connection there was.
    fn left(&self) -> bool {
        self.peer_bye.load(SeqCst) && lock(&self.paths).iter().all(|p| p.conn.is_none())
    }

    /// A window or an answer comes or goes.
    fn window(&self, asked: bool) {
        let now = self.now_us();
        let old = self.awake_until.swap(now + self.cfg.awake.as_micros() as u64, Relaxed);
        // (a window may have ended without an answer: the count begins anew after a pause)
        let _ = self.open.try_update(Relaxed, Relaxed, |n| Some(if now > old { asked as usize } else if asked { n + 1 } else { n.saturating_sub(1) }));
    }

    /// Is it the other side that has something to do, and was there a window not long ago?
    fn expects(&self) -> bool {
        (self.open.load(Relaxed) > 0) != self.server && self.now_us() < self.awake_until.load(Relaxed)
    }

    /// Keep the way warm: from a thread that waits without sleeping.
    fn tend(&self) {
        if !self.cfg.warm.is_zero() && self.expects() {
            let (now, last) = (self.now_us(), self.warmed.load(Relaxed));
            if now >= last + self.cfg.warm.as_micros() as u64 && self.warmed.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
                let conn = lock(&self.paths).get(self.lat_path.load(Relaxed)).and_then(|p| p.conn.clone());
                if let Some(c) = conn {
                    let _ = c.keep_warm(0); // (its reader will see an error)
                }
            }
        }
    }

    fn wake_receivers(&self) {
        self.arrived.fetch_add(1, SeqCst);
        self.recv_cv.notify_all();
    }

    // ---- attaching connections

    fn attach_conn(self: &Arc<Self>, idx: usize, stream: TcpStream, est: hs::Established) {
        let _ = stream.set_nodelay(true);
        set_socket_buffers(&stream, self.cfg.sockbuf);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
        let _ = stream.set_write_timeout(Some(self.cfg.io_timeout));
        let (Ok(sock), Ok(wr), Ok(rd)) = (stream.try_clone(), stream.try_clone(), stream.try_clone()) else {
            return;
        };
        let gen = self.gen.fetch_add(1, Relaxed) + 1;
        let conn = Arc::new(Conn {
            idx,
            gen,
            sock,
            tx: Mutex::new(TxState { stream: wr, tag: est.tx, scratch: Vec::new() }),
            last_rx_us: AtomicU64::new(self.now_us()),
            tx_bytes: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
            dead: AtomicBool::new(false),
            waiting: AtomicU64::new(0),
            deferred: Mutex::new(Vec::new()),
            has_deferred: AtomicBool::new(false),
            acked: Mutex::new(Vec::new()),
        });
        let old = {
            let mut ps = lock(&self.paths);
            // (close_now takes the connections under this lock after it has set `closed`)
            if self.closed.load(SeqCst) {
                drop(ps);
                return say_gone(stream, conn.tx.lock().unwrap_or_else(|e| e.into_inner()).tag.clone());
            }
            while ps.len() <= idx {
                let name = format!("path{}", ps.len());
                ps.push(PathState::new(name, None));
            }
            let p = &mut ps[idx];
            let old = p.conn.replace(conn.clone());
            if let Some(o) = &old {
                p.tx_total += o.tx_bytes.load(Relaxed);
                p.rx_total += o.rx_bytes.load(Relaxed);
            }
            p.status = PathStatus::Probing;
            p.good_probes = 0;
            p.rtts.clear();
            p.connecting = false;
            old
        };
        if let Some(o) = old {
            // the peer reconnected before we noticed the old connection die: what it
            // carried must go again
            o.kill();
            self.ack_again(&o);
            let keys: Vec<PKey> = {
                let mut s = lock(&self.send);
                s.pending
                    .iter_mut()
                    .filter(|(_, p)| p.last_path == idx)
                    .map(|(k, p)| {
                        p.last_path = NO_PATH;
                        *k
                    })
                    .collect()
            };
            self.resend_keys(keys);
        }
        let me = self.clone();
        let c2 = conn.clone();
        let rx = est.rx;
        self.spawn(&format!("dslink-rd{idx}"), move || me.reader_loop(c2, rd, rx));
        for _ in 0..self.cfg.probes_to_up {
            self.send_ping(&conn);
        }
    }

    fn send_ping(self: &Arc<Self>, conn: &Arc<Conn>) {
        let id = HB_ID_BIT | self.hb_id.fetch_add(1, SeqCst);
        let mut body = [0u8; 16];
        body[..8].copy_from_slice(&id.to_le_bytes());
        body[8..16].copy_from_slice(&self.now_us().to_le_bytes());
        let h = Header { ty: T_PING, flags: F_LAST, conv: 0, seq: id, len: 16, aux: 0 };
        if conn.write_or_defer(&h, &body).is_err() {
            self.path_down(conn.idx, conn.gen, None);
        }
    }

    // ---- reading

    fn reader_loop(self: Arc<Self>, conn: Arc<Conn>, rd: TcpStream, mut tag: Tagger) {
        let dead = &conn.dead;
        let mut rd = RetryRead { inner: BufReader::with_capacity(64 << 10, rd), dead };
        // messages of which some frames are here, with their whole length
        let mut reasm: HashMap<(u16, u32, u64), (usize, Vec<u8>)> = HashMap::new();
        let mut payload: Vec<u8> = Vec::new();
        let mut bye = false;
        loop {
            // A frame that goes on with a message is read into its place there. Not trusted before the tag has been checked: a wrong one
            // ends the connection, and with it all of `reasm`.
            payload.clear();
            let read = read_header(&mut rd, self.cfg.max_frame).and_then(|hdr| {
                let (len, after) = (hdr.len as usize, hdr.aux as usize);
                let own = reasm.get_mut(&(hdr.ty, hdr.conv, hdr.seq)).filter(|(all, b)| b.len() + len + after == *all);
                if hdr.flags & F_FIRST != 0 && own.is_none() {
                    payload = Vec::with_capacity((len + after).min(self.cfg.max_frame));
                }
                let placed = own.is_some();
                read_rest(&mut rd, &mut tag, &hdr, own.map_or(&mut payload, |o| &mut o.1)).map(|()| (hdr, placed))
            });
            let (hdr, placed) = match read {
                Ok(f) => f,
                Err(e) => {
                    if matches!(e, WireError::BadTag | WireError::TooLong(_)) {
                        self.ctr.corrupt.fetch_add(1, Relaxed);
                    }
                    break;
                }
            };
            conn.last_rx_us.store(self.now_us(), Relaxed);
            conn.rx_bytes.fetch_add((HDR + hdr.len as usize + TAG) as u64, Relaxed);
            match hdr.ty {
                T_PING => {
                    let h = Header { ty: T_PONG, ..hdr };
                    if conn.write_or_defer(&h, &payload).is_err() {
                        break;
                    }
                }
                T_WARM => {
                    if hdr.flags & F_LAST == 0 && conn.keep_warm(F_LAST).is_err() {
                        break;
                    }
                }
                T_PONG => self.on_pong(&conn, &payload),
                T_ACK => self.on_ack(&payload),
                T_BYE => {
                    self.peer_bye.store(true, SeqCst);
                    bye = true;
                    self.wake_receivers();
                    break;
                }
                T_RUN | T_RUN_OK | T_DISCARD | T_COMMIT | T_ABORT | T_ABORT_OK | T_CONTROL | T_BULK => {
                    if self.server && hdr.ty == T_RUN && (self.lat_path.load(Relaxed) != conn.idx || !self.led.load(Relaxed)) {
                        self.led.store(true, SeqCst);
                        self.lat_path.store(conn.idx, SeqCst);
                    }
                    let key = (hdr.ty, hdr.conv, hdr.seq);
                    let (len, after) = (hdr.len as usize, hdr.aux as usize);
                    if (hdr.flags & F_LAST != 0) != (after == 0) {
                        break;
                    }
                    // Review fix R1: a frame counts only where the message goes on. Two writers sending the same message at once on
                    // one connection (a re-send racing the original) interleave their frames (0,0,1,1,2,2); appending blindly produced
                    // a body of the wrong length and content that was delivered as a good BULK message.
                    let complete: Option<Vec<u8>> = if placed {
                        if after == 0 { reasm.remove(&key).map(|(_, b)| b) } else { None }
                    } else {
                        match reasm.get(&key) {
                            // a frame this connection already has (the other copy of a message written twice)
                            Some((all, b)) if len + after <= *all && all - after <= b.len() => None,
                            // beyond the next one, or of a message with another length: cannot happen on an ordered stream
                            Some(_) => break,
                            None if hdr.flags & F_FIRST == 0 => None, // the other copy of a message that has just been completed
                            None if after == 0 => Some(std::mem::take(&mut payload)),
                            None if len + after > self.cfg.max_msg => break,
                            None => {
                                let mut b = std::mem::take(&mut payload);
                                b.reserve_exact(after);
                                reasm.insert(key, (len + after, b));
                                None
                            }
                        }
                    };
                    if let Some(body) = complete {
                        if !self.deliver(hdr.ty, hdr.flags, hdr.conv, hdr.seq, body, conn.idx) {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
        if bye {
            // the peer said goodbye: not a failure, nothing to re-send
            conn.dead.store(true, SeqCst);
            let mut ps = lock(&self.paths);
            if ps[conn.idx].conn.as_ref().map(|c| c.gen) == Some(conn.gen) {
                ps[conn.idx].conn = None;
                ps[conn.idx].status = PathStatus::Down;
            }
        } else {
            trace("reader-end", conn.idx, &self.epoch);
            self.path_down(conn.idx, conn.gen, None);
        }
    }

    fn on_pong(self: &Arc<Self>, conn: &Arc<Conn>, body: &[u8]) {
        if body.len() < 16 {
            return;
        }
        let id = u64::from_le_bytes(body[..8].try_into().unwrap());
        let t0 = u64::from_le_bytes(body[8..16].try_into().unwrap());
        let rtt = self.now_us().saturating_sub(t0);
        if id & HB_ID_BIT == 0 {
            if let Some(tx) = lock(&self.probes).remove(&id) {
                let _ = tx.send(Duration::from_micros(rtt));
            }
            return;
        }
        lock(&conn.acked).retain(|a| a.0 > id);
        let mut up_now = false;
        {
            let mut ps = lock(&self.paths);
            let p = &mut ps[conn.idx];
            if p.conn.as_ref().map(|c| c.gen) != Some(conn.gen) {
                return;
            }
            p.rtts.push_back(rtt.min(u32::MAX as u64) as u32);
            if p.rtts.len() > 32 {
                p.rtts.pop_front();
            }
            if p.status == PathStatus::Probing {
                p.good_probes += 1;
                if p.good_probes >= self.cfg.probes_to_up {
                    p.status = PathStatus::Up;
                    up_now = true;
                }
            }
        }
        if up_now {
            self.recompute_lat_path();
            self.flush_pending();
        }
    }

    fn on_ack(self: &Arc<Self>, body: &[u8]) {
        let mut freed = false;
        // an answer that has been read is not asked for again; its memory is for the next one
        {
            let mut rc = lock(&self.replies);
            if !rc.order.is_empty() {
                let has = |c: &Cached| body.chunks_exact(16).any(|e| e[4] == 0 && e[..4] == c.conv.to_le_bytes() && e[8..16] == c.seq.to_le_bytes());
                let ReplyCache { map, order, bytes } = &mut *rc;
                order.retain(|k| match map.get(k) {
                    Some(c) if has(c) => {
                        *bytes -= c.body.len();
                        map.remove(k);
                        false
                    }
                    c => c.is_some(),
                });
            }
        }
        {
            let mut s = lock(&self.send);
            for e in body.chunks_exact(16) {
                let conv = u32::from_le_bytes(e[0..4].try_into().unwrap());
                let bulk = e[4] != 0;
                let seq = u64::from_le_bytes(e[8..16].try_into().unwrap());
                if let Some(p) = s.pending.remove(&(conv, bulk, seq)) {
                    s.inflight = s.inflight.saturating_sub(p.body.len().max(1));
                    freed = true;
                }
            }
        }
        if freed {
            self.send_cv.notify_all();
        }
    }

    /// A complete message arrived. Returns false on a protocol violation.
    fn deliver(self: &Arc<Self>, ty: u16, flags: u16, conv: u32, seq: u64, body: Vec<u8>, path: usize) -> bool {
        let bulk = flags & F_BULK != 0;
        if bulk != (ty == T_BULK) || seq == 0 {
            return false;
        }
        let at = Instant::now();
        let message = match Message::decode(ty, flags, body) {
            Ok(m) => m,
            Err(_) => return false,
        };
        let inc = Incoming { conv, seq, path, at, message };
        let mut dup_ack = false;
        let mut replay: Option<Cached> = None;
        {
            let mut r = lock(&self.recv);
            if bulk {
                if !r.bulk_seen.insert((conv, seq)) {
                    dup_ack = true;
                } else {
                    r.bulk_order.push_back((conv, seq));
                    if r.bulk_order.len() > 1 << 16 {
                        if let Some(old) = r.bulk_order.pop_front() {
                            r.bulk_seen.remove(&old);
                        }
                    }
                    r.bulk.push_back(inc);
                }
            } else {
                let exp = *r.expect.entry(conv).or_insert(1);
                if seq < exp {
                    dup_ack = true;
                    replay = lock(&self.replies).map.get(&(conv, seq)).cloned();
                } else if seq > exp {
                    if r.held.contains_key(&(conv, seq)) {
                        self.ctr.duplicates.fetch_add(1, Relaxed);
                    } else {
                        if r.held.len() >= 4096 {
                            return false;
                        }
                        self.ctr.held.fetch_add(1, Relaxed);
                        r.held.insert((conv, seq), inc);
                    }
                } else {
                    if matches!(ty, T_RUN | T_RUN_OK) && self.server == (ty == T_RUN) {
                        self.window(ty == T_RUN);
                    }
                    r.ordered.push_back(inc);
                    let mut next = seq + 1;
                    while let Some(h) = r.held.remove(&(conv, next)) {
                        r.ordered.push_back(h);
                        next += 1;
                    }
                    r.expect.insert(conv, next);
                }
            }
        }
        if dup_ack {
            self.ctr.duplicates.fetch_add(1, Relaxed);
            self.ack(AckItem { conv, bulk, seq });
            if let Some(c) = replay {
                // a re-sent request that was already answered: send the stored answer again
                self.ctr.reply_replays.fetch_add(1, Relaxed);
                self.write_cached(&c);
            }
        } else {
            self.ctr.msgs_received.fetch_add(1, Relaxed);
        }
        self.wake_receivers();
        true
    }

    /// Review fix R3: the stored answer of a re-sent request goes out on the re-send thread; the
    /// reader thread must not block in a (possibly megabyte-sized) write.
    fn write_cached(self: &Arc<Self>, c: &Cached) {
        lock(&self.replay_q).push_back(c.clone());
        self.resend_cv.notify_all();
    }

    // ---- path selection

    /// Microseconds that a window and its answer would take on each path: a round trip of a small message says nothing about them (69 us on Thunderbolt,
    /// 87 on 2.5 Gbit/s, where a window takes four times as long). Paths of which one has not been measured are ranked by the round trip alone.
    fn window_times(ps: &[PathState]) -> Vec<Option<f64>> {
        let up: Vec<bool> = ps.iter().map(|p| p.status == PathStatus::Up && p.conn.is_some()).collect();
        let measured = ps.iter().zip(&up).all(|(p, up)| !up || p.goodput_mb_s.is_some());
        let time = |p: &PathState| percentile(&p.rtts, 0.5).map(|r| r as f64 + p.goodput_mb_s.filter(|_| measured).map_or(0.0, |g| WINDOW_BYTES / g.max(1e-3)));
        ps.iter().zip(up).map(|(p, up)| up.then(|| time(p).unwrap_or(f64::MAX))).collect()
    }

    fn best_up(ps: &[PathState]) -> Option<usize> {
        Self::window_times(ps).into_iter().enumerate().filter_map(|(i, t)| Some((i, t?))).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    }

    /// keep the latency path if it is still up, else take the best up path
    fn recompute_lat_path(&self) {
        let ps = lock(&self.paths);
        let cur = self.lat_path.load(SeqCst);
        let cur_ok = cur != NO_PATH && ps[cur].status == PathStatus::Up && ps[cur].conn.is_some();
        if !cur_ok {
            self.lat_path.store(Self::best_up(&ps).unwrap_or(NO_PATH), SeqCst);
            self.lat_cnt.store(0, SeqCst);
        }
    }

    /// hysteresis: switch only when another path is `hysteresis` faster for N readings in a row
    fn lat_hysteresis(&self) {
        let ps = lock(&self.paths);
        let cur = self.lat_path.load(SeqCst);
        if cur == NO_PATH || ps[cur].status != PathStatus::Up {
            drop(ps);
            self.recompute_lat_path();
            return;
        }
        let times: Vec<Option<f64>> = Self::window_times(&ps).into_iter().zip(ps.iter()).map(|(t, p)| t.filter(|_| p.rtts.len() >= 3)).collect();
        let Some(now) = times[cur] else { return };
        let faster = |(i, t): (usize, Option<f64>)| t.filter(|&t| i != cur && t < now * (1.0 - self.cfg.hysteresis)).map(|t| (i, t));
        let best = times.into_iter().enumerate().filter_map(faster).min_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((i, _)) => {
                let n = self.lat_cnt.fetch_add(1, SeqCst) + 1;
                if n >= self.cfg.hysteresis_readings as u64 {
                    self.lat_path.store(i, SeqCst);
                    self.lat_cnt.store(0, SeqCst);
                }
            }
            None => self.lat_cnt.store(0, SeqCst),
        }
    }

    /// `size`: bytes of a bulk message; they are counted as waiting on the connection it gets.
    fn pick(&self, class: Class, size: usize) -> Option<Arc<Conn>> {
        let ps = lock(&self.paths);
        let up = |i: usize| ps[i].status == PathStatus::Up && ps[i].conn.is_some();
        let lat = self.lat_path.load(SeqCst);
        let lat_ok = lat != NO_PATH && lat < ps.len() && up(lat);
        let idx = match class {
            Class::Latency | Class::Control => {
                self.last_lat_us.store(self.now_us(), Relaxed);
                if lat_ok {
                    lat
                } else {
                    Self::best_up(&ps)?
                }
            }
            Class::Bulk => {
                let ups: Vec<usize> = (0..ps.len()).filter(|i| up(*i)).collect();
                if ups.is_empty() {
                    return None;
                }
                let busy = self.now_us().saturating_sub(self.last_lat_us.load(Relaxed)) < self.cfg.busy_window.as_micros() as u64;
                // Round trips say little about how much a path carries. They rank paths of which none has been measured; one that came up later than the
                // others, and has not been measured yet (Link::measure), gets nothing.
                let measured = ups.iter().any(|&i| ps[i].goodput_mb_s.is_some());
                let score = |i: usize| -> f64 {
                    match ps[i].goodput_mb_s {
                        Some(g) => g,
                        None if measured => 0.0,
                        None => 1e6 / percentile(&ps[i].rtts, 0.5).unwrap_or(1000).max(1) as f64,
                    }
                };
                // of the paths that are not much slower than the best one, the one that would be done with it first
                let top = ups.iter().map(|&i| score(i)).fold(0.0, f64::max);
                let first = |v: &mut dyn Iterator<Item = usize>| {
                    let time = |i: usize| (ps[i].conn.as_ref().map_or(0, |c| c.waiting.load(Relaxed)) as f64 + size as f64) / score(i);
                    v.filter(|&i| score(i) >= self.cfg.busy_share * top).min_by(|&a, &b| time(a).total_cmp(&time(b)))
                };
                let other = if busy && lat_ok { first(&mut ups.iter().copied().filter(|&i| i != lat)) } else { None };
                let i = other.or_else(|| first(&mut ups.iter().copied()))?;
                if let Some(c) = &ps[i].conn {
                    c.waiting.fetch_add(size as u64, Relaxed);
                }
                i
            }
        };
        ps[idx].conn.clone()
    }

    // ---- writing / re-sending

    fn write_msg(&self, conn: &Conn, ty: u16, flags: u16, conv: u32, seq: u64, body: &[u8]) -> std::io::Result<()> {
        let chunk = if ty == T_BULK { self.cfg.chunk } else { self.cfg.chunk_small }.max(1024);
        let mut at = 0;
        loop {
            let part = &body[at..(at + chunk).min(body.len())];
            let after = body.len() - at - part.len();
            let ends = if at == 0 { F_FIRST } else { 0 } | if after == 0 { F_LAST } else { 0 };
            conn.write(&Header { ty, flags: flags | ends, conv, seq, len: part.len() as u32, aux: after as u32 }, part)?;
            at += part.len();
            if after == 0 {
                return Ok(());
            }
        }
    }

    /// Send (or re-send) a pending message on the best path; on a write error the path is
    /// declared down and the next path is tried. Leaves `last_path = NO_PATH` if no path is up.
    /// Returns false if another thread is writing this very message right now.
    fn transmit(self: &Arc<Self>, key: PKey) -> bool {
        if !lock(&self.transmitting).insert(key) {
            return false;
        }
        struct Claim<'a>(&'a Mutex<HashSet<PKey>>, PKey);
        impl Drop for Claim<'_> {
            fn drop(&mut self) {
                lock(self.0).remove(&self.1);
            }
        }
        let _claim = Claim(&self.transmitting, key);
        loop {
            let (ty, flags, conv, seq, body, class) = {
                let s = lock(&self.send);
                match s.pending.get(&key) {
                    Some(p) => (p.ty, p.flags, p.conv, p.seq, p.body.clone(), p.class),
                    None => return true,
                }
            };
            let Some(conn) = self.pick(class, body.len()) else {
                if let Some(p) = lock(&self.send).pending.get_mut(&key) {
                    p.last_path = NO_PATH;
                }
                return true;
            };
            if let Some(p) = lock(&self.send).pending.get_mut(&key) {
                p.last_path = conn.idx;
            }
            let written = self.write_msg(&conn, ty, flags, conv, seq, &body);
            if class == Class::Bulk {
                conn.waiting.fetch_sub(body.len() as u64, Relaxed);
            }
            match written {
                Ok(()) => return true,
                Err(_) => {
                    self.ctr.resent.fetch_add(1, Relaxed);
                    trace("transmit-write-err", conn.idx, &self.epoch);
                    self.path_down(conn.idx, conn.gen, Some(key))
                }
            }
        }
    }

    /// Review fix R3: queue the keys for the re-send thread. Before, `path_down` re-sent inline on
    /// whichever thread noticed the failure: the heartbeat thread. On a slow surviving path with a
    /// backlog that thread was busy for seconds, sent no pings and ran no watchdog, the peer then
    /// declared the survivor dead too, and every pending message was re-sent again: a collapse
    /// (37 path drops and 14,000 re-sends for 600 windows in the cable-pull test, one run in six
    /// hung for good). A key already queued is not queued twice.
    fn resend_keys(self: &Arc<Self>, keys: Vec<PKey>) {
        {
            let mut queued = lock(&self.resend_queued);
            let mut q = lock(&self.resend_q);
            for k in keys {
                if queued.insert(k) {
                    q.push_back(k);
                }
            }
        }
        self.resend_cv.notify_all();
    }

    fn resend_loop(self: Arc<Self>) {
        loop {
            enum Job {
                Resend(PKey),
                Replay(Cached),
            }
            let job = {
                let mut q = lock(&self.resend_q);
                loop {
                    if let Some(k) = q.pop_front() {
                        break Job::Resend(k);
                    }
                    if let Some(c) = lock(&self.replay_q).pop_front() {
                        break Job::Replay(c);
                    }
                    if self.closed.load(SeqCst) {
                        return;
                    }
                    q = self.resend_cv.wait_timeout(q, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner()).0;
                }
            };
            if self.closed.load(SeqCst) {
                continue;
            }
            match job {
                Job::Resend(key) => {
                    lock(&self.resend_queued).remove(&key);
                    // only if it is still unacknowledged and nothing carries it right now
                    let needs = lock(&self.send).pending.get(&key).map_or(false, |p| p.last_path == NO_PATH);
                    if needs {
                        self.ctr.resent.fetch_add(1, Relaxed);
                        if !self.transmit(key) {
                            // another thread is writing it this instant; if that write ends on a dead
                            // path nobody else would send it again, so look again shortly
                            thread::sleep(Duration::from_millis(2));
                            self.resend_keys(vec![key]);
                        }
                    }
                }
                Job::Replay(c) => {
                    if let Some(conn) = self.pick(Class::Latency, 0) {
                        if self.write_msg(&conn, c.ty, c.flags, c.conv, c.seq, &c.body).is_err() {
                            self.path_down(conn.idx, conn.gen, None);
                        }
                    }
                }
            }
        }
    }

    fn flush_pending(self: &Arc<Self>) {
        let keys: Vec<PKey> = {
            let s = lock(&self.send);
            s.pending.iter().filter(|(_, p)| p.last_path == NO_PATH).map(|(k, _)| *k).collect()
        };
        self.resend_keys(keys);
    }

    /// Mark a path dead (if `gen` is still its current connection) and re-send what it carried.
    fn path_down(self: &Arc<Self>, idx: usize, gen: u64, skip: Option<PKey>) {
        let ended = {
            let mut ps = lock(&self.paths);
            let p = &mut ps[idx];
            match p.conn.clone() {
                Some(c) if c.gen == gen => {
                    c.kill();
                    p.tx_total += c.tx_bytes.load(Relaxed);
                    p.rx_total += c.rx_bytes.load(Relaxed);
                    p.conn = None;
                    p.status = PathStatus::Down;
                    p.good_probes = 0;
                    p.drops += 1;
                    p.next_retry = Instant::now() + self.cfg.reconnect_interval;
                    c
                }
                _ => return,
            }
        };
        self.ctr.path_drops.fetch_add(1, Relaxed);
        self.recompute_lat_path();
        if self.closed.load(SeqCst) {
            return;
        }
        self.ack_again(&ended);
        let keys: Vec<PKey> = {
            let mut s = lock(&self.send);
            s.pending
                .iter_mut()
                .filter(|(k, p)| p.last_path == idx && Some(**k) != skip)
                .map(|(k, p)| {
                    p.last_path = NO_PATH;
                    *k
                })
                .collect()
        };
        self.resend_keys(keys);
    }

    // ---- sending API

    fn enqueue(self: &Arc<Self>, conv: u32, msg: &Message, reply_to: Option<(u32, u64)>, block: bool) -> Result<u64> {
        let (ty, flags, body) = msg.encode().map_err(LinkError::Protocol)?;
        self.enqueue_body(conv, ty, flags, body, msg.class(), reply_to, block)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_body(self: &Arc<Self>, conv: u32, ty: u16, flags: u16, body: Vec<u8>, class: Class, reply_to: Option<(u32, u64)>, block: bool) -> Result<u64> {
        if self.closed.load(SeqCst) || self.left() {
            return Err(LinkError::Closed);
        }
        if body.len() > self.cfg.max_msg {
            return Err(LinkError::Protocol("message above max_msg".into()));
        }
        let bulk = flags & F_BULK != 0;
        let size = body.len().max(1);
        let body = Arc::new(body);
        let deadline = Instant::now() + self.cfg.send_timeout;
        let seq;
        {
            let mut s = lock(&self.send);
            while s.inflight > 0 && s.inflight + size > self.cfg.window_bytes {
                if !block {
                    return Err(LinkError::WouldBlock);
                }
                if self.closed.load(SeqCst) {
                    return Err(LinkError::Closed);
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(LinkError::Timeout);
                }
                s = self.send_cv.wait_timeout(s, left.min(Duration::from_millis(100))).unwrap_or_else(|e| e.into_inner()).0;
            }
            let n = s.next_seq.entry((conv, bulk)).or_insert(1);
            seq = *n;
            *n += 1;
            s.inflight += size;
            s.pending.insert(
                (conv, bulk, seq),
                Pending { ty, flags, conv, seq, body: body.clone(), class, last_path: NO_PATH },
            );
        }
        if let Some(req) = reply_to {
            let mut rc = lock(&self.replies);
            rc.bytes += body.len();
            rc.map.insert(req, Cached { ty, flags, conv, seq, body: body.clone() });
            rc.order.push_back(req);
            while rc.bytes > self.cfg.reply_cache_bytes || rc.order.len() > 4096 {
                let Some(old) = rc.order.pop_front() else { break };
                if let Some(c) = rc.map.remove(&old) {
                    rc.bytes = rc.bytes.saturating_sub(c.body.len());
                }
            }
        }
        self.ctr.msgs_sent.fetch_add(1, Relaxed);
        if matches!(ty, T_RUN | T_RUN_OK) {
            self.window(ty == T_RUN);
        }
        self.transmit((conv, bulk, seq));
        Ok(seq)
    }

    // ---- heartbeat

    fn heartbeat_loop(self: Arc<Self>) {
        let hb = self.cfg.heartbeat;
        let mut last_wall = SystemTime::now();
        loop {
            {
                let g = lock(&self.tick);
                let (g, _) = self.tick_cv.wait_timeout(g, hb).unwrap_or_else(|e| e.into_inner());
                if *g || self.closed.load(SeqCst) {
                    return;
                }
            }
            // a resume from sleep (wall clock jumped): every path must prove itself again
            let wall = SystemTime::now();
            let gap = wall.duration_since(last_wall).unwrap_or(Duration::ZERO);
            last_wall = wall;
            if gap > hb * 4 + Duration::from_millis(200) {
                let mut ps = lock(&self.paths);
                for p in ps.iter_mut() {
                    if p.status == PathStatus::Up {
                        p.status = PathStatus::Probing;
                        p.good_probes = 0;
                    }
                }
                drop(ps);
                self.lat_path.store(NO_PATH, SeqCst);
            }
            let snapshot: Vec<Arc<Conn>> = lock(&self.paths).iter().filter_map(|p| p.conn.clone()).collect();
            let now = self.now_us();
            let dead_after = (hb * self.cfg.missed_to_dead).as_micros() as u64;
            for c in snapshot {
                if now.saturating_sub(c.last_rx_us.load(Relaxed)) > dead_after {
                    trace("watchdog-stale", c.idx, &self.epoch);
                    self.path_down(c.idx, c.gen, None);
                } else {
                    self.send_ping(&c);
                }
            }
            if self.server && self.led.load(SeqCst) {
                self.recompute_lat_path();
            } else {
                self.lat_hysteresis();
            }
            if !self.server && !self.peer_bye.load(SeqCst) {
                self.reconnect_down_paths();
            }
        }
    }

    fn reconnect_down_paths(self: &Arc<Self>) {
        let todo: Vec<(usize, SocketAddr)> = {
            let mut ps = lock(&self.paths);
            let now = Instant::now();
            let mut v = Vec::new();
            for (i, p) in ps.iter_mut().enumerate() {
                if p.conn.is_none() && !p.connecting && now >= p.next_retry {
                    if let Some(a) = p.addr {
                        p.connecting = true;
                        v.push((i, a));
                    }
                }
            }
            v
        };
        for (i, addr) in todo {
            let me = self.clone();
            self.spawn("dslink-reconnect", move || match connect_one(&me.cfg, addr, me.session, i, true) {
                Ok((s, est)) => {
                    if me.closed.load(SeqCst) {
                        return;
                    }
                    if std::env::var_os("DSLINK_TRACE").is_some() {
                        eprintln!("[{:>9.3}] reconnect path {i} ok", me.epoch.elapsed().as_secs_f64());
                    }
                    me.attach_conn(i, s, est)
                }
                Err(e) => {
                    if std::env::var_os("DSLINK_TRACE").is_some() {
                        eprintln!("[{:>9.3}] reconnect path {i} failed: {e}", me.epoch.elapsed().as_secs_f64());
                    }
                    let mut ps = lock(&me.paths);
                    ps[i].connecting = false;
                    ps[i].next_retry = Instant::now() + me.cfg.reconnect_interval;
                }
            });
        }
    }

    /// any connected path (acknowledgements may also use a path that is still probing)
    fn any_conn(&self) -> Option<Arc<Conn>> {
        self.pick(Class::Control, 0).or_else(|| lock(&self.paths).iter().find_map(|p| p.conn.clone()))
    }

    fn ack_loop(self: Arc<Self>, rx: Receiver<AckItem>) {
        let mut items: Vec<AckItem> = Vec::new();
        loop {
            if items.is_empty() {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(a) => items.push(a),
                    Err(RecvTimeoutError::Timeout) => {
                        if self.closed.load(SeqCst) {
                            return;
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            while items.len() < 256 {
                match rx.try_recv() {
                    Ok(a) => items.push(a),
                    Err(_) => break,
                }
            }
            // acknowledgements are kept until some path took them, and until that one's other end has read them (they are idempotent): a
            // dropped one would leave the peer's in-flight window occupied for good
            match self.any_conn() {
                Some(conn) => {
                    let mut body = Vec::with_capacity(16 * items.len());
                    for a in &items {
                        body.extend_from_slice(&a.conv.to_le_bytes());
                        body.extend_from_slice(&[a.bulk as u8, 0, 0, 0]);
                        body.extend_from_slice(&a.seq.to_le_bytes());
                    }
                    let n = items.len();
                    lock(&conn.acked).push((u64::MAX, std::mem::take(&mut items)));
                    let h = Header { ty: T_ACK, flags: F_LAST, conv: 0, seq: 0, len: body.len() as u32, aux: 0 };
                    let written = conn.write(&h, &body).is_ok();
                    if written {
                        // pings that get their number from now on are sent behind it
                        let next = HB_ID_BIT | self.hb_id.load(SeqCst);
                        lock(&conn.acked).iter_mut().filter(|a| a.0 == u64::MAX).for_each(|a| a.0 = next);
                    } else {
                        trace("ack-write-err", conn.idx, &self.epoch);
                        self.path_down(conn.idx, conn.gen, None);
                    }
                    if !written || conn.dead.load(SeqCst) {
                        self.ack_again(&conn); // whoever ended it may have looked before they were there
                    }
                    self.acks_open.fetch_sub(n, SeqCst);
                }
                None => {
                    if self.closed.load(SeqCst) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    fn close_now(self: &Arc<Self>) {
        self.closed.store(true, SeqCst);
        *lock(&self.tick) = true;
        self.tick_cv.notify_all();
        self.resend_cv.notify_all();
        self.send_cv.notify_all();
        self.wake_receivers();
        let conns: Vec<Arc<Conn>> = lock(&self.paths).iter().filter_map(|p| p.conn.clone()).collect();
        for c in conns {
            c.kill();
        }
    }
}

fn connect_one(cfg: &LinkConfig, addr: SocketAddr, session: u64, idx: usize, goes_on: bool) -> Result<(TcpStream, hs::Established)> {
    let mut s = TcpStream::connect_timeout(&addr, cfg.connect_timeout)?;
    let _ = s.set_nodelay(true);
    let est = hs::client_handshake(&mut s, &cfg.key, cfg.identity, session, idx as u8, cfg.kind, goes_on, cfg.hello_timeout)?;
    Ok((s, est))
}

fn new_inner(
    cfg: LinkConfig,
    server: bool,
    session: u64,
    specs: Vec<(String, Option<SocketAddr>)>,
    l: Option<Arc<ListenerShared>>,
) -> (Arc<Inner>, Receiver<AckItem>) {
    let (atx, arx) = channel();
    let paths = specs
        .into_iter()
        .map(|(name, addr)| PathState::new(name, addr))
        .collect();
    let inner = Arc::new(Inner {
        cfg,
        server,
        session,
        epoch: Instant::now(),
        paths: Mutex::new(paths),
        lat_path: AtomicUsize::new(NO_PATH),
        led: AtomicBool::new(false),
        lat_cnt: AtomicU64::new(0),
        last_lat_us: AtomicU64::new(0),
        gen: AtomicU64::new(0),
        send: Mutex::new(SendState::default()),
        send_cv: Condvar::new(),
        recv: Mutex::new(RecvState::default()),
        recv_cv: Condvar::new(),
        replies: Mutex::new(ReplyCache::default()),
        closed: AtomicBool::new(false),
        peer_bye: AtomicBool::new(false),
        tick: Mutex::new(false),
        tick_cv: Condvar::new(),
        resend_q: Mutex::new(VecDeque::new()),
        resend_queued: Mutex::new(HashSet::new()),
        transmitting: Mutex::new(HashSet::new()),
        resend_cv: Condvar::new(),
        replay_q: Mutex::new(VecDeque::new()),
        acks: Mutex::new(atx),
        acks_open: AtomicUsize::new(0),
        open: AtomicUsize::new(0),
        awake_until: AtomicU64::new(0),
        arrived: AtomicU64::new(0),
        warmed: AtomicU64::new(0),
        probes: Mutex::new(HashMap::new()),
        probe_id: AtomicU64::new(1),
        hb_id: AtomicU64::new(1),
        ctr: Counters::default(),
        threads: Mutex::new(Vec::new()),
        _listener: l,
    });
    (inner, arx)
}

fn start_service_threads(inner: &Arc<Inner>, arx: Receiver<AckItem>) {
    let a = inner.clone();
    inner.spawn("dslink-heartbeat", move || a.heartbeat_loop());
    let b = inner.clone();
    inner.spawn("dslink-ack", move || b.ack_loop(arx));
    let c = inner.clone();
    inner.spawn("dslink-resend", move || c.resend_loop());
}

// ---------------------------------------------------------------------- Link

#[derive(Clone, Debug)]
pub struct ProbeReport {
    pub rtt_64b: Summary,
    pub rtt_80kb: Summary,
    /// echo goodput, both directions counted, MB/s (1 MB = 10^6 B)
    pub goodput_1_stream_mb_s: f64,
    pub goodput_4_streams_mb_s: f64,
}

/// One end of the link. Share it between threads with `Arc<Link>`; every method takes `&self`.
pub struct Link {
    inner: Arc<Inner>,
}

impl Link {
    /// Main-PC side: connect every path (all paths are tried; required ones must come up
    /// within `connect_deadline`, the others are retried in the background). At least one has to come up.
    pub fn connect(paths: Vec<PathSpec>, cfg: LinkConfig) -> Result<Link> {
        if paths.is_empty() || paths.len() > 8 {
            return Err(LinkError::Protocol("1 to 8 paths".into()));
        }
        let session = random_u64();
        let specs = paths.iter().map(|p| (p.name.clone(), Some(p.addr))).collect();
        let (inner, arx) = new_inner(cfg, false, session, specs, None);
        let deadline = Instant::now() + inner.cfg.connect_deadline;
        type Slot = Mutex<Option<Result<(TcpStream, hs::Established)>>>;
        let results: Vec<Slot> = paths.iter().map(|_| Mutex::new(None)).collect();
        thread::scope(|sc| {
            for (i, p) in paths.iter().enumerate() {
                let inner = &inner;
                let slot = &results[i];
                sc.spawn(move || {
                    let mut last;
                    loop {
                        match connect_one(&inner.cfg, p.addr, session, i, false) {
                            Ok(x) => {
                                *lock(slot) = Some(Ok(x));
                                return;
                            }
                            // answers that will not change by trying again
                            Err(e @ (LinkError::AuthFailed | LinkError::Refused(_))) => {
                                *lock(slot) = Some(Err(e));
                                return;
                            }
                            Err(e) => last = e,
                        }
                        if !p.required || Instant::now() >= deadline {
                            *lock(slot) = Some(Err(last));
                            return;
                        }
                        thread::sleep(Duration::from_millis(50));
                    }
                });
            }
        });
        let (mut first_err, mut other_err, mut any) = (None, None, false);
        for (i, slot) in results.into_iter().enumerate() {
            match slot.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap() {
                Ok((s, est)) => {
                    any = true;
                    inner.attach_conn(i, s, est);
                }
                Err(e) => {
                    if paths[i].required && first_err.is_none() {
                        first_err = Some(e);
                    } else {
                        lock(&inner.paths)[i].next_retry = Instant::now() + inner.cfg.reconnect_interval;
                        other_err.get_or_insert(e);
                    }
                }
            }
        }
        if let Some(e) = first_err.or(other_err.filter(|_| !any)) {
            inner.close_now();
            for h in std::mem::take(&mut *lock(&inner.threads)) {
                let _ = h.join();
            }
            return Err(e);
        }
        start_service_threads(&inner, arx);
        let link = Link { inner };
        if !link.wait_paths(1, Duration::from_secs(3)) {
            return Err(LinkError::Timeout);
        }
        Ok(link)
    }

    /// Wait until at least `n` paths are `Up`.
    pub fn wait_paths(&self, n: usize, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        loop {
            let up = lock(&self.inner.paths).iter().filter(|p| p.status == PathStatus::Up).count();
            if up >= n {
                return true;
            }
            if Instant::now() >= end {
                return false;
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    pub fn session_id(&self) -> u64 {
        self.inner.session
    }

    /// Send; blocks while the in-flight window is full (back-pressure) up to `send_timeout`.
    /// Returns the sequence number. Messages queue even while no path is up.
    pub fn send(&self, conv: u32, msg: &Message) -> Result<u64> {
        self.inner.enqueue(conv, msg, None, true)
    }

    /// A [`Message::Run`] of values that lie elsewhere.
    pub fn send_run(&self, conv: u32, r: &RunRef) -> Result<u64> {
        let body = r.body().map_err(LinkError::Protocol)?;
        self.inner.enqueue_body(conv, T_RUN, if r.spec { F_SPEC } else { 0 }, body, Class::Latency, None, true)
    }

    /// The answer to one, likewise.
    pub fn reply_run(&self, to: &Incoming, r: &RunOkRef) -> Result<u64> {
        let body = r.body().map_err(LinkError::Protocol)?;
        self.inner.enqueue_body(to.conv, T_RUN_OK, 0, body, Class::Latency, Some((to.conv, to.seq)), true)
    }

    /// A `Message::Bulk` without a copy of its bytes. Returns when they are written; several threads can send at once, each over the
    /// connection that has least to do.
    pub fn send_bulk(&self, conv: u32, body: Vec<u8>) -> Result<u64> {
        self.inner.enqueue_body(conv, T_BULK, F_BULK, body, Class::Bulk, None, true)
    }

    /// Like `send` but fails with `WouldBlock` instead of waiting.
    pub fn try_send(&self, conv: u32, msg: &Message) -> Result<u64> {
        self.inner.enqueue(conv, msg, None, false)
    }

    /// Answer a received request. If the request is re-sent later (its path died before our
    /// acknowledgement arrived) the stored answer is sent again; the request is not delivered twice.
    pub fn reply(&self, to: &Incoming, msg: &Message) -> Result<u64> {
        if matches!(to.message, Message::Bulk(_)) {
            return self.inner.enqueue(to.conv, msg, None, true);
        }
        if matches!((&to.message, msg), (Message::Run(_), Message::Control(_))) {
            self.inner.window(false);
        }
        self.inner.enqueue(to.conv, msg, Some((to.conv, to.seq)), true)
    }

    fn pop(r: &mut RecvState) -> Option<Incoming> {
        r.ordered.pop_front().or_else(|| r.bulk.pop_front())
    }

    fn consumed(&self, m: &Incoming) {
        let bulk = matches!(m.message, Message::Bulk(_));
        self.inner.ack(AckItem { conv: m.conv, bulk, seq: m.seq });
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<Incoming> {
        let end = Instant::now() + timeout;
        let mut r = lock(&self.inner.recv);
        loop {
            if let Some(m) = Self::pop(&mut r) {
                drop(r);
                self.consumed(&m);
                return Ok(m);
            }
            if self.inner.closed.load(SeqCst) || self.inner.peer_bye.load(SeqCst) {
                return Err(LinkError::Closed);
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(LinkError::Timeout);
            }
            let l = &self.inner;
            if l.expects() {
                let seen = l.arrived.load(SeqCst);
                drop(r);
                while l.arrived.load(Acquire) == seen && l.expects() && Instant::now() < end {
                    l.tend();
                    std::hint::spin_loop();
                }
                r = lock(&l.recv);
                continue;
            }
            r = self.inner.recv_cv.wait_timeout(r, left.min(Duration::from_millis(100))).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    pub fn recv(&self) -> Result<Incoming> {
        loop {
            match self.recv_timeout(Duration::from_secs(3600)) {
                Err(LinkError::Timeout) => continue,
                o => return o,
            }
        }
    }

    pub fn try_recv(&self) -> Option<Incoming> {
        let Some(m) = Self::pop(&mut lock(&self.inner.recv)) else {
            self.inner.tend();
            return None;
        };
        self.consumed(&m);
        Some(m)
    }

    /// Wait until everything sent has been consumed by the peer.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        loop {
            if lock(&self.inner.send).pending.is_empty() {
                return true;
            }
            if Instant::now() >= end || self.inner.left() {
                return lock(&self.inner.send).pending.is_empty();
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    pub fn pending_messages(&self) -> usize {
        lock(&self.inner.send).pending.len()
    }

    /// Clean shutdown: wait for the peer to consume what we sent (up to `close_timeout`),
    /// say goodbye on every path, close, join the threads. Returns true if nothing was left unsent.
    pub fn close(&self) -> bool {
        if self.inner.closed.load(SeqCst) {
            return true;
        }
        let drained = self.wait_idle(self.inner.cfg.close_timeout);
        // the goodbye must not overtake the acknowledgement of the last message
        let t0 = Instant::now();
        while self.inner.acks_open.load(SeqCst) > 0 && !self.inner.left() && t0.elapsed() < Duration::from_millis(200) {
            thread::sleep(Duration::from_millis(1));
        }
        self.inner.closed.store(true, SeqCst);
        let conns: Vec<Arc<Conn>> = lock(&self.inner.paths).iter().filter_map(|p| p.conn.clone()).collect();
        for c in &conns {
            let h = Header { ty: T_BYE, flags: F_LAST, conv: 0, seq: 0, len: 0, aux: 0 };
            let _ = c.write(&h, &[]);
        }
        // A connection that is closed while something comes in is reset, and a goodbye that was not read yet is lost: the other side closes first
        let t0 = Instant::now();
        while conns.iter().any(|c| !c.dead.load(SeqCst)) && t0.elapsed() < Duration::from_millis(200) {
            thread::sleep(Duration::from_millis(1));
        }
        self.inner.close_now();
        self.join_threads();
        drained
    }

    fn join_threads(&self) {
        let me = thread::current().id();
        for h in std::mem::take(&mut *lock(&self.inner.threads)) {
            if h.thread().id() != me {
                let _ = h.join();
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(SeqCst)
    }

    pub fn latency_path(&self) -> Option<usize> {
        let l = self.inner.lat_path.load(SeqCst);
        (l != NO_PATH).then_some(l)
    }

    pub fn path_info(&self) -> Vec<PathInfo> {
        let ps = lock(&self.inner.paths);
        ps.iter()
            .map(|p| {
                let (tx, rx) = p.conn.as_ref().map(|c| (c.tx_bytes.load(Relaxed), c.rx_bytes.load(Relaxed))).unwrap_or((0, 0));
                PathInfo {
                    name: p.name.clone(),
                    status: p.status,
                    rtt_p50: percentile(&p.rtts, 0.5).map(|u| Duration::from_micros(u as u64)),
                    rtt_p99: percentile(&p.rtts, 0.99).map(|u| Duration::from_micros(u as u64)),
                    rtt_samples: p.rtts.len(),
                    tx_bytes: p.tx_total + tx,
                    rx_bytes: p.rx_total + rx,
                    drops: p.drops,
                    goodput_mb_s: p.goodput_mb_s,
                }
            })
            .collect()
    }

    pub fn stats(&self) -> LinkStats {
        let c = &self.inner.ctr;
        LinkStats {
            msgs_sent: c.msgs_sent.load(Relaxed),
            msgs_received: c.msgs_received.load(Relaxed),
            duplicates_ignored: c.duplicates.load(Relaxed),
            resent: c.resent.load(Relaxed),
            path_drops: c.path_drops.load(Relaxed),
            corrupt_frames: c.corrupt.load(Relaxed),
            reply_replays: c.reply_replays.load(Relaxed),
            held_out_of_order: c.held.load(Relaxed),
        }
    }

    /// Simulate "interface down" on a path (what an OS notification would do): the
    /// connection is closed and everything it carried is re-sent on another path.
    pub fn drop_path(&self, idx: usize) {
        let c = lock(&self.inner.paths).get(idx).and_then(|p| p.conn.clone());
        if let Some(c) = c {
            self.inner.path_down(c.idx, c.gen, None);
        }
    }

    /// Round trips of a `size`-byte echo (PING/PONG) on one path. Sequential. The path
    /// must be connected (any state but `Down`).
    pub fn probe_rtt(&self, path: usize, size: usize, count: usize) -> Result<Vec<Duration>> {
        let conn = lock(&self.inner.paths).get(path).and_then(|p| p.conn.clone()).ok_or(LinkError::Closed)?;
        let total = size.max(16);
        let mut out = Vec::with_capacity(count);
        let mut body = vec![0u8; total];
        for _ in 0..count {
            let (tx, rx) = channel();
            let id = self.inner.probe_id.fetch_add(1, Relaxed);
            lock(&self.inner.probes).insert(id, tx);
            body[..8].copy_from_slice(&id.to_le_bytes());
            body[8..16].copy_from_slice(&self.inner.now_us().to_le_bytes());
            let h = Header { ty: T_PING, flags: F_LAST, conv: 0, seq: id, len: body.len() as u32, aux: 0 };
            conn.write(&h, &body)?;
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(d) => out.push(d),
                Err(_) => {
                    lock(&self.inner.probes).remove(&id);
                    return Err(LinkError::Timeout);
                }
            }
        }
        Ok(out)
    }

    /// Measure the paths that are up and have not been measured ([`Link::probe_path`]). Bulk messages go by these figures.
    pub fn measure(&self) {
        for i in 0..self.path_info().len() {
            if self.path_info().get(i).is_some_and(|p| p.status == PathStatus::Up && p.goodput_mb_s.is_none()) {
                let _ = self.probe_path(i, 8, 4, 4); // a path that goes down now is measured when it is back
            }
        }
    }

    /// Probe set for one path: 64 B x `n_small` round trips, 80 KB x `n_mid`,
    /// 1 MiB goodput with 1 and 4 streams (`n_big` round trips each). Stores the goodput
    /// (it ranks the bulk path) and returns the figures.
    pub fn probe_path(&self, path: usize, n_small: usize, n_mid: usize, n_big: usize) -> Result<ProbeReport> {
        let small = Summary::of(&self.probe_rtt(path, 64, n_small)?).ok_or(LinkError::Timeout)?;
        let mid = Summary::of(&self.probe_rtt(path, 80 * 1000, n_mid)?).ok_or(LinkError::Timeout)?;
        let mib = 1usize << 20;
        let mut gp = [0.0f64; 2];
        for (k, streams) in [1usize, 4].into_iter().enumerate() {
            let t0 = Instant::now();
            let res: Vec<Result<Vec<Duration>>> = thread::scope(|sc| {
                let hs: Vec<_> = (0..streams).map(|_| sc.spawn(|| self.probe_rtt(path, mib, n_big))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in res {
                r?;
            }
            // each probe moves 1 MiB in each direction
            gp[k] = (2 * mib * n_big * streams) as f64 / t0.elapsed().as_secs_f64() / 1e6;
        }
        if let Some(p) = lock(&self.inner.paths).get_mut(path) {
            p.goodput_mb_s = Some(gp[0].max(gp[1]));
        }
        Ok(ProbeReport { rtt_64b: small, rtt_80kb: mid, goodput_1_stream_mb_s: gp[0], goodput_4_streams_mb_s: gp[1] })
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        if !self.inner.closed.load(SeqCst) {
            self.inner.close_now();
        }
        self.join_threads();
    }
}

// ------------------------------------------------------------------ Listener

struct Accepted {
    idx: usize,
    stream: TcpStream,
    est: hs::Established,
}

/// What a listener knows of a session.
enum Session {
    /// Its first connections wait for [`Listener::accept`].
    Waiting,
    /// Since when; it may have ended.
    Link(Weak<Inner>, Instant),
}

impl Session {
    fn link(&self) -> Option<Arc<Inner>> {
        match self {
            Session::Link(w, _) => w.upgrade().filter(|i| !i.closed.load(SeqCst)),
            Session::Waiting => None,
        }
    }
}

/// Tell a client that its session has ended here.
fn say_gone(mut s: TcpStream, mut tag: Tagger) {
    let h = Header { ty: T_BYE, flags: F_LAST, conv: 0, seq: 0, len: 0, aux: 0 };
    let _ = s.set_write_timeout(Some(Duration::from_millis(200)));
    if write_frame(&mut s, &mut tag, &mut Vec::new(), &h, &[]).is_ok() {
        // read what comes until the client closes: see Link::close
        let (t0, mut b) = (Instant::now(), [0; 4096]);
        let _ = s.set_read_timeout(Some(Duration::from_millis(100)));
        while t0.elapsed() < Duration::from_millis(200) && matches!(std::io::Read::read(&mut s, &mut b), Ok(1..)) {}
    }
}

struct ListenerShared {
    cfg: LinkConfig,
    stop: AtomicBool,
    sessions: Mutex<HashMap<u64, Session>>,
    /// Connections of new sessions, by kind.
    new_tx: Vec<Mutex<Sender<Accepted>>>,
    handshakes: AtomicUsize,
    refused: AtomicU64,
    auth_failed: AtomicU64,
    names: Vec<String>,
}

/// Worker-PC side: listens on one address per path.
pub struct Listener {
    shared: Arc<ListenerShared>,
    rx: Vec<Mutex<Receiver<Accepted>>>,
    addrs: Vec<SocketAddr>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Listener {
    /// Bind one listener per address (use port 0 in tests and read `local_addrs`).
    /// Bind the path's own address, never 0.0.0.0.
    pub fn bind(addrs: &[SocketAddr], cfg: LinkConfig) -> Result<Listener> {
        let (new_tx, rx) = (0..KINDS).map(|_| channel()).map(|(tx, rx)| (Mutex::new(tx), Mutex::new(rx))).unzip();
        let shared = Arc::new(ListenerShared {
            cfg,
            stop: AtomicBool::new(false),
            sessions: Mutex::new(HashMap::new()),
            new_tx,
            handshakes: AtomicUsize::new(0),
            refused: AtomicU64::new(0),
            auth_failed: AtomicU64::new(0),
            names: (0..addrs.len()).map(|i| format!("path{i}")).collect(),
        });
        let mut local = Vec::new();
        let mut threads = Vec::new();
        for (i, a) in addrs.iter().enumerate() {
            let l = TcpListener::bind(a)?;
            l.set_nonblocking(true)?;
            local.push(l.local_addr()?);
            let sh = shared.clone();
            threads.push(thread::Builder::new().name(format!("dslink-accept{i}")).spawn(move || accept_loop(sh, l, i)).unwrap());
        }
        Ok(Listener { shared, rx, addrs: local, threads: Mutex::new(threads) })
    }

    pub fn local_addrs(&self) -> &[SocketAddr] {
        &self.addrs
    }

    /// (connections refused for version / model / settings, connections that failed authentication)
    pub fn refused_counts(&self) -> (u64, u64) {
        (self.shared.refused.load(Relaxed), self.shared.auth_failed.load(Relaxed))
    }

    /// Wait for a peer (a new session). Further paths of the same session, also after a path
    /// drop, join the returned `Link` by themselves while the `Listener` is alive.
    pub fn accept(&self, timeout: Duration) -> Result<Link> {
        self.accept_as(&self.shared.cfg, timeout)
    }

    /// The same for sessions of the kind `cfg.kind`, whose links get the settings `cfg`. (Key and identity were checked before, with those of the listener.)
    pub fn accept_as(&self, cfg: &LinkConfig, timeout: Duration) -> Result<Link> {
        let (rx, new_tx) = (&self.rx[cfg.kind as usize], &self.shared.new_tx[cfg.kind as usize]);
        let end = Instant::now() + timeout;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let a = lock(rx).recv_timeout(left).map_err(|_| LinkError::Timeout)?;
            let session = a.est.peer.session;
            let mut all = lock(&self.shared.sessions);
            if let Some(known @ Session::Link(..)) = all.get(&session) {
                let link = known.link();
                drop(all);
                match link {
                    Some(inner) => inner.attach_conn(a.idx, a.stream, a.est),
                    None => say_gone(a.stream, a.est.tx),
                }
                continue;
            }
            let specs = self.shared.names.iter().map(|n| (n.clone(), None)).collect();
            let (inner, arx) = new_inner(cfg.clone(), true, session, specs, Some(self.shared.clone()));
            // one that has ended is remembered for a while: a first connection of it may still be on its way
            all.retain(|_, s| !matches!(s, Session::Link(w, t) if w.strong_count() == 0 && t.elapsed() > Duration::from_secs(60)));
            all.insert(session, Session::Link(Arc::downgrade(&inner), Instant::now()));
            drop(all);
            inner.attach_conn(a.idx, a.stream, a.est);
            start_service_threads(&inner, arx);
            // other paths of this session that were queued before the session existed
            let mut others = Vec::new();
            loop {
                let next = lock(rx).try_recv();
                match next {
                    Ok(b) if b.est.peer.session == session => inner.attach_conn(b.idx, b.stream, b.est),
                    Ok(b) => others.push(b),
                    Err(_) => break,
                }
            }
            for o in others {
                let _ = lock(new_tx).send(o);
            }
            return Ok(Link { inner });
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        for h in std::mem::take(&mut *lock(&self.threads)) {
            let _ = h.join();
        }
    }
}

fn accept_loop(sh: Arc<ListenerShared>, l: TcpListener, idx: usize) {
    while !sh.stop.load(SeqCst) {
        match l.accept() {
            Ok((stream, _)) => {
                if sh.handshakes.load(SeqCst) >= 16 {
                    continue; // drop: too many half-open handshakes
                }
                sh.handshakes.fetch_add(1, SeqCst);
                let sh2 = sh.clone();
                thread::spawn(move || {
                    let mut s = stream;
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_nodelay(true);
                    match hs::server_handshake(&mut s, &sh2.cfg.key, sh2.cfg.identity, idx as u8, sh2.cfg.hello_timeout) {
                        // the client's number: it may open several connections to one address
                        Ok(est) if (est.peer.path as usize) < MAX_PATHS && (est.peer.kind() as usize) < KINDS => {
                            route(&sh2, Accepted { idx: est.peer.path as usize, stream: s, est })
                        }
                        Ok(_) => {}
                        Err(LinkError::Refused(_)) => {
                            sh2.refused.fetch_add(1, Relaxed);
                        }
                        Err(LinkError::AuthFailed) => {
                            sh2.auth_failed.fetch_add(1, Relaxed);
                        }
                        Err(_) => {}
                    }
                    sh2.handshakes.fetch_sub(1, SeqCst);
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(3)),
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

fn route(sh: &Arc<ListenerShared>, a: Accepted) {
    let session = a.est.peer.session;
    // check and queue under the sessions lock: `accept` registers a session under the same
    // lock and then drains the queue, so a path cannot slip between the two
    let mut g = lock(&sh.sessions);
    match g.get(&session) {
        Some(Session::Waiting) => {}
        Some(known) => {
            let link = known.link();
            drop(g);
            return match link {
                Some(inner) => inner.attach_conn(a.idx, a.stream, a.est),
                None => say_gone(a.stream, a.est.tx),
            };
        }
        None if a.est.peer.goes_on() => {
            drop(g);
            return say_gone(a.stream, a.est.tx);
        }
        None => {
            g.insert(session, Session::Waiting);
        }
    }
    let _ = lock(&sh.new_tx[a.est.peer.kind() as usize]).send(a);
}

fn trace(tag: &str, idx: usize, epoch: &Instant) {
    if std::env::var_os("DSLINK_TRACE").is_some() {
        eprintln!("[{:>9.3}] path_down path {idx} by {tag}", epoch.elapsed().as_secs_f64());
    }
}
