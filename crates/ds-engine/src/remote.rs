//! The last layers in another process, reached over ds-link.
//!
//! Wire: requests go over in order, the link's conversation number is the seat.
//! - RUN (position, T <= 8 token ids, streams and pre vectors as f32) is answered by RUN_OK (the trunk's T x 5120 output rows; `taps` =
//!   T x 3 x 5120 drafter taps, then the worker's times, [`Work`]). A RUN below the worker's position first takes back
//!   what stands from there on, so nothing else needs telling.
//! - The other requests are six words in a CONTROL message (see [`words`]). What they need besides comes in BULK messages, which may
//!   arrive in any order and before the request ([`Load`]): READ, sent when all parts of a bulk read are on their way, is answered by
//!   a RUN_OK of one output row and the taps of the last rows; SAVE asks for a conversation's state (state.rs), LOAD brings one and
//!   has no answer; neither has SUB, the shortcuts of the windows after it, nor SOON, which goes with the first part of a read, its
//!   tokens: the worker makes ready for it while the layers before work on it. The read may never come; then the next request of its
//!   conversation, or the next read, ends that.
//! - WHOLE is a READ of several texts at position 0, each for itself, every row through every layer ([`crate::whole`]). Its first BULK message has the tokens and behind them the first positions of
//!   the texts. The answer is that of a READ, and what all rows left, in BULK messages of 64 rows ([`encode_left`]). The parts of the next one may come while this one is under way, its request not.
//! - `[ERR, number of the request, position of the conversation now, text]` when a request fails.
//!
//! One engine at a time; a new connection starts with empty conversations. (What is kept on the worker's disk goes over other sessions: far.rs.)
//! Both sides notice a dead peer by the link heartbeat, so nothing waits for ever.

use crate::experts::CacheStats;
use crate::far::Far;
use crate::rows::{Piece, Taken, PARTS, PIECE, VALUES};
use crate::read::{read_rest, read_soon, rest_on, ChoiceRows, ReadOut, SourceBytes, TAP_ROWS};
use crate::stage::{Run as Rows, StageTimes, D, HC};
use crate::state::SourceRef;
use ds_cuda::stage::{Sub, WindowOut, TAPS};
use ds_gguf::GgufSet;
use ds_link::sha256::sha256;
use ds_link::{load_key, Identity, Incoming, Link, LinkConfig, LinkError, Listener, Message, PathSpec, PathStatus, RefuseCode, RowFmt, RunOk, RunOkRef, RunRef};
use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::net::SocketAddr;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ERR: u8 = 0x81;
// kinds of requests, see words()
const RUN: u32 = 0;
const READ: u32 = 1;
const SAVE: u32 = 2;
const LOAD: u32 = 3;
const SUB: u32 = 4;
const SOON: u32 = 5;
const WHOLE: u32 = 6;
/// Error text of a cancelled [`crate::Engine::feed`].
pub const CANCELLED: &str = "cancelled";
/// Connections over the first network: one thread at each end copies and tags, and one connection does not fill the network's 2.4 GB/s.
pub(crate) const CONNECTIONS: usize = 4;
/// A path that stays down this long is a dead peer.
const LOST_AFTER: Duration = Duration::from_millis(1000);

/// Where the worker is and how long to wait for it.
#[derive(Clone, Debug)]
pub struct RemoteOpts {
    /// One for each network between the two PCs. What has to be quick takes the one that answers soonest; when one goes down, the others go on.
    pub addrs: Vec<SocketAddr>,
    pub key_file: PathBuf,
    /// First layer the worker runs.
    pub first_layer: usize,
    /// Longest wait for the answer to one request.
    pub timeout: Duration,
    /// How long the worker may take until it is there: while it loads its weights, this side loads its own.
    pub wait: Duration,
    /// How the rows of a window travel. fp16 is half as much, and rounds them.
    pub fmt: RowFmt,
}

/// What both processes must agree on: the GGUF headers of the model files (metadata and tensor table, with the file lengths)
/// and the layers the worker holds. Weight bytes are not hashed.
pub fn identity(set: &GgufSet, layers: Range<usize>) -> Result<Identity, String> {
    let mut all = Vec::new();
    for s in set.shards() {
        let mut head = vec![0u8; s.data_start as usize];
        std::fs::File::open(&s.path).and_then(|mut f| f.read_exact(&mut head)).map_err(|e| format!("{}: {e}", s.path.display()))?;
        all.extend_from_slice(&s.file_len.to_le_bytes());
        all.extend_from_slice(&sha256(&head));
    }
    Ok(Identity { model_id: sha256(&all), settings: (10u64 << 32) | ((layers.start as u64) << 16) | layers.end as u64 })
}

/// The link settings of both sides.
pub fn link_config(key_file: &std::path::Path, id: Identity) -> Result<LinkConfig, String> {
    let key = load_key(key_file).map_err(|e| format!("key file {}: {e}", key_file.display()))?;
    let mut c = LinkConfig::new(key, id);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !ds_link::gmac::fast() {
            eprintln!("link: this processor lacks AES, AVX2 or VPCLMULQDQ: the tags of the frames are made the slow way, and every window takes longer");
        }
    });
    c.heartbeat = Duration::from_millis(250);
    c.missed_to_dead = 6;
    c.close_timeout = Duration::from_secs(1);
    c.window_bytes = 512 << 20; // the rows of a long read are on their way at once
    Ok(c)
}

/// Times of one remote window in microseconds.
#[derive(Clone, Copy, Debug)]
pub struct WindowTime {
    /// On the way: from handing it over to the arrival of its answer, without what the worker did and without its wait there.
    pub link_us: f64,
    /// It waited over there while the worker had the one before it.
    pub queue_us: f64,
    pub worker_us: f64,
    /// Its answer waited here while this side was busy.
    pub late_us: f64,
    pub work: Work,
}

/// What a worker did for an answer.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    pub stages: StageTimes,
    pub cache: CacheStats,
}

/// Values of [`Work`] in an answer.
const WORK: usize = 14;

impl Work {
    fn add(&mut self, o: &Work) {
        self.stages.add(&o.stages);
        self.cache.add(&o.cache);
    }
    fn pack(&self) -> [f32; WORK] {
        let (s, c) = (&self.stages, &self.cache);
        let n = [c.lookups, c.hits, c.left_out, c.cpu_experts, c.file_experts, c.copies, c.saves, c.ahead, c.used].map(|v| v as f32);
        [s.engram as f32, s.launch as f32, s.gpu as f32, s.cpu as f32, s.experts as f32, n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8]]
    }
    fn unpack(v: &[f32]) -> Work {
        let n = |i: usize| v[i] as u64;
        let t = |i: usize| v[i] as f64;
        Work {
            stages: StageTimes { engram: t(0), launch: t(1), gpu: t(2), cpu: t(3), experts: t(4), calls: 1, ..Default::default() },
            cache: CacheStats { lookups: n(5), hits: n(6), left_out: n(7), cpu_experts: n(8), file_experts: n(9), copies: n(10), saves: n(11), ahead: n(12), used: n(13), ..Default::default() },
        }
    }
}

/// Median and 99th percentile of the parts of a window's time, and what the worker did in a window on average.
pub fn summary(w: &[WindowTime]) -> String {
    let q = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let at = |p: f64| v.get((v.len().saturating_sub(1) as f64 * p).round() as usize).map_or(f64::NAN, |x| x / 1e3);
        format!("median {:.3} ms, p99 {:.3} ms", at(0.5), at(0.99))
    };
    let mut all = Work::default();
    w.iter().for_each(|x| all.add(&x.work));
    let (s, c, n) = (all.stages, all.cache, w.len() as f64);
    format!(
        "{} windows; link: {}; worker: {}; waiting for the worker {:.3} ms, for this side {:.3} (on average)\n  the worker in a window: GPU {:.3} ms, experts on the CPU {:.3} ({:.2}, {:.2} from files), launch {:.3}, copies {:.3} ({:.2} in, {:.2} of them ahead of a layer and {:.2} for it, {:.2} back), Engram rows {:.3}; {:.1} % of the picks in VRAM, {:.1} % left out",
        w.len(),
        q(w.iter().map(|x| x.link_us).collect()),
        q(w.iter().map(|x| x.worker_us).collect()),
        w.iter().map(|x| x.queue_us).sum::<f64>() / 1e3 / n,
        w.iter().map(|x| x.late_us).sum::<f64>() / 1e3 / n,
        1e3 * s.gpu / n,
        1e3 * s.cpu / n,
        c.cpu_experts as f64 / n,
        c.file_experts as f64 / n,
        1e3 * s.launch / n,
        1e3 * s.experts / n,
        c.copies as f64 / n,
        c.ahead as f64 / n,
        c.used as f64 / n,
        c.saves as f64 / n,
        1e3 * s.engram / n,
        100.0 * c.hits as f64 / c.lookups.max(1) as f64,
        100.0 * c.left_out as f64 / c.lookups.max(1) as f64
    )
}

pub(crate) fn connected(l: &Link) -> bool {
    !l.is_closed() && l.path_info().iter().any(|p| p.status != PathStatus::Down)
}

/// The next message, or why none will come.
pub(crate) fn wait(l: &Link, timeout: Duration, cancel: Option<&AtomicBool>) -> Result<Incoming, String> {
    let t0 = Instant::now();
    let mut down: Option<Instant> = None;
    loop {
        match l.recv_timeout(Duration::from_millis(20)) {
            Ok(m) => return Ok(m),
            Err(LinkError::Timeout) => {}
            Err(e) => return Err(format!("connection lost ({e})")),
        }
        if cancel.is_some_and(|c| c.load(SeqCst)) {
            return Err(CANCELLED.into());
        }
        if connected(l) {
            down = None;
        } else if down.get_or_insert_with(Instant::now).elapsed() > LOST_AFTER {
            return Err("connection lost".into());
        }
        if t0.elapsed() > timeout {
            return Err(format!("no answer within {:.0} s", timeout.as_secs_f64()));
        }
    }
}

/// A request that is not a window: kind, number, how many BULK messages belong to it, and for a READ or SOON its position, for a SAVE the first
/// and the last position of the rows and the position of the state, for a LOAD the positions that the seat keeps and how many tokens come
/// behind them (0: all), for a SUB [`Sub::bytes`] + 2 [`Sub::once`] and the bits of its three
/// numbers, for a WHOLE its position and how many texts it has.
fn words(b: &[u8]) -> Option<[u32; 6]> {
    (b.len() == 24).then(|| std::array::from_fn(|i| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])))
}

/// The contents of a BULK message: what belongs to a request, or to the answer of a SAVE.
#[derive(Clone, Debug, Default, PartialEq)]
struct Load {
    /// Number of the request, and of the message in it.
    number: u32,
    part: u32,
    tokens: Vec<u32>,
    /// Taps and output rows never go over. The window rows of a state are its only point.
    out: ReadOut,
}

/// Types whose bytes go over the wire as they are (both sides are little-endian).
trait Plain: Copy + Default {}
impl Plain for u8 {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for u16 {}
impl Plain for f32 {}

fn put<T: Plain>(b: &mut Vec<u8>, v: &[T]) {
    b.extend_from_slice(&(v.len() as u64).to_le_bytes());
    // SAFETY: plain numbers without padding.
    b.extend_from_slice(unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) });
}

fn take<T: Plain>(b: &mut &[u8]) -> Result<Vec<T>, String> {
    let short = || "bulk message: too short".to_string();
    let (n, rest) = b.split_first_chunk::<8>().ok_or_else(short)?;
    let n = u64::from_le_bytes(*n) as usize;
    let bytes = n.checked_mul(size_of::<T>()).filter(|&k| k <= rest.len()).ok_or_else(short)?;
    let mut v = vec![T::default(); n];
    // SAFETY: `bytes` is the size of v, and any bytes are valid numbers.
    unsafe { std::ptr::copy_nonoverlapping(rest.as_ptr(), v.as_mut_ptr().cast(), bytes) };
    *b = &rest[bytes..];
    Ok(v)
}

/// The bytes of a [`Load`] without rows; the large parts are borrowed. `sources` go instead of those in `out`.
fn encode<'a>(number: u32, part: u32, tokens: &[u32], out: &ReadOut, sources: impl Iterator<Item = SourceRef<'a>> + Clone) -> Vec<u8> {
    let rows = sources.clone().map(|s| s.rows.len() + s.keys.len() + 64).sum::<usize>() + out.points.iter().map(|p| p.1.len() + 32).sum::<usize>();
    let mut b = Vec::with_capacity(tokens.len() * 4 + rows + 256);
    put(&mut b, &[number, part, 0, sources.clone().count() as u32, out.points.len() as u32]);
    put(&mut b, tokens);
    put::<u16>(&mut b, &[]);
    for s in sources {
        put(&mut b, &[s.layer as u32, s.first as u32]);
        put(&mut b, s.rows);
        put(&mut b, s.keys);
    }
    for (pos, rows) in &out.points {
        put(&mut b, &[*pos as u32]);
        put(&mut b, rows);
    }
    b
}

/// The bytes of a [`Load`] with the rows of the `i`th piece of `out`: streams, pre vectors and choice.
fn encode_rows(number: u32, part: u32, out: &ReadOut, i: usize) -> Vec<u8> {
    let (n, first) = (out.h.rows(), out.h.pieces()[..i].iter().map(|p| p.rows()).sum::<usize>());
    let (p, c) = (&out.h.pieces()[i], &out.choice);
    // what every row has as much of
    fn of<T>(v: &[T], n: usize, first: usize, rows: usize) -> &[T] {
        let w = v.len() / n;
        &v[first * w..(first + rows) * w]
    }
    let mut b = Vec::with_capacity(p.values().len() * 2 + p.rows() * (8 + HC * 4 + (c.idx.len() + c.cand.len()) / n * 4) + 256);
    put(&mut b, &[number, part, (out.from + first) as u32, 0, 0]);
    put::<u32>(&mut b, &[]);
    put(&mut b, p.values());
    put(&mut b, p.scales());
    put(&mut b, of(&out.pre, n, first, p.rows()));
    put(&mut b, of(&c.idx, n, first, p.rows()));
    put(&mut b, of(&c.cnt, n, first, p.rows()));
    put(&mut b, of(&c.cand, n, first, p.rows()));
    b
}

/// A message with what the rows `r` of a WHOLE have left: number of the request, first row, rows; then their values, part after part, and their scales.
fn encode_left(number: u32, l: &Taken, r: Range<usize>) -> Vec<u8> {
    let mut b = Vec::with_capacity(32 + r.len() * PARTS * (D * 2 + 4));
    put(&mut b, &[number, r.start as u32, r.len() as u32]);
    let bytes = |b: &mut Vec<u8>, p: *const u8, n: usize| {
        // SAFETY: the bytes of n numbers.
        b.extend_from_slice(unsafe { std::slice::from_raw_parts(p, n) });
    };
    (0..PARTS).for_each(|k| bytes(&mut b, l.part(k, r.clone()).0.as_ptr().cast(), r.len() * D * 2));
    (0..PARTS).for_each(|k| bytes(&mut b, l.part(k, r.clone()).1.as_ptr().cast(), r.len() * 4));
    b
}

/// Is it such a message? The number of its request.
fn is_left(b: &[u8]) -> Option<u32> {
    (b.len() > 20 && b[..8] == 3u64.to_le_bytes()).then(|| u32::from_le_bytes([b[8], b[9], b[10], b[11]]))
}

/// Put it in its place. Returns how many rows it had.
fn place_left(mut b: &[u8], l: &Taken) -> Result<usize, String> {
    let head: Vec<u32> = take(&mut b)?;
    let (first, n) = (head[1] as usize, head[2] as usize);
    if n == 0 || first + n > l.rows() || b.len() != n * PARTS * (D * 2 + 4) {
        return Err("rows of a read of whole texts: wrong size".into());
    }
    let (values, scales) = b.split_at(n * PARTS * D * 2);
    for (k, (v, s)) in values.chunks_exact(n * D * 2).zip(scales.chunks_exact(n * 4)).enumerate() {
        let (to, scale) = l.at(k, first);
        // SAFETY: n rows from `first` on lie in the memory, and nobody else has them yet.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), to.cast(), v.len());
            std::ptr::copy_nonoverlapping(s.as_ptr(), scale.cast(), s.len());
        }
    }
    Ok(n)
}

/// Streams of up to 64 rows, straight into page-locked memory.
fn take_piece(b: &mut &[u8]) -> Result<Option<Piece>, String> {
    let bad = || "bulk message: no whole rows".to_string();
    let (n, rest) = b.split_first_chunk::<8>().ok_or_else(bad)?;
    let n = u64::from_le_bytes(*n) as usize;
    if n == 0 {
        *b = rest;
        return Ok(None);
    }
    if n % VALUES != 0 || n / VALUES > PIECE || rest.len() < n * 2 {
        return Err(bad());
    }
    let mut p = Piece::new(n / VALUES);
    let (v, s) = p.parts_mut();
    // SAFETY: n values, and any bytes are valid ones.
    unsafe { std::ptr::copy_nonoverlapping(rest.as_ptr(), v.as_mut_ptr().cast(), n * 2) };
    *b = &rest[n * 2..];
    let scales: Vec<f32> = take(b)?;
    if scales.len() != s.len() {
        return Err(bad());
    }
    s.copy_from_slice(&scales);
    Ok(Some(p))
}

fn decode(mut b: &[u8]) -> Result<Load, String> {
    fn head<const N: usize>(b: &mut &[u8]) -> Result<[u32; N], String> {
        take(b)?.try_into().map_err(|v: Vec<u32>| format!("bulk message: {} words instead of {N}", v.len()))
    }
    let b = &mut b;
    let [number, part, from, sources, points] = head(b)?;
    let mut l = Load { number, part, tokens: take(b)?, out: ReadOut { from: from as usize, ..Default::default() } };
    if let Some(p) = take_piece(b)? {
        l.out.h.push(p);
        l.out.pre = take(b)?;
        l.out.choice = ChoiceRows { idx: take(b)?, cnt: take(b)?, cand: take(b)? };
    }
    for _ in 0..sources {
        let [layer, first] = head(b)?;
        l.out.sources.push(SourceBytes { layer: layer as usize, first: first as usize, rows: take(b)?, keys: take(b)? });
    }
    for _ in 0..points {
        let [pos] = head(b)?;
        l.out.points.push((pos as usize, take(b)?));
    }
    if b.is_empty() { Ok(l) } else { Err("bulk message: too long".into()) }
}

/// BULK messages that have arrived, by conversation and number of their request.
type Loads = HashMap<(u32, u32), Vec<Load>>;

/// All that came for a request, in order. What came for earlier ones of the conversation was given up.
fn collect(have: &mut Loads, conv: u32, number: u32) -> Load {
    let mut all = have.remove(&(conv, number)).unwrap_or_default();
    have.retain(|k, _| k.0 != conv || k.1 > number);
    all.sort_by_key(|p| p.part);
    all.into_iter().fold(Load { number, ..Default::default() }, |mut a, p| {
        a.tokens.extend(p.tokens);
        a.out.append(p.out);
        a
    })
}

/// A read whose parts are on their way.
struct Sending {
    number: u32,
    seat: usize,
    p0: usize,
    end: usize,
    parts: u32,
}

/// The engine's side: the trunk's last layers in another process.
pub struct Remote {
    opts: RemoteOpts,
    id: Identity,
    /// None after a failure; a new connection is made for a conversation that starts at position 0.
    link: Option<Link>,
    window: u32,
    /// Requests without an answer: number, output rows and tap rows of the answer (a SAVE has none), and when they were sent.
    out: Vec<(u32, usize, usize, Instant)>,
    read: Option<Sending>,
    /// Answers that came while another one was waited for.
    early: Vec<(u32, Result<Answer, String>)>,
    /// What the rows of a WHOLE leave: number of the request, the place for them, and how many are not here yet.
    left: Option<(u32, Taken, usize)>,
    /// Positions that the worker's conversations hold, by seat, as far as that is sure.
    held: HashMap<usize, usize>,
    /// What the worker has been told.
    sub: Sub,
    pub times: Vec<WindowTime>,
}

enum Answer {
    /// Rows, and when they had come.
    Rows(RunOk, Instant),
    /// Window rows and sources of a SAVE.
    State(Vec<u8>, Vec<SourceBytes>),
}

const LOST: &str = "the worker connection was lost: reset to start a new conversation";

impl Remote {
    pub fn connect(opts: RemoteOpts, id: Identity) -> Result<Remote, String> {
        let mut r = Remote { opts, id, link: None, window: 0, out: Vec::new(), read: None, early: Vec::new(), left: None, held: HashMap::new(), sub: Sub::default(), times: Vec::new() };
        let t0 = Instant::now();
        loop {
            match r.open() {
                Ok(()) => return Ok(r),
                Err((_, true)) if t0.elapsed() < r.opts.wait => std::thread::sleep(Duration::from_millis(200)),
                Err((e, _)) => return Err(e),
            }
        }
    }

    fn address(&self) -> String {
        self.opts.addrs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
    }

    /// An error comes with: is nobody there (yet)?
    fn open(&mut self) -> Result<(), (String, bool)> {
        let cfg = link_config(&self.opts.key_file, self.id).map_err(|e| (e, false))?;
        let a = self.address();
        let path = |p: SocketAddr| PathSpec::new(&p.ip().to_string(), p, false);
        // the first network carries the rows of the reads, over several connections
        let paths: Vec<PathSpec> = self.opts.addrs.iter().map(|&p| path(p)).chain((1..CONNECTIONS).map(|_| path(self.opts.addrs[0]))).collect();
        let l = Link::connect(paths, cfg).map_err(|e| match e {
            LinkError::Refused(RefuseCode::Model) => (format!("worker {a} refused: it has different model files (GGUF header hash differs)"), false),
            LinkError::Refused(RefuseCode::Settings) => (format!("worker {a} refused: it does not hold the layers from {} on, or is another version", self.opts.first_layer), false),
            LinkError::AuthFailed => (format!("worker {a}: authentication failed (different key file)"), false),
            e => (format!("cannot connect to the worker at {a}: {e}"), true),
        })?;
        l.measure(); // how fast each connection is: large messages go over the fast ones
        self.link = Some(l);
        let sub = std::mem::take(&mut self.sub); // a new session has none
        self.tell(sub).map_err(|e| (e, false))
    }

    /// The shortcuts of the windows from now on. A lost connection shows at the next request.
    pub fn set_sub(&mut self, s: Sub) {
        let _ = self.tell(s);
    }

    fn tell(&mut self, s: Sub) -> Result<(), String> {
        let new = s != std::mem::replace(&mut self.sub, s);
        if new && self.link.is_some() {
            self.request(0, [SUB, s.bytes as u32 | (s.once as u32) << 1, 0, s.rho.to_bits(), s.skip.to_bits(), s.read.to_bits()])?;
        }
        Ok(())
    }

    fn fail(&mut self, e: String) -> String {
        self.drop_link();
        format!("worker {}: {e}; reset to start a new conversation", self.address())
    }

    fn drop_link(&mut self) {
        self.link = None;
        self.read = None;
        self.out.clear();
        self.early.clear();
        self.left = None;
        self.held.clear();
    }

    pub fn first_layer(&self) -> usize {
        self.opts.first_layer
    }

    /// The folder that the worker offers for conversations.
    pub fn folder(&self) -> Far {
        Far::new(self.opts.addrs.clone(), self.opts.key_file.clone(), self.id)
    }

    /// Positions of a conversation that the worker holds for sure.
    pub fn held(&self, seat: usize) -> usize {
        self.held.get(&seat).copied().filter(|_| self.link.as_ref().is_some_and(|l| connected(l))).unwrap_or(0)
    }

    /// Make sure there is a connection for a conversation that goes on behind its first `p0` positions, and count one request more.
    fn next(&mut self, p0: usize) -> Result<(), String> {
        if p0 == 0 && self.link.as_ref().is_some_and(|l| !connected(l)) {
            self.drop_link();
        }
        if self.link.is_none() {
            if p0 != 0 {
                return Err(LOST.into());
            }
            self.open().map_err(|e| e.0)?;
        }
        self.window = self.window.wrapping_add(1);
        Ok(())
    }

    fn post(&mut self, seat: usize, m: &Message) -> Result<(), String> {
        let r = self.link.as_ref().ok_or(LOST)?.send(seat as u32, m);
        r.map(|_| ()).map_err(|e| self.fail(e.to_string()))
    }

    fn request(&mut self, seat: usize, words: [u32; 6]) -> Result<(), String> {
        self.post(seat, &Message::Control(words.iter().flat_map(|w| w.to_le_bytes()).collect()))
    }

    /// Start a read of `tokens` at position `p0`; returns its number for [`Remote::part`] and [`Remote::recv`].
    pub fn read(&mut self, seat: usize, p0: usize, tokens: &[u32]) -> Result<u32, String> {
        if let Some(l) = &self.link {
            l.measure(); // a connection that has come up since the last read
        }
        self.next(p0)?;
        let number = self.window;
        self.held.insert(seat, p0);
        self.read = Some(Sending { number, seat, p0, end: p0 + tokens.len(), parts: 1 });
        self.out.push((number, 1, tokens.len().min(TAP_ROWS), Instant::now()));
        self.post(seat, &Message::Bulk(encode(number, 0, tokens, &ReadOut::default(), [].into_iter())))?;
        self.request(seat, [SOON, number, 1, p0 as u32, 0, 0])?;
        Ok(number)
    }

    /// Send what a block of the read `number` left for the layers there. The block with the last row ends the read.
    pub fn part(&mut self, number: u32, o: &ReadOut) -> Result<(), String> {
        let r = self.read.as_ref().filter(|r| r.number == number).ok_or(LOST)?;
        let (seat, p0, first, end) = (r.seat, r.p0, r.parts, r.end);
        let parts = first + self.parts(seat, number, first, o)?;
        self.read.iter_mut().for_each(|r| r.parts = parts);
        if !o.h.is_empty() && o.from + o.h.rows() == end {
            // the worker starts now: until its answer is here nobody knows where its conversation stands
            self.held.insert(seat, 0);
            if let Some(o) = self.out.iter_mut().find(|o| o.0 == number) {
                o.3 = Instant::now(); // the worker's time counts from here
            }
            self.request(seat, [READ, number, parts, p0 as u32, 0, 0])?;
        }
        Ok(())
    }

    /// The messages from number `first` on with what a block has left: one for what is not rows, then the pieces of the rows, several at once. Returns how many.
    fn parts(&mut self, seat: usize, number: u32, first: u32, o: &ReadOut) -> Result<u32, String> {
        let (pieces, rest) = (o.h.pieces().len(), !o.sources.is_empty() || !o.points.is_empty() || o.h.is_empty());
        let all = pieces + rest as usize;
        let link = self.link.as_ref().ok_or(LOST)?;
        let next = AtomicUsize::new(0);
        let send = || loop {
            let i = next.fetch_add(1, SeqCst);
            let b = match i.checked_sub(rest as usize) {
                _ if i >= all => return Ok(()),
                None => encode(number, first, &[], o, o.sources.iter().map(|s| s.view())),
                Some(p) => encode_rows(number, first + i as u32, o, p),
            };
            link.send_bulk(seat as u32, b).map_err(|e| e.to_string())?;
        };
        let sent: Result<(), String> = std::thread::scope(|s| {
            let others: Vec<_> = (1..CONNECTIONS.min(all)).map(|_| s.spawn(send)).collect();
            others.into_iter().fold(send(), |a, t| a.and(t.join().unwrap_or_else(|_| Err("a sending thread has ended".into()))))
        });
        sent.map_err(|e| self.fail(e))?;
        Ok(all as u32)
    }

    /// Send a read of whole texts, which begin at `starts`, and what all its rows left here. Returns its number and how many messages that were, for [`Remote::whole_begins`]. The worker may be busy with
    /// the one before.
    pub fn whole(&mut self, tokens: &[u32], starts: &[usize], o: &ReadOut) -> Result<(u32, u32), String> {
        self.next(0)?;
        let number = self.window;
        let all: Vec<u32> = tokens.iter().copied().chain(starts.iter().map(|&s| s as u32)).collect();
        self.post(0, &Message::Bulk(encode(number, 0, &all, &ReadOut::default(), [].into_iter())))?;
        Ok((number, 1 + self.parts(0, number, 1, o)?))
    }

    /// The worker has answered the one before: it can begin with this one, of `rows` rows.
    pub fn whole_begins(&mut self, (number, parts): (u32, u32), texts: usize, rows: usize) -> Result<(), String> {
        self.held.insert(0, 0);
        self.left = Some((number, Taken::new(rows)?, rows));
        self.out.push((number, 1, rows.min(TAP_ROWS), Instant::now()));
        self.request(0, [WHOLE, number, parts, 0, texts as u32, 0])
    }

    /// What all rows of it left behind the last layer.
    pub fn whole_ends(&mut self, number: u32, cancel: &AtomicBool) -> Result<Taken, String> {
        self.recv(number, cancel)?;
        while self.left.as_ref().is_some_and(|l| l.2 > 0) {
            let m = wait(self.link.as_ref().ok_or(LOST)?, self.opts.timeout, Some(cancel)).map_err(|e| self.fail(e))?;
            self.take(m)?;
        }
        self.left.take().filter(|l| l.0 == number).map(|l| l.1).ok_or_else(|| LOST.into())
    }

    /// Take what has come: while nobody reads it, the worker can send only so much.
    pub fn look(&mut self) -> Result<(), String> {
        while let Some(m) = self.link.as_ref().and_then(|l| l.try_recv()) {
            self.take(m)?;
        }
        Ok(())
    }

    /// End the read `number` behind its first `rows` positions, of which all parts are sent: the conversation stands there then, without
    /// window rows.
    pub fn cut_read(&mut self, number: u32, seat: usize, p0: usize, rows: usize) -> Result<(), String> {
        let parts = self.read.take_if(|r| r.number == number).ok_or(LOST)?.parts;
        self.forget(number);
        self.request(seat, [LOAD, number, parts, p0 as u32, rows as u32, 0])?;
        self.held.insert(seat, p0 + rows);
        Ok(())
    }

    /// Ask for the compressed rows of the positions `rows` and, unless `pos` is 0, the window rows of the state there. The answer comes
    /// with [`Remote::saved`].
    pub fn save(&mut self, seat: usize, rows: Range<usize>, pos: usize) -> Result<u32, String> {
        self.next(rows.end.max(pos))?;
        let number = self.window;
        self.out.push((number, 0, 0, Instant::now()));
        self.request(seat, [SAVE, number, 0, rows.start as u32, rows.end as u32, pos as u32])?;
        Ok(number)
    }

    /// The window rows and compressed rows that a SAVE asked for. Nothing cancels this wait: the engine cannot go on without the answer,
    /// and it takes some milliseconds.
    pub fn saved(&mut self, number: u32) -> Result<(Vec<u8>, Vec<SourceBytes>), String> {
        match self.answer(number, &AtomicBool::new(false))?.map_err(|e| format!("worker {}: {e}", self.address()))? {
            Answer::State(window, sources) => Ok((window, sources)),
            Answer::Rows(..) => Err(self.fail("rows instead of a state".into())),
        }
    }

    /// Put a conversation behind its first `keep` positions and `tokens`; a lost connection is made again. If the worker refuses, the
    /// next request for the seat says so.
    pub fn load(&mut self, seat: usize, keep: usize, tokens: &[u32], sources: &[SourceRef], window: &[u8]) -> Result<(), String> {
        self.next(keep)?;
        let number = self.window;
        let state = ReadOut { points: vec![(keep + tokens.len(), window.to_vec())], ..Default::default() };
        self.post(seat, &Message::Bulk(encode(number, 0, tokens, &state, [].into_iter())))?;
        for (i, s) in sources.iter().enumerate() {
            self.post(seat, &Message::Bulk(encode(number, 1 + i as u32, &[], &ReadOut::default(), [*s].into_iter())))?;
        }
        self.request(seat, [LOAD, number, 1 + sources.len() as u32, keep as u32, 0, 0])?;
        self.stands(seat, keep + tokens.len());
        Ok(())
    }

    /// Where a request puts a conversation. If it gave up a read, the read's answer says nothing about that any more.
    fn stands(&mut self, seat: usize, pos: usize) {
        self.read.take_if(|s| s.seat == seat);
        self.held.insert(seat, pos);
    }

    /// Send a window; returns its number for [`Remote::recv`].
    pub fn send(&mut self, r: Rows, h: &[f32], pre: &[f32]) -> Result<u32, String> {
        self.next(r.p0)?;
        let run = RunRef { window: self.window, spec: false, p0: r.p0 as u32, tokens: r.tokens, fmt: self.opts.fmt, vals_per_row: (HC * D) as u32, rows: h, pre_per_row: HC as u32, pre };
        self.out.push((self.window, r.tokens.len(), r.tokens.len(), Instant::now()));
        let r2 = self.link.as_ref().ok_or(LOST)?.send_run(r.seat as u32, &run);
        r2.map_err(|e| self.fail(e.to_string()))?;
        self.stands(r.seat, r.p0 + r.tokens.len());
        Ok(self.window)
    }

    /// The answer of a window will not be asked for.
    pub fn forget(&mut self, window: u32) {
        self.out.retain(|o| o.0 != window);
        self.early.retain(|e| e.0 != window);
    }

    /// Is the answer of a window here?
    pub fn ready(&mut self, window: u32) -> bool {
        while let Some(m) = self.link.as_ref().and_then(|l| l.try_recv()) {
            if self.take(m).is_err() {
                return true; // recv() says what is wrong
            }
        }
        self.link.is_none() || self.early.iter().any(|e| e.0 == window)
    }

    /// Wait a little for the answer to request `number`. True: [`Remote::recv`] has it, or it knows what is wrong. `since`: when the worker
    /// got the request.
    pub fn comes(&mut self, number: u32, wait: Duration, since: Instant, cancel: &AtomicBool) -> bool {
        let t0 = Instant::now();
        loop {
            if !self.link.as_ref().is_some_and(connected) || self.ready(number) || cancel.load(SeqCst) || since.elapsed() > self.opts.timeout {
                return true;
            }
            if t0.elapsed() >= wait {
                return false;
            }
            // (a wait with a timeout takes 15 ms here, however short it is to be)
            std::thread::sleep(Duration::from_micros(300));
        }
    }

    /// Keep an answer that somebody will ask for.
    fn take(&mut self, m: Incoming) -> Result<(), String> {
        if let (Message::Bulk(b), Some((number, to, missing))) = (&m.message, &mut self.left) {
            if is_left(b) == Some(*number) {
                let n = place_left(b, to);
                *missing = missing.saturating_sub(*n.as_ref().unwrap_or(&0));
                return n.map(|_| ()).map_err(|e| self.fail(e));
            }
        }
        let (w, r) = match m.message {
            Message::RunOk(r) => (r.window, Ok(Answer::Rows(r, m.at))),
            Message::Bulk(b) => match decode(&b) {
                Ok(l) => (l.number, Ok(Answer::State(l.out.points.into_iter().flat_map(|p| p.1).collect(), l.out.sources))),
                Err(e) => return Err(self.fail(e)),
            },
            Message::Control(b) if b.first() == Some(&ERR) && b.len() >= 9 => {
                let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
                let pos = word(5) as usize;
                self.held.entry(m.conv as usize).and_modify(|h| *h = (*h).min(pos));
                if let Some(s) = self.read.as_mut().filter(|s| s.number == word(1)) {
                    s.end = pos;
                }
                (word(1), Err(String::from_utf8_lossy(&b[9..]).into_owned()))
            }
            _ => return Err(self.fail("unexpected message".into())),
        };
        if let Some(s) = self.read.take_if(|s| s.number == w) {
            self.held.insert(s.seat, s.end);
        }
        if self.out.iter().any(|o| o.0 == w) {
            self.early.push((w, r));
        }
        Ok(())
    }

    /// Wait for what the worker says to request `number`. `cancel` ends the wait with [`CANCELLED`].
    fn answer(&mut self, number: u32, cancel: &AtomicBool) -> Result<Result<Answer, String>, String> {
        if !self.out.iter().any(|o| o.0 == number) {
            return Err(LOST.into());
        }
        loop {
            if let Some(i) = self.early.iter().position(|e| e.0 == number) {
                self.out.retain(|o| o.0 != number);
                return Ok(self.early.swap_remove(i).1);
            }
            match wait(self.link.as_ref().unwrap(), self.opts.timeout, Some(cancel)) {
                Ok(m) => self.take(m)?,
                Err(e) if e == CANCELLED => {
                    self.forget(number);
                    return Err(e);
                }
                Err(e) => return Err(self.fail(e)),
            }
        }
    }

    /// Wait for the answer of a window or read. `cancel` ends the wait with [`CANCELLED`].
    pub fn recv(&mut self, window: u32, cancel: &AtomicBool) -> Result<WindowOut, String> {
        let &(_, x, t, sent) = self.out.iter().find(|o| o.0 == window).ok_or(LOST)?;
        let Answer::Rows(mut r, at) = self.answer(window, cancel)?.map_err(|e| format!("worker {}: {e}", self.address()))? else {
            return Err(self.fail("a state instead of rows".into()));
        };
        if r.rows.len() != x * D || r.taps.len() != t * TAPS * D || r.more.len() != WORK + 2 {
            return Err(self.fail("answer of the wrong size".into()));
        }
        let mut us = || r.more.pop().unwrap() as f64;
        let (worker_us, queue_us) = (us(), us());
        let work = Work::unpack(&r.more);
        let link_us = at.duration_since(sent).as_secs_f64() * 1e6 - worker_us - queue_us;
        self.times.push(WindowTime { link_us, queue_us, worker_us, late_us: at.elapsed().as_secs_f64() * 1e6, work });
        let taps = std::array::from_fn(|k| r.taps[k * t * D..(k + 1) * t * D].to_vec());
        Ok(WindowOut { x: r.rows, taps, ..Default::default() })
    }
}

impl Drop for Remote {
    fn drop(&mut self) {
        if let Some(l) = self.link.take().filter(connected) {
            l.close();
        }
    }
}

/// What the worker runs.
pub trait Backend {
    /// The next rows of a seat; `r.p0` below its position first takes back what stands from there on. After an error the seat stands
    /// at `r.p0`.
    fn run(&mut self, r: Rows, h: &[f32], pre: &[f32]) -> Result<WindowOut, String>;
    /// A read of `tokens` at `p0` (taken back to as above) will come, whose rows the layers before are making: do what can be done without them. True: that is done, and
    /// [`Backend::read`] follows for the same read, or [`Backend::read_stop`]. Until then, other seats may have windows, saves and loads.
    fn read_soon(&mut self, _seat: usize, _p0: usize, _tokens: &[u32]) -> Result<bool, String> {
        Ok(false)
    }
    /// Bulk read: `tokens` at `p0` (taken back to as above), of which the layers before left `o`. Returns the last row's output and the
    /// taps of the last [`TAP_ROWS`] rows. None: [`Backend::read_on`] goes on with it; until it is over, other seats may have windows,
    /// saves and loads, but no other read.
    fn read(&mut self, seat: usize, p0: usize, tokens: &[u32], o: ReadOut) -> Result<Option<WindowOut>, String>;
    /// Go on for a moment with the read.
    fn read_on(&mut self) -> Result<Option<WindowOut>, String> {
        Err("no read is under way".into())
    }
    /// As [`Backend::read`] at position 0, for `tokens` that are several texts, which begin at `starts`: each for itself, every row through every layer. When it is over, [`Backend::left`] has what all
    /// rows left.
    fn whole(&mut self, _seat: usize, _tokens: &[u32], _starts: &[usize], _o: ReadOut) -> Result<Option<WindowOut>, String> {
        Err("no reads of whole texts here".into())
    }
    fn left(&mut self) -> Option<Arc<Taken>> {
        None
    }
    /// Nobody wants the read any more, or the one that was to come. Its seat stands where it stood before, or it is empty.
    fn read_stop(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Window rows of the state at `pos` (none if it is 0) and compressed rows of the positions `rows`.
    fn save(&mut self, seat: usize, rows: Range<usize>, pos: usize) -> Result<(Vec<u8>, Vec<SourceBytes>), String>;
    /// Behind its first `keep` positions a seat holds `tokens` now, with these compressed and window rows.
    fn load(&mut self, seat: usize, keep: usize, tokens: &[u32], sources: &[SourceBytes], window: &[u8]) -> Result<(), String>;
    /// Positions a seat holds.
    fn pos(&self, seat: usize) -> usize;
    /// Shortcuts of the windows from now on.
    fn set_sub(&mut self, s: Sub);
    /// What was done since the last call.
    fn take_work(&mut self) -> Work {
        Work::default()
    }
    /// The answer is on its way: do what could wait.
    fn rest(&mut self) {}
    /// Does [`Backend::run`] do that for the window before it, while its own work is under way?
    fn rests_late(&self) -> bool {
        false
    }
    /// Empty every seat.
    fn reset(&mut self);
}

fn take_back(stages: &mut [crate::Stage], seat: usize, p0: usize) -> Result<(), String> {
    stages.iter_mut().filter(|s| seat < s.seats() && p0 < s.pos(seat)).try_for_each(|s| s.truncate(seat, p0))
}

/// The same for a read, which has to begin at `p0`.
fn read_at(stages: &mut [crate::Stage], seat: usize, p0: usize) -> Result<(), String> {
    take_back(stages, seat, p0)?;
    if stages.iter().any(|s| seat >= s.seats() || s.pos(seat) != p0) {
        return Err(format!("read at position {p0}: the worker's conversation {seat} does not stand there"));
    }
    Ok(())
}

fn last_rows(o: ReadOut) -> WindowOut {
    WindowOut { x: o.x, taps: o.taps, ..Default::default() }
}

impl Backend for Vec<crate::Stage> {
    fn run(&mut self, r: Rows, h: &[f32], pre: &[f32]) -> Result<WindowOut, String> {
        take_back(self, r.seat, r.p0)?;
        crate::run_stages(self, r, h, pre, &mut || {})
    }
    fn read_soon(&mut self, seat: usize, p0: usize, tokens: &[u32]) -> Result<bool, String> {
        read_at(self, seat, p0)?;
        read_soon(self, seat, tokens)
    }
    fn read(&mut self, seat: usize, p0: usize, tokens: &[u32], o: ReadOut) -> Result<Option<WindowOut>, String> {
        read_at(self, seat, p0)?;
        read_rest(self, seat, tokens, o).map(|o| o.map(last_rows))
    }
    fn read_on(&mut self) -> Result<Option<WindowOut>, String> {
        rest_on(self).map(|o| o.map(last_rows))
    }
    fn whole(&mut self, seat: usize, tokens: &[u32], starts: &[usize], o: ReadOut) -> Result<Option<WindowOut>, String> {
        read_at(self, seat, 0)?;
        self.iter_mut().for_each(|s| s.texts = starts.to_vec());
        read_rest(self, seat, tokens, o).map(|o| o.map(last_rows))
    }
    fn left(&mut self) -> Option<Arc<Taken>> {
        self.last_mut().and_then(|s| s.left.take())
    }
    fn read_stop(&mut self) -> Result<(), String> {
        self.iter_mut().try_for_each(|s| s.read_end(false))
    }
    fn save(&mut self, seat: usize, rows: Range<usize>, pos: usize) -> Result<(Vec<u8>, Vec<SourceBytes>), String> {
        if self.iter().any(|s| seat >= s.seats() || s.pos(seat) < rows.end.max(pos)) {
            return Err(format!("no positions up to {} in conversation {seat}", rows.end.max(pos)));
        }
        let (mut window, mut sources) = (Vec::new(), Vec::new());
        for s in self.iter() {
            if pos > 0 {
                window.extend(s.window_rows(seat, pos)?);
            }
            sources.extend(s.rows(seat, rows.clone())?);
        }
        Ok((window, sources))
    }
    fn load(&mut self, seat: usize, keep: usize, tokens: &[u32], sources: &[SourceBytes], window: &[u8]) -> Result<(), String> {
        let n = self.iter().map(|s| s.layers().len()).sum::<usize>().max(1);
        let mut each = window.chunks((window.len() / n).max(1));
        let r = self.iter_mut().try_for_each(|s| {
            sources.iter().try_for_each(|x| s.put_source(seat, x.view()))?;
            let w: Vec<u8> = each.by_ref().take(s.layers().len()).flatten().copied().collect();
            s.restore(seat, keep, tokens, &w)
        });
        if r.is_err() {
            self.iter_mut().filter(|s| seat < s.seats()).try_for_each(|s| s.truncate(seat, 0))?;
        }
        r
    }
    fn pos(&self, seat: usize) -> usize {
        self.iter().filter(|s| seat < s.seats()).map(|s| s.pos(seat)).min().unwrap_or(0)
    }
    fn set_sub(&mut self, s: Sub) {
        self.iter_mut().for_each(|x| x.set_sub(s));
    }
    fn take_work(&mut self) -> Work {
        let mut w = Work::default();
        self.iter_mut().for_each(|s| w.add(&Work { stages: std::mem::take(&mut s.times), cache: s.take_cache_stats() }));
        w
    }
    fn rest(&mut self) {
        self.iter_mut().for_each(|s| s.rest());
    }
    fn rests_late(&self) -> bool {
        self.iter().all(|s| s.late)
    }
    fn reset(&mut self) {
        self.iter_mut().for_each(|s| s.reset());
    }
}

/// Serve one engine after another until `stop` is set.
pub fn serve(listener: &Listener, b: &mut dyn Backend, stop: &AtomicBool, log: &mut dyn FnMut(&str)) {
    while !stop.load(SeqCst) {
        let Ok(link) = listener.accept(Duration::from_millis(200)) else { continue };
        log("engine connected");
        b.reset();
        b.set_sub(Sub::default());
        let why = session(&link, b, stop);
        log(&format!("engine gone: {why}"));
    }
}

/// Answer a RUN or a READ. The taps are for the drafter alone: rounding them changes no reply.
fn reply(link: &Link, m: &Incoming, window: u32, o: &WindowOut, fmt: RowFmt, work: Work, t0: Instant) -> Result<u64, LinkError> {
    let mut more = [0f32; WORK + 2];
    more[..WORK].copy_from_slice(&work.pack());
    more[WORK] = (t0.duration_since(m.at).as_secs_f64() * 1e6) as f32;
    more[WORK + 1] = (t0.elapsed().as_secs_f64() * 1e6) as f32;
    link.reply_run(m, &RunOkRef { window, fmt, vals_per_row: D as u32, rows: &o.x, tap_fmt: RowFmt::F16, taps: &o.taps.each_ref().map(|t| &t[..]), more: &more })
}

/// What all rows of a WHOLE left, over several connections at once.
fn send_left(link: &Link, conv: u32, number: u32, l: &Taken) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let send = || loop {
        let a = next.fetch_add(PIECE, SeqCst);
        if a >= l.rows() {
            return Ok(());
        }
        link.send_bulk(conv, encode_left(number, l, a..l.rows().min(a + PIECE))).map_err(|e| e.to_string())?;
    };
    std::thread::scope(|s| {
        let others: Vec<_> = (1..CONNECTIONS).map(|_| s.spawn(send)).collect();
        others.into_iter().fold(send(), |a, t| a.and(t.join().unwrap_or_else(|_| Err("a sending thread has ended".into()))))
    })
}

/// How a read shares the worker's time with windows. After a step of the read, windows go first for a fifth of the time that it took, if there are any, and one of them in any case. Then
/// it is the read's turn, though windows may wait: the engine sends them without a pause, guessed ones among them, when it has nothing left to read itself. (What comes here of a
/// read are its last 2,688 rows at most: a second of work.)
#[derive(Default)]
struct Turns {
    owed: Duration,
    last: Option<Instant>,
    /// Windows since its last step.
    windows: u32,
}

impl Turns {
    /// Windows that come so soon after each other belong to replies that are being written.
    const SOON: Duration = Duration::from_millis(100);

    /// A read whose layers can run at once has the first turn: windows had all the time until now.
    fn first(&mut self) {
        (self.owed, self.windows) = (Duration::ZERO, 1);
    }
    fn step(&mut self, took: Duration) {
        self.owed = if self.last.is_some_and(|t| t.elapsed() < Turns::SOON + took) { took / 5 } else { Duration::ZERO };
        self.windows = 0;
    }
    /// Is it the read's turn, whatever waits?
    fn over(&self) -> bool {
        self.windows > 0 && self.owed.is_zero()
    }
    fn window(&mut self, took: Duration) {
        self.last = Some(Instant::now());
        self.owed = self.owed.saturating_sub(took);
        self.windows += 1;
    }
}

fn session(link: &Link, b: &mut dyn Backend, stop: &AtomicBool) -> String {
    let why = requests(link, b, stop);
    // a read may be under way that nobody will ask for
    match b.read_stop() {
        Ok(()) => why,
        Err(e) => format!("{why}; {e}"),
    }
}

/// What a message asks for; None: it is no request.
fn asked(m: &Incoming) -> Option<[u32; 6]> {
    match &m.message {
        Message::Run(r) => Some([RUN, r.window, 0, r.p0, 0, 0]),
        Message::Control(b) => words(b).filter(|r| [READ, SAVE, LOAD, SUB, SOON, WHOLE].contains(&r[0])),
        _ => None,
    }
}

fn requests(link: &Link, b: &mut dyn Backend, stop: &AtomicBool) -> String {
    let mut have = Loads::new();
    let mut requests: VecDeque<(Incoming, [u32; 6])> = VecDeque::new();
    // a message that was taken from the link to see whether a window waits
    let mut next: Option<Incoming> = None;
    // the read that the backend has made ready for, by conversation and number, and since when
    let mut soon: Option<(u32, u32, Instant)> = None;
    // the read that goes on between other requests: what it is to be answered to, its number, since when
    let mut going: Option<(Incoming, u32, Instant)> = None;
    let mut turns = Turns::default();
    // why a LOAD failed, until the next request of the conversation
    let mut refused: HashMap<u32, String> = HashMap::new();
    loop {
        let here = |m: &Incoming, r: &[u32; 6]| have.get(&(m.conv, r[1])).map_or(0, |l| l.len()) >= r[2] as usize;
        let turn = going.is_some() && turns.over();
        let Some((m, [kind, number, _, x, y, z])) = requests.pop_front_if(|(m, r)| !turn && here(m, r)) else {
            let m = if let Some(m) = next.take() {
                m
            } else if let Some((to, number, t0)) = &going {
                let t = Instant::now();
                match if turn { Err(LinkError::Timeout) } else { link.recv_timeout(turns.owed) } {
                    Ok(m) => m,
                    Err(LinkError::Timeout) => {
                        let r = b.read_on();
                        turns.step(t.elapsed().saturating_sub(turns.owed));
                        let (to, number, t0) = match r {
                            Ok(None) => continue,
                            _ => (to, *number, *t0),
                        };
                        crate::log(|| format!("READ {number}: done"));
                        let left = b.left().filter(|_| r.is_ok());
                        let sent = match r {
                            Ok(o) => reply(link, to, number, &o.unwrap_or_default(), RowFmt::F32, b.take_work(), t0),
                            Err(e) => link.reply(to, &error(number, b.pos(to.conv as usize), e)),
                        };
                        if let Some(Err(e)) = left.map(|l| send_left(link, to.conv, number, &l)) {
                            return format!("reply failed: {e}");
                        }
                        if let Err(e) = sent {
                            return format!("reply failed: {e}");
                        }
                        going = None;
                        b.rest();
                        continue;
                    }
                    Err(e) => return format!("connection lost ({e})"),
                }
            } else {
                match wait(link, Duration::MAX, Some(stop)) {
                    Ok(m) => m,
                    Err(e) => return e,
                }
            };
            match (asked(&m), &m.message) {
                (Some(r), _) => requests.push_back((m, r)),
                (None, Message::Bulk(b)) => match decode(b) {
                    Ok(l) => have.entry((m.conv, l.number)).or_default().push(l),
                    Err(e) => return e,
                },
                _ => return "unknown request".into(),
            }
            continue;
        };
        if kind == SUB {
            b.set_sub(Sub { rho: f32::from_bits(x), skip: f32::from_bits(y), read: f32::from_bits(z), bytes: number & 1 != 0, once: number & 2 != 0 });
            continue;
        }
        // The engine reads one text at a time and leaves its conversation alone meanwhile: else it has given up the read that is under way, or the one that was to come
        let ready = soon.take_if(|s| kind == READ && (s.0, s.1) == (m.conv, number));
        let over = |conv: u32| kind == READ || kind == SOON || conv == m.conv;
        if let Some(old) = going.take_if(|g| over(g.0.conv)).map(|g| g.1).or_else(|| soon.take_if(|s| over(s.0)).map(|s| s.1)) {
            crate::log(|| format!("READ {old}: given up"));
            if let Err(e) = b.read_stop() {
                return e;
            }
        }
        if kind == SOON {
            let t = Instant::now();
            // the tokens; they stay for the read itself, which will say what is wrong with them
            let tokens = have.get(&(m.conv, number)).and_then(|l| l.iter().find(|p| p.part == 0)).map(|p| &p.tokens[..]);
            let r = tokens.map_or(Ok(false), |t| b.read_soon(m.conv as usize, x as usize, t));
            soon = matches!(r, Ok(true)).then(|| (m.conv, number, Instant::now()));
            crate::log(|| {
                let how = r.map_or_else(|e| format!("nothing done yet: {e}"), |r| if r { "made ready" } else { "nothing done yet" }.into());
                format!("READ {number}: {} tokens to come, {how}, {:.3} ms", tokens.map_or(0, |t| t.len()), t.elapsed().as_secs_f64() * 1e3)
            });
            continue;
        }
        let given = collect(&mut have, m.conv, number);
        if kind == READ {
            let since = ready.map_or("not made ready".into(), |s| format!("ready since {:.1} ms", s.2.elapsed().as_secs_f64() * 1e3));
            crate::log(|| format!("READ {number}: all parts here, {} rows, {since}", given.out.pre.len() / HC));
        }
        let (seat, x, y, z, t0) = (m.conv as usize, x as usize, y as usize, z as usize, Instant::now());
        let sent = match (&m.message, kind) {
            (Message::Run(r), _) => {
                let t = r.tokens.len();
                if t > ds_cuda::layer::TMAX || r.rows.len() != t * HC * D || r.pre.len() != t * HC {
                    Err(format!("RUN: T = {t} with {} stream values", r.rows.len()))
                } else {
                    crate::log(|| format!("RUN {number}: {t} rows, here for {:.3} ms", m.at.elapsed().as_secs_f64() * 1e3));
                    b.run(Rows { seat, p0: x, tokens: &r.tokens }, &r.rows, &r.pre).map(|o| {
                        crate::log(|| format!("RUN {number}: run"));
                        let r = reply(link, &m, number, &o, r.fmt, b.take_work(), t0);
                        crate::log(|| format!("RUN {number}: answered"));
                        r
                    })
                }
            }
            (_, READ | WHOLE) => {
                let r = if kind == WHOLE {
                    let (tokens, starts) = given.tokens.split_at(given.tokens.len().saturating_sub(y));
                    b.whole(seat, tokens, &starts.iter().map(|&s| s as usize).collect::<Vec<_>>(), given.out)
                } else {
                    b.read(seat, x, &given.tokens, given.out)
                };
                if let Ok(None) = r {
                    going = Some((m, number, t0));
                    if ready.is_some() { turns.first() } else { turns.step(t0.elapsed()) }
                    continue;
                }
                if let Some(Err(e)) = b.left().filter(|_| r.is_ok()).map(|l| send_left(link, m.conv, number, &l)) {
                    return format!("reply failed: {e}");
                }
                r.map(|o| reply(link, &m, number, &o.unwrap_or_default(), RowFmt::F32, b.take_work(), t0))
            }
            (_, SAVE) => b.save(seat, x..y, z).map(|(window, sources)| {
                let state = ReadOut { points: vec![(z, window)], ..Default::default() };
                link.reply(&m, &Message::Bulk(encode(number, 0, &[], &state, sources.iter().map(|s| s.view()))))
            }),
            _ => {
                refused.remove(&m.conv);
                let window = given.out.points.first().map_or(&[][..], |p| &p.1);
                let tokens = if y > 0 { given.tokens.get(..y).unwrap_or(&[]) } else { &given.tokens[..] };
                if let Err(e) = b.load(seat, x, tokens, &given.out.sources, window) {
                    refused.insert(m.conv, e);
                }
                continue;
            }
        };
        let sent = sent.unwrap_or_else(|e| {
            let e = refused.remove(&m.conv).map_or(e.clone(), |w| format!("{e} (its saved state was refused: {w})"));
            link.reply(&m, &error(number, b.pos(seat), e))
        });
        if kind == READ {
            crate::log(|| format!("READ {number}: done"));
        }
        if let Err(e) = sent {
            return format!("reply failed: {e}");
        }
        // If the next window is here, it does the rest of this one while its graph runs, unless it is the read's turn now
        let mut took = t0.elapsed();
        let late = b.rests_late() && !(going.is_some() && turns.owed <= took) && {
            if requests.is_empty() {
                next = link.try_recv(); // (requests come first)
            }
            requests.front().map(|r| r.1).or_else(|| next.as_ref().and_then(asked)).is_some_and(|r| r[0] == RUN)
        };
        if !late {
            b.rest();
            crate::log(|| format!("RUN {number}: rested"));
            took = t0.elapsed();
        }
        turns.window(took);
    }
}

fn error(window: u32, pos: usize, e: String) -> Message {
    let mut b = vec![ERR];
    b.extend_from_slice(&window.to_le_bytes());
    b.extend_from_slice(&(pos as u32).to_le_bytes());
    b.extend_from_slice(e.as_bytes());
    Message::Control(b)
}

#[cfg(test)]
mod tests {
    //! The protocol without a GPU: a backend that counts positions and answers with values made from its input.
    use super::*;
    use crate::rows::Streams;
    use ds_state::keep::Files;
    use std::sync::Arc;

    #[derive(Default)]
    struct Fake {
        pos: [usize; 2],
        /// Positions of windows that take 1.5 s, once each.
        slow: Vec<usize>,
        /// Every window takes so long.
        each: Duration,
        sub: Sub,
        /// Steps of a read, 5 ms each, and the read that is under way: its seat, the steps left, its result.
        steps: usize,
        going: Option<(usize, usize, WindowOut)>,
        stopped: Arc<AtomicUsize>,
        /// Can it make ready for a read before its rows are there? The one that it is ready for: seat, position and tokens.
        early: bool,
        ready: Option<(usize, usize, Vec<u32>)>,
        /// How often it has made ready, a read has followed, and none has.
        soon: Arc<[AtomicUsize; 3]>,
        /// Does a window do the rest of the one before it? How often it has, and how often [`Backend::rest`] has.
        late: bool,
        due: bool,
        rests: Arc<[AtomicUsize; 2]>,
        /// What the rows of whole texts leave.
        left: Option<Arc<Taken>>,
    }

    impl Fake {
        /// Something else than a window begins, in a seat if not None.
        fn other(&self, seat: Option<usize>) {
            assert!(!self.due, "the last window has not been seen to");
            assert!(seat.is_none() || self.ready.as_ref().map(|r| r.0) != seat, "the seat is ready for a read");
        }
    }

    impl Backend for Fake {
        fn run(&mut self, r: Rows, h: &[f32], pre: &[f32]) -> Result<WindowOut, String> {
            self.rests[0].fetch_add(std::mem::replace(&mut self.due, true) as usize, SeqCst);
            self.ready.iter().for_each(|x| assert_ne!(x.0, r.seat, "a window in the seat of a read that is to come"));
            if r.p0 > self.pos[r.seat] {
                return Err(format!("at {}, holds {}", r.p0, self.pos[r.seat]));
            }
            assert!(self.going.as_ref().is_none_or(|g| g.0 != r.seat), "a window in the seat of a read");
            if let Some(i) = self.slow.iter().position(|&p| p == r.p0) {
                self.slow.remove(i);
                std::thread::sleep(Duration::from_millis(1500));
            }
            let t = Instant::now();
            while t.elapsed() < self.each {
                std::hint::spin_loop();
            }
            let t = r.tokens.len();
            self.pos[r.seat] = r.p0 + t;
            let x: Vec<f32> = h.chunks(HC * D).flat_map(|c| c[..D].iter().map(|v| v + r.p0 as f32)).collect();
            Ok(WindowOut { x, taps: std::array::from_fn(|k| vec![pre[0] + k as f32 + self.sub.rho - self.sub.skip + self.sub.read + 0.5 * self.sub.bytes as u8 as f32 + self.sub.once as u8 as f32; t * D]), ..Default::default() })
        }
        fn read_soon(&mut self, seat: usize, p0: usize, tokens: &[u32]) -> Result<bool, String> {
            self.other(None);
            assert!(self.going.is_none() && self.ready.is_none(), "two reads at a time");
            if p0 > self.pos[seat] {
                return Err("it will say so itself".into());
            }
            if self.early {
                self.pos[seat] = p0;
                self.ready = Some((seat, p0, tokens.to_vec()));
                self.soon[0].fetch_add(1, SeqCst);
            }
            Ok(self.early)
        }
        fn read(&mut self, seat: usize, p0: usize, tokens: &[u32], o: ReadOut) -> Result<Option<WindowOut>, String> {
            self.other(None);
            assert!(self.going.is_none(), "two reads at a time");
            if let Some(r) = self.ready.take() {
                assert!(r == (seat, p0, tokens.to_vec()), "ready for {} tokens at {} in seat {}, not for this read", r.2.len(), r.1, r.0);
                self.soon[1].fetch_add(1, SeqCst);
            }
            if p0 > self.pos[seat] {
                return Err(format!("at {p0}, holds {}", self.pos[seat]));
            }
            self.pos[seat] = p0 + tokens.len();
            assert_eq!(o.from + o.pre.len() / HC, self.pos[seat]);
            // the streams, and what the compressed rows and the choice add up to
            let extra = o.sources.iter().map(|s| (s.layer + s.first + s.rows.len() + s.keys.iter().map(|&k| k as usize).sum::<usize>()) as f32).sum::<f32>() + o.choice.idx.iter().sum::<i32>() as f32;
            let t = tokens.len().min(TAP_ROWS);
            let out = WindowOut { x: { let h = o.h.to_f32(); h[h.len() - D..].iter().map(|v| v + extra).collect() }, taps: std::array::from_fn(|k| vec![k as f32; t * D]), ..Default::default() };
            if self.steps == 0 {
                return Ok(Some(out));
            }
            self.going = Some((seat, self.steps, out));
            Ok(None)
        }
        fn read_on(&mut self) -> Result<Option<WindowOut>, String> {
            self.other(None);
            std::thread::sleep(Duration::from_millis(5));
            let g = self.going.as_mut().ok_or("no read")?;
            g.1 -= 1;
            Ok(if g.1 == 0 { self.going.take().map(|g| g.2) } else { None })
        }
        /// The taps of a row are its token, its position in its text and the texts before it; what goes to the norm is its stream, and the first row has a scale.
        fn whole(&mut self, seat: usize, tokens: &[u32], starts: &[usize], o: ReadOut) -> Result<Option<WindowOut>, String> {
            let h = o.h.to_f32();
            let left = Taken::new(tokens.len())?;
            for r in 0..tokens.len() {
                let text = starts.partition_point(|&s| s <= r) - 1;
                for (k, v) in [tokens[r] as f32, (r - starts[text]) as f32, text as f32, h[r * HC * D]].into_iter().enumerate() {
                    let (to, scale) = left.at(k, r);
                    // SAFETY: a row of memory that nobody else has.
                    unsafe {
                        std::slice::from_raw_parts_mut(to, D).fill(ds_link::rows::f32_to_f16(v));
                        *scale = if r == 0 { 4.0 } else { 1.0 };
                    }
                }
            }
            self.left = Some(Arc::new(left));
            self.pos[seat] = 0;
            self.read(seat, 0, tokens, o)
        }
        fn left(&mut self) -> Option<Arc<Taken>> {
            self.left.take()
        }
        fn read_stop(&mut self) -> Result<(), String> {
            self.stopped.fetch_add(self.going.take().is_some() as usize, SeqCst);
            self.soon[2].fetch_add(self.ready.take().is_some() as usize, SeqCst);
            Ok(())
        }
        fn save(&mut self, seat: usize, rows: Range<usize>, pos: usize) -> Result<(Vec<u8>, Vec<SourceBytes>), String> {
            self.other(Some(seat));
            if rows.end > self.pos[seat] {
                return Err(format!("holds {}", self.pos[seat]));
            }
            Ok((vec![pos as u8; 7], vec![SourceBytes { layer: 20, first: rows.start, rows: vec![1; rows.len() * 288], keys: vec![2; rows.len() * 80] }]))
        }
        fn load(&mut self, seat: usize, keep: usize, tokens: &[u32], sources: &[SourceBytes], window: &[u8]) -> Result<(), String> {
            self.other(Some(seat));
            let end = sources.last().map_or(keep, |s| s.first + s.view().len());
            // no window rows: a read that ends early
            if keep > self.pos[seat] || !(window == [9; 5] || window.is_empty()) || end != keep + tokens.len() {
                self.pos[seat] = 0;
                return Err("a bad state".into());
            }
            self.pos[seat] = end;
            Ok(())
        }
        fn pos(&self, seat: usize) -> usize {
            self.pos[seat]
        }
        fn set_sub(&mut self, s: Sub) {
            self.sub = s;
        }
        fn rest(&mut self) {
            self.rests[1].fetch_add(std::mem::take(&mut self.due) as usize, SeqCst);
        }
        fn rests_late(&self) -> bool {
            self.late
        }
        fn reset(&mut self) {
            assert!(self.ready.is_none() && self.going.is_none(), "a read of an engine that is gone");
            self.pos = [0; 2];
        }
    }

    struct Worker {
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl Worker {
        fn start(key: &PathBuf, id: Identity, slow: Vec<usize>) -> Worker {
            Worker::with(key, id, Fake { slow, ..Default::default() })
        }
        fn with(key: &PathBuf, id: Identity, mut fake: Fake) -> Worker {
            let l = Listener::bind(&["127.0.0.1:0".parse().unwrap()], link_config(key, id).unwrap()).unwrap();
            let addr = l.local_addrs()[0];
            let stop = Arc::new(AtomicBool::new(false));
            let s = stop.clone();
            let thread = std::thread::spawn(move || serve(&l, &mut fake, &s, &mut |_| {}));
            Worker { addr, stop, thread: Some(thread) }
        }
        fn stop(&mut self) {
            self.stop.store(true, SeqCst);
            if let Some(t) = self.thread.take() {
                t.join().unwrap();
            }
        }
    }

    fn send(r: &mut Remote, seat: usize, p0: usize, t: usize) -> Result<u32, String> {
        r.send(Rows { seat, p0, tokens: &vec![7; t] }, &vec![0.5; t * HC * D], &vec![0.25; t * HC])
    }

    fn run(r: &mut Remote, p0: usize, t: usize, cancel: &AtomicBool) -> Result<WindowOut, String> {
        let w = send(r, 0, p0, t)?;
        r.recv(w, cancel)
    }

    #[test]
    fn bulk_messages_in_any_order() {
        let load = |part: u32, out: ReadOut| Load { number: 9, part, tokens: if part == 0 { vec![1, 2, 3] } else { Vec::new() }, out };
        let rows = |from: usize| ReadOut { from, h: Streams::from_f32(&vec![from as f32; VALUES]), pre: vec![0.5; HC], choice: ChoiceRows { idx: vec![from as i32], cnt: vec![1], cand: vec![2] }, ..Default::default() };
        let bytes = |l: &Load| if l.out.h.is_empty() { encode(l.number, l.part, &l.tokens, &l.out, l.out.sources.iter().map(|s| s.view())) } else { encode_rows(l.number, l.part, &l.out, 0) };
        let source = |first: usize| SourceBytes { layer: 20, first, rows: vec![1, 2, 3], keys: vec![first as u8] };
        let all = [load(0, ReadOut { points: vec![(5, vec![3; 7])], ..Default::default() }), load(1, ReadOut { sources: vec![source(5), source(6)], ..Default::default() }), load(2, rows(6)), load(3, rows(7))];
        for l in &all {
            assert_eq!(decode(&bytes(l)).unwrap(), *l);
        }
        let b = bytes(&all[3]);
        assert!(decode(&b[..b.len() - 1]).is_err() && decode(&[&b[..], &[0]].concat()).is_err() && decode(&[255; 40]).is_err());
        let mut whole = Vec::new();
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1]] {
            let other = |number: u32| vec![Load { number, ..Default::default() }];
            // of a request that was given up, of a later one, and of another conversation
            let mut have = Loads::from([((1, 8), other(8)), ((1, 10), other(10)), ((2, 3), other(3))]);
            have.insert((1, 9), order.iter().map(|&i| all[i].clone()).collect());
            whole.push(collect(&mut have, 1, 9));
            assert!(have.len() == 2 && have.contains_key(&(1, 10)) && have.contains_key(&(2, 3)));
        }
        assert!(whole.iter().all(|w| *w == whole[0]));
        let Load { tokens, out: o, .. } = &whole[0];
        assert_eq!((&tokens[..], o.from, o.h.to_f32()), (&[1, 2, 3][..], 6, [[6f32; VALUES], [7f32; VALUES]].concat()));
        assert_eq!((o.sources.len(), &o.choice.idx[..], o.points.len()), (2, &[6, 7][..], 1));
        assert_eq!(words(&[0; 23]), None);
    }

    /// The rows of the second read are sent while the worker has the first one. (Page-locked memory: this one needs a GPU.)
    #[test]
    fn whole_texts_leave_something_at_every_row() {
        let dir = ds_link::testutil::TempDir::new("e8");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let w = Worker::with(&key, id, Fake { steps: 20, ..Default::default() });
        let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
        let no = AtomicBool::new(false);
        let mut r = Remote::connect(opts, id).unwrap();
        let block = |n: usize, k: u32| -> (Vec<u32>, Vec<usize>, ReadOut) {
            let h: Vec<f32> = (0..n).flat_map(|r| vec![k as f32 + r as f32 * 0.25; HC * D]).collect();
            ((0..n as u32).map(|r| r + k).collect(), vec![0, 2, n / 4 * 2], ReadOut { from: 0, h: Streams::from_f32(&h), pre: vec![1.0; n * HC], ..Default::default() })
        };
        let mut away: Option<((u32, u32), usize, u32)> = None;
        for (n, k) in [(200, 1), (130, 50), (64, 7), (0, 0)] {
            let new = (n > 0).then(|| {
                let (tokens, starts, o) = block(n, k);
                (r.whole(&tokens, &starts, &o).unwrap(), n, k)
            });
            if let Some((w, n, k)) = away.take() {
                let left = r.whole_ends(w.0, &no).unwrap();
                assert_eq!(left.rows(), n);
                for row in 0..n {
                    let (at, text) = if row < 2 { (row, 0) } else if row < n / 4 * 2 { (row - 2, 1) } else { (row - n / 4 * 2, 2) };
                    let want = [(row as u32 + k) as f32, at as f32, text as f32, k as f32 + row as f32 * 0.25].map(ds_link::rows::f32_to_f16);
                    for (part, want) in want.into_iter().enumerate() {
                        let (v, s) = left.part(part, row..row + 1);
                        assert!(v.iter().all(|&x| x == want) && s == [if row == 0 { 4.0 } else { 1.0 }], "row {row}, part {part}");
                    }
                }
            }
            if let Some((w, n, _)) = new {
                r.look().unwrap();
                r.whole_begins(w, 3, n).unwrap();
            }
            away = new;
        }
    }

    /// The engine keeps windows waiting for the worker while a read is under way there: the read has its turn after each of them.
    #[test]
    fn a_read_goes_on_though_windows_wait() {
        let dir = ds_link::testutil::TempDir::new("e6");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let w = Worker::with(&key, id, Fake { steps: 40, each: Duration::from_millis(4), ..Default::default() });
        let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
        let no = AtomicBool::new(false);
        let mut r = Remote::connect(opts, id).unwrap();
        let mut sent: Vec<u32> = (0..3).map(|p| send(&mut r, 0, p, 1).unwrap()).collect();
        let (mut p0, t0) = (3, Instant::now());
        let k = r.read(1, 0, &[7; 64]).unwrap();
        r.part(k, &ReadOut { from: 0, h: Streams::from_f32(&vec![0.0; 64 * HC * D]), pre: vec![1.0; 64 * HC], ..Default::default() }).unwrap();
        while !r.comes(k, Duration::ZERO, t0, &no) && t0.elapsed() < Duration::from_secs(4) {
            r.recv(sent.remove(0), &no).unwrap();
            sent.push(send(&mut r, 0, p0, 1).unwrap());
            p0 += 1;
        }
        let took = t0.elapsed();
        assert!(took < Duration::from_millis(1200) && p0 > 30, "40 steps of 5 ms beside {p0} windows of 4 ms: {took:?}");
        r.recv(k, &no).unwrap();
        sent.into_iter().for_each(|k| drop(r.recv(k, &no).unwrap()));
    }

    /// A read of 40 steps of 5 ms: windows of the other conversation do not wait for its end, it is given up when its conversation goes on
    /// elsewhere, and it can end early.
    #[test]
    fn windows_are_answered_while_a_read_goes_on() {
        let dir = ds_link::testutil::TempDir::new("e5");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let stopped = Arc::new(AtomicUsize::new(0));
        let mut w = Worker::with(&key, id, Fake { steps: 40, stopped: stopped.clone(), ..Default::default() });
        let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
        let no = AtomicBool::new(false);
        let mut r = Remote::connect(opts, id).unwrap();
        let rows = |from: usize, n: usize| ReadOut { from, h: Streams::from_f32(&vec![from as f32; n * HC * D]), pre: vec![1.0; n * HC], ..Default::default() };
        let source = |first: usize, n: usize| SourceBytes { layer: 20, first, rows: vec![1; n * 288], keys: vec![0; n * 80] };
        run(&mut r, 0, 1, &no).unwrap();

        // alone it takes 40 steps, and nobody waits in vain for windows
        let t0 = Instant::now();
        let k = r.read(1, 0, &[7; 64]).unwrap();
        r.part(k, &rows(0, 64)).unwrap();
        let handed = Instant::now();
        let mut looks = 0;
        while !r.comes(k, Duration::from_millis(1), handed, &no) {
            looks += 1;
        }
        assert_eq!(r.recv(k, &no).unwrap().x, vec![0.0; D]);
        let alone = t0.elapsed();
        assert!(looks > 50 && alone >= Duration::from_millis(200), "{looks} looks in {alone:?}");

        // beside a reply it takes a little longer, and no window waits for more than a step or two
        let k = r.read(1, 64, &[7; 64]).unwrap();
        r.part(k, &rows(64, 64)).unwrap();
        let (handed, mut p0, mut longest) = (Instant::now(), 1, Duration::ZERO);
        while !r.comes(k, Duration::ZERO, handed, &no) {
            let t = Instant::now();
            run(&mut r, p0, 1, &no).unwrap();
            longest = longest.max(t.elapsed());
            p0 += 1;
        }
        let both = handed.elapsed();
        assert_eq!(r.recv(k, &no).unwrap().x, vec![64.0; D]);
        assert!(p0 > 30 && longest < Duration::from_millis(120) && both < alone.mul_f64(1.7), "{p0} windows in {both:?}, the longest {longest:?}; alone {alone:?}");

        // given up: the next window of its conversation is answered at once
        let k = r.read(1, 128, &[7; 64]).unwrap();
        r.part(k, &rows(128, 64)).unwrap();
        run(&mut r, p0, 1, &no).unwrap();
        r.forget(k);
        let k = send(&mut r, 1, 100, 1).unwrap();
        r.recv(k, &no).unwrap();
        assert_eq!((stopped.load(SeqCst), r.held(1)), (1, 101));

        // it ends early: the parts that were sent count
        let k = r.read(1, 101, &[7; 500]).unwrap();
        r.part(k, &ReadOut { sources: vec![source(101, 59)], ..Default::default() }).unwrap();
        r.part(k, &ReadOut { sources: vec![source(160, 40)], ..Default::default() }).unwrap();
        r.cut_read(k, 1, 101, 99).unwrap();
        assert_eq!(r.held(1), 200);
        assert!(r.cut_read(k, 1, 101, 99).is_err() && r.recv(k, &no).is_err());
        let k = r.read(1, 200, &[7; 40]).unwrap();
        r.part(k, &rows(200, 40)).unwrap();
        assert_eq!(r.recv(k, &no).unwrap().x, vec![200.0; D]);
        assert_eq!(r.held(1), 240);
        drop(r);
        w.stop();
    }

    fn counts<const N: usize>(c: &[AtomicUsize; N]) -> [usize; N] {
        std::array::from_fn(|i| c[i].load(SeqCst))
    }

    /// Until a counter has come so far.
    fn until(c: &AtomicUsize, n: usize) {
        let t0 = Instant::now();
        while c.load(SeqCst) < n {
            assert!(t0.elapsed() < Duration::from_secs(5), "{} of {n}", c.load(SeqCst));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The worker makes ready for a read when it hears of its tokens, and undoes that if the read does not come. Meanwhile it answers windows of the other conversation.
    #[test]
    fn a_read_is_made_ready_before_its_rows_come() {
        let dir = ds_link::testutil::TempDir::new("e7");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let soon: Arc<[AtomicUsize; 3]> = Arc::default();
        let mut w = Worker::with(&key, id, Fake { steps: 3, early: true, soon: soon.clone(), slow: vec![300], ..Default::default() });
        let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
        let no = AtomicBool::new(false);
        let mut r = Remote::connect(opts.clone(), id).unwrap();
        let rows = |from: usize, n: usize| ReadOut { from, h: Streams::from_f32(&vec![from as f32; n * HC * D]), pre: vec![1.0; n * HC], ..Default::default() };
        let source = |first: usize, n: usize| SourceBytes { layer: 20, first, rows: vec![1; n * 288], keys: vec![0; n * 80] };

        // it is ready long before the rows come, and windows go on
        let k = r.read(1, 0, &[7; 300]).unwrap();
        until(&soon[0], 1);
        (0..5).for_each(|p| drop(run(&mut r, p, 1, &no).unwrap()));
        assert_eq!(counts(&soon), [1, 0, 0]);
        r.part(k, &ReadOut { sources: vec![source(0, 100)], ..Default::default() }).unwrap();
        run(&mut r, 5, 1, &no).unwrap();
        r.part(k, &rows(100, 200)).unwrap();
        assert_eq!(r.recv(k, &no).unwrap().x, vec![100.0 + 20.0 + 28800.0; D]);
        assert_eq!((counts(&soon), r.held(1)), ([1, 1, 0], 300));

        // what was sent before it comes first: a slow window, and a state behind the place where the read takes the conversation back to
        let a = send(&mut r, 1, 300, 2).unwrap();
        let b = r.save(1, 290..302, 302).unwrap();
        let k = r.read(1, 40, &[8; 64]).unwrap();
        r.part(k, &rows(40, 64)).unwrap();
        r.recv(a, &no).unwrap();
        assert_eq!(r.saved(b).unwrap().1[0].view().len(), 12);
        assert_eq!(r.recv(k, &no).unwrap().x, vec![40.0; D]);
        assert_eq!(counts(&soon), [2, 2, 0]);

        // cancelled before its rows came: the conversation goes on where it stood, or before that
        let k = r.read(1, 104, &[7; 64]).unwrap();
        until(&soon[0], 3);
        r.forget(k);
        run(&mut r, 6, 1, &no).unwrap();
        assert_eq!(counts(&soon), [3, 2, 0], "the other conversation does not mind");
        let k = send(&mut r, 1, 104, 1).unwrap();
        r.recv(k, &no).unwrap();
        assert_eq!((counts(&soon), r.held(1)), ([3, 2, 1], 105));

        // replaced by a read of the other conversation, and that one by another of the same conversation, some of whose rows come before the last ones of the old one
        let k = r.read(1, 105, &[7; 64]).unwrap();
        until(&soon[0], 4);
        r.forget(k);
        let k = r.read(0, 7, &[9; 100]).unwrap();
        r.part(k, &rows(7, 64)).unwrap();
        until(&soon[0], 5);
        r.forget(k);
        let k = r.read(0, 3, &[5; 80]).unwrap();
        r.part(k, &rows(3, 80)).unwrap();
        assert_eq!(r.recv(k, &no).unwrap().x, vec![3.0; D]);
        assert_eq!((counts(&soon), r.held(0)), ([6, 3, 3], 83));

        // interrupted: the parts that were sent count, and another read goes on from there
        let k = r.read(1, 105, &[7; 500]).unwrap();
        r.part(k, &ReadOut { sources: vec![source(105, 95)], ..Default::default() }).unwrap();
        until(&soon[0], 7);
        r.cut_read(k, 1, 105, 95).unwrap();
        let k = r.read(1, 200, &[7; 40]).unwrap();
        r.part(k, &rows(200, 40)).unwrap();
        assert_eq!(r.recv(k, &no).unwrap().x, vec![200.0; D]);
        assert_eq!((counts(&soon), r.held(1)), ([8, 4, 4], 240));

        // one that the worker cannot begin at its position is refused when its rows are there, not before
        let k = r.read(1, 300, &[7; 2]).unwrap();
        run(&mut r, 83, 1, &no).unwrap();
        r.part(k, &rows(300, 2)).unwrap();
        assert!(r.recv(k, &no).unwrap_err().contains("holds 240"));
        assert_eq!(counts(&soon), [8, 4, 4]);

        // the engine goes away in between: the next one finds nothing of it
        r.read(1, 240, &[7; 64]).unwrap();
        until(&soon[0], 9);
        drop(r);
        let mut r = Remote::connect(opts, id).unwrap();
        run(&mut r, 0, 1, &no).unwrap();
        assert_eq!(counts(&soon), [9, 4, 5]);
        drop(r);
        w.stop();
    }

    /// A worker that is ready for a read begins with it when the rows are there, though a window waits.
    #[test]
    fn a_ready_read_has_the_first_turn() {
        let dir = ds_link::testutil::TempDir::new("e8");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        for early in [false, true] {
            let soon: Arc<[AtomicUsize; 3]> = Arc::default();
            // a read of one step, windows of 150 ms, and a first one that takes longer than it takes to send all the rest
            let mut w = Worker::with(&key, id, Fake { steps: 1, each: Duration::from_millis(150), slow: vec![1], early, soon: soon.clone(), ..Default::default() });
            let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
            let no = AtomicBool::new(false);
            let mut r = Remote::connect(opts, id).unwrap();
            run(&mut r, 0, 1, &no).unwrap();
            let k = r.read(1, 0, &[7; 64]).unwrap();
            // a window that the worker is busy with, the read, and another window
            let a = send(&mut r, 0, 1, 1).unwrap();
            r.part(k, &ReadOut { from: 0, h: Streams::from_f32(&vec![0.0; 64 * HC * D]), pre: vec![1.0; 64 * HC], ..Default::default() }).unwrap();
            let b = send(&mut r, 0, 2, 1).unwrap();
            r.recv(k, &no).unwrap();
            assert_eq!((counts(&soon)[1] == 1, !r.ready(b)), (early, early), "the window behind it is done: {}", r.ready(b));
            r.recv(a, &no).unwrap();
            r.recv(b, &no).unwrap();
            drop(r);
            w.stop();
        }
    }

    /// What a window leaves to do is done at once, unless the next one is there: then that one does it.
    #[test]
    fn who_sees_to_the_rest_of_a_window() {
        let dir = ds_link::testutil::TempDir::new("e9");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        for late in [false, true] {
            let rests: Arc<[AtomicUsize; 2]> = Arc::default();
            let mut w = Worker::with(&key, id, Fake { steps: 8, each: Duration::from_millis(20), slow: vec![0], late, rests: rests.clone(), ..Default::default() });
            let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
            let no = AtomicBool::new(false);
            let mut r = Remote::connect(opts, id).unwrap();
            // six at once: the last one finds nobody behind it
            let sent: Vec<u32> = (0..6).map(|p| send(&mut r, 0, p, 1).unwrap()).collect();
            sent.into_iter().for_each(|k| drop(r.recv(k, &no).unwrap()));
            until(&rests[1], if late { 1 } else { 6 });
            assert_eq!(counts(&rests), if late { [5, 1] } else { [0, 6] });
            // one at a time
            for p in 6..9 {
                run(&mut r, p, 1, &no).unwrap();
                until(&rests[1], if late { p - 4 } else { p + 1 });
            }
            assert_eq!(counts(&rests), if late { [5, 4] } else { [0, 9] });
            // before a save, and before every step of a read that goes on beside windows, it is done (the backend looks)
            let a = send(&mut r, 0, 9, 1).unwrap();
            let b = r.save(0, 0..10, 0).unwrap();
            r.recv(a, &no).unwrap();
            r.saved(b).unwrap();
            let k = r.read(1, 0, &[7; 64]).unwrap();
            let mut sent: VecDeque<u32> = (10..12).map(|p| send(&mut r, 0, p, 1).unwrap()).collect();
            r.part(k, &ReadOut { from: 0, h: Streams::from_f32(&vec![0.0; 64 * HC * D]), pre: vec![1.0; 64 * HC], ..Default::default() }).unwrap();
            let mut p0 = 12;
            while !r.ready(k) {
                r.recv(sent.pop_front().unwrap(), &no).unwrap();
                sent.push_back(send(&mut r, 0, p0, 1).unwrap());
                p0 += 1;
            }
            r.recv(k, &no).unwrap();
            sent.into_iter().for_each(|k| drop(r.recv(k, &no).unwrap()));
            assert!(p0 > 12, "no window beside 8 steps");
            let t0 = Instant::now();
            while counts(&rests).iter().sum::<usize>() < p0 && t0.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(counts(&rests).iter().sum::<usize>(), p0, "every window is seen to once");
            drop(r);
            w.stop();
        }
    }

    /// A large file on its way to the worker's disk, and back, does not hold up windows that follow each other without a pause.
    #[test]
    fn windows_pass_beside_a_file() {
        let dir = ds_link::testutil::TempDir::new("e10");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let cfg = link_config(&key, id).unwrap();
        let l = Listener::bind(&["127.0.0.1:0".parse().unwrap()], cfg.clone()).unwrap();
        let (stop, no, kept) = (AtomicBool::new(false), AtomicBool::new(false), dir.0.join("keep"));
        let (mut fake, file) = (Fake::default(), (0..400 << 20).map(|i: u32| (i >> 12) as u8 ^ i as u8).collect::<Vec<u8>>());
        std::thread::scope(|s| {
            s.spawn(|| serve(&l, &mut fake, &stop, &mut |_| {}));
            s.spawn(|| crate::far::serve(&l, &cfg, Some(&kept), &stop));
            let opts = RemoteOpts { addrs: vec![l.local_addrs()[0]], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
            let mut r = Remote::connect(opts, id).unwrap();
            let f = r.folder();
            f.list(&mut |_| true).unwrap();
            f.write("store.dsrs", &[b"a mark"]).unwrap();
            let mut p0 = 0;
            // windows until `end`: how many, the median of their times, and the longest
            let mut windows = |end: &mut dyn FnMut() -> bool| {
                let mut t = Vec::new();
                while !end() || t.len() < 100 {
                    let t0 = Instant::now();
                    run(&mut r, p0, 1, &no).unwrap();
                    t.push(t0.elapsed());
                    p0 += 1;
                }
                t.sort();
                (t.len(), t[t.len() / 2], t[t.len() - 1])
            };
            let t0 = Instant::now();
            let alone = windows(&mut || t0.elapsed() > Duration::from_millis(500));
            println!("windows alone: {alone:?}");
            let name = "0000000000000001.conv";
            let write = || f.write(name, &[&file[..7], &file[7..]]).unwrap();
            let read = || assert!(f.read(name, Instant::now() + Duration::from_secs(60)).unwrap() == file);
            for (what, job) in [("written", &write as &(dyn Fn() + Sync)), ("read", &read)] {
                std::thread::scope(|s| {
                    let t0 = Instant::now();
                    let h = s.spawn(move || { job(); t0.elapsed() });
                    let w = windows(&mut || h.is_finished());
                    let took = h.join().unwrap();
                    println!("while 420 MB are {what} in {took:?}: {w:?}");
                    assert!(w.1 < 3 * alone.1 + Duration::from_millis(1) && w.2 < took / 2, "{what} in {took:?}: {w:?}, alone {alone:?}");
                });
            }
            stop.store(true, SeqCst);
        });
    }

    #[test]
    fn remote_protocol_and_failures() {
        let dir = ds_link::testutil::TempDir::new("e4");
        let key = dir.0.join("key");
        ds_link::create_key_file(&key).unwrap();
        let id = Identity { model_id: [3; 32], settings: 20 };
        let mut w = Worker::start(&key, id, vec![5, 205]);
        let opts = RemoteOpts { addrs: vec![w.addr], key_file: key.clone(), first_layer: 20, timeout: Duration::from_secs(10), wait: Duration::ZERO, fmt: RowFmt::F32 };
        let no = AtomicBool::new(false);

        // mismatches are refused with a message that says which
        let e = Remote::connect(opts.clone(), Identity { model_id: [4; 32], ..id }).err().unwrap();
        assert!(e.contains("different model files"), "{e}");
        let e = Remote::connect(opts.clone(), Identity { settings: 30, ..id }).err().unwrap();
        assert!(e.contains("does not hold the layers"), "{e}");

        let mut r = Remote::connect(opts.clone(), id).unwrap();
        let o = run(&mut r, 0, 2, &no).unwrap();
        assert!(o.x == vec![0.5; 2 * D] && (0..TAPS).all(|k| o.taps[k] == vec![0.25 + k as f32; 2 * D]) && o.h.is_empty());
        // a refused request leaves the connection usable
        assert!(run(&mut r, 9, 1, &no).unwrap_err().contains("holds 2"));
        run(&mut r, 2, 2, &no).unwrap();
        run(&mut r, 3, 1, &no).unwrap(); // takes one position back
        // two conversations, answers taken in another order than sent; one that is not wanted any more
        let a = send(&mut r, 1, 0, 3).unwrap();
        let b = send(&mut r, 0, 4, 1).unwrap();
        let c = send(&mut r, 1, 3, 1).unwrap();
        r.forget(c);
        assert_eq!(r.recv(b, &no).unwrap().x, vec![4.5; D]);
        assert!(r.ready(a));
        assert_eq!(r.recv(a, &no).unwrap().x, vec![0.5; 3 * D]);
        // cancel while the worker computes: its late answer is skipped
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            c.store(true, SeqCst);
        });
        assert_eq!(run(&mut r, 5, 1, &cancel).unwrap_err(), CANCELLED);
        t.join().unwrap();
        run(&mut r, 5, 1, &no).unwrap();
        // a read in three parts, one that is given up after its first part, and a window behind a read
        let source = |first: usize| SourceBytes { layer: 20, first, rows: vec![1; 288], keys: vec![2; 80] };
        let rows = |from: usize, n: usize| ReadOut { from, h: Streams::from_f32(&vec![from as f32; n * HC * D]), pre: vec![1.0; n * HC], ..Default::default() };
        r.read(1, 4, &[7; 50]).unwrap();
        let k = r.read(1, 4, &[7; 200]).unwrap();
        r.part(k, &ReadOut { sources: vec![source(4)], ..Default::default() }).unwrap();
        r.part(k, &rows(100, 40)).unwrap();
        r.part(k, &ReadOut { choice: ChoiceRows { idx: vec![3; 4 * 64], cnt: vec![1; 64], cand: vec![9; 64] }, sources: vec![source(5)], ..rows(140, 64) }).unwrap();
        let o = r.recv(k, &no).unwrap();
        assert_eq!(o.x, vec![140.0 + 2.0 * (20.0 + 288.0 + 160.0) + 9.0 + 768.0; D]);
        assert!((0..TAPS).all(|k| o.taps[k] == vec![k as f32; TAP_ROWS * D]));
        assert!(r.part(k + 1, &rows(0, 1)).is_err());
        let k = send(&mut r, 1, 204, 1).unwrap();
        r.recv(k, &no).unwrap();
        // a read that the worker refuses
        let k = r.read(1, 300, &[7; 2]).unwrap();
        r.part(k, &rows(300, 2)).unwrap();
        assert!(r.recv(k, &no).unwrap_err().contains("holds 205"));
        assert_eq!((r.held(0), r.held(1), r.held(7)), (6, 205, 0));
        // a state out of a conversation and into the other one, an answer of a window in between; then one that does not fit
        let k = r.save(1, 200..204, 202).unwrap();
        let w0 = send(&mut r, 0, 6, 1).unwrap();
        r.recv(w0, &no).unwrap();
        let (window, sources) = r.saved(k).unwrap();
        assert_eq!((window, sources.len(), &sources[0]), (vec![202; 7], 1, &SourceBytes { layer: 20, first: 200, rows: vec![1; 4 * 288], keys: vec![2; 4 * 80] }));
        let k = r.save(1, 200..206, 0).unwrap();
        assert!(r.saved(k).unwrap_err().contains("holds 205"));
        let long = SourceBytes { layer: 20, first: 5, rows: vec![1; 95 * 288], keys: vec![2; 95 * 80] };
        // the window right behind the state waits for it, also when the worker is busy while both arrive
        let k = send(&mut r, 1, 205, 1).unwrap();
        r.load(0, 5, &[7; 95], &[long.view()], &[9; 5]).unwrap();
        run(&mut r, 100, 1, &no).unwrap();
        r.recv(k, &no).unwrap();
        r.load(0, 5, &[7; 95], &[long.view()], &[8; 5]).unwrap();
        let e = run(&mut r, 100, 1, &no).unwrap_err();
        assert!(e.contains("holds 0") && e.contains("a bad state"), "{e}");
        assert_eq!(r.held(0), 0);
        // a new conversation
        run(&mut r, 0, 2, &no).unwrap();
        // shortcuts hold for the windows after them, also over a lost connection, and not for the next engine
        r.set_sub(Sub { rho: 0.75, skip: 0.5, read: 0.0625, bytes: true, once: false });
        let tap = |r: &mut Remote, p0: usize| run(r, p0, 1, &no).unwrap().taps[0][0];
        assert_eq!(tap(&mut r, 2), 1.0625);
        r.drop_link();
        assert_eq!(tap(&mut r, 0), 1.0625);
        r.set_sub(Sub { once: true, ..Sub::default() });
        assert_eq!(tap(&mut r, 1), 1.25);
        r.set_sub(Sub::default());
        assert_eq!(tap(&mut r, 2), 0.25);
        r.set_sub(Sub { rho: 0.75, skip: 0.5, read: 0.0625, bytes: true, once: true });
        drop(r);
        let mut r = Remote::connect(opts.clone(), id).unwrap();
        assert_eq!(tap(&mut r, 0), 0.25); // the worker takes the next engine
        drop(r);
        w.stop();

        // the worker goes away in the middle of a conversation
        let mut w = Worker::start(&key, id, Vec::new());
        let mut r = Remote::connect(RemoteOpts { addrs: vec![w.addr], ..opts.clone() }, id).unwrap();
        run(&mut r, 0, 2, &no).unwrap();
        w.stop();
        let t0 = Instant::now();
        let e = run(&mut r, 2, 1, &no).unwrap_err();
        assert!(e.contains("connection lost") && t0.elapsed() < Duration::from_secs(8), "{e} after {:?}", t0.elapsed());
        assert!(run(&mut r, 2, 1, &no).unwrap_err().contains("reset"));
        assert_eq!(r.held(0), 0);
        assert!(run(&mut r, 0, 1, &no).unwrap_err().contains("cannot connect"));
    }
}
