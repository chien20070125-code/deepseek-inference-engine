//! The folder of the kept conversations ([`ds_state::Keep`]) on the worker's disk: `dsrs worker --keep-dir <folder>` offers one folder, and
//! `dsrs serve --keep-dir worker` uses it. The worker reads and writes files as it is told, on threads of their own. What lies there, how old
//! it is and what is deleted is known and decided on the main PC.
//!
//! Files go over sessions of their own to the port of the engine's link, with the same key ([`LinkConfig::kind`]), not over that link: there
//! the thread that computes takes every message, files and the rows of a read would share the bytes that may be under way, and all of it is
//! given up when a window fails. The main PC has two such sessions, each for one thread at a time, so that nobody waits for the other and no
//! answer has to be sorted: one to write, with little under way and over the network that windows do not use, if there are two; and one to read
//! what a prompt waits for, as fast as it goes.
//!
//! Wire: a request is a CONTROL message, and requests are done in their order: what it is, its number, and
//! - LIST: nothing; READ, DELETE: a name; TOUCH: the time (u64) and a name;
//! - WRITE: the size (u64) and a name; the bytes come behind it, PIECE after PIECE.
//!
//! The answer is one too: DONE, or NO with the reason, or SIZE: so many bytes (u64) belong to it. These come in BULK messages: the number,
//! where they belong (u64), and at most [`BLOCK`] bytes. Those of a list come while the worker looks through the folder, at least once a second
//! if it finds something, and then its SIZE: with hundreds of gigabytes there it is long, and nobody has to guess for how long to wait.

use crate::remote::{connected, link_config, wait, CONNECTIONS};
use ds_link::{Identity, Link, LinkConfig, LinkError, Listener, Message, PathSpec};
use ds_state::keep::{Fail, Files, Found, Half, Local};
use std::collections::BTreeMap;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::sync_channel;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

const LIST: u8 = 1;
const READ: u8 = 2;
const WRITE: u8 = 3;
const PIECE: u8 = 4;
const TOUCH: u8 = 5;
const DELETE: u8 = 6;
const DONE: u8 = 0x81;
const NO: u8 = 0x82;
const SIZE: u8 = 0x83;

/// Bytes of a file in a message on its way to the main PC, and most of them under way.
const BLOCK: usize = 1 << 20;
const READ_AHEAD: usize = 32 << 20;
/// The same on its way to the worker. A window that takes the same network waits for no more than what is under way: 256 KB are 0.1 ms over
/// Thunderbolt and 0.9 ms over 2.5 GbE.
const SLICE: usize = 128 << 10;
const UNDER_WAY: usize = 2 * (SLICE + HEAD);
/// Bytes of a request before what belongs to it, and of a BULK message before the bytes of the file.
const HEAD: usize = 5;
const PLACE: usize = 12;
/// No file is larger: a million tokens have 1 GB of rows, and a state has 3 MB.
const MOST: u64 = 8 << 30;
/// What there is of a list goes on its way at least so often.
const EVERY: Duration = Duration::from_secs(1);

/// The settings of these sessions, made from those of the engine's link.
fn config(mut c: LinkConfig, under_way: usize) -> LinkConfig {
    c.kind = 1;
    c.max_msg = BLOCK + 64;
    c.window_bytes = under_way;
    c.chunk_small = c.chunk;
    // answers do not keep files off a connection
    c.busy_window = Duration::ZERO;
    c.busy_share = 0.0;
    // A connection that is lost stays so. The other side may have given the session up, and what comes over a new one would wait for messages that are gone.
    c.reconnect_interval = Duration::from_secs(1 << 30);
    c
}

fn message(what: u8, number: u32, rest: &[&[u8]]) -> Message {
    let mut b = Vec::with_capacity(HEAD + rest.iter().map(|r| r.len()).sum::<usize>());
    b.push(what);
    b.extend_from_slice(&number.to_le_bytes());
    rest.iter().for_each(|r| b.extend_from_slice(r));
    Message::Control(b)
}

/// What a request or an answer is, its number, and what belongs to it.
fn parts(b: &[u8]) -> Option<(u8, u32, &[u8])> {
    let (&[what, a, b, c, d], rest) = b.split_first_chunk::<HEAD>()?;
    Some((what, u32::from_le_bytes([a, b, c, d]), rest))
}

/// A list: the folder, then of every file the name, size, time and beginning. Texts have their length before them.
fn put(b: &mut Vec<u8>, v: &[u8]) {
    b.extend_from_slice(&(v.len() as u64).to_le_bytes());
    b.extend_from_slice(v);
}

fn take_u64(b: &mut &[u8]) -> Option<u64> {
    let (n, rest) = b.split_first_chunk::<8>()?;
    *b = rest;
    Some(u64::from_le_bytes(*n))
}

fn take<'a>(b: &mut &'a [u8]) -> Option<&'a [u8]> {
    let n = take_u64(b)?;
    let (v, rest) = b.split_at_checked(n.try_into().ok()?)?;
    *b = rest;
    Some(v)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------- the worker

/// Offer the folder `dir` to the engines that come to this listener, until `stop` is set. None: they are told that there is none. `cfg`: of
/// the engine's link.
pub fn serve(listener: &Listener, cfg: &LinkConfig, dir: Option<&Path>, stop: &AtomicBool) {
    // (a peer that has stopped reading is soon given up)
    let (cfg, files) = (LinkConfig { send_timeout: WAITS.read, ..config(cfg.clone(), READ_AHEAD) }, dir.map(Local::new));
    std::thread::scope(|s| {
        while !stop.load(SeqCst) {
            if let Ok(link) = listener.accept_as(&cfg, Duration::from_millis(200)) {
                let files = files.as_ref();
                s.spawn(move || session(&link, files, stop));
            }
        }
    });
}

/// A file that is on its way.
struct Coming {
    number: u32,
    left: u64,
    /// None: the store was forgotten, and the bytes go nowhere.
    half: Option<Half>,
}

/// Do what a peer asks for until it is gone.
fn session(link: &Link, files: Option<&Local>, stop: &AtomicBool) {
    let mut coming = None;
    while let Ok(m) = wait(link, Duration::MAX, Some(stop)) {
        let Message::Control(b) = &m.message else { return };
        let Some((what, number, rest)) = parts(b) else { return };
        let r = match files {
            Some(f) => request(link, f, &mut coming, what, number, rest),
            None if what == PIECE => Ok(false),
            None => Err(Fail::No("it was started without --keep-dir".into())),
        };
        let answer = match r {
            Ok(false) => continue,
            Ok(true) => message(DONE, number, &[]),
            Err(e) => message(NO, number, &[e.to_string().as_bytes()]),
        };
        if link.send(0, &answer).is_err() {
            return;
        }
    }
}

/// True: it is done. False: there is nothing (more) to say about it.
fn request(link: &Link, files: &Local, coming: &mut Option<Coming>, what: u8, number: u32, mut rest: &[u8]) -> Result<bool, Fail> {
    let no = |e: &str| Fail::No(e.into());
    let first = if matches!(what, WRITE | TOUCH) { take_u64(&mut rest).ok_or_else(|| no("a request that is too short"))? } else { 0 };
    let name = || std::str::from_utf8(rest).map_err(|_| no("a name that is not text"));
    match what {
        LIST => std::thread::scope(|s| {
            let (tx, rx) = sync_channel::<Vec<u8>>(CONNECTIONS);
            let sent = s.spawn(move || {
                let size = send(link, number, CONNECTIONS, move |b| {
                    b.extend(rx.recv().unwrap_or_default());
                    Ok(())
                })?;
                link.send(0, &message(SIZE, number, &[&size.to_le_bytes()])).map_err(|e| Fail::No(e.to_string()))
            });
            let (mut b, mut last) = (Vec::new(), Instant::now());
            // false: nobody takes it any more
            let mut go = |b: &mut Vec<u8>, now: bool| {
                while b.len() >= BLOCK || (!b.is_empty() && (now || last.elapsed() > EVERY)) {
                    let rest = b.split_off(b.len().min(BLOCK));
                    if tx.send(std::mem::replace(b, rest)).is_err() {
                        return false;
                    }
                    last = Instant::now();
                }
                true
            };
            put(&mut b, files.place().as_bytes());
            let listed = files.list(&mut |f| {
                put(&mut b, f.name.as_bytes());
                b.extend_from_slice(&f.bytes.to_le_bytes());
                b.extend_from_slice(&f.time.to_le_bytes());
                put(&mut b, f.start);
                go(&mut b, false)
            });
            go(&mut b, true);
            drop(tx);
            let sent = sent.join().unwrap_or_else(|_| Err(no("a sending thread has ended")));
            listed.map_err(Fail::No).and(sent).map(|_| false)
        }),
        READ => {
            let (mut f, size) = files.open(name()?)?;
            link.send(0, &message(SIZE, number, &[&size.to_le_bytes()])).map_err(|e| Fail::No(e.to_string()))?;
            let mut left = size;
            send(link, number, CONNECTIONS.min(size.div_ceil(BLOCK as u64) as usize), |b| {
                let n = left.min(BLOCK as u64);
                left -= n;
                b.resize(PLACE + n as usize, 0);
                f.read_exact(&mut b[PLACE..]).map_err(|e| Fail::No(e.to_string()))
            }).map(|_| false)
        }
        WRITE => {
            *coming = None; // the peer has given up the one before
            if first == 0 || first > MOST {
                return Err(Fail::No(format!("a file of {first} bytes")));
            }
            *coming = Some(Coming { number, left: first, half: files.begin(name()?)? });
            Ok(false)
        }
        PIECE => {
            // (one of a file that has failed goes nowhere)
            let Some(mut c) = coming.take_if(|c| c.number == number) else { return Ok(false) };
            c.left = c.left.checked_sub(rest.len() as u64).ok_or_else(|| no("more bytes than the file was to have"))?;
            c.half.as_mut().map_or(Ok(()), |h| h.put(rest))?;
            if c.left > 0 {
                *coming = Some(c);
                return Ok(false);
            }
            c.half.map_or(Ok(()), Half::end).map(|()| true)
        }
        TOUCH => files.touch(name()?, first).map(|()| true),
        DELETE => files.delete(name()?).map(|()| true),
        _ => Err(no("an unknown request")),
    }
}

/// Send the bytes of an answer, several blocks at once, each over the connection that has least to do: one alone does not fill the network. `next`
/// puts the next [`BLOCK`] behind what it gets, or nothing at the end. Returns how many bytes there were.
fn send(link: &Link, number: u32, threads: usize, next: impl FnMut(&mut Vec<u8>) -> Result<(), Fail> + Send) -> Result<u64, Fail> {
    let from = Mutex::new((next, 0u64));
    let blocks = || loop {
        let mut b = Vec::with_capacity(PLACE + BLOCK);
        {
            let mut g = lock(&from);
            let (next, at) = &mut *g;
            b.extend_from_slice(&number.to_le_bytes());
            b.extend_from_slice(&at.to_le_bytes());
            next(&mut b)?;
            *at += (b.len() - PLACE) as u64;
        }
        if b.len() == PLACE {
            return Ok(());
        }
        link.send_bulk(0, b).map_err(|e| Fail::No(e.to_string()))?;
    };
    std::thread::scope(|s| {
        let others: Vec<_> = (1..threads).map(|_| s.spawn(blocks)).collect();
        others.into_iter().fold(blocks(), |a, t| a.and(t.join().unwrap_or_else(|_| Err(Fail::No("a sending thread has ended".into())))))
    })?;
    let size = lock(&from).1;
    Ok(size)
}

// ---------------------------------------------------------------- the main PC

/// How long is waited for the worker.
#[derive(Clone, Copy)]
struct Waits {
    /// For the next bytes of what a prompt waits for.
    read: Duration,
    /// For more of the list of all files. As long as more comes it goes on.
    list: Duration,
    /// For room for the next bytes of a file, and for the answer when it has them all.
    write: Duration,
}

const WAITS: Waits = Waits { read: Duration::from_secs(5), list: Duration::from_secs(60), write: Duration::from_secs(30) };

/// The folder that a worker offers ([`serve`]).
pub struct Far {
    key_file: PathBuf,
    id: Identity,
    waits: Waits,
    /// What the worker calls the folder.
    folder: OnceLock<String>,
    reads: Mutex<Way>,
    writes: Mutex<Way>,
    /// Where the worker is, for messages.
    at: String,
}

/// A session, for one thread at a time.
struct Way {
    /// So many connections, over the first of these networks that is there.
    connections: usize,
    addrs: Vec<SocketAddr>,
    /// None: nothing was asked yet, or it was lost.
    link: Option<Link>,
    number: u32,
}

impl Far {
    /// `addrs`: as in [`crate::RemoteOpts`], the fast network first.
    pub fn new(addrs: Vec<SocketAddr>, key_file: PathBuf, id: Identity) -> Far {
        let at = addrs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ");
        let way = |connections: usize, addrs: Vec<SocketAddr>| Mutex::new(Way { connections, addrs, link: None, number: 0 });
        let last_first = addrs.iter().rev().copied().collect();
        Far { key_file, id, waits: WAITS, folder: OnceLock::new(), reads: way(CONNECTIONS, addrs), writes: way(1, last_first), at }
    }

    fn connect(&self, w: &Way) -> Result<Link, Fail> {
        let mut cfg = config(link_config(&self.key_file, self.id).map_err(Fail::Away)?, UNDER_WAY);
        // the engine may wait for this
        cfg.connect_timeout = Duration::from_secs(1);
        cfg.hello_timeout = Duration::from_secs(2);
        cfg.send_timeout = Duration::from_secs(1); // see post()
        let mut why = String::new();
        for &a in &w.addrs {
            match Link::connect(vec![PathSpec::new(&a.ip().to_string(), a, false); w.connections], cfg.clone()) {
                Ok(l) => return Ok(l),
                Err(e) => why = e.to_string(),
            }
        }
        Err(Fail::Away(why))
    }

    /// Ask for something and wait for the answer: `data` is the file of a WRITE; `taken` as for [`answer`]. A lost connection is made again, once.
    fn ask(&self, way: &Mutex<Way>, what: u8, rest: &[&[u8]], data: &[&[u8]], wait_for: &dyn Fn() -> Duration, taken: Taken) -> Result<Vec<u8>, Fail> {
        let mut w = lock(way);
        if !w.link.as_ref().is_some_and(connected) {
            w.link = None;
            w.link = Some(self.connect(&w)?);
        }
        w.number = w.number.wrapping_add(1);
        let (link, number) = (w.link.as_ref().unwrap(), w.number);
        let r = self.post(link, &message(what, number, rest)).and_then(|()| self.pieces(link, number, data)).and_then(|()| answer(link, number, wait_for, taken));
        // what still comes of it, or never comes, is no concern of the next request
        if matches!(r, Err(Fail::Away(_))) {
            w.link = None;
        }
        r
    }

    /// Send a message, when enough of those before it have been taken.
    fn post(&self, link: &Link, m: &Message) -> Result<(), Fail> {
        let t0 = Instant::now();
        loop {
            match link.send(0, m) {
                Err(LinkError::Timeout) if connected(link) && t0.elapsed() < self.waits.write => {}
                r => return r.map(|_| ()).map_err(|e| Fail::Away(e.to_string())),
            }
        }
    }

    fn pieces(&self, link: &Link, number: u32, data: &[&[u8]]) -> Result<(), Fail> {
        let mut b = Vec::with_capacity(SLICE);
        for mut d in data.iter().copied() {
            while !d.is_empty() {
                let (now, rest) = d.split_at(d.len().min(SLICE - b.len()));
                b.extend_from_slice(now);
                d = rest;
                if b.len() == SLICE {
                    self.post(link, &message(PIECE, number, &[&b]))?;
                    b.clear();
                }
            }
        }
        if b.is_empty() { Ok(()) } else { self.post(link, &message(PIECE, number, &[&b])) }
    }

    /// The same for the thread that writes.
    fn tell(&self, what: u8, rest: &[&[u8]], data: &[&[u8]]) -> Result<(), Fail> {
        self.ask(&self.writes, what, rest, data, &|| self.waits.write, &mut |_| true).map(|_| ())
    }
}

/// Gets the bytes of an answer as far as they are there, and may take some of them away at the front. False: that is enough of them.
type Taken<'a> = &'a mut dyn FnMut(&mut Vec<u8>) -> bool;

/// Wait for the answer to request `number`, and for all bytes that belong to it; returns those that were not taken.
fn answer(link: &Link, number: u32, wait_for: &dyn Fn() -> Duration, taken: Taken) -> Result<Vec<u8>, Fail> {
    let bad = || Fail::Away("an answer that makes no sense".into());
    // the bytes up to place `at`, blocks from behind it, and how many bytes came altogether
    let (mut all, mut at, mut early, mut got, mut size) = (Vec::new(), 0, BTreeMap::new(), 0, None);
    loop {
        // (bytes that keep coming, but slowly, do not put the end off)
        let time = Some(wait_for()).filter(|t| !t.is_zero()).ok_or_else(|| Fail::Away("it takes too long".into()))?;
        match wait(link, time, None).map_err(Fail::Away)?.message {
            Message::Control(b) => match parts(&b).ok_or_else(bad)? {
                (_, n, _) if n != number => {} // of a request that has failed
                (DONE, ..) => return Ok(all),
                (NO, _, e) => return Err(Fail::No(String::from_utf8_lossy(e).into_owned())),
                (SIZE, _, mut s) => {
                    let s = take_u64(&mut s).filter(|&s| s <= MOST && size.is_none()).ok_or_else(bad)?;
                    all.try_reserve_exact((s as usize).saturating_sub(all.len())).map_err(|e| Fail::Away(e.to_string()))?;
                    size = Some(s);
                }
                _ => return Err(bad()),
            },
            Message::Bulk(b) => {
                let (head, _) = b.split_first_chunk::<PLACE>().ok_or_else(bad)?;
                let (n, mut place) = head.split_at(4);
                if n == number.to_le_bytes() {
                    got += (b.len() - PLACE) as u64;
                    early.insert(take_u64(&mut place).ok_or_else(bad)?, b);
                }
            }
            _ => return Err(bad()),
        }
        // (the first blocks may be here before the size)
        if got > size.unwrap_or(MOST) {
            return Err(bad());
        }
        while let Some(b) = early.remove(&at) {
            at += (b.len() - PLACE) as u64;
            all.extend_from_slice(&b[PLACE..]);
            if !taken(&mut all) {
                return Err(Fail::Away("enough of it".into()));
            }
        }
        if size == Some(at) {
            return Ok(all);
        }
    }
}

impl Files for Far {
    fn place(&self) -> String {
        format!("{} at the worker ({})", self.folder.get().map_or("a folder", |f| f), self.at)
    }

    fn list(&self, each: &mut dyn FnMut(Found) -> bool) -> Result<(), String> {
        // the name of the folder comes first
        let (mut first, mut more, mut sense) = (true, true, true);
        let r = self.ask(&self.reads, LIST, &[], &[], &|| self.waits.list, &mut |all| {
            let mut b = &all[..];
            while more && sense {
                let mut rest = b;
                let Some(name) = take(&mut rest) else { break };
                let name = std::str::from_utf8(name);
                if first {
                    first = false;
                    sense = name.map(|f| _ = self.folder.set(f.into())).is_ok();
                } else {
                    let of = |b: &mut &[u8]| Some((take_u64(b)?, take_u64(b)?));
                    let (Some((bytes, time)), Some(start)) = (of(&mut rest), take(&mut rest)) else { break };
                    sense = name.is_ok();
                    more = name.is_ok_and(|name| each(Found { name, bytes, time, start }));
                }
                b = rest;
            }
            let left = b.len();
            all.drain(..all.len() - left);
            more && sense
        });
        let e = |e: &str| Err(format!("the worker {}: {e}", self.at));
        match r {
            _ if !sense => e("a list that makes no sense"),
            _ if !more => Ok(()),
            Ok(rest) if first || !rest.is_empty() => e("a list that makes no sense"),
            Ok(_) => Ok(()),
            Err(why) => e(&why.to_string()),
        }
    }

    fn read(&self, name: &str, until: Instant) -> Result<Vec<u8>, Fail> {
        let t0 = Instant::now();
        let r = self.ask(&self.reads, READ, &[name.as_bytes()], &[], &|| self.waits.read.min(until.saturating_duration_since(Instant::now())), &mut |_| true);
        if let Ok(b) = &r {
            crate::log(|| format!("{name}: {:.1} MB from the worker in {:.1} ms", b.len() as f64 / 1e6, t0.elapsed().as_secs_f64() * 1e3));
        }
        r
    }

    fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail> {
        let (t0, size) = (Instant::now(), parts.iter().map(|p| p.len() as u64).sum::<u64>());
        self.tell(WRITE, &[&size.to_le_bytes(), name.as_bytes()], parts)?;
        crate::log(|| format!("{name}: {:.1} MB to the worker in {:.1} ms", size as f64 / 1e6, t0.elapsed().as_secs_f64() * 1e3));
        Ok(())
    }

    fn touch(&self, name: &str, time: u64) -> Result<(), Fail> {
        self.tell(TOUCH, &[&time.to_le_bytes(), name.as_bytes()], &[])
    }

    fn delete(&self, name: &str) -> Result<(), Fail> {
        self.tell(DELETE, &[name.as_bytes()], &[])
    }
}

impl Drop for Way {
    /// Say goodbye, so that the worker does not have to find out.
    fn drop(&mut self) {
        if let Some(l) = self.link.take().filter(connected) {
            l.close();
        }
    }
}

#[cfg(test)]
#[path = "../../ds-state/tests/common/keep.rs"]
mod rules;

#[cfg(test)]
mod tests {
    //! Over a real link on 127.0.0.1: a worker without layers.
    use super::*;
    use ds_link::create_key_file;
    use ds_link::testutil::{loopback0, Proxy, TempDir};
    use ds_state::page::fake::{make_page, prefix_hashes, FakeCodec};
    use ds_state::{Keep, Key128, Unit};
    use rules::{brought, files, folder, talk, INDEX};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::thread::JoinHandle;

    const ID: Identity = Identity { model_id: [3; 32], settings: 20 };

    struct Worker {
        addr: SocketAddr,
        key: PathBuf,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
        _keys: TempDir,
    }

    impl Worker {
        fn start(dir: Option<&Path>) -> Worker {
            let keys = TempDir::new("far");
            create_key_file(&keys.0.join("key")).unwrap();
            let mut w = Worker { addr: loopback0(), key: keys.0.join("key"), stop: Arc::default(), thread: None, _keys: keys };
            w.begin(dir);
            w
        }

        /// Listen, at the address it had before if it had one.
        fn begin(&mut self, dir: Option<&Path>) {
            let cfg = link_config(&self.key, ID).unwrap();
            let t0 = Instant::now();
            let l = loop {
                match Listener::bind(&[self.addr], cfg.clone()) {
                    Ok(l) => break l,
                    Err(e) => assert!(t0.elapsed() < Duration::from_secs(10), "{e}"),
                }
                std::thread::sleep(Duration::from_millis(50));
            };
            self.addr = l.local_addrs()[0];
            self.stop = Arc::default();
            let (dir, stop) = (dir.map(Path::to_path_buf), self.stop.clone());
            self.thread = Some(std::thread::spawn(move || serve(&l, &cfg, dir.as_deref(), &stop)));
        }

        fn end(&mut self) {
            self.stop.store(true, SeqCst);
            if let Some(t) = self.thread.take() {
                t.join().unwrap();
            }
        }

        fn far(&self) -> Far {
            Far::new(vec![self.addr], self.key.clone(), ID)
        }

        fn over(&self, p: &Proxy) -> Far {
            Far::new(vec![p.addr], self.key.clone(), ID)
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            self.end();
        }
    }

    fn open(f: Far) -> Result<Keep, String> {
        Keep::open_in(Arc::new(f), Key128(1, 2), 1 << 30, Arc::new(FakeCodec)).map(|k| k.0)
    }

    /// The rows `from..` of a conversation, `each` bytes a row.
    fn add(k: &mut Keep, units: &[Unit], from: usize, each: usize) {
        k.add(units, from, make_page(&prefix_hashes(units), from, units.len(), each), Vec::new());
    }

    fn halves(d: &Path) -> usize {
        std::fs::read_dir(d).unwrap().filter(|f| f.as_ref().is_ok_and(|f| f.file_name() != INDEX && f.file_name().to_string_lossy().ends_with(".tmp"))).count()
    }

    fn until(what: &str, mut is: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !is() {
            assert!(t0.elapsed() < Duration::from_secs(20), "{what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    macro_rules! rules {
        ($($name:ident)*) => { $(
            #[test]
            fn $name() {
                // a worker for each folder
                let workers = RefCell::new(HashMap::<PathBuf, Worker>::new());
                rules::$name(&|dir, identity, max| {
                    let mut all = workers.borrow_mut();
                    let w = all.entry(dir.into()).or_insert_with(|| Worker::start(Some(dir)));
                    Keep::open_in(Arc::new(w.far()), identity, max, Arc::new(FakeCodec))
                });
            }
        )* };
    }

    rules! {
        conversations_come_back
        a_whole_state_is_kept_where_part_of_one_was
        pictures_come_back
        a_damaged_file_costs_only_what_goes_on_from_it
        another_identity_is_left_alone
        the_size_and_the_age_are_kept
        what_was_used_last_stays
        forget_deletes_the_store_and_nothing_else
        the_index_has_what_the_files_say
        files_that_change_behind_its_back
        a_folder_without_an_index
        the_index_is_written_anew
        two_starts_at_once
    }

    /// A peer that has the key and says what it likes.
    struct Raw(Link, u32);

    impl Raw {
        fn new(w: &Worker) -> Raw {
            let f = w.far();
            let link = f.connect(&lock(&f.writes)).unwrap();
            Raw(link, 0)
        }
        fn say(&mut self, what: u8, rest: &[&[u8]]) {
            self.1 += 1;
            self.0.send(0, &message(what, self.1, rest)).unwrap();
        }
        fn ask(&mut self, what: u8, rest: &[&[u8]]) -> Result<Vec<u8>, Fail> {
            self.say(what, rest);
            answer(&self.0, self.1, &|| Duration::from_secs(5), &mut |_| true)
        }
    }

    const FIRST: &str = "0000000000000001.conv";

    #[test]
    fn a_name_that_no_store_gives_is_refused() {
        let d = folder("far-names");
        let w = Worker::start(Some(&d));
        let mut k = open(w.far()).unwrap();
        rules::add(&mut k, &talk(1, 100), 0);
        k.sync();
        let outside = folder("far-names-outside.conv");
        std::fs::write(&outside, b"mine").unwrap();
        let listed = |d: &Path| {
            let of = |f: std::fs::DirEntry| f.metadata().map(|m| (f.file_name(), m.len(), m.modified().unwrap())).unwrap();
            let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|f| of(f.unwrap())).collect();
            v.sort();
            v
        };
        let before = listed(&d);
        assert_eq!(before.len(), 3); // the mark, the conversation and the index
        let up = ["..\\", outside.file_name().unwrap().to_str().unwrap()].concat();
        let long = "0".repeat(100_000);
        let mut raw = Raw::new(&w);
        let bad: [&[u8]; 17] = [
            b"", b"..", b"notes.txt", b"store.dsrs.tmp", b"0000000000000000.conv", b"000000000000000A.conv", b"+000000000000001.conv",
            b"0000000000000001.conv:x", b"0000000000000001.conv\0",
            b"..\\0000000000000001.conv", b"../0000000000000001.conv", b"sub\\0000000000000001.conv", b"C:0000000000000001.conv", b"\xff\xfe.conv", up.as_bytes(),
            outside.to_str().unwrap().as_bytes(), long.as_bytes(),
        ];
        for name in bad {
            let n = 5u64.to_le_bytes();
            for r in [raw.ask(READ, &[name]), raw.ask(WRITE, &[&n, name]), raw.ask(TOUCH, &[&n, name]), raw.ask(DELETE, &[name])] {
                let refused = matches!(&r, Err(Fail::No(e)) if e.len() < 200 && (e.contains("not a name") || e.contains("not text")));
                assert!(refused, "{:?}: {r:?}", String::from_utf8_lossy(&name[..name.len().min(60)]));
            }
        }
        // the name of half a file is the store's, but nobody writes one under it
        assert!(matches!(raw.ask(WRITE, &[&5u64.to_le_bytes(), b"0000000000000001.conv.tmp"]), Err(Fail::No(_))));
        assert!(matches!(raw.ask(99, &[]), Err(Fail::No(_))));
        assert_eq!((listed(&d), std::fs::read(&outside).unwrap()), (before, b"mine".to_vec()));
        // and all the time it does what it is for
        assert_eq!(raw.ask(READ, &[FIRST.as_bytes()]).unwrap(), std::fs::read(d.join(FIRST)).unwrap());
        drop(k);
        std::fs::remove_dir_all(&d).unwrap();
        std::fs::remove_file(&outside).unwrap();
    }

    #[test]
    fn a_worker_without_a_folder_says_so() {
        let w = Worker::start(None);
        let e = open(w.far()).err().unwrap();
        assert!(e.contains("without --keep-dir") && e.contains(&w.addr.to_string()), "{e}");
        let f = w.far();
        for r in [f.read(FIRST, Instant::now() + WAITS.read).map(|_| ()), f.write(FIRST, &[&[1; 300_000], &[2]]), f.touch(FIRST, 1), f.delete(FIRST)] {
            assert!(matches!(&r, Err(Fail::No(e)) if e.contains("without --keep-dir")), "{r:?}");
        }
        // one whose folder cannot be made
        let file = folder("far-no-folder");
        std::fs::write(&file, b"a file").unwrap();
        let w = Worker::start(Some(&file.join("keep")));
        assert!(open(w.far()).err().unwrap().contains("far-no-folder"));
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn a_peer_without_the_key_gets_nothing() {
        let d = folder("far-key");
        let (w, other) = (Worker::start(Some(&d)), Worker::start(None));
        let e = open(Far::new(vec![w.addr], other.key.clone(), ID)).err().unwrap();
        assert!(e.contains("authentication failed"), "{e}");
        let e = open(Far::new(vec![w.addr], w.key.clone(), Identity { settings: 21, ..ID })).err().unwrap();
        assert!(e.contains("refused"), "{e}");
        assert!(!d.exists());
    }

    #[test]
    fn sizes_are_looked_at_first() {
        let d = folder("far-sizes");
        let w = Worker::start(Some(&d));
        drop(open(w.far()).unwrap());
        let mut raw = Raw::new(&w);
        let write = |raw: &mut Raw, n: u64| raw.say(WRITE, &[&n.to_le_bytes(), FIRST.as_bytes()]);
        let hear = |raw: &Raw| answer(&raw.0, raw.1, &|| Duration::from_secs(5), &mut |_| true);
        for n in [0, MOST + 1, u64::MAX] {
            write(&mut raw, n);
            assert_eq!(hear(&raw), Err(Fail::No(format!("a file of {n} bytes"))));
        }
        // more than was said, and pieces of nothing; a file that is given up for another one
        write(&mut raw, 10);
        raw.0.send(0, &message(PIECE, raw.1, &[&[7; 11]])).unwrap();
        assert!(matches!(hear(&raw), Err(Fail::No(e)) if e.contains("more bytes")));
        raw.0.send(0, &message(PIECE, raw.1, &[&[7; 11]])).unwrap();
        raw.0.send(0, &message(PIECE, 77, &[&[7; 11]])).unwrap();
        write(&mut raw, 10);
        write(&mut raw, 3);
        raw.0.send(0, &message(PIECE, raw.1, &[b"abc"])).unwrap();
        assert_eq!(hear(&raw), Ok(Vec::new()));
        assert_eq!((std::fs::read(d.join(FIRST)).unwrap(), halves(&d)), (b"abc".to_vec(), 0));
        assert!(matches!(raw.ask(TOUCH, &[b"abc"]), Err(Fail::No(e)) if e.contains("too short")));
        // a message that is larger than any that belongs here ends the connection before there is memory for it
        let cfg = LinkConfig { max_msg: 1 << 30, window_bytes: 1 << 30, ..config(link_config(&w.key, ID).unwrap(), 0) };
        let l = Link::connect(vec![PathSpec::new("large", w.addr, true)], cfg).unwrap();
        let _ = l.send(0, &message(PIECE, 1, &[&vec![0; 9 << 20]]));
        until("the connection is open", || !connected(&l));
        assert_eq!(raw.ask(READ, &[FIRST.as_bytes()]), Ok(b"abc".to_vec()));
        drop(raw);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A worker that says to a request what `say` does, or nothing.
    fn liar(say: impl Fn(&Link, u32) + Send + 'static) -> (Far, TempDir) {
        let keys = TempDir::new("liar");
        let key = keys.0.join("key");
        create_key_file(&key).unwrap();
        let cfg = config(link_config(&key, ID).unwrap(), READ_AHEAD);
        let l = Listener::bind(&[loopback0()], cfg.clone()).unwrap();
        let waits = Waits { read: Duration::from_millis(300), list: Duration::from_millis(300), write: Duration::from_millis(300) };
        let f = Far { waits, ..Far::new(l.local_addrs().to_vec(), key, ID) };
        std::thread::spawn(move || {
            let mut all = Vec::new();
            while let Ok(link) = l.accept_as(&cfg, Duration::from_secs(5)) {
                let m = link.recv_timeout(Duration::from_secs(5)).unwrap();
                let Message::Control(b) = m.message else { panic!() };
                say(&link, parts(&b).unwrap().1);
                all.push(link); // it stays there
            }
        });
        (f, keys)
    }

    #[test]
    fn a_worker_that_talks_nonsense_or_not_at_all() {
        let tell = |what: u8, rest: &'static [u8]| move |l: &Link, k: u32| assert!(l.send(0, &message(what, k, &[rest])).is_ok());
        let size = |n: u64| move |l: &Link, k: u32| assert!(l.send(0, &message(SIZE, k, &[&n.to_le_bytes()])).is_ok());
        let block = |l: &Link, k: u32, at: u64, b: &[u8]| assert!(l.send_bulk(0, [&k.to_le_bytes()[..], &at.to_le_bytes(), b].concat()).is_ok());
        let read = |f: &Far| {
            let t0 = Instant::now();
            let r = f.read(FIRST, t0 + Duration::from_secs(5));
            assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
            r
        };
        let why = |r: Result<Vec<u8>, Fail>, what: &str| assert!(matches!(&r, Err(Fail::Away(e)) if e.contains(what)), "{:?}", r.map(|b| b.len()));
        why(read(&liar(size(MOST + 1)).0), "no sense");
        why(read(&liar(tell(SIZE, b"abc")).0), "no sense");
        why(read(&liar(tell(LIST, b"")).0), "no sense");
        why(read(&liar(move |l, k| { size(5)(l, k); block(l, k, 0, b"abcdef") }).0), "no sense");
        // a block twice, and more and more from behind a hole
        why(read(&liar(move |l, k| { size(5)(l, k); block(l, k, 0, b"abc"); block(l, k, 0, b"abc") }).0), "no sense");
        why(read(&liar(move |l, k| { size(5)(l, k); (1..100).for_each(|i| block(l, k, i * 1000, &[1; 1000])) }).0), "no sense");
        // blocks of another request, and a hole
        why(read(&liar(move |l, k| { size(5)(l, k); block(l, k + 1, 0, b"abcde") }).0), "no answer");
        why(read(&liar(move |l, k| { size(5)(l, k); block(l, k, 1, b"abcd") }).0), "no answer");
        // in another order it is all right, and the size may come last
        let late = move |l: &Link, k: u32| {
            block(l, k, 3, b"de");
            block(l, k, 0, b"abc");
            std::thread::sleep(Duration::from_millis(50));
            size(5)(l, k)
        };
        assert_eq!(read(&liar(late).0), Ok(b"abcde".to_vec()));
        // a list of no files, and one that ends in the middle of a text
        let (f, _keys) = liar(move |l, k| { size(12)(l, k); block(l, k, 0, &[4, 0, 0, 0, 0, 0, 0, 0, b'a', b'b', b'c', b'd']) });
        assert_eq!((f.list(&mut |_| panic!()), f.place().starts_with("abcd at")), (Ok(()), true));
        let (f, _keys) = liar(move |l, k| { size(9)(l, k); block(l, k, 0, &[9, 0, 0, 0, 0, 0, 0, 0, 1]) });
        assert!(f.list(&mut |_| panic!()).unwrap_err().contains("no sense"));

        // a byte every now and then does not put the end off
        let drip = move |l: &Link, k: u32| {
            size(1000)(l, k);
            (0..1000).for_each(|i| { block(l, k, i, b"x"); std::thread::sleep(Duration::from_millis(5)) });
        };
        let ((f, _keys), t0) = (liar(drip), Instant::now());
        why(f.read(FIRST, t0 + Duration::from_millis(400)), "too long");
        assert!(t0.elapsed() < Duration::from_millis(1500), "{:?}", t0.elapsed());

        // it takes no more of what is sent to it, and never answers: every call comes back
        let (f, _keys) = liar(|_, _| {});
        why(read(&f), "no answer");
        let t0 = Instant::now();
        why(f.write(FIRST, &[&vec![1; 4 << 20]]).map(|()| Vec::new()), "timed out");
        why(f.touch(FIRST, 1).map(|()| Vec::new()), "no answer");
        assert!(f.list(&mut |_| panic!()).unwrap_err().contains("no answer"));
        assert!(t0.elapsed() < Duration::from_secs(6), "{:?}", t0.elapsed());
    }

    /// A long list is waited for as long as more of it comes, and no longer.
    #[test]
    fn a_list_that_takes_its_time() {
        // a file every 100 ms, where 300 are waited for the next bytes; then the size, if it gets there
        let slow = |files: u64, ends: bool| {
            liar(move |l, k| {
                let (mut b, mut at) = (Vec::new(), 0u64);
                put(&mut b, b"folder");
                for id in 1..=files {
                    put(&mut b, format!("{id:016x}.conv").as_bytes());
                    b.extend_from_slice(&[7; 16]);
                    put(&mut b, b"DSKEEP01");
                    // (cut anywhere)
                    let (now, rest) = b.split_at(b.len() - id as usize % 40);
                    assert!(l.send_bulk(0, [&k.to_le_bytes()[..], &at.to_le_bytes(), now].concat()).is_ok());
                    (at, b) = (at + now.len() as u64, rest.to_vec());
                    std::thread::sleep(Duration::from_millis(100));
                }
                if ends {
                    assert!(l.send_bulk(0, [&k.to_le_bytes()[..], &at.to_le_bytes(), &b].concat()).is_ok());
                    assert!(l.send(0, &message(SIZE, k, &[&(at + b.len() as u64).to_le_bytes()])).is_ok());
                }
            })
        };
        let count = |f: &Far, most: usize| {
            let (mut n, t0) = (0, Instant::now());
            let r = f.list(&mut |f| {
                n += 1;
                assert!((f.name, f.bytes, f.start) == (&format!("{n:016x}.conv"), 0x0707_0707_0707_0707, b"DSKEEP01"));
                n < most
            });
            (r, n, t0.elapsed())
        };
        let (f, _keys) = slow(12, true);
        let (r, n, t) = count(&f, 100);
        assert!(r == Ok(()) && n == 12 && t > Duration::from_millis(1100) && f.place().starts_with("folder at"), "{r:?} {n} {t:?}");
        // whoever has enough of it does not wait for the rest
        let (f, _keys) = slow(12, true);
        let (r, n, t) = count(&f, 3);
        assert!(r == Ok(()) && n == 3 && t < Duration::from_millis(900), "{r:?} {n} {t:?}");
        let (f, _keys) = slow(5, false);
        let (r, n, t) = count(&f, 100);
        assert!(r.as_ref().is_err_and(|e| e.contains("no answer")) && n >= 4 && t < Duration::from_millis(1500), "{r:?} {n} {t:?}");
    }

    /// A worker that is started again while the server goes on has not looked through its folder: the index is right all the same.
    #[test]
    fn a_new_worker_goes_on_with_the_index() {
        let d = folder("far-anew");
        let mut w = Worker::start(Some(&d));
        let mut k = open(w.far()).unwrap();
        let all: Vec<_> = (1..=4).map(|s| talk(s, 300)).collect();
        all[..3].iter().for_each(|u| rules::add(&mut k, u, 0));
        k.sync();
        w.end();
        w.begin(Some(&d));
        assert_eq!(brought(&mut k, &all[0]).0, 300);
        rules::add(&mut k, &all[3], 0);
        rules::add(&mut k, &[&all[1][..], &all[3][..]].concat(), 300);
        k.sync();
        rules::index_is_right(&d, "with a new worker");
        drop(k);
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// One that goes away while it gets a list, and the next one, which comes at once.
    #[test]
    fn a_start_that_ends_in_the_middle_of_the_list() {
        let d = folder("far-list");
        let w = Worker::start(Some(&d));
        let mut k = open(w.far()).unwrap();
        // 50 MB of heads: more than is under way at a time
        let all: Vec<_> = (1..=50).map(|s| talk(s, 200_000)).collect();
        all.iter().for_each(|a| add(&mut k, a, 0, 8));
        drop(k);
        for index in [true, false] {
            if !index {
                std::fs::remove_file(d.join(INDEX)).unwrap();
            }
            let p = Proxy::start(w.addr);
            let (mut n, f) = (0, w.over(&p));
            let r = f.list(&mut |f| {
                n += f.name.ends_with(".conv") as usize;
                if n == 5 {
                    p.set_down(true);
                }
                true
            });
            assert!(r.is_err() && n < 50, "{r:?} {n}");
            let t0 = Instant::now();
            let (mut k, r) = Keep::open_in(Arc::new(w.far()), Key128(1, 2), 1 << 30, Arc::new(FakeCodec)).unwrap();
            assert_eq!((r.files, r.damaged), (50, 0));
            assert_eq!(brought(&mut k, &all[49]).0, 200_000);
            println!("the next start after {:?}", t0.elapsed());
            drop(k);
            rules::index_is_right(&d, "after both");
        }
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Of two networks the last one has the files that are written, and the first one those that a prompt waits for; if one is down, the other has both.
    #[test]
    fn two_networks() {
        let d = folder("far-two");
        let w = Worker::start(Some(&d));
        let p = [Proxy::start(w.addr), Proxy::start(w.addr)];
        let far = || Far::new(p.iter().map(|p| p.addr).collect(), w.key.clone(), ID);
        let sent = || [0, 1].map(|i| p[i].bytes_c2s());
        let f = far();
        f.list(&mut |_| true).unwrap();
        f.write("store.dsrs", &[b"a mark"]).unwrap();
        let file = vec![7; 3 << 20];
        let (soon, before) = (|| Instant::now() + WAITS.read, sent());
        f.write(FIRST, &[&file]).unwrap();
        let now = sent();
        assert!(now[1] - before[1] >= 3 << 20 && now[0] - before[0] < 10_000, "{before:?} {now:?}");
        // the last one is down: what is written goes over the first one, and nothing was read over the last one
        p[1].set_down(true);
        until("the connection is open", || !lock(&f.writes).link.as_ref().is_some_and(connected));
        assert!(f.read(FIRST, soon()).unwrap() == file && lock(&f.reads).number == 2);
        let before = sent();
        f.write(FIRST, &[&file]).unwrap();
        assert!(sent()[0] - before[0] >= 3 << 20);
        // the first one is down
        p[1].set_down(false);
        p[0].set_down(true);
        until("the connection is open", || !lock(&f.reads).link.as_ref().is_some_and(connected));
        assert!(f.read(FIRST, soon()).unwrap() == file);
        // both
        p[1].set_down(true);
        until("the connection is open", || !lock(&f.reads).link.as_ref().is_some_and(connected));
        let t0 = Instant::now();
        assert!(matches!(f.read(FIRST, soon()), Err(Fail::Away(_))) && t0.elapsed() < Duration::from_secs(7), "{:?}", t0.elapsed());
        drop(f);
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_worker_that_goes_away_while_it_gets_a_file() {
        let d = folder("far-write");
        let mut w = Worker::start(Some(&d));
        let p = Proxy::start(w.addr);
        let mut k = open(w.over(&p)).unwrap();
        let (a, b) = (talk(1, 40_000), talk(2, 300));
        rules::add(&mut k, &b, 0);
        k.sync();
        // 16 MB, slowly; what has come of it goes away with the connection
        p.set_delay(Duration::from_millis(1));
        add(&mut k, &a, 0, 400);
        until("no file is being written", || halves(&d) == 1);
        p.set_down(true);
        until("half a file is left", || halves(&d) == 0);
        assert_eq!(files(&d).len(), 1);
        // the server goes on meanwhile, and when the worker is there again it gets this file and those after it
        let t0 = Instant::now();
        add(&mut k, &[&a[..], &talk(3, 50)[..]].concat(), 40_000, 400);
        assert!(t0.elapsed() < Duration::from_millis(500));
        p.set_delay(Duration::ZERO);
        p.set_down(false);
        k.sync();
        assert_eq!((files(&d).len(), halves(&d)), (3, 0));
        drop(k);

        // the same with a worker that ends, and a new one
        let mut k = open(w.far()).unwrap();
        assert_eq!(brought(&mut k, &a).0, 40_000);
        w.end();
        add(&mut k, &talk(4, 1000), 0, 400);
        std::thread::sleep(Duration::from_millis(100));
        w.begin(Some(&d));
        k.sync();
        assert_eq!(files(&d).len(), 4);
        assert_eq!(brought(&mut k, &talk(4, 1000)).0, 1000);
        // one that does not come back holds up neither the server nor its end
        w.end();
        let t0 = Instant::now();
        add(&mut k, &talk(5, 1000), 0, 400);
        assert_eq!(brought(&mut k, &a).0, 0);
        drop(k);
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
        w.begin(Some(&d));
        assert_eq!(brought(&mut open(w.far()).unwrap(), &a).0, 40_000);
        w.end();
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_worker_that_goes_away_while_it_sends_a_file() {
        let d = folder("far-read");
        let w = Worker::start(Some(&d));
        let p = Proxy::start(w.addr);
        let mut k = open(w.over(&p)).unwrap();
        // a small file, and one of 16 MB that goes on from it
        let a = talk(1, 40_600);
        rules::add(&mut k, &a[..600], 0);
        add(&mut k, &a, 600, 400);
        k.sync();
        // one of its connections breaks: the others have it all
        p.cut_s2c_after(3 << 20);
        assert_eq!(brought(&mut k, &a).0, 40_600);
        // all of them break
        p.set_delay(Duration::from_millis(1));
        let t0 = Instant::now();
        let got = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(100));
                p.set_down(true);
            });
            brought(&mut k, &a).0
        });
        assert!(got <= 600 && t0.elapsed() < Duration::from_secs(8), "{got} after {:?}", t0.elapsed());
        // nothing was taken for damaged; a prompt that comes soon after does not wait
        p.set_delay(Duration::ZERO);
        p.set_down(false);
        let t0 = Instant::now();
        assert_eq!(brought(&mut k, &a).0, 0);
        assert!(t0.elapsed() < Duration::from_millis(200), "{:?}", t0.elapsed());
        drop(k);
        assert_eq!(files(&d).len(), 2);
        assert_eq!(brought(&mut open(w.over(&p)).unwrap(), &a).0, 40_600);
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Connections that break again and again for some seconds, whatever is under way: nothing is lost or damaged, and nothing is written halfway.
    #[test]
    fn connections_that_break_all_the_time() {
        let d = folder("far-breaks");
        let w = Worker::start(Some(&d));
        let p = Proxy::start(w.addr);
        let mut k = open(w.over(&p)).unwrap();
        let all: Vec<_> = (1..=8).map(|s| talk(s, 6000)).collect();
        std::thread::scope(|s| {
            s.spawn(|| (0..100).for_each(|n| {
                std::thread::sleep(Duration::from_millis(5 + n * 37 % 60));
                p.kill_all();
            }));
            for turn in 1..=3 {
                all.iter().for_each(|a| add(&mut k, &a[..turn * 2000], (turn - 1) * 2000, 1000));
            }
        });
        k.sync();
        drop(k);
        let (mut k, r) = Keep::open_in(Arc::new(w.over(&p)), Key128(1, 2), 1 << 30, Arc::new(FakeCodec)).unwrap();
        assert_eq!((r.files, r.damaged, halves(&d)), (24, 0, 0));
        assert!(all.iter().all(|a| brought(&mut k, a).0 == 6000));
        drop(k);
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// It was gone for some seconds while nobody asked for anything, and the worker has given the sessions up.
    #[test]
    fn a_way_that_was_gone_for_a_while() {
        let d = folder("far-gone");
        let w = Worker::start(Some(&d));
        let p = Proxy::start(w.addr);
        let f = w.over(&p);
        f.list(&mut |_| true).unwrap();
        f.write("store.dsrs", &[b"a mark"]).unwrap();
        f.write(FIRST, &[b"abc"]).unwrap();
        p.set_down(true);
        std::thread::sleep(Duration::from_millis(2500));
        p.set_down(false);
        std::thread::sleep(Duration::from_millis(1000));
        let t0 = Instant::now();
        assert_eq!(f.read(FIRST, t0 + WAITS.read), Ok(b"abc".to_vec()));
        f.touch(FIRST, 1).unwrap();
        assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_worker_that_is_slow_or_stands_still() {
        let d = folder("far-slow");
        let w = Worker::start(Some(&d));
        let p = Proxy::start(w.addr);
        let slow = |waits| Far { waits, ..w.over(&p) };
        let mut k = open(slow(Waits { read: Duration::from_millis(500), write: Duration::from_millis(500), ..WAITS })).unwrap();
        let a = talk(1, 40_000);
        add(&mut k, &a, 0, 400);
        k.sync();
        p.set_delay(Duration::from_millis(1));
        let t0 = Instant::now();
        assert_eq!(brought(&mut k, &a).0, 40_000);
        println!("16 MB from a slow worker: {:?}", t0.elapsed());
        // not longer than the prompt can wait, though bytes keep coming
        let (f, t0) = (w.over(&p), Instant::now());
        let r = f.read(FIRST, t0 + Duration::from_millis(150));
        assert!(matches!(&r, Err(Fail::Away(_))) && t0.elapsed() < Duration::from_secs(1), "{:?} after {:?}", r.map(|b| b.len()), t0.elapsed());
        // the way stands still, though it is open: the prompt, the next one, a new file, and the end
        p.set_delay(Duration::ZERO);
        p.set_stall(true);
        let t0 = Instant::now();
        assert_eq!((brought(&mut k, &a).0, brought(&mut k, &a).0), (0, 0));
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        add(&mut k, &talk(2, 40_000), 0, 400);
        drop(k);
        assert!(t0.elapsed() < Duration::from_secs(12), "{:?}", t0.elapsed());
        p.set_stall(false);
        assert_eq!(brought(&mut open(w.over(&p)).unwrap(), &a).0, 40_000);
        drop(w);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
