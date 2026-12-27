//! The conversations on the disk, for after a restart. Every commit of rows makes one file: the new units, their compressed rows and states,
//! and which file holds what lies before them. At the start only the heads are read (units and sizes); rows and states are read when a
//! prompt begins like theirs. A thread of its own does all the writing. The files hold the text of the conversations.
//!
//! The folder ([`Files`]) may be on another PC. What is in it, how old that is and what is deleted is known and decided here all the same.
//!
//! A file: `DSKEEP01`, the length of the head (u32), the head, its hash, the page and the states, their hash. The heads are also in one file
//! together, the [`Index`], so that a start opens that one and not a hundred thousand.

use crate::key::{hash_bytes, Hasher128, Key128};
use crate::page::{KvPage, PageCodec};
use crate::persist::{put_unit, Rd};
use crate::store::{NewPoint, PointKind, RowsCommit, Store};
use crate::tree::Tree;
use crate::unit::{lcp, Unit};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, Metadata};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, sync_channel, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 8] = b"DSKEEP01";
/// The file that makes a folder a store: its first line, and the identity in the second.
const MARK: &str = "store.dsrs";
const MARK_HEAD: &str = "dsrs conversations ";
const FORMAT: u32 = 1;
/// Endings of a conversation's file, and of one that is not whole yet.
const WHOLE: &str = ".conv";
const HALF: &str = ".conv.tmp";
/// The name of the [`Index`], and what it is called while it is written anew. An older program takes it for half a file and deletes it. That is
/// as it should be: it would not go on with it, and its `forget` would leave the text behind.
const INDEX: &str = "ffffffffffffffff.conv.tmp";
const INDEX_NEW: &str = "fffffffffffffffe.conv.tmp";
/// A conversation that nobody has gone on with for so long is deleted at the next start.
const MAX_AGE: Duration = Duration::from_secs(7 * 86400);
/// Most bytes that wait for the writer; what does not fit is not kept.
const QUEUE: u64 = 2 << 30;
/// So long a prompt waits at most for what another PC has of it.
const PATIENCE: Duration = Duration::from_secs(15);
/// When that PC does not answer, the prompts of so long are not looked for there.
const PAUSE: Duration = Duration::from_secs(30);
/// While that PC is away the writer tries again and again, up to so long for one file: a worker that has ended is there again after a minute or
/// two, and without this file those that go on from it would be of no use.
const BACK: Duration = Duration::from_secs(300);
const AGAIN: Duration = Duration::from_secs(1);
/// How the reason ends when a disk is full (ERROR_DISK_FULL). Of another PC there is only the text.
const FULL: &str = "(os error 112)";
/// So many files are opened at a time: a virus scanner looks at each one first, for 9 ms.
const OPENERS: usize = 16;
/// No head is longer: a million units of pictures have 21 MB.
const MOST_HEAD: usize = 64 << 20;

/// What is known of a file without reading its rows. Its units are in the tree.
struct Rec {
    /// The file that holds what lies before (0: nothing does).
    parent: u64,
    from: usize,
    /// The node of the tree in which it ends.
    node: u32,
    /// Positions and kinds of its states.
    states: Vec<(usize, PointKind)>,
    bytes: u64,
    /// Nanoseconds since 1970; on the disk it is the time of the file.
    used: u64,
    kids: u32,
}

/// A unit in the tree. For one of a picture that is a part of its key: if two are taken for the same one, a file is read for nothing, and
/// that file has the whole keys.
fn short(u: &Unit) -> u32 {
    match *u {
        Unit::Tok(t) => t,
        Unit::Pic { key, idx } => 1 << 31 | ((key.0 ^ key.1) as u32).wrapping_add(idx),
    }
}

/// The hash of the first `p` units for every `p` of `at`, which is in order.
fn prefixes(units: &[Unit], at: &[usize]) -> Vec<Key128> {
    let mut h = Hasher128::new(Key128(0x4b45_4550, 1));
    let mut done = 0;
    at.iter()
        .map(|&p| {
            units[done..p].iter().for_each(|u| u.feed(&mut h));
            done = p;
            h.finish()
        })
        .collect()
}

/// What the head of a file says; `U`: what is made of its units.
struct Head<U> {
    parent: u64,
    from: usize,
    /// Hash of the units before `from`.
    prefix: Key128,
    units: Vec<U>,
    /// Bytes of the page, which comes first in the body, and those of the states behind it, with their positions.
    page: u64,
    states: Vec<(usize, PointKind, u64)>,
}

fn parse_head<U>(head: &[u8], of: impl Fn(Unit) -> U) -> Option<Head<U>> {
    let mut r = Rd(head, 0);
    let (parent, from, prefix) = (r.u64().ok()?, r.u64().ok()? as usize, r.key().ok()?);
    let n = r.u32().ok()? as usize;
    let mut units = Vec::with_capacity(n.min(head.len() / 5));
    for _ in 0..n {
        units.push(of(r.unit().ok()?));
    }
    let page = r.u64().ok()?;
    let mut states = Vec::new();
    for _ in 0..r.u32().ok()? {
        let pos = r.u64().ok()? as usize;
        let kind = if r.u8().ok()? == 0 { PointKind::M } else { PointKind::F };
        states.push((pos, kind, r.u64().ok()?));
    }
    (r.1 == head.len() && !units.is_empty()).then_some(Head { parent, from, prefix, units, page, states })
}

/// Bytes of the head of a file that begins so.
fn head_len(start: &[u8]) -> Option<usize> {
    let n = start.strip_prefix(MAGIC)?.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*n) as usize)
}

/// How long the beginning of a file is up to the hash of its head, as far as `b` shows it. 0: it is no conversation.
fn start_len(b: &[u8]) -> usize {
    if b.len() < 12 { 12 } else { head_len(b).filter(|&n| n <= MOST_HEAD).map_or(0, |n| 12 + n + 16) }
}

/// The head of a file of `bytes` bytes that begins so, if it is whole and the file as long as it says; and where the body begins.
fn read_head<U>(start: &[u8], bytes: u64, of: impl Fn(Unit) -> U) -> Option<(Head<U>, usize)> {
    let n = head_len(start)?;
    let (head, hash) = start.get(12..12 + n + 16)?.split_at(n);
    let h = parse_head(head, of).filter(|_| hash_bytes(head) == Key128::from_bytes(hash))?;
    let body = h.states.iter().try_fold(h.page, |a, s| a.checked_add(s.2))?;
    (body.checked_add(12 + n as u64 + 32) == Some(bytes)).then_some((h, 12 + n + 16))
}

/// The head, the rows and the states of a whole file.
fn read_file(file: &[u8], codec: &dyn PageCodec) -> Option<(Head<Unit>, Arc<dyn KvPage>, Vec<NewPoint>)> {
    let (h, at) = read_head(file, file.len() as u64, |u| u)?;
    let (body, hash) = file[at..].split_at(file.len() - at - 16);
    if hash_bytes(body) != Key128::from_bytes(hash) {
        return None;
    }
    let (page, mut rest) = body.split_at_checked(h.page as usize)?;
    let page = codec.decode_page(h.units.len(), page)?;
    let mut points = Vec::new();
    for &(pos, kind, len) in &h.states {
        let (blob, more) = rest.split_at_checked(len as usize)?;
        points.push(NewPoint { pos, kind, page: codec.decode_blob(blob)? });
        rest = more;
    }
    Some((h, page, points))
}

/// What the writer gets: the head up to the lengths, and what is still to be encoded.
struct Record {
    head: Vec<u8>,
    page: Arc<dyn KvPage>,
    points: Vec<NewPoint>,
    /// Its share of the queue.
    queued: u64,
}

/// The bytes of a file: head and body.
fn encode(r: &Record) -> (Vec<u8>, Vec<u8>) {
    let (mut head, mut body) = (r.head.clone(), Vec::with_capacity(r.queued as usize));
    r.page.encode(&mut body);
    head.extend_from_slice(&(body.len() as u64).to_le_bytes());
    head.extend_from_slice(&(r.points.len() as u32).to_le_bytes());
    for p in &r.points {
        let at = body.len();
        p.page.encode(&mut body);
        head.extend_from_slice(&(p.pos as u64).to_le_bytes());
        head.push((p.kind == PointKind::F) as u8);
        head.extend_from_slice(&((body.len() - at) as u64).to_le_bytes());
    }
    (head, body)
}

enum Job {
    Write(u64, Record),
    /// The file's number, and when it was used.
    Touch(u64, u64),
    Delete(String),
    Barrier(Sender<()>),
}

/// Does the thread's work in the order it is given.
struct Writer {
    tx: Option<Sender<Job>>,
    handle: Option<JoinHandle<()>>,
    queued: Arc<AtomicU64>,
    /// The store is about to end: a PC that is away is not waited for any more.
    ending: Arc<AtomicBool>,
    /// Files that could not be written. True: for want of room.
    lost: Arc<Mutex<Vec<(u64, bool)>>>,
}

/// Do something in the folder, again and again while the PC that has it is away.
fn steady(ending: &AtomicBool, job: impl Fn() -> Result<(), Fail>) -> Result<(), Fail> {
    let t0 = Instant::now();
    loop {
        match job() {
            Err(Fail::Away(_)) if !ending.load(SeqCst) && t0.elapsed() < BACK => std::thread::sleep(AGAIN),
            r => return r,
        }
    }
}

impl Writer {
    fn start(files: Arc<dyn Files>) -> Writer {
        let (tx, rx) = channel::<Job>();
        let (queued, ending, lost) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(Vec::new())));
        let (waiting, end, gone) = (queued.clone(), ending.clone(), lost.clone());
        let handle = std::thread::spawn(move || {
            // was a warning given, and was the other PC away when the store ended
            let (mut told, mut over) = (false, false);
            for job in rx {
                let r = match &job {
                    _ if over => Ok(()),
                    Job::Write(id, r) => {
                        let (head, body) = encode(r);
                        let parts = [&MAGIC[..], &(head.len() as u32).to_le_bytes(), &head, &hash_bytes(&head).to_bytes(), &body, &hash_bytes(&body).to_bytes()];
                        steady(&end, || files.write(&file(*id, WHOLE), &parts))
                    }
                    Job::Touch(id, time) => steady(&end, || files.touch(&file(*id, WHOLE), *time)),
                    Job::Delete(name) => steady(&end, || files.delete(name)),
                    Job::Barrier(ack) => {
                        let _ = ack.send(());
                        Ok(())
                    }
                };
                over |= matches!(r, Err(Fail::Away(_))) && end.load(SeqCst);
                if let Job::Write(id, w) = &job {
                    if let Err(e) = r {
                        lock(&gone).push((*id, e.to_string().ends_with(FULL)));
                        if !std::mem::replace(&mut told, true) {
                            eprintln!("warning: a conversation could not be kept in {}: {e}", files.place());
                        }
                    }
                    waiting.fetch_sub(w.queued, SeqCst);
                }
            }
        });
        Writer { tx: Some(tx), handle: Some(handle), queued, ending, lost }
    }

    fn send(&self, job: Job) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(job);
        }
    }
}

impl Drop for Writer {
    /// What is queued gets written.
    fn drop(&mut self) {
        self.ending.store(true, SeqCst);
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn nanos(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// The name of a file of the store.
fn file(id: u64, ending: &str) -> String {
    format!("{id:016x}{ending}")
}

/// The number of a file of the store, from its name and its ending. It has to be the very name that [`file`] gives. (The last number is that of
/// the [`INDEX`], which is no conversation.)
fn number(name: &str, ending: &str) -> Option<u64> {
    let id = u64::from_str_radix(name.strip_suffix(ending)?, 16).ok()?;
    (id > 0 && id < u64::MAX && file(id, ending) == name).then_some(id)
}

fn names(dir: &Path) -> Result<Vec<String>, String> {
    let e = |e: std::io::Error| format!("{}: {e}", dir.display());
    std::fs::read_dir(dir).map_err(e)?.map(|f| f.map(|f| f.file_name().to_string_lossy().into_owned()).map_err(e)).collect()
}

/// Why the folder has not done what it was told.
#[derive(Clone, Debug, PartialEq)]
pub enum Fail {
    /// It cannot, or there is no such file.
    No(String),
    /// The PC that has it is away or does not answer: nobody knows.
    Away(String),
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Fail::No(e) | Fail::Away(e)) = self;
        f.write_str(e)
    }
}

/// A file of a store, as [`Files::list`] shows it.
pub struct Found<'a> {
    pub name: &'a str,
    pub bytes: u64,
    /// Last used, in nanoseconds since 1970.
    pub time: u64,
    /// Its beginning: the whole mark; of a conversation at least the head with its hash, if the file is long enough for them.
    pub start: &'a [u8],
}

/// The folder of a store, here ([`Local`]) or on another PC. It does what it is told, by the thread that writes and at the same time by the
/// one that reads. Names are only those that a store gives: of its mark and of conversations.
pub trait Files: Send + Sync {
    /// Which folder it is, for messages.
    fn place(&self) -> String;
    /// Make the folder if there is none, and show what a store has left in it, the mark first; without a mark only the names. `each` says
    /// whether it wants more (another PC has looked further by then).
    fn list(&self, each: &mut dyn FnMut(Found) -> bool) -> Result<(), String>;
    /// A whole file. `until`: how long to wait for another PC.
    fn read(&self, name: &str, until: Instant) -> Result<Vec<u8>, Fail>;
    /// Write a file; it has its name only when it is whole. Without the mark nothing but the mark is written: the store was forgotten under
    /// our feet.
    fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail>;
    /// The file was used at this time, in nanoseconds since 1970.
    fn touch(&self, name: &str, time: u64) -> Result<(), Fail>;
    fn delete(&self, name: &str) -> Result<(), Fail>;
}

/// What an entry of the index begins with.
const SIGN: &[u8; 8] = b"DSHEAD01";
/// Bytes of an entry before the beginning of the file, and behind it.
const FRONT: usize = 36;
const HASH: usize = 16;
/// The index is read in pieces of this size.
const PIECE: usize = 4 << 20;
/// It is written anew when it is twice as long as it has to be, and this.
const SLACK: u64 = 64 << 10;

/// The beginnings of the files of a folder in one file. It is a help and no more: an entry counts only if the file has the size and the time that
/// it says, what is damaged is passed over, and what is missing is read from the files.
///
/// An entry: [`SIGN`], the time of the file, the length of its beginning (u32), its number, its size, its beginning, and the hash of all this but
/// for the first two. New ones go to the end, and times are changed where they are. The beginnings are the text of the conversations: where one
/// is that does not count any more an entry of nothing (number 0) takes its place, until the index is written anew.
struct Index {
    path: PathBuf,
    now: Mutex<Opened>,
}

#[derive(Default)]
struct Opened {
    /// None: not yet, or it cannot be.
    file: Option<File>,
    /// The entries that count, as far as this process knows them.
    at: Places,
}

/// Of a file: where its entry begins, and how long that is.
type Places = HashMap<u64, (u64, usize)>;

fn entry(id: u64, bytes: u64, time: u64, start: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(FRONT + start.len() + HASH);
    b.extend_from_slice(SIGN);
    b.extend_from_slice(&time.to_le_bytes());
    b.extend_from_slice(&(start.len() as u32).to_le_bytes());
    b.extend_from_slice(&id.to_le_bytes());
    b.extend_from_slice(&bytes.to_le_bytes());
    b.extend_from_slice(start);
    let hash = hash_bytes(&b[16..]);
    b.extend_from_slice(&hash.to_bytes());
    b
}

/// The entry of a file, if this beginning of it is whole.
fn new_entry(id: u64, (bytes, time): (u64, u64), start: &[u8]) -> Vec<(u64, Vec<u8>)> {
    if start.len() == start_len(start) { vec![(id, entry(id, bytes, time, start))] } else { Vec::new() }
}

/// Time, number and size of an entry.
fn fields(e: &[u8]) -> (u64, u64, u64) {
    let of = |at: usize| u64::from_le_bytes(e[at..at + 8].try_into().unwrap());
    (of(8), of(20), of(28))
}

/// Go through an index: `each` gets the place of an entry and the entry, and says whether it wants more. What is damaged is passed over, up to the
/// next sign.
fn entries(f: &mut File, each: &mut dyn FnMut(u64, &[u8]) -> bool) -> std::io::Result<()> {
    f.seek(SeekFrom::Start(0))?;
    let (mut b, mut before) = (Vec::new(), 0);
    loop {
        let last = (&*f).take(PIECE as u64).read_to_end(&mut b)? == 0;
        let mut at = 0;
        while b.len() - at >= FRONT {
            let rest = &b[at..];
            let n = FRONT + u32::from_le_bytes(rest[16..20].try_into().unwrap()) as usize + HASH;
            let good = rest.starts_with(SIGN) && n <= FRONT + MOST_HEAD + HASH;
            if good && n > rest.len() && !last {
                break; // the rest of it is in the next piece
            }
            match rest.get(..n).filter(|e| good && hash_bytes(&e[16..n - HASH]).to_bytes() == e[n - HASH..]) {
                Some(e) if !each(before + at as u64, e) => return Ok(()),
                Some(_) => at += n,
                None => at += 1 + rest[1..].windows(SIGN.len()).position(|w| w == SIGN).unwrap_or(rest.len() - SIGN.len()),
            }
        }
        if last {
            return Ok(());
        }
        b.drain(..at);
        before += at as u64;
    }
}

/// Put nothing in the place of an entry.
fn wipe(f: &mut File, (place, len): (u64, usize)) -> std::io::Result<()> {
    f.seek(SeekFrom::Start(place))?;
    f.write_all(&entry(0, 0, 0, &vec![0; len - FRONT - HASH]))
}

impl Index {
    /// Do something with it, if it can be opened. What goes wrong here is no failure of the store: the next start opens some more files.
    fn with(&self, anew: bool, job: impl FnOnce(&mut File, &mut Places) -> std::io::Result<()>) {
        let mut g = lock(&self.now);
        let Opened { file, at } = &mut *g;
        if anew || file.is_none() {
            *file = File::options().read(true).write(true).create(true).truncate(false).open(&self.path).ok();
            at.clear();
        }
        if let Some(f) = file {
            let _ = job(f, at);
        }
    }

    /// Show the beginnings of those of `files` (number: size and time) that it has, as long as more are wanted. What it does not have is left there.
    fn show(&self, files: &mut HashMap<u64, (u64, u64)>, each: &mut dyn FnMut(u64, (u64, u64), &[u8]) -> bool) -> bool {
        let mut more = true;
        // (the file that is open may have been deleted)
        self.with(true, |f, at| {
            let (mut live, mut whole, mut dead) = (0, 0, Vec::new());
            entries(f, &mut |place, e| {
                let (time, id, bytes) = fields(e);
                whole += e.len() as u64;
                if files.get(&id) == Some(&(bytes, time)) {
                    files.remove(&id);
                    at.insert(id, (place, e.len()));
                    live += e.len() as u64;
                    more = each(id, (bytes, time), &e[FRONT..e.len() - HASH]);
                } else if id > 0 {
                    dead.push((place, e.len()));
                }
                more
            })?;
            // (what is damaged is there too, but was not seen)
            let size = f.metadata()?.len();
            if !more || (size == whole && size <= 2 * live + SLACK) || !self.renew(f, at) {
                dead.into_iter().try_for_each(|d| wipe(f, d))?;
            }
            Ok(())
        });
        more
    }

    /// Write it anew with only the entries that lie at these places. False: that has failed, and the old one is still there.
    fn renew(&self, f: &mut File, at: &mut Places) -> bool {
        let tmp = self.path.with_file_name(INDEX_NEW);
        let mut write = || {
            let new = File::options().read(true).write(true).create(true).truncate(true).open(&tmp)?;
            let (mut new, mut places, mut end, mut r) = (BufWriter::with_capacity(PIECE, new), Places::new(), 0, Ok(()));
            entries(f, &mut |place, e| {
                let id = fields(e).1;
                if at.get(&id).is_some_and(|a| a.0 == place) {
                    r = new.write_all(e);
                    places.insert(id, (end, e.len()));
                    end += e.len() as u64;
                }
                r.is_ok()
            })?;
            let new = r.and_then(|()| new.into_inner().map_err(|e| e.into_error()))?;
            std::fs::rename(&tmp, &self.path)?;
            (*f, *at) = (new, places);
            Ok::<_, std::io::Error>(())
        };
        let done = write().is_ok();
        if !done {
            let _ = std::fs::remove_file(&tmp);
        }
        done
    }

    /// New entries, with the numbers of their files.
    fn add(&self, new: &[(u64, Vec<u8>)]) {
        if new.is_empty() {
            return;
        }
        self.with(false, |f, at| {
            for (id, e) in new {
                let end = f.seek(SeekFrom::End(0))?;
                f.write_all(e)?;
                if let Some(old) = at.insert(*id, (end, e.len())) {
                    wipe(f, old)?;
                }
            }
            Ok(())
        });
    }

    /// A file was used. False: there is no entry of it.
    fn touch(&self, id: u64, time: u64) -> bool {
        let mut there = false;
        self.with(false, |f, at| {
            let Some(&(place, _)) = at.get(&id) else { return Ok(()) };
            f.seek(SeekFrom::Start(place + 8))?;
            f.write_all(&time.to_le_bytes())?;
            there = true;
            Ok(())
        });
        there
    }

    fn remove(&self, id: u64) {
        self.with(false, |f, at| at.remove(&id).map_or(Ok(()), |e| wipe(f, e)));
    }
}

/// A folder of this PC.
pub struct Local {
    dir: PathBuf,
    index: Arc<Index>,
}

/// A file that is being written. It goes away again if it does not come to its end.
pub struct Half {
    file: Option<File>,
    /// Its name until then, and its own.
    tmp: PathBuf,
    path: PathBuf,
    /// Its number and its beginning, for the index.
    id: u64,
    start: Vec<u8>,
    index: Arc<Index>,
}

impl Half {
    pub fn put(&mut self, b: &[u8]) -> Result<(), Fail> {
        let mut rest = b;
        while let Some(n) = start_len(&self.start).checked_sub(self.start.len()).filter(|&n| n > 0 && !rest.is_empty()) {
            let (now, more) = rest.split_at(n.min(rest.len()));
            self.start.extend_from_slice(now);
            rest = more;
        }
        self.file.as_mut().map_or(Ok(()), |f| f.write_all(b)).map_err(|e| failed(&self.tmp, e))
    }

    pub fn end(mut self) -> Result<(), Fail> {
        self.file = None;
        if self.tmp == self.path {
            return Ok(());
        }
        std::fs::rename(&self.tmp, &self.path).map_err(|e| {
            let _ = std::fs::remove_file(&self.tmp);
            failed(&self.path, e)
        })?;
        if let Ok(m) = std::fs::metadata(&self.path) {
            self.index.add(&new_entry(self.id, size_and_time(&m), &self.start));
        }
        Ok(())
    }
}

impl Drop for Half {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

fn failed(path: &Path, e: std::io::Error) -> Fail {
    Fail::No(format!("{}: {e}", path.display()))
}

fn size_and_time(m: &Metadata) -> (u64, u64) {
    (m.len(), nanos(m.modified().unwrap_or(UNIX_EPOCH)))
}

/// Size and time of a file, and as much of its beginning as [`Found::start`] has.
fn start_of(path: &Path) -> Option<((u64, u64), Vec<u8>)> {
    let mut f = File::open(path).ok()?;
    let of = size_and_time(&f.metadata().ok()?);
    let mut start = Vec::with_capacity(4096);
    (&f).take(4096).read_to_end(&mut start).ok()?;
    // all of the head and no more (a file that lies about it does not make us take more memory than it has bytes)
    if let Some(end) = Some(start_len(&start)).filter(|&n| n > 0 && n as u64 <= of.0) {
        let had = start.len().min(end);
        start.resize(end, 0);
        f.read_exact(&mut start[had..]).ok()?;
    }
    Some((of, start))
}

impl Local {
    pub fn new(dir: &Path) -> Local {
        Local::with_index(dir, &dir.join(INDEX))
    }

    /// With the index in another place: for a look at a folder that has to stay as it is.
    pub fn with_index(dir: &Path, index: &Path) -> Local {
        Local { dir: dir.to_path_buf(), index: Arc::new(Index { path: index.to_path_buf(), now: Mutex::default() }) }
    }

    /// The only place where a name becomes a path. It may have come from another PC.
    fn path(&self, name: &str) -> Result<PathBuf, Fail> {
        let ours = name == MARK || [WHOLE, HALF].iter().any(|e| number(name, e).is_some());
        let some = || name.chars().take(40).collect::<String>();
        if ours { Ok(self.dir.join(name)) } else { Err(Fail::No(format!("{:?} is not a name that a store of conversations gives", some()))) }
    }

    /// A file to read from, and its size.
    pub fn open(&self, name: &str) -> Result<(File, u64), Fail> {
        let path = self.path(name)?;
        File::open(&path).and_then(|f| f.metadata().map(|m| (f, m.len()))).map_err(|e| failed(&path, e))
    }

    /// Begin a file for [`Files::write`]. None: the mark is gone.
    pub fn begin(&self, name: &str) -> Result<Option<Half>, Fail> {
        let path = self.path(name)?;
        let (id, tmp) = match number(name, WHOLE) {
            Some(id) => (id, self.dir.join(file(id, HALF))),
            None if name == MARK => (0, path.clone()),
            None => return Err(Fail::No(format!("{name:?} is the name of half a file"))),
        };
        if name != MARK && !self.dir.join(MARK).exists() {
            return Ok(None);
        }
        let file = File::create(&tmp).map_err(|e| failed(&tmp, e))?;
        Ok(Some(Half { file: Some(file), tmp, path, id, start: Vec::new(), index: self.index.clone() }))
    }

    /// Open these files, many at a time, and show their beginnings; the index gets them too.
    fn open_all(&self, files: &[u64], each: &mut dyn FnMut(u64, (u64, u64), &[u8]) -> bool) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let (tx, rx) = sync_channel(OPENERS);
            for _ in 0..OPENERS.min(files.len()) {
                let (tx, next) = (tx.clone(), &next);
                s.spawn(move || {
                    while let Some(&id) = files.get(next.fetch_add(1, SeqCst)) {
                        if tx.send((id, start_of(&self.dir.join(file(id, WHOLE))))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let (mut new, mut size) = (Vec::new(), 0);
            for (id, f) in rx {
                let (of, start) = f.unwrap_or_default();
                let more = each(id, of, &start);
                size += start.len();
                new.extend(new_entry(id, of, &start));
                if size >= PIECE || !more {
                    self.index.add(&new);
                    (new, size) = (Vec::new(), 0);
                }
                if !more {
                    break;
                }
            }
            self.index.add(&new);
        });
    }
}

impl Files for Local {
    fn place(&self) -> String {
        self.dir.display().to_string()
    }

    fn list(&self, each: &mut dyn FnMut(Found) -> bool) -> Result<(), String> {
        let e = |e: std::io::Error| failed(&self.dir, e).to_string();
        std::fs::create_dir_all(&self.dir).map_err(e)?;
        // the folder knows sizes and times: no file is opened for them
        let (mut files, mut half) = (HashMap::new(), Vec::new());
        for f in std::fs::read_dir(&self.dir).map_err(e)? {
            let f = f.map_err(e)?;
            let name = f.file_name().to_string_lossy().into_owned();
            if let Some(id) = number(&name, WHOLE) {
                files.insert(id, f.metadata().map_or((0, 0), |m| size_and_time(&m)));
            } else if number(&name, HALF).is_some() {
                half.push(name);
            }
        }
        let mark = start_of(&self.dir.join(MARK));
        let more = mark.as_ref().is_none_or(|((bytes, time), start)| each(Found { name: MARK, bytes: *bytes, time: *time, start }));
        if !more || !half.iter().all(|name| each(Found { name, bytes: 0, time: 0, start: &[] })) {
            return Ok(());
        }
        let mut show = |id: u64, (bytes, time): (u64, u64), start: &[u8]| each(Found { name: &file(id, WHOLE), bytes, time, start });
        if mark.is_none() {
            files.iter().all(|(&id, &of)| show(id, of, &[]));
        } else if self.index.show(&mut files, &mut show) {
            self.open_all(&files.into_keys().collect::<Vec<_>>(), &mut show);
        }
        Ok(())
    }

    fn read(&self, name: &str, _until: Instant) -> Result<Vec<u8>, Fail> {
        let path = self.path(name)?;
        std::fs::read(&path).map_err(|e| failed(&path, e))
    }

    fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail> {
        let Some(mut f) = self.begin(name)? else { return Ok(()) };
        parts.iter().try_for_each(|p| f.put(p))?;
        f.end()
    }

    fn touch(&self, name: &str, time: u64) -> Result<(), Fail> {
        let path = self.path(name)?;
        let f = File::options().write(true).open(&path);
        f.and_then(|f| f.set_modified(UNIX_EPOCH + Duration::from_nanos(time))).map_err(|e| failed(&path, e))?;
        if let Some(id) = number(name, WHOLE) {
            // (the folder's times are so fine)
            if !self.index.touch(id, time / 100 * 100) {
                // this process has not looked through the folder yet
                self.index.add(&start_of(&path).map_or(Vec::new(), |(of, start)| new_entry(id, of, &start)));
            }
        }
        Ok(())
    }

    fn delete(&self, name: &str) -> Result<(), Fail> {
        let path = self.path(name)?;
        std::fs::remove_file(&path).map_err(|e| failed(&path, e))?;
        if let Some(id) = number(name, WHOLE) {
            self.index.remove(id);
        }
        Ok(())
    }
}

/// What was found at the start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeepReport {
    pub files: usize,
    pub bytes: u64,
    /// Removed: half written, damaged, or behind one that is.
    pub damaged: usize,
    /// Removed: unused for too long, or over the size.
    pub old: usize,
}

pub struct Keep {
    files: Arc<dyn Files>,
    max_bytes: u64,
    codec: Arc<dyn PageCodec>,
    recs: HashMap<u64, Rec>,
    /// The units of all files.
    tree: Tree,
    /// When the files that nothing goes on from were used, and their numbers.
    ends: BTreeSet<(u64, u64)>,
    next: u64,
    bytes: u64,
    writer: Writer,
    /// When the other PC did not answer.
    away: Option<Instant>,
}

impl Keep {
    /// Open the store in the folder `dir` of this PC, or make one there: [`Keep::open_in`].
    pub fn open(dir: &Path, identity: Key128, max_bytes: u64, codec: Arc<dyn PageCodec>) -> Result<(Keep, KeepReport), String> {
        Keep::open_in(Arc::new(Local::new(dir)), identity, max_bytes, codec)
    }

    /// Open the store in a folder, or make one there. `identity`: of everything that changes rows or answers; a store of another one is
    /// left as it is.
    pub fn open_in(files: Arc<dyn Files>, identity: Key128, max_bytes: u64, codec: Arc<dyn PageCodec>) -> Result<(Keep, KeepReport), String> {
        let want = format!("{MARK_HEAD}{FORMAT}\n{}\n", identity.hex());
        // is the mark there, and is it ours; a file comes after the one it goes on from
        let (mut mark, mut half, mut heads) = (None, Vec::new(), BTreeMap::new());
        files.list(&mut |f| {
            if let Some(id) = number(f.name, WHOLE) {
                heads.insert(id, read_head(f.start, f.bytes, |u| short(&u)).map(|(h, _)| {
                    let states = h.states.iter().map(|s| (s.0, s.1)).collect();
                    (Rec { parent: h.parent, from: h.from, node: 0, states, bytes: f.bytes, used: f.time, kids: 0 }, h.units)
                }));
            } else if f.name == MARK {
                mark = Some(f.start == want.as_bytes());
            } else {
                half.push(f.name.to_string());
            }
            mark != Some(false)
        })?;
        match mark {
            Some(true) => {}
            Some(false) => return Err(format!("{} holds conversations of another model, other settings or another format; they are left alone (use another folder, or dsrs forget)", files.place())),
            None if !heads.is_empty() => return Err(format!("{} holds conversation files but no {MARK}; they are left alone", files.place())),
            None => files.write(MARK, &[want.as_bytes()]).map_err(|e| e.to_string())?,
        }
        for name in &half {
            let _ = files.delete(name);
        }
        let writer = Writer::start(files.clone());
        let mut keep = Keep { files, max_bytes, codec, recs: HashMap::new(), tree: Tree::new(), ends: BTreeSet::new(), next: 1, bytes: 0, writer, away: None };
        let mut report = KeepReport { damaged: half.len(), ..Default::default() };
        for (id, head) in heads {
            keep.next = id + 1;
            let fits = |r: &Rec| match r.parent {
                0 => r.from == 0,
                p => p < id && keep.recs.get(&p).is_some_and(|p| p.from < r.from && r.from <= keep.tree.end(p.node)),
            };
            match head.filter(|h| fits(&h.0)) {
                Some((rec, ids)) => keep.put(id, rec, &ids),
                None => {
                    keep.writer.send(Job::Delete(file(id, WHOLE)));
                    report.damaged += 1;
                }
            }
        }
        let before = keep.recs.len();
        let cut = nanos(SystemTime::now()).saturating_sub(MAX_AGE.as_nanos() as u64);
        while let Some(id) = keep.oldest().filter(|id| keep.recs[id].used < cut || keep.bytes > max_bytes) {
            keep.remove(id);
        }
        (report.old, report.files, report.bytes) = (before - keep.recs.len(), keep.recs.len(), keep.bytes);
        Ok((keep, report))
    }

    /// The file that nothing goes on from and that was used the longest ago.
    fn oldest(&self) -> Option<u64> {
        self.ends.first().map(|e| e.1)
    }

    /// Take a file in, whose units are `ids`.
    fn put(&mut self, id: u64, mut rec: Rec, ids: &[u32]) {
        let mut node = 0;
        if let Some(p) = self.recs.get_mut(&rec.parent) {
            node = p.node;
            p.kids += 1;
            self.ends.remove(&(p.used, rec.parent));
        }
        rec.node = self.tree.insert(node, rec.from, ids, (rec.used, id));
        self.ends.insert((rec.used, id));
        self.bytes += rec.bytes;
        self.recs.insert(id, rec);
    }

    fn remove(&mut self, id: u64) {
        if let Some(r) = self.recs.remove(&id) {
            self.tree.remove(r.node, id);
            self.ends.remove(&(r.used, id));
            self.bytes -= r.bytes;
            if let Some(p) = self.recs.get_mut(&r.parent) {
                p.kids -= 1;
                if p.kids == 0 {
                    self.ends.insert((p.used, r.parent));
                }
            }
            self.writer.send(Job::Delete(file(id, WHOLE)));
        }
    }

    /// A file and all that go on from it: it is damaged, or was never written.
    fn remove_from(&mut self, id: u64) {
        let before = self.recs.get(&id).map_or(0, |r| r.parent);
        // (they have higher numbers than the ones they go on from)
        let mut later: Vec<u64> = self.recs.keys().copied().filter(|&k| k > id).collect();
        later.sort_unstable();
        let mut all = BTreeSet::from([id]);
        for k in later {
            if all.contains(&self.recs[&k].parent) {
                all.insert(k);
            }
        }
        all.into_iter().rev().for_each(|id| self.remove(id));
        // the conversation is in use, and this is where it ends now
        self.touch(before);
    }

    /// A file that could not be written is not there, and those that go on from it are of no use. If that was for want of room the store has to do
    /// with what it has: from now on something old goes for what is new.
    fn settle(&mut self) {
        let lost = std::mem::take(&mut *lock(&self.writer.lost));
        for (id, full) in lost {
            self.remove_from(id);
            if full {
                self.max_bytes = self.max_bytes.min(self.bytes);
            }
        }
    }

    /// The file that has the most of the beginning of `ids`, how much of it that is (with the files before it), and the node of the tree
    /// where it ends. Of several files it is the one of the conversation that was used last.
    fn find(&self, ids: &[u32]) -> Option<(usize, u64, u32)> {
        let (n, node) = self.tree.find(ids);
        let mut id = self.tree.last(node);
        while self.recs.get(&id)?.from >= n {
            id = self.recs[&id].parent;
        }
        Some((n, id, node))
    }

    /// A file and those before it, the first one first.
    fn chain(&self, mut id: u64) -> Vec<u64> {
        let mut v = Vec::new();
        while let Some(r) = self.recs.get(&id) {
            v.push(id);
            id = r.parent;
        }
        v.reverse();
        v
    }

    /// A conversation is used: it is enough to note that of the last file. Those before it go after it in any case.
    fn touch(&mut self, id: u64) {
        let now = nanos(SystemTime::now());
        if let Some(r) = self.recs.get_mut(&id) {
            if self.ends.remove(&(r.used, id)) {
                self.ends.insert((now, id));
            }
            r.used = now;
            self.tree.touch(r.node, (now, id));
            self.writer.send(Job::Touch(id, now));
        }
    }

    /// Keep what the store just got: `page` and `points` are of `units[from..]`, `units` being the conversation up to their end. Returns
    /// at once; the thread encodes and writes.
    pub fn add(&mut self, units: &[Unit], from: usize, page: Arc<dyn KvPage>, points: Vec<NewPoint>) {
        self.settle();
        let ids: Vec<u32> = units.iter().map(short).collect();
        let mut parent = 0;
        if let Some((n, best, node)) = self.find(&ids) {
            // nothing new: the units are all there, and every state lies on the way to them
            // (a whole state does for a part of one, not the other way round)
            let does = |p: &NewPoint, &(pos, kind): &(usize, PointKind)| pos == p.pos && (kind == PointKind::F || p.kind == PointKind::M);
            let on = |r: &Rec, p: &NewPoint| r.states.iter().any(|s| does(p, s)) && self.tree.on(r.node, p.pos) == self.tree.on(node, p.pos);
            if n == units.len() && points.iter().all(|p| self.chain(best).iter().any(|id| on(&self.recs[id], p))) {
                return self.touch(best);
            }
            if n >= from {
                parent = best;
                while self.recs.get(&parent).is_some_and(|r| r.from >= from) {
                    parent = self.recs[&parent].parent;
                }
            }
        }
        // without what lies before them the rows are of no use
        if from >= units.len() || (from > 0 && parent == 0) {
            return;
        }
        let states: u64 = points.iter().map(|p| p.page.bytes() as u64).sum();
        let bytes = page.bytes() as u64 + states + 5 * (units.len() - from) as u64 + 128;
        let waiting = self.writer.queued.load(SeqCst);
        if bytes > self.max_bytes || (waiting > 0 && waiting + bytes > QUEUE) {
            return;
        }
        let prefix = prefixes(units, &[from])[0];
        let mut head = Vec::new();
        head.extend_from_slice(&parent.to_le_bytes());
        head.extend_from_slice(&(from as u64).to_le_bytes());
        head.extend_from_slice(&prefix.to_bytes());
        head.extend_from_slice(&((units.len() - from) as u32).to_le_bytes());
        units[from..].iter().for_each(|u| put_unit(&mut head, u));
        let states = points.iter().map(|p| (p.pos, p.kind)).collect();
        let id = self.next;
        self.next += 1;
        self.put(id, Rec { parent, from, node: 0, states, bytes, used: nanos(SystemTime::now()), kids: 0 }, &ids[from..]);
        // (first the room for it)
        while self.bytes > self.max_bytes {
            let Some(old) = self.oldest() else { break };
            self.remove(old);
        }
        if self.recs.contains_key(&id) {
            self.writer.queued.fetch_add(bytes, SeqCst);
            self.writer.send(Job::Write(id, Record { head, page, points, queued: bytes }));
            self.touch(id);
        }
    }

    /// Put into the store what is here of the beginning of `units` and not there. Returns how far the beginning that was brought goes
    /// (0: nothing was). A damaged file is removed, with those that go on from it.
    pub fn bring(&mut self, store: &mut Store, units: &[Unit], now: f64) -> usize {
        if self.away.is_some_and(|t| t.elapsed() < PAUSE) {
            return 0;
        }
        self.settle();
        self.bring_until(store, units, now, Instant::now() + PATIENCE)
    }

    fn bring_until(&mut self, store: &mut Store, units: &[Unit], now: f64, until: Instant) -> usize {
        let have = store.plan(units).raw_match;
        let ids: Vec<u32> = units.iter().map(short).collect();
        let Some((_, best, _)) = self.find(&ids).filter(|f| f.0 > have) else { return 0 };
        let chain = self.chain(best);
        let from: Vec<usize> = chain.iter().map(|id| self.recs[id].from).collect();
        let before = prefixes(units, &from);
        let mut brought = 0;
        for (k, &id) in chain.iter().enumerate() {
            let (from, end) = (from[k], self.tree.end(self.recs[&id].node));
            if end <= have {
                continue;
            }
            let read = self.files.read(&file(id, WHOLE), until);
            if let Err(Fail::Away(e)) = &read {
                eprintln!("warning: a conversation does not come back from {}: {e}; for {} s no other one is asked for", self.files.place(), PAUSE.as_secs());
                self.away = Some(Instant::now());
                break;
            }
            let Some((head, page, points)) = read.ok().and_then(|f| read_file(&f, self.codec.as_ref())) else {
                // one that the thread has not written yet is no damage
                if self.writer.queued.load(SeqCst) == 0 {
                    // the others may still have some of it
                    self.remove_from(id);
                    return self.bring_until(store, units, now, until).max(brought);
                }
                break;
            };
            // The file itself says behind what its rows belong, and the store looks whether it has all these units. (One that does not fit is no damaged
            // one.)
            let fits = (head.from, head.prefix) == (from, before[k]);
            if !fits || store.put_rows(&units[..from], RowsCommit { units: &head.units, page, points }, now).is_err() {
                break;
            }
            brought = from + lcp(&head.units, &units[from..]);
        }
        self.touch(best);
        brought
    }

    /// Wait until everything has reached the disk.
    pub fn sync(&self) {
        let (ack, done) = channel();
        self.writer.send(Job::Barrier(ack));
        let _ = done.recv();
    }

    /// Delete what a store wrote into `dir`, and nothing else. Returns how many files of conversations it had.
    pub fn forget(dir: &Path) -> Result<usize, String> {
        if !std::fs::read_to_string(dir.join(MARK)).is_ok_and(|m| m.starts_with(MARK_HEAD)) {
            return Err(format!("{} is not a store of conversations: nothing was deleted", dir.display()));
        }
        let mut n = 0;
        for name in names(dir)? {
            let conversation = number(&name, WHOLE).is_some() || number(&name, HALF).is_some();
            if conversation || name == INDEX {
                std::fs::remove_file(dir.join(&name)).map_err(|e| format!("{name}: {e}"))?;
                n += conversation as usize;
            }
        }
        std::fs::remove_file(dir.join(MARK)).map_err(|e| format!("{MARK}: {e}"))?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    //! The folder alone, and one that is away. What a store does with its files: tests/common/keep.rs.
    use super::*;
    use crate::page::fake::{make_page, prefix_hashes, FakeCodec};
    use crate::store::StoreConfig;
    use crate::unit::units_from_tokens;
    use std::sync::atomic::AtomicUsize;

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dsrs-files-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn only_names_that_a_store_gives() {
        let d = folder("names");
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let outside = folder("names-outside.conv");
        std::fs::write(&outside, b"mine").unwrap();
        let l = Local::new(&d);
        l.write(MARK, &[b"m"]).unwrap();
        l.write("00000000000000ab.conv", &[b"on", b"e"]).unwrap();
        assert_eq!(l.read("00000000000000ab.conv", Instant::now()), Ok(b"one".to_vec()));
        let up = format!("..\\{}", outside.file_name().unwrap().to_str().unwrap());
        let bad = [
            "", ".", "..", "x", "ab.conv", ".conv", ".conv.tmp", "store.dsrs ", "store.dsrs.tmp", "STORE.DSRS", "NUL", "0000000000000000.conv",
            "00000000000000AB.conv",
            "+0000000000000ab.conv", "000000000000000ab.conv", "00000000000000ab.conv:x", "00000000000000ab.conv.", "00000000000000ab.conv.conv.tmp",
            "./00000000000000ab.conv", "sub/00000000000000ab.conv", "sub\\00000000000000ab.conv", "../00000000000000ab.conv", "C:00000000000000ab.conv",
            "C:\\00000000000000ab.conv", "\\\\?\\C:\\x.conv",
            &up, outside.to_str().unwrap(),
        ];
        for name in bad {
            let refused = |r: Result<(), Fail>| assert!(matches!(&r, Err(Fail::No(e)) if e.contains("not a name")), "{name:?}: {r:?}");
            refused(l.read(name, Instant::now()).map(|_| ()));
            refused(l.open(name).map(|_| ()));
            refused(l.write(name, &[b"bad"]));
            refused(l.touch(name, 0));
            refused(l.delete(name));
        }
        // half a file can be deleted, but nobody writes one under this name
        assert!(l.write("00000000000000ab.conv.tmp", &[b"bad"]).is_err());
        assert_eq!(std::fs::read(&outside).unwrap(), b"mine");
        let mut left = names(&d).unwrap();
        left.sort();
        assert_eq!(left, ["00000000000000ab.conv", MARK, "sub"]);
        // a file that has not come to its end goes away again
        let mut h = l.begin("00000000000000ac.conv").unwrap().unwrap();
        h.put(b"abc").unwrap();
        assert!(d.join("00000000000000ac.conv.tmp").exists());
        drop(h);
        std::fs::create_dir(d.join("00000000000000ae.conv")).unwrap();
        assert!(l.write("00000000000000ae.conv", &[b"its name is taken"]).is_err());
        std::fs::remove_dir(d.join("00000000000000ae.conv")).unwrap();
        assert_eq!(names(&d).unwrap().len(), 3);
        // without the mark nothing is written, and that is no error
        l.delete(MARK).unwrap();
        l.write("00000000000000ad.conv", &[b"bad"]).unwrap();
        assert_eq!(names(&d).unwrap().len(), 2);
        std::fs::remove_dir_all(&d).unwrap();
        std::fs::remove_file(&outside).unwrap();
    }

    /// The entries of an index that are whole are found, whatever lies between them.
    #[test]
    fn an_index_with_damage_between_its_entries() {
        let path = folder("entries");
        let e = |id: u64, n: usize| entry(id, 5, 6, &vec![id as u8; n]);
        // the second one is longer than a piece
        let all = [e(1, 10), e(2, 5_000_000), e(3, 70), e(4, 0)];
        // half an entry, the end of one, half a sign, and signs with lengths that cannot be or go beyond what follows
        let long = |n: u32| [&SIGN[..], &[0; 8], &n.to_le_bytes(), &[7; 30]].concat();
        let between = [
            Vec::new(), all[2][..50].to_vec(), all[1][..4_999_999].to_vec(), all[1][9..].to_vec(), SIGN[..5].to_vec(), SIGN.repeat(3), vec![0xff; 9_000_000],
            long(u32::MAX), long(60 << 20), long(5_000_000), long(100),
        ];
        for (k, x) in between.iter().enumerate() {
            let (mut file, mut want, mut found) = (x.clone(), Vec::new(), Vec::new());
            for e in &all {
                want.push((file.len() as u64, fields(e).1, e.len()));
                file.extend([&e[..], x].concat());
            }
            std::fs::write(&path, file).unwrap();
            let mut f = File::open(&path).unwrap();
            entries(&mut f, &mut |place, e| {
                found.push((place, fields(e).1, e.len()));
                true
            })
            .unwrap();
            assert_eq!(found, want, "{k}");
            // and no further than wanted
            let mut n = 0;
            entries(&mut f, &mut |_, _| (n += 1, n < 2).1).unwrap();
            assert_eq!(n, 2);
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// A folder of a PC that can be away, and how often it was asked for a file. What is written may have to fit into so many bytes, or be refused.
    struct Shaky {
        files: Local,
        away: AtomicBool,
        reads: AtomicUsize,
        room: AtomicU64,
        no: AtomicBool,
    }

    impl Shaky {
        fn new(d: &Path) -> Arc<Shaky> {
            Arc::new(Shaky { files: Local::new(d), away: AtomicBool::new(false), reads: AtomicUsize::new(0), room: AtomicU64::new(u64::MAX), no: AtomicBool::new(false) })
        }

        fn there(&self) -> Result<&Local, Fail> {
            if self.away.load(SeqCst) { Err(Fail::Away("nobody there".into())) } else { Ok(&self.files) }
        }
    }

    impl Files for Shaky {
        fn place(&self) -> String {
            self.files.place()
        }
        fn list(&self, each: &mut dyn FnMut(Found) -> bool) -> Result<(), String> {
            self.there().map_err(|e| e.to_string())?.list(each)
        }
        fn read(&self, name: &str, until: Instant) -> Result<Vec<u8>, Fail> {
            self.reads.fetch_add(1, SeqCst);
            self.there()?.read(name, until)
        }
        fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail> {
            let there = std::fs::read_dir(&self.files.dir).unwrap().map(|f| f.unwrap().metadata().unwrap().len()).sum::<u64>();
            if there + parts.iter().map(|p| p.len() as u64).sum::<u64>() > self.room.load(SeqCst) {
                return Err(failed(&self.files.dir, std::io::Error::from_raw_os_error(112)));
            }
            if self.no.load(SeqCst) {
                return Err(Fail::No("not today".into()));
            }
            self.there()?.write(name, parts)
        }
        fn touch(&self, name: &str, time: u64) -> Result<(), Fail> {
            self.there()?.touch(name, time)
        }
        fn delete(&self, name: &str) -> Result<(), Fail> {
            self.there()?.delete(name)
        }
    }

    #[test]
    fn a_pc_that_is_away_costs_nothing_but_time() {
        let d = folder("away");
        let f = Shaky::new(&d);
        let open = || Keep::open_in(f.clone(), Key128(1, 2), 1 << 30, Arc::new(FakeCodec));
        let units = units_from_tokens(&(0..900).collect::<Vec<_>>());
        let add = |k: &mut Keep, from: usize, to: usize| k.add(&units[..to], from, make_page(&prefix_hashes(&units), from, to, 16), Vec::new());
        let bring = |k: &mut Keep| k.bring(&mut Store::new(StoreConfig::default()), &units, 0.0);
        let on_disk = || names(&d).unwrap().iter().filter(|n| number(n, WHOLE).is_some()).count();
        let mut k = open().unwrap().0;
        add(&mut k, 0, 600);
        k.sync();
        // it is asked once, and then for some time not again; nothing is taken for damaged
        f.away.store(true, SeqCst);
        assert_eq!((bring(&mut k), bring(&mut k), f.reads.load(SeqCst)), (0, 0, 1));
        // the thread waits with what it has to write until the PC is back
        let t0 = Instant::now();
        add(&mut k, 600, 800);
        assert!(t0.elapsed() < Duration::from_millis(500), "{:?}", t0.elapsed());
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(on_disk(), 1);
        f.away.store(false, SeqCst);
        k.sync();
        assert_eq!(on_disk(), 2);
        assert_eq!(bring(&mut k), 0);
        k.away = None;
        assert_eq!(bring(&mut k), 800);
        // a store that ends does not wait, whatever is queued
        f.away.store(true, SeqCst);
        add(&mut k, 800, 900);
        (0..50).for_each(|_| k.touch(1));
        let t0 = Instant::now();
        drop(k);
        assert!(t0.elapsed() < 3 * AGAIN, "{:?}", t0.elapsed());
        assert!(open().err().unwrap().contains("nobody there"));
        f.away.store(false, SeqCst);
        assert_eq!(bring(&mut open().unwrap().0), 800);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_file_that_cannot_be_written() {
        let d = folder("full");
        let f = Shaky::new(&d);
        let open = || Keep::open_in(f.clone(), Key128(1, 2), 1 << 30, Arc::new(FakeCodec)).unwrap();
        let talk = |s: u32| units_from_tokens(&(s * 1000..s * 1000 + 700).collect::<Vec<_>>());
        let add = |k: &mut Keep, u: &[Unit], from: usize| {
            k.add(u, from, make_page(&prefix_hashes(u), from, u.len(), 16), Vec::new());
            k.sync();
        };
        let bring = |k: &mut Keep, u: &[Unit]| k.bring(&mut Store::new(StoreConfig::default()), u, 0.0);
        // a disk that has room for some of them: the newest ones are there, but for the one that found it full
        f.room.store(100_000, SeqCst);
        let mut k = open().0;
        (0..12).for_each(|s| add(&mut k, &talk(s), 0));
        drop(k);
        let (mut k, r) = open();
        assert!(r.damaged == 0 && (3..=6).contains(&r.files), "{r:?}");
        let there: Vec<u32> = (0..12).filter(|&s| bring(&mut k, &talk(s)) == 700).collect();
        assert!(there.len() == r.files && there.ends_with(&[9, 10, 11]), "{there:?}");
        // one that is refused for another reason: what goes on from it is not written, until it is all there again; and what it goes on from
        // stays, as the last one that was used
        f.room.store(u64::MAX, SeqCst);
        let (u, n) = (talk(20), names(&d).unwrap().len());
        add(&mut k, &u[..400], 0);
        add(&mut k, &talk(21), 0);
        f.no.store(true, SeqCst);
        add(&mut k, &u[..500], 400);
        f.no.store(false, SeqCst);
        add(&mut k, &u[..600], 500);
        assert_eq!((names(&d).unwrap().len(), k.ends.last().unwrap().1), (n + 2, k.next - 3));
        assert_eq!(bring(&mut k, &u), 400);
        add(&mut k, &u[..600], 400);
        add(&mut k, &u, 600);
        assert_eq!((names(&d).unwrap().len(), bring(&mut k, &u)), (n + 4, 700));
        drop(k);
        assert_eq!(open().1.damaged, 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A folder that is only made up: it shows what is in it, and takes what comes.
    struct MadeUp(Vec<(String, u64, u64, Vec<u8>)>);

    impl Files for MadeUp {
        fn place(&self) -> String {
            "nowhere".into()
        }
        fn list(&self, each: &mut dyn FnMut(Found) -> bool) -> Result<(), String> {
            self.0.iter().all(|f| each(Found { name: &f.0, bytes: f.1, time: f.2, start: &f.3 }));
            Ok(())
        }
        fn read(&self, _: &str, _: Instant) -> Result<Vec<u8>, Fail> {
            Err(Fail::Away("made up".into()))
        }
        fn write(&self, _: &str, _: &[&[u8]]) -> Result<(), Fail> {
            Ok(())
        }
        fn touch(&self, _: &str, _: u64) -> Result<(), Fail> {
            Ok(())
        }
        fn delete(&self, _: &str) -> Result<(), Fail> {
            Ok(())
        }
    }

    /// What 150,000 files cost at the start and at each request. `cargo test --release -p ds-state --lib many_files -- --ignored --nocapture`
    #[test]
    #[ignore = "takes 3 GB of RAM"]
    fn many_files() {
        const N: usize = 150_000;
        let mut x = 7u64;
        let mut draw = move |n: usize| {
            (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
            (x % n as u64) as usize
        };
        /// Its last file, how long it is, and the hash up to there.
        #[derive(Clone)]
        struct Talk(u64, usize, Hasher128);
        let (id, now) = (Key128(1, 2), nanos(SystemTime::now()));
        let nothing = Talk(0, 0, Hasher128::new(Key128(0x4b45_4550, 1)));
        let words = |draw: &mut dyn FnMut(usize) -> usize, n: usize| (0..n).map(|_| Unit::Tok(draw(129_000) as u32)).collect::<Vec<_>>();
        let system = [15_000, 6_000, 20_000].map(|n| words(&mut draw, n));
        let (mut talks, mut long, mut bytes) = (vec![nothing.clone()], Vec::new(), 0);
        let mut all = vec![(MARK.to_string(), 0, 0, format!("{MARK_HEAD}{FORMAT}\n{}\n", id.hex()).into_bytes())];
        for k in 1..=N {
            // the first three files are system prompts; then of 100 files 4 begin with one of these once more, 26 begin a conversation behind one of
            // them and 70 go on with a conversation. The first conversation of all goes on and on
            let own = words(&mut draw, if k % 200 == 0 { 400 } else { 100 + k % 2000 });
            let (begin, more) = match draw(100) {
                _ if k <= 3 => (Some(nothing.clone()), system[k - 1].clone()),
                _ if k % 200 == 0 => (None, own),
                0..4 => (Some(nothing.clone()), [&system[k % 3][..], &own].concat()),
                n if n < 30 || talks.len() < 5 => (Some(talks[1 + k % 3].clone()), own),
                _ => (None, own),
            };
            let t = match begin {
                Some(b) => {
                    talks.push(b);
                    talks.len() - 1
                }
                None if k % 200 == 0 => 0,
                None => 4 + draw(talks.len() - 4),
            };
            let Talk(parent, end, hash) = &mut talks[t];
            let mut head = [&parent.to_le_bytes()[..], &(*end as u64).to_le_bytes(), &hash.finish().to_bytes(), &(more.len() as u32).to_le_bytes()].concat();
            more.iter().for_each(|u| put_unit(&mut head, u));
            more.iter().for_each(|u| u.feed(hash));
            (*parent, *end) = (k as u64, *end + more.len());
            let (page, state) = (1000 * more.len() as u64, 1_000_000u64);
            head.extend([&page.to_le_bytes()[..], &1u32.to_le_bytes(), &(*end as u64 - 8).to_le_bytes(), &[1], &state.to_le_bytes()].concat());
            let start = [&MAGIC[..], &(head.len() as u32).to_le_bytes(), &head, &hash_bytes(&head).to_bytes()].concat();
            let size = start.len() as u64 + page + state + 16;
            bytes += size;
            all.push((file(k as u64, WHOLE), size, now - (N - k) as u64 * 1_000_000_000, start));
            if t == 0 {
                long.extend(more);
            }
        }
        println!("{N} files of {:.0} GB, {:.0} MB of heads, {} conversations", bytes as f64 / 1e9, all.iter().map(|f| f.3.len()).sum::<usize>() as f64 / 1e6, talks.len() - 1);
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let files = Arc::new(MadeUp(all));
        let t = Instant::now();
        let (mut k, r) = Keep::open_in(files, id, bytes, Arc::new(FakeCodec)).unwrap();
        println!("start: {r:?} in {:.0} ms", ms(t));
        assert_eq!((r.files, r.damaged), (N, 0));
        let there = [&long[..], &words(&mut draw, 50)].concat();
        let behind = [&system[0][..], &words(&mut draw, 285_000)].concat();
        let new = words(&mut draw, 300_000);
        for (what, units, most) in [("goes on with a conversation", &there, long.len()), ("begins like many others", &behind, 15_000), ("is new", &new, 0)] {
            let (t, mut n) = (Instant::now(), 0);
            for _ in 0..20 {
                let ids: Vec<u32> = units.iter().map(short).collect();
                n = k.find(&ids).map_or(0, |f| f.0);
            }
            println!("a prompt of {} tokens that {what}: {:.2} ms to find {n} of it", units.len(), ms(t) / 20.0);
            assert_eq!(n, most);
        }
        // turn after turn; for each one something old goes
        let (mut units, mut all) = (long, Vec::new());
        for _ in 0..100 {
            let from = units.len();
            units.extend(words(&mut draw, 1000));
            let page = Arc::new(crate::page::fake::FakePage { row_bytes: 1000, data: vec![0; 1_000_000] });
            let t = Instant::now();
            k.add(&units, from, page, Vec::new());
            all.push(ms(t));
        }
        all.sort_by(f64::total_cmp);
        println!("to add a turn to it: median {:.2} ms, at most {:.2}; {} files left", all[50], all[99], k.recs.len());
        k.sync();
    }
}
