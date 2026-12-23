//! The conversations on the disk, for after a restart. Every commit of rows makes one file: the new units, their compressed rows and states,
//! and which file holds what lies before them. At the start only the heads are read (units and sizes); rows and states are read when a
//! prompt begins like theirs. A thread of its own does all the writing. The files hold the text of the conversations.
//!
//! The folder ([`Files`]) may be on another PC. What is in it, how old that is and what is deleted is known and decided here all the same.
//!
//! A file: `DSKEEP01`, the length of the head (u32), the head, its hash, the page and the states, their hash.

use crate::key::{hash_bytes, Hasher128, Key128};
use crate::page::{KvPage, PageCodec};
use crate::persist::{put_unit, Rd};
use crate::store::{NewPoint, PointKind, RowsCommit, Store};
use crate::unit::Unit;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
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
/// In [`Rec::ids`]: not a token, but the picture unit of this number in [`Rec::pics`].
const PIC: u32 = 1 << 31;

/// What is known of a file without reading its rows.
struct Rec {
    /// The file that holds what lies before (0: nothing does).
    parent: u64,
    from: usize,
    /// Hash of the units before `from`.
    prefix: Key128,
    /// The units from `from` on, four bytes a token.
    ids: Vec<u32>,
    pics: Vec<(Key128, u32)>,
    /// Positions and kinds of its states.
    states: Vec<(usize, PointKind)>,
    bytes: u64,
    /// Nanoseconds since 1970; on the disk it is the time of the file.
    used: u64,
    kids: u32,
}

impl Rec {
    /// How many of `units`, which begin at its `from`, are its own.
    fn matched(&self, units: &[Unit]) -> usize {
        let same = |&(u, &i): &(&Unit, &u32)| match *u {
            Unit::Tok(t) => t == i,
            Unit::Pic { key, idx } => i & PIC != 0 && self.pics.get((i & !PIC) as usize) == Some(&(key, idx)),
        };
        units.iter().zip(&self.ids).take_while(same).count()
    }

    fn units(&self) -> Vec<Unit> {
        let unit = |&i: &u32| if i & PIC == 0 { Unit::Tok(i) } else { self.pics.get((i & !PIC) as usize).map_or(Unit::Tok(i), |&(key, idx)| Unit::Pic { key, idx }) };
        self.ids.iter().map(unit).collect()
    }

    fn set_units(&mut self, units: &[Unit]) {
        for u in units {
            match *u {
                Unit::Tok(t) => self.ids.push(t),
                Unit::Pic { key, idx } => {
                    self.ids.push(PIC | self.pics.len() as u32);
                    self.pics.push((key, idx));
                }
            }
        }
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

/// Length of each part of a body: the page, then the states with their positions.
struct Lens {
    page: u64,
    states: Vec<(usize, PointKind, u64)>,
}

/// A head: what a [`Rec`] is made of, and how the body is cut.
fn parse_head(head: &[u8]) -> Option<(Rec, Lens)> {
    let mut r = Rd(head, 0);
    let (parent, from, prefix) = (r.u64().ok()?, r.u64().ok()? as usize, r.key().ok()?);
    let mut units = Vec::new();
    for _ in 0..r.u32().ok()? {
        units.push(r.unit().ok()?);
    }
    let page = r.u64().ok()?;
    let mut states = Vec::new();
    for _ in 0..r.u32().ok()? {
        let pos = r.u64().ok()? as usize;
        let kind = if r.u8().ok()? == 0 { PointKind::M } else { PointKind::F };
        states.push((pos, kind, r.u64().ok()?));
    }
    let mut rec = Rec { parent, from, prefix, ids: Vec::new(), pics: Vec::new(), states: states.iter().map(|s| (s.0, s.1)).collect(), bytes: 0, used: 0, kids: 0 };
    rec.set_units(&units);
    (r.1 == head.len() && !units.is_empty()).then_some((rec, Lens { page, states }))
}

/// Bytes of the head of a file that begins so.
fn head_len(start: &[u8]) -> Option<usize> {
    let n = start.strip_prefix(MAGIC)?.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*n) as usize)
}

/// Read the head of a file and see that the file is as long as it says.
fn read_head(f: &Found) -> Option<Rec> {
    let n = head_len(f.start)?;
    let (head, hash) = f.start.get(12..12 + n + 16)?.split_at(n);
    let (mut rec, lens) = parse_head(head).filter(|_| hash_bytes(head) == Key128::from_bytes(hash))?;
    let body = lens.states.iter().try_fold(lens.page, |a, s| a.checked_add(s.2))?;
    if body.checked_add(12 + n as u64 + 32) != Some(f.bytes) {
        return None;
    }
    rec.bytes = f.bytes;
    rec.used = f.time;
    Some(rec)
}

/// The rows and states of a whole file.
fn read_body(file: &[u8], codec: &dyn PageCodec) -> Option<(Arc<dyn KvPage>, Vec<NewPoint>)> {
    let n = head_len(file)?;
    let (rec, lens) = parse_head(file.get(12..12 + n)?)?;
    let body = file.get(12 + n + 16..file.len().checked_sub(16)?)?;
    if hash_bytes(body) != Key128::from_bytes(&file[file.len() - 16..]) {
        return None;
    }
    let (page, mut rest) = body.split_at_checked(lens.page as usize)?;
    let page = codec.decode_page(rec.ids.len(), page)?;
    let mut points = Vec::new();
    for (pos, kind, len) in lens.states {
        let (blob, more) = rest.split_at_checked(len as usize)?;
        points.push(NewPoint { pos, kind, page: codec.decode_blob(blob)? });
        rest = more;
    }
    Some((page, points))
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
        let (queued, ending) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (waiting, end) = (queued.clone(), ending.clone());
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
                if let Job::Write(_, w) = &job {
                    if let Some(e) = r.err().filter(|_| !std::mem::replace(&mut told, true)) {
                        eprintln!("warning: a conversation could not be kept in {}: {e}", files.place());
                    }
                    waiting.fetch_sub(w.queued, SeqCst);
                }
            }
        });
        Writer { tx: Some(tx), handle: Some(handle), queued, ending }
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

fn nanos(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// The name of a file of the store.
fn file(id: u64, ending: &str) -> String {
    format!("{id:016x}{ending}")
}

/// The number of a file of the store, from its name and its ending. It has to be the very name that [`file`] gives.
fn number(name: &str, ending: &str) -> Option<u64> {
    let id = u64::from_str_radix(name.strip_suffix(ending)?, 16).ok()?;
    (id > 0 && file(id, ending) == name).then_some(id)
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
    /// Make the folder if there is none, and show what a store has left in it.
    fn list(&self, each: &mut dyn FnMut(Found)) -> Result<(), String>;
    /// A whole file. `until`: how long to wait for another PC.
    fn read(&self, name: &str, until: Instant) -> Result<Vec<u8>, Fail>;
    /// Write a file; it has its name only when it is whole. Without the mark nothing but the mark is written: the store was forgotten under
    /// our feet.
    fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail>;
    /// The file was used at this time, in nanoseconds since 1970.
    fn touch(&self, name: &str, time: u64) -> Result<(), Fail>;
    fn delete(&self, name: &str) -> Result<(), Fail>;
}

/// A folder of this PC.
pub struct Local(PathBuf);

/// A file that is being written. It goes away again if it does not come to its end.
pub struct Half {
    file: Option<File>,
    /// Its name until then, and its own.
    tmp: PathBuf,
    path: PathBuf,
}

impl Half {
    pub fn put(&mut self, b: &[u8]) -> Result<(), Fail> {
        self.file.as_mut().map_or(Ok(()), |f| f.write_all(b)).map_err(|e| failed(&self.tmp, e))
    }

    pub fn end(mut self) -> Result<(), Fail> {
        self.file = None;
        if self.tmp == self.path { Ok(()) } else { std::fs::rename(&self.tmp, &self.path).map_err(|e| failed(&self.path, e)) }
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

/// Size and time of a file, and as much of its beginning as [`Found::start`] has.
fn start_of(path: &Path) -> Option<(u64, u64, Vec<u8>)> {
    let mut f = File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let mut start = Vec::with_capacity(4096);
    (&f).take(4096).read_to_end(&mut start).ok()?;
    // all of the head and no more (a file that lies about it does not make us take more memory than it has bytes)
    if let Some(end) = head_len(&start).map(|n| 12 + n + 16).filter(|&end| end as u64 <= meta.len()) {
        let had = start.len().min(end);
        start.resize(end, 0);
        f.read_exact(&mut start[had..]).ok()?;
    }
    Some((meta.len(), nanos(meta.modified().unwrap_or(UNIX_EPOCH)), start))
}

impl Local {
    pub fn new(dir: &Path) -> Local {
        Local(dir.to_path_buf())
    }

    /// The only place where a name becomes a path. It may have come from another PC.
    fn path(&self, name: &str) -> Result<PathBuf, Fail> {
        let ours = name == MARK || [WHOLE, HALF].iter().any(|e| number(name, e).is_some());
        let some = || name.chars().take(40).collect::<String>();
        if ours { Ok(self.0.join(name)) } else { Err(Fail::No(format!("{:?} is not a name that a store of conversations gives", some()))) }
    }

    /// A file to read from, and its size.
    pub fn open(&self, name: &str) -> Result<(File, u64), Fail> {
        let path = self.path(name)?;
        File::open(&path).and_then(|f| f.metadata().map(|m| (f, m.len()))).map_err(|e| failed(&path, e))
    }

    /// Begin a file for [`Files::write`]. None: the mark is gone.
    pub fn begin(&self, name: &str) -> Result<Option<Half>, Fail> {
        let path = self.path(name)?;
        let tmp = match number(name, WHOLE) {
            Some(id) => self.0.join(file(id, HALF)),
            None if name == MARK => path.clone(),
            None => return Err(Fail::No(format!("{name:?} is the name of half a file"))),
        };
        if name != MARK && !self.0.join(MARK).exists() {
            return Ok(None);
        }
        let file = File::create(&tmp).map_err(|e| failed(&tmp, e))?;
        Ok(Some(Half { file: Some(file), tmp, path }))
    }
}

impl Files for Local {
    fn place(&self) -> String {
        self.0.display().to_string()
    }

    fn list(&self, each: &mut dyn FnMut(Found)) -> Result<(), String> {
        std::fs::create_dir_all(&self.0).map_err(|e| failed(&self.0, e).to_string())?;
        for name in names(&self.0)? {
            if let Ok(path) = self.path(&name) {
                let (bytes, time, start) = start_of(&path).unwrap_or_default();
                each(Found { name: &name, bytes, time, start: &start });
            }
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
        f.and_then(|f| f.set_modified(UNIX_EPOCH + Duration::from_nanos(time))).map_err(|e| failed(&path, e))
    }

    fn delete(&self, name: &str) -> Result<(), Fail> {
        let path = self.path(name)?;
        std::fs::remove_file(&path).map_err(|e| failed(&path, e))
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
        let (mut mark, mut half, mut ids) = (None, Vec::new(), BTreeMap::new());
        files.list(&mut |f| {
            if let Some(id) = number(f.name, WHOLE) {
                ids.insert(id, read_head(&f));
            } else if f.name == MARK {
                mark = Some(f.start == want.as_bytes());
            } else {
                half.push(f.name.to_string());
            }
        })?;
        match mark {
            Some(true) => {}
            Some(false) => return Err(format!("{} holds conversations of another model, other settings or another format; they are left alone (use another folder, or dsrs forget)", files.place())),
            None if !ids.is_empty() => return Err(format!("{} holds conversation files but no {MARK}; they are left alone", files.place())),
            None => files.write(MARK, &[want.as_bytes()]).map_err(|e| e.to_string())?,
        }
        for name in &half {
            let _ = files.delete(name);
        }
        let mut keep = Keep { files: files.clone(), max_bytes, codec, recs: HashMap::new(), next: 1, bytes: 0, writer: Writer::start(files), away: None };
        let mut report = KeepReport { damaged: half.len(), ..Default::default() };
        for (id, rec) in ids {
            keep.next = id + 1;
            match rec.filter(|r| r.parent == 0 || (r.parent < id && keep.recs.contains_key(&r.parent))) {
                Some(rec) => {
                    keep.bytes += rec.bytes;
                    if let Some(p) = keep.recs.get_mut(&rec.parent) {
                        p.kids += 1;
                    }
                    keep.recs.insert(id, rec);
                }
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
        self.recs.iter().filter(|r| r.1.kids == 0).min_by_key(|r| (r.1.used, *r.0)).map(|r| *r.0)
    }

    fn remove(&mut self, id: u64) {
        if let Some(r) = self.recs.remove(&id) {
            self.bytes -= r.bytes;
            if let Some(p) = self.recs.get_mut(&r.parent) {
                p.kids -= 1;
            }
            self.writer.send(Job::Delete(file(id, WHOLE)));
        }
    }

    /// A file and all that go on from it.
    fn remove_from(&mut self, id: u64) {
        let mut all = vec![id];
        let mut k = 0;
        while k < all.len() {
            let p = all[k];
            all.extend(self.recs.iter().filter(|r| r.1.parent == p).map(|r| *r.0));
            k += 1;
        }
        all.into_iter().rev().for_each(|id| self.remove(id));
    }

    /// The file that has the most of the beginning of `units`, and how much of it that is (with the files before it).
    fn find(&self, units: &[Unit]) -> Option<(usize, u64)> {
        let mut at: Vec<usize> = self.recs.values().map(|r| r.from).filter(|&p| p <= units.len()).collect();
        at.sort_unstable();
        at.dedup();
        let keys = prefixes(units, &at);
        let fits = self.recs.iter().filter(|r| at.binary_search(&r.1.from).is_ok_and(|k| keys[k] == r.1.prefix));
        fits.map(|(&id, r)| (r.from + r.matched(&units[r.from..]), r.used, id)).max().map(|(n, _, id)| (n, id))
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

    fn touch(&mut self, ids: &[u64]) {
        let now = nanos(SystemTime::now());
        for &id in ids {
            if let Some(r) = self.recs.get_mut(&id) {
                r.used = now;
                self.writer.send(Job::Touch(id, now));
            }
        }
    }

    /// Keep what the store just got: `page` and `points` are of `units[from..]`, `units` being the conversation up to their end. Returns
    /// at once; the thread encodes and writes.
    pub fn add(&mut self, units: &[Unit], from: usize, page: Arc<dyn KvPage>, points: Vec<NewPoint>) {
        let (mut parent, mut chain) = (0, Vec::new());
        if let Some((n, best)) = self.find(units) {
            chain = self.chain(best);
            // nothing new: the units are all there, and every state lies on the way to them
            // (a whole state does for a part of one, not the other way round)
            let does = |p: &NewPoint, &(pos, kind): &(usize, PointKind)| pos == p.pos && (kind == PointKind::F || p.kind == PointKind::M);
            let on = |r: &Rec, p: &NewPoint| r.states.iter().any(|s| does(p, s)) && p.pos <= r.from + r.matched(&units[r.from.min(units.len())..]);
            let has = |p: &NewPoint| chain.iter().any(|id| on(&self.recs[id], p));
            if n == units.len() && points.iter().all(has) {
                return self.touch(&chain);
            }
            while chain.last().is_some_and(|id| self.recs[id].from >= from) {
                chain.pop();
            }
            parent = chain.last().copied().filter(|_| n >= from).unwrap_or(0);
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
        let mut rec = Rec { parent, from, prefix, ids: Vec::new(), pics: Vec::new(), states: points.iter().map(|p| (p.pos, p.kind)).collect(), bytes, used: 0, kids: 0 };
        rec.set_units(&units[from..]);
        let id = self.next;
        self.next += 1;
        self.bytes += bytes;
        if let Some(p) = self.recs.get_mut(&parent) {
            p.kids += 1;
        }
        self.recs.insert(id, rec);
        self.writer.queued.fetch_add(bytes, SeqCst);
        self.writer.send(Job::Write(id, Record { head, page, points, queued: bytes }));
        chain.push(id);
        self.touch(&chain);
        while self.bytes > self.max_bytes {
            let Some(old) = self.oldest() else { break };
            self.remove(old);
        }
    }

    /// Put into the store what is here of the beginning of `units` and not there. Returns how far the beginning that was brought goes
    /// (0: nothing was). A damaged file is removed, with those that go on from it.
    pub fn bring(&mut self, store: &mut Store, units: &[Unit], now: f64) -> usize {
        if self.away.is_some_and(|t| t.elapsed() < PAUSE) {
            return 0;
        }
        self.bring_until(store, units, now, Instant::now() + PATIENCE)
    }

    fn bring_until(&mut self, store: &mut Store, units: &[Unit], now: f64, until: Instant) -> usize {
        let have = store.plan(units).raw_match;
        let Some((n, best)) = self.find(units).filter(|f| f.0 > have) else { return 0 };
        let chain = self.chain(best);
        // the files before the last one were found by a hash: compare the units themselves
        let whole = chain.windows(2).all(|w| {
            let (a, to) = (&self.recs[&w[0]], self.recs[&w[1]].from);
            to >= a.from && units.get(a.from..to).is_some_and(|u| a.matched(u) == u.len())
        });
        if !whole {
            return 0;
        }
        let mut brought = 0;
        for &id in &chain {
            let r = &self.recs[&id];
            let (from, end) = (r.from, r.from + r.ids.len());
            if end <= have {
                continue;
            }
            let own = r.units();
            let read = self.files.read(&file(id, WHOLE), until);
            if let Err(Fail::Away(e)) = &read {
                eprintln!("warning: a conversation does not come back from {}: {e}; for {} s no other one is asked for", self.files.place(), PAUSE.as_secs());
                self.away = Some(Instant::now());
                break;
            }
            let Some((page, points)) = read.ok().and_then(|f| read_body(&f, self.codec.as_ref())) else {
                // one that the thread has not written yet is no damage
                if self.writer.queued.load(SeqCst) == 0 {
                    // the others may still have some of it
                    self.remove_from(id);
                    return self.bring_until(store, units, now, until).max(brought);
                }
                break;
            };
            // (a file that does not fit the store is no damaged one)
            if store.put_rows(&units[..from], RowsCommit { units: &own, page, points }, now).is_err() {
                break;
            }
            brought = end.min(n);
        }
        let used: Vec<u64> = chain.into_iter().filter(|id| self.recs.contains_key(id)).collect();
        self.touch(&used);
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
            if number(&name, WHOLE).is_some() || number(&name, HALF).is_some() {
                std::fs::remove_file(dir.join(&name)).map_err(|e| format!("{name}: {e}"))?;
                n += 1;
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
        assert_eq!(names(&d).unwrap().len(), 3);
        // without the mark nothing is written, and that is no error
        l.delete(MARK).unwrap();
        l.write("00000000000000ad.conv", &[b"bad"]).unwrap();
        assert_eq!(names(&d).unwrap().len(), 2);
        std::fs::remove_dir_all(&d).unwrap();
        std::fs::remove_file(&outside).unwrap();
    }

    /// A folder of a PC that can be away, and how often it was asked for a file.
    struct Shaky {
        files: Local,
        away: AtomicBool,
        reads: AtomicUsize,
    }

    impl Shaky {
        fn there(&self) -> Result<&Local, Fail> {
            if self.away.load(SeqCst) { Err(Fail::Away("nobody there".into())) } else { Ok(&self.files) }
        }
    }

    impl Files for Shaky {
        fn place(&self) -> String {
            self.files.place()
        }
        fn list(&self, each: &mut dyn FnMut(Found)) -> Result<(), String> {
            self.there().map_err(|e| e.to_string())?.list(each)
        }
        fn read(&self, name: &str, until: Instant) -> Result<Vec<u8>, Fail> {
            self.reads.fetch_add(1, SeqCst);
            self.there()?.read(name, until)
        }
        fn write(&self, name: &str, parts: &[&[u8]]) -> Result<(), Fail> {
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
        let f = Arc::new(Shaky { files: Local::new(&d), away: AtomicBool::new(false), reads: AtomicUsize::new(0) });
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
        k.touch(&[1; 50]);
        let t0 = Instant::now();
        drop(k);
        assert!(t0.elapsed() < 3 * AGAIN, "{:?}", t0.elapsed());
        assert!(open().err().unwrap().contains("nobody there"));
        f.away.store(false, SeqCst);
        assert_eq!(bring(&mut open().unwrap().0), 800);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
