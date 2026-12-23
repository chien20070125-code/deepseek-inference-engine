//! Table rows (Engram for DeepSeek, PLE for Qwen): a batch of row numbers -> the rows' bytes.
//!
//! Buffered positioned reads through the OS file cache by a fixed set of threads, each with its own handle (one
//! handle shared by threads would serialise the reads on Windows), and an in-process row cache in front. A batch is collected for the
//! caller, or its rows go one by one to where they are used ([`RowSink`]). Batches for a long prompt ([`RowReader::start_bulk`]) wait
//! behind all others: a reply that is being written needs its few rows within a millisecond.

use crate::map::{self, Map};
use crate::{win, Error, Result};
use ds_gguf::{GgufSet, TensorInfo};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

pub const ROW_THREADS: usize = 32;
pub const ROW_CACHE_BYTES: usize = 256 << 20;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Clock (second chance) cache of rows.
struct Cache {
    index: HashMap<u64, u32>,
    keys: Vec<u64>,
    used: Vec<bool>,
    data: Vec<u8>,
    cap: usize,
    hand: usize,
}

impl Cache {
    fn get(&mut self, row: u64, bytes: usize) -> Option<&[u8]> {
        let s = *self.index.get(&row)? as usize;
        self.used[s] = true;
        Some(&self.data[s * bytes..][..bytes])
    }

    fn put(&mut self, row: u64, bytes: &[u8]) {
        if self.cap == 0 || self.index.contains_key(&row) {
            return;
        }
        let n = bytes.len();
        let s = if self.keys.len() < self.cap {
            self.keys.push(row);
            self.used.push(false);
            self.data.extend_from_slice(bytes);
            self.keys.len() - 1
        } else {
            while std::mem::take(&mut self.used[self.hand]) {
                self.hand = (self.hand + 1) % self.cap;
            }
            let s = self.hand;
            self.hand = (self.hand + 1) % self.cap;
            self.index.remove(&self.keys[s]);
            self.keys[s] = row;
            self.data[s * n..][..n].copy_from_slice(bytes);
            s
        };
        self.index.insert(row, s as u32);
    }
}

/// Where the rows of a batch go, see [`RowReader::start_to`]. Called from any thread.
pub trait RowSink: Send + Sync {
    /// The bytes of row number `at` of the batch.
    fn put(&self, at: usize, row: &[u8]);
    /// Several rows that arrived together.
    fn put_all(&self, rows: &mut dyn Iterator<Item = (usize, &[u8])>) {
        rows.for_each(|(at, row)| self.put(at, row));
    }
    /// Once, after the last `put`; also when a row could not be read.
    fn end(&self);
}

/// The rows of a batch one after the other.
struct Bytes(Mutex<Vec<u8>>);

impl RowSink for Bytes {
    fn put(&self, at: usize, row: &[u8]) {
        lock(&self.0)[at * row.len()..][..row.len()].copy_from_slice(row);
    }
    fn put_all(&self, rows: &mut dyn Iterator<Item = (usize, &[u8])>) {
        let mut all = lock(&self.0);
        rows.for_each(|(at, row)| all[at * row.len()..][..row.len()].copy_from_slice(row));
    }
    fn end(&self) {}
}

struct BatchState {
    left: usize,
    error: Option<(u64, std::io::Error)>,
}

struct Batch {
    to: Arc<dyn RowSink>,
    state: Mutex<BatchState>,
    done: Condvar,
}

pub(crate) struct Job {
    /// None: only for the row cache.
    batch: Option<Arc<Batch>>,
    pub(crate) row: u64,
    /// Positions in the batch that want this row.
    at: Vec<u32>,
}

struct Queue {
    jobs: VecDeque<Job>,
    /// Rows that are read when nothing else is to be read, how many threads read one now, and how many may.
    bulk: VecDeque<Job>,
    busy: usize,
    most: usize,
    /// Rows of long prompts in chunks, for the threads that read them through a mapping.
    chunks: VecDeque<Vec<Job>>,
    quit: bool,
}

pub(crate) struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
    mapped_work: Condvar,
    cache: Mutex<Cache>,
    pub(crate) offset: u64,
    pub(crate) row_bytes: usize,
}

pub struct RowReader {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Rows of long prompts go through a mapping.
    mapped: bool,
    n_rows: u64,
    path: PathBuf,
}

/// A started batch.
pub struct RowTicket {
    batch: Arc<Batch>,
    bytes: Option<Arc<Bytes>>,
    /// Rows that had to be read from the file.
    pub misses: usize,
}

impl RowReader {
    /// The row service of one table tensor of `set` (`per_layer_token_embd.weight`).
    pub fn for_tensor(set: &GgufSet, t: &TensorInfo) -> Result<RowReader> {
        let rb = t.row_bytes().ok_or_else(|| Error::Bad(format!("{}: unknown row layout", t.name)))?;
        let path = set.shards()[t.shard].path.clone();
        RowReader::new(&path, t.offset, rb as usize, t.n_rows(), ROW_CACHE_BYTES, ROW_THREADS)
    }

    /// `n_rows` rows of `row_bytes` from `offset` of `path`; `threads` = reads in flight.
    pub fn new(path: &Path, offset: u64, row_bytes: usize, n_rows: u64, cache_bytes: usize, threads: usize) -> Result<RowReader> {
        let io = |err| Error::Io { what: path.display().to_string(), err };
        if row_bytes == 0 || threads == 0 {
            return Err(Error::Bad("row_bytes and threads must be positive".into()));
        }
        let need = (row_bytes as u64).checked_mul(n_rows).and_then(|n| n.checked_add(offset)).ok_or_else(|| Error::Bad("table size overflows".into()))?;
        let have = std::fs::metadata(path).map_err(io)?.len();
        if need > have {
            return Err(Error::ShortFile { path: path.to_path_buf(), need, have });
        }
        let cap = (cache_bytes / row_bytes).min(u32::MAX as usize);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { jobs: VecDeque::new(), bulk: VecDeque::new(), chunks: VecDeque::new(), busy: 0, most: (threads - threads / 8).max(1), quit: false }),
            work: Condvar::new(),
            mapped_work: Condvar::new(),
            cache: Mutex::new(Cache { index: HashMap::new(), keys: Vec::new(), used: Vec::new(), data: Vec::with_capacity(cap.min(n_rows as usize) * row_bytes), cap, hand: 0 }),
            offset,
            row_bytes,
        });
        let mut r = RowReader { shared, threads: Vec::new(), mapped: false, n_rows, path: path.to_path_buf() };
        for _ in 0..threads {
            // RANDOM_ACCESS: no read-ahead, so a row costs its own page and not its neighbours.
            let f = std::fs::OpenOptions::new().read(true).custom_flags(win::FILE_FLAG_RANDOM_ACCESS).open(path).map_err(io)?;
            let sh = r.shared.clone();
            r.threads.push(std::thread::Builder::new().stack_size(64 << 10).spawn(move || reader(sh, f)).map_err(io)?);
        }
        Ok(r)
    }

    /// Read the rows of long prompts ([`RowReader::start_bulk`]) from now on through a mapping of the file, with `threads` threads of
    /// their own. Rows of windows are read as before.
    pub fn map_bulk(&mut self, threads: usize) -> Result<()> {
        if self.mapped || threads == 0 {
            return Err(Error::Bad("the table is mapped once, with at least one thread".into()));
        }
        let io = |err| Error::Io { what: self.path.display().to_string(), err };
        let f = File::open(&self.path).map_err(io)?;
        let need = self.shared.offset + self.n_rows * self.shared.row_bytes as u64;
        let have = f.metadata().map_err(io)?.len();
        if need > have {
            return Err(Error::ShortFile { path: self.path.clone(), need, have });
        }
        let map = Arc::new(Map::new(&f, &self.path.display().to_string())?);
        for _ in 0..threads {
            let (sh, map) = (self.shared.clone(), map.clone());
            self.threads.push(std::thread::Builder::new().stack_size(64 << 10).spawn(move || mapped_reader(&sh, &map)).map_err(io)?);
        }
        self.mapped = true;
        Ok(())
    }

    pub fn row_bytes(&self) -> usize {
        self.shared.row_bytes
    }

    pub fn clear_cache(&self) {
        let mut c = lock(&self.shared.cache);
        c.index.clear();
        c.keys.clear();
        c.used.clear();
        c.data.clear();
        c.hand = 0;
    }

    /// Queue a batch and collect its rows; returns without waiting for the disk.
    pub fn start(&self, rows: &[u64]) -> Result<RowTicket> {
        self.collect(rows, false)
    }

    /// As [`RowReader::start`], for a batch that can wait: other rows go first. The rows do not enter the row cache, which so many would
    /// empty.
    pub fn start_bulk(&self, rows: &[u64]) -> Result<RowTicket> {
        self.collect(rows, true)
    }

    fn collect(&self, rows: &[u64], bulk: bool) -> Result<RowTicket> {
        let bytes = Arc::new(Bytes(Mutex::new(vec![0u8; rows.len() * self.shared.row_bytes])));
        Ok(RowTicket { bytes: Some(bytes.clone()), ..self.send(rows, bytes, bulk)? })
    }

    /// Queue a batch whose rows go to `to`: those in the row cache before this returns, the others from the threads that read them.
    pub fn start_to(&self, rows: &[u64], to: Arc<dyn RowSink>) -> Result<RowTicket> {
        self.send(rows, to, false)
    }

    fn send(&self, rows: &[u64], to: Arc<dyn RowSink>, bulk: bool) -> Result<RowTicket> {
        self.check(rows)?;
        let mut missing: Vec<(u64, Vec<u32>)> = Vec::new();
        {
            let mut cache = lock(&self.shared.cache);
            let mut seen: HashMap<u64, usize> = HashMap::new();
            for (i, &r) in rows.iter().enumerate() {
                if let Some(b) = cache.get(r, self.shared.row_bytes) {
                    to.put(i, b);
                    continue;
                }
                match seen.entry(r) {
                    std::collections::hash_map::Entry::Occupied(e) => missing[*e.get()].1.push(i as u32),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(missing.len());
                        missing.push((r, vec![i as u32]));
                    }
                }
            }
        }
        let misses = missing.len();
        let batch = Arc::new(Batch { to, state: Mutex::new(BatchState { left: misses, error: None }), done: Condvar::new() });
        if misses == 0 {
            batch.to.end();
        }
        self.queue(missing.into_iter().map(|(row, at)| Job { batch: Some(batch.clone()), row, at }), bulk);
        Ok(RowTicket { batch, bytes: None, misses })
    }

    /// Bring rows that will be asked for soon into the row cache.
    pub fn fetch(&self, rows: &[u64]) -> Result<()> {
        self.check(rows)?;
        let missing: Vec<u64> = {
            let mut cache = lock(&self.shared.cache);
            rows.iter().copied().filter(|&r| cache.get(r, self.shared.row_bytes).is_none()).collect()
        };
        self.queue(missing.into_iter().map(|row| Job { batch: None, row, at: Vec::new() }), false);
        Ok(())
    }

    fn check(&self, rows: &[u64]) -> Result<()> {
        match rows.iter().find(|&&r| r >= self.n_rows) {
            Some(r) => Err(Error::Bad(format!("row {r} outside the table of {} rows", self.n_rows))),
            None => Ok(()),
        }
    }

    fn queue(&self, mut jobs: impl Iterator<Item = Job>, bulk: bool) {
        if bulk && self.mapped {
            let mut q = lock(&self.shared.queue);
            loop {
                let chunk: Vec<Job> = jobs.by_ref().take(map::CHUNK).collect();
                if chunk.is_empty() {
                    break;
                }
                q.chunks.push_back(chunk);
                self.shared.mapped_work.notify_one();
            }
            return;
        }
        let n = {
            let mut q = lock(&self.shared.queue);
            let to = if bulk { &mut q.bulk } else { &mut q.jobs };
            let before = to.len();
            to.extend(jobs);
            to.len() - before
        };
        for _ in 0..n.min(self.threads.len()) {
            self.shared.work.notify_one();
        }
    }

    /// Wait for a batch. The bytes of one that `start` queued: its rows in the order asked for.
    pub fn wait(&self, t: RowTicket) -> Result<Vec<u8>> {
        let mut s = lock(&t.batch.state);
        while s.left > 0 {
            s = t.batch.done.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        if let Some((row, err)) = s.error.take() {
            return Err(Error::Io { what: format!("row {row} of {}", self.path.display()), err });
        }
        Ok(t.bytes.map_or_else(Vec::new, |b| std::mem::take(&mut *lock(&b.0))))
    }
}

fn reader(sh: Arc<Shared>, f: File) {
    let mut buf = vec![0u8; sh.row_bytes];
    let mut bulk = false;
    loop {
        let job = {
            let mut q = lock(&sh.queue);
            q.busy -= bulk as usize;
            loop {
                bulk = q.jobs.is_empty() && q.busy < q.most && !q.bulk.is_empty();
                q.busy += bulk as usize;
                if let Some(j) = if bulk { q.bulk.pop_front() } else { q.jobs.pop_front() } {
                    break j;
                }
                if q.quit {
                    return;
                }
                q = sh.work.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        let mut at = sh.offset + job.row * sh.row_bytes as u64;
        let mut got = 0;
        let res = loop {
            if got == buf.len() {
                break Ok(());
            }
            match f.seek_read(&mut buf[got..], at) {
                Ok(0) => break Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)),
                Ok(n) => {
                    got += n;
                    at += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        if res.is_ok() {
            if let Some(b) = &job.batch {
                job.at.iter().for_each(|&i| b.to.put(i as usize, &buf));
            }
            if !bulk {
                lock(&sh.cache).put(job.row, &buf);
            }
        }
        let Some(b) = &job.batch else { continue }; // a row that cannot be read is an error when it is needed
        let mut s = lock(&b.state);
        if let Err(e) = res {
            s.error.get_or_insert((job.row, e));
        }
        arrived(b, s, 1);
    }
}

fn mapped_reader(sh: &Shared, map: &Map) {
    let (mut buf, mut ranges) = (Vec::new(), Vec::new());
    loop {
        let jobs = {
            let mut q = lock(&sh.queue);
            loop {
                if let Some(c) = q.chunks.pop_front() {
                    break c;
                }
                if q.quit {
                    return;
                }
                q = sh.mapped_work.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        map.read(sh, &jobs, &mut buf, &mut ranges);
    }
}

/// The rows of a chunk of one batch of a long prompt, one behind the other: its locks are taken once.
pub(crate) fn finish_chunk(sh: &Shared, jobs: &[Job], rows: &[u8]) {
    let Some(b) = jobs.first().and_then(|j| j.batch.as_ref()) else { return };
    b.to.put_all(&mut jobs.iter().zip(rows.chunks(sh.row_bytes)).flat_map(|(j, row)| j.at.iter().map(move |&i| (i as usize, row))));
    arrived(b, lock(&b.state), jobs.len());
}

fn arrived(b: &Batch, mut s: MutexGuard<BatchState>, rows: usize) {
    s.left -= rows;
    if s.left == 0 {
        b.to.end();
        b.done.notify_all();
    }
}

impl Drop for RowReader {
    fn drop(&mut self) {
        lock(&self.shared.queue).quit = true;
        self.shared.work.notify_all();
        self.shared.mapped_work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
