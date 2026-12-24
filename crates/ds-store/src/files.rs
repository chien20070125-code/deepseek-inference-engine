//! Experts straight from the GGUF files, for a PC whose RAM does not hold all of them: a few at a time, while text is written.
//!
//! The experts read last stay in places of their own, and those that will probably be asked for in a moment are fetched into such places ahead. An NVMe disk is fast only
//! with several reads under way: the matrices are cut into chunks, which a fixed set of threads reads. A thread that asks for experts reads with them until all its chunks
//! have begun, then it waits for the rest.

use crate::{layer_experts, win, BlobLayout, Error, HostMem, PageMem, Result};
use ds_gguf::GgufSet;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::ops::{Deref, Range};
use std::os::windows::io::AsRawHandle;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

const PAGE: usize = 4096;
/// Most bytes that a thread reads at once.
const CHUNK: usize = 1 << 20;
/// Most experts of [`ExpertFiles::fetch`] that wait for a thread. For so many fetches an expert that one has brought keeps its place from the others.
const FETCHES: usize = 32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The bytes of an expert, laid out as [`layer_experts`] says. Its place is not used for another one as long as this lives.
pub struct Held {
    mem: Arc<PageMem>,
    len: usize,
}

impl Deref for Held {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.mem.as_slice()[..self.len]
    }
}

/// Reads experts of some layers from the files of a set and keeps those that were used last.
pub struct ExpertFiles {
    first: usize,
    layers: Vec<Layer>,
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ExpertFiles {
    /// `threads` readers, and `places` buffers for experts, which are made when they are first needed.
    pub fn new(set: &GgufSet, layers: Range<usize>, threads: usize, places: usize) -> Result<ExpertFiles> {
        ExpertFiles::with_chunk(set, layers, threads, places, CHUNK)
    }

    fn with_chunk(set: &GgufSet, layers: Range<usize>, threads: usize, places: usize, chunk: usize) -> Result<ExpertFiles> {
        if threads == 0 || chunk == 0 || chunk % PAGE != 0 {
            return Err(Error::Bad(format!("{threads} threads that read {chunk} bytes at once")));
        }
        let (mut paths, mut all) = (Vec::<PathBuf>::new(), Vec::with_capacity(layers.len()));
        let shards = set.shards();
        for l in layers.clone() {
            let (ts, layout) = layer_experts(set, l as u32)?;
            let at = ts.map(|t| {
                let path = &shards[t.shard].path;
                let file = paths.iter().position(|p| p == path).unwrap_or_else(|| {
                    paths.push(path.clone());
                    paths.len() - 1
                });
                (file, t.offset)
            });
            let experts = ts.iter().filter_map(|t| t.n_experts()).min().unwrap_or(0) as usize;
            all.push(Layer { layout, at, experts });
        }
        let shared = Arc::new(Shared {
            views: paths.iter().map(View::new).collect::<Result<_>>()?,
            paths,
            chunk,
            size: all.iter().map(|l| l.layout.bytes()).max().unwrap_or(0),
            wished: places,
            fetchers: threads.div_ceil(2),
            state: Mutex::new(State::default()),
            work: Condvar::new(),
            done: Condvar::new(),
            #[cfg(test)]
            gate: Default::default(),
        });
        let mut files = ExpertFiles { first: layers.start, layers: all, shared, threads: Vec::with_capacity(threads) };
        for _ in 0..threads {
            let sh = files.shared.clone();
            let t = std::thread::Builder::new().name("expert-file".into()).stack_size(64 << 10).spawn(move || work(&sh));
            files.threads.push(t.map_err(|err| Error::Io { what: "a thread that reads experts".into(), err })?);
        }
        Ok(files)
    }

    /// Experts (layer, number) in the order asked for. Those that are in a place are there at once; the others are read into the places used longest ago that nobody
    /// holds. If those are too few, the number of places grows, and stays so. Any thread may call this at any time; the chunks of several callers take turns, so that a
    /// few experts need not wait for many. An expert that several ask for is read once. After an error (of any of them) its place is empty, and the others are there.
    pub fn get(&self, want: &[(usize, usize)]) -> Result<Vec<Held>> {
        let layers = want.iter().map(|&(l, e)| self.layer(l, e).ok_or_else(|| Error::Bad(format!("expert {e} of layer {l} is not in these files"))));
        let layers = layers.collect::<Result<Vec<_>>>()?;
        let sh = &*self.shared;
        let mut q = lock(&sh.state);
        // those that are here are held first, or one that is not could take their place
        let here: Vec<Held> = want.iter().filter_map(|x| q.here.get(x).map(|&i| q.places[i].hold())).collect();
        let (mut held, mut mine, mut new) = (Vec::with_capacity(want.len()), Vec::new(), Vec::new());
        for (&x, l) in want.iter().zip(layers) {
            let i = match q.here.get(&x) {
                Some(&i) => i,
                None => {
                    let i = match q.room(sh, false).and_then(|i| i.map_or_else(|| q.make(sh.size), Ok)) {
                        Ok(i) => i,
                        Err(e) => {
                            new.into_iter().for_each(|i| q.empty(i)); // nobody has seen them
                            return Err(e);
                        }
                    };
                    q.fill(i, x, l, sh.chunk);
                    new.push(i);
                    i
                }
            };
            q.touch(i, None);
            held.push(q.places[i].hold());
            if q.places[i].left > 0 {
                mine.push(i);
            }
        }
        drop(here);
        if mine.is_empty() {
            return Ok(held);
        }
        // what is asked for is a fetch no more: all threads may read it, and before the fetches
        q.fetches.retain(|i| !mine.contains(i));
        q.calls += 1;
        let no = q.calls;
        q.reads.push_back(Call { no, places: mine.clone() });
        let n = mine.iter().map(|&i| q.places[i].waiting()).sum::<usize>();
        drop(q);
        for _ in 0..n.min(self.threads.len()) {
            sh.work.notify_one();
        }
        let mut q = lock(&sh.state);
        for &i in &mine {
            while q.places[i].waiting() > 0 {
                q = sh.read(q, i);
            }
        }
        while mine.iter().any(|&i| q.places[i].left > 0) {
            q = sh.done.wait(q).unwrap_or_else(|p| p.into_inner());
        }
        q.reads.retain(|c| c.no != no);
        match mine.iter().find_map(|&i| q.places[i].failed) {
            None => Ok(held),
            Some((c, Some(got))) => Err(Error::ShortRead { path: sh.paths[c.file].clone(), offset: c.offset, want: c.len as u64, got: got as u64 }),
            Some((c, None)) => Err(Error::Bad(format!("reading file {} at {} panicked", c.file, c.offset))),
        }
    }

    /// An expert that will probably be asked for in a moment: the threads read it into a place when nobody waits for another one. Returns at once. When too many wait, the
    /// oldest that has not begun is forgotten: its layer has passed. A fetch takes no place that somebody holds, nor one of the last fetches that was not asked for yet;
    /// without a place it is forgotten itself. Errors are left to [`ExpertFiles::get`], and an expert that is not in these files is ignored.
    pub fn fetch(&self, layer: usize, expert: usize) {
        let Some(l) = self.layer(layer, expert) else { return };
        let sh = &*self.shared;
        let mut q = lock(&sh.state);
        q.fetched += 1;
        let no = Some(q.fetched);
        if let Some(&i) = q.here.get(&(layer, expert)) {
            return q.touch(i, no);
        }
        let Some(i) = q.room(sh, true).unwrap_or(None).or_else(|| q.forget()) else { return };
        q.fill(i, (layer, expert), l, sh.chunk);
        q.touch(i, no);
        q.fetches.push_back(i);
        if q.fetches.len() > FETCHES {
            q.forget();
        }
        drop(q);
        // one is enough: it wakes the next one, which costs the caller nothing
        sh.work.notify_one();
    }

    fn layer(&self, layer: usize, expert: usize) -> Option<&Layer> {
        layer.checked_sub(self.first).and_then(|i| self.layers.get(i)).filter(|l| expert < l.experts)
    }
}

impl Drop for ExpertFiles {
    fn drop(&mut self) {
        lock(&self.shared.state).quit = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Where the experts of a layer lie.
struct Layer {
    layout: BlobLayout,
    /// Expert 0 of gate, up and down: number of the file and place in it. The others follow it.
    at: [(usize, u64); 3],
    experts: usize,
}

impl Layer {
    fn chunks(&self, e: usize, most: usize) -> impl Iterator<Item = Chunk> + '_ {
        self.at.iter().zip(self.layout.parts()).flat_map(move |(&(file, start), (to, len))| {
            let offset = start + (e * len) as u64;
            cut(offset, len, most).map(move |p| Chunk { file, offset: offset + p.start as u64, to: to + p.start, len: p.len() })
        })
    }
}

/// A piece of a file and where it goes in the blob.
#[derive(Clone, Copy)]
struct Chunk {
    file: usize,
    offset: u64,
    to: usize,
    len: usize,
}

/// Pieces of about the same size of `len` bytes at `offset`, cut where pages of the file begin: none is read twice, and with its pages no piece is above `most`.
fn cut(offset: u64, len: usize, most: usize) -> impl Iterator<Item = Range<usize>> {
    let before = (offset % PAGE as u64) as usize;
    let all = if len == 0 { 0 } else { before + len };
    let step = all.div_ceil(all.div_ceil(most).max(1)).next_multiple_of(PAGE).max(PAGE);
    (0..all).step_by(step).map(move |at| at.saturating_sub(before)..(at + step).min(all) - before)
}

/// Memory for one expert.
struct Place {
    /// Whoever holds the expert has a clone. The threads write into it while `left` is not 0.
    mem: Arc<PageMem>,
    /// The expert that is in it or on its way, and its length.
    expert: Option<(usize, usize)>,
    len: usize,
    chunks: Vec<Chunk>,
    /// The next chunk to begin, and how many are not finished.
    next: usize,
    left: usize,
    /// A chunk that could not be read, and how many bytes of it are there (None: the thread panicked). It stays until the place is taken: all who wait must see it.
    failed: Option<(Chunk, Option<usize>)>,
    /// Number of the last fetch that wanted the expert, if nobody has asked for it since.
    guess: Option<u64>,
}

impl Place {
    /// Chunks that have not begun.
    fn waiting(&self) -> usize {
        self.chunks.len() - self.next
    }

    fn hold(&self) -> Held {
        Held { mem: self.mem.clone(), len: self.len }
    }
}

/// The places that a call of [`ExpertFiles::get`] waits for. It holds them until it takes itself out of the queue.
struct Call {
    no: u64,
    places: Vec<usize>,
}

#[derive(Default)]
struct State {
    places: Vec<Place>,
    /// All places, the one used longest ago first; empty ones before the others.
    order: VecDeque<usize>,
    /// The place of each expert that is in one or on its way.
    here: HashMap<(usize, usize), usize>,
    reads: VecDeque<Call>,
    /// Places with chunks that have not begun and that nobody waits for, and how many threads read such chunks.
    fetches: VecDeque<usize>,
    fetching: usize,
    /// Calls so far.
    calls: u64,
    fetched: u64,
    quit: bool,
    /// The expert of every chunk that has begun.
    #[cfg(test)]
    begun: Vec<(usize, usize)>,
}

impl State {
    /// A place for an expert: an empty one, a new one while there are fewer than wished, or the one used longest ago that nobody holds or reads into. For a fetch also
    /// none that one of the last fetches has filled for nobody so far.
    fn room(&mut self, sh: &Shared, fetch: bool) -> Result<Option<usize>> {
        if self.places.len() < sh.wished && self.order.front().is_none_or(|&i| self.places[i].expert.is_some()) {
            // without memory for one more, those that are there have to do
            if let Ok(i) = self.make(sh.size) {
                return Ok(Some(i));
            }
        }
        let State { places, order, fetched, .. } = self;
        let last = fetched.saturating_sub(FETCHES as u64);
        Ok(order.iter().copied().find(|&i| {
            let p = &mut places[i];
            // get_mut: nobody else has the memory, and what a holder has read of it was before this
            p.left == 0 && !(fetch && p.guess.is_some_and(|no| no >= last)) && Arc::get_mut(&mut p.mem).is_some()
        }))
    }

    fn make(&mut self, size: usize) -> Result<usize> {
        let mem = Arc::new(PageMem::new(size)?);
        self.places.push(Place { mem, expert: None, len: 0, chunks: Vec::new(), next: 0, left: 0, failed: None, guess: None });
        self.order.push_front(self.places.len() - 1);
        Ok(self.places.len() - 1)
    }

    /// The place is for this expert now; its chunks wait.
    fn fill(&mut self, i: usize, expert: (usize, usize), l: &Layer, chunk: usize) {
        let p = &mut self.places[i];
        if let Some(old) = p.expert.replace(expert) {
            self.here.remove(&old);
        }
        self.here.insert(expert, i);
        p.chunks.clear();
        p.chunks.extend(l.chunks(expert.1, chunk));
        (p.len, p.next, p.left, p.failed) = (l.layout.bytes(), 0, p.chunks.len(), None);
    }

    /// Nothing is in the place any more, and nothing is on its way: it is the next one to be taken.
    fn empty(&mut self, i: usize) {
        let p = &mut self.places[i];
        if let Some(old) = p.expert.take() {
            self.here.remove(&old);
        }
        p.chunks.clear();
        (p.next, p.left, p.guess) = (0, 0, None);
        self.order.retain(|&x| x != i);
        self.order.push_front(i);
    }

    /// The place is used, or a fetch says that it will be.
    fn touch(&mut self, i: usize, guess: Option<u64>) {
        self.places[i].guess = guess;
        self.order.retain(|&x| x != i);
        self.order.push_back(i);
    }

    /// Give up the oldest fetch that has not begun. Returns its place.
    fn forget(&mut self) -> Option<usize> {
        let at = self.fetches.iter().position(|&i| self.places[i].next == 0)?;
        let i = self.fetches.remove(at)?;
        self.empty(i);
        Some(i)
    }

    /// The place whose chunk is the next to be read, and whether that is a fetch.
    fn next(&mut self, fetchers: usize) -> Option<(usize, bool)> {
        // the calls take turns; one whose chunks have all begun leaves the queue
        while let Some(mut c) = self.reads.pop_front() {
            while let Some(&i) = c.places.last() {
                if self.places[i].waiting() > 0 {
                    self.reads.push_back(c);
                    return Some((i, false));
                }
                c.places.pop();
            }
        }
        // one expert after the other, and never with all threads: a call that comes meanwhile finds some that can begin at once
        self.fetches.front().filter(|_| self.fetching < fetchers).map(|&i| (i, true))
    }

    /// A chunk of a place has been read, `got` bytes of it. Returns whether the expert is complete, or given up.
    fn finish(&mut self, i: usize, c: Chunk, got: Option<usize>) -> bool {
        let p = &mut self.places[i];
        if got != Some(c.len) {
            p.failed.get_or_insert((c, got));
            // the chunks that have not begun are left out
            p.left -= p.waiting();
            p.next = p.chunks.len();
            self.fetches.retain(|&x| x != i);
        }
        p.left -= 1;
        if p.left == 0 && p.failed.is_some() {
            self.empty(i);
        }
        self.places[i].left == 0
    }
}

struct Shared {
    paths: Vec<PathBuf>,
    views: Vec<View>,
    chunk: usize,
    /// Bytes of a place: the largest blob.
    size: usize,
    /// Places before one is taken from an expert that nobody holds.
    wished: usize,
    /// Most threads that fetch at the same time.
    fetchers: usize,
    state: Mutex<State>,
    work: Condvar,
    /// An expert is complete.
    done: Condvar,
    /// A test that has it stops all reads before they begin.
    #[cfg(test)]
    gate: std::sync::RwLock<()>,
}

impl Shared {
    /// Read the next chunk of a place, without the lock meanwhile. The chunk is counted whatever happens, even a panic: somebody may wait for it.
    fn read<'a>(&'a self, mut q: MutexGuard<'a, State>, i: usize) -> MutexGuard<'a, State> {
        let p = &mut q.places[i];
        let c = p.chunks[p.next];
        p.next += 1;
        let to = p.mem.ptr();
        #[cfg(test)]
        {
            let e = p.expert.unwrap();
            q.begun.push(e);
        }
        drop(q);
        #[cfg(test)]
        drop(self.gate.read());
        // SAFETY: the chunk lies inside the blob, this thread alone has it, and the place is not taken or read by anybody before all its chunks are finished.
        let got = catch_unwind(AssertUnwindSafe(|| unsafe { self.views[c.file].read(&c, to.add(c.to)) })).ok();
        let mut q = lock(&self.state);
        if q.finish(i, c, got) {
            self.done.notify_all();
        }
        q
    }
}

/// A file as memory. Reads through a handle leave what they have read in the working set of the file cache, which grew by 0.4 GB a second until 1 GB was left for all
/// programs; from then on a read took up to a second. What is read here leaves the working set at once, and stays in the file cache as memory that is free for others.
struct View {
    at: *const u8,
    len: usize,
}

// SAFETY: read-only memory that stays mapped while the View lives.
unsafe impl Send for View {}
unsafe impl Sync for View {}

impl View {
    fn new(path: &PathBuf) -> Result<View> {
        let err = |err| Error::Io { what: format!("mapping {}", path.display()), err };
        let f = File::open(path).map_err(err)?;
        let len = f.metadata().map_err(err)?.len() as usize;
        // SAFETY: an open file; the whole of it, read-only, without a name. The view keeps the section alive when its handle is closed.
        let at = unsafe {
            let section = win::CreateFileMappingW(f.as_raw_handle() as _, std::ptr::null_mut(), win::PAGE_READONLY, 0, 0, std::ptr::null());
            if section.is_null() {
                return Err(err(std::io::Error::last_os_error()));
            }
            let at = win::MapViewOfFile(section, win::FILE_MAP_READ, 0, 0, 0);
            let e = std::io::Error::last_os_error();
            win::CloseHandle(section);
            if at.is_null() {
                return Err(err(e));
            }
            at
        };
        Ok(View { at: at as *const u8, len })
    }

    /// Returns how many bytes of the chunk are there. (An unreadable page stops the process here, where a read would return an error.)
    ///
    /// # Safety
    /// `to` is good for writes of `c.len` bytes, and nobody else uses them.
    unsafe fn read(&self, c: &Chunk, to: *mut u8) -> usize {
        let got = c.len.min(self.len.saturating_sub(c.offset as usize));
        if got > 0 {
            // SAFETY: the range lies in the view. The first call asks the disk for all of it at once, without it every page would be a read. The last one takes pages
            // that are not locked out of the working set.
            unsafe {
                let from = self.at.add(c.offset as usize);
                win::PrefetchVirtualMemory(win::GetCurrentProcess(), 1, &win::MemoryRange { addr: from as *mut _, len: got }, 0);
                std::ptr::copy_nonoverlapping(from, to, got);
                win::VirtualUnlock(from.cast(), got);
            }
        }
        got
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: mapped in new(), unmapped once.
        unsafe { win::UnmapViewOfFile(self.at.cast()) };
    }
}

fn work(sh: &Shared) {
    let mut q = lock(&sh.state);
    while !q.quit {
        let Some((i, fetch)) = q.next(sh.fetchers) else {
            q = sh.work.wait(q).unwrap_or_else(|p| p.into_inner());
            continue;
        };
        if fetch {
            q.fetching += 1;
            if q.places[i].waiting() == 1 {
                q.fetches.pop_front();
            }
            if !q.fetches.is_empty() && q.fetching < sh.fetchers {
                sh.work.notify_one();
            }
        }
        q = sh.read(q, i);
        q.fetching -= fetch as usize;
    }
}

#[cfg(test)]
mod tests {
    //! On a small set of two shards. [`Shared::gate`] keeps reads under way for as long as a test wants.
    use super::*;
    use std::time::{Duration, Instant};

    const EXPERTS: usize = 40;

    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut r = Rng(seed);
        (0..n).map(|_| r.below(256) as u8).collect()
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (self.0 >> 40) as usize % n
        }
        fn expert(&mut self) -> (usize, usize) {
            (1 + self.below(3), self.below(EXPERTS))
        }
    }

    /// A shard of two: the experts of some layers in I8, with lengths that need gaps in a blob. The last one ends with the file.
    fn shard(no: u16, layers: Range<u64>) -> Vec<u8> {
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let (mut head, mut data) = (b"GGUF\x03\0\0\0".to_vec(), Vec::new());
        head.extend((3 * (layers.end - layers.start)).to_le_bytes());
        head.extend(2u64.to_le_bytes());
        for (key, v) in [("split.no", no), ("split.count", 2)] {
            head.extend([text(key), 2u32.to_le_bytes().to_vec(), v.to_le_bytes().to_vec()].concat());
        }
        for l in layers {
            for k in ["gate", "up", "down"] {
                data.resize(data.len().next_multiple_of(32), 0);
                let dims = [1001 + l, if k == "down" { 31 } else { 17 }, EXPERTS as u64];
                head.extend([text(&format!("blk.{l}.ffn_{k}_exps.weight")), 3u32.to_le_bytes().to_vec()].concat());
                dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
                head.extend(24u32.to_le_bytes());
                head.extend((data.len() as u64).to_le_bytes());
                data.extend(noise(dims.iter().product::<u64>() as usize, 10 + data.len() as u64 + l));
            }
        }
        head.resize(head.len().next_multiple_of(32), 0);
        [head, data].concat()
    }

    /// The set, in a folder that goes with it. Layers 1 to 3 are used.
    struct Small {
        dir: PathBuf,
        set: GgufSet,
    }

    impl Small {
        fn new(name: &str) -> Small {
            let dir = std::env::temp_dir().join(format!("dsrs-expert-files-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let paths = [dir.join("0.gguf"), dir.join("1.gguf")];
            std::fs::write(&paths[0], shard(0, 0..2)).unwrap();
            std::fs::write(&paths[1], shard(1, 2..4)).unwrap();
            Small { set: GgufSet::open_paths(&paths).unwrap(), dir }
        }

        fn files(&self, threads: usize, places: usize, chunk: usize) -> ExpertFiles {
            ExpertFiles::with_chunk(&self.set, 1..4, threads, places, chunk).unwrap()
        }

        fn check(&self, (l, e): (usize, usize), got: &Held) {
            let (ts, layout) = layer_experts(&self.set, l as u32).unwrap();
            assert_eq!(got.len(), layout.bytes());
            for (t, (at, len)) in ts.into_iter().zip(layout.parts()) {
                let mut want = vec![0; len];
                self.set.read_expert_into(t, e as u64, &mut want).unwrap();
                assert!(got[at..at + len] == want, "expert {e} of layer {l}");
            }
        }

        fn get(&self, f: &ExpertFiles, want: &[(usize, usize)]) -> Vec<Held> {
            let held = f.get(want).unwrap();
            assert_eq!(held.len(), want.len());
            want.iter().zip(&held).for_each(|(&x, h)| self.check(x, h));
            held
        }
    }

    impl Drop for Small {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn until(sh: &Shared, what: &str, is: impl Fn(&State) -> bool) {
        let t0 = Instant::now();
        while !is(&lock(&sh.state)) {
            assert!(t0.elapsed().as_secs() < 20, "it does not come to this: {what}");
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Waits until the threads have nothing to do, and checks that the books agree. Returns the experts that are here (layer * 100 + number), and the number of places.
    fn quiet(f: &ExpertFiles) -> (Vec<usize>, usize) {
        until(&f.shared, "nothing to do", |q| q.fetches.is_empty() && q.fetching == 0 && q.places.iter().all(|p| p.left == 0));
        let q = lock(&f.shared.state);
        let mut order: Vec<usize> = q.order.iter().copied().collect();
        order.sort();
        assert!(order.into_iter().eq(0..q.places.len()) && q.reads.is_empty());
        assert!(q.here.iter().all(|(&x, &i)| q.places[i].expert == Some(x) && q.places[i].failed.is_none() && q.places[i].waiting() == 0));
        assert_eq!(q.here.len(), q.places.iter().filter(|p| p.expert.is_some()).count());
        let mut here: Vec<usize> = q.here.keys().map(|x| x.0 * 100 + x.1).collect();
        here.sort();
        (here, q.places.len())
    }

    /// Chunks that have begun, and those of one expert.
    fn begun(f: &ExpertFiles, x: (usize, usize)) -> usize {
        lock(&f.shared.state).begun.iter().filter(|&&b| b == x).count()
    }
    fn chunks(f: &ExpertFiles, x: (usize, usize)) -> usize {
        f.layer(x.0, x.1).unwrap().chunks(x.1, f.shared.chunk).count()
    }

    #[test]
    fn pieces_cover_a_range_and_share_no_page() {
        let mut r = Rng(1);
        for i in 0..20_000 {
            let (offset, len, most) = (r.below(50_000) as u64, r.below([2, 5000, 100_000][i % 3]), PAGE * (1 + r.below(5)));
            let (mut at, mut page) = (0, None);
            for p in cut(offset, len, most) {
                let pages = (offset as usize + p.start) / PAGE..(offset as usize + p.end).div_ceil(PAGE);
                assert!(p.start == at && p.end > at && pages.len() * PAGE <= most && page.is_none_or(|last| last == pages.start), "{len} at {offset} by {most}");
                (at, page) = (p.end, Some(pages.end));
            }
            assert_eq!(at, len);
        }
    }

    #[test]
    fn experts_are_those_that_ds_gguf_reads() {
        let s = Small::new("all");
        let all: Vec<_> = (1..4).flat_map(|l| (0..EXPERTS).map(move |e| (l, e))).collect();
        for (threads, places, chunk) in [(1, 0, PAGE), (3, 7, 2 * PAGE), (8, 200, CHUNK)] {
            let f = s.files(threads, places, chunk);
            for want in all.chunks(11).chain([&all[..], &[(2, 3), (1, 0), (2, 3)], &[]]) {
                s.get(&f, want);
            }
            for (l, e) in [(0, 0), (4, 0), (1, EXPERTS), (usize::MAX, usize::MAX)] {
                f.fetch(l, e);
                assert!(matches!(f.get(&[(1, 1), (l, e)]), Err(Error::Bad(_))));
            }
            quiet(&f);
            // the threads end with the reader, and what is held stays
            let held = s.get(&f, &[(3, 39)]);
            let shared = Arc::downgrade(&f.shared);
            drop(f);
            assert!(shared.upgrade().is_none(), "a thread is still there");
            s.check((3, 39), &held[0]);
        }
        assert!(ExpertFiles::new(&s.set, 1..4, 0, 5).is_err() && ExpertFiles::new(&s.set, 3..5, 4, 5).is_err());
        fn everywhere<T: Send + Sync + 'static>() {}
        everywhere::<Held>();
        everywhere::<ExpertFiles>();
    }

    #[test]
    fn the_place_used_longest_ago_is_taken_unless_it_is_held() {
        let s = Small::new("order");
        let f = s.files(2, 3, PAGE);
        let get = |e: &[usize]| s.get(&f, &e.iter().map(|&e| (1, e)).collect::<Vec<_>>());
        let first = get(&[0])[0].as_ptr();
        get(&[1]);
        get(&[2]);
        assert_eq!(quiet(&f), (vec![100, 101, 102], 3));
        // it is there: no copy, no read
        assert_eq!((get(&[0])[0].as_ptr(), begun(&f, (1, 0))), (first, chunks(&f, (1, 0))));
        get(&[3]);
        assert_eq!(quiet(&f), (vec![100, 102, 103], 3));
        let two = get(&[2]);
        get(&[4]);
        assert_eq!(quiet(&f), (vec![102, 103, 104], 3));
        get(&[5]);
        get(&[6, 7]);
        assert_eq!(quiet(&f), (vec![102, 106, 107], 3));
        // 6 is the next to go, but it is asked for in the same call
        get(&[8, 6]);
        assert_eq!((quiet(&f), begun(&f, (1, 6))), ((vec![102, 106, 108], 3), chunks(&f, (1, 6))));
        // more at once than there are places
        let many = get(&[0, 1, 3, 4, 5]);
        assert_eq!(quiet(&f), (vec![100, 101, 102, 103, 104, 105], 6));
        s.check((1, 2), &two[0]);
        drop((two, many));
        get(&[9]);
        assert_eq!(quiet(&f), (vec![100, 101, 103, 104, 105, 109], 6));
    }

    #[test]
    fn an_expert_that_several_ask_for_is_read_once() {
        let s = Small::new("once");
        for fetched in [false, true] {
            let f = s.files(4, 10, PAGE);
            let gate = f.shared.gate.write().unwrap();
            if fetched {
                f.fetch(2, 17);
                until(&f.shared, "half of the threads fetch", |q| q.begun.len() == 2);
            }
            std::thread::scope(|t| {
                (0..3).for_each(|_| drop(t.spawn(|| s.get(&f, &[(2, 17), (1, 3)]))));
                until(&f.shared, "all threads and the callers read", |q| q.calls == 3 && q.begun.len() == 4 + 3);
                drop(gate);
            });
            quiet(&f);
            for x in [(2, 17), (1, 3)] {
                assert_eq!(begun(&f, x), chunks(&f, x));
            }
        }
    }

    #[test]
    fn a_get_overtakes_the_fetches_and_takes_over_its_own() {
        let s = Small::new("overtakes");
        let f = s.files(4, 60, PAGE);
        let all: Vec<_> = (0..20).map(|e| (1, e)).collect();
        let gate = f.shared.gate.write().unwrap();
        all.iter().for_each(|x| f.fetch(x.0, x.1));
        until(&f.shared, "half of the threads fetch", |q| q.begun.len() == 2);
        std::thread::scope(|t| {
            t.spawn(|| s.get(&f, &[(1, 10)]));
            until(&f.shared, "the others and the caller read", |q| q.begun.len() == 5);
            drop(gate);
        });
        assert_eq!(quiet(&f).0.len(), 20);
        // no chunk of a fetch has begun before all of the call had
        let n = chunks(&f, (1, 10));
        assert!(lock(&f.shared.state).begun[2..2 + n].iter().all(|&x| x == (1, 10)));
        // what has been fetched is there: nothing more is read
        s.get(&f, &all);
        all.iter().for_each(|&x| assert_eq!(begun(&f, x), chunks(&f, x)));
    }

    #[test]
    fn many_fetches_return_at_once_and_the_oldest_are_forgotten() {
        let s = Small::new("many");
        let f = s.files(4, 100, PAGE);
        let sh = f.shared.clone();
        // nothing can be read now: a fetch that waited for a read would never return
        let gate = sh.gate.write().unwrap();
        f.fetch(1, 0);
        until(&sh, "half of the threads fetch", |q| q.begun.len() == 2);
        let x = |i: usize| (1 + i % 3, i / 3 % EXPERTS);
        for i in 0..1000 {
            f.fetch(x(i).0, x(i).1);
            assert!(lock(&sh.state).fetches.len() <= FETCHES);
        }
        {
            // the last ones wait, and the others have given back their places
            let q = lock(&sh.state);
            let last: Vec<_> = q.fetches.iter().skip(1).map(|&i| q.places[i].expert.unwrap()).collect();
            assert_eq!(last, (1001 - FETCHES..1000).map(x).collect::<Vec<_>>());
            assert!(q.here.len() == FETCHES && q.places.len() <= FETCHES + 1);
        }
        // the threads end without them
        let end = std::thread::spawn(move || drop(f));
        until(&sh, "the end", |q| q.quit);
        drop(gate);
        end.join().unwrap();
        assert_eq!(lock(&sh.state).begun.len(), 2);
    }

    #[test]
    fn a_fetch_takes_no_place_that_is_held_or_waits_for_its_use() {
        let s = Small::new("places");
        let f = s.files(2, 4, PAGE);
        let held = s.get(&f, &[(1, 0), (1, 1)]);
        f.fetch(1, 2);
        f.fetch(1, 3);
        quiet(&f);
        // two are held, and two were fetched for a call that may still come
        f.fetch(1, 4);
        assert_eq!(quiet(&f), (vec![100, 101, 102, 103], 4));
        // one of them has come
        s.get(&f, &[(1, 2)]);
        f.fetch(1, 4);
        assert_eq!(quiet(&f), (vec![100, 101, 103, 104], 4));
        // expert 3 came with fetch 2, and keeps its place until fetch 34
        (5..34).for_each(|_| f.fetch(1, 4));
        f.fetch(1, 5);
        assert_eq!(quiet(&f), (vec![100, 101, 103, 104], 4));
        f.fetch(1, 5);
        assert_eq!(quiet(&f), (vec![100, 101, 104, 105], 4));
        held.iter().enumerate().for_each(|(e, h)| s.check((1, e), h));
        drop(held);
        f.fetch(1, 6);
        assert_eq!(quiet(&f), (vec![101, 104, 105, 106], 4));
        // without any other place a fetch takes that of the oldest one that waits
        let f = s.files(2, 3, PAGE);
        let gate = f.shared.gate.write().unwrap();
        f.fetch(1, 0);
        until(&f.shared, "the first one is under way", |q| q.begun.len() == 1);
        (1..4).for_each(|e| f.fetch(1, e));
        drop(gate);
        assert_eq!(quiet(&f), (vec![100, 102, 103], 3));
    }

    #[test]
    fn an_expert_that_cannot_be_read_leaves_its_place_empty() {
        let s = Small::new("broken");
        let mut f = s.files(3, 4, PAGE);
        let (file, good) = f.layers[2].at[1];
        let end = std::fs::metadata(&f.shared.paths[file]).unwrap().len();
        for at in [end - 10, end - 9000, end, end + 5, end + 1_000_000] {
            f.layers[2].at[1].1 = at;
            for _ in 0..3 {
                let Err(Error::ShortRead { path, offset, want, got }) = f.get(&[(1, 1), (3, 0), (2, 2)]) else { panic!("no error at {at}") };
                assert_eq!(path, f.shared.paths[file]);
                assert!(offset >= at && offset + want <= at + 20_000 && got == end.saturating_sub(offset) && got < want, "{at}: {got} of {want} at {offset}");
                f.fetch(3, 0);
                let (here, places) = quiet(&f);
                assert!(here.contains(&101) && here.contains(&202) && !here.contains(&300) && places <= 4, "{here:?} in {places} places");
            }
            // all who wait for it learn of it
            let calls = lock(&f.shared.state).calls;
            let gate = f.shared.gate.write().unwrap();
            std::thread::scope(|t| {
                let all: Vec<_> = (0..3).map(|_| t.spawn(|| f.get(&[(3, 0)]).is_err())).collect();
                until(&f.shared, "three wait", |q| q.calls == calls + 3);
                drop(gate);
                assert!(all.into_iter().all(|t| t.join().unwrap()));
            });
            f.layers[2].at[1].1 = good;
            s.get(&f, &[(3, 0)]);
            s.get(&f, &[(1, 5), (1, 6), (1, 7), (1, 8)]);
            assert_eq!(quiet(&f), (vec![105, 106, 107, 108], 4));
        }
        // a mistake of this module would be an error too, and no caller that waits forever
        f.layers[2].at[1].0 = 9;
        let e = f.get(&[(3, 1)]).err().unwrap();
        assert!(e.to_string().contains("panicked"), "{e}");
        s.get(&f, &[(2, 1)]);
        quiet(&f);
    }

    #[test]
    fn several_threads_ask_and_fetch_at_the_same_time() {
        let s = Small::new("together");
        for places in [0, 8] {
            let f = s.files(4, places, 2 * PAGE);
            std::thread::scope(|t| {
                for k in 0..5 {
                    let (s, f) = (&s, &f);
                    t.spawn(move || {
                        let mut r = Rng(100 + k);
                        let mut last = Vec::new();
                        for i in 0..200 {
                            (0..2).map(|_| r.expert()).for_each(|x| f.fetch(x.0, x.1));
                            let n = if k == 0 && i % 20 == 0 { 60 } else { 1 + r.below(3) };
                            let want: Vec<_> = (0..n).map(|_| r.expert()).collect();
                            let held = s.get(f, &want);
                            // what is held has not changed meanwhile
                            last.iter().for_each(|(x, h)| s.check(*x, h));
                            last = want.into_iter().zip(held).take(i % 3).collect();
                        }
                    });
                }
            });
            quiet(&f);
            assert!(lock(&f.shared.state).places.iter_mut().all(|p| Arc::get_mut(&mut p.mem).is_some()));
        }
    }
}
