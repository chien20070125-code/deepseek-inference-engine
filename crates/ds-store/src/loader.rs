//! Unbuffered overlapped reads of byte ranges of the shards into caller memory.
//!
//! The ranges are merged into sector-aligned requests of `request_bytes`; `depth` of them are in flight on one
//! completion port; `threads` workers take completions, copy the wanted bytes out of the staging buffer and issue
//! the next request. The staging copy is needed because unbuffered reads want aligned offsets, lengths and
//! addresses and GGUF tensors have none of the three.

use crate::{win, Error, PageMem, Result};
use ds_gguf::{GgufSet, TensorInfo};
use std::cell::UnsafeCell;
use std::fs::File;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Covers 512-byte and 4 KiB sector disks.
const SECTOR: u64 = 4096;
/// Unwanted bytes a request may read over to reach the next range.
const MAX_GAP: u64 = 64 * 1024;

/// One wanted range: `dst.len()` bytes at `offset` of file `shard` (an index into `paths`).
pub struct FileRead<'a> {
    pub shard: usize,
    pub offset: u64,
    pub dst: &'a mut [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOpts {
    /// Size of one disk request (multiple of 4096).
    pub request_bytes: usize,
    /// Requests in flight.
    pub depth: usize,
    /// Threads that copy out of the staging buffers and issue requests.
    pub threads: usize,
}

impl Default for LoadOpts {
    fn default() -> Self {
        LoadOpts { request_bytes: 8 << 20, depth: 16, threads: 4 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadStats {
    /// Bytes delivered to the caller.
    pub bytes: u64,
    /// Bytes asked from the disk (sector rounding and gaps included).
    pub disk_bytes: u64,
    pub requests: u64,
    pub seconds: f64,
}

struct CopyOut {
    from: usize,
    len: usize,
    dst: *mut u8,
}

struct Req {
    shard: usize,
    offset: u64,
    len: usize,
    /// Bytes from the request start that must arrive (the tail of the last sector may lie past the end of file).
    need: usize,
    copies: Vec<CopyOut>,
}

#[repr(C)]
struct Slot {
    ov: UnsafeCell<win::Overlapped>, // first field: the completion's pointer is the slot's address
    req: AtomicUsize,
}

struct Job<'p> {
    paths: &'p [PathBuf],
    files: Vec<Option<File>>,
    port: *mut std::ffi::c_void,
    reqs: Vec<Req>,
    slots: Vec<Slot>,
    staging: PageMem,
    request_bytes: usize,
    next: AtomicUsize,
    in_flight: AtomicUsize,
    issued: AtomicU64,
    completed: AtomicU64,
    done_bytes: AtomicU64,
    stop: AtomicBool,
    error: Mutex<Option<Error>>,
}

// SAFETY: a slot (its OVERLAPPED and staging buffer) is owned either by the kernel or by the one thread that took
// its completion; destination ranges are disjoint because they come from distinct &mut slices and each byte of
// them is in exactly one CopyOut.
unsafe impl Sync for Job<'_> {}

impl Job<'_> {
    fn fail(&self, e: Error) {
        let mut g = self.error.lock().unwrap_or_else(|p| p.into_inner());
        g.get_or_insert(e);
        self.stop.store(true, SeqCst);
    }

    fn buffer(&self, slot: usize) -> *mut u8 {
        // SAFETY: slot < depth and the staging block holds depth * request_bytes.
        unsafe { crate::HostMem::ptr(&self.staging).add(slot * self.request_bytes) }
    }

    /// Start request `r` on slot `s`. The slot counts in `in_flight` already; false = not started.
    fn issue(&self, s: usize, r: usize) -> bool {
        let q = &self.reqs[r];
        let slot = &self.slots[s];
        slot.req.store(r, SeqCst);
        let file = self.files[q.shard].as_ref().expect("opened for every request");
        // SAFETY: the slot is idle (never issued, or its completion was taken by this thread); the buffer and the
        // OVERLAPPED live until in_flight reaches 0, which is waited for before the Job is dropped.
        let ok = unsafe {
            let ov = slot.ov.get();
            *ov = win::Overlapped { internal: 0, internal_high: 0, offset: q.offset as u32, offset_high: (q.offset >> 32) as u32, event: std::ptr::null_mut() };
            win::ReadFile(file.as_raw_handle() as _, self.buffer(s), q.len as u32, std::ptr::null_mut(), ov)
        };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() != Some(win::ERROR_IO_PENDING) {
                let path = self.paths[q.shard].clone();
                self.fail(match err.raw_os_error() {
                    Some(win::ERROR_HANDLE_EOF) => Error::ShortRead { path, offset: q.offset, want: q.need as u64, got: 0 },
                    _ => Error::Io { what: path.display().to_string(), err },
                });
                return false;
            }
        }
        self.issued.fetch_add(1, SeqCst);
        true
    }

    fn worker(&self, cancel: &AtomicBool) {
        while self.in_flight.load(SeqCst) > 0 {
            let (mut bytes, mut key, mut ov) = (0u32, 0usize, std::ptr::null_mut());
            // SAFETY: out pointers are valid locals; the port lives as long as the Job.
            let ok = unsafe { win::GetQueuedCompletionStatus(self.port, &mut bytes, &mut key, &mut ov, 5) };
            let err = std::io::Error::last_os_error();
            if ov.is_null() {
                continue; // time-out
            }
            self.completed.fetch_add(1, SeqCst);
            let s = (ov as usize - self.slots.as_ptr() as usize) / std::mem::size_of::<Slot>();
            let q = &self.reqs[self.slots[s].req.load(SeqCst)];
            let stopping = || self.stop.load(SeqCst) || cancel.load(SeqCst);
            if !stopping() {
                let path = || self.paths[q.shard].clone();
                if ok == 0 && err.raw_os_error() != Some(win::ERROR_HANDLE_EOF) {
                    self.fail(Error::Io { what: path().display().to_string(), err });
                } else if (bytes as usize) < q.need {
                    self.fail(Error::ShortRead { path: path(), offset: q.offset, want: q.need as u64, got: bytes as u64 });
                } else {
                    for c in &q.copies {
                        // SAFETY: from + len <= need <= bytes read; dst was cut from a live &mut slice of that length.
                        unsafe { std::ptr::copy_nonoverlapping(self.buffer(s).add(c.from), c.dst, c.len) };
                        self.done_bytes.fetch_add(c.len as u64, SeqCst);
                    }
                }
            }
            if !stopping() {
                let r = self.next.fetch_add(1, SeqCst);
                if r < self.reqs.len() && self.issue(s, r) {
                    continue;
                }
            }
            self.in_flight.fetch_sub(1, SeqCst);
        }
    }
}

/// Merge the ranges (sorted by place in the files) into aligned requests.
fn plan(mut reads: Vec<FileRead<'_>>, request_bytes: u64) -> Vec<Req> {
    reads.sort_by_key(|r| (r.shard, r.offset));
    let mut out: Vec<Req> = Vec::new();
    for r in reads {
        let (mut off, mut left, mut dst) = (r.offset, r.dst.len(), r.dst.as_mut_ptr());
        while left > 0 {
            let fits = out.last().is_some_and(|q| {
                q.shard == r.shard && off >= q.offset && off < q.offset + request_bytes && off <= q.offset + q.need as u64 + MAX_GAP
            });
            if !fits {
                out.push(Req { shard: r.shard, offset: off / SECTOR * SECTOR, len: 0, need: 0, copies: Vec::new() });
            }
            let q = out.last_mut().expect("just pushed");
            let from = (off - q.offset) as usize;
            let n = left.min(request_bytes as usize - from);
            q.copies.push(CopyOut { from, len: n, dst });
            q.need = q.need.max(from + n);
            q.len = q.need.div_ceil(SECTOR as usize) * SECTOR as usize;
            off += n as u64;
            left -= n;
            // SAFETY: stays inside (or one past) the slice: n <= left.
            dst = unsafe { dst.add(n) };
        }
    }
    out
}

/// Read all ranges. `progress(done, total)` is called on the calling thread about every 5 ms and once at the end.
/// Setting `cancel` (from any thread, or from `progress`) stops issuing, aborts what is in flight, waits for it and
/// returns [`Error::Cancelled`]; on any error the same wait happens before the return.
pub fn read_ranges(paths: &[PathBuf], reads: Vec<FileRead<'_>>, opts: LoadOpts, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<LoadStats> {
    let t0 = Instant::now();
    let rb = opts.request_bytes;
    if rb == 0 || rb as u64 % SECTOR != 0 || rb > 1 << 30 || opts.depth == 0 || opts.threads == 0 {
        return Err(Error::Bad(format!("bad load options {opts:?}")));
    }
    let mut files: Vec<Option<File>> = (0..paths.len()).map(|_| None).collect();
    let mut sizes = vec![0u64; paths.len()];
    let mut total = 0u64;
    for r in &reads {
        let path = paths.get(r.shard).ok_or_else(|| Error::Bad(format!("shard {} of {}", r.shard, paths.len())))?;
        let io = |err| Error::Io { what: path.display().to_string(), err };
        if files[r.shard].is_none() {
            let f = std::fs::OpenOptions::new().read(true).custom_flags(win::FILE_FLAG_NO_BUFFERING | win::FILE_FLAG_OVERLAPPED).open(path).map_err(io)?;
            sizes[r.shard] = f.metadata().map_err(io)?.len();
            files[r.shard] = Some(f);
        }
        let need = r.offset.checked_add(r.dst.len() as u64).ok_or_else(|| Error::Bad("range overflows".into()))?;
        if need > sizes[r.shard] {
            return Err(Error::ShortFile { path: path.clone(), need, have: sizes[r.shard] });
        }
        total += r.dst.len() as u64;
    }
    if cancel.load(SeqCst) {
        return Err(Error::Cancelled { issued: 0, completed: 0 });
    }
    let reqs = plan(reads, rb as u64);
    if reqs.is_empty() {
        progress(0, 0);
        return Ok(LoadStats::default());
    }
    let depth = opts.depth.min(reqs.len());
    let staging = PageMem::new(depth * rb)?;

    // SAFETY: INVALID_HANDLE_VALUE asks for a new port.
    let port = unsafe { win::CreateIoCompletionPort(-1isize as _, std::ptr::null_mut(), 0, opts.threads as u32) };
    if port.is_null() {
        return Err(Error::Io { what: "CreateIoCompletionPort".into(), err: std::io::Error::last_os_error() });
    }
    struct Port(*mut std::ffi::c_void);
    impl Drop for Port {
        fn drop(&mut self) {
            // SAFETY: a port created above, closed once, after the last request completed.
            unsafe { win::CloseHandle(self.0) };
        }
    }
    let _port = Port(port);
    for (i, f) in files.iter().enumerate() {
        if let Some(f) = f {
            // SAFETY: an overlapped file handle and a live port.
            if unsafe { win::CreateIoCompletionPort(f.as_raw_handle() as _, port, 0, 0) }.is_null() {
                return Err(Error::Io { what: paths[i].display().to_string(), err: std::io::Error::last_os_error() });
            }
        }
    }
    let disk_bytes = reqs.iter().map(|q| q.len as u64).sum();
    let job = Job {
        paths,
        files,
        port,
        slots: (0..depth).map(|_| Slot { ov: UnsafeCell::new(win::Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: std::ptr::null_mut() }), req: AtomicUsize::new(0) }).collect(),
        reqs,
        staging,
        request_bytes: rb,
        next: AtomicUsize::new(depth),
        in_flight: AtomicUsize::new(0),
        issued: AtomicU64::new(0),
        completed: AtomicU64::new(0),
        done_bytes: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        error: Mutex::new(None),
    };
    for s in 0..depth {
        job.in_flight.fetch_add(1, SeqCst);
        if !job.issue(s, s) {
            job.in_flight.fetch_sub(1, SeqCst);
            break;
        }
    }
    std::thread::scope(|sc| {
        let workers: Vec<_> = (0..opts.threads).map(|_| sc.spawn(|| job.worker(cancel))).collect();
        let mut aborted = false;
        while !workers.iter().all(|w| w.is_finished()) {
            std::thread::sleep(Duration::from_millis(5));
            progress(job.done_bytes.load(SeqCst), total);
            if !aborted && (cancel.load(SeqCst) || job.stop.load(SeqCst)) {
                aborted = true;
                for f in job.files.iter().flatten() {
                    // SAFETY: a live handle; aborted requests still deliver their completions, which the workers drain.
                    unsafe { win::CancelIoEx(f.as_raw_handle() as _, std::ptr::null_mut()) };
                }
            }
        }
    });
    let (issued, completed) = (job.issued.load(SeqCst), job.completed.load(SeqCst));
    debug_assert_eq!(issued, completed);
    if let Some(e) = job.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
        return Err(e);
    }
    // Without an error only a cancel leaves bytes out. The flag may be clear again by now, so it is not asked.
    if job.done_bytes.load(SeqCst) < total {
        return Err(Error::Cancelled { issued, completed });
    }
    progress(total, total);
    Ok(LoadStats { bytes: total, disk_bytes, requests: issued, seconds: t0.elapsed().as_secs_f64() })
}

/// Whole tensors as they are into caller memory; each buffer must be exactly `t.len` bytes.
pub fn load_tensors(set: &GgufSet, items: Vec<(&TensorInfo, &mut [u8])>, opts: LoadOpts, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<LoadStats> {
    let paths: Vec<PathBuf> = set.shards().iter().map(|s| s.path.clone()).collect();
    let mut reads = Vec::with_capacity(items.len());
    for (t, dst) in items {
        if dst.len() as u64 != t.len {
            return Err(Error::WrongSize { what: t.name.clone(), want: t.len, got: dst.len() as u64 });
        }
        reads.push(FileRead { shard: t.shard, offset: t.offset, dst });
    }
    read_ranges(&paths, reads, opts, cancel, progress)
}
