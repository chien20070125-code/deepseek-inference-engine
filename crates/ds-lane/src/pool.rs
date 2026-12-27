//! Persistent threads that run the numbered units of one job at a time.
//!
//! A job has up to two parts, and every thread a range of units in each, which it takes one after the other; when it has done its own, it takes the
//! last ones of the thread that has the most left. The second part is begun when no unit of the first one is left to take, so whoever has a unit of it may
//! wait for the first part to be done.
//! A range is one 64-bit word, `job number << 32 | next << 16 | end`; a unit is taken by compare-and-swap, so a thread that wakes late for an old
//! job can never take (or skip) a unit of the current one. A thread takes units only of the job whose number it has seen, which it can see when all ranges
//! are there. Idle threads spin for a short time, then park.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Arc;
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// `owner`: the thread whose range has the unit (0 is the caller).
type UnitFn = unsafe fn(ctx: *const (), part: usize, owner: usize, unit: usize);
/// What thread `me` does between two jobs, a small step at a time: false = there is nothing to do. Its notes are 0 at first.
type RestFn = unsafe fn(ctx: *const (), me: usize, notes: &mut [usize; 3]) -> bool;

#[derive(Clone, Copy)]
struct Job {
    f: UnitFn,
    ctx: *const (),
}

#[repr(align(128))]
struct Line<T>(T);

struct Shared {
    /// Number of the job: changes when all of its ranges are there.
    number: Line<AtomicU32>,
    done: Line<AtomicU32>,
    job: UnsafeCell<Job>,
    /// Of each part, one for each thread.
    ranges: [Vec<Line<AtomicU64>>; 2],
    parked: Vec<Line<AtomicBool>>,
    quit: AtomicBool,
    spin: Duration,
    rest: (RestFn, *const ()),
}

// SAFETY: `job` is written only by the owner of the pool while no unit is out (all ranges empty, `done` as many as were taken) and read only
// by a thread that has taken a unit of that job; the range's release / acquire orders the two. `ctx` is shared by contract of `Pool::start`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// Units left in a range, if it is one of job `number`.
fn left(r: u64, number: u32) -> u32 {
    if (r >> 32) as u32 == number { (r as u32 & 0xffff) - (r as u32 >> 16) } else { 0 }
}

impl Shared {
    /// Take the first unit of a range of job `number`, or the last one.
    fn take(&self, number: u32, part: usize, owner: usize, last: bool) -> Option<usize> {
        let r = &self.ranges[part][owner].0;
        let mut v = r.load(Acquire);
        while left(v, number) > 0 {
            match r.compare_exchange_weak(v, if last { v - 1 } else { v + 0x1_0000 }, AcqRel, Acquire) {
                Ok(_) => return Some(if last { (v & 0xffff) - 1 } else { v >> 16 & 0xffff } as usize),
                Err(now) => v = now,
            }
        }
        None
    }

    /// The thread with the most units left.
    fn longest(&self, number: u32, part: usize) -> Option<usize> {
        let (n, i) = self.ranges[part].iter().enumerate().map(|(i, r)| (left(r.0.load(Relaxed), number), i)).max()?;
        (n > 0).then_some(i)
    }

    /// Take one unit of job `number` and run it; false if none is left.
    fn step(&self, me: usize, number: u32) -> bool {
        for part in 0..2 {
            let mut owner = me;
            loop {
                if let Some(unit) = self.take(number, part, owner, owner != me) {
                    self.run(part, owner, unit);
                    return true;
                }
                match self.longest(number, part) {
                    Some(i) => owner = i,
                    None => break,
                }
            }
        }
        false
    }

    fn run(&self, part: usize, owner: usize, unit: usize) {
        // a panic in a unit would leave the caller waiting for ever. Forgotten after the unit, not asked
        // `thread::panicking()`: that is also true for a call made from a destructor while the caller unwinds
        struct Bomb;
        impl Drop for Bomb {
            fn drop(&mut self) {
                std::process::abort();
            }
        }
        let bomb = Bomb;
        // SAFETY: this thread holds a unit, so the job stays in place until `done` counts it.
        unsafe {
            let j = *self.job.get();
            (j.f)(j.ctx, part, owner, unit);
        }
        std::mem::forget(bomb);
        self.done.0.fetch_add(1, Release);
    }

    fn worker(&self, me: usize) {
        let (mut seen, mut notes) = (0, [0; 3]);
        loop {
            while self.step(me, seen) {}
            let mut idle = Instant::now();
            loop {
                // SAFETY: by contract of `Pool::new`.
                if unsafe { (self.rest.0)(self.rest.1, me, &mut notes) } {
                    idle = Instant::now();
                } else {
                    for _ in 0..4 {
                        std::hint::spin_loop();
                    }
                }
                if self.quit.load(Relaxed) {
                    return;
                }
                let now = self.number.0.load(Acquire);
                if now != seen {
                    seen = now;
                    break;
                }
                if idle.elapsed() >= self.spin {
                    // SeqCst on both sides: either the starter sees `parked`, or this thread sees the new job
                    let parked = &self.parked[me - 1].0;
                    parked.store(true, SeqCst);
                    while parked.load(SeqCst) && self.number.0.load(SeqCst) == seen && !self.quit.load(SeqCst) {
                        std::thread::park();
                    }
                    parked.store(false, SeqCst);
                    break;
                }
            }
        }
    }

    fn wake(&self, threads: &[Thread]) {
        for (p, t) in self.parked.iter().zip(threads) {
            if p.0.load(SeqCst) && p.0.swap(false, SeqCst) {
                t.unpark();
            }
        }
    }
}

/// The threads. Dropping the pool ends them.
pub(crate) struct Pool {
    sh: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    threads: Vec<Thread>,
    /// Units of the current job that must be done before it is over (fewer than it had after a cancel).
    due: u32,
}

impl Pool {
    /// `threads` counts the caller, who computes inside [`finish`](Self::finish). `cores`: logical CPU of each spawned
    /// thread (used cyclically; empty = not pinned).
    ///
    /// # Safety
    /// `rest` can be called from every spawned thread at any time until the pool is dropped.
    pub unsafe fn new(threads: usize, cores: &[usize], spin: Duration, rest: (RestFn, *const ())) -> std::io::Result<Pool> {
        unsafe fn nothing(_: *const (), _: usize, _: usize, _: usize) {}
        let n = threads.max(1) - 1;
        let ranges = || (0..=n).map(|_| Line(AtomicU64::new(0))).collect();
        let sh = Arc::new(Shared {
            number: Line(AtomicU32::new(0)),
            done: Line(AtomicU32::new(0)),
            job: UnsafeCell::new(Job { f: nothing, ctx: std::ptr::null() }),
            ranges: [ranges(), ranges()],
            parked: (0..n).map(|_| Line(AtomicBool::new(false))).collect(),
            quit: AtomicBool::new(false),
            spin,
            rest,
        });
        let mut pool = Pool { sh: sh.clone(), handles: Vec::new(), threads: Vec::new(), due: 0 };
        for i in 0..n {
            let sh = sh.clone();
            let core = if cores.is_empty() { None } else { Some(cores[i % cores.len()]) };
            let h = std::thread::Builder::new().name(format!("lane-{i}")).spawn(move || {
                if let Some(c) = core {
                    crate::cpu::pin_thread(c);
                }
                sh.worker(i + 1)
            })?;
            pool.threads.push(h.thread().clone());
            pool.handles.push(h);
        }
        Ok(pool)
    }

    /// Start `f(ctx, part, owner, unit)` for all units: `parts[k][i] .. parts[k][i + 1]` are those of thread `i` in part `k`.
    ///
    /// # Safety
    /// `ctx` must stay valid, and usable from several threads, until [`finish`](Self::finish) or
    /// [`cancel`](Self::cancel) returns.
    pub unsafe fn start(&mut self, parts: [&[usize]; 2], f: UnitFn, ctx: *const ()) {
        self.finish();
        *self.sh.job.get() = Job { f, ctx };
        self.sh.done.0.store(0, Relaxed);
        self.due = 0;
        let number = self.sh.number.0.load(Relaxed).wrapping_add(1);
        for (ranges, ends) in self.sh.ranges.iter().zip(parts) {
            for (r, e) in ranges.iter().zip(ends.windows(2)) {
                assert!(e[0] <= e[1] && e[1] <= 0xffff, "too many units");
                self.due += (e[1] - e[0]) as u32;
                r.0.store((number as u64) << 32 | (e[0] as u64) << 16 | e[1] as u64, Release);
            }
        }
        self.sh.number.0.store(number, SeqCst);
        self.sh.wake(&self.threads);
    }

    /// There is something to do between two jobs: wake the threads that sleep.
    pub fn stir(&self) {
        self.sh.wake(&self.threads);
    }

    /// Every unit done?
    pub fn is_done(&self) -> bool {
        self.sh.done.0.load(Acquire) == self.due
    }

    /// Compute along with the threads until the job is over.
    pub fn finish(&mut self) {
        let number = self.sh.number.0.load(Relaxed);
        while self.sh.step(0, number) {}
        let mut spins = 0u32;
        while !self.is_done() {
            spins += 1;
            if spins < 20_000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now(); // a thread holding the last unit may need this CPU
            }
        }
    }

    /// Drop the units nobody has taken yet and wait for the others.
    pub fn cancel(&mut self) {
        let number = self.sh.number.0.load(Relaxed);
        // the second part first: a unit of it that is taken now waits for all units of the first part
        for r in self.sh.ranges.iter().rev().flatten() {
            self.due -= left(r.0.fetch_and(!0xffff_ffff, AcqRel), number);
        }
        self.finish();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.cancel();
        self.sh.quit.store(true, SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
