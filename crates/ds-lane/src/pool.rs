//! Persistent threads that run the numbered units of one job at a time.
//!
//! One 64-bit ticket holds `job number << 32 | units not yet taken`; a unit is taken by compare-and-swap, so a thread
//! that wakes late for an old job can never take (or skip) a unit of the current one. Idle threads spin for a short
//! time, then park.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Arc;
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

type UnitFn = unsafe fn(ctx: *const (), unit: usize);

#[derive(Clone, Copy)]
struct Job {
    f: UnitFn,
    ctx: *const (),
    n: u32,
}

#[repr(align(128))]
struct Line<T>(T);

struct Shared {
    ticket: Line<AtomicU64>,
    done: Line<AtomicU32>,
    job: UnsafeCell<Job>,
    parked: Vec<Line<AtomicBool>>,
    quit: AtomicBool,
    spin: Duration,
}

// SAFETY: `job` is written only by the owner of the pool while no unit is out (ticket 0 units, done == n) and read only
// by a thread that has taken a unit of that job; the ticket's release / acquire orders the two. `ctx` is shared by
// contract of `Pool::start`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    /// Take one unit and run it; false if none is left.
    fn step(&self) -> bool {
        let mut t = self.ticket.0.load(Acquire);
        loop {
            if t as u32 == 0 {
                return false;
            }
            match self.ticket.0.compare_exchange_weak(t, t - 1, AcqRel, Acquire) {
                Ok(_) => break,
                Err(now) => t = now,
            }
        }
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
            (j.f)(j.ctx, (j.n - t as u32) as usize);
        }
        std::mem::forget(bomb);
        self.done.0.fetch_add(1, Release);
        true
    }

    fn worker(&self, me: usize) {
        loop {
            while self.step() {}
            let idle = Instant::now();
            loop {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                if self.quit.load(Relaxed) {
                    return;
                }
                if self.ticket.0.load(Relaxed) as u32 != 0 {
                    break;
                }
                if idle.elapsed() >= self.spin {
                    // SeqCst on both sides: either the starter sees `parked`, or this thread sees the new ticket
                    self.parked[me].0.store(true, SeqCst);
                    while self.parked[me].0.load(SeqCst) && self.ticket.0.load(SeqCst) as u32 == 0 && !self.quit.load(SeqCst) {
                        std::thread::park();
                    }
                    self.parked[me].0.store(false, SeqCst);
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
    /// Units of the current job that must be done before it is over (fewer than its `n` after a cancel).
    due: u32,
}

impl Pool {
    /// `threads` counts the caller, who computes inside [`finish`](Self::finish). `cores`: logical CPU of each spawned
    /// thread (used cyclically; empty = not pinned).
    pub fn new(threads: usize, cores: &[usize], spin: Duration) -> std::io::Result<Pool> {
        unsafe fn nothing(_: *const (), _: usize) {}
        let n = threads.max(1) - 1;
        let sh = Arc::new(Shared {
            ticket: Line(AtomicU64::new(0)),
            done: Line(AtomicU32::new(0)),
            job: UnsafeCell::new(Job { f: nothing, ctx: std::ptr::null(), n: 0 }),
            parked: (0..n).map(|_| Line(AtomicBool::new(false))).collect(),
            quit: AtomicBool::new(false),
            spin,
        });
        let mut pool = Pool { sh: sh.clone(), handles: Vec::new(), threads: Vec::new(), due: 0 };
        for i in 0..n {
            let sh = sh.clone();
            let core = if cores.is_empty() { None } else { Some(cores[i % cores.len()]) };
            let h = std::thread::Builder::new().name(format!("lane-{i}")).spawn(move || {
                if let Some(c) = core {
                    crate::cpu::pin_thread(c);
                }
                sh.worker(i)
            })?;
            pool.threads.push(h.thread().clone());
            pool.handles.push(h);
        }
        Ok(pool)
    }

    /// Start `f(ctx, 0..n)`. Units are taken in order, each by one thread.
    ///
    /// # Safety
    /// `ctx` must stay valid, and usable from several threads, until [`finish`](Self::finish) or
    /// [`cancel`](Self::cancel) returns.
    pub unsafe fn start(&mut self, n: usize, f: UnitFn, ctx: *const ()) {
        self.finish();
        let n = u32::try_from(n).expect("unit count");
        *self.sh.job.get() = Job { f, ctx, n };
        self.due = n;
        self.sh.done.0.store(0, Relaxed);
        let gen = (self.sh.ticket.0.load(Relaxed) >> 32).wrapping_add(1);
        self.sh.ticket.0.store(gen << 32 | n as u64, SeqCst);
        self.sh.wake(&self.threads);
    }

    /// Every unit done?
    pub fn is_done(&self) -> bool {
        self.sh.done.0.load(Acquire) == self.due
    }

    /// Compute along with the threads until the job is over.
    pub fn finish(&mut self) {
        while self.sh.step() {}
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
        let left = self.sh.ticket.0.fetch_and(!0xffff_ffff, AcqRel) as u32;
        self.due -= left;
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
