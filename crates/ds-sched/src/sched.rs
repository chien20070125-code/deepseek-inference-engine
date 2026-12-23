//! [`Sched`]: the scheduler on its own thread, as the serving side's `Engine`.

use crate::backend::Backend;
use crate::core::{prepare, Core, Counts, Live};
use crate::Config;
use ds_core::engine::{Engine, EngineStatus, Job, JobHandle, SubmitError};
use ds_state::Store;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

#[derive(Default)]
struct Inbox {
    new: Vec<Live>,
    stop: bool,
    ready: bool,
    loaded: f32,
    context: usize,
    seats: usize,
    down: Option<String>,
}

#[derive(Default)]
struct Shared {
    inbox: Mutex<Inbox>,
    wake: Condvar,
    counts: Arc<Counts>,
    next_id: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct Sched {
    shared: Arc<Shared>,
    cfg: Config,
    thread: Option<JoinHandle<()>>,
}

impl Sched {
    /// Start the scheduler thread. `load` runs on that thread (so the backend need not be `Send`) and reports
    /// progress from 0 to 1; until it returns, `submit` answers `Loading`.
    pub fn start<B, F>(cfg: Config, load: F) -> Sched
    where
        B: Backend,
        F: FnOnce(&dyn Fn(f32)) -> Result<(B, Store), String> + Send + 'static,
    {
        let shared = Arc::new(Shared::default());
        let (s, c) = (shared.clone(), cfg.clone());
        let thread = std::thread::spawn(move || run(&s, c, load));
        Sched { shared, cfg, thread: Some(thread) }
    }
}

fn run<B: Backend>(s: &Shared, cfg: Config, load: impl FnOnce(&dyn Fn(f32)) -> Result<(B, Store), String>) {
    let progress = |x: f32| s.lock().loaded = x.clamp(0.0, 1.0);
    let built = catch_unwind(AssertUnwindSafe(|| {
        let (backend, store) = load(&progress)?;
        Core::with_counts(backend, store, cfg, s.counts.clone())
    }));
    let mut core = match built.unwrap_or_else(|_| Err("loading the model panicked".into())) {
        Ok(core) => core,
        Err(e) => {
            s.lock().down = Some(e);
            return;
        }
    };
    {
        let limits = core.backend().limits();
        let mut g = s.lock();
        g.context = limits.context;
        g.seats = limits.seats;
        g.loaded = 1.0;
        g.ready = true;
    }
    loop {
        {
            let mut g = s.lock();
            while !g.stop && g.new.is_empty() && !core.busy() {
                g = s.wake.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            for live in g.new.drain(..) {
                core.push(live);
            }
            if g.stop {
                break;
            }
        }
        if catch_unwind(AssertUnwindSafe(|| core.step())).is_err() {
            // a job taken out of its seat for the panicking call is gone: its channel closes
            core.kill("the backend panicked".into());
        }
        if let Some(why) = core.down() {
            let why = why.to_string();
            // no job can be pushed after this, so the last ones are failed here
            let mut g = s.lock();
            g.down = Some(why.clone());
            for live in g.new.drain(..) {
                core.push(live);
            }
            drop(g);
            core.kill(why);
        }
    }
    core.shutdown("the engine is shutting down");
}

impl Engine for Sched {
    fn submit(&self, job: Job) -> Result<JobHandle, SubmitError> {
        let context = {
            let g = self.shared.lock();
            if let Some(why) = &g.down {
                return Err(SubmitError::Down(why.clone()));
            }
            if !g.ready {
                return Err(SubmitError::Loading);
            }
            g.context
        };
        // outside the lock: hashing the pictures takes a while
        let (live, handle) = prepare(job, context, self.shared.next_id.fetch_add(1, SeqCst) + 1)?;
        let mut g = self.shared.lock();
        if let Some(why) = &g.down {
            return Err(SubmitError::Down(why.clone()));
        }
        let c = &self.shared.counts;
        let waiting = c.waiting.load(SeqCst);
        if waiting >= self.cfg.queue + g.seats.saturating_sub(c.running.load(SeqCst)) {
            return Err(SubmitError::Busy { waiting: waiting as u32 });
        }
        c.waiting.fetch_add(1, SeqCst);
        g.new.push(live);
        drop(g);
        self.shared.wake.notify_one();
        Ok(handle)
    }

    fn status(&self) -> EngineStatus {
        let g = self.shared.lock();
        EngineStatus {
            ready: g.ready && g.down.is_none(),
            loaded: g.loaded,
            model: self.cfg.model.clone(),
            context: g.context as u32,
            running: self.shared.counts.running.load(SeqCst) as u32,
            waiting: self.shared.counts.waiting.load(SeqCst) as u32,
        }
    }
}

impl Drop for Sched {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // nothing should be left; a dropped job sends its last event
        self.shared.lock().new.clear();
    }
}
