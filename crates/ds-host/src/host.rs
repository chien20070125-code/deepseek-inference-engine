//! [`Host`]: a [`Core`] on a thread of its own, as the serving side's `Engine`.

use crate::core::{prepare, Core, Live, Load};
use crate::{Config, Model};
use ds_core::engine::{Engine, EngineStatus, Job, JobHandle, SubmitError};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the thread sleeps while it waits for the serving side to let a job go.
const NAP: Duration = Duration::from_millis(1);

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
    load: Arc<Load>,
    next_id: AtomicU64,
    /// Since when the engine is at one step.
    step: Mutex<Option<Instant>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct Host {
    shared: Arc<Shared>,
    cfg: Config,
    thread: Option<JoinHandle<()>>,
}

impl Host {
    /// Start the thread. `load` runs on it (so the model need not be `Send`) and reports progress from 0 to 1; until it returns, `submit`
    /// answers `Loading`.
    pub fn start<M, F>(cfg: Config, load: F) -> Host
    where
        M: Model,
        F: FnOnce(&dyn Fn(f32)) -> Result<M, String> + Send + 'static,
    {
        let shared = Arc::new(Shared::default());
        let (s, c) = (shared.clone(), cfg.clone());
        let thread = std::thread::spawn(move || run(&s, c, load));
        Host { shared, cfg, thread: Some(thread) }
    }

    /// For how long the engine has been at one step, which is a matter of seconds at most.
    pub fn at_one_step(&self) -> Duration {
        self.shared.step.lock().unwrap_or_else(|e| e.into_inner()).map_or(Duration::ZERO, |t| t.elapsed())
    }

    /// Why the model cannot be used any more, or could not be loaded.
    pub fn down(&self) -> Option<String> {
        self.shared.lock().down.clone()
    }
}

fn run<M: Model>(s: &Shared, cfg: Config, load: impl FnOnce(&dyn Fn(f32)) -> Result<M, String>) {
    let progress = |x: f32| s.lock().loaded = x.clamp(0.0, 1.0);
    let made = catch_unwind(AssertUnwindSafe(|| load(&progress)));
    let mut core = match made.unwrap_or_else(|_| Err("loading the model panicked".into())) {
        Ok(model) => Core::with_load(model, cfg, s.load.clone()),
        Err(e) => {
            s.lock().down = Some(e);
            return;
        }
    };
    {
        let mut g = s.lock();
        (g.context, g.seats, g.loaded, g.ready) = (core.model().context(), core.model().seats(), 1.0, true);
    }
    let mut idle = false;
    loop {
        {
            let mut g = s.lock();
            if idle && core.busy() && !g.stop && g.new.is_empty() {
                g = s.wake.wait_timeout(g, NAP).unwrap_or_else(|e| e.into_inner()).0;
            }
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
        let at = |t| *s.step.lock().unwrap_or_else(|e| e.into_inner()) = t;
        at(Some(Instant::now()));
        let did = catch_unwind(AssertUnwindSafe(|| core.step()));
        at(None);
        match did {
            Ok(did) => idle = !did,
            Err(_) => core.kill("the engine panicked".into()),
        }
        if let Some(why) = core.down().map(str::to_string) {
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

impl Engine for Host {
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
        let load = &self.shared.load;
        let waiting = load.waiting.load(SeqCst);
        if waiting >= self.cfg.queue + g.seats.saturating_sub(load.running.load(SeqCst)) {
            return Err(SubmitError::Busy { waiting: waiting as u32 });
        }
        load.waiting.fetch_add(1, SeqCst);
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
            running: self.shared.load.running.load(SeqCst) as u32,
            waiting: self.shared.load.waiting.load(SeqCst) as u32,
        }
    }
}

impl Drop for Host {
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
