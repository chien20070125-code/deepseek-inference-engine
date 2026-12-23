//! The CPU lane: routed experts that are not in VRAM when their layer runs, computed by the CPU from their GGUF bytes.
//!
//! One call takes `T` rows (1 to 8) of the FFN input and a list of experts, each with a weight per row, and returns per
//! row `sum over experts of w * down . swiglu(gate . x, up . x)` - ds-ref's expert, without the shared expert.
//! All experts of a call are cut into small pieces that the threads take one after the other, so a single expert uses
//! every thread. The result does not depend on the thread count: every output value is computed by one thread from
//! whole rows, and the experts are added in the order given.
//!
//! ```no_run
//! # let (x, gate, up, down) = (vec![0f32; 5120], vec![0u8; 0], vec![0u8; 0], vec![0u8; 0]);
//! use ds_lane::{Arith, Expert, Lane, LaneConfig, Pick, QuantFormat};
//! let mut lane = Lane::new(LaneConfig { threads: 16, ..Default::default() }).unwrap();
//! let e = Expert { gate: &gate, up: &up, down: &down, gate_up: QuantFormat::IQ1M, down_fmt: QuantFormat::IQ2XXS };
//! let picks = [Pick::new(e, &[0.7])];
//! let mut out = vec![0f32; 5120];
//! lane.run_with(&x, &picks, Arith::Exact, &mut out, || { /* GPU work of the same layer */ }).unwrap();
//! ```

#![warn(missing_docs)]

#[cfg(not(target_arch = "x86_64"))]
compile_error!("ds-lane has x86-64 kernels only");

pub mod cpu;
mod kern;
mod pool;
mod tab;

pub use ds_quant::QuantFormat;
pub use kern::{Arith, Isa};

#[cfg(test)]
mod tests;

use kern::{quant256, row_fns, Act, RowFns};
use pool::Pool;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::Duration;

/// Most rows in one call.
pub const MAX_ROWS: usize = 8;
/// Gate / up rows a piece (both matrices: 72 to 95 KB at 1120 to 1480 bytes a row).
const GU_ROWS: usize = 32;
/// Down rows a piece, of every expert of the call.
const DOWN_ROWS: usize = 32;
/// Rows computed for 4 activations before the next 4 take the same rows (from cache).
const SUB: usize = 8;

/// Shapes, threads and limits of a [`Lane`].
#[derive(Clone, Debug)]
pub struct LaneConfig {
    /// Threads that compute, the caller included (it computes while it waits): `threads - 1` are spawned.
    pub threads: usize,
    /// Logical CPU of each spawned thread, used cyclically; empty = not pinned. See [`cpu::cores`].
    pub cores: Vec<usize>,
    /// Microseconds a thread without work spins before it parks (a parked thread takes tens of us to come back).
    pub spin_us: u64,
    /// Model width.
    pub dim: usize,
    /// Expert hidden width.
    pub ff: usize,
    /// SwiGLU clamp (`deepseek41.swiglu_clamp_exp`).
    pub clamp: f32,
    /// Most experts in one call.
    pub max_experts: usize,
    /// Kernels; the best the CPU has by default.
    pub isa: Isa,
}

impl Default for LaneConfig {
    fn default() -> Self {
        LaneConfig { threads: 16, cores: Vec::new(), spin_us: 200, dim: 5120, ff: 2304, clamp: 10.0, max_experts: 48, isa: Isa::detect() }
    }
}

/// The three matrices of one expert as they are in the GGUF file.
#[derive(Clone, Copy, Debug)]
pub struct Expert<'a> {
    /// `ff` rows of `dim` values.
    pub gate: &'a [u8],
    /// `ff` rows of `dim` values.
    pub up: &'a [u8],
    /// `dim` rows of `ff` values.
    pub down: &'a [u8],
    /// Format of `gate` and `up`.
    pub gate_up: QuantFormat,
    /// Format of `down`.
    pub down_fmt: QuantFormat,
}

/// One expert of a call and its weight in each row; weight 0 = the row did not pick it.
#[derive(Clone, Copy, Debug)]
pub struct Pick<'a> {
    /// The expert, or the first of its two parts.
    pub expert: Expert<'a>,
    /// The other part of an expert that is held in two parts, see [`Pick::split`].
    pub rest: Option<Expert<'a>>,
    /// Not 0: hidden units of the first part, see [`Pick::cut`].
    pub cut: usize,
    /// Weight per row.
    pub w: [f32; MAX_ROWS],
}

impl<'a> Pick<'a> {
    /// Weights of the first `w.len()` rows (at most 8), 0 for the others.
    pub fn new(expert: Expert<'a>, w: &[f32]) -> Self {
        let mut all = [0.0; MAX_ROWS];
        all[..w.len()].copy_from_slice(w);
        Pick { expert, rest: None, cut: 0, w: all }
    }
    /// The same for an expert whose hidden units lie in two parts, one behind the other: `first` has the first rows of `gate` and
    /// `up` and the first columns of `down` (a multiple of 256), `rest` the others.
    pub fn split(first: Expert<'a>, rest: Expert<'a>, w: &[f32]) -> Self {
        Pick { rest: Some(rest), ..Pick::new(first, w) }
    }
    /// An expert in one piece, computed like one in two parts of which the first has `cut` hidden units: the same bits.
    pub fn cut(expert: Expert<'a>, cut: usize, w: &[f32]) -> Self {
        Pick { cut, ..Pick::new(expert, w) }
    }
}

/// A call the lane cannot take (shape, format or count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneError(pub String);

impl std::fmt::Display for LaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LaneError {}

/// f32 buffer aligned to a cache line, reached through its raw pointer (the threads write disjoint parts).
struct Buf {
    p: *mut f32,
    lines: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([f32; 16]);

impl Buf {
    fn new(len: usize) -> Buf {
        let v = vec![Line([0.0; 16]); len.div_ceil(16)].into_boxed_slice();
        Buf { lines: v.len(), p: Box::into_raw(v) as *mut f32 }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: the box made in `new`.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.p as *mut Line, self.lines)) });
    }
}

/// Hidden units `from .. to` of an expert.
#[derive(Clone, Copy)]
struct Part {
    from: usize,
    to: usize,
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    /// Bytes of a row of `down`.
    d_rb: usize,
}

/// One expert of the current job, with the rows that picked it packed to the front.
#[derive(Clone, Copy)]
struct Task {
    /// The second one is empty for an expert in one piece.
    part: [Part; 2],
    gu_rb: usize,
    gu: RowFns,
    d: RowFns,
    m: usize,
    /// FFN input of each packed row.
    x: [Act; MAX_ROWS],
    /// Its hidden activations.
    h: [Act; MAX_ROWS],
    row: [usize; MAX_ROWS],
    w: [f32; MAX_ROWS],
}

struct Job {
    tasks: Vec<Task>,
    n_gu: usize,
    gu_per: usize,
    rows: usize,
    q8: bool,
    dim: usize,
    ff: usize,
    clamp: f32,
    out: *mut f32,
}

/// Reused memory of the calls. The threads write disjoint parts through raw pointers.
struct State {
    job: UnsafeCell<Job>,
    gu_done: AtomicU32,
    /// Gate / up pieces still to come, per expert and 256 hidden values (q8 rounds a block when its last one is in).
    blk_left: Vec<AtomicU32>,
}

/// The lane: its threads and its buffers. No call allocates.
pub struct Lane {
    pool: Pool,
    cfg: LaneConfig,
    st: Box<State>,
    /// FFN inputs, hidden values, and their int8 forms.
    x: Buf,
    xq: Buf,
    h: Buf,
    hq: Buf,
    out: Buf,
    exact: [Option<RowFns>; 3],
    q8: [Option<RowFns>; 3],
}

// SAFETY: the raw pointers in `State` / `Buf` point into this struct's own heap memory or, during a call, into the
// expert bytes the caller lends for it.
unsafe impl Send for Lane {}

const FMTS: [QuantFormat; 3] = [QuantFormat::IQ1M, QuantFormat::IQ2XXS, QuantFormat::IQ2XS];

/// f32 values that hold the int8 form of `n` activations: `n` bytes and one scale per 256.
fn q_len(n: usize) -> usize {
    (n / 4 + n / 256).next_multiple_of(16)
}

/// # Safety
/// `x` / `q` are slots of `n` values in `Buf`s of the matching strides.
unsafe fn act(x: *const f32, q: *const f32, n: usize) -> Act {
    Act { x, q: q as *const i8, qd: q.add(n / 4) }
}

/// Round block `b` of an activation to int8.
unsafe fn quant_block(a: &Act, b: usize) {
    let x = std::slice::from_raw_parts(a.x.add(256 * b), 256);
    let q = std::slice::from_raw_parts_mut(a.q.add(256 * b) as *mut i8, 256);
    *(a.qd as *mut f32).add(b) = quant256(x, q);
}

impl Lane {
    /// Start the threads and allocate every buffer.
    pub fn new(cfg: LaneConfig) -> Result<Lane, LaneError> {
        let bad = |s: String| Err(LaneError(s));
        if cfg.dim == 0 || cfg.ff == 0 || cfg.dim % 256 != 0 || cfg.ff % 256 != 0 {
            return bad(format!("dim {} and ff {} must be multiples of 256", cfg.dim, cfg.ff));
        }
        if cfg.max_experts == 0 || cfg.threads == 0 || cfg.threads > 1024 {
            return bad(format!("{} threads, {} experts a call", cfg.threads, cfg.max_experts));
        }
        if cfg.clamp.is_nan() || cfg.clamp < 0.0 {
            // `f32::clamp` panics on such a limit, in a unit: the process would end at the first call
            return bad(format!("SwiGLU clamp {}", cfg.clamp));
        }
        if cfg.isa > Isa::detect() {
            return bad(format!("this CPU has no {:?}", cfg.isa));
        }
        let pool = Pool::new(cfg.threads, &cfg.cores, Duration::from_micros(cfg.spin_us)).map_err(|e| LaneError(e.to_string()))?;
        let slots = cfg.max_experts * MAX_ROWS;
        Ok(Lane {
            pool,
            st: Box::new(State {
                job: UnsafeCell::new(Job {
                    tasks: Vec::with_capacity(cfg.max_experts),
                    n_gu: 0,
                    gu_per: cfg.ff.div_ceil(GU_ROWS),
                    rows: 0,
                    q8: false,
                    dim: cfg.dim,
                    ff: cfg.ff,
                    clamp: cfg.clamp,
                    out: std::ptr::null_mut(),
                }),
                gu_done: AtomicU32::new(0),
                blk_left: (0..cfg.max_experts * cfg.ff / 256).map(|_| AtomicU32::new(0)).collect(),
            }),
            x: Buf::new(MAX_ROWS * cfg.dim),
            xq: Buf::new(MAX_ROWS * q_len(cfg.dim)),
            h: Buf::new(slots * cfg.ff),
            hq: Buf::new(slots * q_len(cfg.ff)),
            out: Buf::new(MAX_ROWS * cfg.dim),
            exact: FMTS.map(|f| row_fns(f, Arith::Exact, cfg.isa)),
            q8: FMTS.map(|f| row_fns(f, Arith::Q8, cfg.isa)),
            cfg,
        })
    }

    /// The configuration in use.
    pub fn config(&self) -> &LaneConfig {
        &self.cfg
    }

    /// Start one call and return at once; the threads work while the caller does something else.
    /// `x` holds the rows one after the other (`dim` values each, copied here). Rows nobody picked give zeros.
    ///
    /// # Safety
    /// The expert bytes in `picks` must stay valid and unchanged until the ticket is waited for or dropped, and the
    /// ticket must not be leaked (`mem::forget`). [`run`](Self::run) and [`run_with`](Self::run_with) are the safe forms.
    pub unsafe fn start(&mut self, x: &[f32], picks: &[Pick], arith: Arith) -> Result<Ticket<'_>, LaneError> {
        let (dim, ff) = (self.cfg.dim, self.cfg.ff);
        let rows = x.len() / dim;
        if x.len() % dim != 0 || rows == 0 || rows > MAX_ROWS {
            return Err(LaneError(format!("{} input values are not 1 to {MAX_ROWS} rows of {dim}", x.len())));
        }
        if picks.len() > self.cfg.max_experts {
            return Err(LaneError(format!("{} experts in one call, the limit is {}", picks.len(), self.cfg.max_experts)));
        }
        self.pool.finish(); // a leaked ticket's job must not see the buffers change
        let job = &mut *self.st.job.get();
        job.tasks.clear();
        let fns = if arith == Arith::Q8 { &self.q8 } else { &self.exact };
        let find = |f: QuantFormat| {
            FMTS.iter().position(|&g| g == f).and_then(|i| fns[i]).ok_or_else(|| LaneError(format!("no lane kernel for {f}")))
        };
        let xs: [Act; MAX_ROWS] = std::array::from_fn(|t| act(self.x.p.add(t * dim), self.xq.p.add(t * q_len(dim)), dim));
        for (e, p) in picks.iter().enumerate() {
            let ex = &p.expert;
            let rb = |f: QuantFormat, k: usize| f.row_bytes(k).map_err(|e| LaneError(e.to_string()));
            let gu_rb = rb(ex.gate_up, dim)?;
            // the units a part has follow from its gate; there are `ff` in all
            let units = |x: &Expert| x.gate.len() / gu_rb;
            let part = |x: &Expert, from: usize| {
                let (n, (g, u, d)) = (units(x), (x.gate.len(), x.up.len(), x.down.len()));
                let bad = || LaneError(format!("expert {e}: {g} / {u} / {d} bytes do not fit {} / {}", ex.gate_up, ex.down_fmt));
                if n == 0 || n % 256 != 0 || (x.gate_up, x.down_fmt) != (ex.gate_up, ex.down_fmt) {
                    return Err(bad());
                }
                let d_rb = rb(x.down_fmt, n)?;
                if g != gu_rb * n || u != g || d != d_rb * dim {
                    return Err(bad());
                }
                Ok(Part { from, to: from + n, gate: x.gate.as_ptr(), up: x.up.as_ptr(), down: x.down.as_ptr(), d_rb })
            };
            let first = part(ex, 0)?;
            let mut part = [first, p.rest.as_ref().map_or(Ok(Part { from: first.to, ..first }), |r| part(r, first.to))?];
            if part[1].to != ff || (p.cut > 0 && (p.rest.is_some() || p.cut % 256 != 0 || p.cut >= ff)) {
                return Err(LaneError(format!("expert {e}: {} hidden units, not {ff}, or cut at {}", part[1].to, p.cut)));
            }
            if p.cut > 0 {
                part[0].to = p.cut;
                let down = first.down.add(p.cut / 256 * ex.down_fmt.block_bytes());
                part[1] = Part { from: p.cut, gate: first.gate.add(p.cut * gu_rb), up: first.up.add(p.cut * gu_rb), down, ..first };
            }
            let slot = |t: usize| {
                let s = e * MAX_ROWS + t;
                act(self.h.p.add(s * ff), self.hq.p.add(s * q_len(ff)), ff)
            };
            let mut task = Task {
                part,
                gu_rb,
                gu: find(ex.gate_up)?,
                d: find(ex.down_fmt)?,
                m: 0,
                x: xs,
                h: std::array::from_fn(slot),
                row: [0; MAX_ROWS],
                w: [0.0; MAX_ROWS],
            };
            for t in 0..rows {
                if p.w[t] != 0.0 {
                    (task.x[task.m], task.row[task.m], task.w[task.m]) = (xs[t], t, p.w[t]);
                    task.m += 1;
                }
            }
            if task.m > 0 {
                job.tasks.push(task);
            }
        }
        std::ptr::copy_nonoverlapping(x.as_ptr(), self.x.p, x.len());
        job.q8 = arith == Arith::Q8;
        if job.q8 {
            for a in &xs[..rows] {
                (0..dim / 256).for_each(|b| quant_block(a, b));
            }
            for l in &self.st.blk_left[..job.tasks.len() * ff / 256] {
                l.store((256 / GU_ROWS) as u32, Relaxed);
            }
        }
        job.rows = rows;
        job.out = self.out.p;
        job.n_gu = job.tasks.len() * job.gu_per;
        self.st.gu_done.store(0, Relaxed);
        let n = job.n_gu + dim.div_ceil(DOWN_ROWS);
        self.pool.start(n, unit, &*self.st as *const State as *const ());
        Ok(Ticket { lane: self, rows })
    }

    /// Compute one call: `out` gets one weighted partial sum (`dim` values) per input row.
    pub fn run(&mut self, x: &[f32], picks: &[Pick], arith: Arith, out: &mut [f32]) -> Result<(), LaneError> {
        self.run_with(x, picks, arith, out, || ())
    }

    /// [`run`](Self::run), with `meanwhile` on the calling thread while the others compute.
    pub fn run_with<R>(&mut self, x: &[f32], picks: &[Pick], arith: Arith, out: &mut [f32], meanwhile: impl FnOnce() -> R) -> Result<R, LaneError> {
        if out.len() != x.len() {
            return Err(LaneError(format!("{} output values for {} input values", out.len(), x.len())));
        }
        // SAFETY: the ticket lives in this function only (dropped on a panic too), inside the borrow of `picks`.
        let mut t = unsafe { self.start(x, picks, arith)? };
        let r = meanwhile();
        out.copy_from_slice(t.wait());
        Ok(r)
    }

    /// Run `f(0..n)` on the lane's threads and the caller (used by the benchmark's plain read). A panic in `f` aborts.
    pub fn par_for<F: Fn(usize) + Sync>(&mut self, n: usize, f: F) {
        unsafe fn go<F: Fn(usize)>(c: *const (), i: usize) {
            (*(c as *const F))(i)
        }
        // SAFETY: `f` outlives the job, which ends in `finish`; a panic in `f` aborts the process.
        unsafe { self.pool.start(n, go::<F>, &f as *const F as *const ()) };
        self.pool.finish();
    }
}

/// A call in progress. Dropping it gives up the pieces nobody has started and waits for the rest.
pub struct Ticket<'a> {
    lane: &'a mut Lane,
    rows: usize,
}

impl Ticket<'_> {
    /// Is the result there?
    pub fn is_done(&self) -> bool {
        self.lane.pool.is_done()
    }

    /// Compute along until the call is over; one weighted partial sum (`dim` values) per input row.
    pub fn wait(&mut self) -> &[f32] {
        self.lane.pool.finish();
        // SAFETY: the job is over, and the buffer holds MAX_ROWS rows.
        unsafe { std::slice::from_raw_parts(self.lane.out.p, self.rows * self.lane.cfg.dim) }
    }
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.lane.pool.cancel();
    }
}

/// `n` rows of a matrix (at most `N`) times `m` activations: `out[t][r]`.
#[inline]
unsafe fn rows<const N: usize>(f: &RowFns, w: *const u8, rb: usize, nb: usize, n: usize, x: &[Act], out: &mut [[f32; N]; MAX_ROWS]) {
    let mut res = [0.0f32; 4];
    let mut r0 = 0;
    while r0 < n {
        let r1 = (r0 + if x.len() > 4 { SUB } else { n }).min(n);
        for (g, x) in x.chunks(4).enumerate() {
            let f = f[x.len() - 1];
            for r in r0..r1 {
                f(w.add(r * rb), nb, x.as_ptr(), res.as_mut_ptr());
                for t in 0..x.len() {
                    out[4 * g + t][r] = res[t];
                }
            }
        }
        r0 = r1;
    }
}

/// Piece `i` of a job: first the gate / up rows of every expert, then ranges of output rows over all experts.
unsafe fn unit(ctx: *const (), i: usize) {
    let st = &*(ctx as *const State);
    let job = &*st.job.get();
    if i < job.n_gu {
        let (e, c) = (i / job.gu_per, i % job.gu_per);
        let k = &job.tasks[e];
        let (r0, r1) = (c * GU_ROWS, ((c + 1) * GU_ROWS).min(job.ff));
        let mut g = [[0.0f32; GU_ROWS]; MAX_ROWS];
        let mut u = [[0.0f32; GU_ROWS]; MAX_ROWS];
        let x = &k.x[..k.m];
        let p = &k.part[(r0 >= k.part[0].to) as usize]; // a piece lies in one part: both are cut at multiples of 256
        rows(&k.gu, p.gate.add((r0 - p.from) * k.gu_rb), k.gu_rb, job.dim / 256, r1 - r0, x, &mut g);
        rows(&k.gu, p.up.add((r0 - p.from) * k.gu_rb), k.gu_rb, job.dim / 256, r1 - r0, x, &mut u);
        for t in 0..k.m {
            let h = k.h[t].x as *mut f32;
            for r in 0..r1 - r0 {
                *h.add(r0 + r) = swiglu(g[t][r], u[t][r], job.clamp);
            }
        }
        if job.q8 {
            let b = r0 / 256;
            // AcqRel: the thread that brings the count to 0 reads the values the others wrote
            if st.blk_left[e * job.ff / 256 + b].fetch_sub(1, AcqRel) == 1 {
                k.h[..k.m].iter().for_each(|a| quant_block(a, b));
            }
        }
        st.gu_done.fetch_add(1, Release);
        return;
    }
    // units are taken in order, so every gate / up piece is already with a running thread
    let mut spins = 0u32;
    while (st.gu_done.load(Acquire) as usize) < job.n_gu {
        spins += 1;
        if spins < 20_000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    let r0 = (i - job.n_gu) * DOWN_ROWS;
    let n = DOWN_ROWS.min(job.dim - r0);
    let mut y = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
    let mut d = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
    for k in &job.tasks {
        let [p, q] = &k.part;
        rows(&k.d, p.down.add(r0 * p.d_rb), p.d_rb, (p.to - p.from) / 256, n, &k.h[..k.m], &mut d);
        if q.to > q.from {
            let mut h = k.h;
            h[..k.m].iter_mut().for_each(|a| *a = Act { x: a.x.add(q.from), q: a.q.add(q.from), qd: a.qd.add(q.from / 256) });
            let mut more = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
            rows(&k.d, q.down.add(r0 * q.d_rb), q.d_rb, (q.to - q.from) / 256, n, &h[..k.m], &mut more);
            for (d, m) in d[..k.m].iter_mut().flatten().zip(more[..k.m].iter().flatten()) {
                *d += m;
            }
        }
        for t in 0..k.m {
            for (y, d) in y[k.row[t]].iter_mut().zip(&d[t]) {
                *y += k.w[t] * d;
            }
        }
    }
    for (t, y) in y[..job.rows].iter().enumerate() {
        std::ptr::copy_nonoverlapping(y.as_ptr(), job.out.add(t * job.dim + r0), n);
    }
}

/// ds-ref's `ops::swiglu`: `silu(min(g, lim)) * clamp(u, -lim, lim)`.
#[inline]
fn swiglu(g: f32, u: f32, lim: f32) -> f32 {
    let g = g.min(lim);
    g / (1.0 + (-g).exp()) * u.clamp(-lim, lim)
}
