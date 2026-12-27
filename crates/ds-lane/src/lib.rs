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
mod fine;
mod kern;
mod pool;
mod tab;

pub use ds_quant::QuantFormat;
pub use kern::{Arith, Isa};

#[cfg(test)]
mod tests;

use kern::{quant256, row_fns, Act, RowFns};
use pool::Pool;
use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0, _MM_HINT_T1};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};
use std::time::Duration;

/// Most rows in one call.
pub const MAX_ROWS: usize = 8;
/// Gate / up rows a piece (both matrices: 36 to 47 KB at 1120 to 1480 bytes a row). All threads wait for the last piece, so they are small.
const GU_ROWS: usize = 16;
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
    /// The kernels for the fast cores and for the others.
    gu: [RowFns; 2],
    d: [RowFns; 2],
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
    /// Gate / up pieces.
    n_gu: usize,
    rows: usize,
    arith: Arith,
    dim: usize,
    ff: usize,
    clamp: f32,
    out: *mut f32,
}

/// The newest experts that may be asked for soon ([`Lane::ahead`]).
const SOON: usize = 8;
/// Bytes that a thread fetches before it looks for a call again.
const STEP: usize = 2048;

/// Of each: where gate, up and down of its two parts begin, the bytes of a row of gate and of down (of the second part in the upper half), and the hidden units of the first
/// part. Atomics, because a thread may read a place while the caller fills it anew: what it then fetches is of no use, and that is all.
struct Soon {
    n: AtomicU32,
    at: [[AtomicUsize; 9]; SOON],
}

impl Soon {
    /// The next step of thread `me`: fetch some of the rows that it will compute into its cache. `notes`: experts done, segment, bytes of that.
    unsafe fn step(ctx: *const (), me: usize, notes: &mut [usize; 3]) -> bool {
        let st = &*(ctx as *const State);
        let n = st.soon.n.load(Acquire) as usize;
        if notes[0] == n {
            return false;
        }
        if n.wrapping_sub(notes[0]) > SOON {
            *notes = [n.wrapping_sub(1), 0, 0]; // it has slept or computed for long: only the newest is worth it
        }
        let [g0, u0, d0, g1, u1, d1, gu_rb, d_rb, cut] = std::array::from_fn(|i| st.soon.at[notes[0] % SOON][i].load(Relaxed));
        let own = |v: &[usize], k: usize| (v[me] * k, v[me + 1] * k);
        let ((a, b), (d_a, d_b)) = (own(&st.gu, GU_ROWS), own(&st.down, DOWN_ROWS));
        // rows a .. b of a matrix whose first `cut` rows begin at p and the others at q
        let rows = |p: usize, q: usize| [(p + a.min(cut) * gu_rb, (b.min(cut) - a.min(cut)) * gu_rb), (q + (a.max(cut) - cut) * gu_rb, (b.max(cut) - a.max(cut)) * gu_rb)];
        let down = |p: usize, rb: usize| (p + d_a * rb, (d_b - d_a) * rb);
        let ([ga, gb], [ua, ub]) = (rows(g0, g1), rows(u0, u1));
        let all = [ga, gb, ua, ub, down(d0, d_rb & 0xffff_ffff), down(d1, d_rb >> 32)];
        while notes[1] < all.len() && notes[2] >= all[notes[1]].1 {
            (notes[1], notes[2]) = (notes[1] + 1, 0);
        }
        let Some(&(p, len)) = all.get(notes[1]) else {
            *notes = [notes[0].wrapping_add(1), 0, 0];
            return true;
        };
        for o in (notes[2]..len.min(notes[2] + STEP)).step_by(64) {
            _mm_prefetch::<_MM_HINT_T1>(p.wrapping_add(o) as *const i8);
        }
        notes[2] += STEP;
        true
    }
}

/// Reused memory of the calls. The threads write disjoint parts through raw pointers.
struct State {
    job: UnsafeCell<Job>,
    /// The units of the threads in the current job: gate / up pieces of all its experts, and pieces of the output.
    ends: UnsafeCell<[Vec<usize>; 2]>,
    /// Pieces `gu[i] .. gu[i + 1]` of the gate and up matrix of every expert are thread `i`'s.
    gu: Vec<usize>,
    /// The same for the pieces of the output, which are rows of down.
    down: Vec<usize>,
    soon: Soon,
    gu_done: AtomicU32,
    /// Gate / up pieces still to come, per expert and 256 hidden values (a block is rounded when its last one is in).
    blk_left: Vec<AtomicU32>,
}

/// The lane: its threads and its buffers. No call allocates.
pub struct Lane {
    // before `st`, which its threads look at until they have ended
    pool: Pool,
    cfg: LaneConfig,
    st: Box<State>,
    /// FFN inputs, hidden values, and their rounded forms.
    x: Buf,
    xq: Buf,
    h: Buf,
    hq: Buf,
    out: Buf,
    exact: [Option<[RowFns; 2]>; 3],
    q8: [Option<[RowFns; 2]>; 3],
    fine: [Option<[RowFns; 2]>; 3],
}

// SAFETY: the raw pointers in `State` / `Buf` point into this struct's own heap memory or, during a call, into the
// expert bytes the caller lends for it.
unsafe impl Send for Lane {}

const FMTS: [QuantFormat; 3] = [QuantFormat::IQ1M, QuantFormat::IQ2XXS, QuantFormat::IQ2XS];

/// f32 values that hold a rounded form of `n` activations: `n` numbers of 8 or 16 bits and one scale per 256.
fn q_len(n: usize) -> usize {
    (n / 2 + n / 256).next_multiple_of(16)
}

/// # Safety
/// `x` / `q` are slots of `n` values in `Buf`s of the matching strides.
unsafe fn act(x: *const f32, q: *const f32, n: usize) -> Act {
    Act { x, q: q as *const i8, qd: q.add(n / 2) }
}

/// Round block `b` of the activation `x` into `a`.
unsafe fn quant_block(x: *const f32, a: &Act, b: usize, arith: Arith) {
    let x = x.add(256 * b);
    *(a.qd as *mut f32).add(b) = match arith {
        Arith::Fine => fine::round256(x, (a.q as *mut i16).add(256 * b)),
        _ => quant256(std::slice::from_raw_parts(x, 256), std::slice::from_raw_parts_mut(a.q.add(256 * b) as *mut i8, 256)),
    };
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
        let slots = cfg.max_experts * MAX_ROWS;
        // a fast core does half as much again as another one. The caller, and a thread without a core of its own, counts as fast
        let weight = |i: usize| if i > 0 && !cfg.cores.is_empty() && cpu::is_slow(cfg.cores[(i - 1) % cfg.cores.len()]) { 2 } else { 3 };
        let shares = |n: usize| {
            let sum = |k: usize| (0..k).map(weight).sum::<usize>();
            (0..=cfg.threads).map(|i| (2 * n * sum(i) / sum(cfg.threads)).div_ceil(2)).collect::<Vec<_>>()
        };
        let (gu, down) = (shares(cfg.ff.div_ceil(GU_ROWS)), shares(cfg.dim.div_ceil(DOWN_ROWS)));
        let st = Box::new(State {
            job: UnsafeCell::new(Job {
                tasks: Vec::with_capacity(cfg.max_experts),
                n_gu: 0,
                rows: 0,
                arith: Arith::Exact,
                dim: cfg.dim,
                ff: cfg.ff,
                clamp: cfg.clamp,
                out: std::ptr::null_mut(),
            }),
            ends: UnsafeCell::new([gu.clone(), down.clone()]),
            gu,
            down,
            soon: Soon { n: AtomicU32::new(0), at: std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(0))) },
            gu_done: AtomicU32::new(0),
            blk_left: (0..cfg.max_experts * cfg.ff / 256).map(|_| AtomicU32::new(0)).collect(),
        });
        // SAFETY: the box stays where it is, and the pool, a field before it, ends its threads first.
        let pool = unsafe { Pool::new(cfg.threads, &cfg.cores, Duration::from_micros(cfg.spin_us), (Soon::step, &*st as *const State as *const ())) }.map_err(|e| LaneError(e.to_string()))?;
        Ok(Lane {
            pool,
            st,
            x: Buf::new(MAX_ROWS * cfg.dim),
            xq: Buf::new(MAX_ROWS * q_len(cfg.dim)),
            h: Buf::new(slots * cfg.ff),
            hq: Buf::new(slots * q_len(cfg.ff)),
            out: Buf::new(MAX_ROWS * cfg.dim),
            exact: FMTS.map(|f| row_fns(f, Arith::Exact, cfg.isa).map(|k| [k; 2])),
            q8: FMTS.map(|f| row_fns(f, Arith::Q8, cfg.isa).map(|k| [k; 2])),
            // (a CPU that cannot run them, or is not to, takes the exact ones)
            fine: FMTS.map(|f| if cfg.isa == Isa::AvxVnni && cfg.dim.max(cfg.ff) <= 256 * fine::MOST { fine::row_fns(f) } else { None }),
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
        let out = self.out.p;
        self.start_to(x, picks, arith, out)
    }

    /// The same with the result in `out`, room for as many values as `x` has, which nobody else may touch meanwhile.
    unsafe fn start_to(&mut self, x: &[f32], picks: &[Pick], arith: Arith, out: *mut f32) -> Result<Ticket<'_>, LaneError> {
        let (dim, ff) = (self.cfg.dim, self.cfg.ff);
        let arith = if arith == Arith::Fine && self.fine.iter().any(|f| f.is_none()) { Arith::Exact } else { arith };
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
        let fns = match arith {
            Arith::Exact => &self.exact,
            Arith::Q8 => &self.q8,
            Arith::Fine => &self.fine,
        };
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
        job.arith = arith;
        if arith == Arith::Exact {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x.p, x.len());
        } else {
            for (t, a) in xs[..rows].iter().enumerate() {
                (0..dim / 256).for_each(|b| quant_block(x.as_ptr().add(t * dim), a, b, arith));
            }
            for l in &self.st.blk_left[..job.tasks.len() * ff / 256] {
                l.store((256 / GU_ROWS) as u32, Relaxed);
            }
        }
        job.rows = rows;
        job.out = out;
        let n = job.tasks.len();
        let ends = &mut *self.st.ends.get();
        ends[0].iter_mut().zip(&self.st.gu).for_each(|(e, g)| *e = g * n);
        job.n_gu = n * ff.div_ceil(GU_ROWS);
        self.st.gu_done.store(0, Relaxed);
        self.pool.start([&ends[0], &ends[1]], unit, &*self.st as *const State as *const ());
        Ok(Ticket { lane: self, rows, out })
    }

    /// This expert may be in one of the next calls: the threads fetch its bytes into their caches meanwhile, each those that it will compute, whenever they have nothing else to do.
    /// That is no access to them: they may change or go at any time. A call is not held up.
    pub fn ahead(&mut self, p: &Pick) {
        let (e, rb) = (&p.expert, |f: QuantFormat, k: usize| f.row_bytes(k).unwrap_or(0));
        let gu_rb = rb(e.gate_up, self.cfg.dim).max(1);
        let n = e.gate.len() / gu_rb;
        let r = p.rest.as_ref().unwrap_or(e);
        let down = rb(e.down_fmt, n) | if p.rest.is_some() { rb(e.down_fmt, self.cfg.ff.saturating_sub(n)) << 32 } else { 0 };
        let at = |b: &[u8]| b.as_ptr() as usize;
        let k = self.st.soon.n.load(Relaxed);
        let to = &self.st.soon.at[k as usize % SOON];
        to.iter().zip([at(e.gate), at(e.up), at(e.down), at(r.gate), at(r.up), at(r.down), gu_rb, down, n]).for_each(|(a, v)| a.store(v, Relaxed));
        self.st.soon.n.store(k.wrapping_add(1), Release);
        self.pool.stir();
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
        // SAFETY: the ticket lives in this function only (dropped on a panic too), inside the borrows of `picks` and `out`.
        let mut t = unsafe { self.start_to(x, picks, arith, out.as_mut_ptr())? };
        let r = meanwhile();
        t.wait();
        Ok(r)
    }

    /// Run `f(0..n)` on the lane's threads and the caller (used by the benchmark's plain read). A panic in `f` aborts.
    pub fn par_for<F: Fn(usize) + Sync>(&mut self, n: usize, f: F) {
        unsafe fn go<F: Fn(usize)>(c: *const (), _: usize, _: usize, i: usize) {
            (*(c as *const F))(i)
        }
        let ends: Vec<usize> = (0..=self.cfg.threads).map(|i| n * i / self.cfg.threads).collect();
        // SAFETY: `f` outlives the job, which ends in `finish`; a panic in `f` aborts the process.
        unsafe { self.pool.start([&ends, &[]], go::<F>, &f as *const F as *const ()) };
        self.pool.finish();
    }
}

/// A call in progress. Dropping it gives up the pieces nobody has started and waits for the rest.
pub struct Ticket<'a> {
    lane: &'a mut Lane,
    rows: usize,
    out: *const f32,
}

impl Ticket<'_> {
    /// Is the result there?
    pub fn is_done(&self) -> bool {
        self.lane.pool.is_done()
    }

    /// Compute along until the call is over; one weighted partial sum (`dim` values) per input row.
    pub fn wait(&mut self) -> &[f32] {
        self.lane.pool.finish();
        // SAFETY: the job is over, and there is room for its rows.
        unsafe { std::slice::from_raw_parts(self.out, self.rows * self.lane.cfg.dim) }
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

/// Piece `i` of a job. Part 0: gate / up rows of an expert, in the numbers of thread `owner` one expert after the other; part 1: output rows over all experts.
unsafe fn unit(ctx: *const (), part: usize, owner: usize, i: usize) {
    let st = &*(ctx as *const State);
    let job = &*st.job.get();
    let kind = cpu::slow_here() as usize;
    if part == 0 {
        let (first, n) = (st.gu[owner], st.gu[owner + 1] - st.gu[owner]);
        let (e, c) = ((i - first * job.tasks.len()) / n, first + (i - first * job.tasks.len()) % n);
        let k = &job.tasks[e];
        let (r0, r1) = (c * GU_ROWS, ((c + 1) * GU_ROWS).min(job.ff));
        let mut g = [[0.0f32; GU_ROWS]; MAX_ROWS];
        let mut u = [[0.0f32; GU_ROWS]; MAX_ROWS];
        let x = &k.x[..k.m];
        let p = &k.part[(r0 >= k.part[0].to) as usize]; // a piece lies in one part: both are cut at multiples of 256
        rows(&k.gu[kind], p.gate.add((r0 - p.from) * k.gu_rb), k.gu_rb, job.dim / 256, r1 - r0, x, &mut g);
        rows(&k.gu[kind], p.up.add((r0 - p.from) * k.gu_rb), k.gu_rb, job.dim / 256, r1 - r0, x, &mut u);
        for t in 0..k.m {
            let h = k.h[t].x as *mut f32;
            for r in 0..r1 - r0 {
                *h.add(r0 + r) = swiglu(g[t][r], u[t][r], job.clamp);
            }
        }
        if job.arith != Arith::Exact {
            let b = r0 / 256;
            // AcqRel: the thread that brings the count to 0 reads the values the others wrote
            if st.blk_left[e * job.ff / 256 + b].fetch_sub(1, AcqRel) == 1 {
                k.h[..k.m].iter().for_each(|a| quant_block(a.x, a, b, job.arith));
            }
        }
        st.gu_done.fetch_add(1, Release);
        return;
    }
    // every gate / up piece is already with a running thread. Until the last one is done, fetch the weights of this piece
    let mut spins = 0u32;
    let mut lines = job.tasks.iter().flat_map(|k| k.part.iter().filter(|p| p.to > p.from)).flat_map(|p| {
        let (from, n) = (i * DOWN_ROWS * p.d_rb, DOWN_ROWS.min(job.dim - i * DOWN_ROWS) * p.d_rb);
        (0..n).step_by(64).map(move |o| p.down.wrapping_add(from + o))
    });
    while (st.gu_done.load(Acquire) as usize) < job.n_gu {
        if let Some(p) = lines.next() {
            _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
            continue;
        }
        spins += 1;
        if spins < 20_000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
    let r0 = i * DOWN_ROWS;
    let n = DOWN_ROWS.min(job.dim - r0);
    let mut y = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
    let mut d = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
    for k in &job.tasks {
        let [p, q] = &k.part;
        rows(&k.d[kind], p.down.add(r0 * p.d_rb), p.d_rb, (p.to - p.from) / 256, n, &k.h[..k.m], &mut d);
        if q.to > q.from {
            let mut h = k.h;
            let size = if job.arith == Arith::Fine { 2 } else { 1 };
            h[..k.m].iter_mut().for_each(|a| *a = Act { x: a.x.add(q.from), q: a.q.add(q.from * size), qd: a.qd.add(q.from / 256) });
            let mut more = [[0.0f32; DOWN_ROWS]; MAX_ROWS];
            rows(&k.d[kind], q.down.add(r0 * q.d_rb), q.d_rb, (q.to - q.from) / 256, n, &h[..k.m], &mut more);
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
