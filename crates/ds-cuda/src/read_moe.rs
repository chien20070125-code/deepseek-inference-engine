//! Bulk reader, expert half (kernels/read_moe.cu): the routed experts of one layer over a slice of S rows,
//! `Y[row] += sum_k w[row][k] * expert[picks[row][k]](X[row])`. The shared expert is not included.

use crate::{check, CudaError, HostBuf};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Width of a row of X and Y.
pub const D: usize = 5120;
/// Experts picked per row.
pub const PICKS: usize = 6;

/// The three matrices of one expert (GGUF bytes: gate, up units x 5120; down 5120 x units), in host or device memory.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpertPtrs {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
}

impl ExpertPtrs {
    pub const NONE: ExpertPtrs = ExpertPtrs { gate: std::ptr::null(), up: std::ptr::null(), down: std::ptr::null() };
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MoeCfg {
    /// ggml type ids (IQ1_M 29, IQ2_XXS 16, IQ2_XS 17) of the layer's three expert tensors.
    pub fmt_gate: i32,
    pub fmt_up: i32,
    pub fmt_down: i32,
    pub n_experts: i32,
    /// Most rows one call takes.
    pub s_max: i32,
    /// Experts in the landing area: those of this call that are not in VRAM pass through it, and those that are copied for the next call wait in it ([`Next`]).
    pub slots: i32,
    /// Experts with at most this many rows use the decode-in-the-product GEMV (f32), the others decode + cuBLAS.
    pub gemv_max_rows: i32,
    /// 0: weights, rows and the hidden layer in fp16 (tensor cores). 1: everything f32 (the check path).
    pub full_f32: i32,
    pub swiglu_limit: f32,
    /// Most rows of one product: an expert with more rows is computed in parts of this size (at least 16).
    pub part_max: i32,
    /// Most hidden units of an expert: 2304, or fewer when each of two cards computes a part of them.
    pub units: i32,
    /// 1: experts of more than `gemv_max_rows` rows get their rows in 8 bits, and are multiplied from their quantised bytes, many of them in a launch (kernels/read_q8.cu).
    pub q8: i32,
    /// Room per expert in the landing area, a multiple of 256: experts of other formats fit up to this size ([`ReadMoe::format`]).
    pub slot_bytes: u64,
}

/// Bytes of an expert whose matrices have these ggml types.
pub fn expert_bytes(fmt_gate: u32, fmt_up: u32, fmt_down: u32) -> usize {
    let row = |fmt: u32, k: usize| match fmt {
        29 => k / 256 * 56,
        16 => k / 256 * 66,
        17 => k / 256 * 74,
        _ => 0, // refused by the object
    };
    2304 * (row(fmt_gate, D) + row(fmt_up, D)) + D * row(fmt_down, 2304)
}

/// Up to this many rows an expert is computed by GEMVs of up to 16 rows, many experts in a launch; with more it is decoded and goes to cuBLAS,
/// 6 to 8 launches for one expert. A single GEMV of 16 rows costs as much as cuBLAS with 24, but every launch also waits: 9 us on the
/// worker's cards, 22 us while experts are copied (5 and 11 us on the RTX 5090). Follow-up reads of 1,000 rows with 16 / 48 / 128: worker 0.90 / 0.89 / 0.86 s.
pub const GEMV_MAX_ROWS: i32 = 32;

impl MoeCfg {
    pub fn new(fmt_gate: u32, fmt_up: u32, fmt_down: u32, s_max: usize) -> MoeCfg {
        MoeCfg {
            fmt_gate: fmt_gate as i32,
            fmt_up: fmt_up as i32,
            fmt_down: fmt_down as i32,
            n_experts: 384,
            s_max: s_max as i32,
            slots: 80,
            gemv_max_rows: GEMV_MAX_ROWS,
            full_f32: 0,
            swiglu_limit: 10.0,
            part_max: s_max.clamp(16, 2048) as i32,
            units: 2304,
            q8: 0,
            slot_bytes: expert_bytes(fmt_gate, fmt_up, fmt_down) as u64,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeStats {
    /// Bytes copied from host memory.
    pub copied_bytes: u64,
    /// Experts with at least one row / of those, copied from host memory / computed by GEMV / by cuBLAS.
    pub experts: i32,
    pub streamed: i32,
    pub gemv_experts: i32,
    pub gemm_experts: i32,
    /// Of the streamed experts, those that the call before had copied; and what it copied in vain.
    pub ahead: i32,
    pub wasted: i32,
    /// Experts that a [`Help`] took.
    pub helped: i32,
    /// Picks that [`Few`] has given to another expert, and those it has left out.
    pub replaced: i32,
    pub left_out: i32,
}

/// A shortcut that changes the answers: up to `share` of the picks, of experts that are not in VRAM and that few rows want, give way to an expert that is at hand and
/// has at least `rho` times the score, or are left out if they have less than `skip` of their row's weight (DsrmFew in kernels/read_moe.cu).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Few {
    /// Device memory: [`crate::read::Val::Behind`] and [`crate::read::Val::Scores`] of the rows.
    pub behind: *const u16,
    pub scores: *const f32,
    pub rho: f32,
    pub skip: f32,
    pub share: f32,
}

/// One row for an expert that a [`Help`] computes: `y[row] += w * expert(x[row])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub expert: usize,
    pub row: usize,
    pub w: f32,
}

/// Computes some of the experts of a call that would have to be copied for a few rows only.
pub trait Help {
    /// Set `take[e]` for those it takes, of the experts with `copy[e] == 1` (2: the call before has asked for it, so that it may be in VRAM by now; 0: it is there, or
    /// no row wants it). `rows[e]` rows want expert `e`; all of them together may want as many rows as the [`HelpRoom`] has.
    fn choose(&mut self, rows: &[i32], copy: &[u8], take: &mut [u8]) -> Result<(), String>;

    /// Begin with them. `x`: the `n` rows of X that they want, D values each; `y`: as many for the sums, which are not zero yet. The
    /// entries of an expert follow each other. The memory stays until [`Help::wait`] has returned.
    fn start(&mut self, x: *const f32, y: *mut f32, n: usize, entries: &[Entry]) -> Result<(), String>;

    /// Wait for the sums: once after every start, also when the call has failed.
    fn wait(&mut self) -> Result<(), String>;
}

/// Page-locked memory for the rows that a [`Help`] gets and gives.
pub struct HelpRoom {
    x: HostBuf,
    y: HostBuf,
    rows: HostBuf,
    ones: HostBuf,
    n: usize,
}

impl HelpRoom {
    pub fn new(rows: usize) -> Result<HelpRoom, CudaError> {
        let mut ones = HostBuf::new(rows * 4)?;
        ones.as_mut_slice().chunks_exact_mut(4).for_each(|b| b.copy_from_slice(&1f32.to_le_bytes()));
        Ok(HelpRoom { x: HostBuf::new(rows * D * 4)?, y: HostBuf::new(rows * D * 4)?, rows: HostBuf::new(rows * 4)?, ones, n: rows })
    }

    pub fn rows(&self) -> usize {
        self.n
    }
}

/// A [`Help`] in a call. Without room it only names the experts: the call of another card has them computed.
pub struct Helped<'a> {
    pub help: &'a mut dyn Help,
    pub room: Option<&'a HelpRoom>,
}

struct HelpCtx<'a> {
    with: Helped<'a>,
    started: bool,
    error: Option<String>,
    experts: usize,
}

#[repr(C)]
struct RawHelp {
    ctx: *mut c_void,
    room: i32,
    x: *mut u8,
    y: *mut u8,
    rows: *mut u8,
    ones: *mut u8,
    choose: unsafe extern "C" fn(*mut c_void, *const i32, *const u8, *mut u8) -> i32,
    start: Option<unsafe extern "C" fn(*mut c_void, i32, *const i32, *const i32, *const f32, i32) -> i32>,
    wait: unsafe extern "C" fn(*mut c_void) -> i32,
}

impl HelpCtx<'_> {
    /// Run a step of the helper; its error, or panic, is kept for the caller of [`ReadMoe::run_on`].
    fn step(&mut self, f: impl FnOnce(&mut Self) -> Result<(), String>) -> i32 {
        let r = catch_unwind(AssertUnwindSafe(|| f(self))).unwrap_or_else(|_| Err("the helper of a read panicked".into()));
        r.map_or_else(
            |e| {
                self.error.get_or_insert(e);
                1
            },
            |_| 0,
        )
    }

    unsafe extern "C" fn choose(ctx: *mut c_void, rows: *const i32, copy: *const u8, take: *mut u8) -> i32 {
        let c = &mut *(ctx as *mut HelpCtx);
        let n = c.experts;
        c.step(|c| c.with.help.choose(std::slice::from_raw_parts(rows, n), std::slice::from_raw_parts(copy, n), std::slice::from_raw_parts_mut(take, n)))
    }

    unsafe extern "C" fn start(ctx: *mut c_void, n: i32, expert: *const i32, row: *const i32, w: *const f32, entries: i32) -> i32 {
        let c = &mut *(ctx as *mut HelpCtx);
        let entry = |i: usize| Entry { expert: *expert.add(i) as usize, row: *row.add(i) as usize, w: *w.add(i) };
        let list: Vec<Entry> = (0..entries as usize).map(entry).collect();
        c.step(|c| {
            let room = c.with.room.ok_or("a helper without room")?;
            c.started = true;
            c.with.help.start(room.x.ptr().cast(), room.y.ptr().cast(), n as usize, &list)
        })
    }

    unsafe extern "C" fn wait(ctx: *mut c_void) -> i32 {
        let c = &mut *(ctx as *mut HelpCtx);
        c.started = false;
        c.step(|c| c.with.help.wait())
    }
}

/// What the next call will be about: its experts, and how often it will probably pick each ([`crate::read::ReadWs::guess`]).
#[derive(Clone, Copy)]
pub struct Next<'a> {
    pub host: &'a [ExpertPtrs],
    pub resident: &'a [ExpertPtrs],
    /// Device memory, one value per expert.
    pub count: *const u32,
    /// ggml type ids of gate, up, down, and the hidden units of the experts.
    pub format: [u32; 3],
    pub units: usize,
    /// Copy at most so many experts for it.
    pub most: usize,
}

#[repr(C)]
struct RawNext {
    host: *const ExpertPtrs,
    resident: *const ExpertPtrs,
    count: *const u32,
    fmt: [i32; 3],
    units: i32,
    most: i32,
}

/// Device pointers of one call.
#[derive(Clone, Copy, Debug)]
pub struct MoeIo {
    /// S x 5120 f32 (16-byte aligned).
    pub x: *const f32,
    /// S x 6 u16, the six of a row distinct.
    pub picks: *const u16,
    /// S x 6 f32.
    pub weights: *const f32,
    /// S x 5120 f32, added to.
    pub y: *mut f32,
    pub s: usize,
    /// cudaStream_t the call is queued on (null = default stream).
    pub stream: *mut c_void,
}

extern "C" {
    fn dsrm_create(cfg: *const MoeCfg, mem: *mut c_void, mem_bytes: u64, out: *mut *mut c_void) -> i32;
    fn dsrm_need(cfg: *const MoeCfg) -> u64;
    fn dsrm_format(h: *mut c_void, gate: i32, up: i32, down: i32, units: i32) -> i32;
    fn dsrm_destroy(p: *mut c_void) -> i32;
    fn dsrm_pause(h: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn dsrm_run(h: *mut c_void, x: *const f32, picks: *const u16, w: *const f32, y: *mut f32, s: i32, host: *const ExpertPtrs, resident: *const ExpertPtrs, order: *const u16, copy_only: i32, next: *const RawNext, few: *const Few, help: *const RawHelp, stream: *mut c_void, st: *mut MoeStats, rows: *mut i32) -> i32;
}

/// Landing area, scratch buffers and the copy stream. Not tied to a layer or to a slice.
pub struct ReadMoe {
    h: *mut c_void,
    cfg: MoeCfg,
    /// Processing order (a permutation of the experts); `None` = ascending. The result does not depend on it.
    pub order: Option<Vec<u16>>,
    /// Only copy the experts that are not in VRAM (for timing the pure copy); Y is not touched.
    pub copy_only: bool,
    /// How many rows of the last call picked each expert.
    pub rows: Vec<i32>,
}

impl ReadMoe {
    pub fn new(cfg: &MoeCfg) -> Result<ReadMoe, CudaError> {
        // SAFETY: null = the object allocates its own memory.
        unsafe { ReadMoe::at(std::ptr::null_mut(), 0, cfg) }
    }

    /// Bytes of device memory [`ReadMoe::at`] needs (cuBLAS's own workspace not included).
    pub fn need(cfg: &MoeCfg) -> usize {
        unsafe { dsrm_need(cfg) as usize }
    }

    /// An object whose buffers live in given device memory.
    ///
    /// # Safety
    /// `mem` .. `mem + bytes` is device memory nothing else uses while the object lives.
    pub unsafe fn at(mem: *mut c_void, bytes: usize, cfg: &MoeCfg) -> Result<ReadMoe, CudaError> {
        let mut h = std::ptr::null_mut();
        check(dsrm_create(cfg, mem, bytes as u64, &mut h))?;
        Ok(ReadMoe { h, cfg: *cfg, order: None, copy_only: false, rows: vec![0; cfg.n_experts as usize] })
    }

    /// The formats (ggml type ids of gate, up, down) of the experts of the next calls, and how many hidden units they have.
    pub fn format(&mut self, [gate, up, down]: [u32; 3], units: usize) -> Result<(), CudaError> {
        check(unsafe { dsrm_format(self.h, gate as i32, up as i32, down as i32, units as i32) })
    }

    /// Between two calls: wait until no expert is being copied from host memory, whose places may then be given to others. The next call
    /// goes on with what has come.
    pub fn pause(&mut self) -> Result<(), CudaError> {
        check(unsafe { dsrm_pause(self.h) })
    }

    /// Queues the experts of one layer and slice on `io.stream`. Waits for that stream first (the picks are read on the
    /// host) and returns with the work queued: `y` is complete when the stream is.
    ///
    /// `host[e]`: where expert e is in host memory (page-locked for full copy speed; one copy when gate | up | down are
    /// contiguous). `resident[e]`: its device pointers (8-byte aligned), or [`ExpertPtrs::NONE`].
    ///
    /// # Safety
    /// The pointers of `io` must be device memory of the sizes above; every expert pointer used must hold a whole matrix
    /// of the configured format, and stay valid until the stream has passed this call.
    pub unsafe fn run(&mut self, io: &MoeIo, host: &[ExpertPtrs], resident: &[ExpertPtrs]) -> Result<MoeStats, CudaError> {
        self.run_on(io, host, resident, None, None, None)
    }

    /// [`ReadMoe::run`], and experts that the call after this one will probably need are copied behind those of this call. That call must
    /// be about the layer that `next` describes, with the same `resident` (an expert that has come is taken from where it landed). `few`: do without
    /// some of them. `help`: computes some experts that would have to be copied.
    ///
    /// # Safety
    /// As for `run`; the host memory of `next` stays valid until the next call has passed, the room of `help` until this one has.
    pub unsafe fn run_on(&mut self, io: &MoeIo, host: &[ExpertPtrs], resident: &[ExpertPtrs], next: Option<&Next>, few: Option<&Few>, help: Option<Helped>) -> Result<MoeStats, CudaError> {
        let n = self.cfg.n_experts as usize;
        assert!(host.len() == n && resident.len() == n && next.is_none_or(|x| x.host.len() == n && x.resident.len() == n), "one entry per expert");
        let raw = next.map(|x| RawNext { host: x.host.as_ptr(), resident: x.resident.as_ptr(), count: x.count, fmt: x.format.map(|f| f as i32), units: x.units as i32, most: x.most.min(1 << 20) as i32 });
        let raw = raw.as_ref().map_or(std::ptr::null(), |r| r as *const RawNext);
        assert!(self.order.as_ref().is_none_or(|o| o.len() == n), "order: one entry per expert");
        let mut st = MoeStats::default();
        let order = self.order.as_ref().map_or(std::ptr::null(), |o| o.as_ptr());
        let mut ctx = help.map(|with| HelpCtx { with, started: false, error: None, experts: n });
        let help = ctx.as_mut().map(|c| {
            let at = |b: fn(&HelpRoom) -> &HostBuf| c.with.room.map_or(std::ptr::null_mut(), |r| b(r).ptr());
            RawHelp {
                room: c.with.room.map_or(0, |r| r.n as i32),
                x: at(|r| &r.x),
                y: at(|r| &r.y),
                rows: at(|r| &r.rows),
                ones: at(|r| &r.ones),
                choose: HelpCtx::choose,
                start: c.with.room.map(|_| HelpCtx::start as _),
                wait: HelpCtx::wait,
                ctx: c as *mut HelpCtx as *mut c_void,
            }
        });
        let raw_help = help.as_ref().map_or(std::ptr::null(), |h| h as *const RawHelp);
        let code = dsrm_run(self.h, io.x, io.picks, io.weights, io.y, i32::try_from(io.s).unwrap_or(-1), host.as_ptr(), resident.as_ptr(), order, self.copy_only as i32, raw, few.map_or(std::ptr::null(), |f| f as *const Few), raw_help, io.stream, &mut st, self.rows.as_mut_ptr());
        if let Some(c) = &mut ctx {
            if c.started {
                HelpCtx::wait(c as *mut HelpCtx as *mut c_void); // the call has failed before
            }
            if let Some(text) = c.error.take() {
                return Err(CudaError { code: -1, text });
            }
        }
        check(code)?;
        Ok(st)
    }
}

impl Drop for ReadMoe {
    fn drop(&mut self) {
        unsafe { dsrm_destroy(self.h) };
    }
}
