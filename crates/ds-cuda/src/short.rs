//! The output head in 2 bits beside the exact one (kernels/short.h): every token gets an approximate logit, and those near the best one get the
//! exact one. A third of the time of all exact logits, and only the likely tokens come to the host.

use crate::{check, CudaError, DevBuf};
use std::ffi::c_void;
use std::sync::atomic::{fence, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};

const D: usize = 5120;
/// Rows of a call.
pub const ROWS: usize = 8;
/// Most likely tokens of a row that come to the host.
pub const LIST: usize = 2048;
/// A graph that has not finished after this long never will.
const STUCK: Duration = Duration::from_secs(5);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Raw {
    exact: *const c_void,
    code: *mut c_void,
    step: *mut c_void,
    vocab: i32,
}

#[repr(C)]
struct List {
    n: u32,
    top: f32,
    rest: f64,
    id: [u32; LIST],
    y: [f32; LIST],
}

#[repr(C)]
struct Host {
    seq: u32,
    done: u32,
    pad: [u32; 62],
    v: [f32; ROWS * D],
    list: [List; ROWS],
}

extern "C" {
    fn dsh_make(h: *const Raw, stream: *mut c_void) -> i32;
    fn dsh_create(h: *const Raw, norm: *const f32, eps: f32, near: f32, out: *mut *mut c_void) -> i32;
    fn dsh_destroy(s: *mut c_void) -> i32;
    fn dsh_host(s: *mut c_void, host: *mut *mut Host, y: *mut *mut f32, bytes: *mut u64) -> i32;
    fn dsh_launch(s: *mut c_void, t: i32) -> i32;
    fn dsh_sync(s: *mut c_void) -> i32;
    fn dsh_all(s: *mut c_void, t: i32) -> i32;
    fn dsc_d2h(dst: *mut c_void, src: *const c_void, n: u64) -> i32;
}

/// The output matrix, exact and in 2 bits.
pub struct ShortHead {
    exact: Arc<DevBuf>,
    code: DevBuf,
    step: DevBuf,
    vocab: usize,
}

impl ShortHead {
    /// `exact`: Q5_K, `vocab` x 5120, on the current device.
    pub fn new(exact: Arc<DevBuf>, vocab: usize) -> Result<ShortHead, String> {
        if exact.len() != vocab * (D / 256 * 176) {
            return Err(format!("a head in 2 bits needs a Q5_K matrix, not {} bytes for {vocab} rows", exact.len()));
        }
        let e = |e: CudaError| e.to_string();
        let code = DevBuf::new((vocab + 256) * (D / 4)).map_err(e)?;
        code.upload(vocab * (D / 4), &vec![0u8; 256 * (D / 4)]).map_err(e)?;
        let h = ShortHead { exact, code, step: DevBuf::new(vocab * 4).map_err(e)?, vocab };
        // SAFETY: the buffers have the sizes that short.h asks for.
        check(unsafe { dsh_make(&h.raw(), std::ptr::null_mut()) }).map_err(e)?;
        crate::k1::sync().map_err(e)?;
        Ok(h)
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub(crate) fn raw(&self) -> Raw {
        Raw { exact: self.exact.ptr(), code: self.code.ptr(), step: self.step.ptr(), vocab: self.vocab as i32 }
    }
}

/// The likely tokens after a row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Top {
    /// (token, logit), the best first, a lower token first on a tie.
    pub best: Vec<(u32, f32)>,
    /// The logits of all other tokens are below this.
    pub limit: f32,
    /// About the sum of exp(logit - best logit) over them.
    pub rest: f64,
}

/// The head behind the trunk: its final norm and this matrix.
pub struct TopHead {
    s: *mut c_void,
    host: *mut Host,
    y: *mut f32,
    matrix: Arc<ShortHead>,
    near: f32,
    seq: u32,
    /// Rows of the call under way, when it began, and how often its end was asked for.
    under_way: Option<(usize, Instant, u32)>,
}

// SAFETY: the raw pointers belong to this value; CUDA calls may come from any thread that uses the same device.
unsafe impl Send for TopHead {}

impl Drop for TopHead {
    fn drop(&mut self) {
        // SAFETY: created in new(), destroyed once, before the matrix it reads.
        unsafe { dsh_destroy(self.s) };
    }
}

impl TopHead {
    /// `near`: tokens whose logit is at most this much below the best one of their row are likely ones.
    pub fn new(matrix: Arc<ShortHead>, norm: &[f32], eps: f32, near: f32) -> Result<TopHead, String> {
        if norm.len() != D {
            return Err(format!("the final norm has {} values", norm.len()));
        }
        let (mut s, mut host, mut y, mut bytes) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0);
        // SAFETY: `norm` is read during the call only; the matrix lives as long as this value.
        unsafe { check(dsh_create(&matrix.raw(), norm.as_ptr(), eps, near, &mut s)).and_then(|_| check(dsh_host(s, &mut host, &mut y, &mut bytes))) }.map_err(|e| e.to_string())?;
        let h = TopHead { s, host, y, matrix, near, seq: 0, under_way: None };
        if bytes as usize != std::mem::size_of::<Host>() {
            return Err(format!("short.h and short.rs disagree about DshHost: {bytes} and {} bytes", std::mem::size_of::<Host>()));
        }
        Ok(h)
    }

    pub fn vocab(&self) -> usize {
        self.matrix.vocab
    }

    /// The likely tokens after each of the rows `v` (t x 5120, t <= 8) that leave the trunk; None for a row with more than [`LIST`] of them.
    pub fn top(&mut self, v: &[f32]) -> Result<Vec<Option<Top>>, String> {
        self.start(v)?;
        loop {
            if let Some(l) = self.poll()? {
                return Ok(l);
            }
            std::hint::spin_loop();
        }
    }

    /// Begin what [`TopHead::top`] does. [`TopHead::poll`] has the answer.
    pub fn start(&mut self, v: &[f32]) -> Result<(), String> {
        let t = v.len() / D;
        if t == 0 || t > ROWS || v.len() % D != 0 {
            return Err(format!("head: {} values", v.len()));
        }
        // an answer that nobody took
        while self.under_way.is_some() {
            self.poll()?;
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        // SAFETY: no graph runs, so only this thread uses the block; t <= ROWS rows.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), (&raw mut (*self.host).v).cast(), v.len());
            (&raw mut (*self.host).seq).write_volatile(self.seq);
        }
        fence(SeqCst);
        // SAFETY: the input is complete.
        check(unsafe { dsh_launch(self.s, t as i32) }).map_err(|e| e.to_string())?;
        self.under_way = Some((t, Instant::now(), 0));
        Ok(())
    }

    /// The answer to the last [`TopHead::start`], once, when it is there.
    pub fn poll(&mut self) -> Result<Option<Vec<Option<Top>>>, String> {
        let Some((t, t0, n)) = self.under_way.as_mut() else { return Err("the output head has nothing to do".into()) };
        let t = *t;
        // SAFETY: a field of the page-locked block, which lives as long as self.
        let done = |host: *mut Host, seq| unsafe { (&raw const (*host).done).read_volatile() } == seq;
        if !done(self.host, self.seq) {
            *n = n.wrapping_add(1);
            if *n % 65536 != 0 || t0.elapsed() < STUCK {
                return Ok(None);
            }
            self.under_way = None;
            // SAFETY: plain call; it tells why.
            check(unsafe { dsh_sync(self.s) }).map_err(|e| e.to_string())?;
            if !done(self.host, self.seq) {
                return Err("the output head ended without an answer".into());
            }
        }
        self.under_way = None;
        fence(SeqCst);
        // SAFETY: the graph wrote `done` last.
        let lists = unsafe { &(&(*self.host).list)[..t] };
        let of = |l: &List| {
            let n = l.n as usize;
            if n > LIST {
                return None;
            }
            let mut best: Vec<(u32, f32)> = l.id[..n].iter().copied().zip(l.y[..n].iter().copied()).collect();
            best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let off = best.first().map_or(0.0, |b| (l.top - b.1) as f64);
            // an approximate logit is off by 1 to 1.5 on average, so a token may lie a little above the line that it is measured by
            Some(Top { best, limit: l.top - self.near + 4.0, rest: l.rest * off.exp() })
        };
        Ok(Some(lists.iter().map(of).collect()))
    }

    /// The exact logits of all tokens for row `t` of the last call. It takes a millisecond and a half.
    pub fn all(&self, t: usize) -> Result<Vec<f32>, String> {
        assert!(t < ROWS);
        let mut out = vec![0f32; self.vocab()];
        // SAFETY: the rows of the last call stay on the device until the next one, which needs `&mut self`; there is room for ROWS rows.
        unsafe { check(dsh_all(self.s, t as i32)).and_then(|_| check(dsc_d2h(out.as_mut_ptr().cast(), self.y.add(t * out.len()).cast(), 4 * out.len() as u64))) }.map_err(|e| e.to_string())?;
        Ok(out)
    }
}
