//! Review tests through the public API: guard pages, unaligned bytes, odd inputs, the clamp, early drops, panics.

use ds_lane::{Arith, Expert, Isa, Lane, LaneConfig, Pick, QuantFormat};

const FMTS: [QuantFormat; 3] = [QuantFormat::IQ1M, QuantFormat::IQ2XXS, QuantFormat::IQ2XS];
const DIM: usize = 768;
const FF: usize = 256;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// About normal, standard deviation `s`.
    fn values(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| s * 1.4 * (0..6).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum::<f32>()).collect()
    }
    /// Random blocks, f16 scale about 0.001 with random sign.
    fn blocks(&mut self, f: QuantFormat, n: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..f.row_bytes(n).unwrap()).map(|_| (self.next() >> 24) as u8).collect();
        for b in v.chunks_exact_mut(f.block_bytes()) {
            let d = 0x1000u16 + (self.next() % 0x800) as u16 + 0x8000 * (self.next() & 1) as u16;
            if f == QuantFormat::IQ1M {
                for (i, c) in b[48..56].chunks_exact_mut(2).enumerate() {
                    c[1] = (c[1] & 0x0f) | (((d >> (4 * i)) & 0xf) as u8) << 4;
                }
            } else {
                b[..2].copy_from_slice(&d.to_le_bytes());
            }
        }
        v
    }
}

struct Own {
    m: [Vec<u8>; 3],
    gu: QuantFormat,
    d: QuantFormat,
}
impl Own {
    fn new(r: &mut Rng, gu: QuantFormat, d: QuantFormat, dim: usize, ff: usize) -> Own {
        Own { m: [r.blocks(gu, dim * ff), r.blocks(gu, dim * ff), r.blocks(d, dim * ff)], gu, d }
    }
    fn view(&self) -> Expert<'_> {
        Expert { gate: &self.m[0], up: &self.m[1], down: &self.m[2], gate_up: self.gu, down_fmt: self.d }
    }
}

fn isas() -> Vec<Isa> {
    [Isa::Scalar, Isa::Avx2, Isa::AvxVnni].into_iter().filter(|&i| i <= Isa::detect()).collect()
}

fn lane(threads: usize, isa: Isa, dim: usize, ff: usize, clamp: f32) -> Lane {
    Lane::new(LaneConfig { threads, isa, dim, ff, clamp, max_experts: 12, spin_us: 20, ..Default::default() }).unwrap()
}

/// The plain sum of weighted experts, ds-ref's SwiGLU, from ds-quant's decoded weights.
fn reference(x: &[f32], picks: &[Pick], dim: usize, lim: f32) -> Vec<f64> {
    let rows = x.len() / dim;
    let mut want = vec![0.0f64; x.len()];
    for p in picks {
        let e = p.expert;
        let dec = |f, b: &[u8]| ds_quant::decode_to_vec(f, b).unwrap();
        let (g, u, d) = (dec(e.gate_up, e.gate), dec(e.gate_up, e.up), dec(e.down_fmt, e.down));
        let dot = |m: &[f32], x: &[f32]| -> Vec<f32> { m.chunks(x.len()).map(|w| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect() };
        for t in (0..rows).filter(|&t| p.w[t] != 0.0) {
            let xt = &x[t * dim..][..dim];
            let h: Vec<f32> = dot(&g, xt).iter().zip(dot(&u, xt)).map(|(&g, u)| ds_ref::ops::swiglu(g, u, lim)).collect();
            for (y, v) in want[t * dim..].iter_mut().zip(dot(&d, &h)) {
                *y += p.w[t] as f64 * v as f64;
            }
        }
    }
    want
}

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    let e: f64 = got.iter().zip(want).map(|(&a, &b)| (a as f64 - b).powi(2)).sum();
    (e / want.iter().map(|v| v * v).sum::<f64>().max(1e-60)).sqrt()
}

/// Inputs large enough that both sides of the clamp are hit, on gate and on up, with a small limit and the model's.
#[test]
fn clamp_is_applied() {
    let mut r = Rng(11);
    let ex = Own::new(&mut r, QuantFormat::IQ2XXS, QuantFormat::IQ1M, DIM, FF);
    let x = r.values(2 * DIM, 300.0);
    let picks = [Pick::new(ex.view(), &[0.5, 2.0])];
    // the inputs do reach the limits
    let g = ds_quant::decode_to_vec(ex.gu, &ex.m[0]).unwrap();
    let dots: Vec<f32> = g.chunks(DIM).map(|w| w.iter().zip(&x[..DIM]).map(|(a, b)| a * b).sum()).collect();
    assert!(dots.iter().any(|&v| v > 10.0) && dots.iter().any(|&v| v < -10.0));
    for lim in [1.0, 10.0] {
        let want = reference(&x, &picks, DIM, lim);
        for isa in isas() {
            let mut out = vec![0.0; x.len()];
            lane(3, isa, DIM, FF, lim).run(&x, &picks, Arith::Exact, &mut out).unwrap();
            assert!(rel_l2(&out, &want) < 1e-5, "{isa:?} limit {lim}: {:.2e}", rel_l2(&out, &want));
        }
    }
}

#[test]
fn bad_clamp_is_refused() {
    for clamp in [-1.0, f32::NAN] {
        assert!(Lane::new(LaneConfig { clamp, ..Default::default() }).is_err(), "clamp {clamp}");
    }
}

/// A NaN, infinite or huge row changes no bit of the other rows, gives no crash, and is not turned into a number.
#[test]
fn odd_rows_stay_in_their_row() {
    let mut r = Rng(12);
    let ex = Own::new(&mut r, QuantFormat::IQ1M, QuantFormat::IQ2XS, DIM, FF);
    let clean = r.values(3 * DIM, 1.0);
    let picks = [Pick::new(ex.view(), &[1.0, 0.5, 0.25])];
    for isa in isas() {
        for arith in [Arith::Exact, Arith::Q8, Arith::Fine] {
            let mut l = lane(2, isa, DIM, FF, 10.0);
            let mut base = vec![0.0; 3 * DIM];
            l.run(&clean, &picks, arith, &mut base).unwrap();
            for (bad, all) in [(f32::NAN, false), (f32::INFINITY, false), (f32::NEG_INFINITY, false), (f32::MAX, true), (f32::NAN, true)] {
                let mut x = clean.clone();
                if all {
                    x[DIM..2 * DIM].fill(bad);
                } else {
                    x[DIM + 77] = bad;
                }
                let mut out = vec![0.0; 3 * DIM];
                l.run(&x, &picks, arith, &mut out).unwrap();
                for t in [0, 2] {
                    assert!((t * DIM..(t + 1) * DIM).all(|i| out[i].to_bits() == base[i].to_bits()), "{isa:?} {arith:?} {bad}: row {t} changed");
                }
                // a huge finite input is clamped like any other; NaN and infinity must show
                assert!(bad == f32::MAX || out[DIM..2 * DIM].iter().any(|v| !v.is_finite()), "{isa:?} {arith:?} {bad} all={all}: finite result");
            }
            // a row that did not pick the expert gets zeros whatever its input
            let mut x = clean.clone();
            x[DIM..2 * DIM].fill(f32::NAN);
            let mut out = vec![1.0; 3 * DIM];
            l.run(&x, &[Pick::new(ex.view(), &[1.0, 0.0, -0.0])], arith, &mut out).unwrap();
            assert!(out[DIM..].iter().all(|&v| v == 0.0), "{isa:?} {arith:?}");
        }
    }
}

/// ggml's Q8_K: each 256 values as int8 steps of their largest magnitude.
fn rounded(x: &[f32]) -> Vec<f32> {
    x.chunks(256)
        .flat_map(|c| {
            let m = c.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            let step = m / -127.0;
            c.iter().map(move |&v| if m == 0.0 { 0.0 } else { (v * (-127.0 / m)).round_ties_even() * step })
        })
        .collect()
}

/// Whole q8 calls (the lane's own rounding of the input and of the hidden values) against plain code, with weights of
/// both signs, more than one hidden block and inputs whose blocks differ 100-fold in size.
#[test]
fn whole_q8_call_and_negative_weights_match_plain_code() {
    let mut r = Rng(18);
    let ff = 768;
    let ex: Vec<Own> = FMTS.iter().map(|&f| Own::new(&mut r, f, f, DIM, ff)).collect();
    let mut x = r.values(5 * DIM, 1.0);
    x.chunks_mut(256).enumerate().for_each(|(i, c)| c.iter_mut().for_each(|v| *v *= [0.1, 1.0, 10.0, 3.0][i % 4]));
    let picks: Vec<Pick> = ex.iter().zip([[0.5, -0.25, 0.0, 1.0, -2.0], [-1.0, 0.0, 0.3, 0.7, 0.2], [0.0, 0.9, -0.4, 0.0, 0.1]]).map(|(o, w)| Pick::new(o.view(), &w)).collect();
    let exact = reference(&x, &picks, DIM, 10.0);
    let mut q8 = vec![0.0f64; x.len()];
    for p in &picks {
        let e = p.expert;
        let dec = |f, b: &[u8]| ds_quant::decode_to_vec(f, b).unwrap();
        let (g, u, d) = (dec(e.gate_up, e.gate), dec(e.gate_up, e.up), dec(e.down_fmt, e.down));
        let dot = |m: &[f32], x: &[f32]| -> Vec<f32> { m.chunks(x.len()).map(|w| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect() };
        for t in (0..5).filter(|&t| p.w[t] != 0.0) {
            let xt = rounded(&x[t * DIM..][..DIM]);
            let h: Vec<f32> = dot(&g, &xt).iter().zip(dot(&u, &xt)).map(|(&g, u)| ds_ref::ops::swiglu(g, u, 10.0)).collect();
            for (y, v) in q8[t * DIM..].iter_mut().zip(dot(&d, &rounded(&h))) {
                *y += p.w[t] as f64 * v as f64;
            }
        }
    }
    for isa in isas() {
        for (arith, want) in [(Arith::Exact, &exact), (Arith::Q8, &q8)] {
            for threads in [1, 9] {
                let mut l = lane(threads, isa, DIM, ff, 10.0);
                let mut out = vec![0.0; x.len()];
                for _ in 0..3 {
                    l.run(&x, &picks, arith, &mut out).unwrap();
                    assert!(rel_l2(&out, want) < 1e-5, "{isa:?} {arith:?} {threads} threads: {:.2e}", rel_l2(&out, want));
                }
            }
        }
    }
    // the two arithmetics do differ by more than the tolerance, so the check above tells them apart
    assert!(rel_l2(&q8.iter().map(|&v| v as f32).collect::<Vec<_>>(), &exact) > 1e-3);
}

/// A leaked ticket breaks the contract of `start` only if the bytes go away; the next call must still be right.
#[test]
fn a_call_after_a_leaked_ticket_is_right() {
    let mut r = Rng(19);
    let ex = Own::new(&mut r, QuantFormat::IQ2XXS, QuantFormat::IQ2XS, DIM, FF);
    let (x, other) = (r.values(8 * DIM, 1.0), r.values(8 * DIM, 1.0));
    let picks = [Pick::new(ex.view(), &[1.0; 8]); 12];
    let mut l = lane(8, Isa::detect(), DIM, FF, 10.0);
    let mut want = vec![0.0; x.len()];
    l.run(&x, &picks, Arith::Q8, &mut want).unwrap();
    for i in 0..200 {
        // SAFETY: the experts outlive the lane; the ticket is leaked on purpose.
        std::mem::forget(unsafe { l.start(&other, &picks[..1 + i % 12], Arith::Exact).unwrap() });
        let mut out = vec![0.0; x.len()];
        l.run(&x, &picks, Arith::Q8, &mut out).unwrap();
        assert!(out == want, "call {i}");
    }
}

// ---------------------------------------------------------------- guard pages

#[cfg(windows)]
mod guard {
    use super::*;

    extern "system" {
        fn VirtualAlloc(a: *mut u8, n: usize, kind: u32, protect: u32) -> *mut u8;
        fn VirtualProtect(a: *mut u8, n: usize, protect: u32, old: *mut u32) -> i32;
        fn VirtualFree(a: *mut u8, n: usize, kind: u32) -> i32;
    }
    const NOACCESS: u32 = 0x01;
    const READWRITE: u32 = 0x04;
    const PAGE: usize = 4096;

    /// Bytes between two pages nobody may touch.
    pub struct Guarded {
        base: *mut u8,
        inner: usize,
        off: usize,
        len: usize,
    }

    impl Guarded {
        /// `src` ending `slack` bytes before the upper guard page, or (at_start) `slack` bytes after the lower one.
        pub fn new(src: &[u8], at_start: bool, slack: usize) -> Guarded {
            let inner = (src.len() + slack).div_ceil(PAGE) * PAGE;
            // SAFETY: fresh reservation of inner + 2 pages; the copy stays inside the inner pages.
            unsafe {
                let base = VirtualAlloc(std::ptr::null_mut(), inner + 2 * PAGE, 0x3000, READWRITE);
                assert!(!base.is_null());
                let off = PAGE + if at_start { slack } else { inner - src.len() - slack };
                std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(off), src.len());
                let mut old = 0;
                assert!(VirtualProtect(base, PAGE, NOACCESS, &mut old) != 0);
                assert!(VirtualProtect(base.add(PAGE + inner), PAGE, NOACCESS, &mut old) != 0);
                Guarded { base, inner, off, len: src.len() }
            }
        }
        pub fn bytes(&self) -> &[u8] {
            // SAFETY: inside the inner pages.
            unsafe { std::slice::from_raw_parts(self.base.add(self.off), self.len) }
        }
        /// Forbid or allow any access to the bytes.
        pub fn lock(&self, locked: bool) {
            let mut old = 0;
            // SAFETY: the inner pages of this reservation.
            assert!(unsafe { VirtualProtect(self.base.add(PAGE), self.inner, if locked { NOACCESS } else { READWRITE }, &mut old) } != 0);
        }
    }

    impl Drop for Guarded {
        fn drop(&mut self) {
            // SAFETY: the reservation made in `new`.
            unsafe { VirtualFree(self.base, 0, 0x8000) };
        }
    }

    fn guarded(o: &Own, at_start: bool, slack: usize) -> [Guarded; 3] {
        std::array::from_fn(|i| Guarded::new(&o.m[i], at_start, slack))
    }

    fn view<'a>(g: &'a [Guarded; 3], o: &Own) -> Expert<'a> {
        Expert { gate: g[0].bytes(), up: g[1].bytes(), down: g[2].bytes(), gate_up: o.gu, down_fmt: o.d }
    }

    /// Every format, ISA, arithmetic and row count with each matrix against a guard page, at byte offsets 0..=7 from it
    /// (a read past the matrix faults and ends the test process), bit-equal to the same bytes in a Vec.
    #[test]
    fn no_read_outside_the_matrices_at_any_alignment() {
        let mut r = Rng(13);
        for (i, (gu, d)) in FMTS.iter().flat_map(|&a| FMTS.iter().map(move |&b| (a, b))).enumerate() {
            let o = Own::new(&mut r, gu, d, DIM, FF);
            let x = r.values(8 * DIM, 1.0);
            for isa in isas() {
                let mut l = lane(2, isa, DIM, FF, 10.0);
                for arith in [Arith::Exact, Arith::Q8, Arith::Fine] {
                    for rows in 1..=8 {
                        let x = &x[..rows * DIM];
                        let mut want = vec![0.0; x.len()];
                        l.run(x, &[Pick::new(o.view(), &[1.0; 8][..rows])], arith, &mut want).unwrap();
                        let (at_start, slack) = ((rows + i) % 2 == 0, rows - 1);
                        let g = guarded(&o, at_start, slack);
                        let mut got = vec![0.0; x.len()];
                        l.run(x, &[Pick::new(view(&g, &o), &[1.0; 8][..rows])], arith, &mut got).unwrap();
                        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{gu} {d} {isa:?} {arith:?} {rows}");
                    }
                }
            }
        }
    }

    /// The model's shapes: the last expert of a buffer, each format.
    #[test]
    fn no_read_past_full_size_experts() {
        let mut r = Rng(14);
        let (dim, ff) = (5120, 2304);
        for f in FMTS {
            let o = Own::new(&mut r, f, f, dim, ff);
            let x = r.values(4 * dim, 1.0);
            for slack in [0, 1] {
                let g = guarded(&o, false, slack);
                for isa in [Isa::Avx2.min(Isa::detect()), Isa::detect()] {
                    for arith in [Arith::Exact, Arith::Q8, Arith::Fine] {
                        for rows in [1, 4] {
                            let mut out = vec![0.0; rows * dim];
                            lane(8, isa, dim, ff, 10.0).run(&x[..rows * dim], &[Pick::new(view(&g, &o), &[1.0; 8][..rows])], arith, &mut out).unwrap();
                            assert!(out.iter().all(|v| v.is_finite()));
                        }
                    }
                }
            }
        }
    }

    /// After a drop or a wait no thread reads the expert bytes any more: they are made inaccessible at once.
    #[test]
    fn no_read_after_drop_or_wait() {
        let mut r = Rng(15);
        let (dim, ff) = (1280, 768);
        let o = Own::new(&mut r, QuantFormat::IQ1M, QuantFormat::IQ2XXS, dim, ff);
        let g: Vec<[Guarded; 3]> = (0..4).map(|_| guarded(&o, false, 0)).collect();
        let x = r.values(8 * dim, 1.0);
        let mut l = lane(16, Isa::detect(), dim, ff, 10.0);
        for i in 0..3000 {
            let rows = 1 + i % 8;
            let picks: Vec<Pick> = g.iter().map(|g| Pick::new(view(g, &o), &[0.5; 8][..rows])).collect();
            {
                // SAFETY: the bytes stay until the ticket is gone, which is at the end of this block.
                let mut t = unsafe { l.start(&x[..rows * dim], &picks, [Arith::Exact, Arith::Fine][i % 2]).unwrap() };
                (0..(r.next() % 4000)).for_each(|_| std::hint::spin_loop());
                if i % 3 == 0 {
                    t.wait();
                }
            }
            drop(picks);
            g.iter().flatten().for_each(|m| m.lock(true));
            (0..200).for_each(|_| std::hint::spin_loop());
            g.iter().flatten().for_each(|m| m.lock(false));
        }
    }
}

// ---------------------------------------------------------------- order and panics

/// Two lanes started one after the other and waited for the other way round, then more calls on both.
#[test]
fn waits_in_any_order() {
    let mut r = Rng(16);
    let ex = Own::new(&mut r, QuantFormat::IQ2XS, QuantFormat::IQ2XXS, DIM, FF);
    let x = r.values(2 * DIM, 1.0);
    let picks = [Pick::new(ex.view(), &[1.0, 1.0]); 12];
    let mut one = lane(1, Isa::detect(), DIM, FF, 10.0);
    let mut want = vec![0.0; x.len()];
    one.run(&x, &picks, Arith::Exact, &mut want).unwrap();
    let (mut a, mut b) = (lane(24, Isa::detect(), DIM, FF, 10.0), lane(1, Isa::detect(), DIM, FF, 10.0));
    for _ in 0..200 {
        // SAFETY: the experts outlive both tickets and none is leaked.
        let mut ta = unsafe { a.start(&x, &picks, Arith::Exact).unwrap() };
        let mut tb = unsafe { b.start(&x, &picks, Arith::Exact).unwrap() };
        assert!(tb.wait() == &want[..]);
        assert!(ta.wait() == &want[..]);
        assert!(ta.is_done() && ta.wait() == &want[..]);
    }
}

/// A panic of the caller beside a call leaves the lane usable, and so does a lane call made while a panic unwinds.
#[test]
fn a_panic_on_the_caller_is_harmless() {
    let mut r = Rng(17);
    let ex = Own::new(&mut r, QuantFormat::IQ1M, QuantFormat::IQ1M, DIM, FF);
    let x = r.values(DIM, 1.0);
    let picks = [Pick::new(ex.view(), &[1.0]); 8];
    let mut l = lane(4, Isa::detect(), DIM, FF, 10.0);
    let mut want = vec![0.0; DIM];
    l.run(&x, &picks, Arith::Exact, &mut want).unwrap();
    for _ in 0..20 {
        let mut out = vec![0.0; DIM];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            l.run_with(&x, &picks, Arith::Exact, &mut out, || panic!("meanwhile")).unwrap()
        }));
        assert!(caught.is_err());
        l.run(&x, &picks, Arith::Exact, &mut out).unwrap();
        assert!(out == want);
    }

    struct OnDrop<'a>(&'a mut Lane, &'a [f32], &'a [Pick<'a>]);
    impl Drop for OnDrop<'_> {
        fn drop(&mut self) {
            let mut out = vec![0.0; DIM];
            self.0.run(self.1, self.2, Arith::Exact, &mut out).unwrap();
        }
    }
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _d = OnDrop(&mut l, &x, &picks);
        panic!("unwinding");
    }));
    assert!(caught.is_err());
}

/// A unit that panics ends the process (it must not leave the caller waiting for ever). Runs itself as a child.
#[test]
fn a_panicking_unit_aborts_instead_of_hanging() {
    if std::env::var_os("DSLANE_PANIC_CHILD").is_some() {
        let mut l = lane(4, Isa::detect(), DIM, FF, 10.0);
        let me = std::thread::current().id();
        l.par_for(64, |_| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            // only on a spawned thread: a panic there is the one that would hang the caller
            assert!(std::thread::current().id() == me, "unit panic");
        });
        std::process::exit(0);
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_panicking_unit_aborts_instead_of_hanging", "--nocapture"])
        .env("DSLANE_PANIC_CHILD", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let t0 = std::time::Instant::now();
    loop {
        if let Some(s) = child.try_wait().unwrap() {
            assert!(!s.success(), "the child did not die");
            return;
        }
        if t0.elapsed().as_secs() > 60 {
            let _ = child.kill();
            panic!("the call hung after a unit panicked");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
