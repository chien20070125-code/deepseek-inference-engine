//! The kernels that read each expert of a window once (kernels/xs.cu) against the CPU's decoding (ds-quant) with products and sums in f64: every pair of formats, whole experts
//! and the parts of the two cards, one to four rows that share some experts, experts that are not in VRAM, blobs that are aligned to 16 bytes only and end with the buffer.
//! A row must have the same bits whichever rows are beside it.
//!
//! Tolerance of a product: 2e-5 * sum |w x|, as in tests/gemv.rs, and what the rounding of the rows to 16 bits can do at most: half of 1 / 32,639 of the largest of 256 values for each
//! of them. How much it does (relative L2 of an expert's output) is printed.

use ds_cuda::xs::{down, gu, Args, ROWS};
use ds_cuda::{sync, synth, DevBuf, WFmt};
use ds_quant::QuantFormat;
use std::ffi::c_void;

const D: usize = 5120;
const KE: usize = 6;
const TOL: f64 = 2e-5;
const SENT: f32 = 777.0;
const FMTS: [WFmt; 3] = [WFmt::IQ1M, WFmt::IQ2XXS, WFmt::IQ2XS];

struct Expert {
    blob: Vec<u8>,
    /// Decoded: gate and up fe x 5120, down 5120 x fe.
    w: [Vec<f32>; 3],
}

fn expert(fg: WFmt, fd: WFmt, fe: usize, seed: u64) -> Expert {
    let m = [synth::matrix(fg, fe, D, seed), synth::matrix(fg, fe, D, seed + 1), synth::matrix(fd, D, fe, seed + 2)];
    let w = [(fg, &m[0]), (fg, &m[1]), (fd, &m[2])].map(|(f, m)| {
        let mut v = vec![0f32; fe * D];
        ds_quant::decode_blocks(QuantFormat::from_ggml_type(f.id() as u32).unwrap(), m, &mut v).unwrap();
        v
    });
    Expert { blob: m.concat(), w }
}

/// w x and its tolerance, a row of w each.
fn dots(w: &[f32], x: &[f32]) -> Vec<(f64, f64)> {
    let half: Vec<f64> = x.chunks(256).map(|x| x.iter().fold(0f32, |m, v| m.max(v.abs())) as f64 / 32639.0 / 2.0).collect();
    let row = |w: &[f32]| w.iter().zip(x).enumerate().fold((0.0, 0.0), |s, (i, (w, x))| { let (w, x) = (*w as f64, *x as f64); (s.0 + w * x, s.1 + w.abs() * (TOL * x.abs() + half[i / 256])) });
    w.chunks_exact(x.len()).map(row).collect()
}

/// Relative L2.
fn off(got: &[f32], want: &[f64]) -> f64 {
    let (dd, rr) = got.iter().zip(want).fold((0f64, 0f64), |s, (g, w)| (s.0 + (*g as f64 - w).powi(2), s.1 + w * w));
    (dd / rr).sqrt()
}

struct Case {
    fg: WFmt,
    fd: WFmt,
    fe: usize,
    lim: f32,
}

/// The experts in VRAM, 16 bytes behind a multiple of 32, the last one at the end of the buffer.
fn upload(ex: &[Expert]) -> (DevBuf, Vec<*const c_void>) {
    let each = ex[0].blob.len();
    let stride = each.next_multiple_of(32) + 32;
    let mut host = vec![0xA5u8; 16 + (ex.len() - 1) * stride + each];
    ex.iter().enumerate().for_each(|(i, e)| host[16 + i * stride..][..each].copy_from_slice(&e.blob));
    let b = DevBuf::from_slice(&host).unwrap();
    let at = (0..ex.len()).map(|i| b.at(16 + i * stride) as *const c_void).collect();
    (b, at)
}

/// Hidden values and results of the rows `x`, whose experts are `picks` (None: not in VRAM). What nobody asked for must still be SENT.
fn run(c: &Case, at: &[*const c_void], picks: &[[Option<usize>; KE]], x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let t = picks.len();
    let blob: Vec<*const c_void> = picks.iter().flatten().map(|p| p.map_or(std::ptr::null(), |i| at[i])).collect();
    let (gb, db) = (c.fe * c.fg.row_bytes(D), std::mem::size_of::<f32>());
    let (na, no) = (t * KE * c.fe, t * KE * D);
    let [blob, dx] = [DevBuf::from_slice(&blob).unwrap(), DevBuf::from_slice(x).unwrap()];
    let [act, out] = [na, no].map(|n| DevBuf::from_slice(&vec![SENT; n + 64]).unwrap());
    let turn = DevBuf::from_slice(&[0u32]).unwrap();
    let a = Args { blob: blob.ptr().cast(), up_off: gb as u32, down_off: 2 * gb as u32, x: dx.ptr().cast(), act: act.ptr().cast(), out: out.ptr().cast(), t: t as i32, fe: c.fe as i32, lim: c.lim, turn: turn.ptr().cast() };
    // SAFETY: all of it lives until sync() below.
    unsafe {
        gu(c.fg, &a).unwrap();
        down(c.fd, &a).unwrap();
    }
    sync().unwrap();
    let get = |b: &DevBuf, n: usize| {
        let mut v = vec![0f32; n + 64];
        assert_eq!(b.len(), v.len() * db);
        b.download(0, &mut v).unwrap();
        assert!(v[n..].iter().all(|&g| g == SENT), "written past the end");
        v.truncate(n);
        v
    };
    (get(&act, na), get(&out, no))
}

/// Some rows with some experts: the values, and the bits of each row alone.
fn check(c: &Case, ex: &[Expert], at: &[*const c_void], picks: &[[Option<usize>; KE]], seed: u64) -> (f64, f64) {
    let what = format!("{}/{} {} units, {} rows {picks:?}", c.fg.name(), c.fd.name(), c.fe, picks.len());
    let mut rng = synth::Rng::new(seed);
    let x: Vec<f32> = (0..picks.len() * D).map(|i| rng.unit() * [1.0, 0.01, 30.0, 1.0][i / 256 % 4]).collect();
    let (act, out) = run(c, at, picks, &x);
    let (what, act, out) = (&what, &act, &out);
    // the CPU's side takes long: a thread for each row and expert
    let one = |r: usize, k: usize| -> (f64, f64) {
        let (h, y) = (&act[(r * KE + k) * c.fe..][..c.fe], &out[(r * KE + k) * D..][..D]);
        let Some(e) = picks[r][k].map(|i| &ex[i]) else {
            assert!(h.iter().chain(y).all(|&v| v == SENT), "{what}: row {r}, expert {k} is not there, and something was written for it");
            return (0.0, 0.0);
        };
        let (xr, lim) = (&x[r * D..(r + 1) * D], c.lim as f64);
        let mut exact = Vec::new();
        for (i, ((g, mg), (u, mu))) in dots(&e.w[0], xr).into_iter().zip(dots(&e.w[1], xr)).enumerate() {
            let (g, u) = (g.min(lim), u.clamp(-lim, lim));
            let s = g / (1.0 + (-g).exp());
            let (want, room) = (s * u, s.abs() * mu + 1.1 * u.abs() * mg + 1.1 * mu * mg + 1e-5 * (s * u).abs() + 1e-30);
            let part = (h[i] as f64 - want).abs() / room;
            assert!(part <= 1.0, "{what}: row {r}, expert {k}, hidden value {i}: {} for {want}, {part:.2} of the tolerance", h[i]);
            exact.push(want);
        }
        let down = dots(&e.w[2], h);
        for (i, (want, room)) in down.iter().enumerate() {
            let part = (y[i] as f64 - want).abs() / (room + 1e-30);
            assert!(part <= 1.0, "{what}: row {r}, expert {k}, value {i}: {} for {want}, {part:.2} of the tolerance", y[i]);
        }
        (off(h, &exact), off(y, &down.iter().map(|d| d.0).collect::<Vec<_>>()))
    };
    let worst = std::thread::scope(|s| {
        let all: Vec<_> = (0..picks.len() * KE).map(|i| { let one = &one; s.spawn(move || one(i / KE, i % KE)) }).collect();
        all.into_iter().map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).fold((0f64, 0f64), |a, b| (a.0.max(b.0), a.1.max(b.1)))
    });
    for r in (0..picks.len()).filter(|_| picks.len() > 1) {
        let (h1, y1) = run(c, at, &picks[r..r + 1], &x[r * D..(r + 1) * D]);
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same(&h1, &act[r * KE * c.fe..][..KE * c.fe]) && same(&y1, &out[r * KE * D..][..KE * D]), "{what}: row {r} has other bits alone");
    }
    worst
}

fn some_picks(rng: &mut synth::Rng, t: usize, n: usize) -> Vec<[Option<usize>; KE]> {
    (0..t).map(|_| {
        let mut left: Vec<usize> = (0..n).collect();
        std::array::from_fn(|_| { let e = left.swap_remove(rng.next_u64() as usize % left.len()); (rng.next_u64() % 8 != 0).then_some(e) })
    }).collect()
}

#[test]
fn each_expert_once_gives_every_row_its_results() {
    for fe in [2304, 1280, 1024] {
        for (fg, fd) in FMTS.into_iter().flat_map(|a| FMTS.map(|b| (a, b))) {
            let c = Case { fg, fd, fe, lim: 1e30 };
            let ex: Vec<Expert> = (0..9).map(|i| expert(fg, fd, fe, 100 + 10 * i)).collect();
            let (_keep, at) = upload(&ex);
            let mut rng = synth::Rng::new(fe as u64);
            let mut worst = (0f64, 0f64);
            for t in 1..=ROWS {
                let w = check(&c, &ex, &at, &some_picks(&mut rng, t, 9), 7 + t as u64);
                worst = (worst.0.max(w.0), worst.1.max(w.1));
            }
            println!("{}/{} {fe} units: hidden values at most {:.2e} off, results from them {:.2e}", fg.name(), fd.name(), worst.0, worst.1);
        }
    }
}

/// One expert that all rows want, no expert at all, one for one row only, 24 different ones, and limits that bite.
#[test]
fn the_ends_of_what_a_window_can_want() {
    let c = Case { fg: WFmt::IQ1M, fd: WFmt::IQ2XXS, fe: 1024, lim: 1e30 };
    let ex: Vec<Expert> = (0..24).map(|i| expert(c.fg, c.fd, c.fe, 1000 + 10 * i)).collect();
    let (_keep, at) = upload(&ex);
    let none = [None; KE];
    let one = |k: usize, e: usize| std::array::from_fn(|i| (i == k).then_some(e));
    check(&c, &ex, &at, &[one(0, 3), one(5, 3), one(2, 3), one(1, 3)], 1);
    check(&c, &ex, &at, &[none; 4], 2);
    check(&c, &ex, &at, &[none], 3);
    check(&c, &ex, &at, &[none, none, one(5, 23)], 4);
    check(&c, &ex, &at, &std::array::from_fn::<_, 4, _>(|t| std::array::from_fn(|k| Some(t * 6 + k))), 5);
    check(&c, &ex, &at, &[std::array::from_fn(|k| Some(k)); 4], 6);
    let c = Case { lim: 0.5, ..c };
    check(&c, &ex, &at, &[std::array::from_fn(|k| Some(k)), std::array::from_fn(|k| Some(k + 3))], 7);
}

/// A value that is no number makes the results of its row so, and nobody else's.
#[test]
fn a_nan_stays_in_its_row() {
    for f in FMTS {
        let c = Case { fg: f, fd: f, fe: 1280, lim: 1e30 };
        let ex: Vec<Expert> = (0..2).map(|i| expert(f, f, c.fe, 10 * i + 5)).collect();
        let (_keep, at) = upload(&ex);
        for bad in [f32::NAN, f32::INFINITY] {
            let mut rng = synth::Rng::new(3);
            let mut x: Vec<f32> = (0..2 * D).map(|_| rng.unit()).collect();
            x[D + 777] = bad;
            let (act, out) = run(&c, &at, &[[Some(0), Some(1), None, None, None, None]; 2], &x);
            let n = |v: &[f32]| v.iter().filter(|v| !v.is_finite()).count();
            assert_eq!((n(&act[..2 * c.fe]), n(&out[..2 * D])), (0, 0), "{} {bad}: the other row", f.name());
            assert_eq!(n(&act[KE * c.fe..][..2 * c.fe]), 2 * c.fe, "{} {bad}: hidden values", f.name());
            assert_eq!(n(&out[KE * D..][..2 * D]), 2 * D, "{} {bad}: results", f.name());
        }
    }
}
