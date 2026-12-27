use super::*;
use ds_quant::decode_blocks;
use std::sync::Mutex;
use QuantFormat::IQ1M;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 20) as usize % n
    }
    /// About normal, with one value in 200 twenty times larger.
    fn value(&mut self) -> f32 {
        let v: f32 = (0..6).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum();
        if self.below(200) == 0 {
            20.0 * v
        } else {
            v
        }
    }
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.value()).collect()
    }
    /// Random blocks with random signs and small normal f16 scales.
    fn blocks(&mut self, f: QuantFormat, n: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..f.row_bytes(n).unwrap()).map(|_| (self.next() >> 24) as u8).collect();
        for b in v.chunks_exact_mut(f.block_bytes()) {
            let d = 0x1000u16 + self.below(0x800) as u16 + 0x8000 * self.below(2) as u16;
            if f == IQ1M {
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
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    gu: QuantFormat,
    d: QuantFormat,
}
impl Own {
    fn view(&self) -> Expert<'_> {
        Expert { gate: &self.gate, up: &self.up, down: &self.down, gate_up: self.gu, down_fmt: self.d }
    }
}

/// Owned int8 / f32 forms of one activation vector.
struct OwnAct(Vec<f32>, Vec<i8>, Vec<f32>);
impl OwnAct {
    fn new(x: &[f32]) -> Self {
        let mut q = vec![0i8; x.len()];
        let d = x.chunks(256).zip(q.chunks_mut(256)).map(|(x, q)| quant256(x, q)).collect();
        OwnAct(x.to_vec(), q, d)
    }
    fn act(&self) -> Act {
        Act { x: self.0.as_ptr(), q: self.1.as_ptr(), qd: self.2.as_ptr() }
    }
}

/// Worst `|kernel - ds-quant| / sum |w x|` over all rows of a matrix; T = 1, 2, 3, 4 and 8 (as two fours) out of 8 inputs.
fn worst(fmt: QuantFormat, arith: Arith, isa: Isa, m: &[u8], k: usize, x: &[OwnAct]) -> f64 {
    let f = row_fns(fmt, arith, isa).unwrap();
    let rb = fmt.row_bytes(k).unwrap();
    let acts: Vec<Act> = x.iter().map(OwnAct::act).collect();
    let mut w = vec![0.0f32; k];
    let mut bad = 0.0f64;
    for row in m.chunks_exact(rb) {
        decode_blocks(fmt, row, &mut w).unwrap();
        let want: Vec<(f64, f64)> = x
            .iter()
            .map(|a| {
                let (mut s, mut n) = (0.0f64, 0.0f64);
                for i in 0..k {
                    let xi = if arith == Arith::Q8 { a.1[i] as f64 * a.2[i / 256] as f64 } else { a.0[i] as f64 };
                    let p = w[i] as f64 * xi;
                    s += p;
                    n += p.abs();
                }
                (s, n)
            })
            .collect();
        for (t0, t) in [(0usize, 1usize), (1, 2), (3, 3), (0, 4), (4, 4)] {
            if t0 + t > x.len() {
                continue;
            }
            let mut out = [0.0f32; 4];
            // SAFETY: t activations of k values, a whole row, and an ISA the CPU has.
            unsafe { f[t - 1](row.as_ptr(), k / 256, acts[t0..].as_ptr(), out.as_mut_ptr()) };
            for i in 0..t {
                let (s, n) = want[t0 + i];
                bad = bad.max((out[i] as f64 - s).abs() / n.max(1e-30));
            }
        }
    }
    bad
}

fn isas() -> Vec<Isa> {
    [Isa::Scalar, Isa::Avx2, Isa::AvxVnni].into_iter().filter(|&i| i <= Isa::detect()).collect()
}

#[test]
fn kernels_match_ds_quant() {
    let mut r = Rng(1);
    for fmt in FMTS {
        for k in [256, 2304, 5120] {
            let m = r.blocks(fmt, 60 * k);
            let x: Vec<OwnAct> = (0..8).map(|_| OwnAct::new(&r.values(k))).collect();
            for isa in isas() {
                for arith in [Arith::Exact, Arith::Q8] {
                    let e = worst(fmt, arith, isa, &m, k, &x);
                    assert!(e < 2e-6, "{fmt} {isa:?} {arith:?} k {k}: {e:.2e}");
                }
            }
        }
    }
}

/// The kernels with 16 bits: right, the same bits from both kinds, and for a row alone as beside others.
#[test]
fn fine_kernels_match_ds_quant() {
    if !fine::there() {
        return println!("not on this CPU");
    }
    let mut r = Rng(5);
    for fmt in FMTS {
        let [fast, slow] = fine::row_fns(fmt).unwrap();
        for k in [256, 2304, 5120, 8192] {
            let (nb, rb) = (k / 256, fmt.row_bytes(k).unwrap());
            let mut m = r.blocks(fmt, 60 * k);
            // The first row: all bits set but those of the block's scale, that is the largest scales, all signs, the entries at the end of the tables. The second one: with the
            // largest magnitudes there are. Times a row of equal values every product is as large as it gets
            let top = |g: &[u64]| (0..g.len()).max_by_key(|&i| g[i].to_le_bytes().iter().map(|&b| b as u32).sum::<u32>()).unwrap();
            for (n, row) in m.chunks_exact_mut(rb).take(2).enumerate() {
                for b in row.chunks_exact_mut(fmt.block_bytes()) {
                    b.fill(0xff);
                    match fmt {
                        IQ1M => (0..4).for_each(|i| b[49 + 2 * i] = 0x1f),
                        _ => b[1] = 0x10,
                    }
                    if n == 1 && fmt == QuantFormat::IQ2XXS {
                        (0..8).for_each(|i| b[2 + 8 * i..][..4].fill(top(&ds_quant::tables::IQ2XXS_GRID) as u8));
                    } else if n == 1 && fmt == QuantFormat::IQ2XS {
                        (0..32).for_each(|i| b[2 + 2 * i..][..2].copy_from_slice(&(top(&ds_quant::tables::IQ2XS_GRID) as u16 | 127 << 9).to_le_bytes()));
                    }
                }
            }
            let mut x: Vec<Vec<f32>> = (0..4).map(|_| r.values(k)).collect();
            x[1].fill(-3.0);
            x[2][..k.min(300)].fill(0.0);
            let round = |x: &Vec<f32>| {
                let mut q = vec![0i16; k];
                // SAFETY: a block of 256 each, and the CPU has the instructions.
                let d: Vec<f32> = (0..nb).map(|b| unsafe { fine::round256(x[256 * b..].as_ptr(), q[256 * b..].as_mut_ptr()) }).collect();
                (q, d)
            };
            let q: Vec<(Vec<i16>, Vec<f32>)> = x.iter().map(round).collect();
            for (x, (q, d)) in x.iter().zip(&q) {
                for (i, (&x, &q)) in x.iter().zip(q).enumerate() {
                    let step = d[i / 256];
                    assert!((q as f32 * step - x).abs() <= 0.51 * step && q.unsigned_abs() <= 32767, "{x} -> {q} x {step}");
                }
            }
            let acts: Vec<Act> = x.iter().zip(&q).map(|(x, (q, d))| Act { x: x.as_ptr(), q: q.as_ptr() as *const i8, qd: d.as_ptr() }).collect();
            let mut w = vec![0.0f32; k];
            for row in m.chunks_exact(rb) {
                decode_blocks(fmt, row, &mut w).unwrap();
                let mut alone = [0.0f32; 4];
                for t in 0..4 {
                    // SAFETY: one activation of k values and a whole row.
                    unsafe { fast[0](row.as_ptr(), nb, &acts[t], &mut alone[t]) };
                    let (s, n) = (0..k).fold((0.0f64, 0.0f64), |(s, n), i| {
                        let p = w[i] as f64 * q[t].0[i] as f64 * q[t].1[i / 256] as f64;
                        (s + p, n + p.abs())
                    });
                    assert!((alone[t] as f64 - s).abs() <= 1e-6 * n, "{fmt} k {k}: {} for {s}", alone[t]);
                }
                for f in [&fast, &slow] {
                    for t in 1..=4 {
                        let mut out = [0.0f32; 4];
                        // SAFETY: t activations.
                        unsafe { f[t - 1](row.as_ptr(), nb, acts.as_ptr(), out.as_mut_ptr()) };
                        assert!((0..t).all(|i| out[i].to_bits() == alone[i].to_bits()), "{fmt} k {k}, {t} rows: {out:?} and alone {alone:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn odd_values_are_rounded_as_they_should() {
    if !fine::there() {
        return;
    }
    let round = |x: &[f32; 256]| {
        let mut q = [7i16; 256];
        // SAFETY: a block, and the CPU has the instructions.
        let d = unsafe { fine::round256(x.as_ptr(), q.as_mut_ptr()) };
        (d, q)
    };
    let mut x = [0.0f32; 256];
    assert_eq!(round(&x), (0.0, [0; 256]));
    (x[3], x[4], x[200]) = (-2.0, 1.0, 0.0001);
    let (d, q) = round(&x);
    assert_eq!((q[3], q[4], q[200], d), (-32767, 16384, 2, 2.0 / 32767.0)); // 16383.5 rounds to even
    x[5] = f32::MAX;
    assert_eq!(round(&x).1[5], 32767);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        x[77] = bad;
        assert!(round(&x).0.is_nan(), "{bad}");
    }
    let mut x = [0.0f32; 256];
    x[0] = 1e-44; // too small for a scale
    assert_eq!(round(&x), (0.0, [0; 256]));
}

#[test]
fn quant256_is_q8k() {
    let mut x = [0.0f32; 256];
    let mut q = [1i8; 256];
    assert_eq!(quant256(&x, &mut q), 0.0);
    assert!(q.iter().all(|&v| v == 0));
    (x[3], x[4], x[5]) = (-2.0, 1.0, 0.004);
    let d = quant256(&x, &mut q);
    assert_eq!((q[3], q[4], q[5]), (-127, 64, 0)); // 63.5 rounds to even
    assert_eq!(d, 1.0 / 63.5);
}

fn small(threads: usize, isa: Isa, spin_us: u64) -> Lane {
    Lane::new(LaneConfig { threads, spin_us, dim: 768, ff: 256, isa, max_experts: 12, ..Default::default() }).unwrap()
}

fn small_experts(r: &mut Rng) -> Vec<Own> {
    let mut v = Vec::new();
    for gu in FMTS {
        for d in FMTS {
            v.push(Own { gate: r.blocks(gu, 768 * 256), up: r.blocks(gu, 768 * 256), down: r.blocks(d, 768 * 256), gu, d });
        }
    }
    v
}

fn random_picks<'a>(r: &mut Rng, ex: &'a [Own], rows: usize) -> Vec<Pick<'a>> {
    (0..r.below(13))
        .map(|_| {
            let w: Vec<f32> = (0..rows).map(|_| if r.below(3) == 0 { 0.0 } else { 0.1 + r.below(100) as f32 / 100.0 }).collect();
            Pick::new(ex[r.below(ex.len())].view(), &w)
        })
        .collect()
}

#[test]
fn whole_call_matches_plain_code() {
    let mut r = Rng(7);
    let ex = small_experts(&mut r);
    let mut lanes: Vec<Lane> = isas().into_iter().map(|i| small(3, i, 50)).collect();
    for round in 0..24 {
        let rows = 1 + round % 8;
        let x = r.values(rows * 768);
        let picks = random_picks(&mut r, &ex, rows);
        let mut want = vec![0.0f64; rows * 768];
        for p in &picks {
            let e = p.expert;
            let dec = |f, b: &[u8]| ds_quant::decode_to_vec(f, b).unwrap();
            let (g, u, d) = (dec(e.gate_up, e.gate), dec(e.gate_up, e.up), dec(e.down_fmt, e.down));
            let dot = |m: &[f32], x: &[f32]| -> Vec<f32> { m.chunks(x.len()).map(|w| w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect() };
            for t in 0..rows {
                let xt = &x[t * 768..][..768];
                let h: Vec<f32> = dot(&g, xt).iter().zip(dot(&u, xt)).map(|(&g, u)| swiglu(g, u, 10.0)).collect();
                for (y, v) in want[t * 768..].iter_mut().zip(dot(&d, &h)) {
                    *y += p.w[t] as f64 * v as f64;
                }
            }
        }
        let norm = want.iter().map(|v| v * v).sum::<f64>().sqrt();
        for l in &mut lanes {
            let mut out = vec![1.0f32; rows * 768];
            l.run(&x, &picks, Arith::Exact, &mut out).unwrap();
            let off = |out: &[f32]| out.iter().zip(&want).map(|(a, b)| (*a as f64 - b).powi(2)).sum::<f64>().sqrt();
            assert!(off(&out) <= 2e-6 * norm, "round {round} {:?}: {:.2e} of {norm:.2e}", l.cfg.isa, off(&out));
            l.run(&x, &picks, Arith::Fine, &mut out).unwrap();
            assert!(off(&out) <= 2e-4 * norm, "round {round} {:?}, 16 bits: {:.2e} of {norm:.2e}", l.cfg.isa, off(&out));
        }
    }
}

/// An expert whose hidden units lie in two parts gives what it gives in one piece.
#[test]
fn an_expert_in_two_parts() {
    const DIM: usize = 768;
    const FF: usize = 1280;
    let mut r = Rng(11);
    let mut lane = Lane::new(LaneConfig { threads: 3, spin_us: 50, dim: DIM, ff: FF, max_experts: 4, ..Default::default() }).unwrap();
    for (gu, d) in [(IQ1M, QuantFormat::IQ2XXS), (QuantFormat::IQ2XXS, IQ1M), (QuantFormat::IQ2XS, QuantFormat::IQ2XS)] {
        let all = Own { gate: r.blocks(gu, DIM * FF), up: r.blocks(gu, DIM * FF), down: r.blocks(d, DIM * FF), gu, d };
        for n in [256, 512, 1024] {
            let b = d.block_bytes();
            let columns = |from: usize, to: usize| -> Vec<u8> {
                all.down.chunks_exact(FF / 256 * b).flat_map(|row| &row[from / 256 * b..to / 256 * b]).copied().collect()
            };
            let at = gu.row_bytes(DIM).unwrap() * n;
            let first = Own { gate: all.gate[..at].to_vec(), up: all.up[..at].to_vec(), down: columns(0, n), gu, d };
            let rest = Own { gate: all.gate[at..].to_vec(), up: all.up[at..].to_vec(), down: columns(n, FF), gu, d };
            for rows in [1, 3, 8] {
                let x = r.values(rows * DIM);
                let w: Vec<f32> = (0..rows).map(|t| [0.7, 0.0, 0.25][t % 3]).collect();
                for arith in [Arith::Exact, Arith::Q8, Arith::Fine] {
                    let (mut one, mut two) = (vec![0.0; x.len()], vec![0.0; x.len()]);
                    lane.run(&x, &[Pick::new(all.view(), &w), Pick::new(all.view(), &w[..1])], arith, &mut one).unwrap();
                    lane.run(&x, &[Pick::split(first.view(), rest.view(), &w), Pick::new(all.view(), &w[..1])], arith, &mut two).unwrap();
                    let (err, _) = rel(&two, &one);
                    assert!(err < 2e-6, "{gu} / {d}, cut at {n}, {rows} rows, {arith:?}: {err:.2e}");
                    lane.run(&x, &[Pick::cut(all.view(), n, &w), Pick::new(all.view(), &w[..1])], arith, &mut one).unwrap();
                    assert!(one.iter().zip(&two).all(|(a, b)| a.to_bits() == b.to_bits()), "{gu} / {d}, cut at {n}, {rows} rows, {arith:?}: other bits");
                }
            }
            let mut out = vec![0.0; DIM];
            let x = r.values(DIM);
            let halves = Pick::split(first.view(), rest.view(), &[1.0]);
            for bad in [Pick::new(first.view(), &[1.0]), Pick::split(first.view(), first.view(), &[1.0]), Pick::split(rest.view(), all.view(), &[1.0]), Pick::cut(all.view(), 100, &[1.0]), Pick::cut(all.view(), FF, &[1.0]), Pick { cut: 256, ..halves }] {
                assert!(lane.run(&x, &[bad], Arith::Exact, &mut out).is_err());
            }
        }
    }
}

#[test]
fn bad_calls_are_refused() {
    let mut r = Rng(3);
    let ex = small_experts(&mut r);
    let mut l = small(2, Isa::detect(), 10);
    let mut out = vec![0.0; 768];
    let x = r.values(768);
    let ok = Pick::new(ex[0].view(), &[1.0]);
    let mut short = ok;
    short.expert.down = &short.expert.down[1..];
    let mut other = ok;
    other.expert.down_fmt = QuantFormat::Q8_0;
    assert!(l.run(&x, &[short], Arith::Exact, &mut out).is_err());
    assert!(l.run(&x, &[other], Arith::Exact, &mut out).is_err());
    assert!(l.run(&x, &[ok; 13], Arith::Exact, &mut out).is_err());
    assert!(l.run(&x[1..], &[ok], Arith::Exact, &mut out[1..]).is_err());
    assert!(l.run(&[], &[ok], Arith::Exact, &mut []).is_err());
    assert!(l.run(&x, &[ok], Arith::Exact, &mut out[1..]).is_err());
    assert!(Lane::new(LaneConfig { dim: 100, ..Default::default() }).is_err());
    l.run(&x, &[ok], Arith::Exact, &mut out).unwrap();
    assert!(out.iter().any(|&v| v != 0.0));
    l.run(&x, &[], Arith::Exact, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 0.0));
}

/// 10,000 calls of random size on lanes of random thread count and spin time: some waited for, some dropped at once or
/// after a moment, some with work on the caller. Every waited result equals the one-thread result bit for bit.
#[test]
fn stress() {
    let mut r = Rng(0xDEAD_BEEF);
    let ex = small_experts(&mut r);
    let mut one = small(1, Isa::detect(), 0);
    let cases: Vec<_> = (0..40)
        .map(|i| {
            let rows = 1 + r.below(8);
            let x = r.values(rows * 768);
            let picks = random_picks(&mut r, &ex, rows);
            let arith = [Arith::Exact, Arith::Q8, Arith::Fine][i % 3];
            let mut out = vec![0.0; x.len()];
            one.run(&x, &picks, arith, &mut out).unwrap();
            (x, picks, arith, out)
        })
        .collect();
    let (mut calls, mut dropped) = (0, 0);
    while calls < 10_000 {
        let spin = [0, 0, 5, 50, 500][r.below(5)];
        let mut l = small(1 + r.below(24), Isa::detect(), spin);
        for _ in 0..100 {
            calls += 1;
            let (x, picks, arith, want) = &cases[r.below(cases.len())];
            // the threads fetch some weights ahead: those of this call or others, or of an expert that is gone by then
            match r.below(6) {
                0 => picks.iter().for_each(|p| l.ahead(p)),
                1 => (0..r.below(12)).for_each(|_| l.ahead(&Pick::new(ex[r.below(ex.len())].view(), &[1.0]))),
                2 => {
                    let gone = Own { gate: vec![1; 1 << 20], up: vec![1; 1 << 20], down: vec![1; 1 << 20], gu: IQ1M, d: IQ1M };
                    l.ahead(&Pick::split(gone.view(), gone.view(), &[1.0]));
                }
                _ => {}
            }
            // SAFETY: the experts outlive the loop and no ticket is leaked.
            let mut t = unsafe { l.start(x, picks, *arith).unwrap() };
            match r.below(8) {
                0 => {
                    dropped += 1;
                    continue;
                }
                1 => {
                    dropped += 1;
                    (0..r.below(3000)).for_each(|_| std::hint::spin_loop());
                    continue;
                }
                2 => (0..r.below(20_000)).for_each(|_| std::hint::spin_loop()),
                3 => {
                    // threads past their spin time, so that the next call has to wake them
                    t.wait();
                    std::thread::sleep(Duration::from_micros(100));
                }
                _ => {}
            }
            let got = t.wait();
            assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "call {calls}");
        }
    }
    println!("{calls} calls, {dropped} dropped early");
}

#[test]
fn par_for_runs_each_once() {
    let mut l = small(6, Isa::detect(), 20);
    for n in [0usize, 1, 5, 1000] {
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        l.par_for(n, |i| {
            hits[i].fetch_add(1, Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
    }
}

// ---------------------------------------------------------------- real weights and real inputs

/// The chat prompt "Name three colors of a rainbow, please." of ds-ref's golden test.
const IDS: [u32; 13] = [0, 128803, 3240, 2038, 11273, 294, 260, 60937, 14, 8033, 16, 128804, 128822];

/// (relative L2 error, largest error over the largest value)
fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut e, mut n, mut em, mut nm) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in a.iter().zip(b) {
        let d = a as f64 - b as f64;
        e += d * d;
        n += b as f64 * b as f64;
        em = em.max(d.abs());
        nm = nm.max((b as f64).abs());
    }
    ((e / n).sqrt(), em / nm)
}

/// Needs the model folder (`DSLANE_MODEL_DIR` or the default path), about 7 GB of RAM and 4 threads for some minutes:
/// `cargo test --release -p ds-lane real -- --ignored --nocapture`
#[test]
#[ignore]
fn real_experts() {
    use ds_ref::{mat, model, ops};
    let dir = std::env::var("DSLANE_MODEL_DIR").expect("set DSLANE_MODEL_DIR to the model's folder");
    let mut shards: Vec<_> = std::fs::read_dir(&dir).expect("model folder").map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().contains("-of-")).collect();
    shards.sort();
    mat::set_threads(4);
    let m = model::Model::load(&shards, Default::default(), &mut |_| {}).expect("load");
    let (dim, ff, lim) = (m.cfg.dim, m.cfg.ff, m.cfg.swiglu_limit);

    // the FFN input, picks and MoE output of every layer at the last 8 positions, from a whole forward pass
    let mut st = model::State::default();
    let traces: Vec<_> = IDS.iter().map(|&id| m.forward(&mut st, id, true).expect("forward").1).collect();
    let traces = &traces[IDS.len() - 8..];
    let ffn_in = |l: usize, p: usize| {
        let d = &traces[p].detail[l];
        ops::rms(&ops::hc_pre(&d.mid, &d.a_mix[..4], dim), &m.blocks[l].ffn_norm, m.cfg.eps)
    };
    let load = |l: usize, e: usize| {
        let b = &m.blocks[l];
        let rd = |t| {
            let r: &ds_gguf::TensorInfo = t;
            let mut v = vec![0u8; r.expert_len().unwrap() as usize];
            m.set.read_expert_into(r, e as u64, &mut v).unwrap();
            v
        };
        let f = |t: &ds_gguf::TensorInfo| QuantFormat::from_ggml_type(t.ty.id()).unwrap();
        Own { gate: rd(&b.exp_gate), up: rd(&b.exp_up), down: rd(&b.exp_down), gu: f(&b.exp_gate), d: f(&b.exp_down) }
    };

    // whole calls against ds-ref: picks of T positions, weights as routed
    let new = |threads| Lane::new(LaneConfig { threads, clamp: lim, dim, ff, ..Default::default() }).unwrap();
    let (mut lane, mut lane1) = (new(4), new(1));
    let (mut e_ref, mut m_ref, mut e_moe, mut e_q8, mut e_fine, mut calls) = (0.0f64, 0.0f64, 0.0f64, Vec::new(), Vec::new(), 0);
    for l in 0..m.cfg.n_layers {
        let xs: Vec<Vec<f32>> = (0..8).map(|p| ffn_in(l, p)).collect();
        let t = [1, 2, 3, 4, 8][l % 5];
        let mut ids: Vec<usize> = traces[..t].iter().flat_map(|tr| tr.route[l].0.clone()).collect();
        ids.sort();
        ids.dedup();
        let own: Vec<Own> = ids.iter().map(|&e| load(l, e)).collect();
        let picks: Vec<Pick> = ids
            .iter()
            .zip(&own)
            .map(|(&e, o)| {
                let w: Vec<f32> = traces[..t].iter().map(|tr| tr.route[l].0.iter().position(|&x| x == e).map_or(0.0, |i| tr.route[l].1[i])).collect();
                Pick::new(o.view(), &w)
            })
            .collect();
        let x: Vec<f32> = xs[..t].concat();
        let run = |lane: &mut Lane, a| {
            let mut out = vec![0.0f32; t * dim];
            lane.run(&x, &picks, a, &mut out).unwrap();
            out
        };
        let (got, q8, fine) = (run(&mut lane, Arith::Exact), run(&mut lane, Arith::Q8), run(&mut lane, Arith::Fine));
        assert!(got == run(&mut lane1, Arith::Exact) && q8 == run(&mut lane1, Arith::Q8) && fine == run(&mut lane1, Arith::Fine), "thread count changes layer {l}");
        calls += 1;
        for p in 0..t {
            let mat = |b: &[u8], fmt, k, rows| mat::Mat { fmt, k, rows, data: std::sync::Arc::new(b.to_vec()), off: 0 };
            let mut y = vec![0.0f64; dim];
            for (o, pk) in own.iter().zip(&picks).filter(|(_, pk)| pk.w[p] != 0.0) {
                let gu = mat::matvec_many(&[(&mat(&o.gate, o.gu, dim, ff), &xs[p]), (&mat(&o.up, o.gu, dim, ff), &xs[p])]);
                let h: Vec<f32> = gu[0].iter().zip(&gu[1]).map(|(&g, &u)| ops::swiglu(g, u, lim)).collect();
                for (y, v) in y.iter_mut().zip(mat::matvec(&mat(&o.down, o.d, ff, dim), &h)) {
                    *y += pk.w[p] as f64 * v as f64;
                }
            }
            let want: Vec<f32> = y.iter().map(|&v| v as f32).collect();
            let g = &got[p * dim..][..dim];
            let e = rel(g, &want);
            (e_ref, m_ref) = (e_ref.max(e.0), m_ref.max(e.1));
            e_q8.push((rel(&q8[p * dim..][..dim], &want).0, own[0].gu.name(), own[0].d.name()));
            e_fine.push(rel(&fine[p * dim..][..dim], &want).0);
            // and with the shared expert added: the MoE output of the forward pass itself
            let b = &m.blocks[l];
            let gu = mat::matvec_many(&[(&b.sh_gate, &xs[p]), (&b.sh_up, &xs[p])]);
            let h: Vec<f32> = gu[0].iter().zip(&gu[1]).map(|(&g, &u)| ops::swiglu(g, u, lim)).collect();
            let all: Vec<f32> = mat::matvec(&b.sh_down, &h).iter().zip(g).map(|(a, b)| a + b).collect();
            e_moe = e_moe.max(rel(&all, &traces[p].detail[l].moe_out).0);
        }
    }
    println!("{calls} calls, {} rows: exact vs ds-ref's experts: rel L2 {e_ref:.2e}, max/max {m_ref:.2e}; with the shared expert vs the pass's MoE output {e_moe:.2e}", e_q8.len());
    let mut kinds: Vec<_> = e_q8.iter().map(|e| (e.1, e.2)).collect();
    kinds.sort();
    kinds.dedup();
    for k in &kinds {
        let mut v: Vec<f64> = e_q8.iter().filter(|e| (e.1, e.2) == *k).map(|e| e.0).collect();
        v.sort_by(f64::total_cmp);
        println!("q8 rel L2 {}/{}: median {:.4}, max {:.4} ({} rows)", k.0, k.1, v[v.len() / 2], v[v.len() - 1], v.len());
    }
    e_fine.sort_by(f64::total_cmp);
    let (mid, most) = (e_fine[e_fine.len() / 2], e_fine[e_fine.len() - 1]);
    println!("16 bits: rel L2 median {mid:.1e}, max {most:.1e}");
    assert_eq!(kinds.len(), 8);
    assert!(e_ref < 1e-5 && m_ref < 1e-5 && e_moe < 1e-5 && most < 2e-4);

    // every row of 200 experts (5 a layer) against ds-quant: 8 real inputs, T = 1, 2, 3, 4 and 4 + 4
    let chosen: Vec<usize> = (0..m.cfg.n_layers)
        .flat_map(|l| {
            let mut ids: Vec<usize> = Vec::new();
            for e in traces.iter().flat_map(|t| &t.route[l].0) {
                if !ids.contains(&(*e as usize)) {
                    ids.push(*e as usize);
                }
            }
            assert!(ids.len() >= 5);
            ids.into_iter().take(5)
        })
        .collect();
    assert_eq!(chosen.len(), 200);
    let jobs = Mutex::new((0..200usize).collect::<Vec<_>>());
    let res = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let Some(j) = jobs.lock().unwrap().pop() else { break };
                let l = j / 5;
                let e = chosen[j];
                let o = load(l, e);
                let xs: Vec<OwnAct> = (0..8).map(|p| OwnAct::new(&ffn_in(l, p))).collect();
                let hs: Vec<OwnAct> = xs
                    .iter()
                    .map(|x| {
                        let f = row_fns(o.gu, Arith::Exact, Isa::Scalar).unwrap();
                        let rb = o.gu.row_bytes(dim).unwrap();
                        let dot = |w: &[u8]| {
                            let mut v = 0.0f32;
                            // SAFETY: one activation, one whole row.
                            unsafe { f[0](w.as_ptr(), dim / 256, &x.act(), &mut v) };
                            v
                        };
                        let h: Vec<f32> = o.gate.chunks(rb).zip(o.up.chunks(rb)).map(|(g, u)| swiglu(dot(g), dot(u), lim)).collect();
                        OwnAct::new(&h)
                    })
                    .collect();
                let isa = Isa::detect();
                let w = worst(o.gu, Arith::Exact, isa, &o.gate, dim, &xs).max(worst(o.gu, Arith::Exact, isa, &o.up, dim, &xs));
                let w = w.max(worst(o.d, Arith::Exact, isa, &o.down, ff, &hs));
                res.lock().unwrap().push((w, l, e, o.gu, o.d));
            });
        }
    });
    let res = res.into_inner().unwrap();
    let top = res.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    println!("{} experts x {} rows x 14 kernel results: worst |error| / sum|w x| = {:.2e} (layer {} expert {} {}/{})", res.len(), 2 * ff + dim, top.0, top.1, top.2, top.3, top.4);
    assert!(res.len() == 200 && top.0 < 2e-5);
}
