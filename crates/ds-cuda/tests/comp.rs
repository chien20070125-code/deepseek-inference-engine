//! the compressor / indexer kernels (kernels/comp.cu) against the CPU reference's own functions (ds_ref::ops, ds_ref::mat),
//! on random weights and inputs. No model needed; GPU tests: run them with nothing else on the GPU.
//!
//! `RefLayer::step` follows ds-ref model.rs attention() / indexer() line by line, with the state of one layer. The sizes that a
//! real prompt cannot reach on the CPU (top-k 512 of more than 16,384 rows, 2048 candidate blocks of 8) are tested here; the
//! real weights and the whole layer are tested in tests/comp_layer.rs.

use ds_cuda::comp::{matvec, select, CandRole, CompCfg, CompGpu, CompVal, KvSource, Selection, KEY, ROW};
use ds_cuda::layer::{Row, Tensor};
use ds_cuda::DevBuf;
use ds_ref::ops;

const EPS: f32 = 1e-6;
const NQ: usize = 4096;

/// splitmix64
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * s).collect()
    }
    /// values that BF16 represents exactly
    fn bf16(&mut self, n: usize, s: f32) -> Vec<f32> {
        self.vec(n, s).into_iter().map(ops::bf16_round).collect()
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn ref_matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).map(|r| ds_ref::mat::dot(r, x) as f32).collect()
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn matvec_is_the_reference_product_bit_for_bit() {
    let mut r = Rng(1);
    for (rows, k) in [(512, 5120), (128, 512), (4096, 1280), (32, 5120), (9, 64)] {
        for fmt in [30u32, 0] {
            for t in [1, 2] {
                let w = if fmt == 30 { r.bf16(rows * k, 0.02) } else { r.vec(rows * k, 0.02) };
                let x = r.vec(t * k, 1.0);
                let y = matvec(fmt, &if fmt == 30 { bf16_bytes(&w) } else { f32_bytes(&w) }, rows, k, &x).unwrap();
                for i in 0..t {
                    assert_eq!(bits(&y[i * rows..(i + 1) * rows]), bits(&ref_matvec(&w, &x[i * k..(i + 1) * k])), "{rows} x {k}, format {fmt}, row {i} of {t}");
                }
            }
        }
    }
}

fn check_select(lists: &[(Vec<f32>, usize)], what: &str) {
    let l: Vec<(&[f32], usize)> = lists.iter().map(|(v, k)| (v.as_slice(), *k)).collect();
    for fast in [false, true] {
        for (j, ((idx, flag), (v, k))) in select(&l, fast).unwrap().iter().zip(lists).enumerate() {
            let want = ops::topk_sorted(v, *k);
            let got: Vec<usize> = idx.iter().map(|&i| i as usize).collect();
            assert_eq!(got, want, "{what}: list {j}, n = {}, k = {k}, fast {fast}", v.len());
            let fl: Vec<usize> = flag.iter().enumerate().filter(|(_, &f)| f == 1).map(|(i, _)| i).collect();
            assert!(fl == want && flag.iter().all(|&f| f <= 1), "{what}: flags of list {j}, n = {}, k = {k}, fast {fast}", v.len());
        }
    }
}

#[test]
fn select_is_topk_sorted() {
    let mut r = Rng(2);
    // sizes around the chunk (1024) and warp borders, k from 1 to more than n
    for n in [1usize, 2, 31, 33, 255, 257, 1023, 1024, 1025, 2047, 2049, 5000, 16_385, 40_000] {
        for k in [1usize, 2, 24, 511, 512, 2048] {
            let plain = r.vec(n, 3.0);
            // many ties, some across the k-th place: the lower index must win; +0 and -0 are equal
            let ties: Vec<f32> = (0..n).map(|_| [(r.next() % 7) as f32 - 3.0, -0.0][(r.next() % 5 == 0) as usize]).collect();
            // rows outside candidate blocks (-inf) and NaN are never chosen
            let holes: Vec<f32> = (0..n).map(|_| match r.next() % 4 { 0 => f32::NEG_INFINITY, 1 => f32::NAN, _ => r.normal() }).collect();
            let equal = vec![0.25f32; n];
            check_select(&[(plain, k), (ties, k), (holes, k), (equal, k)], "random");
        }
    }
    // more than one block holds: the groups' largest values decide first which ones to look at
    for n in [20_479usize, 20_480, 20_481, 20_513, 65_537, 300_000] {
        for k in [1usize, 512, 513, 2048] {
            let plain = r.vec(n, 3.0);
            let ties: Vec<f32> = (0..n).map(|_| (r.next() % 40) as f32).collect();
            let few_ties: Vec<f32> = (0..n).map(|_| (r.next() % 9000) as f32 - 4000.0).collect();
            let holes: Vec<f32> = (0..n).map(|_| match r.next() % 64 { 0 => r.normal(), 1 => f32::NAN, _ => f32::NEG_INFINITY }).collect();
            check_select(&[(plain, k), (ties, k), (few_ties, k), (holes, k)], "long");
            let rising: Vec<f32> = (0..n).map(|i| i as f32 - 100.0).collect();
            let falling: Vec<f32> = (0..n).map(|i| -(i as f32) * 1e-3).collect();
            let mut lone = vec![f32::NEG_INFINITY; n];
            (0..k / 2).for_each(|i| lone[i * 7] = -1.0 - i as f32);
            let mut far = r.vec(n, 1e-6);
            far[n / 2] = 1e30;
            check_select(&[(rising, k), (falling, k), (lone, k), (far, k)], "long, in order");
        }
    }
    let odd = vec![f32::INFINITY, f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45, -1e-45, 0.0, -0.0, f32::NEG_INFINITY, f32::NAN];
    for k in 1..=10 {
        check_select(&[(odd.clone(), k), (vec![f32::NEG_INFINITY; 3000], k), (vec![f32::NAN; 5], k)], "special values");
    }
    // exactly k candidates among rows that cannot be chosen
    let few: Vec<f32> = (0..5000).map(|i| if i % 50 == 7 { i as f32 } else { f32::NEG_INFINITY }).collect();
    check_select(&[(few.clone(), 100), (few.clone(), 99), (few, 101)], "few candidates");
}

/// One layer of the reference: weights as f32, state, and the step of ds-ref for one token.
struct RefLayer {
    cfg: CompCfg,
    w: std::collections::HashMap<&'static str, Vec<f32>>,
    ins: Vec<(Vec<f32>, Vec<f32>)>,
    rows: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
}
#[derive(Default)]
struct RefOut {
    ckr: Vec<f32>,
    cgr: Vec<f32>,
    latent: Option<Vec<f32>>,
    iq: Vec<f32>,
    iw: Vec<f64>,
    score: Vec<f32>,
    pick: Vec<usize>,
    cand: Option<Vec<bool>>,
}

const TENSORS: [(&str, usize); 7] = [
    ("attn_compressor_kv.weight", ROW * 5120),
    ("attn_compressor_gate.weight", ROW * 5120),
    ("attn_compressor_norm.weight", ROW),
    ("indexer.attn_k.weight", KEY * ROW),
    ("indexer.k_norm.weight", KEY),
    ("indexer.attn_q_b.weight", NQ * 1280),
    ("indexer.proj.weight", 32 * 5120),
];

impl RefLayer {
    fn new(cfg: CompCfg, r: &mut Rng) -> RefLayer {
        let mut w = std::collections::HashMap::new();
        for (name, n) in TENSORS {
            // the gate products get a larger spread, so the softmax over the group is not flat
            let v = if name.ends_with("norm.weight") { r.vec(n, 0.2).into_iter().map(|x| x + 1.0).collect() } else { r.bf16(n, if name.contains("gate") { 0.03 } else { 0.014 }) };
            w.insert(name, v);
        }
        RefLayer { cfg, w, ins: Vec::new(), rows: Vec::new(), keys: Vec::new() }
    }
    fn gpu(&self, store: &std::sync::Arc<KvSource>, sel: &std::sync::Arc<Selection>) -> CompGpu {
        CompGpu::new(&self.cfg, store.clone(), sel.clone(), &mut |n| {
            Ok(self.w.get(n).map(|v| if n.ends_with("norm.weight") { Tensor { fmt: 0, bytes: f32_bytes(v) } } else { Tensor { fmt: 30, bytes: bf16_bytes(v) } }))
        })
        .unwrap()
    }
    /// ds-ref attention(), "compressor at the KV source" and indexer(), for the token at `p`; `cand_in`: the mask of the source.
    fn step(&mut self, x: &[f32], qr: &[f32], p: usize, cand_in: Option<&Vec<bool>>) -> RefOut {
        let c = &self.cfg;
        let (ratio, f) = (c.ratio, &c.freqs);
        let mut o = RefOut::default();
        if c.is_source {
            o.ckr = ref_matvec(&self.w["attn_compressor_kv.weight"], x);
            o.cgr = if ratio > 1 { ref_matvec(&self.w["attn_compressor_gate.weight"], x) } else { Vec::new() };
            self.ins.push((o.ckr.clone(), o.cgr.clone()));
            let norm = &self.w["attn_compressor_norm.weight"];
            if ratio == 1 {
                o.latent = Some(ops::rms(&o.ckr, norm, c.eps));
            } else if (p + 1) % ratio == 0 {
                let grp = &self.ins[p + 1 - ratio..p + 1];
                let lat: Vec<f32> = (0..ROW)
                    .map(|e| {
                        let m = grp.iter().map(|s| s.1[e]).fold(f32::NEG_INFINITY, f32::max);
                        let ws: Vec<f64> = grp.iter().map(|s| ((s.1[e] - m) as f64).exp()).collect();
                        let den: f64 = ws.iter().sum();
                        grp.iter().zip(&ws).map(|(s, w)| s.0[e] as f64 * (w / den)).sum::<f64>() as f32
                    })
                    .collect();
                o.latent = Some(ops::rms(&lat, norm, c.eps));
            }
            if let Some(lat) = &o.latent {
                let g = p / ratio;
                let mut k = ops::rms(&ref_matvec(&self.w["indexer.attn_k.weight"], lat), &self.w["indexer.k_norm.weight"], c.eps);
                ops::rope_tail(&mut k, f, g * ratio, false);
                ops::fp4_round_pow2(&mut k);
                self.keys.push(k);
                let mut row = lat.clone();
                ops::rope_tail(&mut row, f, g * ratio, false);
                ops::fp4_round_e4m3(&mut row);
                self.rows.push(row);
            }
        }
        let n = (p + 1) / ratio;
        if n == 0 {
            return o;
        }
        let nb = n.div_ceil(c.cand_block);
        let need_cand = c.cand == CandRole::Make && nb > c.cand_blocks;
        let restrict = c.cand == CandRole::Use && cand_in.is_some();
        if n <= c.topk && !restrict && !need_cand {
            o.pick = (0..n).collect();
            return o;
        }
        o.iq = ref_matvec(&self.w["indexer.attn_q_b.weight"], qr);
        for h in 0..32 {
            ops::rope_tail(&mut o.iq[h * KEY..(h + 1) * KEY], f, p, false);
        }
        ops::fp4_round_pow2(&mut o.iq);
        let scale = 1.0 / ((KEY as f64).sqrt() * 32f64.sqrt());
        o.iw = ref_matvec(&self.w["indexer.proj.weight"], x).iter().map(|&v| v as f64 * scale).collect();
        o.score = self.keys[..n]
            .iter()
            .map(|k| (0..32).map(|h| (0..KEY).map(|e| o.iq[h * KEY + e] as f64 * k[e] as f64).sum::<f64>().max(0.0) * o.iw[h]).sum::<f64>() as f32)
            .collect();
        if need_cand {
            o.cand = Some(ops::candidate_rows(&o.score, n, c.cand_blocks, c.cand_block));
        } else if let (true, Some(m)) = (restrict, cand_in) {
            o.score.iter_mut().zip(m).filter(|x| !x.1).for_each(|x| *x.0 = f32::NEG_INFINITY);
        }
        o.pick = ops::topk_sorted(&o.score, c.topk.min(n));
        o
    }
}

fn freqs() -> Vec<f32> {
    ops::rope_freqs(64, 65536, 10000.0, 16.0, 32.0, 1.0)
}
fn cfg(ratio: usize, cand: CandRole, topk: usize, cand_blocks: usize) -> CompCfg {
    CompCfg { eps: EPS, ratio, is_source: cand != CandRole::Use, is_index: true, cand, topk, cand_blocks, cand_block: 8, freqs: freqs() }
}
/// Largest |a - b| relative to the largest |b|.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let m = b.iter().filter(|v| v.is_finite()).fold(1e-30f64, |m, v| m.max(v.abs() as f64));
    a.iter().zip(b).fold(0.0f64, |e, (x, y)| if x == y { e } else if x.is_finite() && y.is_finite() { e.max((*x as f64 - *y as f64).abs() / m) } else { f64::INFINITY })
}

fn compare(g: &CompGpu, i: usize, p: usize, fast: bool, o: &RefOut, what: &str) {
    let c = |v: CompVal, r: &[f32]| rel(&g.read(v, i, r.len()).unwrap(), r);
    // the fast kernels add up the products with x in another order
    let same = |v: CompVal, r: &[f32], name: &str| match fast {
        true => assert!(c(v, r) <= 1e-6, "{what}: {name} {:.2e}", c(v, r)),
        false => assert_eq!(bits(&g.read(v, i, r.len()).unwrap()), bits(r), "{what}: {name}"),
    };
    if g.is_source() {
        same(CompVal::Ckr, &o.ckr, "compressor kv product");
        same(CompVal::Cgr, &o.cgr, "compressor gate product");
        if let Some(l) = &o.latent {
            assert!(c(CompVal::Lat, l) <= 1e-6, "{what}: latent {:.2e}", c(CompVal::Lat, l));
        }
    }
    if !o.score.is_empty() {
        assert_eq!(g.read(CompVal::Iq, i, NQ).unwrap(), o.iq, "{what}: index query");
        let iw: Vec<f32> = o.iw.iter().map(|&v| v as f32).collect();
        same(CompVal::Iw, &iw, "index weights");
        let off = rel(&g.scores(i, p, fast).unwrap(), &o.score);
        assert!(off <= 1e-6, "{what}: score {off:.2e}");
    }
    let pick: Vec<usize> = g.selection().rows(i).unwrap().iter().map(|&v| v as usize).collect();
    assert_eq!(pick, o.pick, "{what}: chosen rows");
    if let Some(m) = &o.cand {
        let nb = m.len().div_ceil(8);
        let want: Vec<u8> = (0..nb).map(|b| m[b * 8] as u8).collect();
        assert_eq!(g.selection().cand(i, nb).unwrap(), want, "{what}: candidate blocks");
        if fast {
            let list: Vec<i32> = (0..nb).filter(|&b| want[b] == 1).map(|b| b as i32).collect();
            assert_eq!(g.selection().blocks(i).unwrap(), list, "{what}: list of the candidate blocks");
        }
    }
}

/// `t` rows from position `p` on.
fn step(g: &CompGpu, x: &DevBuf, qr: &DevBuf, t: usize, p: usize, fast: bool) {
    g.step_rows(x, qr, &Row::run(p, t)[..t], fast).unwrap();
}

/// A whole short prompt from position 0: compressor, keys, scores, choice, for ratio 1, 2 and 3, one, two, five and eight rows per call,
/// both parities of the two-row calls. Small top-k and few candidate blocks, so every path runs.
#[test]
fn chain_from_position_0_matches_the_reference() {
    let np = 61;
    for (ratio, cand) in [(1, CandRole::Make), (2, CandRole::None), (3, CandRole::None)] {
        let mut r = Rng(10 + ratio as u64);
        let mut a = RefLayer::new(cfg(ratio, cand, 7, 3), &mut r);
        // a later index source that uses the first one's keys, rows and candidate blocks (as layers 24, 28, 32, 36 use 20)
        let mut b = RefLayer::new(cfg(ratio, if ratio == 1 { CandRole::Use } else { CandRole::None }, 7, 3), &mut r);
        b.cfg.is_source = false;
        let xs: Vec<[Vec<f32>; 4]> = (0..np).map(|_| [r.vec(5120, 1.0), r.vec(1280, 1.0), r.vec(5120, 1.0), r.vec(1280, 1.0)]).collect();
        let outs: Vec<(RefOut, RefOut)> = (0..np)
            .map(|p| {
                let oa = a.step(&xs[p][0], &xs[p][1], p, None);
                b.keys = a.keys.clone();
                let ob = b.step(&xs[p][2], &xs[p][3], p, oa.cand.as_ref());
                (oa, ob)
            })
            .collect();
        let max_rows = np / ratio;
        for (t, start, fast) in [(1, 0), (2, 0), (2, 1), (5, 0), (8, 0)].into_iter().flat_map(|(t, s)| [(t, s, false), (t, s, true)]) {
            let (store, sel) = (KvSource::new(max_rows).unwrap(), Selection::new(max_rows.div_ceil(8)).unwrap());
            let (ga, gb) = (a.gpu(&store, &sel), b.gpu(&store, &sel));
            let mut p = 0;
            while p < np {
                let tt = if p < start { 1 } else { t.min(np - p) };
                let cat = |j: usize| DevBuf::from_slice(&xs[p..p + tt].iter().flat_map(|x| x[j].iter().copied()).collect::<Vec<f32>>()).unwrap();
                ga.poison_values().unwrap();
                gb.poison_values().unwrap();
                sel.reset().unwrap();
                step(&ga, &cat(0), &cat(1), tt, p, fast);
                (0..tt).for_each(|i| compare(&ga, i, p + i, fast, &outs[p + i].0, &format!("ratio {ratio}, T {t} from {start}, fast {fast}, source layer, position {}", p + i)));
                step(&gb, &cat(2), &cat(3), tt, p, fast);
                (0..tt).for_each(|i| compare(&gb, i, p + i, fast, &outs[p + i].1, &format!("ratio {ratio}, T {t} from {start}, fast {fast}, later layer, position {}", p + i)));
                p += tt;
            }
            let flat = |v: &Vec<Vec<f32>>| v.concat();
            assert_eq!(store.rows(max_rows).unwrap(), flat(&a.rows), "ratio {ratio}, T {t} from {start}, fast {fast}: compressed rows");
            assert_eq!(store.keys(max_rows).unwrap(), flat(&a.keys), "ratio {ratio}, T {t} from {start}, fast {fast}: index keys");
        }
    }
}

/// The model's own sizes (top-k 512, 2048 candidate blocks of 8 rows) with more than 16,384 rows, which no CPU prompt reaches:
/// layer 20's role (scores, candidate blocks) and a later index source's role (restricted scores), T = 1 and 2; plus one position
/// below the candidate threshold, and 30 identical runs.
#[test]
fn real_sizes_candidate_blocks_and_30_identical_runs() {
    let mut r = Rng(77);
    let n_hist = 18_001;
    let mut a = RefLayer::new(cfg(1, CandRole::Make, 512, 2048), &mut r);
    let mut b = RefLayer::new(cfg(1, CandRole::Use, 512, 2048), &mut r);
    // history: random FP4 keys (a few distinct ones repeated, so equal scores occur) in the reference and on the GPU
    let base: Vec<Vec<f32>> = (0..6000).map(|_| { let mut k = r.vec(KEY, 1.0); ops::fp4_round_pow2(&mut k); k }).collect();
    let hist: Vec<Vec<f32>> = (0..n_hist).map(|i| if i < 6000 { base[i].clone() } else { base[(r.next() % 6000) as usize].clone() }).collect();
    let (store, sel) = (KvSource::new(n_hist + 2).unwrap(), Selection::new((n_hist + 2).div_ceil(8)).unwrap());
    let (ga, gb) = (a.gpu(&store, &sel), b.gpu(&store, &sel));
    for p0 in [16_000usize, 16_383, n_hist] {
        a.keys = hist[..p0].to_vec();
        a.rows = vec![Vec::new(); p0];
        a.ins = vec![(Vec::new(), Vec::new()); p0];
        store.reset().unwrap();
        store.put_keys(0, &a.keys.concat()).unwrap();
        let xs: Vec<[Vec<f32>; 4]> = (0..2).map(|_| [r.vec(5120, 1.0), r.vec(1280, 1.0), r.vec(5120, 1.0), r.vec(1280, 1.0)]).collect();
        let outs: Vec<(RefOut, RefOut)> = (0..2)
            .map(|i| {
                let oa = a.step(&xs[i][0], &xs[i][1], p0 + i, None);
                b.keys = a.keys.clone();
                let ob = b.step(&xs[i][2], &xs[i][3], p0 + i, oa.cand.as_ref());
                (oa, ob)
            })
            .collect();
        assert_eq!(outs[1].0.cand.is_some(), p0 + 2 > 16_384, "the reference's candidate path at position {}", p0 + 1);
        for (t, fast) in [(1, false), (2, false), (1, true), (2, true)] {
            let cat = |j: usize| DevBuf::from_slice(&xs[..t].iter().flat_map(|x| x[j].iter().copied()).collect::<Vec<f32>>()).unwrap();
            let (xa, qa, xb, qb) = (cat(0), cat(1), cat(2), cat(3));
            let mut first: Option<Vec<Vec<u32>>> = None;
            for run in 0..30 {
                [&ga, &gb].iter().for_each(|g| g.poison_values().unwrap());
                sel.reset().unwrap();
                step(&ga, &xa, &qa, t, p0, fast);
                let mut snap = Vec::new();
                let mut take = |g: &CompGpu| {
                    for i in 0..t {
                        snap.push(bits(&g.read(CompVal::Lat, i, if g.is_source() { ROW } else { 0 }).unwrap()));
                        snap.push(bits(&g.read(CompVal::Iq, i, NQ).unwrap()));
                        snap.push(bits(&g.read(CompVal::Iw, i, 32).unwrap()));
                        snap.push(bits(&g.scores(i, p0 + i, fast).unwrap()));
                        snap.push(g.selection().rows(i).unwrap().iter().map(|&v| v as u32).collect());
                        snap.push(g.selection().cand(i, (p0 + i + 1).div_ceil(8)).unwrap().iter().map(|&v| v as u32).collect());
                    }
                };
                take(&ga);
                if run == 0 {
                    (0..t).for_each(|i| compare(&ga, i, p0 + i, fast, &outs[i].0, &format!("real sizes, T {t}, fast {fast}, candidate source, position {}", p0 + i)));
                }
                step(&gb, &xb, &qb, t, p0, fast);
                take(&gb);
                if run == 0 {
                    (0..t).for_each(|i| compare(&gb, i, p0 + i, fast, &outs[i].1, &format!("real sizes, T {t}, fast {fast}, later source, position {}", p0 + i)));
                }
                snap.push(bits(&store.rows(p0 + t).unwrap()[p0 * ROW..]));
                snap.push(bits(&store.keys(p0 + t).unwrap()[p0 * KEY..]));
                match &first {
                    None => first = Some(snap),
                    Some(f) => assert!(*f == snap, "run {run} differs from the first run (T {t}, fast {fast}, p0 {p0})"),
                }
            }
        }
    }
}

/// The attention must not get rows that nobody computed: wrong inputs are refused, not silently accepted.
#[test]
fn bad_calls_are_refused() {
    let mut r = Rng(5);
    let a = RefLayer::new(cfg(2, CandRole::None, 7, 3), &mut r);
    let (store, sel) = (KvSource::new(4).unwrap(), Selection::new(1).unwrap());
    let g = a.gpu(&store, &sel);
    let (x, q) = (DevBuf::from_slice(&r.vec(2 * 5120, 1.0)).unwrap(), DevBuf::from_slice(&r.vec(2 * 1280, 1.0)).unwrap());
    assert!(g.step(&x, &q, 1, 7).is_ok());
    assert!(g.step(&x, &q, 2, 8).is_err(), "row 5 of a store of 4");
    assert!(sel.rows(1).is_err(), "a list nobody wrote");
    let mut c = cfg(2, CandRole::None, 513, 3);
    assert!(CompGpu::new(&c, store.clone(), sel.clone(), &mut |_| Ok(None)).is_err(), "missing tensors");
    c.topk = 513;
    let big = RefLayer { cfg: c, w: a.w.clone(), ins: Vec::new(), rows: Vec::new(), keys: Vec::new() }.gpu(&store, &sel);
    assert!(big.step(&x, &q, 1, 0).is_err(), "top-k over 512");
}

/// Random index keys for compressed rows 0 .. n of the seat whose rows begin at `at`.
fn random_keys(store: &KvSource, at: usize, n: usize, seed: u64) {
    const PART: usize = 8192;
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let made: Vec<_> = (0..16)
            .map(|w| {
                s.spawn(move || {
                    let one = |i: usize| {
                        let mut r = Rng(seed + i as u64);
                        (0..PART.min(n - i * PART)).flat_map(|_| { let mut k = r.vec(KEY, 1.0); ops::fp4_round_pow2(&mut k); k }).collect::<Vec<f32>>()
                    };
                    (w..n.div_ceil(PART)).step_by(16).map(|i| (i, one(i))).collect::<Vec<_>>()
                })
            })
            .collect();
        let mut v: Vec<_> = made.into_iter().flat_map(|h| h.join().unwrap()).collect();
        v.sort_by_key(|p| p.0);
        v.into_iter().map(|p| p.1).collect()
    });
    parts.iter().enumerate().for_each(|(i, p)| store.put_keys(at + i * PART, p).unwrap());
}

/// Behind long contexts, where the CPU reference takes too long: the fast step chooses what the simple one does, whose kernels are others all the way, for
/// rows of one and of two conversations of different lengths in a window.
#[test]
fn long_contexts_choose_as_the_simple_step_does() {
    let mut r = Rng(9);
    let rows = 400_016usize;
    for (ratio, cand) in [(2, CandRole::None), (1, CandRole::Make)] {
        let a = RefLayer::new(cfg(ratio, cand, 512, 2048), &mut r);
        let (store, sel) = (KvSource::with_seats(rows, 2).unwrap(), Selection::new(rows.div_ceil(8)).unwrap());
        random_keys(&store, 0, rows, 1000);
        random_keys(&store, rows, rows, 2000);
        let g = a.gpu(&store, &sel);
        let (x, qr) = (DevBuf::from_slice(&r.vec(8 * 5120, 1.0)).unwrap(), DevBuf::from_slice(&r.vec(8 * 1280, 1.0)).unwrap());
        // compressed rows of the conversation in seat 0 and in seat 1, rows of the window for each
        let windows = [(400_000, 0, 1, 0), (400_000, 0, 8, 0), (20_480, 0, 3, 0), (20_490, 0, 2, 0), (163_840, 0, 2, 0), (163_850, 0, 4, 0), (300_001, 90, 3, 2), (100, 262_144, 1, 4), (65_536, 399_990, 2, 6), (510, 20_481, 4, 4)];
        let (mut other, mut all) = (0usize, 0usize);
        for (n0, n1, t0, t1) in windows {
            let runs: Vec<(usize, usize, usize)> = [(0, n0 * ratio, t0), (1, n1 * ratio, t1)].into_iter().filter(|x| x.2 > 0).collect();
            let (w, t) = (Row::seats(&runs).unwrap(), t0 + t1);
            let run = |fast: bool| {
                g.poison_values().unwrap();
                sel.reset().unwrap();
                g.step_rows(&x, &qr, &w[..t], fast).unwrap();
                (0..t)
                    .map(|i| {
                        let n = (w[i].pos as usize + 1) / ratio;
                        let nb = if cand == CandRole::Make && n.div_ceil(8) > 2048 { n.div_ceil(8) } else { 0 };
                        let score = if n > 512 { g.scores(i, w[i].pos as usize, fast).unwrap() } else { Vec::new() };
                        let list = if fast && nb > 0 { sel.blocks(i).unwrap() } else { Vec::new() };
                        (sel.rows(i).unwrap().to_vec(), sel.cand(i, nb).unwrap(), list, score)
                    })
                    .collect::<Vec<_>>()
            };
            for (i, (f, s)) in run(true).iter().zip(&run(false)).enumerate() {
                let what = format!("ratio {ratio}, {n0} and {n1} compressed rows, row {i} of {t0} + {t1}");
                assert_eq!(f.0, s.0, "{what}: chosen rows");
                assert_eq!(f.1, s.1, "{what}: candidate blocks");
                if !f.1.is_empty() {
                    let list: Vec<i32> = (0..f.1.len()).filter(|&b| f.1[b] == 1).map(|b| b as i32).collect();
                    assert_eq!(f.2, list, "{what}: list of the candidate blocks");
                    assert_eq!(list.len(), 2048, "{what}: number of candidate blocks");
                }
                assert!(rel(&f.3, &s.3) <= 1e-6, "{what}: scores {:.2e}", rel(&f.3, &s.3));
                other += f.3.iter().zip(&s.3).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                all += f.3.len();
            }
        }
        println!("ratio {ratio}: {other} of {all} scores differ in a last bit");
    }
}

/// Time of the fast step of the sources that score every compressed row, behind long contexts (us, the least and the median of 80, with the wait for the end and
/// the scratch memory). DSRS_TOKENS: other lengths.
#[test]
#[ignore = "times; run it alone with -- --ignored"]
fn times_behind_long_contexts() {
    let tokens: Vec<usize> = std::env::var("DSRS_TOKENS").map_or(vec![4096, 32_768, 131_072, 262_144, 524_288, 1_048_000], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    let mut r = Rng(5);
    for (ratio, cand) in [(2, CandRole::None), (1, CandRole::Make)] {
        let max = tokens.iter().max().unwrap() / ratio + 16;
        let a = RefLayer::new(cfg(ratio, cand, 512, 2048), &mut r);
        let (store, sel) = (KvSource::new(max).unwrap(), Selection::new(max.div_ceil(8)).unwrap());
        let g = a.gpu(&store, &sel);
        random_keys(&store, 0, max, 3000);
        let (x, qr) = (DevBuf::from_slice(&r.vec(8 * 5120, 1.0)).unwrap(), DevBuf::from_slice(&r.vec(8 * 1280, 1.0)).unwrap());
        for &n in &tokens {
            let us: Vec<String> = [1, 2, 3, 4, 8]
                .iter()
                .map(|&t| {
                    let mut v: Vec<f64> = (0..80)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            step(&g, &x, &qr, t, n - 8, true);
                            t0.elapsed().as_secs_f64() * 1e6
                        })
                        .collect();
                    v.sort_by(f64::total_cmp);
                    format!("T {t}: {:.0} {:.0}", v[0], v[40])
                })
                .collect();
            println!("TIMES ratio {ratio}, {n} tokens = {} rows | {}", n / ratio, us.join(" | "));
        }
    }
}
