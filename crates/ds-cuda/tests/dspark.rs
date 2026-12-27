//! The DSpark drafter on the GPU against the CPU version (ds-ref) on the dumps of `dsrs ref-draft --dump`.
//! Needs the model (env DSRS_GGUF) and the dumps (env DSRS_DRAFT_DUMP, default <workspace>/runs/draft).
//! Run with:  cargo test --release -p ds-cuda --test dspark -- --ignored --test-threads 1 --nocapture
//!
//! The kernels multiply in 8-bit integers, so the numbers are near ds-ref's and some drafts differ. That cannot change the text (the trunk
//! checks every draft); what counts is that as many drafts are right.

use ds_cuda::dspark::{Buf, Draft, DraftCfg, DraftGpu, Tensor, BLOCK, SEED_MAX, TAPS, TOP};
use ds_cuda::short::ShortHead;
use ds_cuda::DevBuf;
use ds_gguf::GgufSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const D: usize = 5120;
const NOISE: u32 = 128799;
/// What the engine sets ([`DraftCfg::near`]).
const NEAR: f32 = 8.0;

fn gguf() -> PathBuf {
    std::env::var_os("DSRS_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder"))
}

fn dumps() -> PathBuf {
    std::env::var_os("DSRS_DRAFT_DUMP").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/draft"))
}

/// 32 window frequencies (ds-ref `ops::rope_freqs(64, 0, base, ..)`).
fn freqs(base: f64) -> Vec<f32> {
    (0..32).map(|i| 1.0f32 / (base as f32).powf((2 * i) as f32 / 64.0)).collect()
}

struct Gpu {
    g: DraftGpu,
    trunk: GgufSet,
    /// Positions seeded.
    len: usize,
    /// Drafts of a step.
    drafts: usize,
}

/// Row `id` of the embedding, rounded to BF16 (ds-ref `Model::embed`).
fn embed(trunk: &GgufSet, id: u32) -> Vec<f32> {
    let t = trunk.require_tensor("token_embd.weight").unwrap();
    let fmt = ds_quant::QuantFormat::from_ggml_type(t.ty.id()).unwrap();
    let mut b = vec![0u8; fmt.row_bytes(D).unwrap()];
    trunk.read_range_into(t, id as u64 * b.len() as u64, &mut b).unwrap();
    let mut v = vec![0.0f32; D];
    ds_ref::mat::decode_row_into(fmt, &b, &mut v);
    v.into_iter().map(ds_ref::ops::bf16_round).collect()
}

impl Gpu {
    fn load() -> Gpu {
        Gpu::with(5, NEAR)
    }
    fn with(drafts: usize, near: f32) -> Gpu {
        Gpu::with_copies(drafts, near, 0, &[])
    }
    /// The tokens `copies` get the rows of token `x` in the output matrix and in the Markov head, so that they are as good as it is.
    fn with_copies(drafts: usize, near: f32, x: u32, copies: &[u32]) -> Gpu {
        Gpu::with_kept(drafts, near, x, copies, Default::default())
    }
    /// `kept`: only these experts are loaded.
    fn with_kept(drafts: usize, near: f32, x: u32, copies: &[u32], kept: [Vec<usize>; 3]) -> Gpu {
        let dir = gguf();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).expect("model dir").map(|e| e.unwrap().path()).collect();
        files.sort();
        let name = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().into_owned();
        let trunk: Vec<PathBuf> = files.iter().filter(|p| name(p).contains("-of-") && name(p).ends_with(".gguf")).cloned().collect();
        let draft = files.iter().find(|p| name(p).ends_with("DSpark.gguf")).expect("DSpark gguf").clone();
        let trunk = GgufSet::open_paths(&trunk).unwrap();
        let draft = GgufSet::open_paths(&[draft]).unwrap();
        let md = draft.metadata();
        let head = trunk.require_tensor("output.weight").unwrap();
        assert_eq!(head.ty.id(), ds_cuda::dspark::Q5_K);
        let cfg = DraftCfg {
            eps: md.get_float("dflash.attention.layer_norm_rms_epsilon").unwrap() as f32,
            hc_eps: md.get_float("dflash.hyper_connection.epsilon").unwrap() as f32,
            route_scale: md.get_float("dflash.expert_weights_scale").unwrap() as f32,
            swiglu_limit: draft.read_array("dflash.swiglu_clamp_exp").unwrap().into_f32().unwrap()[0],
            hc_iters: md.get_uint("dflash.hyper_connection.sinkhorn_iterations").unwrap() as i32,
            freqs: freqs(md.get_float("dflash.rope.freq_base").unwrap() as f64),
            vocab: head.n_rows() as usize,
            noise: embed(&trunk, NOISE),
            seats: 2,
            drafts,
            near,
            kept: kept.clone(),
        };
        let vocab = cfg.vocab;
        let copy = |mut b: Vec<u8>| {
            let row = b.len() / vocab;
            copies.iter().for_each(|&c| b.copy_within(x as usize * row..(x as usize + 1) * row, c as usize * row));
            b
        };
        let head = Arc::new(DevBuf::from_slice(&copy(trunk.read_tensor(head).unwrap())).unwrap());
        let g = DraftGpu::new(&cfg, Arc::new(ShortHead::new(head, vocab).unwrap()), &mut |n| {
            let t = draft.require_tensor(n).map_err(|e| e.to_string())?;
            let bytes = draft.read_tensor(t).map_err(|e| e.to_string())?;
            Ok(Tensor { fmt: t.ty.id(), bytes: if n == "markov_w2.weight" { copy(bytes) } else { bytes } })
        })
        .expect("DraftGpu");
        Gpu { g, trunk, len: 0, drafts }
    }
    /// Seed the next positions, on seat 1.
    fn seed(&mut self, taps: &[f32]) {
        self.g.seed(1, self.len, taps).unwrap();
        self.len += taps.len() / TAPS;
    }
    fn seed_all(&mut self, t: &[Vec<f32>]) {
        self.len = 0;
        for t in t.chunks(SEED_MAX) {
            self.seed(&t.concat());
        }
    }
    fn draft(&mut self, y: u32) -> Draft {
        let e = embed(&self.trunk, y);
        self.g.start(1, self.len, y, &e, 0.0, self.drafts, None).unwrap();
        let d = self.g.wait().unwrap();
        assert_eq!((d.tokens.len(), d.from.len()), (self.drafts, 0));
        d
    }
    /// The same, drawn at a temperature.
    fn drawn(&mut self, y: u32, temp: f32, u: [f64; BLOCK]) -> Draft {
        let e = embed(&self.trunk, y);
        self.g.start(1, self.len, y, &e, 0.0, self.drafts, Some((temp, u))).unwrap();
        let d = self.g.wait().unwrap();
        assert_eq!((d.tokens.len(), d.from.len()), (self.drafts, self.drafts));
        d
    }
    /// The streams after the three blocks.
    fn blocks(&mut self) -> Vec<f32> {
        let mut h = vec![0.0f32; 3 * 5 * 4 * D];
        self.g.download(Buf::H, 5 * 4 * D, &mut h).unwrap();
        h
    }
}

fn f32s(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The numbers of the JSON value after `"key": `, up to the next key (flat list).
fn nums(j: &str, key: &str) -> Vec<f64> {
    let s = &j[j.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4..];
    let s = &s[..s.find('"').unwrap_or(s.len())];
    s.split(|c: char| "[],{} \n".contains(c)).filter_map(|x| x.parse().ok()).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (d / n.max(1e-300)).sqrt()
}

fn prompts() -> Vec<PathBuf> {
    let v: Vec<PathBuf> = (0..).map(|i| dumps().join(format!("p{i}"))).take_while(|p| p.is_dir()).collect();
    assert!(!v.is_empty(), "no dumps in {}", dumps().display());
    v
}

/// Mean and largest value.
fn stat(v: &[f64]) -> String {
    format!("mean {:.1e} max {:.1e}", v.iter().sum::<f64>() / v.len().max(1) as f64, v.iter().cloned().fold(0.0, f64::max))
}

fn same(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

#[test]
#[ignore = "needs the model and the dumps of dsrs ref-draft (runs/draft or DSRS_DRAFT_DUMP)"]
fn draft_matches_cpu_on_every_dumped_step() {
    against_the_dump(0.0);
}

/// With the output head in 2 bits other drafts come out now and then, but as many right ones.
#[test]
#[ignore = "needs the model and the dumps of dsrs ref-draft (runs/draft or DSRS_DRAFT_DUMP)"]
fn drafts_with_a_short_head_are_as_good() {
    against_the_dump(NEAR);
}

fn against_the_dump(near: f32) {
    let mut g = Gpu::with(5, near);
    println!("weights on the GPU: {:.2} GB", g.g.weight_bytes as f64 / 1e9);
    let (mut e_ring, mut e_block, mut e_conf) = (Vec::new(), [Vec::new(), Vec::new(), Vec::new()], Vec::new());
    let (mut picks_diff, mut steps, mut equal, mut first_equal) = (0usize, 0usize, 0usize, 0usize);
    // accepted drafts of the CPU's and of the GPU's blocks, on the text the dumped run wrote
    let mut hits = [0usize; 2];
    let mut notes = Vec::new();
    for dir in prompts() {
        g.len = 0;
        let mut text: Vec<(usize, u32)> = Vec::new(); // (position, token)
        let mut rounds: Vec<(usize, Vec<u32>, Vec<u32>)> = Vec::new();
        loop {
            let pos = g.len;
            let f = |n: &str| dir.join(format!("p{pos}.{n}"));
            if let Ok(j) = std::fs::read_to_string(f("draft.json")) {
                let y = nums(&j, "y")[0] as u32;
                let want: Vec<u32> = nums(&j, "drafts").iter().map(|&v| v as u32).collect();
                let want_conf = nums(&j, "conf");
                let top5 = nums(&j, "top5"); // 5 x 5 x (id, logit)
                assert_eq!((want.len(), want_conf.len(), top5.len()), (5, 5, 50), "{}", f("draft.json").display());
                let got = g.draft(y);
                steps += 1;
                let n = same(&got.tokens, &want);
                equal += (n == 5) as usize;
                first_equal += (n > 0) as usize;
                if n < 5 {
                    let c = &top5[n * 10..n * 10 + 10];
                    let margin = c.chunks(2).find(|p| p[0] as u32 == got.tokens[n]).map_or(f64::INFINITY, |p| c[1] - p[1]);
                    notes.push(format!("{} pos {pos} draft {}: CPU logit margin {margin:.3}, confidence {:.2}", dir.file_name().unwrap().to_string_lossy(), n + 1, want_conf[n]));
                }
                // confidences of the positions whose chain is the same
                e_conf.extend((0..5.min(n + 1)).map(|t| (got.conf[t] as f64 - want_conf[t]).abs()));
                if let Some((p, d, _)) = rounds.last() {
                    text.extend((*p + 1..pos).map(|q| (q, d[q - p - 1])));
                }
                text.push((pos, y));
                rounds.push((pos, want, got.tokens));
                let (h, blocks) = (g.blocks(), f32s(&f("blocks.f32")));
                let row = 4 * D;
                assert_eq!(blocks.len(), 3 * 5 * row);
                for b in 0..3 {
                    e_block[b].push((0..5).map(|t| (b * 5 + t) * row).map(|r| rel(&h[r..r + row], &blocks[r..r + row])).fold(0.0, f64::max));
                }
                let want_picks: Vec<i32> = std::fs::read(f("picks.i16")).unwrap().chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32).collect();
                let mut picks = vec![0i32; 45];
                g.g.download(Buf::Picks, 0, &mut picks).unwrap();
                let sorted = |v: &[i32]| v.chunks(3).map(|c| { let mut c = c.to_vec(); c.sort(); c }).collect::<Vec<_>>();
                picks_diff += sorted(&picks).iter().zip(sorted(&want_picks)).filter(|(a, b)| **a != *b).count();
            }
            if !f("taps.f32").exists() {
                break;
            }
            g.seed(&f32s(&f("taps.f32")));
            let ring = f32s(&f("ring.f32"));
            for b in 0..3 {
                let mut r = vec![0u16; 512];
                g.g.download(Buf::Ring, ((3 + b) * 256 + pos % 256) * 512, &mut r).unwrap();
                let r: Vec<f32> = r.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect();
                e_ring.push(rel(&r, &ring[b * 512..(b + 1) * 512]));
            }
        }
        for (p, want, got) in &rounds {
            let next: Vec<u32> = text.iter().filter(|t| t.0 > *p).take(5).map(|t| t.1).collect();
            hits[0] += same(want, &next);
            hits[1] += same(got, &next);
        }
    }
    println!("{} seeded positions: ring rows, relative L2: {}", e_ring.len() / 3, stat(&e_ring));
    println!("{steps} draft steps: all 5 drafts equal {equal}, the first one {first_equal}; accepted drafts: CPU {}, GPU {}", hits[0], hits[1]);
    println!("streams after the blocks, relative L2: {} / {} / {}", stat(&e_block[0]), stat(&e_block[1]), stat(&e_block[2]));
    println!("|confidence - CPU's|: {}; rows with other experts: {picks_diff} of {}", stat(&e_conf), steps * 15);
    println!("{}", notes.join("\n"));
    assert!(steps >= 200, "only {steps} draft steps found");
    // the drafter's matrices have 4 bits here, those of the reference 16. 240 steps are few: over the 14,830 of `acceptance_on_a_recording` a hundredth
    // of the right drafts is lost by it
    let all = if near > 0.0 { 45 } else { 50 };
    assert!(hits[1] + hits[0] / 16 >= hits[0] && equal * 100 >= steps * all && first_equal * 100 >= steps * 90);
}

/// The streams of a draft on a seat.
fn streams(g: &mut Gpu, seat: usize, n: usize, emb: &[f32]) -> Vec<f32> {
    g.g.start(seat, n, Y, emb, 0.0, BLOCK, None).unwrap();
    g.g.wait().unwrap();
    g.blocks()
}

/// `n` positions of dumped taps (prompt 0, then 1, then 2; more than one window of 128 when n is large).
fn taps(n: usize) -> Vec<Vec<f32>> {
    let v: Vec<Vec<f32>> = prompts()
        .iter()
        .flat_map(|d| (0..).map(|p| d.join(format!("p{p}.taps.f32"))).take_while(|f| f.exists()).collect::<Vec<_>>())
        .take(n)
        .map(|f| f32s(&f))
        .collect();
    assert_eq!(v.len(), n, "not enough dumped positions");
    v
}

/// A token to draft after (the y of prompt 0's first draft step).
const Y: u32 = 303;

const VOCAB: usize = 129_280;

fn all_buffers(g: &mut Gpu) -> Vec<u32> {
    let mut out = Vec::new();
    for (b, n) in [(Buf::Ring, 2 * 3 * 256 * 256), (Buf::H, 4 * 5 * 4 * D), (Buf::Picks, 45), (Buf::Logits, 5 * VOCAB)] {
        let mut v = vec![0u32; n];
        g.g.download(b, 0, &mut v).unwrap();
        out.extend(v);
    }
    out
}

#[test]
#[ignore = "needs the model and the dumps"]
fn draft_30_runs_identical() {
    let mut g = Gpu::load();
    // a short window and a full (wrapped) one
    for at in [27, 300] {
        let t = taps(at);
        let mut first = None;
        for run in 0..30 {
            // the same positions in portions of another size
            g.len = 0;
            let mut left = &t[..];
            while !left.is_empty() {
                let n = left.len().min(1 + (run + g.len) % SEED_MAX);
                g.seed(&left[..n].concat());
                left = &left[n..];
            }
            let d = g.draft(Y);
            let v = [(d, all_buffers(&mut g)), {
                g.drawn(Y, 0.7, numbers(&mut (run as u64)));
                (g.drawn(Y, 1.0, numbers(&mut 5)), all_buffers(&mut g))
            }];
            assert!(*first.get_or_insert_with(|| v.clone()) == v, "run {run} at position {at} differs from run 0");
        }
        println!("position {at}: 30 runs bit-identical");
    }
    // a chain that stops, and rows seeded again
    let d = g.draft(Y);
    let e = embed(&g.trunk, Y);
    let stop = (d.conf[0] + d.conf[1..].iter().cloned().fold(1.0, f32::min)) / 2.0;
    g.g.start(1, g.len, Y, &e, stop, BLOCK, None).unwrap();
    let s = g.g.wait().unwrap();
    let n = d.conf.iter().position(|&c| c < stop).unwrap_or(5);
    assert!(s.tokens == d.tokens[..n] && s.conf == d.conf[..n], "{s:?} is not the start of {d:?} (stop {stop})");
}

/// Fewer drafts are the first ones of five, bit for bit.
#[test]
#[ignore = "needs the model and the dumps"]
fn fewer_drafts_are_the_first_ones() {
    let t = taps(60);
    let mut want: Option<Vec<Draft>> = None;
    for n in [5, 4, 3, 1] {
        let mut g = Gpu::with(n, NEAR);
        let mut got = Vec::new();
        for (i, t) in t.chunks(SEED_MAX).enumerate() {
            g.seed(&t.concat());
            got.push(g.draft(Y + 1000 * i as u32));
        }
        let all = want.get_or_insert_with(|| got.clone());
        for (a, b) in all.iter().zip(&got) {
            assert!(a.tokens[..n] == b.tokens[..] && a.conf[..n] == b.conf[..], "{n} drafts: {b:?} instead of {a:?}");
        }
        if n == 5 {
            // the same drafter, asked for three
            let e = embed(&g.trunk, Y);
            // the best tokens last: the time below is that of their graph
            for draw in [Some((1.0, numbers(&mut 3))), None] {
                let [d, few] = [5, 3].map(|most| {
                    g.g.start(1, g.len, Y, &e, 0.0, most, draw).unwrap();
                    g.g.wait().unwrap()
                });
                assert!(few.tokens[..] == d.tokens[..3] && few.conf[..] == d.conf[..3] && few.from[..] == d.from[..few.from.len()], "{few:?} instead of {d:?}");
            }
        }
        g.g.time(0, 20).unwrap();
        println!("{n} drafts: draft graph {:.3} ms", (0..3).map(|_| g.g.time(0, 200).unwrap()).fold(f64::MAX, f64::min));
    }
}

/// Experts in another order change nothing, and one that is not loaded is never picked.
#[test]
#[ignore = "needs the model and the dumps"]
fn experts_that_are_kept() {
    let t = taps(60);
    let run = |kept: [Vec<usize>; 3]| {
        let mut g = Gpu::with_kept(5, 0.0, 0, &[], kept);
        g.seed_all(&t);
        let v: Vec<Draft> = (0..40).map(|i| g.draft(Y + 37 * i)).collect();
        (v, g.g.weight_bytes)
    };
    let (all, bytes) = run(Default::default());
    let turned: [Vec<usize>; 3] = std::array::from_fn(|b| (0..128).map(|e| (e * 37 + b) % 128).collect());
    assert!(run(turned).0 == all);
    let (few, less) = run(std::array::from_fn(|b| (0..48).map(|e| (e * 5 + b) % 128).collect()));
    assert_eq!(bytes - less, 240 * 3 * 2304 * 160 * 17);
    assert!(few != all && few.iter().all(|d| d.conf.iter().all(|c| (0.0..=1.0).contains(c))));
}

#[test]
#[ignore = "needs the model and the dumps; timing, report only"]
fn draft_time() {
    let free = || ds_cuda::device_info(0).unwrap().free_mib;
    let before = free();
    let mut g = Gpu::load();
    g.seed_all(&taps(1));
    g.draft(Y);
    println!("VRAM taken (free memory before - after, with the CUDA context and the output matrix): {} MiB; weights {} bytes", before - free(), g.g.weight_bytes);
    let time = |g: &mut Gpu, rows: usize| {
        let mut v: Vec<f64> = (0..3).map(|_| g.g.time(rows, 200).unwrap()).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        format!("{:.3} ms (median of 3 runs of 200 replays: {v:.3?})", v[1])
    };
    let u = numbers(&mut 1);
    for at in [27, 200] {
        g.seed_all(&taps(at));
        g.draft(Y);
        println!("window {} rows: draft graph {}", at.min(128), time(&mut g, 0));
        g.drawn(Y, 1.0, u);
        println!("  drawn: {}", time(&mut g, 0));
    }
    for n in [1, 2, 4, 8] {
        println!("seed graph, {n} rows: {}", time(&mut g, n));
    }
    // as the engine uses it: start to result, on the host's clock
    let e = embed(&g.trunk, Y);
    for (what, draw) in [("start to result", None), ("  drawn", Some((1.0, u)))] {
        let mut v: Vec<f64> = (0..200)
            .map(|_| {
                let t0 = std::time::Instant::now();
                g.g.start(1, g.len, Y, &e, 0.0, BLOCK, draw).unwrap();
                g.g.wait().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        v.sort_by(|a, b| a.total_cmp(b));
        println!("{what}: median {:.3} ms, p99 {:.3} ms of 200", v[100], v[197]);
    }
}

/// Numbers of [0, 1) for the drafts of a block, others with every call.
fn numbers(seed: &mut u64) -> [f64; BLOCK] {
    std::array::from_fn(|_| {
        *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = (*seed ^ (*seed >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    })
}

/// The token that `u` draws from weights.
fn draw(from: &[(u32, f32)], u: f64) -> u32 {
    let at = u * from.iter().map(|x| x.1 as f64).sum::<f64>();
    let mut sum = 0.0;
    from.iter().find(|x| { sum += x.1 as f64; at < sum }).unwrap().0
}

/// With a temperature every draft is drawn from the 64 best tokens of its row, by their softmax, and the host is told exactly what from.
#[test]
#[ignore = "needs the model and the dumps"]
fn drawn_drafts_follow_what_they_are_drawn_from() {
    let mut g = Gpu::load();
    // `open`: the largest sum of the weights of a first draft against the best token's, and where
    let (mut seed, mut others, mut open) = (1, 0, (0.0, 0));
    for (k, t) in taps(136).chunks(SEED_MAX).enumerate() {
        g.seed(&t.concat());
        let y = Y + 1000 * k as u32;
        let plain = g.draft(y);
        for temp in [1.0, 0.5, 2.0, 1e-6] {
            let u = numbers(&mut seed);
            let d = g.drawn(y, temp, u);
            let mut l = vec![0f32; BLOCK * VOCAB];
            g.g.download(Buf::Logits, 0, &mut l).unwrap();
            for (r, (from, l)) in d.from.iter().zip(l.chunks(VOCAB)).enumerate() {
                let mut best: Vec<u32> = (0..VOCAB as u32).collect();
                let by = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
                best.select_nth_unstable_by(TOP, by);
                best.truncate(TOP);
                best.sort_unstable_by(by);
                let (top, first) = (l[best[0] as usize], best[0]);
                best.sort_unstable();
                assert!(from.iter().map(|x| x.0).eq(best.iter().copied()), "row {r} of {k} at {temp}: {from:?} instead of {best:?}");
                for (id, w) in from {
                    let want = (((l[*id as usize] - top) / temp).exp() * 16777216.0).round();
                    assert!((w - want).abs() <= 4.0 && w.fract() == 0.0, "weight of {id} in row {r} of {k} at {temp}: {w} instead of {want}");
                }
                assert_eq!(d.tokens[r], draw(from, u[r]), "row {r} of {k} at {temp}, {}: {from:?}", u[r]);
                // behind the same tokens the chain is the same as without a temperature
                if d.tokens[..r] == plain.tokens[..r] {
                    assert_eq!((first, d.conf[r]), (plain.tokens[r], plain.conf[r]), "row {r} of {k} at {temp}");
                    others += (d.tokens[r] != plain.tokens[r]) as usize;
                }
            }
            assert!(temp > 1e-3 || d.tokens == plain.tokens);
            let sum = d.from[0].iter().map(|x| x.1 as f64).sum::<f64>() / 16777216.0;
            if temp == 1.0 && sum > open.0 {
                open = (sum, g.len);
            }
        }
    }
    assert!(others > 20, "only {others} drafts that are not the best token");
    // many draws at the position whose first draft is the least certain
    g.seed_all(&taps(open.1));
    let (y, n) = (Y + 1000 * (open.1 / SEED_MAX - 1) as u32, 20_000);
    let e = embed(&g.trunk, y);
    let (mut counts, mut from) = (std::collections::HashMap::new(), Vec::new());
    for _ in 0..n {
        g.g.start(1, g.len, y, &e, 0.0, 1, Some((1.0, numbers(&mut seed)))).unwrap();
        let mut d = g.g.wait().unwrap();
        *counts.entry(d.tokens[0]).or_insert(0usize) += 1;
        let f = d.from.swap_remove(0);
        assert!(from.is_empty() || from == f);
        from = f;
    }
    let all: f64 = from.iter().map(|x| x.1 as f64).sum();
    // chi-square, the tokens that are expected less than ten times taken together
    let (mut x, mut cells, mut rest) = (0f64, 0f64, (0f64, 0f64));
    for (id, w) in &from {
        let (have, want) = (counts.remove(id).unwrap_or(0) as f64, n as f64 * *w as f64 / all);
        if want < 10.0 {
            rest = (rest.0 + have, rest.1 + want);
        } else {
            (x, cells) = (x + (have - want) * (have - want) / want, cells + 1.0);
        }
    }
    if rest.1 > 0.0 {
        (x, cells) = (x + (rest.0 - rest.1).powi(2) / rest.1, cells + 1.0);
    }
    let (df, a) = (cells - 1.0, 2.0 / (9.0 * (cells - 1.0)));
    let limit = df * (1.0 - a + 3.719 * a.sqrt()).powi(3); // passed by chance once in 10,000
    println!("{n} draws behind {} positions, best token {:.3}: chi-square {x:.1} with {df} degrees of freedom, limit {limit:.1}", open.1, 16777216.0 / all);
    assert!(counts.is_empty() && cells >= 10.0 && x < limit);
}

/// Of tokens that are equally good the lower ones are taken, also when they are more than one pass over the candidates has room for.
#[test]
#[ignore = "needs the model and the dumps"]
fn equally_good_tokens_in_their_order() {
    let t = taps(60);
    let best = {
        let mut g = Gpu::load();
        g.seed_all(&t);
        g.draft(Y).tokens[0]
    };
    let spread: Vec<u32> = (70..VOCAB as u32).step_by(150).collect();
    for copies in [spread, (40_000..41_000).collect()] {
        let mut g = Gpu::with_copies(5, NEAR, best, &copies);
        g.seed_all(&t);
        let mut all = [&copies[..], &[best]].concat();
        all.sort_unstable();
        all.dedup();
        assert!(all.len() > 800);
        assert_eq!(g.draft(Y).tokens[0], all[0]);
        for seed in 0..20 {
            let u = numbers(&mut (seed * 100));
            let d = g.drawn(Y, 1.0, u);
            assert!(d.from[0].iter().copied().eq(all[..TOP].iter().map(|&i| (i, 16777216.0))), "{:?}", d.from[0]);
            assert_eq!(d.tokens[0], all[(u[0] * TOP as f64) as usize]);
        }
    }
}

/// More positions than the window of 128: the ring wraps. The CPU drafter runs here on the same taps; and a conversation in which only
/// the last 128 positions were seeded gives the same bits, until the oldest one of them changes.
#[test]
#[ignore = "needs the model and the dumps; loads the CPU reference too"]
fn draft_window_wraps_like_cpu() {
    let dir = gguf();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let trunk: Vec<PathBuf> = files.iter().filter(|p| p.to_string_lossy().contains("-of-")).cloned().collect();
    let dp = files.iter().find(|p| p.to_string_lossy().ends_with("DSpark.gguf")).unwrap();
    ds_ref::mat::set_threads(8);
    let model = ds_ref::Model::load(&trunk, Default::default(), &mut |_| {}).unwrap();
    let dr = ds_ref::dspark::Drafter::load(dp, &model).unwrap();
    let mut g = Gpu::load();
    for n in [128, 129, 200, 300] {
        let t = taps(n);
        g.seed_all(&t);
        let mut ring = ds_ref::dspark::Ring::default();
        for t in &t {
            dr.seed(&model, &mut ring, t);
        }
        let want = dr.draft(&model, &ring, Y, NOISE).unwrap();
        let got = g.draft(Y);
        let row = 4 * D;
        let h = g.blocks();
        // the middle one of the five rows: a row that picks another expert is far off
        let middle = |b: usize| {
            let mut v: Vec<f64> = (0..5).map(|t| rel(&h[(b * 5 + t) * row..][..row], &want.streams[b][t * row..][..row])).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            v[2]
        };
        let e: Vec<f64> = (0..3).map(middle).collect();
        let k = same(&got.tokens, &want.tokens);
        let conf = got.conf.iter().zip(&want.conf).take(k + 1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{n} positions: gpu {:?} cpu {:?}; block errors {e:?}; max conf diff {conf:.1e}", got.tokens, want.tokens);
        assert!(e[0] <= 0.35 && conf <= 0.35);
        let first = n - 128;
        for (i, t) in t[first..].chunks(SEED_MAX).enumerate() {
            g.g.seed(0, first + i * SEED_MAX, &t.concat()).unwrap();
        }
        let emb = embed(&g.trunk, Y);
        assert!(streams(&mut g, 0, n, &emb) == h, "{n} positions: only the last 128 may count");
        let old = g.g.window(0, first..first + 1).unwrap();
        g.g.set_window(0, first..first + 1, &vec![0; old.len()]).unwrap();
        assert!(streams(&mut g, 0, n, &emb) != h, "{n} positions: the oldest of the 128 must count");
    }
}

/// Conversations of a recording (`DSRS_TRACE` of an engine built for it): for each the tokens and the taps of its positions.
fn recording(file: &Path) -> Vec<(Vec<u32>, Vec<Vec<f32>>)> {
    use std::io::Read;
    let mut f = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(file).unwrap_or_else(|e| panic!("{}: {e}", file.display())));
    let mut out: Vec<(Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
    let mut whole = false; // a prompt that was read in bulk leaves no windows: that conversation is left out
    let mut head = [0u8; 12];
    while f.read_exact(&mut head).is_ok() {
        let n = |i: usize| u32::from_le_bytes(head[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let (kind, mut h, mut body) = (n(0), vec![0u8; 4 * n(1)], vec![0u8; n(2)]);
        if f.read_exact(&mut h).is_err() || f.read_exact(&mut body).is_err() {
            break; // the recording ends in the middle of a record
        }
        let h: Vec<usize> = h.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
        if kind == 1 {
            // a window: first layer, rows, then seat, position and token of each row
            for r in h[2..].chunks_exact(3) {
                if r[1] == 0 {
                    out.push(Default::default());
                    whole = true;
                }
                let Some(c) = out.last_mut().filter(|_| whole) else { continue };
                whole = c.0.len() >= r[1];
                if whole {
                    c.0.truncate(r[1]);
                    c.0.push(r[2] as u32);
                }
            }
        } else if kind == 2 {
            // taps: seat, first position, rows
            let Some(c) = out.last_mut().filter(|c| whole && c.1.len() >= h[1]) else { continue };
            c.1.truncate(h[1]);
            c.1.extend(body.chunks_exact(4 * TAPS).map(|r| r.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>()));
        }
    }
    out
}

/// How good the drafts are on recorded text (DSRS_TAPS), for comparing versions of the drafter: report only. A draft at every position; then
/// the windows a reply would take that keeps the drafts whose confidence is high enough, as the engine does.
#[test]
#[ignore = "needs the model and a recording"]
fn acceptance_on_a_recording() {
    let file = std::env::var_os("DSRS_TAPS").map_or_else(|| panic!("set DSRS_TAPS to a recording"), PathBuf::from);
    let near = std::env::var("DSRS_NEAR").map_or(NEAR, |v| v.parse().unwrap());
    let text = recording(&file);
    let mut g = Gpu::with(5, near);
    let (mut steps, mut first, mut right, mut windows, mut tokens, mut kept, mut good) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut off = 0f64;
    for (tok, taps) in &text {
        g.len = 0;
        let mut next = 1; // where the next window begins
        for p in 1..taps.len().min(tok.len() - 1) {
            g.seed(&taps[p - 1]);
            let d = g.draft(tok[p]);
            let n = same(&d.tokens, &tok[p + 1..]);
            steps += 1;
            first += (n > 0) as usize;
            right += n;
            off += d.conf.iter().enumerate().take(n + 1).map(|(i, &c)| (c as f64 - (i < n) as u8 as f64).powi(2)).sum::<f64>();
            if p == next {
                let mut all = 1.0;
                let k = d.conf.iter().take(3).take_while(|&&c| { all *= c; c >= 0.5 && all >= 0.4 }).count();
                windows += 1;
                kept += k;
                good += n.min(k);
                tokens += 1 + n.min(k);
                next = p + 1 + n.min(k);
            }
        }
    }
    println!(
        "{} conversations, {steps} drafts (near {near}): the first one right {:.2} %, {:.4} right ones each; {:.4} tokens a window, {good} of {kept} kept drafts right ({:.1} %); confidence off by {:.4}",
        text.len(), 100.0 * first as f64 / steps as f64, right as f64 / steps as f64, tokens as f64 / windows as f64, 100.0 * good as f64 / kept.max(1) as f64, off / steps as f64
    );
    assert!(steps > 1000);
}
