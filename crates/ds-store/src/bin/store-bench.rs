//! Measurements and checks of ds-store on the real model files (read only) and on synthetic expert streams.
//!
//! store-bench load   <shard.gguf> [layer...]   unbuffered load of one layer's experts per run
//! store-bench verify <shard.gguf> [layer...]   load, then compare every expert (and block 0's dense tensors) with ds-gguf
//! store-bench cancel <shard.gguf> [layer]      cancel in the middle of a layer
//! store-bench rows   <shard.gguf> [seed]       1,000 batches of 48 table rows: cold, warm, equal to ds-gguf
//! store-bench bulk   <shard.gguf> [seed] [way...]   rows of a long prompt and of windows by the way of reading (t32, m8)
//! store-bench policy                           hit rates on synthetic streams

use ds_gguf::GgufSet;
use ds_store::*;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn hash(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut words = b.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x100_0000_01b3);
    }
    words.remainder().iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

const EXPERTS: u32 = 384;

/// An arena for all experts of `layers`, its memory already touched (page-locked memory would be).
fn arena(set: &GgufSet, layers: &[u32]) -> Result<ExpertArena> {
    let list: Vec<(u32, u32)> = layers.iter().flat_map(|&l| (0..EXPERTS).map(move |e| (l, e))).collect();
    ExpertArena::new(set, &list, 4 << 30, |n| {
        let mut m = PageMem::new(n)?;
        m.as_mut_slice().chunks_mut(4096).for_each(|p| p[0] = 1);
        Ok(Box::new(m))
    })
}

fn report(what: &str, s: &LoadStats) {
    println!(
        "{what}: {:.3} GB wanted, {:.3} GB read in {} requests, {:.3} s = {:.2} GB/s ({:.2} GB/s from disk)",
        s.bytes as f64 / 1e9,
        s.disk_bytes as f64 / 1e9,
        s.requests,
        s.seconds,
        s.bytes as f64 / 1e9 / s.seconds,
        s.disk_bytes as f64 / 1e9 / s.seconds
    );
}

fn load(set: &GgufSet, layers: &[u32]) -> Result<()> {
    for &l in layers {
        let mut a = arena(set, &[l])?;
        let s = a.load(set, LoadOpts::default(), &AtomicBool::new(false), &mut |_, _| {})?;
        report(&format!("layer {l}"), &s);
    }
    Ok(())
}

fn verify(set: &GgufSet, layers: &[u32]) -> Result<()> {
    let cancel = AtomicBool::new(false);
    let mut a = arena(set, layers)?;
    let mut calls = 0u64;
    let s = a.load(set, LoadOpts::default(), &cancel, &mut |_, _| calls += 1)?;
    report(&format!("layers {layers:?}, {} experts, arena {:.3} GB, {calls} progress calls", a.len(), a.bytes() as f64 / 1e9), &s);
    let (mut same, mut bad) = (0u64, 0u64);
    for id in 0..a.len() as u32 {
        let (l, e) = a.expert(id);
        let (ts, layout) = layer_experts(set, l)?;
        let mut equal = true;
        for (t, (at, len)) in ts.iter().zip(layout.parts()) {
            let mut want = vec![0u8; len];
            set.read_expert_into(t, e as u64, &mut want)?;
            equal &= hash(&want) == hash(&a.blob(id)[at..at + len]);
        }
        same += equal as u64;
        bad += !equal as u64;
    }
    println!("experts with the same hashes as ds-gguf's bytes: {same}, different: {bad}");
    let dense: Vec<_> = set.find("blk.0.*").into_iter().filter(|t| !t.name.contains("_exps")).collect();
    let mut bufs: Vec<Vec<u8>> = dense.iter().map(|t| vec![0; t.len as usize]).collect();
    let items = dense.iter().copied().zip(bufs.iter_mut().map(|b| b.as_mut_slice())).collect();
    let s = load_tensors(set, items, LoadOpts::default(), &cancel, &mut |_, _| {})?;
    let ok = dense.iter().zip(&bufs).filter(|(t, b)| set.read_tensor(t).map(|w| w == **b).unwrap_or(false)).count();
    println!("dense tensors of block 0: {ok} of {} equal ({:.1} MB)", dense.len(), s.bytes as f64 / 1e6);
    if bad > 0 || ok != dense.len() {
        return Err(Error::Bad("mismatch".into()));
    }
    Ok(())
}

fn cancel_one(set: &GgufSet, layer: u32) -> Result<()> {
    let mut a = arena(set, &[layer])?;
    let cancel = AtomicBool::new(false);
    let mut at = None;
    let r = a.load(set, LoadOpts::default(), &cancel, &mut |done, _| {
        if done > 500_000_000 && at.is_none() {
            cancel.store(true, SeqCst);
            at = Some((Instant::now(), done));
        }
    });
    let (t, done) = at.ok_or_else(|| Error::Bad("finished before the cancel".into()))?;
    println!("cancel at {:.2} GB: returned {:.1} ms later: {}", done as f64 / 1e9, t.elapsed().as_secs_f64() * 1e3, r.map(|_| "finished".to_string()).unwrap_or_else(|e| e.to_string()));
    Ok(())
}

fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    format!("mean {:.3} ms, median {:.3}, p99 {:.3}, max {:.3}", ms.iter().sum::<f64>() / n as f64, ms[n / 2], ms[n * 99 / 100], ms[n - 1])
}

fn rows(set: &GgufSet, seed: u64) -> Result<()> {
    let t = set.require_tensor("per_layer_token_embd.weight")?;
    let r = RowReader::for_tensor(set, t)?;
    let mut rng = Rng(seed);
    let batches: Vec<Vec<u64>> = (0..1000).map(|_| (0..48).map(|_| rng.next() % t.n_rows()).collect()).collect();
    println!("{} rows of {} bytes, {} read threads, seed {seed}", t.n_rows(), r.row_bytes(), ROW_THREADS);
    let pass = |name: &str| -> Result<Vec<Vec<u8>>> {
        let (mut ms, mut start_ms, mut out, mut misses) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for b in &batches {
            let t0 = Instant::now();
            let ticket = r.start(b)?;
            start_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            misses += ticket.misses;
            out.push(r.wait(ticket)?);
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("{name}: {} (start alone: {}), rows from the file {misses}", stats(ms), stats(start_ms));
        Ok(out)
    };
    let cold = pass("cold (random rows, empty row cache)")?;
    let warm = pass("warm (row cache)")?;
    r.clear_cache();
    let os = pass("row cache cleared, OS file cache warm")?;
    let mut equal = 0;
    for (i, b) in batches.iter().enumerate() {
        let mut want = vec![0u8; b.len() * r.row_bytes()];
        for (&row, dst) in b.iter().zip(want.chunks_mut(r.row_bytes())) {
            set.read_range_into(t, row * r.row_bytes() as u64, dst)?; // the call ds-ref makes
        }
        equal += (want == cold[i] && want == warm[i] && want == os[i]) as u32;
    }
    println!("batches equal to ds-gguf in all three passes: {equal} of {}", batches.len());
    Ok(())
}

/// The ways of reading given as words, with the number of threads that read windows: `t32` = 32 threads that wait, `m8` = 32 threads for windows, and rows of
/// long prompts through a mapping with 8 threads.
fn ways(words: &[String]) -> Result<Vec<(String, usize)>> {
    let words: Vec<String> = if words.is_empty() { ["t32", "m8"].map(String::from).to_vec() } else { words.to_vec() };
    words
        .into_iter()
        .map(|w| {
            let bad = || Error::Bad(format!("not a way of reading: {w}"));
            let threads = match w.split_at_checked(1).ok_or_else(bad)? {
                ("t", n) => n.parse().map_err(|_| bad())?,
                ("m", _) => ROW_THREADS,
                _ => return Err(bad()),
            };
            Ok((w, threads))
        })
        .collect()
}

/// Rows of a long prompt: 32 batches of 1,024 positions, 24 rows each, one after the other as a read asks for them, first rows never asked
/// for before, then the same again from the OS file cache. Then 1,000 windows of 48 rows, the same two ways. Each way of reading has rows of its own.
fn bulk(set: &GgufSet, seed: u64, how: &[String]) -> Result<()> {
    let t = set.require_tensor("per_layer_token_embd.weight")?;
    let one = RowReader::for_tensor(set, t)?;
    let (rb, path) = (one.row_bytes(), set.shards()[t.shard].path.clone());
    drop(one);
    let mut rng = Rng(seed);
    for (name, threads) in ways(how)? {
        // no row cache: the second pass is to ask the OS again
        let mut r = RowReader::new(&path, t.offset, rb, t.n_rows(), 0, threads)?;
        if let Some(n) = name.strip_prefix('m') {
            r.map_bulk(n.parse().map_err(|_| Error::Bad(format!("not a way of reading: {name}")))?)?;
        }
        let mut some = |batches: usize, n: usize| -> Vec<Vec<u64>> { (0..batches).map(|_| (0..n).map(|_| rng.next() % t.n_rows()).collect()).collect() };
        let (long, windows) = (some(32, 1024 * 24), some(1000, 48));
        // 200,000 rows under way and 100 windows, new in each of the passes
        let (some_beside, windows_beside) = (some(8, 1024 * 24), [some(100, 48), some(100, 48)]);
        let mut first = Vec::new();
        for what in ["new rows", "read again"] {
            let t0 = Instant::now();
            let mut got = Vec::new();
            for b in &long {
                got.push(hash(&r.wait(r.start_bulk(b)?)?));
            }
            let (n, s) = (long.iter().map(Vec::len).sum::<usize>(), t0.elapsed().as_secs_f64());
            let mut ms = Vec::new();
            for b in &windows {
                let t0 = Instant::now();
                got.push(hash(&r.wait(r.start(b)?)?));
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("{name}, {what}: {n} rows, {:.0} thousand a second; a window of 48: {}", n as f64 / s / 1e3, stats(ms));
            // windows while a long prompt is read, which is of the same rows as before or of new ones
            let under = if what == "new rows" { some_beside.clone() } else { long.clone() };
            let tickets = under.iter().map(|b| r.start_bulk(b)).collect::<Result<Vec<_>>>()?;
            let mut ms = Vec::new();
            for b in &windows_beside[(what != "new rows") as usize] {
                let t0 = Instant::now();
                r.wait(r.start(b)?)?;
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            for t in tickets {
                r.wait(t)?;
            }
            println!("{name}, {what}: {} windows beside a long read: {}", ms.len(), stats(ms));
            if first.is_empty() {
                first = got;
            } else if first != got {
                return Err(Error::Bad(format!("{name}: the two passes differ")));
            }
        }
    }
    Ok(())
}

// ---- synthetic expert streams ----

const LAYERS: usize = 20;
const N: usize = LAYERS * EXPERTS as usize;
const TOP: usize = 6;
const WINDOW: usize = 4; // tokens
const TOKENS: usize = 20_000;

/// Per layer, rank -> expert.
fn favourites(rng: &mut Rng) -> Vec<Vec<u32>> {
    (0..LAYERS)
        .map(|_| {
            let mut p: Vec<u32> = (0..EXPERTS).collect();
            for i in (1..p.len()).rev() {
                p.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            p
        })
        .collect()
}

/// The picks of every window.
fn stream(conversations: usize, change_at: Option<usize>, s: f64, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = Rng(seed);
    let mut cdf = Vec::new();
    let mut sum = 0.0;
    for r in 0..EXPERTS {
        sum += 1.0 / ((r + 1) as f64).powf(s);
        cdf.push(sum);
    }
    let mut fav: Vec<_> = (0..conversations).map(|_| favourites(&mut rng)).collect();
    let mut out = Vec::new();
    for w in 0..TOKENS / WINDOW {
        if change_at == Some(w * WINDOW) {
            fav = (0..conversations).map(|_| favourites(&mut rng)).collect();
        }
        let seat = w % conversations;
        let mut picks = Vec::with_capacity(WINDOW * LAYERS * TOP);
        for _ in 0..WINDOW {
            for l in 0..LAYERS {
                let start = picks.len();
                while picks.len() - start < TOP {
                    let r = cdf.partition_point(|&c| c < rng.unit() * sum);
                    let e = l as u32 * EXPERTS + fav[seat][l][r.min(EXPERTS as usize - 1)];
                    if !picks[start..].contains(&e) {
                        picks.push(e);
                    }
                }
            }
        }
        out.push(picks);
    }
    out
}

/// Class 1 = layer 19 (IQ2_XS gate and up in the real set), class 0 = the others.
fn classes() -> (Vec<u8>, Vec<ClassCfg>) {
    let class_of: Vec<u8> = (0..N).map(|e| (e >= 19 * EXPERTS as usize) as u8).collect();
    let bytes = [7_741_440u64, 9_400_320];
    let counts = [19 * EXPERTS, EXPERTS];
    let window = [19, 1].map(|layers| (layers * TOP * WINDOW) as u32);
    (class_of, ExpertCache::split_budget(14_207 << 20, &bytes, &counts, &window).expect("this budget holds a window"))
}

fn run_cache(st: &[Vec<u32>], cfg: CacheConfig, cap: usize) -> (f64, f64, f64) {
    let (class_of, cls) = classes();
    let mut c = ExpertCache::new(cfg, &cls, &[0; 2], &class_of);
    let (mut hit, mut all, mut copies, mut plan_s) = (0u64, 0u64, 0u64, 0.0);
    for (i, picks) in st.iter().enumerate() {
        all += picks.len() as u64;
        hit += picks.iter().filter(|&&e| c.table()[e as usize] != NO_SLOT).count() as u64;
        c.count(picks, WINDOW as u32);
        let t0 = Instant::now();
        let moves = c.plan(cap);
        plan_s += t0.elapsed().as_secs_f64();
        // the first window fills the empty cache; not counted
        if i > 0 {
            copies += moves.len() as u64;
        }
        for m in moves {
            c.copy_done(m.expert);
        }
    }
    (hit as f64 / all as f64, copies as f64 / st.len() as f64, plan_s / st.len() as f64 * 1e6)
}

/// Demand-filled LRU per class with the same slots; every miss copies.
fn run_lru(st: &[Vec<u32>]) -> (f64, f64) {
    let (class_of, cls) = classes();
    let mut sets: Vec<BTreeSet<(u64, u32)>> = vec![BTreeSet::new(); cls.len()];
    let mut stamp = vec![0u64; N];
    let (mut clock, mut hit, mut all, mut copies) = (0u64, 0u64, 0u64, 0u64);
    for picks in st {
        for &e in picks {
            let k = class_of[e as usize] as usize;
            all += 1;
            clock += 1;
            if stamp[e as usize] != 0 && sets[k].remove(&(stamp[e as usize], e)) {
                hit += 1;
            } else {
                copies += 1;
                if sets[k].len() == cls[k].slots as usize {
                    let (_, old) = sets[k].pop_first().expect("has slots");
                    stamp[old as usize] = 0;
                }
            }
            stamp[e as usize] = clock;
            sets[k].insert((clock, e));
        }
    }
    (hit as f64 / all as f64, copies as f64 / st.len() as f64)
}

/// The best set that never changes, chosen with the whole stream known.
fn best_fixed(st: &[Vec<u32>]) -> f64 {
    let (class_of, cls) = classes();
    let mut count = vec![0u64; N];
    for p in st {
        p.iter().for_each(|&e| count[e as usize] += 1);
    }
    let all: u64 = count.iter().sum();
    let hit: u64 = (0..cls.len())
        .map(|k| {
            let mut v: Vec<u64> = (0..N).filter(|&e| class_of[e] as usize == k).map(|e| count[e]).collect();
            v.sort_unstable_by(|a, b| b.cmp(a));
            v.iter().take(cls[k].slots as usize).sum::<u64>()
        })
        .sum();
    hit as f64 / all as f64
}

fn policy() {
    let (_, cls) = classes();
    println!("{N} experts, slots {:?}, top-{TOP} of {EXPERTS} in {LAYERS} layers, window {WINDOW} tokens, {TOKENS} tokens per stream", cls.iter().map(|c| c.slots).collect::<Vec<_>>());
    let d = CacheConfig::default();
    println!("default config: {d:?}");
    for s in [0.8, 1.0, 1.2] {
        for (name, conv, change) in [("one conversation", 1, None), ("two conversations", 2, None), ("change of topic", 1, Some(TOKENS / 2))] {
            let st = stream(conv, change, s, 11);
            let (lru, lru_copies) = run_lru(&st);
            println!("\nZipf {s}, {name}: best fixed set {:.1}%, LRU {:.1}% ({lru_copies:.0} copies/window)", best_fixed(&st) * 100.0, lru * 100.0);
            for cap in [21, 75] {
                let (hit, copies, us) = run_cache(&st, d, cap);
                println!("  policy, at most {cap} swaps/window: {:.1}% ({copies:.1} copies/window, plan {us:.0} us)", hit * 100.0);
            }
            if s == 1.0 {
                for (label, cfg) in [
                    ("keep 0.98", CacheConfig { keep: 0.98, ..d }),
                    ("keep 0.995", CacheConfig { keep: 0.995, ..d }),
                    ("keep 0.9995", CacheConfig { keep: 0.9995, ..d }),
                    ("bonus 0", CacheConfig { bonus: 0.0, ..d }),
                    ("bonus 2", CacheConfig { bonus: 2.0, ..d }),
                ] {
                    let (hit, copies, _) = run_cache(&st, cfg, 21);
                    println!("  cap 21, {label}: {:.1}% ({copies:.1} copies/window)", hit * 100.0);
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = || -> Result<()> {
        if args.first().map(String::as_str) == Some("policy") {
            policy();
            return Ok(());
        }
        let (Some(cmd), Some(path)) = (args.first(), args.get(1)) else {
            return Err(Error::Bad("usage: store-bench load|verify|cancel|rows|bulk <shard.gguf> [...] | policy".into()));
        };
        let set = if path.contains('+') { GgufSet::open_paths(&path.split('+').collect::<Vec<_>>())? } else { GgufSet::open(path)? };
        if cmd == "bulk" {
            let seed = args.get(2).map_or(Ok(1), |a| a.parse().map_err(|_| Error::Bad(format!("not a number: {a}"))))?;
            return bulk(&set, seed, &args[3.min(args.len())..]);
        }
        let nums: Vec<u64> = args[2..].iter().map(|a| a.parse().map_err(|_| Error::Bad(format!("not a number: {a}")))).collect::<Result<_>>()?;
        let layers = |d: &[u32]| if nums.is_empty() { d.to_vec() } else { nums.iter().map(|&n| n as u32).collect() };
        match cmd.as_str() {
            "load" => load(&set, &layers(&[3, 11, 27])),
            "verify" => verify(&set, &layers(&[0, 19])),
            "cancel" => cancel_one(&set, layers(&[25])[0]),
            "rows" => rows(&set, nums.first().copied().unwrap_or(1)),
            _ => Err(Error::Bad(format!("unknown command {cmd}"))),
        }
    };
    if let Err(e) = run() {
        eprintln!("store-bench: {e}");
        std::process::exit(1);
    }
}
