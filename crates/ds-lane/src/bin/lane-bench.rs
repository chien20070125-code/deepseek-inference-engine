//! Speed of the CPU lane against the plain memory read rate of the same threads. Runs alone on any PC:
//!
//! ```text
//! lane-bench <model folder> | --synthetic   [--threads 4,8,16,24] [--rows 1,2,4] [--per-call 6] [--experts 24]
//!            [--reps 5] [--pin] [--spin-us 200] [--gap-us 0] [--plain-avx2] [--halves]
//! ```
//! --gap-us: the caller pauses that long before each call, as the engine does between two layers with missing experts.
//! --halves: experts in two parts of 1,280 and 1,024 hidden units (`Pick::split`).

use ds_gguf::GgufSet;
use ds_lane::{cpu, Arith, Expert, Isa, Lane, LaneConfig, Pick, QuantFormat};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const DIM: usize = 5120;
const FF: usize = 2304;
const CLAMP: f32 = 10.0;
/// Hidden units of the first part with --halves.
const CUT: usize = 1280;

struct Exp {
    name: String,
    gu: QuantFormat,
    d: QuantFormat,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

impl Exp {
    fn view(&self) -> Expert<'_> {
        Expert { gate: &self.gate, up: &self.up, down: &self.down, gate_up: self.gu, down_fmt: self.d }
    }
    /// The units `a .. b` as an expert of their own: rows of gate and up, columns of down.
    fn part(&self, a: usize, b: usize) -> Exp {
        let rows = |m: &[u8]| m[m.len() / FF * a..m.len() / FF * b].to_vec();
        let columns = |m: &[u8]| m.chunks(m.len() / DIM).flat_map(|r| r[r.len() / (FF / 256) * (a / 256)..r.len() / (FF / 256) * (b / 256)].to_vec()).collect();
        Exp { name: self.name.clone(), gu: self.gu, d: self.d, gate: rows(&self.gate), up: rows(&self.up), down: columns(&self.down) }
    }
    fn bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn die(s: impl std::fmt::Display) -> ! {
    eprintln!("lane-bench: {s}");
    std::process::exit(2)
}

/// Random blocks with a sane f16 scale.
fn synth(f: QuantFormat, n: usize, r: &mut Rng) -> Vec<u8> {
    let mut v: Vec<u8> = (0..f.row_bytes(n).unwrap()).map(|_| (r.next() >> 24) as u8).collect();
    for b in v.chunks_exact_mut(f.block_bytes()) {
        let d = 0x1000u16 + (r.next() % 0x400) as u16; // about 0.0005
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

fn synthetic(n: usize) -> Vec<Exp> {
    use QuantFormat::*;
    let mixes = [(IQ1M, IQ1M), (IQ2XXS, IQ1M), (IQ2XS, IQ1M), (IQ2XXS, IQ2XXS), (IQ1M, IQ2XXS), (IQ2XXS, IQ2XS), (IQ2XS, IQ2XXS), (IQ2XS, IQ2XS)];
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|i| {
            let (gu, d) = mixes[i % mixes.len()];
            Exp { name: format!("synthetic {i}"), gu, d, gate: synth(gu, DIM * FF, &mut r), up: synth(gu, DIM * FF, &mut r), down: synth(d, DIM * FF, &mut r) }
        })
        .collect()
}

/// `n` experts spread over the layers, one after the other through the type mixes.
fn from_model(dir: &str, n: usize) -> Vec<Exp> {
    let shard = std::fs::read_dir(dir)
        .unwrap_or_else(|e| die(format!("{dir}: {e}")))
        .flatten()
        .map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains("-of-")) && p.extension().is_some_and(|x| x == "gguf"))
        .unwrap_or_else(|| die(format!("no split GGUF in {dir}")));
    let set = GgufSet::open(&shard).unwrap_or_else(|e| die(e));
    let mut mixes: Vec<((u32, u32), Vec<String>)> = Vec::new();
    for t in set.find("blk.#.ffn_gate_exps.weight") {
        let pre = t.name.trim_end_matches("ffn_gate_exps.weight").to_string();
        let d = set.require_tensor(&format!("{pre}ffn_down_exps.weight")).unwrap_or_else(|e| die(e));
        let key = (t.ty.id(), d.ty.id());
        match mixes.iter_mut().find(|m| m.0 == key) {
            Some(m) => m.1.push(pre),
            None => mixes.push((key, vec![pre])),
        }
    }
    (0..n)
        .map(|i| {
            let (key, layers) = &mixes[i % mixes.len()];
            let pre = &layers[(i / mixes.len()) % layers.len()];
            let e = (i as u64 * 53 + 11) % 384;
            let rd = |s: &str| {
                let t = set.require_tensor(&format!("{pre}{s}")).unwrap_or_else(|e| die(e));
                if t.dims.iter().take(2).product::<u64>() != (DIM * FF) as u64 {
                    die(format!("{} has another shape", t.name));
                }
                let mut v = vec![0u8; t.expert_len().unwrap_or_else(|e| die(e)) as usize];
                set.read_expert_into(t, e, &mut v).unwrap_or_else(|e| die(e));
                v
            };
            let f = |id| QuantFormat::from_ggml_type(id).unwrap_or_else(|e| die(e));
            Exp { name: format!("{pre}{e}"), gu: f(key.0), d: f(key.1), gate: rd("ffn_gate_exps.weight"), up: rd("ffn_up_exps.weight"), down: rd("ffn_down_exps.weight") }
        })
        .collect()
}

#[target_feature(enable = "avx2")]
unsafe fn fold_avx2(v: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let mut a = [_mm256_setzero_si256(); 4];
    for c in v.chunks_exact(128) {
        for (i, a) in a.iter_mut().enumerate() {
            *a = _mm256_add_epi64(*a, _mm256_loadu_si256(c.as_ptr().add(32 * i) as *const __m256i));
        }
    }
    let s = _mm256_add_epi64(_mm256_add_epi64(a[0], a[1]), _mm256_add_epi64(a[2], a[3]));
    _mm256_extract_epi64::<0>(s).wrapping_add(_mm256_extract_epi64::<2>(s)) as u64
}

fn fold(v: &[u8]) -> u64 {
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        unsafe { fold_avx2(v) }
    } else {
        v.chunks_exact(8).fold(0, |a, c| a.wrapping_add(u64::from_le_bytes(c.try_into().unwrap())))
    }
}

/// Busy share of all CPUs over 300 ms (what the other programs use now).
fn load() -> f64 {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        }
        let get = || {
            let (mut i, mut k, mut u) = (0u64, 0u64, 0u64);
            // SAFETY: three FILETIMEs (8 bytes each); kernel time includes idle time.
            unsafe { GetSystemTimes(&mut i, &mut k, &mut u) };
            (i, k + u)
        };
        let a = get();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let b = get();
        return 1.0 - (b.0 - a.0) as f64 / (b.1 - a.1).max(1) as f64;
    }
    #[cfg(not(windows))]
    f64::NAN
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).map(|i| args.get(i + 1).cloned().unwrap_or_else(|| die(format!("{k} needs a value"))));
    let list = |k: &str, d: &str| -> Vec<usize> {
        opt(k).unwrap_or(d.into()).split(',').map(|v| v.parse().unwrap_or_else(|_| die(format!("{k}: {v}")))).collect()
    };
    let (threads, rows) = (list("--threads", "4,8,16,24"), list("--rows", "1,2,4"));
    let one = |k: &str, d: &str| list(k, d)[0];
    let (per_call, n, reps) = (one("--per-call", "6").max(1), one("--experts", "24"), one("--reps", "5").max(1));
    let pin = args.iter().any(|a| a == "--pin");
    let gap = one("--gap-us", "0");
    let isa = if args.iter().any(|a| a == "--plain-avx2") { Isa::detect().min(Isa::Avx2) } else { Isa::detect() };
    let exps = match args.first() {
        Some(a) if a == "--synthetic" => synthetic(n),
        Some(a) if !a.starts_with("--") => from_model(a, n),
        _ => die("first argument: the model folder or --synthetic"),
    };
    let halves: Vec<[Exp; 2]> = if args.iter().any(|a| a == "--halves") { exps.iter().map(|e| [e.part(0, CUT), e.part(CUT, FF)]).collect() } else { Vec::new() };
    let total: usize = exps.iter().map(Exp::bytes).sum();
    let mut kinds: Vec<_> = exps.iter().map(|e| format!("{}/{}", e.gu, e.d)).collect();
    kinds.sort();
    kinds.dedup();
    let cores = cpu::cores();
    let fast = cores.iter().filter(|c| Some(c.1) == cores.first().map(|c| c.1)).count();
    println!("{} logical CPUs ({fast} of the highest class), kernels {isa:?}, busy before the run: {:.0}%", cores.len(), 100.0 * load());
    println!("{} experts ({} .. {}), {} type mixes, {:.1} MB, {per_call} experts a call, median of {reps}{}", exps.len(), exps[0].name, exps[exps.len() - 1].name, kinds.len(), total as f64 / 1e6, if pin { ", pinned, fastest cores first" } else { "" });
    println!("threads rows | exact ms/expert   GB/s  of read | q8 ms/expert   GB/s  of read | fine ms/expert  GB/s  of read | plain read GB/s");
    let mut rng = Rng(88172645463325252);
    let x: Vec<f32> = (0..8 * DIM).map(|_| (0..4).map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum()).collect();
    for &th in &threads {
        let order: Vec<usize> = if pin { cores.iter().map(|c| c.0).collect() } else { Vec::new() };
        if let (true, Some(&c)) = (pin, order.first()) {
            cpu::pin_thread(c);
        }
        let cfg = LaneConfig { threads: th, cores: order.get(1..).map(<[_]>::to_vec).unwrap_or_default(), spin_us: one("--spin-us", "200") as u64, dim: DIM, ff: FF, clamp: CLAMP, isa, ..Default::default() };
        let mut lane = Lane::new(cfg).unwrap_or_else(|e| die(e));
        for &t in &rows {
            let mut out = vec![0.0f32; t * DIM];
            let mut times = [vec![], vec![], vec![], vec![]];
            let w = &[0.25; 8][..t];
            let picks: Vec<Pick> = if halves.is_empty() { exps.iter().map(|e| Pick::new(e.view(), w)).collect() } else { halves.iter().map(|[a, b]| Pick::split(a.view(), b.view(), w)).collect() };
            let calls: Vec<&[Pick]> = picks.chunks(per_call).collect();
            // the kinds take turns, so that a busy moment of the machine hits them alike; the first round warms up
            for rep in 0..reps + 1 {
                for (k, times) in times.iter_mut().enumerate() {
                    if k == 3 {
                        let parts: Vec<&[u8]> = exps.iter().flat_map(|e| [&e.gate, &e.up, &e.down]).flat_map(|m| m.chunks(1 << 17)).collect();
                        let sink = AtomicU64::new(0);
                        let t0 = Instant::now();
                        lane.par_for(parts.len(), |i| {
                            sink.fetch_add(fold(parts[i]), Relaxed);
                        });
                        let dt = t0.elapsed().as_secs_f64();
                        std::hint::black_box(sink.load(Relaxed));
                        if rep > 0 {
                            times.push(dt);
                        }
                        continue;
                    }
                    let arith = [Arith::Exact, Arith::Q8, Arith::Fine][k];
                    let mut sum = 0.0;
                    for c in &calls {
                        let t0 = Instant::now();
                        while t0.elapsed().as_micros() < gap as u128 {
                            std::hint::spin_loop();
                        }
                        let t0 = Instant::now();
                        lane.run(&x[..t * DIM], c, arith, &mut out).unwrap_or_else(|e| die(e));
                        sum += t0.elapsed().as_secs_f64();
                    }
                    if rep > 0 {
                        times.push(sum);
                    }
                }
            }
            let [e, q, f, r] = times.each_mut().map(|t| median(t));
            let gb = total as f64 / 1e9;
            let show = |s: f64| format!("{:7.4}  {:7.1}  {:5.0}%", 1e3 * s / exps.len() as f64, gb / s, 100.0 * r / s);
            println!("{th:7} {t:4} |        {} |     {} |       {} | {:7.1}", show(e), show(q), show(f), gb / r);
        }
    }
    println!("busy after the run: {:.0}%", 100.0 * load());
}
