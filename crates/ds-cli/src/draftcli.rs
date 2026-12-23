//! `dsrs ref-draft`: the CPU trunk writes greedily, the CPU DSpark drafter proposes 5 tokens at every position, and
//! the drafts are compared with what the trunk really writes. Mutants run beside the real drafter on the same trunk
//! tokens (each with its own window rows).

use crate::refcli::{shards, tokenizer};
use ds_ref::dspark::{Draft, Drafter, Ring, NOISE_TOKEN};
use ds_ref::{mat, ops, Model, Options, State};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "dsrs ref-draft --gguf <model dir> --prompt \"<text>\" [--prompt ...] [--max-tokens 80] [--threads 8]
               [--draft-gguf <file>] [--dump DIR] [--mutants noise,taps,ring]
  Drafts are asked at each of the first --max-tokens generated positions; the trunk writes 5 tokens more for the truth.
  --mutants  noise: the noise positions carry token 1000; taps: taps of layers 34..36 instead of 37..39;
             ring: no window rows from the taps (the block sees only itself)
  --dump     per prompt DIR/p<i>/: taps, seed output, new ring rows, per-block streams, logits top-5, drafts, confidences";

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Real,
    Noise,
    Taps,
    NoRing,
}

impl Variant {
    fn name(self) -> &'static str {
        match self {
            Variant::Real => "real",
            Variant::Noise => "mutant noise",
            Variant::Taps => "mutant taps",
            Variant::NoRing => "mutant ring",
        }
    }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn put(dir: &Path, name: &str, b: &[u8]) -> Result<(), String> {
    std::fs::write(dir.join(name), b).map_err(|e| format!("{name}: {e}"))
}

fn dump_draft(dir: &Path, p0: usize, y: u32, r: &Draft) -> Result<(), String> {
    put(dir, &format!("p{p0}.blocks.f32"), &r.streams.iter().flat_map(|s| f32s(s)).collect::<Vec<_>>())?;
    put(dir, &format!("p{p0}.x.f32"), &f32s(&r.x))?;
    let picks: Vec<u8> = r.picks.iter().flatten().flatten().flat_map(|&e| (e as i16).to_le_bytes()).collect();
    put(dir, &format!("p{p0}.picks.i16"), &picks)?;
    let top: Vec<String> = r.top5.iter().map(|t| format!("[{}]", t.iter().map(|(i, l)| format!("[{i},{l}]")).collect::<Vec<_>>().join(","))).collect();
    let j = format!("{{\"p0\": {p0}, \"y\": {y}, \"drafts\": {:?}, \"conf\": {:?}, \"top5\": [{}]}}\n", r.tokens, r.conf, top.join(","));
    put(dir, &format!("p{p0}.draft.json"), j.as_bytes())
}

/// Counts over rounds: `(drafts, truth)` for the positions where all 5 truths exist.
fn report(name: &str, rounds: &[(Vec<u32>, Vec<f32>, Vec<u32>)]) {
    let n = rounds.len();
    if n == 0 {
        return;
    }
    let mut right = [0usize; 5];
    let mut chain = [0usize; 5];
    let mut len = 0usize;
    for (d, _, t) in rounds {
        let lead = d.iter().zip(t).take_while(|(a, b)| a == b).count();
        len += lead;
        for k in 0..5 {
            right[k] += (d[k] == t[k]) as usize;
            chain[k] += (lead > k) as usize;
        }
    }
    println!("== {name}: {n} rounds");
    for k in 0..5 {
        let base = if k == 0 { n } else { chain[k - 1] };
        println!(
            "   draft {}: right {:>3}/{n} = {:5.1}%   given 1..{} right {:>3}/{base} = {:5.1}%",
            k + 1,
            right[k],
            100.0 * right[k] as f64 / n as f64,
            k,
            chain[k],
            100.0 * chain[k] as f64 / base.max(1) as f64
        );
    }
    println!("   mean accepted length (leading right drafts of 5): {:.3}", len as f64 / n as f64);
}

/// The Strata engine's round policy on the same drafts: keep drafts while confidence >= 0.5, the next round starts after
/// the accepted ones and the trunk's own token. Returns (rounds, verified, accepted, tokens).
fn policy(rounds: &[(Vec<u32>, Vec<f32>, Vec<u32>)]) -> [usize; 4] {
    let mut s = [0usize; 4];
    let mut i = 0;
    while i < rounds.len() {
        let (d, c, t) = &rounds[i];
        let kept = c.iter().take_while(|&&c| c >= 0.5).count();
        let acc = d.iter().zip(t).take(kept).take_while(|(a, b)| a == b).count();
        s[0] += 1;
        s[1] += kept;
        s[2] += acc;
        s[3] += acc + 1;
        i += acc + 1;
    }
    s
}

fn print_policy(name: &str, s: [usize; 4]) {
    println!(
        "   {name}, conf >= 0.5 rounds: {} rounds, verified {}, accepted {} ({:.1}%), {:.2} tokens/round",
        s[0],
        s[1],
        s[2],
        100.0 * s[2] as f64 / s[1].max(1) as f64,
        s[3] as f64 / s[0].max(1) as f64
    );
}

struct Args {
    gguf: PathBuf,
    draft: Option<PathBuf>,
    prompts: Vec<String>,
    max_tokens: usize,
    threads: usize,
    dump: Option<PathBuf>,
    variants: Vec<Variant>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args { gguf: PathBuf::new(), draft: None, prompts: Vec::new(), max_tokens: 80, threads: 8, dump: None, variants: vec![Variant::Real] };
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let mut v = || it.next().cloned().ok_or_else(|| format!("{k} needs a value"));
        match k.as_str() {
            "--gguf" => a.gguf = PathBuf::from(v()?),
            "--draft-gguf" => a.draft = Some(PathBuf::from(v()?)),
            "--prompt" => a.prompts.push(v()?),
            "--max-tokens" => a.max_tokens = v()?.parse().map_err(|_| "--max-tokens")?,
            "--threads" => a.threads = v()?.parse().map_err(|_| "--threads")?,
            "--dump" => a.dump = Some(PathBuf::from(v()?)),
            "--mutants" => {
                for m in v()?.split(',') {
                    a.variants.push(match m {
                        "noise" => Variant::Noise,
                        "taps" => Variant::Taps,
                        "ring" => Variant::NoRing,
                        o => return Err(format!("unknown mutant {o}")),
                    });
                }
            }
            "--help" | "-h" => return Err(String::new()),
            o => return Err(format!("unknown argument {o}")),
        }
    }
    if a.gguf.as_os_str().is_empty() || a.prompts.is_empty() {
        return Err("--gguf and --prompt are required".into());
    }
    Ok(a)
}

pub fn run(args: &[String]) {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {e}");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run_inner(&a) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// The DSpark GGUF of a model folder.
fn find_draft(dir: &Path) -> Result<PathBuf, String> {
    std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().and_then(|s| s.to_str()).map_or(false, |n| n.ends_with("DSpark.gguf")))
        .ok_or_else(|| format!("no *DSpark.gguf in {}", dir.display()))
}

fn run_inner(a: &Args) -> Result<(), String> {
    mat::set_threads(a.threads);
    let t0 = Instant::now();
    let model = Model::load(&shards(&a.gguf)?, Options::default(), &mut |_| {})?;
    let dpath = match &a.draft {
        Some(p) => p.clone(),
        None => find_draft(&a.gguf)?,
    };
    let dr = Drafter::load(&dpath, &model)?;
    println!("loaded in {:.1} s, threads {}, taps of layers {:?}, block {}", t0.elapsed().as_secs_f64(), a.threads, dr.target_layers, dr.block_size);
    if dr.block_size != 5 {
        return Err("this command expects blocks of 5".into());
    }
    let tok = tokenizer(&model.set)?;
    println!("noise token {NOISE_TOKEN} = {:?}", tok.decode_lossy(&[NOISE_TOKEN]).unwrap_or_default());
    let mut all: Vec<Vec<(Vec<u32>, Vec<f32>, Vec<u32>)>> = vec![Vec::new(); a.variants.len()];
    let mut all_policy = vec![[0usize; 4]; a.variants.len()];
    for (pi, prompt) in a.prompts.iter().enumerate() {
        let ids = tok.encode(&format!("<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>"), true);
        let dir = a.dump.as_ref().map(|d| d.join(format!("p{pi}")));
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        println!("\nprompt {pi} ({} tokens): {prompt}", ids.len());
        let eos = tok.eos_id();
        let mut st = State::default();
        let mut rings = vec![Ring::default(); a.variants.len()];
        let mut out: Vec<u32> = Vec::new();
        // per generated position i (token out[i] not fed yet): the drafts of every variant
        let mut drafts: Vec<Vec<(Vec<u32>, Vec<f32>)>> = vec![Vec::new(); a.variants.len()];
        let mut feed = 0usize;
        let t1 = Instant::now();
        loop {
            let id = if feed < ids.len() { ids[feed] } else { out[feed - ids.len()] };
            let (logits, tr) = model.forward(&mut st, id, true)?;
            for (vi, &v) in a.variants.iter().enumerate() {
                if v == Variant::NoRing {
                    rings[vi].rows = vec![Vec::new(); 3];
                    continue;
                }
                let taps = dr.taps(&model, &tr.hidden, if v == Variant::Taps { -3 } else { 0 });
                let u = dr.seed(&model, &mut rings[vi], &taps);
                if let (Some(d), Variant::Real) = (&dir, v) {
                    put(d, &format!("p{feed}.taps.f32"), &f32s(&taps))?;
                    put(d, &format!("p{feed}.seed.f32"), &f32s(&u))?;
                    let rows: Vec<u8> = rings[vi].rows.iter().flat_map(|r| f32s(&r[feed])).collect();
                    put(d, &format!("p{feed}.ring.f32"), &rows)?;
                }
            }
            feed += 1;
            if feed < ids.len() {
                continue;
            }
            if out.len() >= a.max_tokens + 5 {
                break;
            }
            let lp = ops::log_softmax(&logits);
            let y = (0..lp.len()).max_by(|&x, &z| lp[x].partial_cmp(&lp[z]).unwrap().then(z.cmp(&x))).unwrap() as u32;
            out.push(y);
            if Some(y) == eos {
                break;
            }
            if out.len() <= a.max_tokens {
                for (vi, &v) in a.variants.iter().enumerate() {
                    // the no-ring mutant still drafts at position `feed`, but with an empty window
                    let r = dr.draft(&model, &rings[vi], y, if v == Variant::Noise { 1000 } else { NOISE_TOKEN })?;
                    if let (Some(d), Variant::Real) = (&dir, v) {
                        dump_draft(d, feed, y, &r)?;
                    }
                    if v == Variant::Real {
                        eprintln!("pos {feed} y {y} {:?} drafts {:?} conf {:.2?} ({:.0} s)", tok.decode_lossy(&[y]).unwrap_or_default(), r.tokens, r.conf, t1.elapsed().as_secs_f64());
                    }
                    drafts[vi].push((r.tokens, r.conf));
                }
            }
        }
        println!("trunk text: {:?}", tok.decode_lossy(&out).unwrap_or_default());
        println!("trunk ids: {out:?}");
        println!("time {:.0} s for {} fed tokens", t1.elapsed().as_secs_f64(), feed);
        for (vi, &v) in a.variants.iter().enumerate() {
            let rounds: Vec<(Vec<u32>, Vec<f32>, Vec<u32>)> = drafts[vi]
                .iter()
                .enumerate()
                .filter(|(i, _)| i + 6 <= out.len())
                .map(|(i, (d, c))| (d.clone(), c.clone(), out[i + 1..i + 6].to_vec()))
                .collect();
            report(&format!("prompt {pi} {}", v.name()), &rounds);
            let s = policy(&rounds);
            print_policy(v.name(), s);
            for k in 0..4 {
                all_policy[vi][k] += s[k];
            }
            all[vi].extend(rounds);
        }
    }
    println!("\n==== all prompts");
    for (vi, &v) in a.variants.iter().enumerate() {
        report(v.name(), &all[vi]);
        print_policy(v.name(), all_policy[vi]);
    }
    Ok(())
}
