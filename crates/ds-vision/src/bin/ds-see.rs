//! `ds-see`: show DeepSeek V4.1 Flash a picture on the CPU. The picture tower of `ds-vision` makes the span rows, the
//! trunk of `ds-ref` reads them in a chat prompt and answers greedily (no thinking block). Slow: seconds a position.

use ds_ref::{mat, ops, Model, Options, State};
use ds_vision::{to_bf16, unbf16, Tower, Variant};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "usage: ds-see --picture FILE.ppm|FILE.rgb [--size WxH] [--prompt TEXT]
  [--model-dir DIR] [--mmproj FILE] [--threads 8] [--max-tokens 48]
  [--encode-only] [--save-rows FILE] [--compare FILE]
  [--variant swap-axes|no-newline|silu-aligner|tanh-gelu]...
The picture's sides must be multiples of 14 (the server sends multiples of 42). Rows are BF16, little endian.";

const DIR: &str = "models/DeepSeek-V4.1-Flash";

struct Args {
    picture: PathBuf,
    size: Option<(usize, usize)>,
    prompt: String,
    dir: PathBuf,
    mmproj: Option<PathBuf>,
    threads: usize,
    max_tokens: usize,
    encode_only: bool,
    save_rows: Option<PathBuf>,
    compare: Option<PathBuf>,
    variant: Variant,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        picture: PathBuf::new(),
        size: None,
        prompt: String::new(),
        dir: PathBuf::from(DIR),
        mmproj: None,
        threads: 8,
        max_tokens: 48,
        encode_only: false,
        save_rows: None,
        compare: None,
        variant: Variant::default(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| format!("{k} needs a value"));
        let num = |s: String| s.parse::<usize>().map_err(|_| format!("{s}: not a number"));
        match k.as_str() {
            "--picture" => a.picture = v()?.into(),
            "--size" => {
                let s = v()?;
                let (w, h) = s.split_once('x').ok_or("--size is WxH")?;
                a.size = Some((num(w.into())?, num(h.into())?));
            }
            "--prompt" => a.prompt = v()?,
            "--model-dir" => a.dir = v()?.into(),
            "--mmproj" => a.mmproj = Some(v()?.into()),
            "--threads" => a.threads = num(v()?)?.max(1),
            "--max-tokens" => a.max_tokens = num(v()?)?,
            "--encode-only" => a.encode_only = true,
            "--save-rows" => a.save_rows = Some(v()?.into()),
            "--compare" => a.compare = Some(v()?.into()),
            "--variant" => match v()?.as_str() {
                "swap-axes" => a.variant.swap_axes = true,
                "no-newline" => a.variant.no_newline = true,
                "silu-aligner" => a.variant.silu_aligner = true,
                "tanh-gelu" => a.variant.tanh_gelu = true,
                o => return Err(format!("unknown variant {o}")),
            },
            o => return Err(format!("unknown argument {o}")),
        }
    }
    if a.picture.as_os_str().is_empty() || (a.prompt.is_empty() && !a.encode_only) {
        return Err("--picture and --prompt are required".into());
    }
    Ok(a)
}

/// `(rgb, width, height)` of a binary PPM (PPM P6, 255) or of raw RGB with `--size`.
fn read_picture(path: &Path, size: Option<(usize, usize)>) -> Result<(Vec<u8>, usize, usize), String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !b.starts_with(b"P6") {
        let (w, h) = size.ok_or("raw RGB needs --size WxH")?;
        return Ok((b, w, h));
    }
    let mut at = 2;
    let mut head = [0usize; 3];
    for n in &mut head {
        loop {
            match b.get(at) {
                Some(b'#') => at += b[at..].iter().position(|&c| c == b'\n').ok_or("PPM: comment without an end")?,
                Some(c) if c.is_ascii_whitespace() => at += 1,
                _ => break,
            }
        }
        let len = b[at..].iter().take_while(|c| c.is_ascii_digit()).count();
        *n = std::str::from_utf8(&b[at..at + len]).unwrap().parse().map_err(|_| "PPM: bad header")?;
        at += len;
    }
    if head[2] != 255 {
        return Err("PPM: only 8 bits".into());
    }
    Ok((b.get(at + 1..).ok_or("PPM: no pixels")?.to_vec(), head[0], head[1]))
}

/// The trunk shards `*-NNNNN-of-MMMMM.gguf` of the folder, in order.
fn shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let no = name.strip_suffix(".gguf").and_then(|n| n.rsplit_once("-of-")).and_then(|(n, _)| n.rsplit_once('-'));
        if let Some(n) = no.and_then(|(_, n)| n.parse::<u32>().ok()) {
            v.push((n, p));
        }
    }
    v.sort();
    Ok(v.into_iter().map(|x| x.1).collect())
}

fn mmproj_of(dir: &Path) -> Result<PathBuf, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    rd.filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with("mmproj-") && n.ends_with(".gguf")))
        .ok_or_else(|| format!("{}: no mmproj-*.gguf", dir.display()))
}

fn tokenizer(set: &ds_gguf::GgufSet) -> Result<ds_tok::Tokenizer, String> {
    let m = set.metadata();
    let s = |e: ds_gguf::Error| e.to_string();
    let tokens = set.read_string_array("tokenizer.ggml.tokens").map_err(s)?;
    let types = set.read_array("tokenizer.ggml.token_type").map_err(s)?.into_i32().map_err(s)?;
    let merges = set.read_string_array("tokenizer.ggml.merges").map_err(s)?;
    let mut cfg = ds_tok::TokenizerConfig::new(m.get_str("tokenizer.ggml.pre").map_err(s)?);
    cfg.bos_id = m.get_uint("tokenizer.ggml.bos_token_id").ok().map(|v| v as u32);
    cfg.eos_id = m.get_uint("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);
    ds_tok::Tokenizer::new(&tokens, &types, &merges, &cfg).map_err(|e| e.to_string())
}

fn compare(rows: &[f32], other: &Path, width: usize) -> Result<(), String> {
    let b = std::fs::read(other).map_err(|e| format!("{}: {e}", other.display()))?;
    let o = unbf16(&b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>());
    if o.len() != rows.len() {
        println!("compare: {} rows here, {} in {}", rows.len() / width, o.len() / width, other.display());
        return Ok(());
    }
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
    let cos: Vec<f64> = rows.chunks(width).zip(o.chunks(width)).map(|(a, b)| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()).collect();
    let max = rows.iter().zip(&o).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let diff: Vec<f32> = rows.iter().zip(&o).map(|(a, b)| a - b).collect();
    println!(
        "compare with {}: cosine per row mean {:.6} min {:.6}, max |difference| {max}, rms difference / rms {:.6}",
        other.display(),
        cos.iter().sum::<f64>() / cos.len() as f64,
        cos.iter().cloned().fold(1.0, f64::min),
        (dot(&diff, &diff) / dot(&o, &o)).sqrt()
    );
    Ok(())
}

fn run(a: &Args) -> Result<(), String> {
    let (rgb, w, h) = read_picture(&a.picture, a.size)?;
    let mmproj = match &a.mmproj {
        Some(p) => p.clone(),
        None => mmproj_of(&a.dir)?,
    };
    // the tower is dropped before the trunk is loaded
    let (rows, width) = {
        let t0 = Instant::now();
        let tower = Tower::load(&mmproj)?;
        let load = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let rows = tower.encode(&rgb, w, h, a.threads, a.variant)?;
        println!(
            "picture {w} x {h}: {} positions; encoder load {load:.1} s, encode {:.1} s on {} threads, weights {:.2} GB; {:?}",
            rows.len() / tower.cfg.out,
            t1.elapsed().as_secs_f64(),
            a.threads,
            tower.weight_bytes() as f64 / 1e9,
            a.variant
        );
        (rows, tower.cfg.out)
    };
    if let Some(p) = &a.save_rows {
        let b: Vec<u8> = to_bf16(&rows).iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(p, b).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    if let Some(p) = &a.compare {
        compare(&rows, p, width)?;
    }
    if a.encode_only {
        return Ok(());
    }

    mat::set_threads(a.threads);
    let t0 = Instant::now();
    let model = Model::load(&shards(&a.dir)?, Options::default(), &mut |_| {})?;
    println!("trunk loaded in {:.1} s ({:.2} GB of dense weights)", t0.elapsed().as_secs_f64(), model.ram_bytes as f64 / 1e9);
    let tok = tokenizer(&model.set)?;
    let image = tok.token_id("<｜deepseek_image｜>").ok_or("no image token in the vocabulary")?;
    // what the chat template writes for [picture, text] with thinking off; the user's text is not read as special tokens
    let head = tok.encode("<｜begin▁of▁sentence｜><｜User｜>", true);
    let mut tail = tok.encode(&format!("\n\n{}", a.prompt), false);
    tail.extend(tok.encode("<｜Assistant｜></think>", true));

    let mut st = State::default();
    let mut logits = Vec::new();
    let start = Instant::now();
    for &id in &head {
        logits = model.forward(&mut st, id, false)?.0;
    }
    let span = rows.len() / width;
    for (i, row) in rows.chunks_exact(width).enumerate() {
        logits = model.forward_picture(&mut st, image, row, false)?.0;
        if (i + 1) % 25 == 0 || i + 1 == span {
            eprintln!("picture position {}/{span} ({:.0} s)", i + 1, start.elapsed().as_secs_f64());
        }
    }
    for &id in &tail {
        logits = model.forward(&mut st, id, false)?.0;
    }
    let n = st.tokens.len();
    println!("prompt: {n} positions in {:.0} s ({:.2} s each)", start.elapsed().as_secs_f64(), start.elapsed().as_secs_f64() / n as f64);
    println!("question: {}", a.prompt);

    let lp = ops::log_softmax(&logits);
    let mut order: Vec<usize> = (0..lp.len()).collect();
    order.sort_by(|&x, &y| lp[y].total_cmp(&lp[x]));
    let top: Vec<String> = order[..5].iter().map(|&i| format!("{:?}={:.3}", tok.decode_lossy(&[i as u32]).unwrap_or_default(), lp[i].exp())).collect();
    println!("first token, top 5: {}", top.join("  "));

    let gen = Instant::now();
    let mut out = Vec::new();
    for _ in 0..a.max_tokens {
        let next = (0..logits.len()).fold(0, |b, i| if logits[i] > logits[b] { i } else { b }) as u32;
        if Some(next) == tok.eos_id() {
            break;
        }
        out.push(next);
        eprint!("{}", tok.decode_lossy(&[next]).unwrap_or_default());
        std::io::stderr().flush().ok();
        if out.len() < a.max_tokens {
            logits = model.forward(&mut st, next, false)?.0;
        }
    }
    eprintln!();
    println!("answer ({} tokens, {:.0} s): {:?}", out.len(), gen.elapsed().as_secs_f64(), tok.decode_lossy(&out).unwrap_or_default());
    Ok(())
}

fn main() {
    let r = parse().map_err(|e| format!("{e}\n{USAGE}")).and_then(|a| run(&a));
    if let Err(e) = r {
        eprintln!("ds-see: {e}");
        std::process::exit(1);
    }
}
