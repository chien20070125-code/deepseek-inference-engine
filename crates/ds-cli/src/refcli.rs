//! `dsrs ref-generate`: text from the CPU reference forward pass (crate ds-ref).

use ds_ref::{mat, ops, Model, Options, State, Trace};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "dsrs ref-generate --gguf <model dir> --prompt \"<text>\" [--max-tokens 24] [--temp 0] [--seed 0]
                   [--threads 12] [--dump-dir DIR] [--dump-pos 0,5,..] [--dump-detail] [--raw] [--score] [--stats]
                   [--no-engram] [--no-compressed] [--ix-topk N (test only)] [--act-int8] [--expert-f32]
  --act-int8  (sensitivity) round the input of every quantised mat-vec to int8 per 32, as the Strata engine does
  --expert-f32 (sensitivity) expert products accumulate in plain f32 instead of f64 partial sums
  --dump-detail  with --dump-dir also write attention output, the streams after the attention half, the MoE output and the
              compressed rows attended of every block (large: about 3.7 MB per position)
  --raw       tokenise the prompt as plain text after <bos> (no chat template)
  --score     report the mean log-probability of every prompt token after the first (no generation unless --max-tokens)
  --stats     per-layer statistics of the last fed token (stream norm, rows attended, max attention weight, experts)
  --dump-dir  write hidden states (after every block), router picks and logits of the --dump-pos positions
              (default: every position) as raw little-endian files plus index.json";

struct Args {
    gguf: PathBuf,
    prompt: String,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    threads: usize,
    dump_dir: Option<PathBuf>,
    dump_pos: Option<Vec<usize>>,
    raw: bool,
    dump_detail: bool,
    score: bool,
    stats: bool,
    opts: Options,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        gguf: PathBuf::new(),
        prompt: String::new(),
        max_tokens: 24,
        temp: 0.0,
        seed: 0,
        threads: 12,
        dump_dir: None,
        dump_pos: None,
        raw: false,
        dump_detail: false,
        score: false,
        stats: false,
        opts: Options::default(),
    };
    let mut i = 0;
    let mut have_max = false;
    while i < args.len() {
        let v = |i: usize| args.get(i + 1).cloned().ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--gguf" => { a.gguf = PathBuf::from(v(i)?); i += 1; }
            "--prompt" => { a.prompt = v(i)?; i += 1; }
            "--max-tokens" => { a.max_tokens = v(i)?.parse().map_err(|_| "--max-tokens")?; have_max = true; i += 1; }
            "--temp" => { a.temp = v(i)?.parse().map_err(|_| "--temp")?; i += 1; }
            "--seed" => { a.seed = v(i)?.parse().map_err(|_| "--seed")?; i += 1; }
            "--threads" => { a.threads = v(i)?.parse().map_err(|_| "--threads")?; i += 1; }
            "--dump-dir" => { a.dump_dir = Some(PathBuf::from(v(i)?)); i += 1; }
            "--dump-pos" => {
                a.dump_pos = Some(v(i)?.split(',').map(|s| s.trim().parse().map_err(|_| "--dump-pos".to_string())).collect::<Result<_, _>>()?);
                i += 1;
            }
            "--raw" => a.raw = true,
            "--dump-detail" => a.dump_detail = true,
            "--score" => a.score = true,
            "--stats" => a.stats = true,
            "--no-engram" => a.opts.no_engram = true,
            "--act-int8" => mat::set_act_int8(true),
            "--expert-f32" => mat::set_expert_f32(true),
            "--no-compressed" => a.opts.no_compressed = true,
            "--ix-topk" => { a.opts.ix_topk = Some(v(i)?.parse().map_err(|_| "--ix-topk")?); i += 1; }
            "--help" | "-h" => return Err(String::new()),
            o => return Err(format!("unknown argument {o}")),
        }
        i += 1;
    }
    if a.score && !have_max {
        a.max_tokens = 0;
    }
    if a.gguf.as_os_str().is_empty() || a.prompt.is_empty() {
        return Err("--gguf and --prompt are required".into());
    }
    Ok(a)
}

/// The trunk shards of a model directory: `*-NNNNN-of-MMMMM.gguf`, sorted by NNNNN (names differ between shards in
/// the some re-packed sets, so the directory scan of ds-gguf cannot be used).
pub(crate) fn shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<(u32, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if !name.ends_with(".gguf") {
            continue;
        }
        if let Some(i) = name.rfind("-of-") {
            let num = &name[..i];
            if let Some(j) = num.rfind('-') {
                if let Ok(n) = num[j + 1..].parse::<u32>() {
                    v.push((n, p));
                }
            }
        }
    }
    v.sort();
    if v.is_empty() {
        return Err(format!("no *-NNNNN-of-MMMMM.gguf files in {}", dir.display()));
    }
    Ok(v.into_iter().map(|x| x.1).collect())
}

/// `dsrs ids <model dir> <list>`: token ids of texts for `gpu-generate --score-ids`; a line of the list: name TAB most tokens TAB path.
pub fn ids(a: &[String]) {
    let set = ds_gguf::GgufSet::open_paths(&shards(std::path::Path::new(&a[0])).unwrap()).unwrap();
    let tok = tokenizer(&set).unwrap();
    for l in std::fs::read_to_string(&a[1]).unwrap().lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        let text = std::fs::read_to_string(f[2]).unwrap().replace("\r\n", "\n");
        let mut ids = tok.encode(&text, false);
        ids.truncate(f[1].parse().unwrap());
        println!("{} 1 0 {}", f[0], ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    }
}

pub fn tokenizer(set: &ds_gguf::GgufSet) -> Result<ds_tok::Tokenizer, String> {
    let m = set.metadata();
    let tokens = set.read_string_array("tokenizer.ggml.tokens").map_err(|e| e.to_string())?;
    let types = set.read_array("tokenizer.ggml.token_type").map_err(|e| e.to_string())?.into_i32().map_err(|e| e.to_string())?;
    let merges = set.read_string_array("tokenizer.ggml.merges").map_err(|e| e.to_string())?;
    let mut cfg = ds_tok::TokenizerConfig::new(m.get_str("tokenizer.ggml.pre").map_err(|e| e.to_string())?);
    cfg.bos_id = m.get_uint("tokenizer.ggml.bos_token_id").ok().map(|v| v as u32);
    cfg.eos_id = m.get_uint("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);
    ds_tok::Tokenizer::new(&tokens, &types, &merges, &cfg).map_err(|e| e.to_string())
}

fn piece(tok: &ds_tok::Tokenizer, id: u32) -> String {
    format!("{:?}", tok.decode_lossy(&[id]).unwrap_or_default())
}

fn top5(tok: &ds_tok::Tokenizer, lp: &[f32]) -> String {
    let mut v: Vec<usize> = (0..lp.len()).collect();
    v.select_nth_unstable_by(5, |&a, &b| lp[b].partial_cmp(&lp[a]).unwrap().then(a.cmp(&b)));
    v.truncate(5);
    v.sort_by(|&a, &b| lp[b].partial_cmp(&lp[a]).unwrap().then(a.cmp(&b)));
    v.iter().map(|&i| format!("{}:{}={:.4}", i, piece(tok, i as u32), (lp[i] as f64).exp())).collect::<Vec<_>>().join("  ")
}

fn write_f32(path: &Path, v: &[f32]) -> std::io::Result<()> {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, b)
}

fn stats(m: &Model, tr: &Trace) {
    println!("layer  stream_norm  rows  max_attn  engram_gates            experts (weight)");
    for l in 0..tr.norms.len() {
        let (rows, mw) = tr.attn[l];
        let g = tr.engram_gates[l].as_ref().map(|g| g.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",")).unwrap_or_default();
        let (pk, w) = &tr.route[l];
        let ex = pk.iter().zip(w).map(|(e, w)| format!("{e}({w:.2})")).collect::<Vec<_>>().join(" ");
        println!("{l:>5}  {:>11.2}  {rows:>4}  {mw:>8.3}  {g:<22}  {ex}", tr.norms[l]);
    }
    let _ = m;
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

fn run_inner(a: &Args) -> Result<(), String> {
    mat::set_threads(a.threads);
    let paths = shards(&a.gguf)?;
    let t0 = Instant::now();
    let model = Model::load(&paths, a.opts.clone(), &mut |s| {
        if s.ends_with(" 0") || s.ends_with("39") || s.contains("head") {
            eprintln!("{s} ({:.1} s)", t0.elapsed().as_secs_f64());
        }
    })?;
    println!("loaded in {:.1} s: {:.2} GB of dense weights in RAM, threads {}", t0.elapsed().as_secs_f64(), model.ram_bytes as f64 / 1e9, a.threads);
    let tok = tokenizer(&model.set)?;
    let text = if a.raw {
        format!("<｜begin▁of▁sentence｜>{}", a.prompt)
    } else {
        format!("<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜></think>", a.prompt)
    };
    let ids = tok.encode(&text, true);
    println!("prompt tokens ({}): {:?}", ids.len(), ids);
    let eos = tok.eos_id();
    let mut st = State::default();
    let mut dump_index: Vec<String> = Vec::new();
    if let Some(d) = &a.dump_dir {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let want_dump = |p: usize| a.dump_dir.is_some() && a.dump_pos.as_ref().map_or(true, |v| v.contains(&p));
    let do_dump = |p: usize, id: u32, logits: &[f32], tr: &Trace, idx: &mut Vec<String>| -> Result<(), String> {
        let d = a.dump_dir.as_ref().unwrap();
        let hid: Vec<f32> = tr.hidden.iter().flatten().copied().collect();
        write_f32(&d.join(format!("hidden_p{p}.f32")), &hid).map_err(|e| e.to_string())?;
        write_f32(&d.join(format!("logits_p{p}.f32")), logits).map_err(|e| e.to_string())?;
        let picks: Vec<u8> = tr.route.iter().flat_map(|(pk, _)| pk.iter().flat_map(|&e| (e as i16).to_le_bytes())).collect();
        std::fs::write(d.join(format!("route_p{p}.i16")), picks).map_err(|e| e.to_string())?;
        let w: Vec<f32> = tr.route.iter().flat_map(|(_, w)| w.iter().copied()).collect();
        write_f32(&d.join(format!("routew_p{p}.f32")), &w).map_err(|e| e.to_string())?;
        // review addition: small per-block values (HC mixes and the lagged pre vector), always written
        let mix: Vec<f32> = tr.detail.iter().flat_map(|x| x.a_mix.iter().chain(&x.f_mix).copied()).collect();
        write_f32(&d.join(format!("mix_p{p}.f32")), &mix).map_err(|e| e.to_string())?;
        let prein: Vec<f32> = tr.detail.iter().flat_map(|x| x.pre_in.iter().copied()).collect();
        write_f32(&d.join(format!("prein_p{p}.f32")), &prein).map_err(|e| e.to_string())?;
        if a.dump_detail {
            let cat = |f: &dyn Fn(&ds_ref::LayerDetail) -> &Vec<f32>| -> Vec<f32> { tr.detail.iter().flat_map(|x| f(x).iter().copied()).collect() };
            write_f32(&d.join(format!("attnout_p{p}.f32")), &cat(&|x| &x.attn_out)).map_err(|e| e.to_string())?;
            write_f32(&d.join(format!("mid_p{p}.f32")), &cat(&|x| &x.mid)).map_err(|e| e.to_string())?;
            write_f32(&d.join(format!("moeout_p{p}.f32")), &cat(&|x| &x.moe_out)).map_err(|e| e.to_string())?;
            let eg: Vec<f32> = tr.detail.iter().flat_map(|x| x.engram_in.iter().copied()).collect();
            write_f32(&d.join(format!("engram_in_p{p}.f32")), &eg).map_err(|e| e.to_string())?;
            let egg: Vec<f32> = tr.detail.iter().flat_map(|x| x.engram_gates.iter().copied()).collect();
            write_f32(&d.join(format!("engram_gate_p{p}.f32")), &egg).map_err(|e| e.to_string())?;
            let txt: String = tr.detail.iter().enumerate().map(|(l, x)| format!("{l}: {:?}\n", x.comp_rows)).collect();
            std::fs::write(d.join(format!("comprows_p{p}.txt")), txt).map_err(|e| e.to_string())?;
        }
        idx.push(format!(
            "    {{\"pos\": {p}, \"token\": {id}, \"hidden\": \"hidden_p{p}.f32\", \"mix\": \"mix_p{p}.f32\", \"pre_in\": \"prein_p{p}.f32\", \"logits\": \"logits_p{p}.f32\", \"route\": \"route_p{p}.i16\", \"route_w\": \"routew_p{p}.f32\"}}"
        ));
        Ok(())
    };
    // prompt
    let mut logits = Vec::new();
    let mut tr = Trace::default();
    let mut lp_sum = 0.0f64;
    let mut lp_n = 0usize;
    let tp = Instant::now();
    for (p, &id) in ids.iter().enumerate() {
        if a.score && p > 0 {
            let lp = ops::log_softmax(&logits);
            lp_sum += lp[id as usize] as f64;
            lp_n += 1;
            println!("score p={p} id={id} {} logp={:.6}", piece(&tok, id), lp[id as usize]);
        }
        let ts = Instant::now();
        let (lg, t) = model.forward(&mut st, id, want_dump(p))?;
        if want_dump(p) {
            do_dump(p, id, &lg, &t, &mut dump_index)?;
        }
        logits = lg;
        tr = t;
        eprintln!("prompt token {p}/{} id {id}: {:.2} s", ids.len(), ts.elapsed().as_secs_f64());
    }
    let prompt_s = tp.elapsed().as_secs_f64();
    println!("prompt: {} tokens in {:.1} s ({:.2} s/token)", ids.len(), prompt_s, prompt_s / ids.len() as f64);
    if a.score && lp_n > 0 {
        let mean = lp_sum / lp_n as f64;
        println!("SCORE: {lp_n} tokens, mean log-prob {mean:.6} nats, perplexity {:.4}", (-mean).exp());
    }
    // generation
    let mut sampler = ds_sample::Sampler::new(ds_sample::SamplerConfig { temperature: a.temp, seed: a.seed, ..Default::default() })
        .map_err(|e| e.to_string())?;
    let mut out: Vec<u32> = Vec::new();
    let mut hist: Vec<u32> = ids.clone();
    let tg = Instant::now();
    for step in 0..a.max_tokens {
        let lp = ops::log_softmax(&logits);
        let next = sampler.sample(&logits, &hist).map_err(|e| e.to_string())?.id;
        println!("step {step}: id {next} {} | top5 {}", piece(&tok, next), top5(&tok, &lp));
        std::io::stdout().flush().ok();
        out.push(next);
        hist.push(next);
        if Some(next) == eos || step + 1 == a.max_tokens {
            break;
        }
        let p = st.tokens.len();
        let ts = Instant::now();
        let (lg, t) = model.forward(&mut st, next, want_dump(p))?;
        if want_dump(p) {
            do_dump(p, next, &lg, &t, &mut dump_index)?;
        }
        logits = lg;
        tr = t;
        eprintln!("gen token {step}: {:.2} s", ts.elapsed().as_secs_f64());
    }
    let gen_fw = out.len().saturating_sub(1).max(1);
    if a.max_tokens > 0 {
        println!("generated {} tokens; {:.2} s/token (forward passes during generation)", out.len(), tg.elapsed().as_secs_f64() / gen_fw as f64);
        println!("TEXT: {:?}", tok.decode_lossy(&out).unwrap_or_default());
        println!("IDS: {:?}", out);
    }
    if a.stats {
        stats(&model, &tr);
    }
    if let Some(d) = &a.dump_dir {
        let c = &model.cfg;
        let j = format!(
            "{{\n  \"model\": \"{}\",\n  \"prompt_ids\": {:?},\n  \"generated_ids\": {:?},\n  \"layers\": {},\n  \"hc\": {},\n  \"dim\": {},\n  \"top_k\": {},\n  \"vocab\": {},\n  \"hidden_layout\": \"f32 LE [layer][stream][dim], the 4 streams after each block\",\n  \"logits_layout\": \"f32 LE [vocab], logits after feeding the token at pos\",\n  \"route_layout\": \"i16 LE [layer][top_k] expert ids, picked order (largest biased score first)\",\n  \"route_w_layout\": \"f32 LE [layer][top_k] expert weights (route scale included)\",\n  \"mix_layout\": \"f32 LE [layer][attn=0,ffn=1][24] = pre[4], post[4], comb[4][4] (comb[j][k]: source stream j to destination k)\",\n  \"pre_in_layout\": \"f32 LE [layer][4] the pre vector the block's attention input was mixed with (previous block's FFN pre; 1,0,0,0 for block 0)\",\n  \"detail_layout\": \"with --dump-detail: attnout_p*.f32 [layer][5120] (before HC post), mid_p*.f32 [layer][4][5120] (after attention HC post), moeout_p*.f32 [layer][5120] (before HC post), comprows_p*.txt (compressed rows attended per layer), engram_in_p*.f32 [engram layer 0,1 = blocks 1,14][4][5120] (streams after the Engram apply, before the attention HC mix) and engram_gate_p*.f32 [2][4]\",\n  \"positions\": [\n{}\n  ]\n}}\n",
            a.gguf.display().to_string().replace('\\', "/"),
            ids,
            out,
            c.n_layers,
            c.hc,
            c.dim,
            c.top_k,
            c.vocab,
            dump_index.join(",\n")
        );
        std::fs::write(d.join("index.json"), j).map_err(|e| e.to_string())?;
        println!("dump: {} positions in {}", dump_index.len(), d.display());
    }
    Ok(())
}

/// `chat-ids <model directory> <replies>`: a line for `--score-ids` for every reply of the conversations in a file (JSON lines: id, messages, think): the prompt as the server makes it, which does not count, and the
/// reply as the model wrote it, with its end.
pub fn chat_ids(a: &[String]) {
    use ds_core::Json;
    use ds_serve::chat::{ChatInput, Effort, Template};
    let set = ds_gguf::GgufSet::open_paths(&shards(Path::new(&a[0])).unwrap()).unwrap();
    let tok = tokenizer(&set).unwrap();
    let ds = ds_serve::template_ds::DeepSeek { default_effort: Effort::High };
    for l in std::fs::read_to_string(&a[1]).unwrap().lines().filter(|l| !l.is_empty()) {
        let j = Json::parse(l).unwrap();
        let of = |j: &Json, k: &str| j.get(k).and_then(Json::as_str).unwrap_or_default().to_string();
        let messages = j.get("messages").and_then(Json::as_arr).unwrap().to_vec();
        let think = matches!(j.get("think"), Some(Json::Bool(true)));
        for (k, m) in messages.iter().enumerate().filter(|(_, m)| of(m, "role") == "assistant") {
            let chat = ChatInput { messages: messages[..k].to_vec(), tools: Vec::new(), tool_choice: None, effort: Some(if think { Effort::Low } else { Effort::Off }), picture_spans: Vec::new() };
            let p = ds.encode(&tok, &chat).unwrap();
            let mut ids: Vec<u32> = p.units.iter().map(|u| match u { ds_core::engine::PromptUnit::Tok(t) => *t, _ => panic!("a picture") }).collect();
            let head = ids.len();
            let thought = if p.in_thinking { of(m, "reasoning_content") + "</think>" } else { String::new() };
            ids.extend(tok.encode(&(thought + &of(m, "content")), false));
            ids.push(ds.stop_ids(&tok)[0]);
            println!("{}-{k} {head} {}", of(&j, "id"), ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
        }
    }
}
