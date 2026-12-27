//! `dsrs gpu-generate`: text from the whole model on the GPU (crate ds-engine). Prints the text, the token ids, the speed and
//! where the time goes. Same prompt handling, sampler and end rule as `dsrs ref-generate`, so greedy ids can be compared.

use ds_engine::sessions::{units_from_tokens, Sessions};
use ds_engine::write::{Choose, Counts, Next, Reply, Writer};
use ds_engine::{CacheStats, Engine, EngineOpts, RemoteOpts, RowFmt, StageTimes, Sub, Times};
use ds_ref::ops;
use ds_sample::{Sampler, SamplerConfig};
use ds_spec::{Config, Dist};
use std::path::PathBuf;
use std::time::Instant;

const MODEL: &str = r"models/DeepSeek-V4.1-Flash";

const USAGE: &str = "dsrs gpu-generate --prompt \"<text>\" [--prompt \"<another>\" ..] [--draft] [--gguf <model dir>] [--max-tokens 128] [--temp 0] [--seed 0]
                   [--top-k 0] [--raw] [--expert-gb 16] [--layers-split 20[,..]] [--window 2] [--ctx 4096] [--steps] [--threads n]
                   [--ram-gb 80] [--counts <file>]
       dsrs gpu-generate --compare <dir of dsrs ref-generate --dump-dir [--dump-detail]> [--layerwise] [--window 2] [...]
  --prompt        given more than once: the conversations are read one after another, then the replies are written together
  --draft         write with the drafter (needs about 8 GB of VRAM more)
  --draft-changes tensors of the drafter that are taken from this file (safetensors) instead, and which of its experts are loaded at all
  --draft-temp    x: the drafts of a sampled reply are drawn from the drafter's distribution at x times the temperature of the reply; what is written has the
                  same distribution, but more of these drafts are right. Greedy replies, and those with penalties or biases, always get the drafter's
                  best tokens, as all do by default (0)
  --prompt-file   a prompt from a file
  --score         mean log-probability of the tokens of each prompt after the first, --window positions per pass, no generation; with
                  --route-sub / --miss-skip also without them; with --steps a line per token as dsrs ref-generate --score prints them
  --score-ids     the same for the texts of a file, a line each: name, number of its first tokens that do not count, token ids
  --score-after   with --score: read this many tokens first and score the ones after them
  --score-turns   n,m with --score: like a conversation: n tokens read in bulk with the shortcuts, the m after them scored in windows without them, and so on
  --read-ways     with --score-after: ways to read them, one after the other, as 8192;32768;32768,8192: rows of a block, or several sizes in turn, for
                  which the read is interrupted after every block; each way is compared with the first one
  --route-sub     r: while a reply is written, a pick of the router that is not in VRAM gives way to the best expert there whose
                  score is at least r times its own; CHANGES THE ANSWERS (default 0: off; suggested: 0.9)
  --miss-skip     s: and one that has less than this share of a token's expert weight is left out; CHANGES THE ANSWERS (default 0:
                  off; suggested: 0.16)
  --read-sub      s: both also for a prompt that is read in bulk, for up to this share of its picks, of the experts that the fewest tokens want; CHANGES THE
                  ANSWERS (default 0: off)
  --read-bytes    a prompt that is read in bulk goes through the experts in 8 bits, as in the kernels of the CPU, not in fp16: faster; CHANGES THE ANSWERS
                  a little (off unless given)
  --experts-each  an expert is read anew for every row of a window that wants it, which it takes in f32, as before 2026-12-27; else once for all of them, which it
                  takes in 16 bits: faster, and the same quality (-0.003 +- 0.002 nats a token over 9,399 tokens)
  --subs          several settings of all five, as 0.9:0.16;0.8:0.2:0.08;0.8:0.2:0.08:8;0.9:0.16:once, compared by --score (each with the exact text) and by --tune
  --dense         a file with the trunk's large dense matrices in 4 bits, which then replace those of the model file; CHANGES THE ANSWERS
  --make-dense    write such a file: the texts of --score-ids, one after another and cut into blocks, show what the matrices see. All layers must be here, in
                  one stage, and VRAM free for a block (12 GB of experts on an RTX 5090)
  --dense-bits    with it: bits for q_b, output_a, output_b, the shared expert's gate and up, and its down (default 4,4,4,4,4); fewer than 4 are only to
                  see what they do to the text: they take as much room as 5
  --test-dense    how good the matrices of such a file are for the texts of --score-ids, beside plainly rounded ones
  --dump-taps     folder: for every position of the texts of --score-ids what the drafter gets from the trunk (its taps) and the 64 likeliest next tokens, to train a drafter
                  with; every row goes through all layers, here and on the worker, as many texts at a time as a block of --read-block rows has room for. A block is a shard; finished ones stay,
                  and the same command goes on behind them. Needs 2 GB of VRAM more, and a worker with room for the block
  --dump-seconds  begin no new block after so many seconds (default 0: go on to the end)
  --check-taps    folder: the texts of its shards again in windows of one row and of --window rows, and how far the taps, the distributions and, with --draft, the drafts are apart (with
                  --dump-taps: after that)
  --read-from     read a prompt of this many tokens or more in bulk (default 80), shorter ones in windows
  --read-block    most rows of a block of a bulk read (default 32768; `serve` takes 8192 at most while replies are written)
  --read-times    n[,..]: time bulk reads of the first n tokens of the prompt, each followed by reads of --follow n[,..] more tokens
                  (default 2048); no generation. With --by-window also reading the same tokens in windows
  --graph-times   n[,..]: GPU ms of windows of 1, 2, 3, 4 and 8 tokens at 8 places behind the first n tokens of the prompt (mean, least and most), per stage of
                  this process: the graph alone, every expert in VRAM; with --subs under each of them, of which only `once` counts here
  --talk          n: requests as a chat client sends them, through the store of conversations: the first n tokens of the prompt, a
                  turn of --follow n[,..] more tokens each, one without the replies, another conversation, and the first one again;
                  --max-tokens per reply
  --bench         n: speed of the replies to the first prompt, to the second, and to both written together (until the first one is at its
                  end), n rounds and one before them that does not count; with --route-sub / --miss-skip each also without them. The
                  median tok/s of each reply. Every round goes on with the experts that the one before left in VRAM
  --tune          n: speed of the replies to all prompts, one after another and then two at a time, under each --rule, n rounds and one
                  before them that does not count. With --temp the replies are sampled, in every round with another seed, from --seed on (the server's
                  own settings: --temp 1 --top-k 64)
  --no-pairs      with --tune: only one after another
  --chances       a file: nothing is timed; --tune replies to each prompt are written token by token, and <file>.<number of the prompt> gets what the drafter and the
                  trunk say at every position: the chances for tools/flow. Needs --draft-temp and --temp; the shortcuts are the first ones of --subs
  --rule          a drafting rule for --tune, given more than once: changes of ds-spec's settings, as skip=0.5,cum=0.3 (names: conf, cum,
                  max, skip, cool, rows, gmin, gfloor, gcum, duo, solo, temp for --draft-temp; the empty rule is the present one)
  --raw           tokenise the prompt as plain text after <bos> (no chat template)
  --expert-gb     VRAM for the experts (1e9 bytes); the others are computed on the CPU
  --ram-gb        host memory for the experts (1e9 bytes); what is in neither is read from the GGUF files when it is needed
  --counts        how often each expert was used before (lines `layer expert count`): the most used ones start in VRAM
  --layers-split  first layer of each further stage, all stages in this process (20 = layers 0..20 and 20..40)
  --window        positions per pass while reading the prompt (1 to 8)
  --ctx           longest conversation in positions (KV memory: 2 KB per position and layer, plus compressed rows)
  --steps         print every generated token with the two largest log-probabilities
  --compare       feed the token ids of a ds-ref dump and compare streams, router picks, compressed rows and logits, layer
                  by layer and position by position
  --layerwise     with --compare: every layer gets the reference's own input, so errors do not carry over to the next layer
  --threads       CPU threads that compute experts (default: all CPUs but four, and each thread keeps its CPU)
  --devices       a or a+b: the CUDA device of the layers here; two compute half of every layer each (default 0)
  --remote        address (or several, one for each network, with commas) of a `dsrs worker` that runs the layers from --remote-first (default 20) on; needs --key-file
  --remote-timeout  seconds to wait for one window from the worker (default 60)
  --remote-wait   seconds the worker may take until it is there, while the weights are loaded here (default 0)
  --remote-f16    the rows of a window travel as fp16: half as many bytes, and rounded";

/// The use counts of a file (see ds-plan, resident.rs) for the model in `gguf`.
pub(crate) fn read_counts(file: &std::path::Path, gguf: &std::path::Path) -> Result<std::sync::Arc<Vec<Vec<u64>>>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let facts = ds_plan::ModelFacts::from_dir(gguf)?;
    let c = ds_plan::UseCounts::parse(&text, &facts).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(std::sync::Arc::new(c.counts))
}

struct Args {
    dump_taps: Option<PathBuf>,
    dump_seconds: u64,
    check_taps: Option<PathBuf>,
    /// The arguments that change what the trunk says.
    how: String,
    gguf: PathBuf,
    prompts: Vec<String>,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
    draft_temp: f32,
    raw: bool,
    window: usize,
    steps: bool,
    threads: usize,
    compare: Option<PathBuf>,
    layerwise: bool,
    score: bool,
    score_after: usize,
    turns: Option<(usize, usize)>,
    ways: Vec<Vec<usize>>,
    score_ids: Vec<Text>,
    read_times: Vec<usize>,
    follow: Vec<usize>,
    by_window: bool,
    talk: usize,
    bench: usize,
    pairs: bool,
    tune: usize,
    rules: Vec<(String, Config)>,
    chances: Option<PathBuf>,
    subs: Vec<Sub>,
    make_dense: Option<PathBuf>,
    test_dense: Option<PathBuf>,
    dense_bits: [u32; 5],
    graph_times: Vec<usize>,
    opts: EngineOpts,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let changes = ["--dense", "--read-bytes", "--read-sub", "--route-sub", "--miss-skip"];
    let how = changes.iter().filter_map(|k| args.iter().position(|a| a == k)).map(|i| args[i..].iter().take(if args[i] == "--read-bytes" { 1 } else { 2 }).cloned().collect::<Vec<_>>().join(" "));
    let mut a = Args {
        dump_taps: None,
        dump_seconds: 0,
        check_taps: None,
        how: how.collect::<Vec<_>>().join(" "),
        gguf: PathBuf::from(MODEL),
        prompts: Vec::new(),
        max_tokens: 128,
        temp: 0.0,
        top_k: 0,
        seed: 0,
        draft_temp: 0.0,
        raw: false,
        window: 2,
        steps: false,
        threads: 0,
        compare: None,
        layerwise: false,
        score: false,
        score_after: 0,
        turns: None,
        ways: Vec::new(),
        score_ids: Vec::new(),
        read_times: Vec::new(),
        follow: vec![2048],
        by_window: false,
        talk: 0,
        bench: 0,
        tune: 0,
        pairs: true,
        rules: Vec::new(),
        chances: None,
        subs: Vec::new(),
        make_dense: None,
        test_dense: None,
        dense_bits: [4; 5],
        graph_times: Vec::new(),
        opts: EngineOpts { sub: Sub { once: true, ..Sub::default() }, ..EngineOpts::default() },
    };
    let (mut remote, mut key_file, mut first, mut timeout, mut wait, mut fmt) = (Vec::new(), None, 20usize, 60u64, 0u64, RowFmt::F32);
    let (mut counts, mut rules) = (None, Vec::new());
    let mut i = 0;
    while i < args.len() {
        let v = |i: usize| args.get(i + 1).cloned().ok_or_else(|| format!("{} needs a value", args[i]));
        let mut value = true;
        match args[i].as_str() {
            "--remote" => remote = v(i)?.split(',').map(|a| a.parse().map_err(|_| "--remote: address:port[,..]")).collect::<Result<_, _>>()?,
            "--key-file" => key_file = Some(PathBuf::from(v(i)?)),
            "--remote-first" => first = v(i)?.parse().map_err(|_| "--remote-first")?,
            "--remote-timeout" => timeout = v(i)?.parse().map_err(|_| "--remote-timeout")?,
            "--remote-wait" => wait = v(i)?.parse().map_err(|_| "--remote-wait")?,
            "--gguf" => a.gguf = PathBuf::from(v(i)?),
            "--prompt" => a.prompts.push(v(i)?),
            "--prompt-file" => a.prompts.push(std::fs::read_to_string(v(i)?).map_err(|e| format!("--prompt-file: {e}"))?),
            "--score-ids" => a.score_ids = read_texts(&std::fs::read_to_string(v(i)?).map_err(|e| format!("--score-ids: {e}"))?).ok_or("--score-ids: name count id id ..")?,
            "--score-after" => a.score_after = v(i)?.parse().map_err(|_| "--score-after")?,
            "--score-turns" => {
                let v = list(&v(i)?).filter(|v| v.len() == 2 && v[0] > 0 && v[1] > 1);
                a.turns = Some(v.map(|v| (v[0], v[1])).ok_or("--score-turns: two numbers, as 500,100")?);
            }
            "--read-ways" => a.ways = v(i)?.split(';').map(list).collect::<Option<_>>().ok_or("--read-ways")?,
            "--read-from" => a.opts.read_from = v(i)?.parse().map_err(|_| "--read-from")?,
            "--route-sub" => a.opts.sub.rho = v(i)?.parse().map_err(|_| "--route-sub")?,
            "--miss-skip" => a.opts.sub.skip = v(i)?.parse().map_err(|_| "--miss-skip")?,
            "--read-sub" => a.opts.sub.read = v(i)?.parse().map_err(|_| "--read-sub")?,
            "--read-bytes" => {
                a.opts.sub.bytes = true;
                value = false
            }
            "--experts-each" => {
                a.opts.sub.once = false;
                value = false
            }
            "--subs" => a.subs = v(i)?.split(';').map(sub_of).collect::<Option<_>>().ok_or("--subs")?,
            "--read-block" => a.opts.read_block = v(i)?.parse().map_err(|_| "--read-block")?,
            "--read-times" => a.read_times = list(&v(i)?).ok_or("--read-times")?,
            "--follow" => a.follow = list(&v(i)?).ok_or("--follow")?,
            "--talk" => a.talk = v(i)?.parse().map_err(|_| "--talk")?,
            "--graph-times" => a.graph_times = list(&v(i)?).ok_or("--graph-times")?,
            "--bench" => a.bench = v(i)?.parse().map_err(|_| "--bench")?,
            "--no-pairs" => {
                a.pairs = false;
                value = false
            }
            "--tune" => a.tune = v(i)?.parse().map_err(|_| "--tune")?,
            "--rule" => rules.push(v(i)?),
            "--chances" => a.chances = Some(PathBuf::from(v(i)?)),
            "--remote-f16" => {
                fmt = RowFmt::F16;
                value = false
            }
            "--by-window" => {
                a.by_window = true;
                value = false
            }
            "--max-tokens" => a.max_tokens = v(i)?.parse().map_err(|_| "--max-tokens")?,
            "--temp" => a.temp = v(i)?.parse().map_err(|_| "--temp")?,
            "--top-k" => a.top_k = v(i)?.parse().map_err(|_| "--top-k")?,
            "--seed" => a.seed = v(i)?.parse().map_err(|_| "--seed")?,
            "--draft-temp" => a.draft_temp = draft_temp(&v(i)?).ok_or("--draft-temp: a number, at least 0")?,
            "--window" => a.window = v(i)?.parse().map_err(|_| "--window")?,
            "--compare" => a.compare = Some(PathBuf::from(v(i)?)),
            "--threads" => a.threads = v(i)?.parse().map_err(|_| "--threads")?,
            "--ctx" => a.opts.max_pos = v(i)?.parse().map_err(|_| "--ctx")?,
            "--counts" => counts = Some(PathBuf::from(v(i)?)),
            "--devices" => a.opts.devices = v(i)?.split('+').map(|d| d.parse().map_err(|_| "--devices")).collect::<Result<_, _>>()?,
            "--dense" => a.opts.dense = Some(std::sync::Arc::new(ds_engine::dense::Dense::open(std::path::Path::new(&v(i)?))?)),
            "--make-dense" => a.make_dense = Some(PathBuf::from(v(i)?)),
            "--test-dense" => (a.make_dense, a.test_dense) = (Some(PathBuf::new()), Some(PathBuf::from(v(i)?))),
            "--dump-taps" => a.dump_taps = Some(PathBuf::from(v(i)?)),
            "--dump-seconds" => a.dump_seconds = v(i)?.parse().map_err(|_| "--dump-seconds")?,
            "--check-taps" => a.check_taps = Some(PathBuf::from(v(i)?)),
            "--dense-bits" => a.dense_bits = v(i)?.split(',').map(|b| b.parse().ok()).collect::<Option<Vec<u32>>>().and_then(|b| b.try_into().ok()).ok_or("--dense-bits: five numbers")?,
            "--ram-gb" => a.opts.ram_bytes = (v(i)?.parse::<f64>().map_err(|_| "--ram-gb")? * 1e9) as usize,
            "--expert-gb" => a.opts.expert_bytes = (v(i)?.parse::<f64>().map_err(|_| "--expert-gb")? * 1e9) as usize,
            "--layers-split" => {
                a.opts.split = v(i)?.split(',').map(|s| s.trim().parse().map_err(|_| "--layers-split".to_string())).collect::<Result<_, _>>()?
            }
            "--draft" => {
                a.opts.draft = true;
                value = false
            }
            "--draft-changes" => a.opts.draft_changes = Some(PathBuf::from(v(i)?)),
            "--score" => {
                a.score = true;
                value = false
            }
            "--layerwise" => {
                a.layerwise = true;
                value = false
            }
            "--raw" => {
                a.raw = true;
                value = false
            }
            "--steps" => {
                a.steps = true;
                value = false
            }
            "--help" | "-h" => return Err(String::new()),
            o => return Err(format!("unknown argument {o}")),
        }
        i += if value { 2 } else { 1 };
    }
    if let Some(p) = counts {
        a.opts.counts = Some(read_counts(&p, &a.gguf)?);
    }
    if !remote.is_empty() {
        let key_file = key_file.ok_or("--remote needs --key-file")?;
        a.opts.remote = Some(RemoteOpts { addrs: remote, key_file, first_layer: first, timeout: std::time::Duration::from_secs(timeout), wait: std::time::Duration::from_secs(wait), fmt });
    }
    let present = config(&a);
    a.rules = rules.into_iter().map(|r| rule(&r, present).map(|c| (r, c))).collect::<Option<_>>().ok_or("--rule: name=value,..")?;
    a.score |= !a.score_ids.is_empty();
    if a.prompts.is_empty() && a.compare.is_none() && a.score_ids.is_empty() && a.check_taps.is_none() {
        return Err("--prompt is required".into());
    }
    if a.dump_taps.is_some() && a.score_ids.is_empty() {
        return Err("--dump-taps: the texts come with --score-ids".into());
    }
    if a.bench > 0 && a.prompts.len() != 2 {
        return Err("--bench: two prompts".into());
    }
    if a.window == 0 || a.window > 8 {
        return Err("--window: 1 to 8".into());
    }
    a.opts.seats = if a.score { 1 } else if a.tune > 0 { 2 } else { a.prompts.len().max(1) };
    Ok(a)
}

/// The options of the engine alone, for `dsrs serve`: the model, its settings and the rules for drafts.
pub(crate) fn engine_args(args: &[String]) -> Result<(PathBuf, EngineOpts, Config), String> {
    let a = parse(&[args, &["--prompt".into(), String::new()]].concat())?;
    let c = config(&a);
    Ok((a.gguf, EngineOpts { threads: a.threads, ..a.opts }, c))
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

fn draft_temp(s: &str) -> Option<f32> {
    s.parse().ok().filter(|t: &f32| t.is_finite() && *t >= 0.0)
}

/// `--rule`: changes of `c`.
fn rule(s: &str, mut c: Config) -> Option<Config> {
    for (k, v) in s.split(',').filter(|x| !x.is_empty()).map(|x| x.split_once('=')).collect::<Option<Vec<_>>>()? {
        match k {
            "conf" => c.conf_min = v.parse().ok()?,
            "cum" => c.cum_min = v.parse().ok()?,
            "max" => c.max_drafts = v.parse().ok()?,
            "skip" => c.skip_below = v.parse().ok()?,
            "cool" => c.cool_down = v.parse().ok()?,
            "rows" => c.guess_rows = v.parse().ok()?,
            "gmin" => c.guess_min = v.parse().ok()?,
            "gfloor" => c.guess_floor = v.parse().ok()?,
            "gcum" => c.guess_cum = v.parse().ok()?,
            "duo" => c.duo_draft = v.parse().ok()?,
            "solo" => c.solo = v.parse().ok()?,
            "temp" => c.draft_temp = draft_temp(v)?,
            _ => return None,
        }
    }
    Some(c)
}

fn config(a: &Args) -> Config {
    let c = Config { draft_temp: a.draft_temp, ..Config::default() };
    // without a worker there are no guesses of the next window, and they alone lift the share of right first drafts, which begins below `skip_below`: a single reply
    // would never be drafted. (The other cuts are those of before 2026-12-27: the new ones were not measured on one PC.)
    let c = if a.opts.remote.is_none() { Config { conf_min: 0.5, cum_min: 0.4, cool_down: true, skip_below: 0.0, guess_rows: 0, solo: false, ..c } } else { c };
    if a.opts.draft { c } else { Config { max_drafts: 0, guess_rows: 0, ..c } }
}

/// What the tokens are chosen by.
fn sampling(a: &Args) -> SamplerConfig {
    SamplerConfig { temperature: a.temp, top_k: a.top_k, seed: a.seed, ..Default::default() }
}

fn top2(logits: &[f32]) -> [(usize, f32); 2] {
    let lp = ops::log_softmax(logits);
    let mut t = [(0usize, f32::NEG_INFINITY); 2];
    for (i, &v) in lp.iter().enumerate() {
        if v > t[0].1 {
            t = [(i, v), t[0]];
        } else if v > t[1].1 {
            t[1] = (i, v);
        }
    }
    t
}

/// One line per part: seconds and ms per position.
fn show(what: &str, t: &Times, wall: f64) {
    let (s, c) = (&t.stages, &t.cache);
    let n = s.calls.max(1) as f64;
    let parts = [
        ("waiting for the GPU", s.gpu),
        ("experts on the CPU: kernels", c.cpu_s),
        ("experts on the CPU: file reads", c.read_s),
        ("experts on the CPU: hand-over", s.cpu - c.cpu_s - c.read_s),
        ("input block + launch", s.launch),
        ("expert bookkeeping", s.experts),
        ("Engram rows", s.engram),
        ("embedding rows", t.embed),
        ("norm + head + logits download", t.head),
        ("waiting for drafts", t.draft),
        ("waiting for the worker", t.worker),
        ("bulk reads", t.read.embed + t.read.engram + t.read.layers + t.read.out + t.read.room),
    ];
    let sum: f64 = parts.iter().map(|p| p.1).sum();
    println!("time in {what}: {wall:.3} s wall, {} positions in {} passes", s.rows, s.calls);
    for (name, v) in parts.iter().chain(&[("other (sampling, printing)", wall - sum)]) {
        println!("  {name:<36} {v:>8.3} s {:>8.3} ms/pass {:>5.1} %", v / n * 1e3, 100.0 * v / wall.max(1e-9));
    }
    let share = |n: u64| 100.0 * n as f64 / c.lookups.max(1) as f64;
    println!(
        "  experts: {} picks, {:.2} % in VRAM, {:.2} % replaced, {:.2} % left out; {} computed on the CPU ({} read from the files first); {} copied into VRAM",
        c.lookups,
        share(c.hits),
        share(c.replaced),
        share(c.left_out),
        c.cpu_experts,
        c.file_experts,
        c.copies
    );
}

fn run_inner(a: &Args) -> Result<(), String> {
    let vram = || ds_cuda::device_info(0).map(|d| d.total_mib - d.free_mib).unwrap_or(0);
    let v0 = vram();
    let t0 = Instant::now();
    let opts = EngineOpts { per_layer: a.compare.is_some(), threads: a.threads, ..a.opts.clone() };
    let mut eng = Engine::load(&a.gguf, &opts, &mut |s| eprintln!("{s}"))?;
    println!("loaded in {:.1} s; VRAM in use {} MiB (before: {v0} MiB)", t0.elapsed().as_secs_f64(), vram());
    let tok = super::refcli::tokenizer(&eng.host().set)?;
    if let Some(d) = &a.compare {
        return compare(&mut eng, d, a.window, a.layerwise, &tok);
    }
    let prompts: Vec<Vec<u32>> = a
        .prompts
        .iter()
        .map(|p| tok.encode(&if a.raw { format!("<｜begin▁of▁sentence｜>{p}") } else { format!("<｜begin▁of▁sentence｜><｜User｜>{p}<｜Assistant｜></think>") }, true))
        .collect();
    for ids in &prompts {
        println!("prompt tokens ({}): {:?}{}", ids.len(), &ids[..ids.len().min(400)], if ids.len() > 400 { " .." } else { "" });
    }
    if !a.read_times.is_empty() {
        return read_times(&mut eng, a, &prompts[0]);
    }
    for &n in &a.graph_times {
        // the rows of a window share experts, here more and there less: the mean of several places in the text
        const PLACES: usize = 8;
        const APART: usize = 24;
        let ids = prompts[0].get(..n + PLACES * APART).ok_or("--graph-times: the prompt is shorter")?;
        for sub in asked(a) {
            eng.set_sub(sub);
            eng.reset();
            eng.feed(0, &ids[..n], a.window)?;
            let mut all = vec![vec![Vec::new(); 5]; eng.stages().len()];
            for p in (n..ids.len()).step_by(APART) {
                for (k, t) in [1, 2, 3, 4, 8].into_iter().enumerate() {
                    eng.graph_ms(0, &ids[p..p + t], 40)?.into_iter().zip(&mut all).for_each(|(ms, a)| a[k].push(ms));
                }
                eng.feed(0, &ids[p..p + APART], a.window)?;
            }
            for (k, t) in [1, 2, 3, 4, 8].into_iter().enumerate() {
                let ms = all.iter().map(|a| { let v = &a[k]; format!("{:.3} ({:.3} - {:.3})", v.iter().sum::<f64>() / v.len() as f64, v.iter().copied().fold(f64::MAX, f64::min), v.iter().copied().fold(0.0, f64::max)) }).collect::<Vec<_>>().join(" + ");
                println!("GRAPH behind {n} tokens, T = {t}{}: {ms} ms ({})", if sub.once { ", experts once" } else { "" }, eng.stages().iter().map(|s| format!("{:?}", s.layers())).collect::<Vec<_>>().join(", "));
            }
        }
    }
    if !a.graph_times.is_empty() {
        return Ok(());
    }
    if a.bench > 0 {
        return bench(&mut eng, a, &prompts, tok.eos_id());
    }
    if let Some(f) = &a.chances {
        return chances(&mut eng, a, &prompts, tok.eos_id(), f);
    }
    if a.tune > 0 {
        return tune(&mut eng, a, &prompts, tok.eos_id());
    }
    if a.talk > 0 {
        return talk(&mut eng, a, &prompts[0], tok.eos_id());
    }
    let eos = tok.eos_id();
    if let Some(p) = &a.dump_taps {
        let model = a.gguf.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        crate::tapscli::dump(&mut eng, p, &a.score_ids, a.dump_seconds, &model, &a.how)?;
        if a.check_taps.is_none() {
            return Ok(());
        }
    }
    if let Some(p) = &a.check_taps {
        return crate::tapscli::check(&mut eng, p, a.window, a.opts.draft);
    }
    if let Some(p) = &a.make_dense {
        let ids: Vec<u32> = a.score_ids.iter().flat_map(|t| t.ids.iter().copied()).collect();
        // whole texts of a block of a read each, the rest is left out unless it is all there is
        let block = a.opts.read_block & !1;
        let texts: Vec<Vec<u32>> = ids.chunks(block).filter(|t| t.len() == block || ids.len() < block).map(|t| t.to_vec()).collect();
        println!("DENSE {} texts of {} tokens, {:?} bits", texts.len(), texts[0].len(), a.dense_bits);
        let test = a.test_dense.as_ref().map(|p| ds_engine::dense::Dense::open(p)).transpose()?.map(std::sync::Arc::new);
        return eng.make_dense(&texts, Some(p), test, a.dense_bits);
    }
    if a.score {
        let texts = prompts.iter().enumerate().map(|(i, p)| Text { name: format!("prompt {}", i + 1), head: 1, ids: p.clone() });
        return score(&mut eng, a, &texts.chain(a.score_ids.iter().cloned()).collect::<Vec<_>>(), &tok);
    }
    eng.take_times();
    eng.take_remote_times();
    let mut sampler = Sampler::new(sampling(a)).map_err(|e| e.to_string())?;
    let steps = a.steps;
    let greedy = a.temp <= 0.0;
    let mut choose = |_: usize, next: &Next, before: &[u32]| -> Result<Dist, String> {
        if steps {
            let t = top2(&next.all()?);
            println!("token {}: top2 {}:{:.5} {}:{:.5} margin {:.5}", before.len(), t[0].0, t[0].1, t[1].0, t[1].1, t[0].1 - t[1].1);
        }
        if greedy {
            return Ok(Dist::point(next.best()?));
        }
        next.dist(&mut sampler, before)
    };
    let r = replies(&mut eng, a, config(a), &sampling(a), &prompts, eos, false, &mut choose)?;
    let n: usize = prompts.iter().map(|p| p.len()).sum();
    println!("prompt: {n} tokens in {:.3} s = {:.1} tok/s (window {})", r.prompt_s, n as f64 / r.prompt_s, a.window);
    show("the prompt", &r.prompt_times, r.prompt_s);
    for (r, p) in r.replies.iter().zip(&prompts) {
        let mut out = r.tokens[p.len()..].to_vec();
        if let Some(i) = out.iter().position(|&t| Some(t) == eos) {
            out.truncate(i + 1);
        }
        println!("TEXT: {}", tok.decode_lossy(&out).unwrap_or_default());
        println!("IDS: {out:?}");
    }
    for (i, c) in r.counts.iter().enumerate() {
        println!("reply {i}: {}", speed(c, r.together_s));
        println!("  {}", drafting(c));
    }
    for s in eng.stages() {
        let (slots, used) = s.cache_fill();
        println!("stage {:?}: expert cache {used} of {slots} slots in use", s.layers());
    }
    show("generation", &r.times, r.all_s);
    let w = eng.take_remote_times();
    if !w.is_empty() {
        println!("remote windows (prompt and generation): {}", ds_engine::remote::summary(&w));
    }
    Ok(())
}

/// Replies written at the same time, in the order of the prompts.
struct Replies {
    prompt_s: f64,
    prompt_times: Times,
    /// Until the first one is at its end, and what each had by then (with several, the time after that says nothing).
    together_s: f64,
    counts: Vec<Counts>,
    replies: Vec<Reply>,
    all_s: f64,
    times: Times,
}

/// Read the prompts one after another, then write all replies; `short`: until the first one is at its end. `sampling`: what `choose` chooses by.
fn replies(
    eng: &mut Engine,
    a: &Args,
    config: Config,
    sampling: &SamplerConfig,
    prompts: &[Vec<u32>],
    eos: Option<u32>,
    short: bool,
    choose: &mut Choose,
) -> Result<Replies, String> {
    let t0 = Instant::now();
    let mut w = Writer::default();
    for (seat, ids) in prompts.iter().enumerate() {
        let logits = eng.feed(seat, ids, a.window)?;
        let first = ds_spec::check(&choose(seat, &Next::All(&logits), ids)?, None, sampling.seed, ids.len() as u64);
        let room = a.max_tokens.saturating_sub(1).min(a.opts.max_pos - ids.len());
        w.add(eng, Reply::new(seat, [&ids[..], &[first]].concat(), if Some(first) == eos { 0 } else { room }, sampling, config))?;
    }
    let (prompt_s, prompt_times) = (t0.elapsed().as_secs_f64(), eng.take_times());
    let t0 = Instant::now();
    let mut together: Option<(f64, Vec<Counts>)> = None;
    let mut done: Vec<Reply> = Vec::new();
    loop {
        for (seat, p) in prompts.iter().enumerate() {
            let ended = w.replies().iter().any(|r| r.seat == seat && (r.room == 0 || r.tokens[p.len()..].iter().any(|&t| Some(t) == eos)));
            if ended || (short && together.is_some()) {
                together.get_or_insert_with(|| (t0.elapsed().as_secs_f64(), w.replies().iter().map(|r| r.counts).collect()));
                if w.replies().iter().any(|r| r.seat == seat) {
                    done.push(w.end(eng, seat)?);
                }
            }
        }
        if w.replies().is_empty() {
            break;
        }
        if !(short && together.is_some()) {
            w.step(eng, choose)?;
        }
    }
    let (together_s, counts) = together.ok_or("no prompt")?;
    done.sort_by_key(|r| r.seat);
    Ok(Replies { prompt_s, prompt_times, together_s, counts, replies: done, all_s: t0.elapsed().as_secs_f64(), times: eng.take_times() })
}

fn speed(c: &Counts, s: f64) -> String {
    let n = c.windows.max(1) as f64;
    format!(
        "{} tokens in {s:.3} s = {:.2} tok/s; {} windows, {:.3} tokens a window, {:.2} ms a window; drafts {} right of {}, windows run ahead {} right of {}",
        c.tokens, c.tokens as f64 / s.max(1e-9), c.windows, c.tokens as f64 / n, s * 1e3 / n, c.accepted, c.drafts, c.hits, c.guesses
    )
}

/// How many drafts were right, and how often the likely tokens did not say enough.
fn drafting(c: &Counts) -> String {
    let of = |x: f64, n: usize| 100.0 * x / n.max(1) as f64;
    let mut s = format!(
        "drafts {} right of {} offered ({:.1} %), windows run ahead {} right of {} made ({:.1} %)",
        c.accepted, c.drafts, of(c.accepted as f64, c.drafts), c.hits, c.guesses, of(c.hits as f64, c.guesses)
    );
    if c.drawn > 0 {
        let (drawn, best) = (of(c.keeps, c.drawn), of(c.best_keeps, c.drawn));
        s += &format!("; at the {} places checked a drawn draft is right with {drawn:.1} %, the best token with {best:.1} %", c.drawn);
    }
    s + &format!("; all logits asked for {} times in {} tokens, {:.2} ms each", c.all, c.tokens, 1e3 * c.all_s / c.all.max(1) as f64)
}

/// `0.9:0.16`, or with a third number for [`Sub::read`], and `:8` behind it for [`Sub::bytes`]; `:once` at the end for [`Sub::once`].
fn sub_of(s: &str) -> Option<Sub> {
    let (s, once) = s.trim().strip_suffix(":once").map_or((s, false), |s| (s, true));
    let v: Vec<f32> = s.split(':').map(|x| x.trim().parse().ok()).collect::<Option<_>>()?;
    match v[..] {
        [rho, skip] => Some(Sub { rho, skip, once, ..Sub::default() }),
        [rho, skip, read] => Some(Sub { rho, skip, read, bytes: false, once }),
        [rho, skip, read, 8.0] => Some(Sub { rho, skip, read, bytes: true, once }),
        _ => None,
    }
}

/// The settings of the shortcuts to run with.
fn asked(a: &Args) -> Vec<Sub> {
    if a.subs.is_empty() { vec![a.opts.sub] } else { a.subs.clone() }
}

/// The settings to compare: without shortcuts, and with those asked for.
fn subs(a: &Args) -> Vec<Sub> {
    let mut v = vec![Sub::default()];
    v.extend(asked(a));
    v.dedup();
    v
}

/// A text to score.
#[derive(Clone)]
pub(crate) struct Text {
    pub name: String,
    /// Its first tokens, which do not count.
    pub head: usize,
    pub ids: Vec<u32>,
}

fn read_texts(s: &str) -> Option<Vec<Text>> {
    let text = |l: &str| {
        let mut f = l.split_whitespace();
        let (name, head) = (f.next()?.to_string(), f.next()?.parse().ok()?);
        let ids: Vec<u32> = f.map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (ids.len() > 1).then_some(Text { name, head, ids })
    };
    s.lines().map(text).collect()
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64
}

/// Read `ids` from the start in bulk, in blocks of the sizes `way` in turn: after every block the read is interrupted and begins anew.
fn read_in_turns(eng: &mut Engine, ids: &[u32], way: &[usize]) -> Result<(), String> {
    let mut at = Vec::new();
    for size in way.iter().cycle() {
        eng.read_block = *size;
        let from = eng.pos(0);
        eng.begin_read(0, &ids[from..])?;
        loop {
            if eng.step_read(std::time::Duration::from_millis(5))?.is_some() {
                println!("  read in blocks of {way:?}, interrupted at {at:?}");
                return Ok(());
            }
            if let Some(p) = if way.len() > 1 { eng.pause_read()? } else { None } {
                at.push(p);
                break;
            }
        }
    }
    Err("--read-ways: no size".into())
}

/// `--score-turns`: the scored positions and their log-probabilities.
fn score_in_turns(eng: &mut Engine, ids: &[u32], (n, m): (usize, usize), sub: Sub, window: usize) -> Result<Vec<(usize, f32)>, String> {
    let (mut v, mut p) = (Vec::new(), 0);
    while p + n < ids.len() {
        eng.set_sub(sub);
        let l = eng.read(0, &ids[p..p + n])?;
        eng.set_sub(Sub::default());
        p += n;
        let top = l.iter().copied().fold(f32::MIN, f32::max);
        let all = l.iter().map(|x| ((x - top) as f64).exp()).sum::<f64>().ln();
        v.push((p, ((l[ids[p] as usize] - top) as f64 - all) as f32));
        let end = (p + m).min(ids.len());
        v.extend((p + 1..end).zip(eng.score(0, &ids[p..end], window)?));
        p = end;
    }
    Ok(v)
}

/// `--score`.
fn score(eng: &mut Engine, a: &Args, texts: &[Text], tok: &ds_tok::Tokenizer) -> Result<(), String> {
    let mut plain: Vec<f32> = Vec::new();
    let ways = if a.ways.is_empty() { vec![Vec::new()] } else { a.ways.clone() };
    for (sub, way) in subs(a).into_iter().flat_map(|s| ways.iter().map(move |w| (s, w))) {
        eng.set_sub(sub);
        let mut all = Vec::new();
        eng.take_times();
        for Text { name, head, ids } in texts {
            let t0 = Instant::now();
            eng.reset();
            let from = a.score_after.min(ids.len() - 1);
            let lp = if let Some(turns) = a.turns {
                score_in_turns(eng, ids, turns, sub, a.window)?
            } else {
                if from > 0 && way.is_empty() {
                    eng.feed(0, &ids[..from], a.window)?;
                } else if from > 0 {
                    read_in_turns(eng, &ids[..from], way)?;
                }
                (from + 1..).zip(eng.score(0, &ids[from..], a.window)?).collect()
            };
            for (p, lp) in lp.iter().filter(|_| a.steps) {
                println!("score {name:?} p={p} id={} {:?} logp={lp:.6}", ids[*p], tok.decode_lossy(&[ids[*p]]).unwrap_or_default());
            }
            let lp: Vec<f32> = lp.into_iter().filter(|x| x.0 >= *head).map(|x| x.1).collect();
            println!("SCORE {name}: {} tokens, mean log-prob {:.6} nats, perplexity {:.4}; {:.1} s", lp.len(), mean(&lp), (-mean(&lp)).exp(), t0.elapsed().as_secs_f64());
            all.extend(lp);
        }
        let Times { cache: c, read: r, .. } = eng.take_times();
        let share = |n: u64| 100.0 * n as f64 / c.lookups.max(1) as f64;
        println!(
            "SCORE all, {sub:?}: {} tokens, mean log-prob {:.6} nats; {:.2} % of the picks in VRAM, {:.2} % replaced, {:.2} % left out (this PC)",
            all.len(), mean(&all), share(c.hits), share(c.replaced), share(c.left_out)
        );
        if r.picks > 0 {
            let share = |n: u64| 100.0 * n as f64 / r.picks as f64;
            println!("  bulk reads here: {} experts copied, {:.2} % of the picks replaced, {:.2} % left out", r.copied, share(r.replaced), share(r.left_out));
        }
        if plain.is_empty() {
            plain = all;
            continue;
        }
        let d: Vec<f32> = all.iter().zip(&plain).map(|(x, y)| x - y).collect();
        let m = mean(&d);
        let var = d.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / (d.len() as f64 - 1.0).max(1.0);
        let rms = (d.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / d.len() as f64).sqrt();
        println!("SCORE with {sub:?}, blocks of {way:?}, against the first: {m:+.4} nats a token, standard error {:.4}, rms {rms:.4}", (var / d.len() as f64).sqrt());
    }
    Ok(())
}

/// `--bench`.
fn bench(eng: &mut Engine, a: &Args, prompts: &[Vec<u32>], eos: Option<u32>) -> Result<(), String> {
    let mut choose = |_: usize, n: &Next, _: &[u32]| n.best().map(Dist::point);
    let subs = subs(a);
    let cases = [("prompt 1", &prompts[..1]), ("prompt 2", &prompts[1..]), ("both", prompts)];
    let mut rates = vec![vec![Vec::new(); cases.len()]; subs.len()];
    for round in 0..=a.bench {
        for (s, &sub) in subs.iter().enumerate() {
            eng.set_sub(sub);
            for (k, &(name, p)) in cases.iter().enumerate() {
                eng.reset();
                eng.take_times();
                eng.take_remote_times();
                let r = replies(eng, a, config(a), &SamplerConfig::greedy(), p, eos, true, &mut choose)?;
                if round == 0 {
                    continue;
                }
                rates[s][k].push(r.counts.iter().map(|c| c.tokens as f64 / r.together_s).collect::<Vec<f64>>());
                if round == a.bench {
                    println!("\n== {name}, {sub:?}, last round");
                    r.counts.iter().for_each(|c| println!("{}", speed(c, r.together_s)));
                    show(name, &r.times, r.all_s);
                    let w = eng.take_remote_times();
                    if !w.is_empty() {
                        println!("  remote windows: {}", ds_engine::remote::summary(&w));
                    }
                }
            }
        }
    }
    println!();
    for (sub, rates) in subs.iter().zip(&rates) {
        for ((name, p), rates) in cases.iter().zip(rates) {
            let of = |i: usize| {
                let mut v: Vec<f64> = rates.iter().map(|r| r[i]).collect();
                let all = v.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" ");
                v.sort_by(f64::total_cmp);
                format!("{:.1} tok/s ({all})", v[v.len() / 2])
            };
            println!("BENCH {sub:?} {name}: {}", (0..p.len()).map(of).collect::<Vec<_>>().join(" + "));
        }
    }
    Ok(())
}

/// `--chances`.
fn chances(eng: &mut Engine, a: &Args, prompts: &[Vec<u32>], eos: Option<u32>, file: &std::path::Path) -> Result<(), String> {
    let mut sampler = Sampler::new(sampling(a)).map_err(|e| e.to_string())?;
    let temp = config(a).draws_at(&sampling(a));
    if temp <= 0.0 || !a.opts.draft {
        return Err("--chances: --draft, --temp and --draft-temp".into());
    }
    eng.set_sub(asked(a)[0]);
    let mut out = vec![Vec::new(); prompts.len()];
    for round in 1..=a.tune.max(1) {
        let sampling = SamplerConfig { seed: a.seed.wrapping_add(round as u64), ..sampling(a) };
        for (k, p) in prompts.iter().enumerate() {
            eng.reset();
            let t0 = Instant::now();
            let logits = eng.feed(0, p, a.window)?;
            let first = ds_spec::check(&Dist::from_logits(&mut sampler, &logits, p).map_err(|e| e.to_string())?, None, sampling.seed, p.len() as u64);
            let n = eng.chances(0, first, a.max_tokens, &sampling, temp, eos, &mut out[k])?.len();
            let f = PathBuf::from(format!("{}.{k}", file.display()));
            std::fs::write(&f, &out[k]).map_err(|e| format!("{}: {e}", f.display()))?;
            println!("CHANCES prompt {k}, round {round}: {n} tokens, {:.1} s", t0.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

/// `--tune`.
fn tune(eng: &mut Engine, a: &Args, prompts: &[Vec<u32>], eos: Option<u32>) -> Result<(), String> {
    let mut sampler = Sampler::new(sampling(a)).map_err(|e| e.to_string())?;
    let mut choose = |_: usize, n: &Next, before: &[u32]| if a.temp > 0.0 { n.dist(&mut sampler, before) } else { n.best().map(Dist::point) };
    let subs = asked(a);
    let rules: Vec<(String, Config, Sub)> = a.rules.iter().flat_map(|(n, c)| subs.iter().map(move |&s| (format!("{n}; {}:{}", s.rho, s.skip), *c, s))).collect();
    let cases: Vec<&[Vec<u32>]> = prompts.chunks(1).chain(prompts.chunks_exact(2).filter(|_| a.pairs)).collect();
    // per rule and case: seconds, and what each reply did, summed over the rounds
    let mut sums = vec![vec![(0.0f64, vec![Counts::default(); 2]); cases.len()]; rules.len()];
    // per rule, alone and in pairs: what the stages here and the worker did
    let mut work = vec![[(StageTimes::default(), CacheStats::default(), Vec::new()), (StageTimes::default(), CacheStats::default(), Vec::new())]; rules.len()];
    for round in 0..=a.tune {
        let sampling = SamplerConfig { seed: a.seed.wrapping_add(round as u64), ..sampling(a) };
        for i in 0..rules.len() {
            let i = (i + round) % rules.len();
            eng.set_sub(rules[i].2);
            for (k, p) in cases.iter().enumerate() {
                eng.reset();
                eng.take_remote_times();
                let r = replies(eng, a, rules[i].1, &sampling, p, eos, true, &mut choose)?;
                if round > 0 {
                    let w = &mut work[i][p.len() - 1];
                    w.0.add(&r.times.stages);
                    w.1.add(&r.times.cache);
                    w.2.append(&mut eng.take_remote_times());
                    let (s, all) = &mut sums[i][k];
                    *s += r.together_s;
                    all.iter_mut().zip(&r.counts).for_each(|(x, c)| x.add(c));
                }
            }
        }
    }
    for (((name, ..), sums), work) in rules.iter().zip(&sums).zip(&work) {
        let (one, two) = sums.split_at(prompts.len());
        let rate = |c: &Counts, s: f64| c.tokens as f64 / s;
        // the mean of the replies' speeds, as a user sees them
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let ones: Vec<f64> = one.iter().map(|(s, c)| rate(&c[0], *s)).collect();
        let twos: Vec<f64> = two.iter().flat_map(|(s, c)| [rate(&c[0], *s), rate(&c[1], *s)]).collect();
        let list = |v: &[f64]| v.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" ");
        let pairs = if twos.is_empty() { String::new() } else { format!(", in pairs {:.1} ({})", mean(&twos), list(&twos)) };
        println!("RULE [{name}] alone {:.1} ({}){pairs}", mean(&ones), list(&ones));
        for (s, c) in one {
            println!("  {}", speed(&c[0], *s));
        }
        for (s, c) in two {
            println!("  pair: {} | {}", speed(&c[0], *s), speed(&c[1], *s));
        }
        for ((what, (s, c, w)), sums) in ["alone", "in pairs"].iter().zip(work).zip([one, two]).filter(|(_, sums)| !sums.is_empty()) {
            let mut all = Counts::default();
            sums.iter().flat_map(|x| &x.1).for_each(|c| all.add(c));
            println!("  {what}: {}", drafting(&all));
            let (n, of) = (s.calls.max(1) as f64, |v: u64| 100.0 * v as f64 / c.lookups.max(1) as f64);
            println!(
                "  {what}: {} passes here, GPU {:.3} ms, experts on the CPU {:.3} ({:.2}), Engram rows {:.3}, copies {:.2} ({:.2} ahead of a layer, {:.2} for it, {:.3} ms); {:.2} % of the picks in VRAM, {:.2} % replaced, {:.2} % left out",
                s.calls,
                1e3 * s.gpu / n,
                1e3 * s.cpu / n,
                c.cpu_experts as f64 / n,
                1e3 * s.engram / n,
                c.copies as f64 / n,
                c.ahead as f64 / n,
                c.used as f64 / n,
                1e3 * s.experts / n,
                of(c.hits),
                of(c.replaced),
                of(c.left_out)
            );
            if !w.is_empty() {
                println!("  {what}: remote: {}", ds_engine::remote::summary(w));
            }
        }
    }
    Ok(())
}

fn list(s: &str) -> Option<Vec<usize>> {
    s.split(',').map(|x| x.trim().parse().ok()).collect()
}

/// `--read-times`: reads from an empty conversation, each with others behind it, as when a tool result or a file is added.
fn read_times(eng: &mut Engine, a: &Args, ids: &[u32]) -> Result<(), String> {
    let (mut ends, last) = (a.read_times.clone(), ids.len());
    eng.read_from = usize::MAX;
    ends.retain(|&n| n > 0 && n <= last);
    for n in ends {
        for bulk in [true, false].into_iter().filter(|&b| b || a.by_window) {
            eng.reset();
            for &rows in [n].iter().chain(&a.follow) {
                let at = eng.pos(0);
                let (what, r) = (if at == 0 { "read" } else { "follow-up" }, at..(at + rows).min(last));
                if r.is_empty() {
                    continue;
                }
                eng.take_times();
                eng.take_remote_times();
                let (rows, t0) = (r.len(), Instant::now());
                if bulk {
                    eng.read(0, &ids[r.clone()])?;
                } else {
                    eng.feed(0, &ids[r.clone()], a.window)?;
                }
                let s = t0.elapsed().as_secs_f64();
                let t = eng.take_times();
                let w = eng.take_remote_times();
                println!("{what} of {rows} at {}, {}: {s:.3} s = {:.0} tok/s", r.start, if bulk { "bulk" } else { "windows" }, rows as f64 / s);
                if bulk {
                    let x = &t.read;
                    println!(
                        "    here: {} blocks, embedding {:.3} s, Engram rows {:.3}, layers {:.3}, results {:.3}, slots {:.3}; {} experts copied, {} of them ahead ({:.1} GB); {:.2} % of the picks replaced, {:.2} % left out",
                        x.blocks, x.embed, x.engram, x.layers, x.out, x.room, x.copied, x.ahead, x.copied_bytes as f64 / 1e9,
                        100.0 * x.replaced as f64 / x.picks.max(1) as f64, 100.0 * x.left_out as f64 / x.picks.max(1) as f64
                    );
                    for w in w {
                        println!("    worker: {:.3} s, link {:.3} s after the last part was handed over", w.worker_us / 1e6, w.link_us / 1e6);
                    }
                }
            }
        }
    }
    Ok(())
}

/// `--talk`: how long each request takes until its first token, and how fast its reply is.
fn talk(eng: &mut Engine, a: &Args, text: &[u32], eos: Option<u32>) -> Result<(), String> {
    let mut s = Sessions::new(eng, 8 << 30);
    let mut ask = |what: &str, prompt: Vec<u32>| -> Result<Vec<u32>, String> {
        let units = units_from_tokens(&prompt);
        let t0 = Instant::now();
        let o = s.open(eng, &units, &prompt)?;
        let t1 = Instant::now();
        s.save_s = 0.0;
        let logits = s.read(eng, &o, &units, &prompt)?;
        let first = ds_sample::argmax(&logits).ok_or("no finite logit")? as u32;
        let (t2, saved) = (Instant::now(), s.save_s);
        let mut w = Writer::default();
        let room = a.max_tokens.saturating_sub(1).min(a.opts.max_pos - prompt.len());
        w.add(eng, Reply::new(o.seat, [&prompt[..], &[first]].concat(), room, &SamplerConfig::greedy(), config(a)))?;
        while w.replies().iter().any(|r| r.room > 0 && !r.tokens[prompt.len()..].iter().any(|&t| Some(t) == eos)) {
            w.step(eng, &mut |_, n, _| n.best().map(Dist::point))?;
        }
        let r = w.end(eng, o.seat)?;
        let t3 = Instant::now();
        s.close(eng, o.seat, &units_from_tokens(&r.tokens[..r.tokens.len() - 1]))?;
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        println!(
            "{what}: {} tokens, {:?}: {} there, {} read; first token after {:.0} ms (put in place {:.0}, read {:.0}, saved {:.0}); {} tokens at {:.1} tok/s, drafts {} right of {}; saved in {:.0} ms, {:.0} MB in store",
            prompt.len(), o.how, o.pos, prompt.len() - o.pos, ms(t0, t2), ms(t0, t1), ms(t1, t2) - saved * 1e3, saved * 1e3,
            r.tokens.len() - prompt.len(), r.counts.tokens as f64 / (t3 - t2).as_secs_f64().max(1e-9), r.counts.accepted, r.counts.drafts, ms(t3, Instant::now()), s.store().ram_bytes() as f64 / 1e6
        );
        Ok(r.tokens)
    };
    let mut rest = text.get(a.talk..).ok_or("--talk: the prompt is shorter")?;
    let mut more = |n: usize| -> Result<&[u32], String> {
        let (now, then) = rest.split_at_checked(n).ok_or("--talk: the prompt is too short for all turns")?;
        rest = then;
        Ok(now)
    };
    let first = &text[..a.talk];
    let mut all = ask("a new conversation", first.to_vec())?;
    for &n in &a.follow {
        all = ask("its next turn", [&all, more(n)?].concat())?;
    }
    let n = a.follow[0];
    ask("the first turn without its reply", [first, more(n)?].concat())?;
    ask("another conversation", more(n)?.to_vec())?;
    ask("the first conversation again", [&all, more(n)?].concat())?;
    Ok(())
}

fn read_f32(p: &std::path::Path) -> Result<Vec<f32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// `"key": [1, 2, 3]` of the dump index.
fn ids_of(json: &str, key: &str) -> Result<Vec<u32>, String> {
    let i = json.find(&format!("\"{key}\": [")).ok_or_else(|| format!("index.json: no {key}"))?;
    let s = &json[i + key.len() + 5..];
    let s = &s[..s.find(']').ok_or("index.json: ]")?];
    s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().map_err(|_| format!("index.json: {key}"))).collect()
}

/// GPU against a ds-ref dump on the same token ids (teacher forced), `window` rows per pass; `layerwise`: also on the
/// reference's own layer inputs.
fn compare(eng: &mut Engine, dir: &std::path::Path, window: usize, layerwise: bool, tok: &ds_tok::Tokenizer) -> Result<(), String> {
    let index = std::fs::read_to_string(dir.join("index.json")).map_err(|e| format!("{}: {e}", dir.join("index.json").display()))?;
    let mut ids = ids_of(&index, "prompt_ids")?;
    ids.extend(ids_of(&index, "generated_ids")?);
    let n = (0..ids.len()).take_while(|p| dir.join(format!("hidden_p{p}.f32")).exists()).count();
    ids.truncate(n);
    println!("comparing {n} positions, {window} per pass");
    let c = eng.host().cfg.clone();
    let hsz = c.hc * c.dim;
    eng.set_trace(true);
    if layerwise {
        let mut hid = Vec::with_capacity(n);
        let mut pre = Vec::with_capacity(n);
        for p in 0..n {
            hid.push(read_f32(&dir.join(format!("hidden_p{p}.f32")))?);
            pre.push(read_f32(&dir.join(format!("prein_p{p}.f32")))?);
        }
        let emb = ids.iter().map(|&i| eng.host().embed(i)).collect::<Result<Vec<_>, _>>()?;
        let hc = c.hc;
        eng.set_inputs(Some(std::sync::Arc::new(move |l: usize, p0: usize, t: usize| {
            let (mut h, mut q) = (Vec::with_capacity(t * hsz), Vec::with_capacity(t * hc));
            for p in p0..p0 + t {
                if l == 0 {
                    for _ in 0..hc {
                        h.extend_from_slice(&emb[p]);
                    }
                } else {
                    h.extend_from_slice(&hid[p][(l - 1) * hsz..l * hsz]);
                }
                q.extend_from_slice(&pre[p][l * hc..(l + 1) * hc]);
            }
            Ok((h, q))
        })));
        println!("every layer on the reference's own inputs (--layerwise)");
    }
    // [layer]: relative L2 errors of the streams, positions whose picks differ (as sets), compressed rows differ
    let mut err = vec![Vec::new(); c.n_layers];
    let mut flips: Vec<Vec<usize>> = vec![Vec::new(); c.n_layers];
    let mut rows_diff = vec![0usize; c.n_layers];
    let mut logit_lines = Vec::new();
    for w in ids.chunks(window) {
        let p0 = eng.pos(0);
        let logits = eng.feed(0, w, window)?;
        for t in eng.take_trace() {
            for r in 0..w.len() {
                let p = t.p0 + r;
                let h = read_f32(&dir.join(format!("hidden_p{p}.f32")))?;
                let rf = &h[t.layer * hsz..(t.layer + 1) * hsz];
                let (mut dd, mut rr) = (0.0f64, 0.0f64);
                for (a, b) in t.h[r * hsz..(r + 1) * hsz].iter().zip(rf) {
                    dd += (*a as f64 - *b as f64).powi(2);
                    rr += (*b as f64).powi(2);
                }
                err[t.layer].push(if dd.is_finite() { (dd / rr).sqrt() } else { f64::NAN });
                let b = std::fs::read(dir.join(format!("route_p{p}.i16"))).map_err(|e| e.to_string())?;
                let mut rp: Vec<usize> = b[t.layer * 12..t.layer * 12 + 12].chunks_exact(2).map(|x| i16::from_le_bytes([x[0], x[1]]) as usize).collect();
                let mut gp = t.picks[r].to_vec();
                rp.sort();
                gp.sort();
                if rp != gp {
                    flips[t.layer].push(p);
                }
                if let Ok(s) = std::fs::read_to_string(dir.join(format!("comprows_p{p}.txt"))) {
                    let line = s.lines().nth(t.layer).unwrap_or("");
                    let want: Vec<usize> = line.split_once(": ").map_or("", |x| x.1).trim_matches(|c| c == '[' || c == ']').split(", ").filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
                    if want != t.comp[r] {
                        rows_diff[t.layer] += 1;
                    }
                }
            }
        }
        let p = p0 + w.len() - 1;
        let rl = read_f32(&dir.join(format!("logits_p{p}.f32")))?;
        let (g, r) = (top2(&logits), top2(&rl));
        let (lg, lr) = (ops::log_softmax(&logits), ops::log_softmax(&rl));
        logit_lines.push(format!(
            "p {p:>3} next {:<12} gpu {}:{:.4} {}:{:.4} | ref {}:{:.4} {}:{:.4} | gpu - ref on ref top-2: {:+.4} {:+.4}{}",
            ids.get(p + 1).map(|&i| format!("{:?}", tok.decode_lossy(&[i]).unwrap_or_default())).unwrap_or_default(),
            g[0].0, g[0].1, g[1].0, g[1].1, r[0].0, r[0].1, r[1].0, r[1].1,
            lg[r[0].0] - lr[r[0].0], lg[r[1].0] - lr[r[1].0],
            if g[0].0 != r[0].0 { "   <-- top-1 differs" } else { "" }
        ));
    }
    eng.set_trace(false);
    eng.set_inputs(None);
    println!("layer  streams rel L2: max      mean   | picks differ at positions | compressed-row lists that differ");
    for l in 0..c.n_layers {
        let m = err[l].iter().cloned().fold(0.0, |a: f64, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) });
        println!("{l:>5}  {m:>18.3e} {:>9.3e}   | {:?} | {}", err[l].iter().sum::<f64>() / err[l].len().max(1) as f64, flips[l], rows_diff[l]);
    }
    println!("relative L2 error of the streams, layer (rows) by position (columns):");
    println!("layer {}", (0..n).map(|p| format!("{p:>7}")).collect::<Vec<_>>().join(" "));
    for l in 0..c.n_layers {
        println!("{l:>5} {}", err[l].iter().map(|e| format!("{e:>7.1e}")).collect::<Vec<_>>().join(" "));
    }
    println!("router picks that differ: {} of {} (layer, position) pairs", flips.iter().map(|f| f.len()).sum::<usize>(), n * c.n_layers);
    for l in logit_lines {
        println!("{l}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn draft_temperature() {
        let two = ["--remote", "127.0.0.1:1", "--key-file", "k"]; // two PCs (nobody connects yet)
        let base = [&["--draft", "--rule", "", "--rule", "temp=0,skip=0.5", "--rule", "temp=1.25", "--draft-temp", "0.8", "--temp", "1", "--top-k", "64", "--seed", "5"], &two[..]].concat();
        let a = parse(&args(&[&["--prompt", "x"], &base[..]].concat())).unwrap();
        let s = sampling(&a);
        assert_eq!((s.temperature, s.top_k, s.seed), (1.0, 64, 5));
        // the empty rule is the present one, whatever the order of the arguments
        let rules: Vec<(f32, f32)> = a.rules.iter().map(|r| (r.1.draft_temp, r.1.skip_below)).collect();
        assert_eq!(rules, [(0.8, 0.02), (0.0, 0.5), (1.25, 0.02)]);
        // the server gets it with the other rules
        let c = engine_args(&args(&base)).unwrap().2;
        assert_eq!(c, Config { draft_temp: 0.8, ..Config::default() });
        assert_eq!(engine_args(&args(&[&["--draft"], &two[..]].concat())).unwrap().2, Config::default());
        // one PC has no guesses, which would begin the drafts
        assert_eq!(engine_args(&args(&["--draft"])).unwrap().2, Config { conf_min: 0.5, cum_min: 0.4, cool_down: true, skip_below: 0.0, guess_rows: 0, solo: false, ..Config::default() });
        for bad in ["-1", "nan", "inf", "x"] {
            assert!(parse(&args(&["--prompt", "x", "--draft-temp", bad])).is_err() && rule(&format!("temp={bad}"), Config::default()).is_none(), "{bad}");
        }
    }

    #[test]
    fn what_became_of_the_drafts() {
        let mut c = Counts { windows: 6, tokens: 10, drafts: 4, accepted: 3, guesses: 5, hits: 2, all: 2, all_s: 0.003, ..Default::default() };
        assert_eq!(drafting(&c), "drafts 3 right of 4 offered (75.0 %), windows run ahead 2 right of 5 made (40.0 %); all logits asked for 2 times in 10 tokens, 1.50 ms each");
        (c.drawn, c.keeps, c.best_keeps) = (8, 6.0, 5.0);
        assert!(drafting(&c).contains("; at the 8 places checked a drawn draft is right with 75.0 %, the best token with 62.5 %; "));
        assert!(drafting(&Counts::default()).ends_with("0 times in 0 tokens, 0.00 ms each"));
    }
}
