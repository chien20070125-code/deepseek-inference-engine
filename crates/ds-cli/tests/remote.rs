//! The engine (layers 0-19 + head, in this process) against `dsrs worker` (20-39) on 127.0.0.1. Needs the model files (env
//! DSRS_GGUF) and the RTX 5090; one test per GPU lock:
//!   cargo test -p ds-cli --release --offline --test remote -- --ignored --nocapture --test-threads 1 <name>

use ds_engine::sessions::Keep;
use ds_engine::write::{Counts, Reply, Writer};
use ds_engine::{Engine, EngineOpts, RemoteOpts, RowFmt};
use ds_spec::{Config, Dist};
use std::io::{BufRead, BufReader};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

#[path = "../../ds-engine/tests/support/requests.rs"]
mod requests;
#[path = "../../ds-engine/tests/support/mod.rs"]
mod support;
use support::{dir, limit, load, tokens};

const CASES: [(&str, &str, usize); 4] = [
    ("en", "Why is the sky blue? Answer in two sentences.", 24),
    ("zh", "請用兩句話解釋為什麼冬天比夏天冷。", 24),
    ("py", "Write a Python function that checks whether a number is prime.", 24),
    ("black hole", "用一句話說明什麼是黑洞。", 64),
];
/// All experts are computed on the CPU, except in a bulk read: where a window's expert is computed decides the last bits of a sum, so
/// only then two runs can be compared token by token.
fn exact() -> [String; 6] {
    let ram = limit("DSRS_TEST_RAM_GB", 24_000_000_000) as f64 / 1e9;
    ["--expert-gb".into(), "0".into(), "--ram-gb".into(), ram.to_string(), "--threads".into(), THREADS.to_string()]
}
/// Of each of the two processes.
const THREADS: usize = 10;
const RAM: usize = 40_000_000_000;

/// The worker's program. DSRS_EXE names a copy of it, so that a build does not get in the way of a running test.
fn dsrs() -> PathBuf {
    std::env::var_os("DSRS_EXE").map_or_else(|| env!("CARGO_BIN_EXE_dsrs").into(), PathBuf::from)
}

/// A child process that dies with the test.
struct Proc(Child);

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Setup {
    addr: SocketAddr,
    key: PathBuf,
}

impl Setup {
    fn new() -> Setup {
        let runs = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/e4"));
        std::fs::create_dir_all(&runs).unwrap();
        let key = runs.join(format!("test-{}.key", std::process::id()));
        let _ = std::fs::remove_file(&key);
        assert!(Command::new(dsrs()).arg("make-key").arg(&key).status().unwrap().success());
        // the first free port from a start that differs between runs
        let from = 24000 + (std::process::id() % 5000) as u16;
        let addr = (from..from + 100).find_map(|p| TcpListener::bind(("127.0.0.1", p)).ok()).unwrap().local_addr().unwrap();
        Setup { addr, key }
    }

    fn worker(&self, extra: &[&str]) -> Proc {
        let mut c = Command::new(dsrs())
            .args(["worker", "--listen", &self.addr.to_string(), "--layers", "20-39"])
            .args(exact())
            .arg("--key-file")
            .arg(&self.key)
            .arg("--gguf")
            .arg(dir())
            .args(extra)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let err = c.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(err).lines().map_while(Result::ok) {
                println!("[worker] {l}");
                if l.contains("listening on") {
                    let _ = tx.send(());
                }
            }
        });
        let p = Proc(c);
        rx.recv_timeout(Duration::from_secs(180)).expect("the worker did not come up");
        p
    }

    fn opts(&self, first_layer: usize) -> EngineOpts {
        let remote = RemoteOpts { addrs: vec![self.addr], key_file: self.key.clone(), first_layer, timeout: Duration::from_secs(60), wait: Duration::ZERO, fmt: RowFmt::F32 };
        EngineOpts { expert_bytes: 0, ram_bytes: RAM, threads: THREADS, remote: Some(remote), read_from: usize::MAX, ..EngineOpts::default() }
    }
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.key);
    }
}

fn chat(e: &Engine, prompt: &str) -> Vec<u32> {
    tokens(e, &format!("<｜User｜>{prompt}<｜Assistant｜></think>"))
}

/// Some 8,000 tokens.
fn long_text(e: &Engine) -> Vec<u32> {
    let doc = include_str!("../../ds-ref/src/model.rs");
    tokens(e, &doc.chars().skip(1000).take(26_000).collect::<String>())
}

/// Logits after a bulk read with rows that only the first layers need, after a second one at an odd position, and after a window; then
/// the log-probabilities of the next 127 tokens.
fn reads(e: &mut Engine, block: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let ids = long_text(e);
    e.reset();
    e.read_block = block;
    let t0 = Instant::now();
    let out = vec![e.read(0, &ids[..3001]).unwrap(), e.read(0, &ids[3001..3200]).unwrap(), e.feed(0, &ids[3200..3203], 2).unwrap()];
    println!("3203 tokens read in {:.1} s", t0.elapsed().as_secs_f64());
    (out, e.score(0, &ids[3203..3331], 8).unwrap())
}

/// The last bits of a read depend on its cuts, so two ways to read a text agree like two runs on different hardware: the text after it
/// has to be as likely. Prints how far the distributions after the three calls of [`reads`] are apart (Kullback-Leibler, nats).
fn same_text(what: &str, a: &(Vec<Vec<f32>>, Vec<f32>), b: &(Vec<Vec<f32>>, Vec<f32>)) {
    let logp = |v: &[f32]| -> Vec<f64> {
        let top = v.iter().copied().fold(f32::MIN, f32::max);
        let sum = v.iter().map(|&x| ((x - top) as f64).exp()).sum::<f64>().ln();
        v.iter().map(|&x| (x - top) as f64 - sum).collect()
    };
    let kl = |(p, q): (&Vec<f32>, &Vec<f32>)| logp(p).iter().zip(logp(q)).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
    let d: Vec<f64> = a.1.iter().zip(&b.1).map(|(x, y)| (x - y) as f64).collect();
    let (n, mean) = (d.len() as f64, d.iter().sum::<f64>() / d.len() as f64);
    let rms = (d.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    let mean_of = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!("{what}: {:.4?} nats apart; log-prob of the text after it {:.4} against {:.4}, rms per token {rms:.3}", a.0.iter().zip(&b.0).map(kl).collect::<Vec<_>>(), mean_of(&a.1), mean_of(&b.1));
    assert!(mean.abs() <= 4.0 * rms / n.sqrt(), "{what}: the text after the read");
}

/// Greedy ids, at most `max`, ending after end-of-text (id 1).
fn greedy(e: &mut Engine, prompt: &[u32], max: usize) -> Result<Vec<u32>, String> {
    let mut logits = e.feed(0, prompt, 2)?;
    let mut out = Vec::new();
    loop {
        let next = ds_sample::argmax(&logits).unwrap() as u32;
        out.push(next);
        if next == 1 || out.len() == max {
            return Ok(out);
        }
        logits = e.feed(0, &[next], 1)?;
    }
}

fn all_cases(e: &mut Engine) -> Vec<Vec<u32>> {
    CASES
        .iter()
        .map(|&(name, p, max)| {
            e.reset();
            let ids = chat(e, p);
            let out = greedy(e, &ids, max).unwrap();
            println!("{name}: {} ids {out:?}", out.len());
            out
        })
        .collect()
}

fn vram() -> u64 {
    ds_cuda::device_info(0).map(|d| d.total_mib - d.free_mib).unwrap()
}

/// Saved conversations with half of their rows on a worker that ends in between and comes back empty.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_go_on_over_the_link() {
    let s = Setup::new();
    let extra = ["--split", "30", "--ctx", "8192"];
    let mut w = Some(s.worker(&extra));
    let mut e = load(EngineOpts { max_pos: 8192, ..s.opts(20) });
    let (long, zh) = (long_text(&e), tokens(&e, include_str!("../../ds-engine/tests/data/passage_zh.txt")));
    requests::run(&mut e, &long, &zh, &mut || {
        drop(w.take());
        w = Some(s.worker(&extra));
    }, true);
}

/// Conversations that are kept on the worker's disk go on when the server has restarted, and the worker too.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_go_on_after_a_restart_from_the_workers_disk() {
    let s = Setup::new();
    let kept = std::env::temp_dir().join(format!("dsrs-worker-keep-{}", std::process::id()));
    let extra = ["--ctx", "8192", "--seats", "2", "--keep-dir", kept.to_str().unwrap()];
    let mut w = Some(s.worker(&extra));
    let mut e = load(EngineOpts { max_pos: 8192, seats: 2, ..s.opts(20) });
    let long = long_text(&e);
    requests::restart(&mut e, &long, &|e| Arc::new(e.worker_folder().unwrap()), &mut || {
        drop(w.take());
        w = Some(s.worker(&extra));
    });
    println!("{} files at the worker", Keep::forget(&kept).unwrap());
    std::fs::remove_dir(&kept).unwrap();
}

/// Over SSH a worker loses its input and the other end of what it prints at the same time. It has to end all the same, with an engine connected and with a folder for conversations: a worker
/// that stays keeps the VRAM and the port.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn a_worker_ends_with_its_input_though_nobody_reads_what_it_prints() {
    let s = Setup::new();
    let kept = std::env::temp_dir().join(format!("dsrs-worker-ends-{}", std::process::id()));
    for engine in [false, true] {
        let mut c = Command::new(dsrs())
            .args(["worker", "--with-stdin", "yes", "--listen", &s.addr.to_string(), "--layers", "20-39", "--expert-gb", "0", "--ram-gb", "4", "--keep-dir", kept.to_str().unwrap()])
            .arg("--key-file")
            .arg(&s.key)
            .arg("--gguf")
            .arg(dir())
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut err = BufReader::new(c.stderr.take().unwrap());
        let mut p = Proc(c);
        let mut line = String::new();
        while !line.contains("offers") {
            line.clear();
            assert!(err.read_line(&mut line).unwrap() > 0, "the worker did not come up");
        }
        // an engine on the line: when it goes, the worker says so, too
        let link = engine.then(|| std::net::TcpStream::connect(s.addr).unwrap());
        drop(err);
        drop(link);
        std::thread::sleep(Duration::from_millis(300));
        drop(p.0.stdin.take());
        let t = Instant::now();
        let end = loop {
            if let Some(e) = p.0.try_wait().unwrap() {
                break e;
            }
            assert!(t.elapsed() < Duration::from_secs(5), "the worker is still there (engine: {engine})");
            std::thread::sleep(Duration::from_millis(20));
        };
        println!("ended after {:.2} s: {end}", t.elapsed().as_secs_f64());
        assert!(end.success());
    }
    let _ = std::fs::remove_dir(&kept);
}

/// The state behind a part of a bulk read has nothing of the worker's rows.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_part_soon_behind_a_state_over_the_link() {
    let s = Setup::new();
    let _w = s.worker(&["--ctx", "8192"]);
    let mut e = load(EngineOpts { max_pos: 8192, ..s.opts(20) });
    let long = long_text(&e);
    requests::forks(&mut e, &long);
}

/// Prompts beside a long read, which the worker too reads step by step.
#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn prompts_beside_a_long_read_over_the_link() {
    let s = Setup::new();
    let _w = s.worker(&["--ctx", "8192", "--seats", "2"]);
    let mut e = load(EngineOpts { max_pos: 8192, seats: 2, ..s.opts(20) });
    let (long, zh) = (long_text(&e), tokens(&e, include_str!("../../ds-engine/tests/data/passage_zh.txt")));
    requests::beside(&mut e, &long, &zh);
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn remote_gives_the_local_ids() {
    let s = Setup::new();
    let mut e = load(EngineOpts { expert_bytes: 0, ram_bytes: RAM + 24_000_000_000, read_from: usize::MAX, ..EngineOpts::default() });
    let (local, whole) = (all_cases(&mut e), reads(&mut e, 4096));
    same_text("one process, blocks of 1500 rows against one block", &reads(&mut e, 1500), &whole);
    drop(e);
    for (what, extra) in [("split 20", &[][..]), ("split 20 + 30", &["--split", "30"][..])] {
        let _w = s.worker(extra);
        let mut e = load(s.opts(20));
        assert_eq!(all_cases(&mut e), local, "{what}");
        // the streams of a read travel as fp16, so its last bits are others
        same_text(&format!("{what}, one block"), &reads(&mut e, 4096), &whole);
        // the worker takes the rows of all blocks of a read at once, so these are not the cuts of one process
        same_text(&format!("{what}, blocks of 1500 rows against one block"), &reads(&mut e, 1500), &whole);
        let t = e.take_remote_times();
        println!("{what}: identical ids on {} prompts; both processes loaded and used: {} MiB of VRAM in use; {}", local.len(), vram(), ds_engine::remote::summary(&t));
        assert!(vram() < 27_000);
    }
}

/// The replies to `prompts`, written together with the drafter: ids as [`greedy`] gives them. The drafts are those of sampled replies, so they are
/// drawn if the rules say so.
fn drafted(e: &mut Engine, prompts: &[Vec<u32>], max: usize, c: Config) -> Vec<(Vec<u32>, Counts)> {
    e.reset();
    let mut choose = |_: usize, n: &ds_engine::write::Next, _: &[u32]| n.best().map(Dist::point);
    let mut w = Writer::default();
    for (seat, p) in prompts.iter().enumerate() {
        let first = ds_sample::argmax(&e.feed(seat, p, 8).unwrap()).unwrap() as u32;
        w.add(e, Reply::new(seat, [&p[..], &[first]].concat(), max - 1, &ds_sample::SamplerConfig::default(), c)).unwrap();
    }
    let mut out = vec![(Vec::new(), Counts::default()); prompts.len()];
    while !w.replies().is_empty() {
        for seat in 0..prompts.len() {
            let Some(r) = w.replies().iter().find(|r| r.seat == seat) else { continue };
            let ids = &r.tokens[prompts[seat].len()..];
            if let Some(n) = ids.iter().position(|&t| t == 1).or((r.room == 0).then(|| ids.len() - 1)) {
                let r = w.end(e, seat).unwrap();
                out[seat] = (r.tokens[prompts[seat].len()..][..=n].to_vec(), r.counts);
            }
        }
        if !w.replies().is_empty() {
            w.step(e, &mut choose).unwrap();
        }
    }
    out
}

/// Drafts, windows run ahead and a second conversation do not change a token. Every expert is computed on the CPU here: where an
/// expert is computed decides the last bits of a sum, so only then two runs can be compared token by token.
fn drafted_is_plain(c: Config) -> Counts {
    let s = Setup::new();
    let _w = s.worker(&["--split", "30", "--seats", "2"]);
    let mut e = load(EngineOpts { seats: 2, draft: true, ..s.opts(20) });
    let max = 40;
    let prompts: Vec<Vec<u32>> = CASES[..3].iter().map(|c| chat(&e, c.1)).collect();
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            e.reset();
            greedy(&mut e, p, max).unwrap()
        })
        .collect();
    let mut sum = Counts::default();
    for (i, p) in prompts.iter().enumerate() {
        let t0 = Instant::now();
        let r = drafted(&mut e, std::slice::from_ref(p), max, c).remove(0);
        println!("{}: {:?}, {:.1} s", CASES[i].0, r.1, t0.elapsed().as_secs_f64());
        assert_eq!(r.0, plain[i], "{}", CASES[i].0);
        sum.add(&r.1);
    }
    for pair in [[0usize, 1], [1, 2]] {
        let r = drafted(&mut e, &pair.map(|i| prompts[i].clone()), max, c);
        println!("{} and {} together: {:?} / {:?}", CASES[pair[0]].0, CASES[pair[1]].0, r[0].1, r[1].1);
        assert!((0..2).all(|k| r[k].0 == plain[pair[k]]), "two together: {:?} instead of {:?}", r, pair.map(|i| &plain[i]));
    }
    sum
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn drafted_text_is_the_plain_text() {
    let n = drafted_is_plain(Config::default());
    assert!(n.hits > 10 && n.guesses > n.hits + 10, "right and wrong windows run ahead: {n:?}");
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn text_with_every_draft_tried_is_the_plain_text() {
    let n = drafted_is_plain(Config { conf_min: 0.0, cum_min: 0.0, max_drafts: 5, skip_below: 0.0, cool_down: false, guess_rows: 3, guess_min: 0.0, guess_floor: 0.0, guess_cum: 0.0, ..Config::default() });
    assert!(n.accepted > 50 && n.drafts > n.accepted + 50, "right and wrong drafts: {n:?}");
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn text_with_drawn_drafts_is_the_plain_text() {
    let n = drafted_is_plain(Config { draft_temp: 1.0, ..Config::default() });
    assert!(n.drawn > 50 && n.hits > 10 && n.guesses > n.hits + 10, "right and wrong ones: {n:?}");
}

/// Runs `what` once behind `start` to see how long it takes, and once more with a cancel after half that time.
fn cancel_half_way(e: &mut Engine, start: impl Fn(&mut Engine), what: impl Fn(&mut Engine) -> Result<Vec<f32>, String>) {
    start(e);
    let t0 = Instant::now();
    what(e).unwrap();
    let whole = t0.elapsed();
    start(e);
    let c = e.cancel_handle();
    let t = std::thread::spawn(move || {
        std::thread::sleep(whole / 2);
        c.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    assert_eq!(what(e).unwrap_err(), "cancelled", "it takes {whole:?} without a cancel");
    t.join().unwrap();
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn cancel_and_killed_processes() {
    let s = Setup::new();
    let mut w = s.worker(&[]);

    // a worker that holds other layers than the engine asks for
    let e = Engine::load(&dir(), &s.opts(14), &mut |_| {}).err().unwrap();
    println!("refused: {e}");
    assert!(e.contains("does not hold the layers"));

    let mut e = load(s.opts(20));
    let (zh, en) = (chat(&e, CASES[1].1), chat(&e, CASES[0].1));
    let want_zh = greedy(&mut e, &zh, 24).unwrap();
    e.reset();
    let want_en = greedy(&mut e, &en, 24).unwrap();

    // cancel while a long prompt is being read, then go on from where it stopped
    cancel_half_way(&mut e, |e| e.reset(), |e| e.feed(0, &zh, 2));
    let at = e.pos(0);
    assert!(at > 0 && at < zh.len(), "the cancel did not come in the middle of the prompt");
    println!("cancelled at position {at} of {}", zh.len());
    assert_eq!(greedy(&mut e, &zh[at..], 24).unwrap(), want_zh, "continued after a cancel");
    // cancel a bulk read: rows that the old position needs are gone, so the conversation is empty
    let long = long_text(&e);
    let start = |e: &mut Engine| {
        e.reset();
        e.feed(0, &zh, 8).unwrap();
    };
    cancel_half_way(&mut e, start, |e| e.read(0, &long[..3900]));
    assert_eq!(e.pos(0), 0);
    assert_eq!(greedy(&mut e, &zh, 24).unwrap(), want_zh, "after a cancelled bulk read");
    // a second conversation after a cancel
    e.reset();
    e.feed(0, &zh[..6], 2).unwrap();
    e.cancel_handle().store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(e.feed(0, &zh[6..8], 2).unwrap_err(), "cancelled");
    e.reset();
    assert_eq!(greedy(&mut e, &en, 24).unwrap(), want_en, "second conversation after a cancel");

    // the worker is killed in the middle of a generation
    e.reset();
    let mut logits = e.feed(0, &zh, 2).unwrap();
    for _ in 0..5 {
        logits = e.feed(0, &[ds_sample::argmax(&logits).unwrap() as u32], 1).unwrap();
    }
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        w.0.kill().unwrap();
        w.0.wait().unwrap();
        Instant::now()
    });
    let err = loop {
        match e.feed(0, &[ds_sample::argmax(&logits).unwrap() as u32], 1) {
            Ok(l) => logits = l,
            Err(err) => break err,
        }
        assert!(e.pos(0) < 4000, "the worker did not die");
    };
    let killed = killer.join().unwrap();
    println!("worker killed: {err:?} after {:.2} s", killed.elapsed().as_secs_f64());
    assert!(err.contains("reset") && killed.elapsed() < Duration::from_secs(10));
    e.reset();
    let err = e.feed(0, &zh, 2).unwrap_err();
    println!("with no worker: {err:?}");
    assert!(err.contains("cannot connect"));
    assert_eq!(e.pos(0), 0);
    // a new worker: the same engine goes on with a new conversation
    let _w = s.worker(&[]);
    e.reset();
    assert_eq!(greedy(&mut e, &zh, 24).unwrap(), want_zh, "after a worker restart");
    drop(e);

    // the engine (another process) is killed in the middle of a generation; the worker takes the next one
    let mut c = Command::new(dsrs())
        .args(["gpu-generate", "--prompt", CASES[1].1, "--max-tokens", "300", "--steps"])
        .args(exact())
        .args(["--remote", &s.addr.to_string(), "--key-file"])
        .arg(&s.key)
        .arg("--gguf")
        .arg(dir())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let out = BufReader::new(c.stdout.take().unwrap());
    let mut engine = Proc(c);
    let steps = out.lines().map_while(Result::ok).filter(|l| l.starts_with("token ")).take(10).count();
    assert_eq!(steps, 10, "the other engine did not generate");
    engine.0.kill().unwrap();
    engine.0.wait().unwrap();
    println!("engine process killed after {steps} tokens");
    let mut e = load(s.opts(20));
    assert_eq!(greedy(&mut e, &zh, 24).unwrap(), want_zh, "after a killed engine");
    println!("cancel, killed worker and killed engine: ok; {} MiB of VRAM in use", vram());
}
