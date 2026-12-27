//! `dsrs serve`: the model behind an OpenAI-compatible HTTP API.

use ds_engine::{shards, Engine};
use ds_gguf::GgufSet;
use ds_host::{Config, DeepSeek, Eyes, Host};
use ds_serve::api::{Api, ApiCfg};
use ds_serve::family::Family;
use ds_serve::http::Limits;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

const USAGE: &str = "dsrs serve --listen 127.0.0.1:PORT [--seats 2] [--model-name NAME] [--alias NAME].. [--api-keys FILE] [--allowed-host NAME].. [--cors-origin ORIGIN]..
            [--queue 16] [--keep-gb 8] [--keep-dir FOLDER|worker] [--keep-disk-gb 40] [--pictures] [--picture-cache 512] <options of the engine, as of gpu-generate: --remote, --key-file, --draft, --draft-temp, --ctx, --expert-gb, --ram-gb, ..>
  --api-keys  one key a line, never printed; without it only requests to this PC's own names are answered
  --keep-gb   host memory for conversations that are not in a seat
  --keep-dir  keep conversations in this folder too, so that they are there after a restart; their TEXT then lies on the disk.
              dsrs forget FOLDER deletes them. With the word `worker`: in the folder of dsrs worker --keep-dir FOLDER, on that PC's disk
              (dsrs forget is then run there)
  --keep-disk-gb  most of the disk for them; the ones used the longest ago go first. What this PC knows of them takes 1.6 MB of its memory a GB
  --pictures  take pictures too (mmproj*.gguf of the model directory): 1 GB of host memory, and 1.4 GB of VRAM free while one is encoded
  --picture-cache  MB of decoded pictures kept, so that one sent again is not decoded again; 0 = none";

pub fn run(args: &[String]) {
    if let Err(e) = run_inner(args) {
        eprintln!("error: {e}\n{USAGE}");
        std::process::exit(1);
    }
}

/// The engine is taken for hung when one of its steps, which last seconds at most, has lasted so long: better a new start than nothing.
const HUNG: Duration = Duration::from_secs(120);

/// The keys of a file; the message of an error does not show what is in it.
fn keys(file: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("--api-keys: {file}: {e}"))?;
    let keys: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_string).collect();
    if keys.is_empty() {
        return Err(format!("--api-keys: no key in {file}"));
    }
    Ok(keys)
}

/// `dsrs forget FOLDER`: delete the conversations that `--keep-dir` kept there. For the PC that has the folder.
pub fn forget(args: &[String]) {
    let [dir] = args else {
        eprintln!("dsrs forget <folder>: delete the conversations that dsrs serve --keep-dir kept there, and nothing else");
        std::process::exit(1);
    };
    match ds_engine::sessions::Keep::forget(Path::new(dir)) {
        Ok(n) => println!("{n} files of conversations deleted from {dir}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

/// What is read once at the start ([`DeepSeek::warm_up`]): Chinese, English and code, a few thousand tokens.
fn warm_text() -> String {
    const PARTS: [&str; 6] = [
        "請用繁體中文說明這一段在講什麼，並且舉一個生活中的例子。早上六點多，巷口的早餐店已經開始煎蛋餅，老闆一邊招呼熟客，一邊把剛磨好的豆漿倒進大鍋。\
學生趕著上課，上班族邊走邊看手機，附近的公園裡有人在打太極拳。如果明天下雨，記得帶傘，也可以改搭捷運。",
        "Summarise the following paragraph in two sentences and list the open questions. The team moved the service to a new machine last week. Latency went \
down by a third, but two background jobs now start later than planned, and nobody has checked whether the backups still run on the old schedule.",
        "```python\nfrom dataclasses import dataclass\n\n@dataclass\nclass Sample:\n    time: float\n    value: float\n\ndef mean(samples: list[Sample]) -> float:\n    \"\"\"The mean value; 0.0 for an empty list.\"\"\"\n    if not samples:\n        return 0.0\n    return sum(s.value for s in samples) / len(samples)\n```",
        "降壓轉換器的輸入電壓是 24 V，輸出 12 V、5 A，切換頻率 200 kHz。請先算出責任週期與電感漣波電流，再選電感值和輸出電容，最後說明補償迴路怎麼設計，相位裕度要留多少，\
以及量測時探棒的地線為什麼要短。",
        "| item | count | price |\n|---|---|---|\n| screws | 120 | 0.05 |\n| brackets | 8 | 1.75 |\n\nWhat does the whole order cost, and what would change with a discount of 12 % on orders above 15? Show each step of the calculation.",
        "```javascript\nconst seen = new Map();\nexport function count(words) {\n  for (const w of words) seen.set(w, (seen.get(w) ?? 0) + 1);\n  return [...seen].sort((a, b) => b[1] - a[1]).slice(0, 10);\n}\n```\n這個函式每次呼叫都會累加，請指出問題，改成不保留狀態的寫法，並補上測試。",
    ];
    (0..30).map(|i| format!("{}. {}\n\n", i + 1, PARTS[i % PARTS.len()])).collect()
}

/// `start` makes the host, whose thread waits for the text to warm up with, and `make` makes that text on this thread meanwhile.
fn beside<H, T>(start: impl FnOnce(Receiver<Vec<u32>>) -> H, make: impl FnOnce() -> Result<(T, Vec<u32>), String>) -> Result<(H, T), String> {
    let (text, warm) = channel();
    let host = start(warm);
    // declared after the host, so gone before it: a host that is dropped waits for its thread, which would wait here for the text for ever
    let text = text;
    let (made, ids) = make()?;
    let _ = text.send(ids); // an engine that has not loaded has said so itself
    Ok((host, made))
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let mut api = ApiCfg { images: false, log: true, ..ApiCfg::default() };
    let (mut listen, mut seats, mut keep_gb, mut queue, mut rest) = (None, 2usize, 8.0f64, 16usize, Vec::new());
    let (mut keep_dir, mut keep_disk_gb) = (None, 40.0f64);
    let mut i = 0;
    while i < args.len() {
        let k = args[i].as_str();
        let v = || args.get(i + 1).cloned().ok_or_else(|| format!("{k} needs a value"));
        let bad = || format!("{k}: bad value {}", args[i + 1]);
        match k {
            "--listen" => listen = Some(v()?),
            "--seats" => seats = v()?.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?,
            "--queue" => queue = v()?.parse().map_err(|_| bad())?,
            "--keep-gb" => keep_gb = v()?.parse().map_err(|_| bad())?,
            "--keep-dir" => keep_dir = Some(std::path::PathBuf::from(v()?)),
            "--keep-disk-gb" => keep_disk_gb = v()?.parse().map_err(|_| bad())?,
            "--model-name" => api.model = v()?,
            "--alias" => api.aliases.push(v()?),
            "--api-keys" => api.api_keys = keys(&v()?)?,
            "--allowed-host" => api.allowed_hosts.push(v()?),
            "--cors-origin" => api.cors_origins.push(v()?),
            "--picture-cache" => ds_serve::picture::set_cache_bytes(v()?.parse::<usize>().map_err(|_| bad())?.saturating_mul(1 << 20)),
            "--pictures" => {
                api.images = true;
                i += 1;
                continue;
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let listen = listen.ok_or("--listen is required")?;
    let (gguf, opts, rules) = super::gencli::engine_args(&rest)?;
    // a picture takes up to 1.4 GB of VRAM while it is encoded, and those that were encoded stay in RAM
    let (leave_ram, leave_vram) = if api.images { (1e9, 1_400_000_000) } else { (0.0, 0) };
    let opts = ds_engine::EngineOpts { seats, leave_ram: (keep_gb * 1e9 + leave_ram) as u64, leave_vram, ..opts };
    let far = keep_dir.as_deref() == Some(Path::new("worker"));
    if far && opts.remote.is_none() {
        return Err("--keep-dir worker: there is no worker without --remote (a folder of this name is .\\worker)".into());
    }
    let set = GgufSet::open_paths(&shards(Path::new(&gguf))?).map_err(|e| e.to_string())?;
    let keep = match keep_dir {
        Some(dir) => Some((dir, ds_engine::sessions::identity(Path::new(&gguf), &opts)?)),
        None => None,
    };
    let most = opts.max_pos / 2;
    let cfg = Config { model: api.model.clone(), queue, ..Config::default() };
    let (t0, pictures) = (Instant::now(), api.images);
    // the engine loads on its thread while the tokenizer is built on this one
    let start = |warm: Receiver<Vec<u32>>| {
        Arc::new(Host::start(cfg, move |_| {
            // the picture encoder too: its file is small, and decoding it is work for one CPU
            let eyes = pictures.then(|| {
                let gguf = gguf.clone();
                std::thread::spawn(move || {
                    let t = Instant::now();
                    Eyes::load(&gguf).inspect(|_| eprintln!("picture encoder: {:.1} s, beside the model", t.elapsed().as_secs_f64()))
                })
            });
            let e = Engine::load(&gguf, &opts, &mut |s| eprintln!("{s}"))?;
            let eyes = eyes.map(|t| t.join().map_err(|_| "the thread that loads the picture encoder has ended")?).transpose()?;
            let mut m = DeepSeek::new(e, rules, (keep_gb * 1e9) as u64, eyes);
            let warm = warm.recv().map_err(|_| "there is no text to warm up with")?;
            let t = Instant::now();
            m.warm_up(&warm)?;
            eprintln!("warm after {:.1} s more", t.elapsed().as_secs_f64());
            if let Some((dir, id)) = &keep {
                // the server is of use without them, but then it is without them until its next start: a connection that has failed gets a second chance
                let mut keep = || m.keep_on_disk((!far).then_some(dir), *id, (keep_disk_gb * 1e9) as u64);
                match keep().or_else(|e| {
                    eprintln!("conversations on the disk: {e}; once more");
                    std::thread::sleep(Duration::from_secs(1));
                    keep()
                }) {
                    Ok(found) => eprintln!("{found}"),
                    Err(e) => eprintln!("warning: conversations are not kept on the disk: {e}"),
                }
            }
            Ok(m)
        }))
    };
    let (host, tok) = beside(start, || {
        let tok = Arc::new(super::refcli::tokenizer(&set)?);
        drop(set);
        eprintln!("tokenizer: {:.1} s, beside the model", t0.elapsed().as_secs_f64());
        let mut ids = tok.encode(&format!("<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜></think>", warm_text()), true);
        ids.truncate(most);
        Ok((tok, ids))
    })?;
    let (server, _api) = Api::of(Family::DeepSeek, api, host.clone(), tok).serve(&listen, Limits::default()).map_err(|e| format!("cannot listen on {listen}: {e}"))?;
    println!("listening on http://{}", server.local_addr());
    let mut ready = false;
    loop {
        if let Some(why) = host.down() {
            return Err(why);
        }
        if host.at_one_step() > HUNG {
            eprintln!("error: {} the engine hangs", ds_core::os::now());
            // an orderly end would wait for the engine
            ds_core::os::end_now(3);
        }
        if !ready && ds_core::engine::Engine::status(&*host).ready {
            ready = true;
            println!("ready after {:.1} s", t0.elapsed().as_secs_f64());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::RecvError;
    use std::thread::JoinHandle;

    /// Like [`Host`]: its thread waits for the text, and a drop waits for the thread.
    struct Waits(Option<JoinHandle<()>>);
    impl Drop for Waits {
        fn drop(&mut self) {
            let _ = self.0.take().map(JoinHandle::join);
        }
    }

    fn waits(got: std::sync::mpsc::Sender<Result<Vec<u32>, RecvError>>) -> impl FnOnce(Receiver<Vec<u32>>) -> Waits {
        move |warm| Waits(Some(std::thread::spawn(move || got.send(warm.recv()).unwrap())))
    }

    #[test]
    fn the_worker_cannot_keep_conversations_if_there_is_none() {
        let args = ["--listen", "127.0.0.1:0", "--keep-dir", "worker"].map(String::from);
        assert!(run_inner(&args).unwrap_err().contains("without --remote"));
    }

    #[test]
    fn a_text_that_cannot_be_made_does_not_leave_the_engine_waiting() {
        let (done, ended) = channel();
        std::thread::spawn(move || {
            let (got, warm) = channel();
            let r = beside(waits(got), || Err::<((), Vec<u32>), _>("no tokenizer".to_string()));
            done.send((r.err(), warm.recv().unwrap())).unwrap();
        });
        let (error, warm) = ended.recv_timeout(Duration::from_secs(10)).expect("the host waits for a text that does not come");
        assert_eq!((error.as_deref(), warm), (Some("no tokenizer"), Err(RecvError)));
        let (got, warm) = channel();
        let (host, made) = beside(waits(got), || Ok((7, vec![1, 2]))).unwrap();
        assert_eq!((made, warm.recv_timeout(Duration::from_secs(10)).unwrap()), (7, Ok(vec![1, 2])));
        drop(host);
    }
}
