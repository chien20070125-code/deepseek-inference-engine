//! `dsrs worker`: the last layers of the model in their own process; `dsrs make-key`: the link's key file.

use ds_engine::{build_stages, far, host_model, remote, shards, StageOpts};
use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const MODEL: &str = r"models/DeepSeek-V4.1-Flash";

const USAGE: &str = "dsrs worker --listen 127.0.0.1:PORT[,ADDRESS:PORT] --layers 20-39 --key-file F [--split 30[,..]] [--expert-gb 8] [--ctx 4096]
            [--gguf <model dir>] [--threads n] [--seats 1] [--ram-gb 40] [--devices 0,1 | 0+1] [--counts <file>] [--keep-dir <folder>]
            [--with-stdin yes]
dsrs make-key <file>   (a new random key; the file must not exist; the key is never printed)
  --split    first layer of each further stage in this process; one behind layer 20 has conversations of up to 16384 tokens
  --devices  the CUDA device of each stage; a+b: two devices that each compute half of every layer of the stage (default: all stages on
             device 0). --expert-gb then counts per device
  --keep-dir  offer this folder to dsrs serve --keep-dir worker, for conversations; their TEXT then lies on this PC's disk. dsrs forget <folder>
             deletes them
  --with-stdin yes  end when the input ends: over SSH, with the connection or with the program that has started it";

pub fn make_key(args: &[String]) {
    let r = match args {
        [p] => ds_link::create_key_file(std::path::Path::new(p)).map_err(|e| format!("{p}: {e}")),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// A line on stderr. Over SSH its other end is gone when the connection is: `eprintln!` panics then, and the thread that has to end this process with it.
fn say(line: &str) {
    let _ = writeln!(std::io::stderr(), "worker: {line}");
}

pub fn run(args: &[String]) {
    if let Err(e) = run_inner(args) {
        eprintln!("error: {e}\n{USAGE}");
        std::process::exit(1);
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let (mut gguf, mut listen, mut layers, mut key_file) = (PathBuf::from(MODEL), Vec::<SocketAddr>::new(), None, None);
    let (mut split, mut expert_gb, mut ctx, mut threads) = (Vec::<usize>::new(), 8.0f64, 4096usize, 0usize);
    let (mut ram_gb, mut seats) = (40.0f64, 1usize);
    let mut devices = Vec::<Vec<i32>>::new();
    let mut counts = None;
    let mut dense = None;
    let mut keep_dir = None;
    for kv in args.chunks(2) {
        let [k, v] = kv else { return Err(format!("{} needs a value", kv[0])) };
        let bad = |_| format!("{k}: bad value {v}");
        match k.as_str() {
            "--gguf" => gguf = PathBuf::from(v),
            "--listen" => listen = v.split(',').map(|a| a.parse().map_err(|_| format!("--listen: bad address {a}"))).collect::<Result<_, _>>()?,
            "--key-file" => key_file = Some(PathBuf::from(v)),
            "--layers" => {
                let (a, b) = v.split_once('-').ok_or("--layers: first-last")?;
                layers = Some(a.parse::<usize>().map_err(bad)?..b.parse::<usize>().map_err(bad)? + 1);
            }
            "--split" => split = v.split(',').map(|s| s.parse().map_err(bad)).collect::<Result<_, _>>()?,
            "--expert-gb" => expert_gb = v.parse().map_err(|_| format!("{k}: bad value {v}"))?,
            "--ctx" => ctx = v.parse().map_err(bad)?,
            "--devices" => devices = v.split(',').map(|s| s.split('+').map(|d| d.parse().map_err(|_| format!("{k}: bad value {v}"))).collect()).collect::<Result<_, _>>()?,
            "--counts" => counts = Some(PathBuf::from(v)),
            "--keep-dir" => keep_dir = Some(PathBuf::from(v)),
            "--dense" => dense = Some(std::sync::Arc::new(ds_engine::dense::Dense::open(std::path::Path::new(v))?)),
            "--ram-gb" => ram_gb = v.parse().map_err(|_| format!("{k}: bad value {v}"))?,
            "--seats" => seats = v.parse().map_err(bad)?,
            "--with-stdin" if v == "yes" => {
                std::thread::spawn(|| {
                    let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
                    say(&format!("{} the input has ended", ds_core::os::now()));
                    // an orderly end would wait for the cards
                    ds_core::os::end_now(0);
                });
            }
            "--threads" => threads = v.parse().map_err(bad)?,
            o => return Err(format!("unknown argument {o}")),
        }
    }
    let counts = counts.map(|p| crate::gencli::read_counts(&p, &gguf)).transpose()?;
    if listen.is_empty() {
        return Err("--listen is required".into());
    }
    let layers = layers.ok_or("--layers is required")?;
    let key_file = key_file.ok_or("--key-file is required")?;
    if listen.iter().any(|a| a.ip().is_unspecified()) {
        return Err("--listen: give the address of each interface".into());
    }
    let host = Arc::new(host_model(&shards(&gguf)?, Default::default())?);
    let id = remote::identity(&host.set, layers.clone())?;
    let cfg = remote::link_config(&key_file, id)?;
    let mut cuts = vec![layers.start];
    cuts.extend(split);
    cuts.push(layers.end);
    if !devices.is_empty() && devices.len() != cuts.len() - 1 {
        return Err(format!("--devices: {} entries for {} stages", devices.len(), cuts.len() - 1));
    }
    let mut stages = build_stages(&host, &cuts, &devices, &StageOpts { max_pos: ctx, seats, expert_bytes: (expert_gb * 1e9) as usize, ram_bytes: (ram_gb * 1e9) as usize, leave_ram: 0, leave_vram: 0, threads, per_layer: false, devices: vec![0], counts, dense }, &mut |s| eprintln!("{s}"))?;
    let listener = ds_link::Listener::bind(&listen, cfg.clone()).map_err(|e| format!("listen on {listen:?}: {e}"))?;
    eprintln!("worker: layers {layers:?}, listening on {}", listen.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", "));
    if let Some(d) = &keep_dir {
        eprintln!("worker: offers {} for conversations", d.display());
    }
    let never = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| far::serve(&listener, &cfg, keep_dir.as_deref(), &never));
        remote::serve(&listener, &mut stages, &never, &mut |s| say(s));
    });
    Ok(())
}
