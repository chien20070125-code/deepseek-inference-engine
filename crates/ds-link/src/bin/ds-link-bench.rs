//! Link benchmark: round-trip time per message size.
//!
//!   ds-link-bench loopback [--count N] [--quiet US]
//!       worker and main side in this process, 127.0.0.1, port chosen by the OS, a random key in a temp folder
//!   ds-link-bench serve --bind HOST:PORT [--bind HOST:PORT ...] --key-file PATH [--model NAME]
//!       worker side for the real two-PC measurement: accepts one session and echoes RUN as RUN_OK
//!   ds-link-bench client --path HOST:PORT [--path HOST:PORT ...] --key-file PATH [--count N] [--quiet US] [--model NAME]
//!       main side: probes every path (the probe set), then times echo probes and RUN / RUN_OK round trips
//!   --quiet US: so many microseconds pass before each window, as while the engine runs its half (3500)
//!
//! Wildcard addresses (0.0.0.0, ::) are refused: bind the address of the path itself.

use ds_link::gmac::{Gmac, Sum};
use ds_link::sha256::sha256;
use ds_link::testutil::{create_tempdir_key, loopback0};
use ds_link::*;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// As in the engine's program.
#[global_allocator]
static ALLOC: ds_alloc::Keep = ds_alloc::Keep;

struct Rng(u64);
impl Rng {
    fn f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
    }
}

fn usage() -> ! {
    eprintln!("usage: ds-link-bench loopback [--count N] [--quiet US] | serve --bind ADDR... --key-file PATH [--model NAME] | client --path ADDR... --key-file PATH [--count N] [--quiet US] [--model NAME]");
    std::process::exit(2)
}

fn parse_addr(s: &str) -> SocketAddr {
    let a: SocketAddr = s.parse().unwrap_or_else(|_| {
        eprintln!("not an address:port: {s}");
        std::process::exit(2)
    });
    if a.ip().is_unspecified() {
        eprintln!("refusing the wildcard address {a}: use the address of the path");
        std::process::exit(2);
    }
    a
}

fn identity(model: &str) -> Identity {
    Identity { model_id: sha256(model.as_bytes()), settings: 0 }
}

fn us(d: Duration) -> String {
    format!("{:8.1}", d.as_secs_f64() * 1e6)
}

fn serve_loop(link: Arc<Link>) {
    loop {
        let m = match link.recv_timeout(Duration::from_millis(500)) {
            Ok(m) => m,
            Err(LinkError::Timeout) => continue,
            Err(_) => return,
        };
        let r = match &m.message {
            // as an engine's worker does: an output row and three rows for the drafter, as many values as the row that came
            Message::Run(r) => {
                let (x, taps) = r.rows.split_at(r.rows.len() / 4);
                let ok = RunOkRef { window: r.window, fmt: r.fmt, vals_per_row: r.vals_per_row / 4, rows: x, tap_fmt: RowFmt::F16, taps: &[taps], more: &[] };
                if link.reply_run(&m, &ok).is_err() {
                    return;
                }
                None
            }
            Message::Control(b) => Some(Message::Control(b.clone())),
            _ => None,
        };
        if let Some(r) = r {
            if link.reply(&m, &r).is_err() {
                return;
            }
        }
    }
}

fn client_run(link: &Link, count: usize, quiet: Duration) {
    let n_paths = link.path_info().len();
    println!("\n== probes per path (64 B x 1024, 80 KB x 200, 1 MiB goodput x 1 and 4 streams) ==");
    for p in 0..n_paths {
        match link.probe_path(p, 1024, 200, 20) {
            Ok(r) => println!(
                "path {p} ({}): 64 B p50 {} us  p99 {} us | 80 KB p50 {} us  p99 {} us | 1 MiB echo goodput {:.0} MB/s (1 stream) {:.0} MB/s (4 streams)",
                link.path_info()[p].name,
                us(r.rtt_64b.p50),
                us(r.rtt_64b.p99),
                us(r.rtt_80kb.p50),
                us(r.rtt_80kb.p99),
                r.goodput_1_stream_mb_s,
                r.goodput_4_streams_mb_s
            ),
            Err(e) => println!("path {p}: probe failed: {e}"),
        }
    }
    let lat = link.latency_path().unwrap_or(0);
    println!("\n== echo round trip per message size on path {lat} (link level only: no row packing, {count} x each) ==");
    println!("{:>12}  {:>10} {:>10} {:>10} {:>10}", "bytes", "min us", "p50 us", "p99 us", "max us");
    for size in [64usize, 4096, 40_992, 51_649, 81_952, 103_259, 1 << 20] {
        match link.probe_rtt(lat, size, count) {
            Ok(v) => {
                let s = Summary::of(&v).unwrap();
                println!("{:>12}  {} {} {} {}", size, us(s.min), us(s.p50), us(s.p99), us(s.max));
            }
            Err(e) => println!("{size:>12}  failed: {e}"),
        }
    }
    println!("\n== RUN / RUN_OK round trip (row = 20,480 values + 8 pre values, message packing included, {count} x each) ==");
    println!("{:>26}  {:>12} {:>10} {:>10} {:>10} {:>10}", "case", "bytes out", "min us", "p50 us", "p99 us", "max us");
    let mut rng = Rng(99);
    let rows: Vec<f32> = (0..8 * 20480 + 7).map(|_| rng.f32()).collect();
    for (name, fmt, t_of) in [
        ("f32, 1 row", RowFmt::F32, (|_i: usize| 1usize) as fn(usize) -> usize),
        ("fp16, 1 row", RowFmt::F16, |_| 1),
        ("f32, 2 rows", RowFmt::F32, |_| 2),
        ("fp16, 2 rows", RowFmt::F16, |_| 2),
        ("f32, 3 rows", RowFmt::F32, |_| 3),
        ("f32, 4 rows", RowFmt::F32, |_| 4),
        ("fp16, 4 rows", RowFmt::F16, |_| 4),
        ("f32, 8 rows", RowFmt::F32, |_| 8),
        ("fp16, 8 rows", RowFmt::F16, |_| 8),
    ] {
        let mut samples = Vec::with_capacity(count);
        let mut bytes = 0usize;
        let mut ok = true;
        for i in 0..count + 50 {
            let t = t_of(i);
            let run = RunRef { window: i as u32, spec: false, p0: 0, tokens: &vec![1; t], fmt, vals_per_row: 20480, rows: &rows[i % 7..][..t * 20480], pre_per_row: 8, pre: &vec![0.5; t * 8] };
            let t0 = Instant::now();
            while t0.elapsed() < quiet {
                std::hint::spin_loop();
            }
            let t0 = Instant::now();
            if link.send_run(1, &run).is_err() {
                ok = false;
                break;
            }
            match link.recv_timeout(Duration::from_secs(10)) {
                Ok(Incoming { message: Message::RunOk(r), .. }) if r.window == i as u32 => {}
                _ => {
                    ok = false;
                    break;
                }
            }
            if i >= 50 {
                samples.push(t0.elapsed());
                bytes += t * fmt.row_bytes(20480) + t * 32;
            }
        }
        if !ok {
            println!("{name:>26}  failed");
            continue;
        }
        let s = Summary::of(&samples).unwrap();
        println!("{:>26}  {:>12} {} {} {} {}", name, bytes / count, us(s.min), us(s.p50), us(s.p99), us(s.max));
    }
    let st = link.stats();
    println!("\nlink stats: {st:?}");
}

fn mac_speed() {
    let (buf, mac) = (vec![0xa5u8; 1 << 20], Gmac::new(&[3; 16]));
    let t0 = Instant::now();
    let mut x = 0;
    for i in 0..400 {
        let mut s = Sum::default();
        mac.add(&mut s, &buf);
        x ^= mac.tag(s, i)[0];
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("frame tag (AES-128-GMAC) speed: {:.0} MB/s on this CPU (checksum {x:x})", 400.0 * (1 << 20) as f64 / dt / 1e6);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let mut binds = Vec::new();
    let mut paths = Vec::new();
    let mut key_file: Option<PathBuf> = None;
    let mut count = 2000usize;
    let mut quiet = Duration::ZERO;
    let mut model = "ds-link-bench".to_string();
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned();
        match (args[i].as_str(), v) {
            ("--bind", Some(v)) => binds.push(parse_addr(&v)),
            ("--path", Some(v)) => paths.push(parse_addr(&v)),
            ("--key-file", Some(v)) => key_file = Some(PathBuf::from(v)),
            ("--count", Some(v)) => count = v.parse().unwrap_or_else(|_| usage()),
            ("--quiet", Some(v)) => quiet = Duration::from_micros(v.parse().unwrap_or_else(|_| usage())),
            ("--model", Some(v)) => model = v,
            _ => usage(),
        }
        i += 2;
    }
    mac_speed();
    match args[0].as_str() {
        "loopback" => {
            let (_dir, key) = create_tempdir_key();
            let cfg = LinkConfig::new(key, identity(&model));
            let l = Listener::bind(&[loopback0()], cfg.clone()).expect("bind");
            let addr = l.local_addrs()[0];
            println!("loopback on {addr} (port chosen by the OS)");
            let c = std::thread::spawn(move || Link::connect(vec![PathSpec::new("loopback", addr, true)], cfg).expect("connect"));
            let server = Arc::new(l.accept(Duration::from_secs(5)).expect("accept"));
            let client = c.join().unwrap();
            let s2 = server.clone();
            let w = std::thread::spawn(move || serve_loop(s2));
            client_run(&client, count, quiet);
            client.close();
            w.join().unwrap();
        }
        "serve" => {
            let key = load_key(key_file.as_deref().unwrap_or_else(|| usage())).expect("key file");
            if binds.is_empty() {
                usage();
            }
            let cfg = LinkConfig::new(key, identity(&model));
            let l = Listener::bind(&binds, cfg).expect("bind");
            println!("serving on {:?}", l.local_addrs());
            let server = Arc::new(l.accept(Duration::from_secs(600)).expect("no client within 10 minutes"));
            println!("client connected");
            serve_loop(server);
            println!("client closed");
        }
        "client" => {
            let key = load_key(key_file.as_deref().unwrap_or_else(|| usage())).expect("key file");
            if paths.is_empty() {
                usage();
            }
            let specs = paths.iter().enumerate().map(|(i, a)| PathSpec::new(&format!("path{i}"), *a, i == 0)).collect();
            let link = Link::connect(specs, LinkConfig::new(key, identity(&model))).unwrap_or_else(|e| {
                eprintln!("connect failed: {e}");
                std::process::exit(1)
            });
            link.wait_paths(paths.len(), Duration::from_secs(3));
            client_run(&link, count, quiet);
            link.close();
        }
        _ => usage(),
    }
}
