use ds_cuda::CopyDir;

mod k1cli;
mod k2cli;
mod xacli;
mod xbcli;
mod xccli;
mod xscli;
mod chaincli;
mod d4cli;
mod draftcli;
mod refcli;
mod layercli;
mod gencli;
mod tapscli;
mod workercli;
mod servecli;
mod upcli;

#[global_allocator]
static ALLOC: ds_alloc::Keep = ds_alloc::Keep;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = if args.is_empty() { &args[..] } else { &args[1..] };
    match args.first().map(|s| s.as_str()) {
        Some("bench-copy") => bench_copy(rest),
        Some("bench-pin") => bench_pin(rest),
        Some("bench-membw") => k1cli::bench_membw(rest),
        Some("bench-gemv") => k1cli::bench_gemv(rest),
        Some("bench-token") => k1cli::bench_token(rest),
        Some("bench-miss") => k1cli::bench_miss(rest),
        Some("bench-pin-chunks") => k2cli::bench_pin_chunks(rest),
        Some("bench-dequant") => k2cli::bench_dequant(rest),
        Some("bench-prefill") => k2cli::bench_prefill(rest),
        Some("bench-xa") => xacli::run(rest),
        Some("bench-xb") => xbcli::run(rest),
        Some("bench-xc") => xccli::run(rest),
        Some("bench-xs") => xscli::run(rest),
        Some("bench-chain") => chaincli::run(rest),
        Some("bench-dram") => d4cli::run(rest),
        Some("ref-generate") => refcli::run(rest),
        Some("ids") => refcli::ids(rest),
        Some("chat-ids") => refcli::chat_ids(rest),
        Some("ref-draft") => draftcli::run(rest),
        Some("layer-dump") => layercli::dump(rest),
        Some("layer-check") => layercli::check(rest),
        Some("gpu-generate") => gencli::run(rest),
        Some("worker") => workercli::run(rest),
        Some("serve") => servecli::run(rest),
        Some("forget") => servecli::forget(rest),
        Some("make-key") => workercli::make_key(rest),
        Some("up") => upcli::run(rest),
        Some("down") => upcli::down(rest),
        _ => info(),
    }
}

fn info() {
    match ds_cuda::device_info(0) {
        Ok(d) => println!("gpu 0: {} | {} MiB total, {} MiB free | sm_{}{}", d.name, d.total_mib, d.free_mib, d.cc_major, d.cc_minor),
        Err(e) => println!("gpu 0: error {e}"),
    }
    println!("commands:");
    println!("  bench-copy [total_gib] | bench-pin <gib> [gib ...]");
    println!("  bench-membw [--gib 4]");
    println!("  bench-gemv  [--fmt IQ1_M,IQ2_XXS,IQ2_XS,Q4_K,Q5_K] [--t 1,2,4,8,16] [--pool-gb 1.5] [--launches 100] [--floor <GB/s>]");
    println!("  bench-token [--gguf <dir>] [--layers 40] [--per-layer 12] [--t 1,2,4] [--fmt <one format for all>]");
    println!("              [--iters 200] [--bursts 100] [--periods 8,12] [--floor <GB/s>] [--distinct]");
    println!("  bench-miss  [--gguf <dir>] [--layer 0] [--fmt IQ1_M[/IQ1_M]] [--t 1] [--m 1,2,4,8,16] [--iters 50] [--pool 48]");
    println!("  bench-pin-chunks <chunk_gib> <count> [flags]   (count page-locked allocations held in one process)");
    println!("  bench-dequant [--mib 64] [--iters 50]           (GPU dequantisation speed, all formats)");
    println!("  bench-prefill [--gguf <dir>] [--layer 10] [--n 32] [--m 64,128,256,512,2048] [--iters 5] [--acc16]   (needs --features cublas)");
    println!("  bench-xa | bench-xb | bench-xc | bench-xs | bench-chain | bench-dram   (run one with --help)");
    println!("  ref-generate --gguf <dir> --prompt <text> [--max-tokens 24] [--temp 0] [--threads 12] [--dump-dir DIR]   (CPU reference model, --help)");
    println!("  ref-draft --gguf <dir> --prompt <text> [--max-tokens 80] [--dump DIR] [--mutants noise,taps,ring]   (DSpark drafter on the CPU)");
    println!("  layer-dump --gguf <dir> --out <dir> [--layers 0,1,3] | layer-check --gguf <dir> --dump <dir> --layer L [--t 1|2]   (--help)");
    println!("  gpu-generate --prompt <text> [--max-tokens 128] [--temp 0] [--expert-gb 16] [--layers-split 20] [--steps]   (whole model on the GPU, --help)");
    println!("  worker --listen 127.0.0.1:PORT --layers 20-39 --key-file F | make-key <file>   (second half in another process, --help)");
    println!("  serve --listen 127.0.0.1:PORT ..   (the model behind an HTTP API, --help) | up <folder> | down <folder>   (the service on both PCs)");
    println!("  (all print plain tables; 3 runs per number, median; the card is chosen with CUDA_VISIBLE_DEVICES)");
}

/// Host <-> GPU copy rates for block sizes around one expert (8.6 MB) up to 1 GiB.
fn bench_copy(args: &[String]) {
    let gib: u64 = args.first().and_then(|s| s.parse().ok()).unwrap_or(4);
    let total = gib << 30;
    let iters = 3;
    println!("host<->device copy, {gib} GiB per pass, best of {iters} passes, GB/s (1e9 bytes)");
    println!("{:>10} {:>8} {:>8} {:>10} {:>10}", "block", "memory", "streams", "to GPU", "from GPU");
    for &block in &[1u64 << 20, 9 << 20, 64 << 20, 1 << 30] {
        for &pinned in &[true, false] {
            for &streams in &[1, 4] {
                if !pinned && streams > 1 {
                    continue;
                }
                let up = ds_cuda::bench_copy(0, total, block, pinned, streams, iters, CopyDir::HostToDevice);
                let down = ds_cuda::bench_copy(0, total, block, pinned, streams, iters, CopyDir::DeviceToHost);
                match (up, down) {
                    (Ok(u), Ok(d)) => println!("{:>8}MB {:>8} {:>8} {:>10.2} {:>10.2}", block >> 20, if pinned { "pinned" } else { "pageable" }, streams, u, d),
                    (u, d) => println!("{:>8}MB failed: {:?} {:?}", block >> 20, u.err(), d.err()),
                }
            }
        }
    }
}

/// How much RAM can be page-locked, and how long it takes.
fn bench_pin(args: &[String]) {
    println!("{:>8} {:>10} {:>10} {:>10}", "GiB", "alloc s", "touch s", "free s");
    for a in args {
        let gib: u64 = a.parse().expect("GiB");
        match ds_cuda::bench_pin(0, gib << 30) {
            Ok((al, to, fr)) => println!("{gib:>8} {al:>10.2} {to:>10.2} {fr:>10.2}"),
            Err(e) => {
                println!("{gib:>8} failed: {e}");
                break;
            }
        }
    }
}
