//! Prints where a model would go. Nothing is loaded or allocated.

use ds_plan::model::Table;
use ds_plan::{place, Fingerprint, Hardware, ModelFacts, ModelFiles, Params, Placement, Ranking, Settings, UseCounts, MIB};
use std::path::{Path, PathBuf};
use std::process::exit;

const USAGE: &str = "ds-plan --model DIR [options]
  --config FILE              settings file (flags below override it)
  --drafter FILE, --mmproj FILE, --use-counts FILE
  --context N, --seats N, --cut N, --split N
  --single                   one PC only (no worker)
  --main-vram-mib N          (default 32607)
  --main-free-mib N          free VRAM before loading, if known
  --worker-vram-mib A[,B]    (default 16303,16303)
  --main-ram-mib N           (default 130458)
  --worker-ram-mib N         (default 60367)
  --layers                   per-layer expert sizes and slots
  --print-settings           the whole settings file and exit";

fn mib(b: u64) -> u64 {
    (b + MIB / 2) / MIB
}

fn run() -> Result<bool, String> {
    let mut args = std::env::args().skip(1);
    let mut set: Vec<(&str, &str, String)> = Vec::new();
    let mut config = None;
    let mut hw = Hardware::design();
    let (mut single, mut per_layer, mut print_settings) = (false, false, false);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        let num = |v: String| v.parse::<u64>().ok().filter(|&n| n <= 1 << 40).map(|n| n * MIB).ok_or_else(|| format!("'{v}' is not a size in MiB"));
        match a.as_str() {
            "--model" => set.push(("model", "dir", value()?)),
            "--drafter" => set.push(("model", "drafter", value()?)),
            "--mmproj" => set.push(("model", "mmproj", value()?)),
            "--use-counts" => set.push(("model", "use_counts", value()?)),
            "--context" => set.push(("model", "context", value()?)),
            "--seats" => set.push(("model", "seats", value()?)),
            "--cut" => set.push(("model", "cut", value()?)),
            "--split" => set.push(("model", "worker_split", value()?)),
            "--config" => config = Some(value()?),
            "--single" => single = true,
            "--main-vram-mib" => hw.main.total = num(value()?)?,
            "--main-free-mib" => hw.main.free = Some(num(value()?)?),
            "--main-ram-mib" => hw.main_ram = num(value()?)?,
            "--worker-ram-mib" => hw.worker_ram = num(value()?)?,
            "--worker-vram-mib" => {
                let list = value()?;
                hw.worker = list
                    .split(',')
                    .enumerate()
                    .map(|(i, v)| Ok(ds_plan::Gpu { name: format!("GPU {i}"), total: num(v.to_string())?, free: None }))
                    .collect::<Result<_, String>>()?;
            }
            "--layers" => per_layer = true,
            "--print-settings" => print_settings = true,
            _ => return Err(format!("unknown argument '{a}'\n{USAGE}")),
        }
    }
    let mut s = match &config {
        Some(p) => Settings::parse(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?).map_err(|e| format!("{p}: {e}"))?,
        None => Settings::default(),
    };
    for (section, key, v) in &set {
        s.set(section, key, v)?;
    }
    if print_settings {
        print!("{}", s.to_text());
        return Ok(true);
    }
    if single {
        hw.worker.clear();
    }
    let dir = s.text("model", "dir");
    if dir.is_empty() {
        return Err(format!("no model folder\n{USAGE}"));
    }
    let mut files = ModelFiles::find(Path::new(&dir))?;
    for (key, slot) in [("drafter", &mut files.drafter), ("mmproj", &mut files.vision)] {
        let p = s.text("model", key);
        if !p.is_empty() {
            *slot = Some(PathBuf::from(p));
        }
    }
    let started = std::time::Instant::now();
    let facts = ModelFacts::load(&files)?;
    let read_s = started.elapsed().as_secs_f64();
    let counts = match s.text("model", "use_counts").as_str() {
        "" => UseCounts::zero(&facts),
        p => UseCounts::parse(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, &facts).map_err(|e| format!("{p}: {e}"))?,
    };
    let params = Params::from_settings(&s);
    let started = std::time::Instant::now();
    let plan = place(&facts, &Ranking::new(&facts, &counts), &hw, &params);
    let place_ms = started.elapsed().as_secs_f64() * 1e3;
    print_model(&facts, &params, &plan);
    print_plan(&facts, &plan);
    if per_layer {
        print_layers(&facts, &plan);
    }
    println!("\nfingerprint: {}", Fingerprint::new(facts.identity, &s));
    println!("headers and samples read in {read_s:.2} s, placement in {place_ms:.1} ms");
    Ok(plan.fits())
}

fn print_model(f: &ModelFacts, p: &Params, plan: &Placement) {
    let n = f.layers.len();
    let experts: u64 = f.layers.iter().filter_map(|l| Some(l.expert.as_ref()?.file_bytes() * l.n_experts as u64)).sum();
    let dense = f.dense_bytes(0..n);
    let n_experts = f.layers.first().map_or(0, |l| l.n_experts);
    println!("model: {} ({:?}), {n} layers, {} wide, {n_experts} experts top {}", f.name, f.family, f.hidden, f.top_k);
    println!("  dense layers  {dense:>15} B   head {} B   embedding {} B (BF16 {})", f.head_bytes, f.embed_file_bytes, f.embed_bf16_bytes);
    println!("  experts       {experts:>15} B");
    for Table { name, bytes, rows, row_bytes, layers } in &f.tables {
        println!("  table         {bytes:>15} B   {name}: {rows} rows of {row_bytes} B, layers {layers:?}, stays on the SSD");
    }
    if let Some(d) = &f.drafter {
        println!("  drafter       {:>15} B   dense {} + {} experts {}", d.dense_bytes + d.expert_bytes, d.dense_bytes, d.n_experts, d.expert_bytes);
    }
    if let Some(v) = &f.vision {
        println!("  pictures      {:>15} B   {} tensors, {} layers", v.bytes, v.tensors, v.layers);
    }
    println!("KV (context {}, {} seats):", p.context.min(f.context_max), p.seats);
    for g in &plan.gpus {
        let r = g.layers.clone();
        println!(
            "  {} {}: {} B per position, {} B fixed per seat",
            g.pc,
            g.name,
            f.kv_bytes_per_position(r.clone()),
            f.seat_fixed_bytes(r) + if g.pc == "main" { f.drafter.as_ref().map_or(0, |d| d.seat_bytes) } else { 0 }
        );
    }
}

fn print_plan(f: &ModelFacts, plan: &Placement) {
    for g in &plan.gpus {
        let r = &g.layers;
        let span = if r.is_empty() { "no layers".to_string() } else { format!("layers {}-{}", r.start, r.end - 1) };
        println!("\n{} {} ({} MiB), {span}; sizes in MiB", g.pc, g.name, mib(g.total));
        for i in g.reserved.iter().chain(&g.items) {
            println!("  {:<40} {:>9}", i.what, mib(i.bytes));
        }
        let total: usize = r.clone().map(|l| f.layers[l].n_experts).sum();
        println!("  {:<40} {:>9}", format!("expert slots: {} of {total}", g.n_slots()), mib(g.slot_bytes()));
        println!("  {:<40} {:>9}", "left", mib(g.left()));
    }
    for h in &plan.hosts {
        println!("\n{} RAM ({} MiB); sizes in MiB", h.pc, mib(h.ram));
        println!("  {:<40} {:>9}", "operating system and engine", mib(h.other));
        for i in &h.pinned_items {
            let extra = if i.what == "expert arena" { format!(" ({} experts)", h.arena_experts) } else { String::new() };
            println!("  {:<40} {:>9}", format!("{}{extra}", i.what), mib(i.bytes));
        }
        for i in &h.pageable_items {
            println!("  {:<40} {:>9}", format!("{}, pageable", i.what), mib(i.bytes));
        }
        println!("  {:<40} {:>9}", "left (file cache)", mib(h.free));
        println!(
            "  page-locked {} MiB in {} pieces, pageable {} MiB, experts left on the SSD {}",
            mib(h.pinned),
            h.pinned_pieces.len(),
            mib(h.pageable),
            h.disk_experts
        );
    }
    println!();
    for n in &plan.notes {
        println!("note: {n}");
    }
    if plan.fits() {
        println!("everything fits");
    }
    for p in &plan.problems {
        println!("DOES NOT FIT: {p}");
    }
}

fn print_layers(f: &ModelFacts, plan: &Placement) {
    println!("\nlayer  gpu           dense B     expert B  types (gate up down)     slots  in RAM");
    for g in &plan.gpus {
        for s in &g.slots {
            let Some(x) = &f.layers[s.layer].expert else { continue };
            println!(
                "{:>5}  {:<12} {:>9} {:>12}  {:<22} {:>6} {:>7}",
                s.layer,
                g.name,
                f.layers[s.layer].dense_bytes,
                s.slot_bytes,
                x.types.join(" "),
                s.slots,
                plan.in_ram[s.layer].len()
            );
        }
    }
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => exit(2),
        Err(e) => {
            eprintln!("{e}");
            exit(1);
        }
    }
}
