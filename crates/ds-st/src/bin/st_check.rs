//! Checks the Qwen4-35B NVFP4 folder against the Q8_0 GGUF of the same model.
//!
//! `st_check <nvfp4 dir> <q8 first shard> [--experts-per-layer 6] [--ple-rows 256] [--threads 4] [--map-only]`

use ds_gguf::{GgufSet, TensorInfo};
use ds_quant::{decode_blocks, nvfp4, QuantFormat};
use ds_st::{qwen4, Dtype, StSet};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Sums for the relative error `|a - b| / |b|` and the Pearson correlation.
#[derive(Clone, Copy, Default)]
struct Acc {
    n: f64,
    a: f64,
    b: f64,
    aa: f64,
    bb: f64,
    ab: f64,
    dd: f64,
}

impl Acc {
    fn push(&mut self, a: &[f32], b: &[f32]) {
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (a as f64, b as f64);
            self.n += 1.0;
            self.a += a;
            self.b += b;
            self.aa += a * a;
            self.bb += b * b;
            self.ab += a * b;
            self.dd += (a - b) * (a - b);
        }
    }

    fn add(&mut self, o: &Acc) {
        for (x, y) in [(&mut self.n, o.n), (&mut self.a, o.a), (&mut self.b, o.b), (&mut self.aa, o.aa), (&mut self.bb, o.bb), (&mut self.ab, o.ab), (&mut self.dd, o.dd)] {
            *x += y;
        }
    }

    fn rel(&self) -> f64 {
        (self.dd / self.bb).sqrt()
    }

    fn corr(&self) -> f64 {
        let n = self.n;
        (self.ab - self.a * self.b / n) / ((self.aa - self.a * self.a / n) * (self.bb - self.b * self.b / n)).sqrt()
    }
}

/// What a control does wrong on purpose.
#[derive(Clone, Copy, PartialEq)]
enum Wrong {
    Nothing,
    NibblesSwapped,
    NoGlobalScale,
    NoHeadOrder,
}

/// Rows `first .. first + rows` of one matrix of GGUF tensor `name`.
struct Item {
    family: String,
    /// The matrix this is a piece of: items with one id are pooled before "worst" is taken.
    matrix: String,
    name: String,
    expert: u64,
    first: u64,
    rows: u64,
    wrong: Wrong,
}

fn family(name: &str) -> String {
    match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some(("40", rest)) => format!("blk.40.{rest}"),
        Some((_, rest)) => format!("blk.N.{rest}"),
        None => name.to_string(),
    }
}

fn gguf_rows(g: &GgufSet, t: &TensorInfo, expert: u64, first: u64, out: &mut [f32]) -> Res<()> {
    let f = QuantFormat::from_ggml_type(t.ty.id())?;
    let row_bytes = t.row_bytes().ok_or("unknown type")?;
    let per_expert = t.dims.get(1).copied().unwrap_or(1);
    let mut bytes = vec![0u8; f.row_bytes(out.len())?];
    g.read_range_into(t, (expert * per_expert + first) * row_bytes, &mut bytes)?;
    Ok(decode_blocks(f, &bytes, out)?)
}

fn run(st: &StSet, g: &GgufSet, it: &Item) -> Res<Acc> {
    let t = g.require_tensor(&it.name)?;
    let n = (it.rows * t.dims[0]) as usize;
    let mut src = qwen4::source(&it.name, it.expert).ok_or("no recipe")?;
    let (mut a, mut b) = (vec![0.0f32; n], vec![0.0f32; n]);
    match it.wrong {
        Wrong::Nothing => qwen4::load(st, &src, it.first, &mut a)?,
        Wrong::NoHeadOrder => {
            src.col_order = None;
            src.parts.iter_mut().for_each(|p| p.row_order = None);
            qwen4::load(st, &src, it.first, &mut a)?
        }
        // Whole experts only.
        w => {
            let name = &src.parts[0].name;
            let tensor = st.require(name)?;
            let s = qwen4::scale_names(st, name)?;
            let mut weight = st.read(tensor)?;
            let scale = st.read(st.require(&s[0])?)?;
            let mut global = f32::from_le_bytes(st.read(st.require(&s[1])?)?[..].try_into()?);
            if w == Wrong::NibblesSwapped {
                weight.iter_mut().for_each(|x| *x = x.rotate_left(4));
            } else {
                global = 1.0;
            }
            nvfp4::decode(&weight, &scale, global, &mut a)?;
        }
    }
    gguf_rows(g, t, it.expert, it.first, &mut b)?;
    let mut acc = Acc::default();
    acc.push(&a, &b);
    Ok(acc)
}

/// Every tensor of the folder by dtype, against the index total.
fn census(dir: &str, st: &StSet) -> Res<()> {
    let mut by: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for t in st.tensors() {
        let e = by.entry(t.dtype.name()).or_default();
        e.0 += 1;
        e.1 += t.len;
    }
    let total: u64 = st.tensors().iter().map(|t| t.len).sum();
    println!("files {}, tensors {}, data bytes {total}", st.files().len(), st.tensors().len());
    for (d, (n, b)) in by {
        println!("  {d:8} {n:7} tensors {b:12} bytes");
    }
    let index = std::fs::read_to_string(format!("{dir}/model.safetensors.index.json"))?;
    let want = ds_core::Json::parse(&index)?.get("metadata").and_then(|m| m.get("total_size")).and_then(|v| v.as_i64());
    println!("index total_size {want:?}: {}", if want == Some(total as i64) { "equal" } else { "DIFFERENT" });
    Ok(())
}

/// Every GGUF tensor has parts of the right size; every checkpoint tensor is used or explained.
/// Returns the number of problems.
fn check_map(st: &StSet, g: &GgufSet) -> Res<usize> {
    let mut used: HashSet<String> = HashSet::new();
    let mut problems = 0;
    // GGUF family -> (tensors, first recipe)
    let mut table: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for t in g.tensors() {
        let experts = t.n_experts().unwrap_or(1);
        let rows = t.dims.get(1).copied().unwrap_or(1);
        let mut fail = None;
        for e in 0..experts {
            let Some(src) = qwen4::source(&t.name, e) else {
                fail = Some("no recipe".to_string());
                break;
            };
            match qwen4::shape(st, &src) {
                Ok(s) if s == (rows, t.dims[0]) => {}
                Ok(s) => fail = Some(format!("parts make {s:?}, GGUF is ({rows}, {})", t.dims[0])),
                Err(err) => fail = Some(err.to_string()),
            }
            if fail.is_some() {
                break;
            }
            for p in &src.parts {
                used.insert(p.name.clone());
                used.extend(qwen4::scale_names(st, &p.name)?);
            }
        }
        if let Some(f) = fail {
            println!("MISSING source for {}: {f}", t.name);
            problems += 1;
            continue;
        }
        let e = table.entry(family(&t.name)).or_insert_with(|| {
            let src = qwen4::source(&t.name, 0).unwrap();
            let names: Vec<String> = src
                .parts
                .iter()
                .take(3)
                .map(|p| {
                    let shape = st.get(&p.name).map_or(Vec::new(), |t| t.shape.clone());
                    let dtype = st.get(&p.name).map_or("?", |t| t.dtype.name());
                    let slice = p.rows.map_or(String::new(), |n| format!("[rows {}+{n}]", p.first_row));
                    let order = p.row_order.map_or(String::new(), |o| format!("{{v-heads rows from {} x{}}}", o.start, o.unit));
                    format!("{} {dtype}{shape:?}{slice}{order}", p.name)
                })
                .collect();
            let join = match (src.parts.len(), src.join) {
                (1, _) => String::new(),
                (n, j) => format!(" ({n} parts as {j:?}) "),
            };
            let op = if src.op == qwen4::Op::Same { String::new() } else { format!(" {:?}", src.op) };
            let col = src.col_order.map_or(String::new(), |o| format!(" {{v-heads cols x{}}}", o.unit));
            (0, format!("{join}{}{op}{col}", names.join(" + ")))
        });
        e.0 += 1;
    }
    println!("\nGGUF tensors {}: family, count, GGUF dims of the first, source (that of the first block that has it)", g.tensors().len());
    for (f, (n, src)) in &table {
        let first = g.tensors().iter().find(|t| family(&t.name) == *f).unwrap();
        println!("  {f} | {n} | {} {} | {src}", first.ty.name(), first.dims_string());
    }
    let mut unused: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unexplained = 0;
    for t in st.tensors() {
        if used.contains(&t.name) {
            continue;
        }
        match qwen4::not_in_gguf(&t.name) {
            Some(why) => *unused.entry(why).or_default() += 1,
            None => {
                println!("UNEXPLAINED checkpoint tensor {}", t.name);
                unexplained += 1;
            }
        }
    }
    println!("\ncheckpoint tensors {}: used by the recipes {}", st.tensors().len(), used.len());
    for (why, n) in unused {
        println!("  not used: {n} - {why}");
    }
    println!("  unexplained: {unexplained}");
    // The PLE hash constants are tensors on one side and metadata on the other.
    for (a, b) in [("layer_multipliers", "layer_multipliers"), ("ngram_heads_offsets", "head_offsets"), ("ngram_heads_vocab_sizes", "head_vocab_sizes")] {
        let t = st.require(&format!("model.language_model.layers.1.ple.ple_embedding.{a}"))?;
        let mine: Vec<u64> = st.read(t)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let theirs = g.read_array(&format!("qwen4exp.ple.{b}"))?.into_u64()?;
        let same = t.dtype == Dtype::I64 && mine == theirs;
        println!("  ple.{b}: {} values, {}", mine.len(), if same { "equal to the GGUF metadata" } else { "DIFFERENT" });
        unexplained += usize::from(!same);
    }
    Ok(problems + unexplained)
}

fn items(g: &GgufSet, per_layer: u64, ple_rows: u64) -> Vec<Item> {
    let mut out = Vec::new();
    let mut push = |family: String, matrix: String, name: &str, expert, first, rows, wrong| {
        out.push(Item { family, matrix, name: name.to_string(), expert, first, rows, wrong })
    };
    for t in g.tensors() {
        let rows = t.dims.get(1).copied().unwrap_or(1);
        if t.n_experts().is_some() {
            let block: u64 = t.name.split('.').nth(1).unwrap().parse().unwrap();
            // Different experts in every block; 43 is odd, so the picks of a block are distinct.
            for i in 0..per_layer {
                let e = (block * 37 + i * 43) % qwen4::EXPERTS;
                push(family(&t.name), format!("{} e{e}", t.name), &t.name, e, 0, rows, Wrong::Nothing);
            }
        } else if t.name == "per_layer_token_embd.weight" {
            // The start and the end of every shard: a wrong order or boundary shows.
            let shard = rows / qwen4::PLE_SHARDS as u64;
            for s in 0..qwen4::PLE_SHARDS as u64 {
                for first in [s * shard, (s + 1) * shard - ple_rows] {
                    push(family(&t.name), format!("shard {s}"), &t.name, 0, first, ple_rows, Wrong::Nothing);
                }
            }
        } else {
            let step = ((1u64 << 22) / t.dims[0]).max(1);
            for first in (0..rows).step_by(step as usize) {
                push(family(&t.name), t.name.clone(), &t.name, 0, first, step.min(rows - first), Wrong::Nothing);
            }
        }
    }
    // Controls: the comparison must notice each of these mistakes.
    for e in 0..16 {
        for p in ["gate", "down"] {
            let name = format!("blk.0.ffn_{p}_exps.weight");
            let rows = g.tensor(&name).map_or(0, |t| t.dims[1]);
            for (label, wrong) in [("nibbles swapped", Wrong::NibblesSwapped), ("weight_scale_2 left out", Wrong::NoGlobalScale)] {
                push(format!("control: ffn_{p}_exps, {label}"), format!("{name} e{e}"), &name, e, 0, rows, wrong);
            }
        }
    }
    for t in g.tensors() {
        if ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.ssm_beta_alpha.weight"].contains(&t.name.as_str()) {
            let label = format!("control: {}, value heads not reordered", family(&t.name));
            push(label, t.name.clone(), &t.name, 0, 0, t.dims[1], Wrong::NoHeadOrder);
        }
    }
    out
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str, default: u64| -> Res<u64> {
        match args.iter().position(|a| a == name) {
            Some(i) => Ok(args.get(i + 1).ok_or("a value is missing")?.parse()?),
            None => Ok(default),
        }
    };
    if args.len() < 2 {
        return Err("usage: st_check <nvfp4 dir> <q8 first shard> [--experts-per-layer N] [--ple-rows N] [--threads N] [--map-only]".into());
    }
    let (per_layer, ple_rows, threads) = (opt("--experts-per-layer", 6)?, opt("--ple-rows", 256)?, opt("--threads", 4)?.clamp(1, 8));
    let start = Instant::now();
    let st = StSet::open_dir(&args[0])?;
    println!("opened and checked the folder in {:.2} s", start.elapsed().as_secs_f64());
    census(&args[0], &st)?;
    let g = GgufSet::open(&args[1])?;
    let problems = check_map(&st, &g)?;
    println!("map problems: {problems}");
    if args.iter().any(|a| a == "--map-only") {
        return if problems == 0 { Ok(()) } else { Err("the map is not complete".into()) };
    }

    let items = items(&g, per_layer, ple_rows);
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Acc)>> = Mutex::new(Vec::new());
    let start = Instant::now();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| -> Res<()> {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(it) = items.get(i) else { return Ok(()) };
                        let acc = run(&st, &g, it).map_err(|e| format!("{} e{} row {}: {e}", it.name, it.expert, it.first))?;
                        done.lock().unwrap().push((i, acc));
                    }
                })
            })
            .collect();
        workers.into_iter().try_for_each(|w| w.join().expect("a worker panicked"))
    })?;

    // family -> matrix -> sums
    let mut sums: BTreeMap<&str, BTreeMap<&str, Acc>> = BTreeMap::new();
    for (i, acc) in done.lock().unwrap().iter() {
        sums.entry(&items[*i].family).or_default().entry(&items[*i].matrix).or_default().add(acc);
    }
    println!("\ncompared in {:.0} s with {threads} threads; rel = |nvfp4 - q8| / |q8|", start.elapsed().as_secs_f64());
    println!("family | matrices | values | pooled rel | worst rel | pooled corr | worst corr");
    let (mut experts, mut values) = (HashSet::new(), 0.0);
    for (family, matrices) in &sums {
        let mut all = Acc::default();
        let (mut rel, mut corr) = (0.0f64, 1.0f64);
        for (name, a) in matrices {
            all.add(a);
            rel = rel.max(a.rel());
            corr = corr.min(a.corr());
            if family.contains("_exps") && !family.starts_with("control") {
                // block and expert, whatever the projection
                let block = name.split('.').nth(1).unwrap_or("");
                experts.insert((block.to_string(), name.rsplit(' ').next().unwrap_or("").to_string()));
            }
        }
        if !family.starts_with("control") {
            values += all.n;
        }
        println!("{family} | {} | {} | {:.5} | {:.5} | {:.6} | {:.6}", matrices.len(), all.n as u64, all.rel(), rel, all.corr(), corr);
    }
    println!("distinct experts compared (block, index): {}; values compared: {}", experts.len(), values as u64);
    if problems == 0 {
        Ok(())
    } else {
        Err("the map is not complete".into())
    }
}
