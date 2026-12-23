//! Print the metadata summary and a per-family size table of a GGUF set.
//!
//! ```text
//! cargo run -p ds-gguf --release --example gguf_ls -- <any shard path> [--all-meta] [--tensors]
//! ```

use ds_gguf::{family_key, GgufSet, MetaValue};
use std::collections::BTreeMap;

fn show(v: &MetaValue) -> String {
    match v {
        MetaValue::Str(s) => {
            let one: String = s.chars().take(100).map(|c| if c.is_control() { ' ' } else { c }).collect();
            if s.chars().count() > 100 {
                format!("'{}...' ({} chars)", one, s.chars().count())
            } else {
                format!("'{}'", one)
            }
        }
        MetaValue::Array(a) => format!("array<{}>[{}] ({} bytes, not loaded)", a.elem.name(), a.len, a.byte_len()),
        MetaValue::U8(x) => x.to_string(),
        MetaValue::I8(x) => x.to_string(),
        MetaValue::U16(x) => x.to_string(),
        MetaValue::I16(x) => x.to_string(),
        MetaValue::U32(x) => x.to_string(),
        MetaValue::I32(x) => x.to_string(),
        MetaValue::U64(x) => x.to_string(),
        MetaValue::I64(x) => x.to_string(),
        MetaValue::F32(x) => x.to_string(),
        MetaValue::F64(x) => x.to_string(),
        MetaValue::Bool(x) => x.to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all_meta = args.iter().any(|a| a == "--all-meta");
    let list = args.iter().any(|a| a == "--tensors");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if paths.is_empty() {
        eprintln!("usage: gguf_ls <shard.gguf> [more shards...] [--all-meta] [--tensors]");
        std::process::exit(2);
    }
    let set = if paths.len() == 1 { GgufSet::open(paths[0]) } else { GgufSet::open_paths(&paths) };
    let set = match set {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    };

    println!("shards: {}", set.shards().len());
    for s in set.shards() {
        println!(
            "  [{}] {}  {} bytes  tensors {}  data_start {}  alignment {}",
            s.split_no,
            s.path.display(),
            s.file_len,
            s.n_tensors,
            s.data_start,
            s.alignment
        );
    }
    let md = set.metadata();
    println!("\nmetadata: {} keys", md.len());
    let important = [
        "general.architecture",
        "general.name",
        "general.file_type",
        "general.alignment",
        "split.count",
        "split.tensors.count",
    ];
    for (k, v) in md.iter() {
        let arch_key = md
            .get_str("general.architecture")
            .map(|a| k.starts_with(&format!("{}.", a)))
            .unwrap_or(false);
        if all_meta || important.contains(&k) || arch_key {
            println!("  {} = {}", k, show(v));
        }
    }
    if !all_meta {
        println!("  (other keys hidden; --all-meta shows all)");
    }

    // family table
    #[derive(Default)]
    struct Fam {
        count: u64,
        bytes: u64,
        first_dims: String,
    }
    let mut fams: BTreeMap<(String, String), Fam> = BTreeMap::new();
    let mut total = 0u64;
    for t in set.tensors() {
        let f = fams.entry((family_key(&t.name), t.ty.name())).or_default();
        if f.count == 0 {
            f.first_dims = t.dims_string();
        }
        f.count += 1;
        f.bytes += t.len;
        total += t.len;
    }
    let mut rows: Vec<_> = fams.into_iter().collect();
    rows.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
    println!("\ntensors: {}   data: {:.3} GB", set.tensors().len(), total as f64 / 1e9);
    println!("{:<44} {:<8} {:<22} {:>6} {:>10}", "family", "type", "dims_of_first", "count", "GB");
    for ((fam, ty), f) in rows {
        println!("{:<44} {:<8} {:<22} {:>6} {:>10.3}", fam, ty, f.first_dims, f.count, f.bytes as f64 / 1e9);
    }
    if list {
        println!("\nshard  offset  bytes  type  dims  name");
        for t in set.tensors() {
            println!("{} {} {} {} {} {}", t.shard, t.offset, t.len, t.ty, t.dims_string(), t.name);
        }
    }
}
