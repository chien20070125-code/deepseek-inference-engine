//! Model facts from the GGUF headers. The only data bytes read are the small samples of [`ModelFacts::identity`].

use ds_gguf::{GgufSet, TensorInfo};
use ds_state::sha256::Sha256;
use std::path::{Path, PathBuf};

/// Packed window-ring / KV row of 512 FP8 values with its 16 scales (ds-cuda `pack`).
pub const FP8_ROW: u64 = 528;
/// Compressed row: 512 FP4 values with 32 scales.
pub const FP4_ROW: u64 = 288;
/// Index key: 128 FP4 values with 4 scales, padded to 16 bytes.
pub const FP4P_ROW: u64 = 80;
/// Qwen index key kept as 128 FP8 values with 4 scales, padded. The design has not fixed this format.
pub const QW_KEY_ROW: u64 = 144;
/// Cells of the Qwen MTP drafter's own window (the Strata engine's default, not checked here).
pub const QW_MTP_WINDOW: u64 = 32768;
/// One expert in RAM or VRAM: each matrix 256-byte aligned, the blob 4 KiB aligned.
const MATRIX_ALIGN: u64 = 256;
const BLOB_ALIGN: u64 = 4096;

#[derive(Clone, Debug, PartialEq)]
pub enum Family {
    DeepSeek41,
    Qwen4,
}

/// One routed expert of one layer.
#[derive(Clone, Debug)]
pub struct Expert {
    /// File bytes of the gate, up and down matrices.
    pub bytes: [u64; 3],
    /// Their ggml type names.
    pub types: [String; 3],
}

impl Expert {
    pub fn blob_bytes(&self) -> u64 {
        self.bytes.iter().map(|b| b.next_multiple_of(MATRIX_ALIGN)).sum::<u64>().next_multiple_of(BLOB_ALIGN)
    }
    pub fn file_bytes(&self) -> u64 {
        self.bytes.iter().sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Layer {
    /// Every tensor of the block except the routed experts.
    pub dense_bytes: u64,
    /// The `attn_*` tensors: what a main PC needs to make this layer's KV rows.
    pub attn_bytes: u64,
    /// The `indexer.*` tensors.
    pub indexer_bytes: u64,
    /// Number of routed experts (0: none).
    pub n_experts: usize,
    pub expert: Option<Expert>,
    /// State of fixed size per seat: window ring, recurrent state, compressor partials.
    pub seat_bytes: u64,
    /// The layer whose growing KV rows this layer reads.
    pub source: Option<usize>,
}

/// Growing KV of one source layer: one row of `row_bytes` for every `ratio` positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvSource {
    pub layer: usize,
    pub row_bytes: u64,
    pub ratio: u64,
}

#[derive(Clone, Debug)]
pub struct Drafter {
    pub layers: usize,
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub n_experts: usize,
    pub seat_bytes: u64,
}

/// A table that stays on the SSD and is read row by row (Engram / PLE).
#[derive(Clone, Debug)]
pub struct Table {
    pub name: String,
    pub bytes: u64,
    pub rows: u64,
    pub row_bytes: u64,
    /// Layers that read it.
    pub layers: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Vision {
    pub bytes: u64,
    pub tensors: usize,
    pub layers: u64,
}

#[derive(Clone, Debug)]
pub struct ModelFacts {
    pub family: Family,
    pub name: String,
    pub hidden: u64,
    pub top_k: u64,
    pub context_max: u64,
    /// Trunk layers (a drafter block stored among them is in `drafter`).
    pub layers: Vec<Layer>,
    pub kv: Vec<KvSource>,
    /// Output matrix and the other tensors after the last block.
    pub head_bytes: u64,
    /// Token embedding as stored, and expanded to BF16 (how the main PC holds it).
    pub embed_file_bytes: u64,
    pub embed_bf16_bytes: u64,
    pub tables: Vec<Table>,
    pub drafter: Option<Drafter>,
    pub vision: Option<Vision>,
    /// SHA-256 over metadata, tensor tables and three 64-byte samples of every tensor, of all files.
    pub identity: [u8; 32],
}

/// The files of one model.
#[derive(Clone, Debug, Default)]
pub struct ModelFiles {
    pub trunk: Vec<PathBuf>,
    pub drafter: Option<PathBuf>,
    pub vision: Option<PathBuf>,
}

fn err<E: std::fmt::Display>(p: &Path) -> impl Fn(E) -> String + '_ {
    move |e| format!("{}: {e}", p.display())
}

/// `x-00003-of-00007.gguf` -> (3, 7)
fn split_number(name: &str) -> Option<(u32, u32)> {
    let s = name.strip_suffix(".gguf")?;
    let (head, total) = s.rsplit_once("-of-")?;
    let (_, no) = head.rsplit_once('-')?;
    Some((no.parse().ok()?, total.parse().ok()?))
}

impl ModelFiles {
    /// The files of the model in `dir` (not its subfolders): numbered shards are the trunk (their stems may differ),
    /// a `dflash` file is the drafter, a `clip` file the picture encoder.
    pub fn find(dir: &Path) -> Result<ModelFiles, String> {
        let mut shards: Vec<(u32, u32, PathBuf)> = Vec::new();
        let mut single = Vec::new();
        let mut out = ModelFiles::default();
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir).map_err(err(dir))?.filter_map(|e| Some(e.ok()?.path())).collect();
        names.sort();
        for p in names {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.ends_with(".gguf") {
                continue;
            }
            if let Some((no, total)) = split_number(name) {
                shards.push((no, total, p));
                continue;
            }
            let set = GgufSet::open_paths(std::slice::from_ref(&p)).map_err(err(&p))?;
            let slot = match set.metadata().get_str("general.architecture").unwrap_or("") {
                "dflash" => &mut out.drafter,
                "clip" => &mut out.vision,
                _ => {
                    single.push(p);
                    continue;
                }
            };
            if let Some(other) = slot.replace(p.clone()) {
                return Err(format!("two files for one role: {} and {}", other.display(), p.display()));
            }
        }
        shards.sort();
        if let Some(&(_, total, _)) = shards.first() {
            let numbers: Vec<(u32, u32)> = shards.iter().map(|s| (s.0, s.1)).collect();
            if !single.is_empty() || !numbers.iter().copied().eq((1..=total).map(|i| (i, total))) {
                return Err(format!("{}: not exactly one set of shards 1..{total}", dir.display()));
            }
            out.trunk = shards.into_iter().map(|s| s.2).collect();
        } else if single.len() == 1 {
            out.trunk = single;
        } else {
            return Err(format!("{}: {} model files without shard numbers, need one", dir.display(), single.len()));
        }
        Ok(out)
    }
}

/// Adds one file set to the identity hash.
fn hash_set(h: &mut Sha256, role: &str, set: &GgufSet) -> Result<(), String> {
    let mut put = |b: &[u8]| {
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    };
    put(role.as_bytes());
    for (k, v) in set.metadata().iter() {
        // the split keys differ between a whole file and its shards, not the model
        if k.starts_with("split.") {
            continue;
        }
        put(k.as_bytes());
        match v {
            ds_gguf::MetaValue::Array(_) => put(format!("{:?}", set.read_array(k).map_err(|e| e.to_string())?).as_bytes()),
            v => put(format!("{v:?}").as_bytes()),
        }
    }
    let mut ts: Vec<&TensorInfo> = set.tensors().iter().collect();
    ts.sort_by(|a, b| a.name.cmp(&b.name));
    for t in ts {
        put(t.name.as_bytes());
        put(format!("{} {:?} {}", t.ty.id(), t.dims, t.len).as_bytes());
        // Edited weights keep every name and shape, so look at the data too.
        let n = t.len.min(64);
        let mut buf = vec![0u8; n as usize];
        for at in [0, (t.len - n) / 2, t.len - n] {
            set.read_range_into(t, at, &mut buf).map_err(|e| e.to_string())?;
            put(&buf);
        }
    }
    Ok(())
}

struct Meta<'a> {
    set: &'a GgufSet,
    arch: &'a str,
}

impl Meta<'_> {
    fn uint(&self, key: &str) -> Result<u64, String> {
        self.set.metadata().get_uint(&format!("{}.{key}", self.arch)).map_err(|e| e.to_string())
    }
    fn uints(&self, key: &str) -> Result<Vec<u64>, String> {
        let key = format!("{}.{key}", self.arch);
        let a = self.set.read_array(&key).map_err(|e| e.to_string())?;
        use ds_gguf::MetaArray as A;
        match a {
            A::U8(v) => Ok(v.into_iter().map(u64::from).collect()),
            A::U16(v) => Ok(v.into_iter().map(u64::from).collect()),
            A::U32(v) => Ok(v.into_iter().map(u64::from).collect()),
            A::U64(v) => Ok(v),
            A::I32(v) => v.into_iter().map(|x| u64::try_from(x).map_err(|_| format!("{key}: negative value"))).collect(),
            A::I64(v) => v.into_iter().map(|x| u64::try_from(x).map_err(|_| format!("{key}: negative value"))).collect(),
            a => Err(format!("{key}: array of {} where integers are needed", a.elem_name())),
        }
    }
}

/// Sizes of the blocks, the tensors outside them, and the tables.
struct Tensors {
    layers: Vec<Layer>,
    head: u64,
    embed: Option<(u64, u64)>,
    tables: Vec<Table>,
}

fn walk(set: &GgufSet, n_blocks: usize) -> Result<Tensors, String> {
    let mut out = Tensors { layers: vec![Layer::default(); n_blocks], head: 0, embed: None, tables: Vec::new() };
    let mut experts: Vec<[Option<(u64, u64, String)>; 3]> = vec![[None, None, None]; n_blocks];
    for t in set.tensors() {
        let block = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
        let Some((no, rest)) = block else {
            match t.name.as_str() {
                "token_embd.weight" => out.embed = Some((t.len, t.n_elements)),
                "per_layer_token_embd.weight" => out.tables.push(Table {
                    name: t.name.clone(),
                    bytes: t.len,
                    rows: t.n_rows(),
                    row_bytes: t.row_bytes().ok_or_else(|| format!("{}: unknown type", t.name))?,
                    layers: Vec::new(),
                }),
                _ => out.head += t.len,
            }
            continue;
        };
        let l: usize = no.parse().map_err(|_| format!("{}: bad block number", t.name))?;
        if l >= n_blocks {
            return Err(format!("{}: block {l} of a model of {n_blocks}", t.name));
        }
        if let Some(stem) = rest.strip_suffix("_exps.weight") {
            let i = ["ffn_gate", "ffn_up", "ffn_down"].iter().position(|&s| s == stem);
            let i = i.ok_or_else(|| format!("{}: unknown expert matrix", t.name))?;
            let n = t.n_experts().ok_or_else(|| format!("{}: not an expert stack", t.name))?;
            experts[l][i] = Some((t.expert_len().map_err(|e| e.to_string())?, n, t.ty.name()));
            continue;
        }
        let layer = &mut out.layers[l];
        layer.dense_bytes += t.len;
        if rest.starts_with("attn_") {
            layer.attn_bytes += t.len;
        } else if rest.starts_with("indexer.") {
            layer.indexer_bytes += t.len;
        }
    }
    for (l, e) in experts.into_iter().enumerate() {
        match e {
            [None, None, None] => {}
            [Some(g), Some(u), Some(d)] if g.1 == u.1 && g.1 == d.1 && g.1 > 0 && g.1 <= u16::MAX as u64 => {
                out.layers[l].n_experts = g.1 as usize;
                out.layers[l].expert = Some(Expert { bytes: [g.0, u.0, d.0], types: [g.2, u.2, d.2] });
            }
            _ => return Err(format!("block {l}: the gate, up and down expert stacks do not match")),
        }
    }
    Ok(out)
}

impl ModelFacts {
    /// `ModelFiles::find` + `ModelFacts::load`.
    pub fn from_dir(dir: &Path) -> Result<ModelFacts, String> {
        ModelFacts::load(&ModelFiles::find(dir)?)
    }

    pub fn load(files: &ModelFiles) -> Result<ModelFacts, String> {
        let first = files.trunk.first().ok_or("no model file")?;
        let set = GgufSet::open_paths(&files.trunk).map_err(err(first))?;
        let arch = set.metadata().get_str("general.architecture").map_err(err(first))?.to_string();
        let family = match arch.as_str() {
            "deepseek41" => Family::DeepSeek41,
            "qwen4exp" => Family::Qwen4,
            a => return Err(format!("unknown architecture '{a}'")),
        };
        let m = Meta { set: &set, arch: &arch };
        let n_blocks = m.uint("block_count")? as usize;
        if n_blocks == 0 || n_blocks > 1024 {
            return Err(format!("block_count {n_blocks}"));
        }
        let mut t = walk(&set, n_blocks)?;
        let (embed_file_bytes, embed_values) = t.embed.ok_or("no token_embd.weight")?;
        let table_layers: Vec<usize> = m.uints("ple.layers")?.into_iter().map(|v| v as usize).collect();
        for table in &mut t.tables {
            table.layers = table_layers.clone();
        }

        let mut kv = Vec::new();
        let mut drafter = None;
        let ratios = m.uints("attention.compress_ratios")?;
        if ratios.len() < n_blocks {
            return Err("compress_ratios is shorter than the model".into());
        }
        match family {
            Family::DeepSeek41 => {
                let window = m.uint("attention.sliding_window")?;
                let sources: Vec<usize> = m.uints("attention.kv_source_layers")?.into_iter().map(|v| v as usize).collect();
                for &s in &sources {
                    if s >= n_blocks || ratios[s] == 0 {
                        return Err(format!("KV source layer {s} has no compressor ratio"));
                    }
                    kv.push(KvSource { layer: s, row_bytes: FP4_ROW + FP4P_ROW, ratio: ratios[s] });
                }
                for (l, layer) in t.layers.iter_mut().enumerate() {
                    layer.seat_bytes = window * FP8_ROW;
                    if ratios[l] != 0 {
                        layer.source = sources.iter().copied().filter(|&s| s <= l).max();
                    }
                    // the two unfinished groups of a compressor with ratio > 1: 2 x 2 x 512 f32
                    if sources.contains(&l) && ratios[l] > 1 {
                        layer.seat_bytes += 8192;
                    }
                }
            }
            Family::Qwen4 => {
                // key and value of all KV heads are one FP8 row each
                let values = m.uint("attention.head_count_kv")? * m.uint("attention.key_length")?;
                if values != 512 {
                    return Err(format!("{values} KV values per position, the row format holds 512"));
                }
                let state = m.uint("ssm.state_size")?;
                let inner = m.uint("ssm.inner_size")?;
                let channels = 2 * m.uint("ssm.group_count")? * state + inner;
                let history = (m.uint("ssm.conv_kernel")?.max(1) - 1) * channels * 4;
                for (l, layer) in t.layers.iter_mut().enumerate() {
                    // full attention where compress_ratios is set, a recurrent layer elsewhere
                    if ratios[l] != 0 {
                        layer.source = Some(l);
                        kv.push(KvSource { layer: l, row_bytes: 2 * FP8_ROW + QW_KEY_ROW, ratio: 1 });
                    } else {
                        layer.seat_bytes = inner * state * 4 + history;
                    }
                }
                let draft = set.metadata().get_uint(&format!("{arch}.nextn_predict_layers")).unwrap_or(0) as usize;
                if draft >= n_blocks {
                    return Err("nextn_predict_layers covers the whole model".into());
                }
                if draft > 0 {
                    let blocks: Vec<Layer> = t.layers.split_off(n_blocks - draft);
                    kv.retain(|s| s.layer < n_blocks - draft);
                    drafter = Some(Drafter {
                        layers: draft,
                        dense_bytes: blocks.iter().map(|b| b.dense_bytes).sum(),
                        expert_bytes: blocks.iter().filter_map(|b| Some(b.expert.as_ref()?.blob_bytes() * b.n_experts as u64)).sum(),
                        n_experts: blocks.iter().map(|b| b.n_experts).sum(),
                        seat_bytes: draft as u64 * QW_MTP_WINDOW * (2 * FP8_ROW + QW_KEY_ROW),
                    });
                }
            }
        }

        let mut h = Sha256::new();
        hash_set(&mut h, "trunk", &set)?;
        if let Some(p) = &files.drafter {
            let d = GgufSet::open_paths(std::slice::from_ref(p)).map_err(err(p))?;
            let n = d.metadata().get_uint("dflash.block_count").map_err(err(p))? as usize;
            let dt = walk(&d, n)?;
            let window = d.metadata().get_uint("dflash.attention.sliding_window").map_err(err(p))?;
            drafter = Some(Drafter {
                layers: n,
                // everything outside the experts, the drafter's own extra matrices included
                dense_bytes: dt.layers.iter().map(|b| b.dense_bytes).sum::<u64>() + dt.head + dt.embed.map_or(0, |e| e.0),
                expert_bytes: dt.layers.iter().filter_map(|b| Some(b.expert.as_ref()?.blob_bytes() * b.n_experts as u64)).sum(),
                n_experts: dt.layers.iter().map(|b| b.n_experts).sum(),
                seat_bytes: n as u64 * window * FP8_ROW,
            });
            hash_set(&mut h, "drafter", &d)?;
        }
        let mut vision = None;
        if let Some(p) = &files.vision {
            let v = GgufSet::open_paths(std::slice::from_ref(p)).map_err(err(p))?;
            vision = Some(Vision {
                bytes: v.tensors().iter().map(|t| t.len).sum(),
                tensors: v.tensors().len(),
                layers: v.metadata().get_uint("clip.vision.block_count").unwrap_or(0),
            });
            hash_set(&mut h, "vision", &v)?;
        }

        Ok(ModelFacts {
            family,
            name: set.metadata().get_str("general.name").unwrap_or("?").to_string(),
            hidden: m.uint("embedding_length")?,
            top_k: m.uint("expert_used_count")?,
            context_max: m.uint("context_length")?,
            layers: t.layers,
            kv,
            head_bytes: t.head,
            embed_file_bytes,
            embed_bf16_bytes: embed_values * 2,
            tables: t.tables,
            drafter,
            vision,
            identity: h.finish(),
        })
    }

    /// Dense bytes of the trunk layers in `r`.
    pub fn dense_bytes(&self, r: std::ops::Range<usize>) -> u64 {
        self.layers[r].iter().map(|l| l.dense_bytes).sum()
    }

    /// The KV sources a device holding the layers `r` needs a copy of.
    pub fn sources_read(&self, r: std::ops::Range<usize>) -> Vec<KvSource> {
        let layers = &self.layers[r];
        self.kv.iter().filter(|s| layers.iter().any(|l| l.source == Some(s.layer))).copied().collect()
    }

    /// Growing KV bytes per position for a device holding the layers `r`.
    pub fn kv_bytes_per_position(&self, r: std::ops::Range<usize>) -> f64 {
        self.sources_read(r).iter().map(|s| s.row_bytes as f64 / s.ratio as f64).sum()
    }

    /// Fixed state bytes per seat for a device holding the layers `r` (the drafter's not included).
    pub fn seat_fixed_bytes(&self, r: std::ops::Range<usize>) -> u64 {
        self.layers[r].iter().map(|l| l.seat_bytes).sum()
    }

    /// Bytes of the growing KV rows of `sources` for one seat of `context` positions.
    pub fn kv_row_bytes(sources: &[KvSource], context: u64) -> u64 {
        sources.iter().fold(0u64, |a, s| a.saturating_add((context.div_ceil(s.ratio).saturating_add(1)).saturating_mul(s.row_bytes)))
    }
}
