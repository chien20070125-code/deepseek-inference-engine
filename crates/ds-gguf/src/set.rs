//! A (possibly multi-shard) GGUF model set.

use crate::error::{Error, Result};
use crate::glob::glob_match;
use crate::meta::{decode_array, MetaArray, Metadata};
use crate::posfile::PosFile;
use crate::reader::{parse_header, Header};
use crate::tensor::TensorInfo;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Facts about one shard file.
#[derive(Clone, Debug)]
pub struct ShardInfo {
    /// Path as opened.
    pub path: PathBuf,
    /// File size in bytes.
    pub file_len: u64,
    /// `general.alignment` of this file (32 if absent).
    pub alignment: u64,
    /// Absolute offset where tensor data starts.
    pub data_start: u64,
    /// Number of tensors stored in this file.
    pub n_tensors: usize,
    /// `split.no` (0-based); 0 for a file that is not split.
    pub split_no: u64,
}

struct Shard {
    info: ShardInfo,
    file: PosFile,
}

/// An opened GGUF set: metadata from the first shard, the table of all tensors, and one open
/// file per shard. All read methods take `&self` and use positioned reads, so a `GgufSet`
/// can be shared between threads (`Send + Sync`).
pub struct GgufSet {
    shards: Vec<Shard>,
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
}

/// Most shards a set may have (guards the directory scan against absurd numbers in file names).
const MAX_SHARDS: u64 = 65_535;

/// `Name-00003-of-00007.gguf` -> (`Name`, 3, 7)
fn parse_split_name(file_name: &str) -> Option<(&str, u64, u64)> {
    let s = file_name.strip_suffix(".gguf")?;
    let i = s.rfind("-of-")?;
    let total = &s[i + 4..];
    let before = &s[..i];
    let j = before.rfind('-')?;
    let num = &before[j + 1..];
    let digits = |x: &str| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit());
    if !digits(total) || !digits(num) {
        return None;
    }
    let (num, total): (u64, u64) = (num.parse().ok()?, total.parse().ok()?);
    if num == 0 || total == 0 || num > total {
        return None;
    }
    Some((&before[..j], num, total))
}

/// Find all shards of the set that `path` belongs to.
///
/// Shards are the files in the same directory named `<stem>-NNNNN-of-MMMMM.gguf` with the same
/// total MMMMM. The stem is allowed to differ between shards (the DeepSeek set has
/// `...IQ2_XXS-00003-of-00007.gguf` next to `...IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf`); if
/// two files compete for one number, the one with the same stem as `path` wins, otherwise it is an error.
fn discover(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some((stem, my_no, total)) = parse_split_name(name) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    if total > MAX_SHARDS {
        return Err(Error::BadSplit { reason: format!("shard total {} in the file name is above the limit {}", total, MAX_SHARDS) });
    }
    let rd = std::fs::read_dir(&dir).map_err(|e| Error::Io { path: dir.clone(), source: e })?;
    let mut cands: Vec<Vec<(String, PathBuf)>> = vec![Vec::new(); total as usize];
    for ent in rd {
        let ent = ent.map_err(|e| Error::Io { path: dir.clone(), source: e })?;
        let fname = ent.file_name();
        let Some(fname) = fname.to_str() else { continue };
        if let Some((st, no, t)) = parse_split_name(fname) {
            if t == total {
                cands[(no - 1) as usize].push((st.to_string(), ent.path()));
            }
        }
    }
    let mut out = Vec::with_capacity(total as usize);
    for no in 1..=total {
        if no == my_no {
            out.push(path.to_path_buf());
            continue;
        }
        let c = &cands[(no - 1) as usize];
        let same: Vec<_> = c.iter().filter(|(st, _)| st == stem).collect();
        let pick = if same.len() == 1 {
            same[0]
        } else if same.is_empty() && c.len() == 1 {
            &c[0]
        } else if c.is_empty() {
            return Err(Error::BadSplit {
                reason: format!("shard {} of {} not found next to {}", no, total, path.display()),
            });
        } else {
            return Err(Error::BadSplit {
                reason: format!("shard {} of {} is ambiguous ({} candidate files in {})", no, total, c.len(), dir.display()),
            });
        };
        out.push(pick.1.clone());
    }
    Ok(out)
}

impl GgufSet {
    /// Open the set that the shard file `path` belongs to (any shard will do; the other shards are
    /// found in the same directory). A file whose name has no `-NNNNN-of-MMMMM` part is opened alone.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<GgufSet> {
        let paths = discover(path.as_ref())?;
        GgufSet::open_paths(&paths)
    }

    /// Open a set from an explicit list of files, in any order. They must be exactly the
    /// `split.count` shards (or one unsplit file).
    pub fn open_paths<P: AsRef<Path>>(paths: &[P]) -> Result<GgufSet> {
        if paths.is_empty() {
            return Err(Error::BadSplit { reason: "no files given".into() });
        }
        let mut heads: Vec<(Header, Option<u64>, Option<u64>, Option<u64>)> = Vec::with_capacity(paths.len());
        for p in paths {
            let h = parse_header(p.as_ref())?;
            let get = |k: &str| h.kvs.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.as_uint());
            let (no, count, total) = (get("split.no"), get("split.count"), get("split.tensors.count"));
            heads.push((h, no, count, total));
        }
        let n = heads.len() as u64;
        // single unsplit file
        let split_count = heads[0].2;
        if heads.len() == 1 && split_count.is_none() {
            if matches!(heads[0].1, Some(no) if no != 0) {
                return Err(Error::BadSplit {
                    reason: format!("{} says split.no = {} but has no split.count", heads[0].0.path.display(), heads[0].1.unwrap_or(0)),
                });
            }
            heads[0].1 = Some(0);
        } else {
            for (h, no, count, _) in &heads {
                match (no, count) {
                    (Some(_), Some(c)) if *c == n => {}
                    (Some(_), Some(c)) => {
                        return Err(Error::BadSplit {
                            reason: format!("{} says split.count = {} but {} files were given", h.path.display(), c, n),
                        })
                    }
                    _ => {
                        return Err(Error::BadSplit {
                            reason: format!("{} has no split.no / split.count keys", h.path.display()),
                        })
                    }
                }
            }
        }
        heads.sort_by_key(|h| h.1.unwrap_or(0));
        for (i, h) in heads.iter().enumerate() {
            if h.1 != Some(i as u64) {
                return Err(Error::BadSplit {
                    reason: format!("split numbers are not exactly 0..{} (problem at position {}: {:?})", n, i, h.1),
                });
            }
        }
        let n_tensors_total: u64 = heads.iter().map(|h| h.0.tensors.len() as u64).sum();
        if let Some(t) = heads[0].3 {
            if t != n_tensors_total {
                return Err(Error::BadSplit {
                    reason: format!("split.tensors.count = {} but the shards hold {} tensors", t, n_tensors_total),
                });
            }
        }

        let mut shards = Vec::with_capacity(heads.len());
        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(n_tensors_total as usize);
        let mut by_name = HashMap::with_capacity(n_tensors_total as usize);
        let mut metadata = Metadata::default();
        for (i, (h, no, _, _)) in heads.into_iter().enumerate() {
            let file = std::fs::File::open(&h.path).map_err(|e| Error::Io { path: h.path.clone(), source: e })?;
            shards.push(Shard {
                info: ShardInfo {
                    path: h.path.clone(),
                    file_len: h.file_len,
                    alignment: h.alignment,
                    data_start: h.data_start,
                    n_tensors: h.tensors.len(),
                    split_no: no.unwrap_or(0),
                },
                file: PosFile::new(file),
            });
            for mut t in h.tensors {
                t.shard = i;
                if by_name.insert(t.name.clone(), tensors.len()).is_some() {
                    return Err(Error::DuplicateTensor { name: t.name });
                }
                tensors.push(t);
            }
            if i == 0 {
                metadata = Metadata::from_entries(h.kvs);
            }
        }
        // file lengths may have changed between the header parse and the open; reads re-check bounds
        Ok(GgufSet { shards, metadata, tensors, by_name })
    }

    /// The shard files in split order.
    pub fn shards(&self) -> Vec<&ShardInfo> {
        self.shards.iter().map(|s| &s.info).collect()
    }

    /// Metadata of the set (taken from the first shard).
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Every tensor, in shard order then file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Look a tensor up by exact name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// Like [`GgufSet::tensor`] but an error if missing.
    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).ok_or_else(|| Error::NoSuchTensor(name.to_string()))
    }

    /// All tensors whose name matches `pattern` (see [`glob_match`]: `*`, `?`, and `#` = digits),
    /// in table order. For example `"blk.#.ffn_up_exps.weight"`.
    pub fn find(&self, pattern: &str) -> Vec<&TensorInfo> {
        self.tensors.iter().filter(|t| glob_match(pattern, &t.name)).collect()
    }

    /// Decode a metadata array (for example `tokenizer.ggml.tokens`). This reads the array's bytes
    /// from the first shard; opening the set did not.
    pub fn read_array(&self, key: &str) -> Result<MetaArray> {
        let r = self.metadata.get_array_ref(key)?.clone();
        let sh = &self.shards[0];
        let n = usize::try_from(r.byte_len()).map_err(|_| Error::OutOfRange { what: format!("array '{}'", key) })?;
        let mut buf = vec![0u8; n];
        sh.file
            .read_exact_at(&mut buf, r.offset)
            .map_err(|e| Error::Io { path: sh.info.path.clone(), source: e })?;
        decode_array(&sh.info.path, r.elem, r.len, &buf)
    }

    /// Shortcut for string arrays such as the tokenizer vocabulary.
    pub fn read_string_array(&self, key: &str) -> Result<Vec<String>> {
        self.read_array(key)?.into_strings().map_err(|e| match e {
            Error::WrongType { expected, found, .. } => Error::WrongType { key: key.to_string(), expected, found },
            e => e,
        })
    }

    /// Fill `buf` from absolute position `offset` of shard `shard`.
    pub fn read_at(&self, shard: usize, offset: u64, buf: &mut [u8]) -> Result<()> {
        let sh = self
            .shards
            .get(shard)
            .ok_or_else(|| Error::OutOfRange { what: format!("shard {} of {}", shard, self.shards.len()) })?;
        let end = offset.checked_add(buf.len() as u64);
        if end.map_or(true, |e| e > sh.info.file_len) {
            return Err(Error::OutOfRange {
                what: format!("bytes {}+{} of {} ({} bytes)", offset, buf.len(), sh.info.path.display(), sh.info.file_len),
            });
        }
        sh.file
            .read_exact_at(buf, offset)
            .map_err(|e| Error::Io { path: sh.info.path.clone(), source: e })
    }

    /// Read bytes `start .. start + buf.len()` of tensor `t` (relative to the tensor start).
    pub fn read_range_into(&self, t: &TensorInfo, start: u64, buf: &mut [u8]) -> Result<()> {
        let end = start.checked_add(buf.len() as u64);
        if end.map_or(true, |e| e > t.len) {
            return Err(Error::OutOfRange {
                what: format!("bytes {}+{} of tensor '{}' ({} bytes)", start, buf.len(), t.name, t.len),
            });
        }
        let pos = t.offset.checked_add(start).ok_or_else(|| Error::OutOfRange {
            what: format!("offset {} + {} of tensor '{}' overflows", t.offset, start, t.name),
        })?;
        self.read_at(t.shard, pos, buf)
    }

    /// Read a whole tensor into `buf`, which must be exactly `t.len` bytes long.
    pub fn read_tensor_into(&self, t: &TensorInfo, buf: &mut [u8]) -> Result<()> {
        if buf.len() as u64 != t.len {
            return Err(Error::OutOfRange {
                what: format!("buffer of {} bytes for tensor '{}' of {} bytes", buf.len(), t.name, t.len),
            });
        }
        self.read_range_into(t, 0, buf)
    }

    /// Read a whole tensor into a new vector (do not use this for the 110 GB table).
    pub fn read_tensor(&self, t: &TensorInfo) -> Result<Vec<u8>> {
        let mut v = vec![0u8; usize::try_from(t.len).map_err(|_| Error::OutOfRange { what: "tensor larger than memory".into() })?];
        self.read_tensor_into(t, &mut v)?;
        Ok(v)
    }

    /// Read expert `e` of a 3-D expert tensor into `buf` (exactly [`TensorInfo::expert_len`] bytes).
    pub fn read_expert_into(&self, t: &TensorInfo, e: u64, buf: &mut [u8]) -> Result<()> {
        let r = t.expert_range(e)?;
        if buf.len() as u64 != r.end - r.start {
            return Err(Error::OutOfRange {
                what: format!("buffer of {} bytes for one expert of '{}' ({} bytes)", buf.len(), t.name, r.end - r.start),
            });
        }
        self.read_range_into(t, r.start, buf)
    }
}
