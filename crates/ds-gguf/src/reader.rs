//! Header parser for one GGUF file. Reads the header only, never tensor data.

use crate::error::{Error, Result};
use crate::meta::{ArrayRef, MetaType, MetaValue};
use crate::tensor::TensorInfo;
use crate::types::GgmlType;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const MAX_DIMS: u32 = 8;
const MAX_NAME: u64 = 1 << 16;
const MAX_STRING: u64 = 1 << 28;
const MAX_ALIGNMENT: u64 = 1 << 24;
const DEFAULT_ALIGNMENT: u64 = 32;

/// Parsed header of one file.
pub(crate) struct Header {
    pub path: PathBuf,
    pub file_len: u64,
    pub alignment: u64,
    pub data_start: u64,
    pub kvs: Vec<(String, MetaValue)>,
    /// `shard` is 0 here; the set fills it in.
    pub tensors: Vec<TensorInfo>,
}

struct Rd<'a> {
    r: BufReader<File>,
    pos: u64,
    len: u64,
    path: &'a Path,
}

impl<'a> Rd<'a> {
    fn trunc(&self, what: &'static str) -> Error {
        Error::Truncated { path: self.path.to_path_buf(), what }
    }
    fn corrupt(&self, reason: String) -> Error {
        Error::Corrupt { path: self.path.to_path_buf(), reason }
    }
    fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }
    fn fill(&mut self, buf: &mut [u8], what: &'static str) -> Result<()> {
        if buf.len() as u64 > self.remaining() {
            return Err(self.trunc(what));
        }
        self.r.read_exact(buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                self.trunc(what)
            } else {
                Error::Io { path: self.path.to_path_buf(), source: e }
            }
        })?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn skip(&mut self, n: u64, what: &'static str) -> Result<()> {
        if n > self.remaining() {
            return Err(self.trunc(what));
        }
        self.r
            .seek_relative(n as i64)
            .map_err(|e| Error::Io { path: self.path.to_path_buf(), source: e })?;
        self.pos += n;
        Ok(())
    }
    fn u32(&mut self, what: &'static str) -> Result<u32> {
        let mut b = [0u8; 4];
        self.fill(&mut b, what)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self, what: &'static str) -> Result<u64> {
        let mut b = [0u8; 8];
        self.fill(&mut b, what)?;
        Ok(u64::from_le_bytes(b))
    }
    fn raw_string(&mut self, what: &'static str, cap: u64) -> Result<Vec<u8>> {
        let n = self.u64(what)?;
        if n > self.remaining() {
            return Err(self.trunc(what));
        }
        if n > cap {
            return Err(Error::AbsurdCount { path: self.path.to_path_buf(), what, count: n, limit: cap });
        }
        let mut v = vec![0u8; n as usize];
        self.fill(&mut v, what)?;
        Ok(v)
    }
    fn strict_string(&mut self, what: &'static str, cap: u64) -> Result<String> {
        let v = self.raw_string(what, cap)?;
        String::from_utf8(v).map_err(|_| Error::InvalidUtf8 { path: self.path.to_path_buf(), what })
    }

    fn value(&mut self, t: MetaType, key: &str) -> Result<MetaValue> {
        macro_rules! scalar {
            ($variant:ident, $t:ty, $n:literal) => {{
                let mut b = [0u8; $n];
                self.fill(&mut b, "metadata value")?;
                MetaValue::$variant(<$t>::from_le_bytes(b))
            }};
        }
        Ok(match t {
            MetaType::U8 => scalar!(U8, u8, 1),
            MetaType::I8 => scalar!(I8, i8, 1),
            MetaType::U16 => scalar!(U16, u16, 2),
            MetaType::I16 => scalar!(I16, i16, 2),
            MetaType::U32 => scalar!(U32, u32, 4),
            MetaType::I32 => scalar!(I32, i32, 4),
            MetaType::U64 => scalar!(U64, u64, 8),
            MetaType::I64 => scalar!(I64, i64, 8),
            MetaType::F32 => scalar!(F32, f32, 4),
            MetaType::F64 => scalar!(F64, f64, 8),
            MetaType::Bool => {
                let mut b = [0u8; 1];
                self.fill(&mut b, "metadata value")?;
                MetaValue::Bool(b[0] != 0)
            }
            MetaType::Str => {
                let v = self.raw_string("metadata string", MAX_STRING)?;
                MetaValue::Str(String::from_utf8_lossy(&v).into_owned())
            }
            MetaType::Array => {
                let code = self.u32("array element type")?;
                let elem = MetaType::from_code(code)
                    .ok_or_else(|| Error::BadValueType { path: self.path.to_path_buf(), key: key.to_string(), code })?;
                if elem == MetaType::Array {
                    return Err(Error::Unsupported {
                        path: self.path.to_path_buf(),
                        what: format!("nested array in key '{}'", key),
                    });
                }
                let n = self.u64("array length")?;
                let offset = self.pos;
                match elem.fixed_size() {
                    Some(sz) => {
                        let total = n.checked_mul(sz).ok_or(Error::AbsurdCount {
                            path: self.path.to_path_buf(),
                            what: "array length",
                            count: n,
                            limit: self.remaining() / sz,
                        })?;
                        self.skip(total, "array elements")?;
                    }
                    None => {
                        // array of strings: every element is at least its 8-byte length
                        if n > self.remaining() / 8 {
                            return Err(Error::AbsurdCount {
                                path: self.path.to_path_buf(),
                                what: "string array length",
                                count: n,
                                limit: self.remaining() / 8,
                            });
                        }
                        for _ in 0..n {
                            let l = self.u64("string length")?;
                            self.skip(l, "string")?;
                        }
                    }
                }
                MetaValue::Array(ArrayRef { elem, len: n, offset, end: self.pos })
            }
        })
    }
}

fn align_up(x: u64, a: u64) -> Option<u64> {
    x.checked_add(a - 1).map(|v| v / a * a)
}

/// Parse the header of `path` (metadata and tensor table).
pub(crate) fn parse_header(path: &Path) -> Result<Header> {
    let io = |e| Error::Io { path: path.to_path_buf(), source: e };
    let file = File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    let mut rd = Rd { r: BufReader::with_capacity(1 << 20, file), pos: 0, len, path };

    let mut magic = [0u8; 4];
    rd.fill(&mut magic, "magic")?;
    if &magic != b"GGUF" {
        return Err(Error::BadMagic { path: path.to_path_buf(), found: magic });
    }
    let version = rd.u32("version")?;
    if version != 3 {
        return Err(Error::UnsupportedVersion { path: path.to_path_buf(), version });
    }
    let n_tensors = rd.u64("tensor count")?;
    let n_kv = rd.u64("metadata count")?;
    // smallest possible entries: kv = 8 (empty key) + 4 (type) + 1 (u8); tensor = 8 + 4 + 4 + 8
    let max_kv = rd.remaining() / 13;
    if n_kv > max_kv {
        return Err(Error::AbsurdCount { path: path.to_path_buf(), what: "metadata count", count: n_kv, limit: max_kv });
    }
    let max_t = rd.remaining() / 24;
    if n_tensors > max_t {
        return Err(Error::AbsurdCount { path: path.to_path_buf(), what: "tensor count", count: n_tensors, limit: max_t });
    }

    let mut kvs: Vec<(String, MetaValue)> = Vec::with_capacity((n_kv as usize).min(1 << 16));
    let mut seen = std::collections::HashSet::with_capacity((n_kv as usize).min(1 << 16));
    for _ in 0..n_kv {
        let key = rd.strict_string("metadata key", MAX_NAME)?;
        let code = rd.u32("metadata value type")?;
        let t = MetaType::from_code(code)
            .ok_or_else(|| Error::BadValueType { path: path.to_path_buf(), key: key.clone(), code })?;
        let v = rd.value(t, &key)?;
        if !seen.insert(key.clone()) {
            return Err(rd.corrupt(format!("duplicate metadata key '{}'", key)));
        }
        kvs.push((key, v));
    }

    let alignment = match kvs.iter().find(|(k, _)| k == "general.alignment") {
        None => DEFAULT_ALIGNMENT,
        Some((_, v)) => {
            let a = v.as_uint().ok_or_else(|| rd.corrupt("general.alignment is not an unsigned integer".into()))?;
            if a == 0 || !a.is_power_of_two() || a > MAX_ALIGNMENT {
                return Err(rd.corrupt(format!("general.alignment = {} is not a power of two <= {}", a, MAX_ALIGNMENT)));
            }
            a
        }
    };

    struct Raw {
        name: String,
        dims: Vec<u64>,
        ty: GgmlType,
        rel: u64,
        n_el: u64,
    }
    let mut raws: Vec<Raw> = Vec::with_capacity((n_tensors as usize).min(1 << 16));
    for _ in 0..n_tensors {
        let name = rd.strict_string("tensor name", MAX_NAME)?;
        let nd = rd.u32("tensor dim count")?;
        if nd == 0 || nd > MAX_DIMS {
            return Err(rd.corrupt(format!("tensor '{}' has {} dims (allowed 1..={})", name, nd, MAX_DIMS)));
        }
        let mut dims = Vec::with_capacity(nd as usize);
        let mut n_el: u64 = 1;
        for _ in 0..nd {
            let d = rd.u64("tensor dim")?;
            if d == 0 {
                return Err(rd.corrupt(format!("tensor '{}' has a zero dimension", name)));
            }
            n_el = n_el
                .checked_mul(d)
                .ok_or_else(|| rd.corrupt(format!("tensor '{}' element count overflows", name)))?;
            dims.push(d);
        }
        let ty = GgmlType::from_id(rd.u32("tensor type")?);
        let rel = rd.u64("tensor offset")?;
        if rel % alignment != 0 {
            return Err(rd.corrupt(format!("tensor '{}' offset {} is not a multiple of the alignment {}", name, rel, alignment)));
        }
        raws.push(Raw { name, dims, ty, rel, n_el });
    }

    let data_start = align_up(rd.pos, alignment).ok_or_else(|| rd.corrupt("header end overflows".into()))?;
    if !raws.is_empty() && data_start > len {
        return Err(rd.trunc("tensor data area"));
    }
    let data_len = len.saturating_sub(data_start);

    // byte length: distance to the next tensor offset (or the end of the file)
    let mut order: Vec<usize> = (0..raws.len()).collect();
    order.sort_by_key(|&i| raws[i].rel);
    let mut lens = vec![0u64; raws.len()];
    for (j, &i) in order.iter().enumerate() {
        let r = &raws[i];
        let next = order.get(j + 1).map(|&k| raws[k].rel).unwrap_or(data_len);
        if next < r.rel {
            return Err(Error::Truncated { path: path.to_path_buf(), what: "tensor data" });
        }
        let span = next - r.rel;
        let expected = match (r.ty.block_values(), r.ty.block_bytes()) {
            (Some(bv), Some(bb)) => {
                if r.dims[0] % bv != 0 {
                    return Err(rd.corrupt(format!(
                        "tensor '{}' row length {} is not a multiple of the {} block size {}",
                        r.name, r.dims[0], r.ty, bv
                    )));
                }
                (r.n_el / bv).checked_mul(bb)
            }
            _ => None,
        };
        lens[i] = match expected {
            Some(e) if span == e => e,
            // zero-padding up to the next tensor's alignment
            Some(e) if span > e && span - e < alignment => e,
            Some(e) => {
                return Err(Error::SizeMismatch {
                    path: path.to_path_buf(),
                    tensor: r.name.clone(),
                    expected: e,
                    available: span,
                })
            }
            None => span,
        };
    }

    let tensors = raws
        .into_iter()
        .enumerate()
        .map(|(i, r)| TensorInfo {
            name: r.name,
            ty: r.ty,
            dims: r.dims,
            shard: 0,
            offset: data_start + r.rel,
            len: lens[i],
            n_elements: r.n_el,
        })
        .collect();

    Ok(Header { path: path.to_path_buf(), file_len: len, alignment, data_start, kvs, tensors })
}
