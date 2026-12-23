//! Reader for safetensors model folders.
//!
//! * [`StSet::open_dir`] reads `model.safetensors.index.json` and the header of every file it
//!   names; [`StSet::open_files`] takes the files themselves. The index and the headers must
//!   agree both ways.
//! * A header is checked before any tensor is handed out: known dtype, `end - begin` equal to
//!   shape times element size, ranges inside the file, no overlap, no hole, no name twice.
//! * Reads are positioned, so one [`StSet`] serves many threads.
//!
//! [`qwen4`] says how each tensor of the Qwen4-35B GGUF is built from the NVFP4 folder.

#![forbid(unsafe_code)]

pub mod qwen4;

use ds_core::Json;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::path::Path;

/// Largest header or index accepted (the biggest real header of the Qwen4 folder is 3.8 MB).
pub const MAX_HEADER: u64 = 64 << 20;
const MAX_RANK: usize = 8;

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(what: impl Into<String>) -> Result<T> {
    Err(Error(what.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl Dtype {
    const NAMES: [(&'static str, Dtype, u64); 15] = [
        ("BOOL", Dtype::Bool, 1),
        ("U8", Dtype::U8, 1),
        ("I8", Dtype::I8, 1),
        ("F8_E4M3", Dtype::F8E4M3, 1),
        ("F8_E5M2", Dtype::F8E5M2, 1),
        ("U16", Dtype::U16, 2),
        ("I16", Dtype::I16, 2),
        ("F16", Dtype::F16, 2),
        ("BF16", Dtype::BF16, 2),
        ("U32", Dtype::U32, 4),
        ("I32", Dtype::I32, 4),
        ("F32", Dtype::F32, 4),
        ("U64", Dtype::U64, 8),
        ("I64", Dtype::I64, 8),
        ("F64", Dtype::F64, 8),
    ];

    fn row(self) -> &'static (&'static str, Dtype, u64) {
        &Self::NAMES[self as usize]
    }

    pub fn name(self) -> &'static str {
        self.row().0
    }

    /// Bytes per element.
    pub fn size(self) -> u64 {
        self.row().2
    }
}

/// One tensor: where its bytes are. `shape` is as stored (slowest axis first).
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Index into [`StSet::files`].
    pub file: usize,
    /// Absolute position of the data in that file.
    pub offset: u64,
    /// Length in bytes.
    pub len: u64,
}

impl Tensor {
    pub fn elements(&self) -> u64 {
        // Cannot overflow: the product was checked against `len` when the header was read.
        self.shape.iter().product()
    }
}

/// The members of a JSON object as (key, text of the value). [`Json`] keeps the last of two
/// equal keys silently; a header with a name twice has to be refused, so the object is cut here
/// and each value parsed on its own.
fn members(text: &str) -> Result<Vec<(String, &str)>> {
    let b = text.as_bytes();
    let space = |mut i: usize| {
        while matches!(b.get(i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            i += 1;
        }
        i
    };
    // The position after the string that starts at `i`.
    let string_end = |i: usize| -> Result<usize> {
        let mut j = i + 1;
        while j < b.len() {
            match b[j] {
                b'\\' => j += 2,
                b'"' => return Ok(j + 1),
                _ => j += 1,
            }
        }
        err("a string has no end")
    };
    let mut i = space(0);
    if b.get(i) != Some(&b'{') {
        return err("not a JSON object");
    }
    i = space(i + 1);
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if b.get(i) == Some(&b'}') {
        i += 1;
    } else {
        loop {
            i = space(i);
            if b.get(i) != Some(&b'"') {
                return err("a key is missing");
            }
            let end = string_end(i)?;
            let key = match Json::parse(&text[i..end]) {
                Ok(Json::Str(s)) => s,
                _ => return err("a key is not a string"),
            };
            i = space(end);
            if b.get(i) != Some(&b':') {
                return err("':' is missing");
            }
            i = space(i + 1);
            let from = i;
            let mut depth = 0usize;
            loop {
                match b.get(i) {
                    None => return err("the object has no end"),
                    Some(b'"') => {
                        i = string_end(i)?;
                        continue;
                    }
                    Some(b'{' | b'[') => depth += 1,
                    Some(b'}' | b']') if depth > 0 => depth -= 1,
                    Some(b',' | b'}') if depth == 0 => break,
                    _ => {}
                }
                i += 1;
            }
            if !seen.insert(key.clone()) {
                return err(format!("name twice: {key}"));
            }
            out.push((key, &text[from..i]));
            i += 1;
            if b[i - 1] == b'}' {
                break;
            }
        }
    }
    if space(i) != b.len() {
        return err("extra text after the object");
    }
    Ok(out)
}

fn value(text: &str) -> Result<Json> {
    Json::parse(text).map_err(|e| Error(format!("bad JSON: {e}")))
}

fn uint(v: &Json) -> Result<u64> {
    match v {
        Json::Int(t) => t.parse().map_err(|_| Error(format!("not a size: {t}"))),
        _ => err("not a size"),
    }
}

/// Parses the header text of one file whose data section has `data_len` bytes. Returns the
/// tensors with offsets relative to that section.
fn parse_header(text: &str, data_len: u64) -> Result<Vec<Tensor>> {
    let mut out = Vec::new();
    for (name, v) in members(text)? {
        if name == "__metadata__" {
            value(v)?;
            continue;
        }
        let bad = |what: &str| Error(format!("tensor {name}: {what}"));
        let (mut dtype, mut shape, mut range) = (None, None, None);
        for (k, v) in members(v).map_err(|e| bad(&e.0))? {
            let v = value(v)?;
            match k.as_str() {
                "dtype" => {
                    let s = v.as_str().ok_or_else(|| bad("dtype is not a string"))?;
                    dtype = Some(Dtype::NAMES.iter().find(|d| d.0 == s).ok_or_else(|| bad("unknown dtype"))?.1);
                }
                "shape" => {
                    let a = v.as_arr().filter(|a| a.len() <= MAX_RANK).ok_or_else(|| bad("bad shape"))?;
                    shape = Some(a.iter().map(uint).collect::<Result<Vec<u64>>>()?);
                }
                "data_offsets" => match v.as_arr() {
                    Some([a, b]) => range = Some((uint(a)?, uint(b)?)),
                    _ => return Err(bad("data_offsets is not a pair")),
                },
                _ => return Err(bad("unknown field")),
            }
        }
        let (Some(dtype), Some(shape), Some((begin, end))) = (dtype, shape, range) else {
            return Err(bad("a field is missing"));
        };
        if begin > end || end > data_len {
            return Err(bad("data range outside the file"));
        }
        let want = shape.iter().try_fold(dtype.size(), |a, &d| a.checked_mul(d));
        if want != Some(end - begin) {
            return Err(bad("size does not match dtype and shape"));
        }
        out.push(Tensor { name, dtype, shape, file: 0, offset: begin, len: end - begin });
    }
    out.sort_by_key(|t| (t.offset, t.len));
    let mut at = 0;
    for t in &out {
        if t.offset != at {
            return err(format!("tensor {}: data {} the one before", t.name, if t.offset < at { "overlaps" } else { "leaves a hole after" }));
        }
        at += t.len;
    }
    if at != data_len {
        return err(format!("tensors cover {at} of {data_len} data bytes"));
    }
    Ok(out)
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, buf, off);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(f, buf, off);
        match r {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

struct Shard {
    name: String,
    file: File,
}

/// The tensors of one or more safetensors files.
pub struct StSet {
    files: Vec<Shard>,
    tensors: Vec<Tensor>,
    by_name: HashMap<String, usize>,
}

impl StSet {
    /// Opens the files given; names must be unique over all of them.
    pub fn open_files<P: AsRef<Path>>(paths: &[P]) -> Result<StSet> {
        let mut set = StSet { files: Vec::new(), tensors: Vec::new(), by_name: HashMap::new() };
        for p in paths {
            set.add(p.as_ref()).map_err(|e| Error(format!("{}: {e}", p.as_ref().display())))?;
        }
        Ok(set)
    }

    fn add(&mut self, path: &Path) -> Result<()> {
        let io = |e: std::io::Error| Error(e.to_string());
        let file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let mut n = [0u8; 8];
        read_exact_at(&file, &mut n, 0).map_err(io)?;
        let n = u64::from_le_bytes(n);
        // Both limits are checked before anything is allocated.
        if n > MAX_HEADER || n > file_len - 8 {
            return err(format!("header length {n} in a file of {file_len} bytes (limit {MAX_HEADER})"));
        }
        let mut head = vec![0u8; n as usize];
        read_exact_at(&file, &mut head, 8).map_err(io)?;
        let head = std::str::from_utf8(&head).map_err(|_| Error("the header is not UTF-8".into()))?;
        let index = self.files.len();
        for mut t in parse_header(head, file_len - 8 - n)? {
            t.file = index;
            t.offset += 8 + n;
            if self.by_name.insert(t.name.clone(), self.tensors.len()).is_some() {
                return err(format!("name twice: {}", t.name));
            }
            self.tensors.push(t);
        }
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        self.files.push(Shard { name, file });
        Ok(())
    }

    /// Opens a model folder by its `model.safetensors.index.json`.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<StSet> {
        let dir = dir.as_ref();
        let path = dir.join("model.safetensors.index.json");
        let io = |e: std::io::Error| Error(format!("{}: {e}", path.display()));
        if std::fs::metadata(&path).map_err(io)?.len() > MAX_HEADER {
            return err("the index is too large");
        }
        let text = std::fs::read_to_string(&path).map_err(io)?;
        let top = members(&text)?;
        let Some((_, map)) = top.iter().find(|(k, _)| k == "weight_map") else {
            return err("the index has no weight_map");
        };
        let mut map_to = Vec::new();
        let mut files: Vec<String> = Vec::new();
        for (name, v) in members(map)? {
            let Some(file) = value(v)?.as_str().map(str::to_string) else {
                return err(format!("index: {name} has no file name"));
            };
            // A plain name in this folder, nothing that leads elsewhere.
            if file.contains(['/', '\\', ':']) || !file.ends_with(".safetensors") {
                return err(format!("index: bad file name {file}"));
            }
            if !files.contains(&file) {
                files.push(file.clone());
            }
            map_to.push((name, file));
        }
        if map_to.is_empty() {
            return err("the index names no tensor");
        }
        files.sort();
        let set = StSet::open_files(&files.iter().map(|f| dir.join(f)).collect::<Vec<_>>())?;
        for (name, file) in &map_to {
            match set.get(name) {
                Some(t) if set.files[t.file].name == *file => {}
                _ => return err(format!("index: {name} is not in {file}")),
            }
        }
        if map_to.len() != set.tensors.len() {
            return err(format!("the files hold {} tensors, the index names {}", set.tensors.len(), map_to.len()));
        }
        Ok(set)
    }

    /// File names, in the order of [`Tensor::file`].
    pub fn files(&self) -> Vec<&str> {
        self.files.iter().map(|f| f.name.as_str()).collect()
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require(&self, name: &str) -> Result<&Tensor> {
        self.get(name).ok_or_else(|| Error(format!("no tensor {name}")))
    }

    /// Reads bytes `start .. start + buf.len()` of `t`.
    pub fn read_range(&self, t: &Tensor, start: u64, buf: &mut [u8]) -> Result<()> {
        if start.checked_add(buf.len() as u64).map_or(true, |e| e > t.len) {
            return err(format!("{}: read of {}+{} in {} bytes", t.name, start, buf.len(), t.len));
        }
        let f = &self.files.get(t.file).ok_or_else(|| Error("tensor of another set".into()))?.file;
        read_exact_at(f, buf, t.offset + start).map_err(|e| Error(format!("{}: {e}", t.name)))
    }

    /// The whole tensor.
    pub fn read(&self, t: &Tensor) -> Result<Vec<u8>> {
        let mut v = vec![0u8; t.len as usize];
        self.read_range(t, 0, &mut v)?;
        Ok(v)
    }
}
