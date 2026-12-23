//! GGUF metadata: typed values, lazily decoded arrays.

use crate::error::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

/// GGUF metadata value type codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum MetaType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    Str,
    Array,
    U64,
    I64,
    F64,
}

impl MetaType {
    /// From the GGUF type code (0..=12).
    pub fn from_code(c: u32) -> Option<MetaType> {
        Some(match c {
            0 => MetaType::U8,
            1 => MetaType::I8,
            2 => MetaType::U16,
            3 => MetaType::I16,
            4 => MetaType::U32,
            5 => MetaType::I32,
            6 => MetaType::F32,
            7 => MetaType::Bool,
            8 => MetaType::Str,
            9 => MetaType::Array,
            10 => MetaType::U64,
            11 => MetaType::I64,
            12 => MetaType::F64,
            _ => return None,
        })
    }

    /// Size in bytes of one stored element; `None` for strings and arrays.
    pub fn fixed_size(self) -> Option<u64> {
        Some(match self {
            MetaType::U8 | MetaType::I8 | MetaType::Bool => 1,
            MetaType::U16 | MetaType::I16 => 2,
            MetaType::U32 | MetaType::I32 | MetaType::F32 => 4,
            MetaType::U64 | MetaType::I64 | MetaType::F64 => 8,
            MetaType::Str | MetaType::Array => return None,
        })
    }

    /// Lower-case name ("u32", "string", ...).
    pub fn name(self) -> &'static str {
        match self {
            MetaType::U8 => "u8",
            MetaType::I8 => "i8",
            MetaType::U16 => "u16",
            MetaType::I16 => "i16",
            MetaType::U32 => "u32",
            MetaType::I32 => "i32",
            MetaType::F32 => "f32",
            MetaType::Bool => "bool",
            MetaType::Str => "string",
            MetaType::Array => "array",
            MetaType::U64 => "u64",
            MetaType::I64 => "i64",
            MetaType::F64 => "f64",
        }
    }
}

/// Where an array's elements sit in the first shard; decoded on request with
/// [`GgufSet::read_array`](crate::GgufSet::read_array).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrayRef {
    /// Element type.
    pub elem: MetaType,
    /// Number of elements.
    pub len: u64,
    pub(crate) offset: u64,
    pub(crate) end: u64,
}

impl ArrayRef {
    /// Encoded size of the element block in the file, in bytes.
    pub fn byte_len(&self) -> u64 {
        self.end - self.offset
    }
}

/// One metadata value. Strings are decoded as UTF-8 with lossy replacement.
#[derive(Clone, Debug, PartialEq)]
#[allow(missing_docs)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    /// Not decoded yet (only its location is known).
    Array(ArrayRef),
}

impl MetaValue {
    /// Type name for messages ("u32", "string", "array", ...).
    pub fn type_name(&self) -> &'static str {
        match self {
            MetaValue::U8(_) => "u8",
            MetaValue::I8(_) => "i8",
            MetaValue::U16(_) => "u16",
            MetaValue::I16(_) => "i16",
            MetaValue::U32(_) => "u32",
            MetaValue::I32(_) => "i32",
            MetaValue::U64(_) => "u64",
            MetaValue::I64(_) => "i64",
            MetaValue::F32(_) => "f32",
            MetaValue::F64(_) => "f64",
            MetaValue::Bool(_) => "bool",
            MetaValue::Str(_) => "string",
            MetaValue::Array(_) => "array",
        }
    }

    /// Any integer type as `u64` if it is not negative.
    pub fn as_uint(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) => u64::try_from(v).ok(),
            MetaValue::I16(v) => u64::try_from(v).ok(),
            MetaValue::I32(v) => u64::try_from(v).ok(),
            MetaValue::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Any integer type as `i64` if it fits.
    pub fn as_int(&self) -> Option<i64> {
        match *self {
            MetaValue::U8(v) => Some(v as i64),
            MetaValue::U16(v) => Some(v as i64),
            MetaValue::U32(v) => Some(v as i64),
            MetaValue::U64(v) => i64::try_from(v).ok(),
            MetaValue::I8(v) => Some(v as i64),
            MetaValue::I16(v) => Some(v as i64),
            MetaValue::I32(v) => Some(v as i64),
            MetaValue::I64(v) => Some(v),
            _ => None,
        }
    }

    /// `f32` or `f64` as `f64`.
    pub fn as_float(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64),
            MetaValue::F64(v) => Some(v),
            _ => None,
        }
    }
}

macro_rules! exact_getter {
    ($(#[$m:meta])* $name:ident, $variant:ident, $t:ty, $tn:literal) => {
        $(#[$m])*
        pub fn $name(&self, key: &str) -> Result<$t> {
            match self.require(key)? {
                MetaValue::$variant(v) => Ok(v.clone()),
                other => Err(Error::WrongType { key: key.to_string(), expected: $tn, found: other.type_name() }),
            }
        }
    };
}

/// All metadata key/value pairs of a set (those of the first shard), in file order.
#[derive(Clone, Debug, Default)]
pub struct Metadata {
    entries: Vec<(String, MetaValue)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    pub(crate) fn from_entries(entries: Vec<(String, MetaValue)>) -> Metadata {
        let index = entries.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        Metadata { entries, index }
    }

    /// Number of keys.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if there are no keys.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate in file order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &MetaValue)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// The value of `key`, if present.
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    fn require(&self, key: &str) -> Result<&MetaValue> {
        self.get(key).ok_or_else(|| Error::MissingKey(key.to_string()))
    }

    exact_getter!(/// Exactly `u8`.
        get_u8, U8, u8, "u8");
    exact_getter!(/// Exactly `i8`.
        get_i8, I8, i8, "i8");
    exact_getter!(/// Exactly `u16`.
        get_u16, U16, u16, "u16");
    exact_getter!(/// Exactly `i16`.
        get_i16, I16, i16, "i16");
    exact_getter!(/// Exactly `u32`.
        get_u32, U32, u32, "u32");
    exact_getter!(/// Exactly `i32`.
        get_i32, I32, i32, "i32");
    exact_getter!(/// Exactly `u64`.
        get_u64, U64, u64, "u64");
    exact_getter!(/// Exactly `i64`.
        get_i64, I64, i64, "i64");
    exact_getter!(/// Exactly `f32`.
        get_f32, F32, f32, "f32");
    exact_getter!(/// Exactly `f64`.
        get_f64, F64, f64, "f64");
    exact_getter!(/// Exactly `bool`.
        get_bool, Bool, bool, "bool");

    /// A string value.
    pub fn get_str(&self, key: &str) -> Result<&str> {
        match self.require(key)? {
            MetaValue::Str(s) => Ok(s),
            other => Err(Error::WrongType { key: key.to_string(), expected: "string", found: other.type_name() }),
        }
    }

    /// Any integer type, if not negative (convenient for counts such as `block_count`).
    pub fn get_uint(&self, key: &str) -> Result<u64> {
        let v = self.require(key)?;
        v.as_uint().ok_or(Error::WrongType { key: key.to_string(), expected: "unsigned integer", found: v.type_name() })
    }

    /// Any integer type that fits `i64`.
    pub fn get_int(&self, key: &str) -> Result<i64> {
        let v = self.require(key)?;
        v.as_int().ok_or(Error::WrongType { key: key.to_string(), expected: "integer", found: v.type_name() })
    }

    /// `f32` or `f64`, widened to `f64`.
    pub fn get_float(&self, key: &str) -> Result<f64> {
        let v = self.require(key)?;
        v.as_float().ok_or(Error::WrongType { key: key.to_string(), expected: "float", found: v.type_name() })
    }

    /// The location record of an array value (decode it with `GgufSet::read_array`).
    pub fn get_array_ref(&self, key: &str) -> Result<&ArrayRef> {
        match self.require(key)? {
            MetaValue::Array(a) => Ok(a),
            other => Err(Error::WrongType { key: key.to_string(), expected: "array", found: other.type_name() }),
        }
    }
}

/// A decoded metadata array.
#[derive(Clone, Debug, PartialEq)]
#[allow(missing_docs)]
pub enum MetaArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    /// UTF-8 with lossy replacement (vocabularies may hold invalid sequences).
    Str(Vec<String>),
}

macro_rules! array_into {
    ($(#[$m:meta])* $name:ident, $variant:ident, $t:ty, $tn:literal) => {
        $(#[$m])*
        pub fn $name(self) -> Result<Vec<$t>> {
            match self {
                MetaArray::$variant(v) => Ok(v),
                other => Err(Error::WrongType { key: String::new(), expected: $tn, found: other.elem_name() }),
            }
        }
    };
}

impl MetaArray {
    /// Element type name.
    pub fn elem_name(&self) -> &'static str {
        match self {
            MetaArray::U8(_) => "u8",
            MetaArray::I8(_) => "i8",
            MetaArray::U16(_) => "u16",
            MetaArray::I16(_) => "i16",
            MetaArray::U32(_) => "u32",
            MetaArray::I32(_) => "i32",
            MetaArray::U64(_) => "u64",
            MetaArray::I64(_) => "i64",
            MetaArray::F32(_) => "f32",
            MetaArray::F64(_) => "f64",
            MetaArray::Bool(_) => "bool",
            MetaArray::Str(_) => "string",
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            MetaArray::U8(v) => v.len(),
            MetaArray::I8(v) => v.len(),
            MetaArray::U16(v) => v.len(),
            MetaArray::I16(v) => v.len(),
            MetaArray::U32(v) => v.len(),
            MetaArray::I32(v) => v.len(),
            MetaArray::U64(v) => v.len(),
            MetaArray::I64(v) => v.len(),
            MetaArray::F32(v) => v.len(),
            MetaArray::F64(v) => v.len(),
            MetaArray::Bool(v) => v.len(),
            MetaArray::Str(v) => v.len(),
        }
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    array_into!(/// As `Vec<u8>` or a type error.
        into_u8, U8, u8, "u8");
    array_into!(/// As `Vec<i8>` or a type error.
        into_i8, I8, i8, "i8");
    array_into!(/// As `Vec<u16>` or a type error.
        into_u16, U16, u16, "u16");
    array_into!(/// As `Vec<i16>` or a type error.
        into_i16, I16, i16, "i16");
    array_into!(/// As `Vec<u32>` or a type error.
        into_u32, U32, u32, "u32");
    array_into!(/// As `Vec<i32>` or a type error.
        into_i32, I32, i32, "i32");
    array_into!(/// As `Vec<u64>` or a type error.
        into_u64, U64, u64, "u64");
    array_into!(/// As `Vec<i64>` or a type error.
        into_i64, I64, i64, "i64");
    array_into!(/// As `Vec<f32>` or a type error.
        into_f32, F32, f32, "f32");
    array_into!(/// As `Vec<f64>` or a type error.
        into_f64, F64, f64, "f64");
    array_into!(/// As `Vec<bool>` or a type error.
        into_bool, Bool, bool, "bool");
    array_into!(/// As `Vec<String>` or a type error.
        into_strings, Str, String, "string");
}

fn trunc(path: &Path, what: &'static str) -> Error {
    Error::Truncated { path: path.to_path_buf(), what }
}

/// Decode the raw bytes of an array's element block.
pub(crate) fn decode_array(path: &Path, elem: MetaType, len: u64, b: &[u8]) -> Result<MetaArray> {
    macro_rules! fixed {
        ($variant:ident, $t:ty, $n:literal) => {{
            if (b.len() as u64) != len.checked_mul($n).ok_or_else(|| trunc(path, "array"))? {
                return Err(trunc(path, "array elements"));
            }
            MetaArray::$variant(b.chunks_exact($n).map(|c| <$t>::from_le_bytes(c.try_into().unwrap())).collect())
        }};
    }
    Ok(match elem {
        MetaType::U8 => fixed!(U8, u8, 1),
        MetaType::I8 => fixed!(I8, i8, 1),
        MetaType::U16 => fixed!(U16, u16, 2),
        MetaType::I16 => fixed!(I16, i16, 2),
        MetaType::U32 => fixed!(U32, u32, 4),
        MetaType::I32 => fixed!(I32, i32, 4),
        MetaType::U64 => fixed!(U64, u64, 8),
        MetaType::I64 => fixed!(I64, i64, 8),
        MetaType::F32 => fixed!(F32, f32, 4),
        MetaType::F64 => fixed!(F64, f64, 8),
        MetaType::Bool => {
            if (b.len() as u64) != len {
                return Err(trunc(path, "array elements"));
            }
            MetaArray::Bool(b.iter().map(|&x| x != 0).collect())
        }
        MetaType::Str => {
            let mut out = Vec::with_capacity((len as usize).min(1 << 20));
            let mut pos = 0usize;
            for _ in 0..len {
                let lb = b.get(pos..pos + 8).ok_or_else(|| trunc(path, "string length"))?;
                let n = u64::from_le_bytes(lb.try_into().unwrap());
                pos += 8;
                let n = usize::try_from(n).map_err(|_| trunc(path, "string"))?;
                let end = pos.checked_add(n).ok_or_else(|| trunc(path, "string"))?;
                let sb = b.get(pos..end).ok_or_else(|| trunc(path, "string"))?;
                out.push(String::from_utf8_lossy(sb).into_owned());
                pos = end;
            }
            MetaArray::Str(out)
        }
        MetaType::Array => {
            return Err(Error::Unsupported { path: path.to_path_buf(), what: "nested array".into() });
        }
    })
}
