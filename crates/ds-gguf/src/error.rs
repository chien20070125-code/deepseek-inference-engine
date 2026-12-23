//! Typed errors of the GGUF reader.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while opening or reading a GGUF set.
///
/// No function of this crate panics on malformed input; it returns one of these.
#[derive(Debug)]
pub enum Error {
    /// An operating-system I/O error on `path`.
    Io { path: PathBuf, source: io::Error },
    /// The first four bytes are not `GGUF`.
    BadMagic { path: PathBuf, found: [u8; 4] },
    /// GGUF version other than 3.
    UnsupportedVersion { path: PathBuf, version: u32 },
    /// The file ends before `what` could be read.
    Truncated { path: PathBuf, what: &'static str },
    /// A count or length that cannot be true for a file of this size.
    AbsurdCount { path: PathBuf, what: &'static str, count: u64, limit: u64 },
    /// A metadata value type code that GGUF does not define.
    BadValueType { path: PathBuf, key: String, code: u32 },
    /// A valid-looking construct this reader does not handle (for example nested arrays).
    Unsupported { path: PathBuf, what: String },
    /// A string that must be UTF-8 (a key or a tensor name) is not.
    InvalidUtf8 { path: PathBuf, what: &'static str },
    /// Structural damage: zero dimension, misaligned offset, duplicate key, ...
    Corrupt { path: PathBuf, reason: String },
    /// The tensor's byte span in the file differs from what its type and shape need.
    SizeMismatch { path: PathBuf, tensor: String, expected: u64, available: u64 },
    /// The shard files do not form one complete set.
    BadSplit { reason: String },
    /// Two shards define the same tensor name.
    DuplicateTensor { name: String },
    /// A metadata key is not present.
    MissingKey(String),
    /// A metadata key has another type than asked for.
    WrongType { key: String, expected: &'static str, found: &'static str },
    /// No tensor of this name.
    NoSuchTensor(String),
    /// A read outside a tensor or a file.
    OutOfRange { what: String },
    /// `expert_range` on a tensor that is not 3-D.
    NotExpertTensor { tensor: String, dims: Vec<u64> },
    /// Expert index >= expert count.
    ExpertIndex { tensor: String, index: u64, count: u64 },
    /// The tensor length is not a whole multiple of the expert count.
    ExpertSplit { tensor: String, len: u64, count: u64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {}", path.display(), source),
            Error::BadMagic { path, found } => write!(f, "{}: not a GGUF file (magic {:02x?})", path.display(), found),
            Error::UnsupportedVersion { path, version } => {
                write!(f, "{}: GGUF version {} is not supported (only 3)", path.display(), version)
            }
            Error::Truncated { path, what } => write!(f, "{}: file ends while reading {}", path.display(), what),
            Error::AbsurdCount { path, what, count, limit } => {
                write!(f, "{}: {} = {} is impossible for this file (limit {})", path.display(), what, count, limit)
            }
            Error::BadValueType { path, key, code } => {
                write!(f, "{}: metadata key '{}' has unknown value type {}", path.display(), key, code)
            }
            Error::Unsupported { path, what } => write!(f, "{}: unsupported: {}", path.display(), what),
            Error::InvalidUtf8 { path, what } => write!(f, "{}: {} is not valid UTF-8", path.display(), what),
            Error::Corrupt { path, reason } => write!(f, "{}: corrupt: {}", path.display(), reason),
            Error::SizeMismatch { path, tensor, expected, available } => write!(
                f,
                "{}: tensor '{}' needs {} bytes but the file layout gives {}",
                path.display(),
                tensor,
                expected,
                available
            ),
            Error::BadSplit { reason } => write!(f, "shard set: {}", reason),
            Error::DuplicateTensor { name } => write!(f, "tensor '{}' appears in more than one place", name),
            Error::MissingKey(k) => write!(f, "metadata key '{}' is missing", k),
            Error::WrongType { key, expected, found } => {
                write!(f, "metadata key '{}' is {} but {} was asked for", key, found, expected)
            }
            Error::NoSuchTensor(n) => write!(f, "no tensor named '{}'", n),
            Error::OutOfRange { what } => write!(f, "read out of range: {}", what),
            Error::NotExpertTensor { tensor, dims } => {
                write!(f, "tensor '{}' has dims {:?}, not a 3-D expert tensor", tensor, dims)
            }
            Error::ExpertIndex { tensor, index, count } => {
                write!(f, "expert {} of tensor '{}' does not exist (count {})", index, tensor, count)
            }
            Error::ExpertSplit { tensor, len, count } => {
                write!(f, "tensor '{}' has {} bytes, not divisible by {} experts", tensor, len, count)
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
