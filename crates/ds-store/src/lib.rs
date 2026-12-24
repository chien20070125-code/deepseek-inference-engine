//! Weight store. No CUDA here: the caller gives host memory and does the device copies.
//!
//! * [`read_ranges`]: byte ranges of GGUF shards into caller memory, unbuffered overlapped reads (Windows).
//! * [`ExpertArena`]: one blob per expert (gate | up | down) in pieces of host memory.
//! * [`ExpertCache`]: which experts sit in which VRAM slot; returns the copies to do.
//! * [`ExpertFiles`]: a few experts at a time straight from the files, and places for those that were used last or will be next.
//! * [`RowReader`]: Engram / PLE table rows, buffered reads, 256 MB row cache, start and wait separate; long prompts through a mapping
//!   if asked for.

mod cache;
mod experts;
mod files;
mod loader;
mod map;
mod mem;
mod rows;
mod win;

pub use cache::{CacheConfig, ClassCfg, Copy, ExpertCache, Save, NO_SLOT};
pub use experts::{layer_experts, BlobLayout, ExpertArena, BLOB_ALIGN, MATRIX_ALIGN, MAX_PIECE};
pub use files::{ExpertFiles, Held};
pub use loader::{load_tensors, read_ranges, FileRead, LoadOpts, LoadStats};
pub use mem::{available_ram, HostMem, PageMem};
pub use rows::{RowReader, RowSink, RowTicket, ROW_CACHE_BYTES, ROW_THREADS};

#[derive(Debug)]
pub enum Error {
    Io { what: String, err: std::io::Error },
    /// The file ends before the bytes asked for.
    ShortFile { path: std::path::PathBuf, need: u64, have: u64 },
    /// A read returned fewer bytes than needed (the file changed under us).
    ShortRead { path: std::path::PathBuf, offset: u64, want: u64, got: u64 },
    WrongSize { what: String, want: u64, got: u64 },
    /// `issued == completed`: no request is left running.
    Cancelled { issued: u64, completed: u64 },
    Bad(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io { what, err } => write!(f, "{what}: {err}"),
            Error::ShortFile { path, need, have } => write!(f, "{}: file too short, needs {need} bytes, has {have}", path.display()),
            Error::ShortRead { path, offset, want, got } => write!(f, "{}: short read at {offset}: wanted {want} bytes, got {got}", path.display()),
            Error::WrongSize { what, want, got } => write!(f, "{what}: wrong size, expected {want} bytes, got {got}"),
            Error::Cancelled { issued, completed } => write!(f, "cancelled ({completed} of {issued} requests completed)"),
            Error::Bad(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}

impl From<ds_gguf::Error> for Error {
    fn from(e: ds_gguf::Error) -> Error {
        Error::Bad(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
