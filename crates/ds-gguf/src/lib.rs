//! Reader for GGUF version 3 model sets that are split over several shard files.
//!
//! * [`GgufSet::open`] takes the path of any shard (or [`GgufSet::open_paths`] a list), parses the
//!   headers of all shards, and returns the typed [`Metadata`] and the tensor table. Large arrays
//!   (the 129,280 tokenizer tokens) are *not* decoded when opening; call [`GgufSet::read_array`].
//! * Every [`TensorInfo`] has shard index, absolute file offset, byte length and the ggml type
//!   ([`GgmlType`], unknown numbers are kept). For types with a known block layout the length is
//!   checked against `elements / block_values * block_bytes`; a mismatch is an error.
//! * Data is read with positioned reads (`seek_read` on Windows, `read_at` on Unix), never through
//!   a shared cursor, so one `GgufSet` can be used from many threads.
//! * [`GgufSet::find`] lists tensors by pattern; [`TensorInfo::expert_range`] and
//!   [`GgufSet::read_expert_into`] address one expert of a `K x rows x experts` tensor.
//!
//! The reader never panics on malformed files; it returns [`Error`].

mod error;
mod glob;
mod meta;
mod posfile;
mod reader;
mod set;
mod tensor;
mod types;

pub use error::{Error, Result};
pub use glob::{family_key, glob_match};
pub use meta::{ArrayRef, MetaArray, MetaType, MetaValue, Metadata};
pub use set::{GgufSet, ShardInfo};
pub use tensor::TensorInfo;
pub use types::GgmlType;
