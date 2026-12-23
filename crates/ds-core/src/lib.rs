//! Shared types of the ds-rs crates.
//!
//! - [`json`]: JSON values with key order kept, read and written the way Python's `json` does.
//! - [`engine`]: what the serving side asks of an engine, and what it gets back.
//! - [`os`]: the local time, and a way out of a process that hangs.

pub mod engine;
pub mod json;
pub mod os;

pub use json::Json;
