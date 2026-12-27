//! ds-link: the engine's link layer between the two PCs.
//!
//! std only (no external crates).

pub mod gmac;
pub mod hs;
pub mod link;
pub mod msg;
pub mod raw;
pub mod rows;
pub mod sha256;
pub mod siphash;
pub mod testutil;
pub mod util;
pub mod wire;

pub use hs::{Identity, RefuseCode, PROTO_VERSION};
pub use link::{Incoming, Link, LinkConfig, LinkStats, Listener, PathInfo, PathSpec, PathStatus};
pub use msg::{Class, Message, Run, RunOk, RunOkRef, RunRef, MAX_T};
pub use rows::RowFmt;
pub use util::{create_key_file, load_key, Key, Summary};

#[derive(Debug)]
pub enum LinkError {
    Io(std::io::Error),
    /// the peer does not know our key (or we do not know its)
    AuthFailed,
    /// the peer refused the hello (version, model identity, settings)
    Refused(RefuseCode),
    Protocol(String),
    /// the link was closed (by us or by the peer's goodbye) and nothing is left to receive
    Closed,
    Timeout,
    /// `try_send`: the in-flight window is full (back-pressure)
    WouldBlock,
    /// a frame failed its tag
    BadFrame,
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinkError::Io(e) => write!(f, "io error: {e}"),
            LinkError::AuthFailed => write!(f, "authentication failed"),
            LinkError::Refused(c) => write!(f, "peer refused the hello: {c:?}"),
            LinkError::Protocol(s) => write!(f, "protocol error: {s}"),
            LinkError::Closed => write!(f, "link closed"),
            LinkError::Timeout => write!(f, "timed out"),
            LinkError::WouldBlock => write!(f, "in-flight window full"),
            LinkError::BadFrame => write!(f, "corrupted frame"),
        }
    }
}

impl std::error::Error for LinkError {}

impl From<std::io::Error> for LinkError {
    fn from(e: std::io::Error) -> Self {
        LinkError::Io(e)
    }
}

impl From<wire::WireError> for LinkError {
    fn from(e: wire::WireError) -> Self {
        match e {
            wire::WireError::Io(e) => LinkError::Io(e),
            wire::WireError::BadTag => LinkError::BadFrame,
            wire::WireError::TooLong(n) => LinkError::Protocol(format!("frame length {n} too long")),
        }
    }
}

pub type Result<T> = std::result::Result<T, LinkError>;
