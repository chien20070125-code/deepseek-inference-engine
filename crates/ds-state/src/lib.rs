//! ds-state: the engine's conversation store. No model, no GPU: KV
//! payloads are opaque pages behind the traits in `page`.
//!
//! Flow of one request:
//! 1. `plan(&units)` - read-only resume rule: longest stored prefix, cheapest restore point.
//! 2. `open_seat(&plan)` - bind a seat (pins the matched path while the request runs).
//! 3. `kv_for(&plan, ..)` - the stored KV runs to bind into the seat.
//! 4. the engine recomputes rows from `plan.restore.pos`; each finished super-block goes in with
//!    `commit_rows` (rows + restore points). Guessed / speculative windows go through `side_*`.
//! 5. `end_request` or `cancel`. Everything committed stays; nothing computed is lost on a cancel.

pub mod diag;
pub mod keep;
pub mod key;
pub mod page;
pub mod persist;
pub mod replay;
pub mod seats;
pub mod sha256;
pub mod store;
mod tree;
pub mod unit;

pub use keep::{Keep, KeepReport};
pub use key::{hash_bytes, Hasher128, Key128};
pub use page::{Blob, KvPage, PageCodec};
pub use persist::LoadReport;
pub use seats::{SeatOpen, SideId};
pub use store::*;
pub use unit::{BLOCK_KEY_MASK, chain_key, lcp, picture_key, picture_units, units_from_tokens, Unit};
