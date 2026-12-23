//! What goes where, and how the engine is set up. Data only: nothing is allocated here.
//!
//! - [`model`]: facts about a model from the GGUF headers.
//! - [`place`]: hardware + parameters -> what sits on which GPU and in which PC's RAM, and what does not fit.
//! - [`resident`]: use counts and the order in which experts get VRAM slots.
//! - [`settings`]: the one text file both roles read. Environment variables are not used.
//! - [`switches`]: the switch registry and the fingerprint (model identity + Answer switches).

pub mod model;
pub mod place;
pub mod resident;
pub mod settings;
pub mod switches;

pub use model::{ModelFacts, ModelFiles};
pub use place::{place, Gpu, Hardware, Params, Placement};
pub use resident::{Ranking, UseCounts};
pub use settings::Settings;
pub use switches::Fingerprint;

pub const MIB: u64 = 1 << 20;
