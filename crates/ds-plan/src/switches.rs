//! The switch registry and the fingerprint. A switch is set in the `[switches]` section of the settings file.

use crate::settings::{Settings, Ty};
use ds_state::sha256::Sha256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Can change the text written (beyond float rounding). Part of the fingerprint.
    Answer,
    /// Same text up to rounding, another speed.
    Speed,
    /// For tests and diagnosis.
    Debug,
}

#[derive(Clone, Copy, Debug)]
pub struct Switch {
    pub name: &'static str,
    pub ty: Ty,
    pub default: &'static str,
    pub kind: Kind,
    pub help: &'static str,
}

/// The switches. A new switch is one more line here.
pub const SWITCHES: &[Switch] = &[
    Switch { name: "miss_skip_w", ty: Ty::Num(0.0, 1.0), default: "0", kind: Kind::Answer,
        help: "A routed pick not in VRAM is left out when its weight share is under this; 0 = off (the Strata engine ran 0.16)." },
    Switch { name: "route_sub", ty: Ty::Num(0.0, 1.0), default: "0", kind: Kind::Answer,
        help: "A token's lowest CPU-lane picks go to VRAM experts of at least this share of their score; 0 = off (Strata engine 0.9)." },
    Switch { name: "link_bf16", ty: Ty::Bool, default: "false", kind: Kind::Answer,
        help: "Hand-off rows cross the link as bf16 instead of fp32." },
    Switch { name: "prefill_int8", ty: Ty::Bool, default: "false", kind: Kind::Answer,
        help: "The prompt GEMM uses int8 activations." },
    Switch { name: "spec_depth", ty: Ty::UInt(1, 3), default: "2", kind: Kind::Speed,
        help: "Windows in flight: 1 = no guessing, 2 = one guessed window, 3 = two." },
    Switch { name: "miss_cpu", ty: Ty::Bool, default: "true", kind: Kind::Debug,
        help: "false sends every miss through the GPU path, so that bit-identity tests are possible." },
];

/// What two PCs, or a stored conversation and the engine loading it, must agree on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    /// [`crate::ModelFacts::identity`]
    pub model: [u8; 32],
    /// Hash of every Answer switch and its value.
    pub answers: [u8; 32],
}

impl Fingerprint {
    pub fn new(model: [u8; 32], settings: &Settings) -> Fingerprint {
        let mut h = Sha256::new();
        h.update(b"ds-plan answers 1\n");
        for s in SWITCHES.iter().filter(|s| s.kind == Kind::Answer) {
            h.update(format!("{}={}\n", s.name, settings.canonical("switches", s.name)).as_bytes());
        }
        Fingerprint { model, answers: h.finish() }
    }

    /// For `ds_link::Identity::settings`.
    pub fn settings_u64(&self) -> u64 {
        u64::from_le_bytes(self.answers[..8].try_into().unwrap_or_default())
    }

    /// For `ds_link::Identity::model_id`: the model and where its layers are.
    pub fn link_model_id(&self, cut: usize, split: usize) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(&self.model);
        h.update(&(cut as u64).to_le_bytes());
        h.update(&(split as u64).to_le_bytes());
        h.finish()
    }

    /// 128 bits as two words, for `ds_state::Identity` (`tensor_table` from `model`, `settings` from `answers`).
    pub fn words(hash: &[u8; 32]) -> (u64, u64) {
        let w = |i: usize| u64::from_le_bytes(hash[i..i + 8].try_into().unwrap_or_default());
        (w(0), w(8))
    }
}

impl std::fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        write!(f, "model {} answers {}", hex(&self.model[..8]), hex(&self.answers[..8]))
    }
}
