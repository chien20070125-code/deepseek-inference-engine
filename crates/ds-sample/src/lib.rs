//! Token sampling on a slice of `f32` logits. No dependencies.
//!
//! * [`Sampler`] holds a [`SamplerConfig`], a seeded generator and reusable
//!   buffers. [`Sampler::sample`] applies the chain (penalties and bias,
//!   temperature, top-k, top-p, min-p, draw) and returns the id with its
//!   probability under the final distribution.
//! * [`Sampler::top_n`] runs the same chain and returns the most likely
//!   `(id, probability)` pairs without drawing (for verifying draft tokens).
//! * [`argmax`] is the greedy primitive; ties go to the lowest index.
//! * [`rng`] holds [`rng::Xoshiro256StarStar`], seeded through SplitMix64.
//!
//! NaN logits are treated as `-inf` (never chosen). `+inf` logits are treated
//! as `f32::MAX`. A call fails with [`SampleError`] when the input is empty,
//! a bias id is out of range, or no token survives (for example all logits
//! are NaN or `-inf`); it never panics on such input.

pub mod error;
pub mod rng;
mod sampler;

pub use error::SampleError;
pub use sampler::{argmax, Sampled, Sampler, SamplerConfig};

#[cfg(test)]
mod tests;
