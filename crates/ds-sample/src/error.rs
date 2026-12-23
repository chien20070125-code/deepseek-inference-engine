//! Error type for the sampler.

use std::fmt;

/// Errors returned by [`crate::Sampler`] construction and sampling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleError {
    /// A configuration field holds a value outside its documented range.
    /// The payload names the offending field and the rule it broke.
    InvalidConfig(&'static str),
    /// The logits slice is empty.
    EmptyLogits,
    /// No token has a logit greater than negative infinity after NaN
    /// sanitisation and penalties (every logit is NaN or -inf, or banned by
    /// a `-inf` logit bias), so there is nothing to sample.
    NoCandidates,
    /// A logit bias entry names a token id that is not inside the logits slice.
    BiasOutOfRange {
        /// The token id from the bias list.
        token: u32,
        /// The length of the logits slice passed to the call.
        vocab: usize,
    },
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SampleError::InvalidConfig(what) => write!(f, "invalid sampler config: {what}"),
            SampleError::EmptyLogits => write!(f, "logits slice is empty"),
            SampleError::NoCandidates => {
                write!(f, "no token has a finite-or-+inf logit above -inf to sample from")
            }
            SampleError::BiasOutOfRange { token, vocab } => {
                write!(f, "logit bias token {token} is outside vocabulary of size {vocab}")
            }
        }
    }
}

impl std::error::Error for SampleError {}
