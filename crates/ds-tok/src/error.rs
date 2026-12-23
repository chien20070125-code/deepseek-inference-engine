use std::fmt;

/// Everything that can go wrong when building a [`crate::Tokenizer`] or decoding ids.
///
/// Building and decoding never panic on bad data: a malformed vocabulary, merge list or id is reported
/// through this type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokError {
    /// The pre-tokenizer name is not one of `joyai-llm`, `deepseek3`, `qwen35`, `qwen4`.
    UnknownPreTokenizer(String),
    /// Two vocabulary entries have the same text.
    DuplicateToken { first: u32, second: u32 },
    /// `token_types` is neither empty nor as long as the vocabulary.
    TypesLengthMismatch { tokens: usize, types: usize },
    /// A token text is not valid UTF-8.
    TokenNotUtf8 { id: u32 },
    /// The vocabulary has no single-byte token for this byte value.
    MissingByteToken(u8),
    /// A merge line is not exactly "left right" (one space).
    BadMerge { index: usize },
    /// A merge names a token that is not in the vocabulary.
    MergeOutsideVocab { index: usize },
    /// The concatenation of the two parts of a merge is not in the vocabulary.
    MergeResultMissing { index: usize },
    /// A merge given by ids refers to an id beyond the vocabulary.
    MergeIdOutOfRange { index: usize },
    /// A special id (bos / eos / pad) is beyond the vocabulary.
    SpecialIdOutOfRange { id: u32 },
    /// The vocabulary is larger than the 32-bit id space.
    VocabTooLarge,
    /// An id given to `decode` is beyond the vocabulary.
    BadTokenId(u32),
}

impl fmt::Display for TokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokError::UnknownPreTokenizer(n) => write!(f, "unknown pre-tokenizer {n:?}"),
            TokError::DuplicateToken { first, second } => {
                write!(f, "vocabulary entries {first} and {second} have the same text")
            }
            TokError::TypesLengthMismatch { tokens, types } => {
                write!(f, "{types} token types for {tokens} tokens")
            }
            TokError::TokenNotUtf8 { id } => write!(f, "token {id} is not valid UTF-8"),
            TokError::MissingByteToken(b) => write!(f, "no single-byte token for byte 0x{b:02X}"),
            TokError::BadMerge { index } => write!(f, "merge {index} is not a pair \"left right\""),
            TokError::MergeOutsideVocab { index } => {
                write!(f, "merge {index} names a token outside the vocabulary")
            }
            TokError::MergeResultMissing { index } => {
                write!(f, "merge {index} produces a token that is not in the vocabulary")
            }
            TokError::MergeIdOutOfRange { index } => write!(f, "merge {index} has an id out of range"),
            TokError::SpecialIdOutOfRange { id } => write!(f, "special token id {id} is out of range"),
            TokError::VocabTooLarge => write!(f, "vocabulary does not fit in 32-bit ids"),
            TokError::BadTokenId(id) => write!(f, "token id {id} is outside the vocabulary"),
        }
    }
}

impl std::error::Error for TokError {}
