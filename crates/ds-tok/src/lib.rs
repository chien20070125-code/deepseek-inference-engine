//! `ds-tok`: a byte-level BPE tokenizer that reproduces the token ids of the reference engines for the
//! DeepSeek V4.1 Flash (`joyai-llm`), Qwen3.8 Flash Next (`qwen35`) and Qwen4-35B-A3B (`qwen4`) vocabularies.
//!
//! The crate has no dependencies and does not know the GGUF format: [`Tokenizer::new`] takes plain data
//! (token texts, token types, merge lines, a [`TokenizerConfig`]).
//!
//! ```
//! use ds_tok::{byte_to_char, Tokenizer, TokenizerConfig};
//! // a vocabulary with only the 256 byte tokens: every byte is one token
//! let tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
//! let tok = Tokenizer::new::<_, &str>(&tokens, &[], &[], &TokenizerConfig::new("qwen35")).unwrap();
//! let ids = tok.encode("hi", false);
//! assert_eq!(tok.decode(&ids).unwrap(), b"hi");
//! ```
//!
//! # Pre-tokenizers
//!
//! The two splitting rules ([`PreTokenizer`]) are hand-written; the Unicode classes (`\p{L}`, `\p{M}`, `\p{N}`,
//! `\p{P}`, `\p{S}`, `\s`) are a generated table (`tools/gen_unicode.py`, taken from the Python `regex` package
//! the reference runs on), so there is no dependency.

mod charclass;
mod error;
mod pretok;
mod tokenizer;
mod unicode_tables;
mod util;

pub use error::TokError;
pub use pretok::{pieces, PreTokenizer};
pub use tokenizer::{
    byte_to_char, char_to_byte, StreamDecoder, Tokenizer, TokenizerConfig, TYPE_CONTROL, TYPE_NORMAL,
    TYPE_UNUSED, TYPE_USER_DEFINED,
};
