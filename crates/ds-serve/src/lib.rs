//! The serving side of ds-rs: HTTP in, tokens to an [`ds_core::engine::Engine`], text out.
//!
//! One request runs through these parts:
//! 1. [`http`] reads it, [`api`] checks the fields and builds a [`chat::ChatInput`];
//! 2. [`picture`] decodes and resizes the pictures;
//! 3. a [`chat::Template`] ([`template_ds`]) turns the messages into prompt ids;
//! 4. the engine writes tokens; a [`chat::ReplyParser`] ([`parse_ds`]) splits their text into
//!    thinking, answer and tool calls; [`control`] watches thinking length, loops, stop strings and limits;
//! 5. [`api`] sends the pieces back, streamed or in one body.

pub mod api;
pub mod chat;
pub mod control;
pub mod family;
pub mod fake;
pub mod http;
mod messages;
pub mod metrics;
pub mod parse_ds;
pub mod picture;
pub mod template_ds;
