//! What the parts of the serving side hand to each other. Changing anything here touches every part.

use ds_core::engine::PromptUnit;
use ds_core::Json;
use ds_tok::Tokenizer;
use std::fmt;

/// An error the client gets as `{"error": {"message", "type", "param", "code"}}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status.
    pub status: u16,
    /// OpenAI's `type`, for example `invalid_request_error`.
    pub kind: &'static str,
    pub message: String,
    pub param: Option<String>,
}

impl ApiError {
    /// 400 `invalid_request_error`.
    pub fn bad(message: impl Into<String>) -> ApiError {
        ApiError { status: 400, kind: "invalid_request_error", message: message.into(), param: None }
    }

    /// 400 `invalid_request_error` about one field.
    pub fn field(param: &str, message: impl Into<String>) -> ApiError {
        ApiError { param: Some(param.to_string()), ..ApiError::bad(message) }
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}: {}", self.status, self.kind, self.message)
    }
}

impl std::error::Error for ApiError {}

/// How much the model may think: the levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// No thinking block.
    Off,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

/// A chat request after the field checks.
#[derive(Clone, Debug)]
pub struct ChatInput {
    /// OpenAI messages, objects with `role` and `content` (string or parts), `tool_calls`, `tool_call_id`, ...
    pub messages: Vec<Json>,
    /// OpenAI tools (`{"type": "function", "function": {...}}`), in the client's order.
    pub tools: Vec<Json>,
    /// OpenAI `tool_choice`; `None` when the request has none.
    pub tool_choice: Option<Json>,
    /// `None` when the request does not say.
    pub effort: Option<Effort>,
    /// Prompt positions of every picture, in the order the pictures appear in `messages`.
    pub picture_spans: Vec<u32>,
}

/// A prompt ready for the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    pub units: Vec<PromptUnit>,
    /// The reply starts inside a thinking block.
    pub in_thinking: bool,
}

/// A piece of the reply, in the order the client gets it.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Thinking(String),
    Text(String),
    /// Tool call number `index` of this reply opens.
    CallStart { index: u32, id: String, name: String },
    /// More of its arguments, as JSON text; the parts joined are one JSON object.
    CallArgs { index: u32, json: String },
    CallEnd { index: u32 },
}

/// Splits the reply's text into [`Piece`]s while it is being written.
pub trait ReplyParser: Send {
    /// `text` = what the newest token added (may be empty while a character is incomplete).
    fn push(&mut self, text: &str) -> Vec<Piece>;
    /// The reply has ended: whatever was held back comes out.
    fn finish(&mut self) -> Vec<Piece>;
    fn in_thinking(&self) -> bool;
    /// At least one complete tool call has come out.
    fn has_calls(&self) -> bool;
}

/// One model family's chat format.
pub trait Template: Send + Sync {
    fn encode(&self, tok: &Tokenizer, chat: &ChatInput) -> Result<Prompt, ApiError>;
    fn parser(&self, chat: &ChatInput, in_thinking: bool) -> Box<dyn ReplyParser>;
    /// Ids that end a reply.
    fn stop_ids(&self, tok: &Tokenizer) -> Vec<u32>;
    /// Ids that close a thinking block from outside (budget used up, a loop), as the model would write them.
    fn close_thinking(&self, tok: &Tokenizer) -> Vec<u32>;
}
