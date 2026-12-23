//! The model family the server runs: what [`crate::api`] needs of it beyond [`Template`].

use crate::chat::{ChatInput, Effort, Piece, ReplyParser, Template};
use crate::control::Rules;
use crate::template_ds::{self, DeepSeek, Opened};
use ds_core::Json;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// DeepSeek V4.1 Flash.
    DeepSeek,
}

/// A [`ReplyParser`] as the server drives it: it also knows a reply that was cut, and where a call can be opened.
pub(crate) trait Splitter: ReplyParser {
    /// The end of a reply that did not stop by itself: calls written inside the thinking stay thinking.
    fn finish_cut(&mut self) -> Vec<Piece> {
        self.finish()
    }
    /// In the answer with nothing held back.
    fn at_call_point(&self) -> bool {
        false
    }
    /// See [`crate::control::Seen`]; `None` = the parser cannot say.
    fn holds(&self) -> Option<(bool, bool, bool)> {
        None
    }
}

impl Splitter for Opened {
    fn finish_cut(&mut self) -> Vec<Piece> {
        Opened::finish_cut(self)
    }
    fn at_call_point(&self) -> bool {
        Opened::at_call_point(self)
    }
    fn holds(&self) -> Option<(bool, bool, bool)> {
        Some(Opened::holds(self))
    }
}

impl Family {
    pub fn template(self) -> Box<dyn Template> {
        let default_effort = Effort::High;
        match self {
            Family::DeepSeek => Box::new(DeepSeek { default_effort }),
        }
    }

    pub(crate) fn reply(self, chat: &ChatInput, in_thinking: bool) -> Box<dyn Splitter> {
        match self {
            Family::DeepSeek => Box::new(Opened::new(chat, in_thinking)),
        }
    }

    /// The text that opens the call `tool_choice` demands; `None`: the model decides.
    pub(crate) fn forced_opening(self, chat: &ChatInput) -> Option<String> {
        match self {
            Family::DeepSeek => template_ds::forced_opening(chat),
        }
    }

    /// What closes the thinking from outside, as text.
    pub(crate) fn wrap_up(self) -> &'static str {
        match self {
            Family::DeepSeek => template_ds::WRAP_UP,
        }
    }

    /// The limits of a request that names none.
    pub(crate) fn rules(self) -> Rules {
        match self {
            Family::DeepSeek => Rules::default(),
        }
    }

    /// The model card's sampling, for the fields that neither the request nor the config names.
    pub(crate) fn card(self, _thinking: bool) -> Vec<(&'static str, Json)> {
        let f = Json::Float;
        match self {
            // Strata's engine keeps 64 candidates when nobody names top_k
            Family::DeepSeek => vec![("temperature", f(1.0)), ("top_p", f(1.0)), ("top_k", Json::int(64))],
        }
    }

    /// The request fields that name a thinking budget; the first one present wins.
    pub(crate) fn budget_fields(self) -> &'static [&'static str] {
        match self {
            Family::DeepSeek => &["reasoning_budget_tokens", "thinking_budget_tokens"],
        }
    }

    /// Pictures are prepared for this family.
    pub fn pictures(self) -> bool {
        self == Family::DeepSeek
    }
}
