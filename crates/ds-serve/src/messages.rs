//! `/v1/messages`: Anthropic's words for a request and a reply. A request becomes the chat request that says the same, so that everything
//! behind it (prompt, limits, pictures, tools) is shared with `/v1/chat/completions`; a reply becomes Anthropic's blocks and events.

use crate::api::{event_named, object_list, End, Fail, Logprobs, Words};
use crate::chat::{ApiError, Piece};
use ds_core::Json;
use std::collections::HashSet;

/// Kinds of a content part that are read as text (a part without a kind is one).
fn is_text(p: &Json) -> bool {
    p.as_obj().is_some() && matches!(p.get("type").map(Json::as_str), None | Some(None) | Some(Some("text" | "input_text")))
}

fn is_picture(p: &Json) -> bool {
    matches!(kind(p), Some("image" | "image_url" | "input_image"))
}

fn kind(p: &Json) -> Option<&str> {
    p.get("type").and_then(Json::as_str)
}

fn bad_content(at: &str) -> ApiError {
    ApiError::field("messages", format!("{at} must be a string or a list of content blocks"))
}

/// The text of a part; one of the kind "refusal" is read as its text.
fn text_of(p: &Json, at: &str) -> Result<Option<String>, ApiError> {
    let v = if kind(p) == Some("refusal") {
        p.get("refusal").filter(|v| !v.is_null())
    } else if is_text(p) {
        p.get("text")
    } else {
        return Ok(None);
    };
    match v {
        None => Ok(Some(String::new())),
        Some(Json::Str(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::field("messages", format!("{at}: a block's text must be a string"))),
    }
}

/// Content as the chat request has it: a string, or parts if there is a picture. Parts of a kind this server does not read are left out.
fn content(v: Option<&Json>, at: &str) -> Result<Json, ApiError> {
    let parts = match v {
        None | Some(Json::Null) => return Ok(Json::str("")),
        Some(s @ Json::Str(_)) => return Ok(s.clone()),
        Some(Json::Arr(a)) => a,
        Some(_) => return Err(bad_content(at)),
    };
    if !parts.iter().any(is_picture) {
        let texts = parts.iter().map(|p| text_of(p, at)).collect::<Result<Vec<_>, _>>()?;
        return Ok(Json::Str(texts.into_iter().flatten().collect()));
    }
    let mut out = Vec::new();
    for p in parts {
        if is_picture(p) {
            out.push(p.clone());
        } else if let Some(t) = text_of(p, at)?.filter(|_| p.get("text").is_some() || kind(p) == Some("refusal")) {
            out.push(Json::obj([("type", Json::str("text")), ("text", Json::Str(t))]));
        }
    }
    Ok(Json::Arr(out))
}

/// Claude Code starts its system prompt with a stamp that changes with every request (`x-anthropic-billing-header: cc_version=2.1.170.bf4;
/// ..; cch=b145e;`). Unchanged, it would make every prompt a new one from there on. As the Strata server does, both numbers become f's.
fn pin_stamp(system: String) -> String {
    const HEADER: &str = "x-anthropic-billing-header:";
    if !system.starts_with(HEADER) {
        return system;
    }
    let mut s = system;
    let pin = |s: &mut String, at: std::ops::Range<usize>| {
        let n = s[at.clone()].chars().count();
        s.replace_range(at, &"f".repeat(n));
    };
    let end = |s: &str, from: usize| s[from..].find(';').map(|n| from + n);
    if let Some(v) = s[HEADER.len()..].find("cch=").map(|n| HEADER.len() + n + 4).filter(|&v| v <= 164) {
        if let Some(e) = end(&s, v).filter(|&e| e > v && s[v..e].chars().count() <= 16) {
            pin(&mut s, v..e);
        }
    }
    if let Some(v) = s.find("cc_version=").map(|n| n + 11).filter(|&v| v <= 171) {
        if let Some(e) = end(&s, v).filter(|&e| e > v && s[v..e].chars().count() <= 64) {
            // the fourth part of the version and what follows it
            if let Some(dot) = s[v..e].match_indices('.').nth(2).map(|x| v + x.0 + 1) {
                pin(&mut s, dot..e);
            }
        }
    }
    s
}

/// The chat request, and the tools the model may call though the prompt does not list them.
pub(crate) struct Chat {
    pub req: Json,
    pub deferred: Vec<Json>,
}

fn truthy_str(v: Option<&Json>) -> bool {
    match v {
        None | Some(Json::Null) => false,
        Some(Json::Str(s)) => !s.is_empty(),
        Some(Json::Arr(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

/// The tools, listed and deferred ones apart, as chat tools.
fn tools(req: &Json) -> Result<(Vec<Json>, Vec<Json>), ApiError> {
    let shape = "{\"name\": ..., \"input_schema\": {...}}";
    if !truthy_str(req.get("tools")) {
        return Ok((Vec::new(), Vec::new()));
    }
    let list = object_list(req.get("tools"), "tools").map_err(|_| ApiError::field("tools", format!("tools must be a list of tool objects, each {shape}")))?;
    let (mut listed, mut deferred) = (Vec::new(), Vec::new());
    for (i, t) in list.iter().enumerate() {
        let name = t.get("name").and_then(Json::as_str).filter(|n| !n.is_empty());
        let name = name.ok_or_else(|| ApiError::field("tools", format!("tools[{i}] has no name: each tool must be {shape}")))?;
        let schema = t.given("input_schema");
        if schema.is_some_and(|s| s.as_obj().is_none()) {
            let message = format!("tools[{i}] ({name}): \"input_schema\" must be an object (the JSON schema of its parameters)");
            return Err(ApiError::field("tools", message));
        }
        let function = Json::obj([
            ("name", Json::str(name)),
            ("description", t.get("description").cloned().unwrap_or_else(|| Json::str(""))),
            ("parameters", schema.cloned().unwrap_or_else(|| Json::Obj(Vec::new()))),
        ]);
        let mut tool = Json::obj([("type", Json::str("function")), ("function", function)]);
        let late = match t.get("defer_loading") {
            Some(Json::Bool(b)) => *b,
            v => truthy_str(v),
        };
        if late {
            tool.set("defer_loading", Json::Bool(true));
            deferred.push(tool);
        } else {
            listed.push(tool);
        }
    }
    Ok((listed, deferred))
}

/// A tool result whose `tool_reference` blocks (what a search for tools found) are the definitions of those tools: the model sees a deferred
/// tool where the conversation loaded it, and the start of the prompt stays the same.
fn with_references(content: Option<&Json>, deferred: &[Json]) -> Option<Json> {
    let Some(Json::Arr(parts)) = content else { return content.cloned() };
    let tool = |p: &Json| {
        let name = p.get("tool_name").and_then(Json::as_str).filter(|_| kind(p) == Some("tool_reference"))?;
        deferred.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Json::as_str) == Some(name))
    };
    let part = |p: &Json| match tool(p) {
        Some(f) => {
            let text = format!("<tools>\n{}\n</tools>", f.dump(ds_core::json::Style::Python));
            Json::obj([("type", Json::str("text")), ("text", Json::Str(text))])
        }
        None => p.clone(),
    };
    Some(Json::Arr(parts.iter().map(part).collect()))
}

/// The messages of one turn: its tool results first, each a message of its own.
fn turn(m: &Json, i: usize, deferred: &[Json], out: &mut Vec<Json>) -> Result<(), ApiError> {
    let at = format!("messages[{i}].content");
    let role = m.get("role").cloned().ok_or_else(|| ApiError::field("messages", format!("messages[{i}] has no role")))?;
    let blocks = match m.get("content") {
        None | Some(Json::Null) => return Ok(()),
        Some(s @ Json::Str(_)) => {
            out.push(Json::obj([("role", role), ("content", s.clone())]));
            return Ok(());
        }
        Some(Json::Arr(a)) => a,
        Some(_) => return Err(bad_content(&at)),
    };
    let (mut parts, mut thinking, mut calls) = (Vec::new(), None::<String>, Vec::new());
    for (j, b) in blocks.iter().enumerate() {
        b.as_obj().ok_or_else(|| bad_content(&at))?;
        match kind(b) {
            Some("thinking") => {
                let text = b.get("thinking").map_or(Some(""), Json::as_str).ok_or_else(|| bad_content(&at))?;
                *thinking.get_or_insert_default() += text;
            }
            Some("tool_use") => {
                let f = [("name", b.get("name").cloned().unwrap_or(Json::Null)), ("arguments", b.get("input").cloned().unwrap_or(Json::Null))];
                calls.push(Json::obj([("function", Json::obj(f))]));
            }
            Some("tool_result") => {
                let c = with_references(b.get("content"), deferred);
                out.push(Json::obj([("role", Json::str("tool")), ("content", content(c.as_ref(), &format!("{at}[{j}].content"))?)]));
            }
            Some("text" | "refusal") => parts.push(b.clone()),
            _ if is_picture(b) => parts.push(b.clone()),
            // another server's hidden reasoning, a document, a search result: not read here
            _ => {}
        }
    }
    if !parts.is_empty() || !calls.is_empty() || thinking.is_some() {
        let mut o = vec![("role", role), ("content", content(Some(&Json::Arr(parts)), &at)?)];
        o.extend(thinking.map(|t| ("reasoning_content", Json::Str(t))));
        if !calls.is_empty() {
            o.push(("tool_calls", Json::Arr(calls)));
        }
        out.push(Json::obj(o));
    }
    Ok(())
}

/// How much it may think, as the fields of a chat request.
fn thinking(req: &Json, out: &mut Json) {
    let t = req.get("thinking").filter(|t| t.as_obj().is_some());
    let off = t.is_some_and(|t| kind(t) == Some("disabled"));
    let budget = t.filter(|_| !off).and_then(|t| t.get("budget_tokens"));
    if let Some(n) = budget.and_then(Json::as_i64).filter(|&n| n > 0 && req.given("reasoning_budget_tokens").is_none()) {
        out.set("reasoning_budget_tokens", Json::int(n));
    }
    let effort = req.get("output_config").and_then(|c| c.get("effort")).filter(|e| truthy_str(Some(e)));
    let level = match (off, effort, budget.and_then(Json::as_f64)) {
        (true, ..) => Json::str("none"),
        (_, Some(e), _) => e.clone(),
        // a budget is also a level
        (.., Some(n)) if n != 0.0 => Json::str(if n < 2048.0 { "low" } else if n < 8192.0 { "medium" } else { "high" }),
        _ => return,
    };
    out.set("reasoning_effort", level);
}

/// The chat request that says what `req` says.
pub(crate) fn to_chat(req: &Json) -> Result<Chat, ApiError> {
    let (listed, deferred) = tools(req)?;
    let mut messages = Vec::new();
    if truthy_str(req.get("system")) {
        let Json::Str(s) = content(req.get("system").filter(|s| !matches!(s, Json::Arr(a) if a.iter().any(is_picture))), "system")? else {
            return Err(ApiError::field("system", "system must be a string or a list of text blocks"));
        };
        messages.push(Json::obj([("role", Json::str("system")), ("content", Json::Str(pin_stamp(s)))]));
    }
    for (i, m) in object_list(req.get("messages"), "messages")?.iter().enumerate() {
        turn(m, i, &deferred, &mut messages)?;
    }
    // what means something else in a chat request, or nothing here
    const APART: [&str; 13] = [
        "system", "messages", "tools", "thinking", "output_config", "metadata", "reasoning_effort", "reasoning", "chat_template_kwargs", "logprobs",
        "top_logprobs", "response_format", "return_progress",
    ];
    let same = req.as_obj().unwrap_or(&[]).iter().filter(|(k, _)| !APART.contains(&k.as_str()));
    let mut out = Json::Obj(same.cloned().collect());
    out.set("messages", Json::Arr(messages));
    if !listed.is_empty() {
        out.set("tools", Json::Arr(listed));
    }
    thinking(req, &mut out);
    Ok(Chat { req: out, deferred })
}

/// A request that does not fit, in the words that clients look for: Claude Code shortens the conversation when it reads "prompt is too long".
pub(crate) fn too_long(prompt: usize, max_tokens: i64, context: u32, slack: u32, why: &str) -> ApiError {
    let most = context as i64 - slack as i64 - 1;
    ApiError::bad(if max_tokens <= 0 || prompt as i64 > most {
        format!("prompt is too long: {prompt} tokens > {most} maximum; {why}")
    } else {
        format!("input length and `max_tokens` exceed context limit: {prompt} + {max_tokens} > {}; {why}", context as i64 - slack as i64)
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Open {
    Thinking,
    Text,
    Call,
}

enum Block {
    Thinking(String),
    Text(String),
    /// Id, name, input as it was written.
    Call(String, String, String),
}

/// A reply in Anthropic's words.
pub(crate) struct Messages {
    id: String,
    model: String,
    prompt: u32,
    /// Number of the block that is written now.
    index: i64,
    open: Option<Open>,
    /// Calls that were begun, and those that came to their end.
    begun: HashSet<u32>,
    ended: HashSet<u32>,
    blocks: Vec<Block>,
}

impl Messages {
    pub fn new(id: String, model: String, prompt: u32) -> Messages {
        Messages { id, model, prompt, index: -1, open: None, begun: HashSet::new(), ended: HashSet::new(), blocks: Vec::new() }
    }

    fn message(&self, content: Vec<Json>, stop: [Json; 2], usage: Json) -> Json {
        let [reason, sequence] = stop;
        Json::obj([
            ("id", Json::str(self.id.clone())),
            ("type", Json::str("message")),
            ("role", Json::str("assistant")),
            ("model", Json::str(self.model.clone())),
            ("content", Json::Arr(content)),
            ("stop_reason", reason),
            ("stop_sequence", sequence),
            ("usage", usage),
        ])
    }

    /// `stop_reason` and `stop_sequence`.
    fn stop(&self, end: &End) -> [Json; 2] {
        let whole = !self.begun.is_empty() && self.begun.is_subset(&self.ended);
        let reason = match end.stop {
            Some(_) => "stop_sequence",
            None if end.finish == "length" => "max_tokens",
            None if whole => "tool_use",
            None => "end_turn",
        };
        [Json::str(reason), end.stop.map_or(Json::Null, Json::str)]
    }

    /// What was read now stays for the next request, which Anthropic calls a cache write. `input_tokens` keeps the last token: with 0
    /// Claude Code counts the prompt twice.
    fn usage(&self, end: &End) -> Json {
        let reused = end.stats.reused.min(self.prompt.saturating_sub(1));
        let n = |v: u32| Json::uint(v as u64);
        Json::obj([
            ("input_tokens", n(1)),
            ("cache_creation_input_tokens", n((self.prompt - reused).saturating_sub(1))),
            ("cache_read_input_tokens", n(reused)),
            ("output_tokens", n(end.written)),
        ])
    }

    fn close(&mut self, out: &mut Vec<u8>) {
        if self.open.take().is_some() {
            out.extend(self.event("content_block_stop", []));
        }
    }

    /// An event about the block that is written now.
    fn event<const N: usize>(&self, name: &str, more: [(&str, Json); N]) -> Vec<u8> {
        let head = [("type", Json::str(name)), ("index", Json::int(self.index))];
        event_named(name, &Json::obj(head.into_iter().chain(more)))
    }

    fn start(&mut self, open: Open, block: Json, out: &mut Vec<u8>) {
        self.close(out);
        self.index += 1;
        self.open = Some(open);
        out.extend(self.event("content_block_start", [("content_block", block)]));
    }

    fn delta(&self, kind: &str, key: &str, text: String, out: &mut Vec<u8>) {
        out.extend(self.event("content_block_delta", [("delta", Json::obj([("type", Json::str(kind)), (key, Json::Str(text))]))]));
    }
}

impl Words for Messages {
    fn begin(&mut self) -> Vec<u8> {
        let usage = Json::obj([("input_tokens", Json::uint(self.prompt as u64)), ("output_tokens", Json::int(0))]);
        let message = self.message(Vec::new(), [Json::Null, Json::Null], usage);
        event_named("message_start", &Json::obj([("type", Json::str("message_start")), ("message", message)]))
    }

    fn events(&mut self, pieces: Vec<Piece>, _: Option<&mut Logprobs>) -> Vec<u8> {
        let mut out = Vec::new();
        let empty = |k: &'static str| Json::obj([("type", Json::str(k)), (k, Json::str(""))]);
        for piece in pieces {
            match piece {
                Piece::Thinking(t) | Piece::Text(t) if t.is_empty() => {}
                Piece::Thinking(t) => {
                    if self.open != Some(Open::Thinking) {
                        let mut block = empty("thinking");
                        block.set("signature", Json::str(""));
                        self.start(Open::Thinking, block, &mut out);
                    }
                    self.delta("thinking_delta", "thinking", t, &mut out);
                }
                Piece::Text(t) => {
                    if self.open != Some(Open::Text) {
                        self.start(Open::Text, empty("text"), &mut out);
                    }
                    self.delta("text_delta", "text", t, &mut out);
                }
                Piece::CallStart { index, id, name } => {
                    self.begun.insert(index);
                    let input = ("input", Json::Obj(Vec::new()));
                    let block = Json::obj([("type", Json::str("tool_use")), ("id", Json::Str(id)), ("name", Json::Str(name)), input]);
                    self.start(Open::Call, block, &mut out);
                }
                Piece::CallArgs { json, .. } => self.delta("input_json_delta", "partial_json", json, &mut out),
                Piece::CallEnd { index } => {
                    self.ended.insert(index);
                }
            }
        }
        out
    }

    fn end(&mut self, end: &End) -> Vec<u8> {
        let mut out = Vec::new();
        self.close(&mut out);
        let [reason, sequence] = self.stop(end);
        let delta = Json::obj([("stop_reason", reason), ("stop_sequence", sequence)]);
        let last = Json::obj([("type", Json::str("message_delta")), ("delta", delta), ("usage", self.usage(end))]);
        out.extend(event_named("message_delta", &last));
        out.extend(event_named("message_stop", &Json::obj([("type", Json::str("message_stop"))])));
        out
    }

    fn fail(&mut self, message: &str) -> Vec<u8> {
        event_named("error", &error("api_error", message))
    }

    fn add(&mut self, pieces: Vec<Piece>, _: Option<&mut Logprobs>) {
        for piece in pieces {
            match (piece, self.blocks.last_mut()) {
                (Piece::Thinking(t) | Piece::Text(t), _) if t.is_empty() => {}
                (Piece::Thinking(t), Some(Block::Thinking(s))) | (Piece::Text(t), Some(Block::Text(s))) => *s += &t,
                (Piece::Thinking(t), _) => self.blocks.push(Block::Thinking(t)),
                (Piece::Text(t), _) => self.blocks.push(Block::Text(t)),
                (Piece::CallStart { index, id, name }, _) => {
                    self.begun.insert(index);
                    self.blocks.push(Block::Call(id, name, String::new()));
                }
                (Piece::CallArgs { json, .. }, Some(Block::Call(.., s))) => *s += &json,
                (Piece::CallArgs { .. }, _) => {}
                (Piece::CallEnd { index }, _) => {
                    self.ended.insert(index);
                }
            }
        }
    }

    fn whole(&mut self, end: &End) -> Json {
        // a call the output ended inside has no input to give
        let input = |s: &str| if s.is_empty() { Some(Json::Obj(Vec::new())) } else { Json::parse(s).ok() };
        let mut blocks: Vec<(Block, Option<Json>)> = Vec::new();
        for b in std::mem::take(&mut self.blocks) {
            match &b {
                Block::Call(.., s) => match input(s) {
                    Some(v) => blocks.push((b, Some(v))),
                    None => continue,
                },
                _ => blocks.push((b, None)),
            }
        }
        // a turn that never closed its thinking: the text is the answer, not also the thinking
        let twice = |w: &[(Block, Option<Json>)]| matches!((&w[0].0, &w[1].0), (Block::Thinking(a), Block::Text(b)) if a.trim() == b.trim());
        if let Some(i) = blocks.windows(2).position(twice) {
            blocks.remove(i);
        }
        let json = |(b, input): (Block, Option<Json>)| match b {
            Block::Thinking(t) => Json::obj([("type", Json::str("thinking")), ("thinking", Json::Str(t)), ("signature", Json::str(""))]),
            Block::Text(t) => Json::obj([("type", Json::str("text")), ("text", Json::Str(t))]),
            Block::Call(id, name, _) => {
                Json::obj([("type", Json::str("tool_use")), ("id", Json::Str(id)), ("name", Json::Str(name)), ("input", input.unwrap_or(Json::Null))])
            }
        };
        self.message(blocks.into_iter().map(json).collect(), self.stop(end), self.usage(end))
    }

    fn refusal(&self, f: &Fail) -> Json {
        refusal(f)
    }
}

fn error(kind: &str, message: &str) -> Json {
    let e = Json::obj([("type", Json::str(kind)), ("message", Json::str(message))]);
    Json::obj([("type", Json::str("error")), ("error", e)])
}

/// The body of a request that is refused.
pub(crate) fn refusal(f: &Fail) -> Json {
    let kind = match (f.err.status, f.err.kind) {
        (429, _) => "rate_limit_error",
        (503, _) => "overloaded_error",
        (s, _) if s >= 500 => "api_error",
        (_, k) => k,
    };
    error(kind, &f.err.message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_are_pinned() {
        let s = |t: &str| pin_stamp(t.to_string());
        let stamp = "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e;";
        assert_eq!(s(&format!("{stamp}\nYou are")), "x-anthropic-billing-header: cc_version=2.1.170.fff; cc_entrypoint=sdk-cli; cch=fffff;\nYou are");
        // not a stamp, not at the start, too far, too long, without an end
        for t in ["cch=1234;", " x-anthropic-billing-header: cch=1;", "x-anthropic-billing-header: cc_version=2.1.170;", "x-anthropic-billing-header: cch=b14"] {
            assert_eq!(s(t), t);
        }
        for t in [format!("x-anthropic-billing-header: {} cch=1;", "a".repeat(150)), format!("x-anthropic-billing-header: cch={};", "1".repeat(17))] {
            assert_eq!(s(&t), t);
        }
        // letters of more than one byte beside it
        assert_eq!(s("x-anthropic-billing-header: 記憶 cch=記憶;"), "x-anthropic-billing-header: 記憶 cch=ff;");
    }

    #[test]
    fn what_a_client_reads_when_it_is_too_long() {
        assert!(too_long(1000, 0, 900, 8, "w").message.starts_with("prompt is too long: 1000 tokens > 891 maximum; "));
        assert!(too_long(1000, 500, 900, 8, "w").message.starts_with("prompt is too long: 1000 tokens > 891 maximum; "));
        assert!(too_long(700, 500, 900, 8, "w").message.starts_with("input length and `max_tokens` exceed context limit: 700 + 500 > 892; "));
    }
}
