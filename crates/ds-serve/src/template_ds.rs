//! The DeepSeek V4.1 chat format.
//!
//! The same prompt ids as the Strata server: its request conversion (`serve/frontend.py`), the pack's
//! `chat_template.jinja` written as plain code, and its tokenizing, where a special token's text inside a
//! message stays ordinary text.

use crate::chat::{ApiError, ChatInput, Effort, Piece, Prompt, ReplyParser, Template};
use crate::parse_ds::DsParser;
use ds_core::engine::PromptUnit;
use ds_core::json::{float_text, Style};
use ds_core::Json;
use ds_tok::Tokenizer;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Mutex;

pub struct DeepSeek {
    /// The level of a request that names none. `High` is what the Strata server renders then.
    pub default_effort: Effort,
}

/// What the Strata server writes to end a thinking block from outside (budget used up, repeated passages).
/// A forced call that follows it is tokenized in one string with it: `WRAP_UP` + [`forced_opening`].
pub const WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

impl DeepSeek {
    /// [`Template::encode`] for a request that names its level as a number (1..=100): the template writes the
    /// number itself. A request with thinking off takes none.
    pub fn encode_numbered(&self, tok: &Tokenizer, chat: &ChatInput, number: Option<u32>) -> Result<Prompt, ApiError> {
        let effort = chat.effort.unwrap_or(self.default_effort);
        // the Strata server's order: messages, tool results, tools, "not empty", tool_choice, template
        let mut pictures = 0;
        let mut messages = convert(&chat.messages, &mut pictures)?;
        order_tool_results(&mut messages);
        let mut tools = tool_list(&chat.tools)?;
        if messages.is_empty() {
            return Err(msg_error("messages must be a non-empty list: send at least one message"));
        }
        if choice_kind(chat.tool_choice.as_ref()).0 == Choice::None {
            tools.clear();
        }
        let force = forced(chat.tool_choice.as_ref(), &tools);

        let lits = Literals::new(tok);
        let changed = lits.mark_all(&mut messages, &mut tools);
        let budget = effort_number(effort).map(|level| number.unwrap_or(level));
        let (mut text, mut order) = (String::new(), Vec::new());
        render(&mut text, messages, &tools, budget, &mut order)?;
        let (text, plain) = if changed { lits.unmark(&text) } else { (text, Vec::new()) };

        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        lits.encode(tok, &text, &plain, &mut ids);
        if let (Some(f), None) = (force, budget) {
            tok.encode_into(&f, true, &mut ids);
        }
        let units = place_pictures(tok, ids, &order, pictures, &chat.picture_spans)?;
        Ok(Prompt { units, in_thinking: budget.is_some() })
    }
}

impl Template for DeepSeek {
    fn encode(&self, tok: &Tokenizer, chat: &ChatInput) -> Result<Prompt, ApiError> {
        self.encode_numbered(tok, chat, None)
    }

    fn parser(&self, chat: &ChatInput, in_thinking: bool) -> Box<dyn ReplyParser> {
        Box::new(Opened::new(chat, in_thinking))
    }

    fn stop_ids(&self, tok: &Tokenizer) -> Vec<u32> {
        vec![tok.eos_id().unwrap_or(1)]
    }

    fn close_thinking(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut ids = Vec::new();
        tok.encode_into(WRAP_UP, true, &mut ids);
        ids
    }
}

/// A parser that was fed the forced opening: what that gave comes out with the reply's first pieces.
pub(crate) struct Opened {
    parser: DsParser,
    held: Vec<Piece>,
}

impl Opened {
    pub(crate) fn new(chat: &ChatInput, in_thinking: bool) -> Opened {
        let mut parser = DsParser::new(chat, in_thinking);
        // without thinking the prompt ends with the demanded call's opening: the parser has to have seen it
        let held = forced_opening(chat).filter(|_| !in_thinking).map(|o| parser.push(&o)).unwrap_or_default();
        Opened { parser, held }
    }

    pub(crate) fn finish_cut(&mut self) -> Vec<Piece> {
        let new = self.parser.finish_cut();
        self.after(new)
    }

    pub(crate) fn holds(&self) -> (bool, bool, bool) {
        self.parser.holds()
    }

    pub(crate) fn at_call_point(&self) -> bool {
        self.parser.at_call_point()
    }

    fn after(&mut self, new: Vec<Piece>) -> Vec<Piece> {
        let mut out = std::mem::take(&mut self.held);
        out.extend(new);
        out
    }
}

impl ReplyParser for Opened {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        let new = self.parser.push(text);
        self.after(new)
    }

    fn finish(&mut self) -> Vec<Piece> {
        let new = self.parser.finish();
        self.after(new)
    }

    fn in_thinking(&self) -> bool {
        self.parser.in_thinking()
    }

    fn has_calls(&self) -> bool {
        self.parser.has_calls()
    }
}

/// The text that opens the call `tool_choice` demands, or `None` when the model decides. With thinking off
/// [`Template::encode`] has put it at the end of the prompt and [`Template::parser`] has been fed it; with
/// thinking on, the server writes it once the thinking is over and feeds the parser the same text.
pub fn forced_opening(chat: &ChatInput) -> Option<String> {
    // a tool the prompt does not list (see `messages.rs`) cannot be meant
    let listed = chat.tools.iter().filter(|t| t.get("defer_loading").is_none());
    let tools: Vec<Json> = listed.map(|t| function_of(t).clone()).collect();
    forced(chat.tool_choice.as_ref(), &tools)
}

/// The number of the "Reasoning Effort" line; `None` = no thinking.
fn effort_number(e: Effort) -> Option<u32> {
    match e {
        Effort::Off => None,
        Effort::Low => Some(25),
        Effort::Medium => Some(50),
        Effort::High => Some(75),
        Effort::XHigh | Effort::Max => Some(100),
    }
}

// ------------------------------------------------------------------------------------- request conversion

struct Msg {
    /// `developer` already reads as `system`.
    role: Json,
    content: Content,
    /// Set only when the client's value is not empty.
    reasoning: Option<Json>,
    calls: Vec<Call>,
    /// `tool_call_id` of a tool result.
    result_of: Option<Json>,
}

enum Content {
    Text(String),
    /// A content list with at least one picture.
    Parts(Vec<Part>),
}

enum Part {
    Text(Json),
    /// Number of the picture, counted in the client's message order.
    Picture(u32),
}

struct Call {
    name: Json,
    /// Always an object.
    args: Json,
    id: Option<Json>,
}

fn msg_error(message: impl Into<String>) -> ApiError {
    ApiError::field("messages", message)
}

/// Python's truth value.
fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Int(t) => t != "0",
        Json::Float(f) => *f != 0.0,
        Json::Str(s) => !s.is_empty(),
        Json::Arr(a) => !a.is_empty(),
        Json::Obj(o) => !o.is_empty(),
    }
}

/// Python's `str.isspace`.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn part_type(p: &Json) -> Option<&str> {
    p.get("type").and_then(Json::as_str)
}

/// A part of `type` "text", "input_text" or none.
fn is_text_part(p: &Json) -> bool {
    p.given("type").is_none() || matches!(part_type(p), Some("text" | "input_text"))
}

fn is_picture_part(p: &Json) -> bool {
    matches!(part_type(p), Some("image_url" | "input_image" | "image"))
}

/// The text of content without pictures.
fn text_of(content: &Json) -> Result<String, ApiError> {
    match content {
        Json::Null | Json::Obj(_) => Ok(String::new()),
        Json::Str(s) => Ok(s.clone()),
        Json::Arr(parts) => {
            let mut out = String::new();
            for p in parts.iter().filter(|p| p.as_obj().is_some() && is_text_part(p)) {
                match p.get("text") {
                    None => {}
                    Some(Json::Str(s)) => out.push_str(s),
                    Some(_) => return Err(msg_error("a text part's text must be a string")),
                }
            }
            Ok(out)
        }
        _ => Err(msg_error("content must be a string or a list of parts")),
    }
}

fn convert_content(content: &Json, pictures_allowed: bool, pictures: &mut u32) -> Result<Content, ApiError> {
    let replaced;
    let mut content = content;
    if let Json::Arr(parts) = content {
        if parts.iter().any(|p| part_type(p) == Some("refusal")) {
            replaced = Json::arr(parts.iter().map(|p| {
                if part_type(p) != Some("refusal") {
                    return p.clone();
                }
                let text = p.get("refusal").filter(|v| truthy(v)).cloned().unwrap_or(Json::str(""));
                Json::obj([("type", Json::str("text")), ("text", text)])
            }));
            content = &replaced;
        }
    }
    let Some(parts) = content.as_arr().filter(|a| pictures_allowed && a.iter().any(is_picture_part)) else {
        return Ok(Content::Text(text_of(content)?));
    };
    let mut out = Vec::new();
    for p in parts.iter().filter(|p| p.as_obj().is_some()) {
        if is_picture_part(p) {
            let bad_source = p.get("source").is_some_and(|s| truthy(s) && s.as_obj().is_none());
            if part_type(p) == Some("image") && bad_source {
                return Err(msg_error("an image part's source must be an object"));
            }
            out.push(Part::Picture(*pictures));
            *pictures += 1;
        } else if is_text_part(p) {
            if let Some(t) = p.get("text") {
                out.push(Part::Text(t.clone()));
            }
        }
    }
    Ok(Content::Parts(out))
}

/// `json.loads`, which also reads `NaN` and `Infinity`.
fn loads(text: &str) -> Option<Json> {
    if let Ok(v) = Json::parse(text) {
        return Some(v);
    }
    if !text.contains("NaN") && !text.contains("Infinity") {
        return None;
    }
    const NAN: &str = "\u{0}NaN";
    let (mut out, mut rest, mut quoted) = (String::new(), text, false);
    while let Some(c) = rest.chars().next() {
        let mut n = c.len_utf8();
        if quoted {
            if c == '\\' {
                n += rest[1..].chars().next().map_or(0, char::len_utf8);
            }
            quoted = c != '"';
            out.push_str(&rest[..n]);
        } else if rest.starts_with("NaN") {
            if rest[3..].trim_start().starts_with(':') {
                return None; // not a key
            }
            out.push_str("\"\\u0000NaN\"");
            n = 3;
        } else if let Some((word, number)) = [("Infinity", " 1e999 "), ("-Infinity", " -1e999 ")].into_iter().find(|w| rest.starts_with(w.0)) {
            // the spaces keep it apart from digits around it: "1Infinity" is not JSON
            out.push_str(number);
            n = word.len();
        } else {
            quoted = c == '"';
            out.push(c);
        }
        rest = &rest[n..];
    }
    fn restore(v: &mut Json) {
        match v {
            Json::Str(s) if s == NAN => *v = Json::Float(f64::NAN),
            Json::Arr(a) => a.iter_mut().for_each(restore),
            Json::Obj(o) => o.iter_mut().for_each(|e| restore(&mut e.1)),
            _ => {}
        }
    }
    let mut v = Json::parse(&out).ok()?;
    restore(&mut v);
    Some(v)
}

/// A call's arguments from the history, as the object the template writes.
fn tool_arguments(raw: Option<&Json>) -> Json {
    let wrap = |s: String| Json::obj([("arguments", Json::Str(s))]);
    match raw {
        None | Some(Json::Null) => Json::Obj(Vec::new()),
        Some(Json::Str(s)) if s.chars().all(py_space) => Json::Obj(Vec::new()),
        Some(v @ Json::Obj(_)) => v.clone(),
        Some(Json::Str(s)) => match loads(s) {
            Some(v @ Json::Obj(_)) => v,
            _ => wrap(s.clone()),
        },
        Some(v) => wrap(v.dump(Style::Python)),
    }
}

/// `tool_calls`: a list of objects, or that list sent as a JSON string.
fn convert_calls(value: &Json) -> Result<Vec<Call>, ApiError> {
    let bad = || ApiError::field("tool_calls", "tool_calls must be a list of objects (each with a \"function\" object)");
    let decoded;
    let mut value = value;
    if let Json::Str(s) = value {
        decoded = loads(s).ok_or_else(bad)?;
        value = &decoded;
    }
    if value.is_null() {
        return Err(bad());
    }
    let list = value.as_arr().ok_or_else(bad)?;
    list.iter()
        .map(|c| {
            c.as_obj().ok_or_else(bad)?;
            let f = c.get("function").unwrap_or(c);
            f.as_obj().ok_or_else(bad)?;
            Ok(Call {
                name: f.get("name").cloned().unwrap_or(Json::Null),
                args: tool_arguments(f.get("arguments")),
                id: c.get("id").cloned(),
            })
        })
        .collect()
}

fn convert(messages: &[Json], pictures: &mut u32) -> Result<Vec<Msg>, ApiError> {
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        if m.as_obj().is_none() {
            return Err(msg_error("messages must be a list of objects"));
        }
        let mut role = m.get("role").cloned().unwrap_or(Json::Null);
        if role.as_str() == Some("developer") {
            role = Json::str("system");
        }
        let with_pictures = matches!(role.as_str(), Some("user" | "tool" | "assistant"));
        let content = convert_content(m.get("content").unwrap_or(&Json::Null), with_pictures, pictures)?;
        let result_of = if role.as_str() == Some("tool") { m.get("tool_call_id").cloned() } else { None };
        let reasoning = m.get("reasoning_content").filter(|v| truthy(v)).cloned();
        let calls = match m.get("tool_calls").filter(|v| truthy(v)) {
            Some(v) => convert_calls(v)?,
            None => Vec::new(),
        };
        // the template takes a system message only at the start; a later one becomes a user message in place
        if i > 0 && role.as_str() == Some("system") {
            role = Json::str("user");
        }
        out.push(Msg { role, content, reasoning, calls, result_of });
    }
    Ok(out)
}

/// A complete run of tool results with unambiguous ids goes back into the order of the calls.
fn order_tool_results(messages: &mut [Msg]) {
    let is_tool = |m: &Msg| m.role.as_str() == Some("tool");
    let mut i = 0;
    while i < messages.len() {
        if !is_tool(&messages[i]) {
            i += 1;
            continue;
        }
        let j = i + messages[i..].iter().take_while(|m| is_tool(m)).count();
        let (before, run) = messages.split_at_mut(i);
        let run = &mut run[..j - i];
        if let Some(prev) = before.last().filter(|p| p.role.as_str() == Some("assistant")) {
            fn id_of(v: &Option<Json>) -> Option<&str> {
                v.as_ref().and_then(Json::as_str).filter(|s| !s.is_empty())
            }
            let calls: Option<Vec<&str>> = prev.calls.iter().map(|c| id_of(&c.id)).collect();
            let rank: Option<HashMap<&str, usize>> =
                calls.map(|c| c.into_iter().enumerate().map(|(n, id)| (id, n)).collect());
            if let Some(rank) = rank.filter(|r| r.len() == prev.calls.len() && prev.calls.len() == run.len()) {
                let mut seen = vec![false; run.len()];
                let complete = run.iter().all(|m| {
                    id_of(&m.result_of).and_then(|id| rank.get(id)).is_some_and(|&n| !std::mem::replace(&mut seen[n], true))
                });
                if complete {
                    run.sort_by_key(|m| id_of(&m.result_of).map(|id| rank[id]));
                }
            }
        }
        i = j;
    }
}

/// The function object of a tool: under "function" for `{"type": "function", ...}`, else the tool itself.
fn function_of(t: &Json) -> &Json {
    match t.get("function") {
        Some(f) if part_type(t) == Some("function") => f,
        _ => t,
    }
}

/// The tool sets seen last and the order each first came in (the Strata server keeps 64).
static TOOL_ORDERS: Mutex<Vec<Vec<String>>> = Mutex::new(Vec::new());
const TOOL_ORDERS_MAX: usize = 64;

#[doc(hidden)]
pub fn forget_tool_orders() {
    TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Checks the tools and returns their function objects. The same set of names comes back in the order it was
/// first seen: clients reorder their tools between requests, which would move the whole prompt.
fn tool_list(tools: &[Json]) -> Result<Vec<Json>, ApiError> {
    let bad = |m: String| ApiError::field("tools", m);
    let mut names = Vec::with_capacity(tools.len());
    for (i, t) in tools.iter().enumerate() {
        if t.as_obj().is_none() {
            return Err(bad("tools must be a list of tool objects".into()));
        }
        let f = function_of(t);
        let Some(name) = f.get("name").and_then(Json::as_str).filter(|n| !n.is_empty()) else {
            return Err(bad(format!("tools[{i}] has no name")));
        };
        if f.given("parameters").is_some_and(|p| p.as_obj().is_none()) {
            return Err(bad(format!("tools[{i}] ({name}): \"parameters\" must be an object")));
        }
        names.push(name.to_string());
    }
    let mut out: Vec<Json> = tools.iter().map(|t| function_of(t).clone()).collect();
    let mut key = names.clone();
    key.sort_unstable();
    key.dedup();
    if tools.len() < 2 || key.len() != names.len() {
        return Ok(out);
    }
    let mut orders = TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner());
    let same = |o: &Vec<String>| o.len() == key.len() && o.iter().all(|n| key.binary_search(n).is_ok());
    match orders.iter().position(same) {
        None => {
            orders.push(names);
            if orders.len() > TOOL_ORDERS_MAX {
                orders.remove(0);
            }
        }
        Some(at) => {
            let order = orders.remove(at);
            let rank: HashMap<&str, usize> = order.iter().enumerate().map(|(n, s)| (s.as_str(), n)).collect();
            let mut ranked: Vec<(usize, Json)> = names.iter().map(|n| rank[n.as_str()]).zip(out).collect();
            ranked.sort_by_key(|e| e.0);
            out = ranked.into_iter().map(|e| e.1).collect();
            orders.push(order);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq)]
enum Choice {
    Auto,
    None,
    Required,
    Named,
}

/// What `tool_choice` asks for; a value the server does not know acts as "auto".
fn choice_kind(choice: Option<&Json>) -> (Choice, &str) {
    let mut kind = choice.and_then(Json::as_str);
    let object = choice.filter(|c| c.as_obj().is_some());
    if let Some(c) = object {
        kind = part_type(c);
        if matches!(kind, Some("function" | "tool")) {
            let inner = c.get("function").and_then(|f| f.get("name")).filter(|v| truthy(v));
            return match inner.or_else(|| c.get("name")).and_then(Json::as_str) {
                Some(n) if !n.is_empty() => (Choice::Named, n),
                _ => (Choice::Auto, ""),
            };
        }
    }
    match kind {
        Some("none") => (Choice::None, ""),
        Some("required") => (Choice::Required, ""),
        Some("any") if object.is_some() => (Choice::Required, ""),
        _ => (Choice::Auto, ""),
    }
}

/// `tools` = function objects.
fn forced(choice: Option<&Json>, tools: &[Json]) -> Option<String> {
    let names: Vec<&str> = tools.iter().filter_map(|t| t.get("name").and_then(Json::as_str)).collect();
    let (mut kind, mut name) = choice_kind(choice);
    if kind == Choice::Required && !names.is_empty() && names.iter().all(|n| *n == names[0]) {
        (kind, name) = (Choice::Named, names[0]);
    }
    const HEAD: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"";
    match kind {
        Choice::Required if !names.is_empty() => Some(HEAD.to_string()),
        Choice::Named if names.contains(&name) => Some(format!("{HEAD}{name}\">\n")),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ literals

/// Literals of other families the Strata server marks too, with their marks from U+F0E01 on.
const LITERAL_TAGS: [&str; 10] = [
    "<think>", "</think>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>", "</tool_call>",
    "<tool_call>", "<tool_response>", "</tool_response>",
];
const TAG_MARK0: u32 = 0xF0E01;
const CONTROL_MARK0: u32 = 0xF0E10;

/// The tokenizer's special literals. A control token's text is `<...>` with no bracket inside (all of
/// DeepSeek's are), so two can never overlap and one left-to-right scan finds them.
struct Literals<'a> {
    /// Type 4: matched with and without special parsing (`<think>`, `｜DSML｜`, ...).
    user: Vec<(&'a [u8], u32)>,
    control: HashMap<&'a [u8], u32>,
    mark: HashMap<&'a str, char>,
    text: HashMap<char, &'a str>,
    longest: usize,
}

impl<'a> Literals<'a> {
    fn new(tok: &'a Tokenizer) -> Literals<'a> {
        let mut l = Literals {
            user: Vec::new(),
            control: HashMap::new(),
            mark: HashMap::new(),
            text: HashMap::new(),
            longest: 0,
        };
        for (n, tag) in LITERAL_TAGS.iter().enumerate() {
            l.add_mark(tag, TAG_MARK0 + n as u32);
        }
        let mut next = CONTROL_MARK0;
        for id in 0..tok.vocab_size() as u32 {
            let kind = tok.token_type(id);
            if !matches!(kind, Some(3 | 4)) {
                continue;
            }
            let Some(bytes) = tok.token_bytes(id).filter(|b| !b.is_empty()) else { continue };
            l.longest = l.longest.max(bytes.len());
            if kind == Some(4) {
                l.user.push((bytes, id));
                continue;
            }
            l.control.insert(bytes, id);
            if let Ok(s) = std::str::from_utf8(bytes) {
                if !LITERAL_TAGS.contains(&s) {
                    l.add_mark(s, next);
                    next += 1;
                }
            }
        }
        l
    }

    fn add_mark(&mut self, literal: &'a str, mark: u32) {
        if let Some(c) = char::from_u32(mark) {
            self.mark.insert(literal, c);
            self.text.insert(c, literal);
            self.longest = self.longest.max(literal.len());
        }
    }

    /// Swaps every literal in `s` for its mark.
    fn mark(&self, s: &mut String, changed: &mut bool) {
        let (mut out, mut done, mut at) = (String::new(), 0, 0);
        while let Some(found) = s[at..].find('<') {
            let start = at + found;
            let window = &s.as_bytes()[start..s.len().min(start + self.longest)];
            let hit = window.iter().position(|&b| b == b'>').and_then(|end| {
                let end = start + end + 1;
                self.mark.get(&s[start..end]).map(|&c| (end, c))
            });
            match hit {
                Some((end, c)) => {
                    out.push_str(&s[done..start]);
                    out.push(c);
                    (done, at) = (end, end);
                }
                None => at = start + 1,
            }
        }
        if done > 0 {
            out.push_str(&s[done..]);
            *s = out;
            *changed = true;
        }
    }

    /// Every string value; keys stay as they are.
    fn mark_json(&self, v: &mut Json, changed: &mut bool) {
        match v {
            Json::Str(s) => self.mark(s, changed),
            Json::Arr(a) => a.iter_mut().for_each(|x| self.mark_json(x, changed)),
            Json::Obj(o) => o.iter_mut().for_each(|e| self.mark_json(&mut e.1, changed)),
            _ => {}
        }
    }

    /// Marks the literals in all message and tool text; whether there was one.
    fn mark_all(&self, messages: &mut [Msg], tools: &mut [Json]) -> bool {
        let mut changed = false;
        for m in messages {
            let assistant = m.role.as_str() == Some("assistant");
            match &mut m.content {
                Content::Text(s) => match inline_think(s).filter(|_| assistant) {
                    // an assistant turn that opens with an inline <think>...</think> keeps that one pair
                    Some((open, close)) => {
                        let mut thought = s[open..close].to_string();
                        let mut rest = s[close + "</think>".len()..].to_string();
                        self.mark(&mut thought, &mut changed);
                        self.mark(&mut rest, &mut changed);
                        *s = format!("{}{thought}</think>{rest}", &s[..open]);
                        changed = true;
                    }
                    None => self.mark(s, &mut changed),
                },
                Content::Parts(parts) => {
                    for p in parts {
                        if let Part::Text(t) = p {
                            self.mark_json(t, &mut changed);
                        }
                    }
                }
            }
            if let Some(r) = &mut m.reasoning {
                self.mark_json(r, &mut changed);
            }
            for c in &mut m.calls {
                self.mark_json(&mut c.name, &mut changed);
                self.mark_json(&mut c.args, &mut changed);
            }
        }
        for t in tools {
            self.mark_json(t, &mut changed);
        }
        changed
    }

    /// The marks back to their literals, and where those stand: they are to be read as ordinary text.
    fn unmark(&self, marked: &str) -> (String, Vec<(usize, usize)>) {
        let (mut out, mut spans, mut done) = (String::with_capacity(marked.len()), Vec::new(), 0);
        for (i, c) in marked.char_indices() {
            if c < '\u{F0E01}' {
                continue;
            }
            if let Some(t) = self.text.get(&c) {
                out.push_str(&marked[done..i]);
                spans.push((out.len(), out.len() + t.len()));
                out.push_str(t);
                done = i + c.len_utf8();
            }
        }
        out.push_str(&marked[done..]);
        (out, spans)
    }

    /// The special literal that starts at `at`: its length and id.
    fn at(&self, text: &[u8], at: usize) -> Option<(usize, u32)> {
        let rest = &text[at..];
        let mut best: Option<(usize, u32)> = None;
        for &(lit, id) in &self.user {
            if rest.starts_with(lit) && best.map_or(true, |(n, _)| lit.len() > n) {
                best = Some((lit.len(), id));
            }
        }
        if rest[0] == b'<' {
            if let Some(end) = rest.iter().take(self.longest).position(|&b| b == b'>') {
                if let Some(&id) = self.control.get(&rest[..end + 1]) {
                    if best.map_or(true, |(n, _)| end + 1 > n) {
                        best = Some((end + 1, id));
                    }
                }
            }
        }
        best
    }

    /// Tokenizes the prompt with special tokens, except those that start inside a `plain` span.
    fn encode(&self, tok: &Tokenizer, text: &str, plain: &[(usize, usize)], out: &mut Vec<u32>) {
        let b = text.as_bytes();
        let mut first = [false; 256];
        first[b'<' as usize] = true;
        for (lit, _) in &self.user {
            first[lit[0] as usize] = true;
        }
        let (mut at, mut done, mut span) = (0, 0, 0);
        while at < b.len() {
            let Some((len, id)) = first[b[at] as usize].then(|| self.at(b, at)).flatten() else {
                at += 1;
                continue;
            };
            while span < plain.len() && plain[span].1 <= at {
                span += 1;
            }
            if plain.get(span).is_none_or(|&(start, _)| at < start) {
                self.encode_text(tok, text, done, at, plain, out);
                out.push(id);
                done = at + len;
            }
            at += len;
        }
        self.encode_text(tok, text, done, b.len(), plain, out);
    }

    /// Ordinary text. `ds-tok` always reads `<think>` and `</think>` as tokens, so a plain one is cut before its
    /// `>`: a pre-tokenizer piece ends there anyway, so the ids are those of the uncut text.
    fn encode_text(&self, tok: &Tokenizer, text: &str, from: usize, to: usize, plain: &[(usize, usize)], out: &mut Vec<u32>) {
        let mut from = from;
        let first = plain.partition_point(|&(start, _)| start < from);
        for &(start, end) in plain[first..].iter().take_while(|&&(start, _)| start < to) {
            if self.user.iter().any(|&(lit, _)| lit == &text.as_bytes()[start..end]) {
                tok.encode_into(&text[from..end - 1], false, out);
                from = end - 1;
            }
        }
        tok.encode_into(&text[from..to], false, out);
    }
}

/// Where the thought of an inline `<think>...</think>` block starts and ends, when the text opens with one.
fn inline_think(s: &str) -> Option<(usize, usize)> {
    if !s.trim_start_matches(py_space).starts_with("<think>") {
        return None;
    }
    let open = s.find("<think>")? + "<think>".len();
    Some((open, s.find("</think>")?))
}

// ------------------------------------------------------------------------------------------------ template

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const REMINDER: &str = "<｜latest_reminder｜>";
const PICTURE: &str = "<｜deepseek_image｜>";

const TOOLS_HEAD: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

"#;
const TOOLS_TAIL: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/// One turn of the prompt: tool results and user messages in a row are one user turn.
enum Turn {
    System(String),
    /// `asks`: more than tool results, so it opens a new round.
    User { parts: Vec<String>, asks: bool },
    Reminder(String),
    Assistant { reasoning: String, rest: String },
}

/// Python's `str()`, for values that are not the strings they should be.
fn py_str(v: &Json) -> String {
    fn repr(v: &Json, out: &mut String) {
        match v {
            Json::Null => out.push_str("None"),
            Json::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
            Json::Int(t) => out.push_str(t),
            Json::Float(f) if f.is_nan() => out.push_str("nan"),
            Json::Float(f) if f.is_infinite() => out.push_str(if *f > 0.0 { "inf" } else { "-inf" }),
            Json::Float(f) => out.push_str(&float_text(*f)),
            Json::Str(s) => repr_str(s, out),
            Json::Arr(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    repr(x, out);
                }
                out.push(']');
            }
            Json::Obj(o) => {
                out.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    out.push_str(if i > 0 { ", " } else { "" });
                    repr_str(k, out);
                    out.push_str(": ");
                    repr(x, out);
                }
                out.push('}');
            }
        }
    }
    fn repr_str(s: &str, out: &mut String) {
        let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
        out.push(q);
        for c in s.chars() {
            match c {
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\\' => out.push_str("\\\\"),
                c if c == q => {
                    out.push('\\');
                    out.push(c);
                }
                c if c != ' ' && (c.is_control() || c.is_whitespace()) => {
                    let n = c as u32;
                    let _ = if n < 256 { write!(out, "\\x{n:02x}") } else { write!(out, "\\u{n:04x}") };
                }
                c => out.push(c),
            }
        }
        out.push(q);
    }
    match v {
        Json::Str(s) => s.clone(),
        _ => {
            let mut out = String::new();
            repr(v, &mut out);
            out
        }
    }
}

/// The text of one item of a list with pictures.
fn part_text(t: &Json) -> Result<String, ApiError> {
    if !truthy(t) {
        return Ok(String::new());
    }
    match t {
        Json::Str(_) | Json::Arr(_) | Json::Obj(_) => Ok(py_str(t)),
        _ => Err(msg_error("a text part's text must be a string")),
    }
}

/// The blocks of one message as texts; pictures become the placeholder and are noted in `order`.
fn blocks(content: Content, order: &mut Vec<u32>) -> Result<Vec<String>, ApiError> {
    match content {
        Content::Text(s) => Ok(vec![s]),
        Content::Parts(parts) => parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => part_text(t),
                Part::Picture(n) => {
                    order.push(*n);
                    Ok(PICTURE.to_string())
                }
            })
            .collect(),
    }
}

/// A tool's name with its namespace in front (`ns::name`).
fn qualified_name(name: &Json, ns: Option<&Json>, param: &str) -> Result<String, ApiError> {
    let bad = |m: &str| ApiError::field(param, m);
    let mut name = name.as_str().ok_or_else(|| bad("a tool's name must be a string"))?;
    let mut ns: Option<&str> = match ns {
        None | Some(Json::Null) => None,
        Some(Json::Str(s)) => Some(s),
        Some(o @ Json::Obj(_)) => match o.get("name") {
            None => Some(""),
            Some(Json::Null) => None,
            Some(n) => Some(n.as_str().ok_or_else(|| bad("a tool namespace must be a string"))?),
        },
        Some(_) => return Err(bad("a tool namespace must be a string")),
    };
    if let Some((head, tail)) = name.split_once("::") {
        if ns.is_some_and(|n| n != head) {
            return Err(bad("conflicting tool namespaces"));
        }
        (ns, name) = (Some(head), tail);
    }
    if name.contains("::") {
        return Err(bad("a tool name must not contain '::'"));
    }
    match ns {
        None => Ok(name.to_string()),
        Some(n) if n.contains("::") => Err(bad("a tool namespace must not contain '::'")),
        Some(n) => Ok(format!("{n}::{name}")),
    }
}

/// The schema line of one tool.
fn schema(tool: &Json) -> Result<String, ApiError> {
    let f = tool.get("function").unwrap_or(tool);
    let entries = f.as_obj().ok_or_else(|| ApiError::field("tools", "a tool's function must be an object"))?;
    let ns = tool.given("namespace").or_else(|| f.get("namespace"));
    let mut out = Json::Obj(entries.iter().filter(|(k, _)| k != "namespace").cloned().collect());
    out.set("name", Json::Str(qualified_name(f.get("name").unwrap_or(&Json::Null), ns, "tools")?));
    if let Some(d) = ns.and_then(|n| n.get("description")).filter(|d| truthy(d)) {
        let own = f.get("description").filter(|v| truthy(v)).map(py_str).unwrap_or_default();
        out.set("description", Json::Str(format!("{}\n{own}", py_str(d))));
    }
    Ok(out.dump(Style::Python))
}

/// The DSML block of an assistant turn's calls.
fn calls_text(calls: &[Call], out: &mut String) -> Result<(), ApiError> {
    out.push_str("\n\n<｜DSML｜ calls>\n");
    for (i, c) in calls.iter().enumerate() {
        out.push_str(if i > 0 { "\n" } else { "" });
        let name = qualified_name(&c.name, None, "tool_calls")?;
        let _ = write!(out, "<｜DSML｜ invoke name=\"{name}\">\n");
        for (n, (k, v)) in c.args.as_obj().unwrap_or(&[]).iter().enumerate() {
            out.push_str(if n > 0 { "\n" } else { "" });
            let _ = write!(out, "<｜DSML｜ parameter name=\"{k}\" string=\"{}\">", v.as_str().is_some());
            match v {
                Json::Str(s) => out.push_str(s),
                _ => v.write(Style::Python, out),
            }
            out.push_str("</｜DSML｜ parameter>");
        }
        out.push_str("\n</｜DSML｜ invoke>");
    }
    out.push_str("\n</｜DSML｜ calls>");
    Ok(())
}

fn turns(messages: Vec<Msg>, order: &mut Vec<u32>) -> Result<Vec<Turn>, ApiError> {
    let last = messages.len() - 1;
    let mut out: Vec<Turn> = Vec::with_capacity(messages.len());
    for (i, m) in messages.into_iter().enumerate() {
        // a finished assistant turn with nothing in it is left out
        let blank = matches!(&m.content, Content::Text(s) if s.chars().all(py_space));
        if i != last && m.role.as_str() == Some("assistant") && blank && m.calls.is_empty() {
            continue;
        }
        match m.role.as_str() {
            Some(role @ ("user" | "tool")) => {
                let mut parts = blocks(m.content, order)?;
                if role == "tool" {
                    parts = vec![format!("<tool_result>{}</tool_result>", parts.join("\n\n"))];
                }
                match out.last_mut() {
                    Some(Turn::User { parts: p, asks }) => {
                        p.append(&mut parts);
                        *asks |= role == "user";
                    }
                    _ => out.push(Turn::User { parts, asks: role == "user" }),
                }
            }
            Some("system") => out.push(Turn::System(blocks(m.content, order)?.join("\n\n"))),
            Some("latest_reminder") => out.push(Turn::Reminder(blocks(m.content, order)?.join("\n\n"))),
            Some("assistant") => {
                let mut rest = blocks(m.content, order)?.join("\n\n");
                if !m.calls.is_empty() {
                    calls_text(&m.calls, &mut rest)?;
                }
                let reasoning = m.reasoning.as_ref().map(py_str).unwrap_or_default();
                out.push(Turn::Assistant { reasoning, rest });
            }
            _ => return Err(msg_error(format!("Unknown role: {}", py_str(&m.role)))),
        }
    }
    Ok(out)
}

/// The template. `effort` = the number of the effort line, `None` without thinking.
fn render(out: &mut String, messages: Vec<Msg>, tools: &[Json], effort: Option<u32>, order: &mut Vec<u32>) -> Result<(), ApiError> {
    // the Strata server first asks every assistant turn but the last for its text, to leave the empty ones out
    for m in &messages[..messages.len() - 1] {
        let Content::Parts(parts) = &m.content else { continue };
        let odd = parts.iter().any(|p| matches!(p, Part::Text(t) if t.as_str().is_none()));
        if odd && m.role.as_str() == Some("assistant") {
            return Err(msg_error("a text part's text must be a string"));
        }
    }
    // before the turns: a bad tool is reported before a bad later message, as the template meets them
    let mut tool_block = String::new();
    if !tools.is_empty() {
        tool_block.push_str("\n\n");
        tool_block.push_str(TOOLS_HEAD);
        for (n, t) in tools.iter().enumerate() {
            tool_block.push_str(if n > 0 { "\n" } else { "" });
            tool_block.push_str(&schema(t)?);
        }
        tool_block.push_str(TOOLS_TAIL);
    }
    let mut turns = turns(messages, order)?;
    if !tools.is_empty() && !matches!(turns.first(), Some(Turn::System(_))) {
        turns.insert(0, Turn::System(String::new()));
    }
    let last_ask = turns.iter().rposition(|t| matches!(t, Turn::User { asks: true, .. }));
    // tools anywhere keep the reasoning of earlier rounds
    let drop = tools.is_empty();
    let thinking = effort.is_some();
    out.push_str(BOS);
    for (i, turn) in turns.iter().enumerate() {
        if i == 0 {
            if thinking || matches!(turn, Turn::System(_)) {
                out.push_str(SYSTEM);
            }
            if let Some(n) = effort {
                let _ = write!(out, "Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
            }
        }
        match turn {
            // only the first turn can be a system turn: later ones were made user messages
            Turn::System(content) => {
                out.push_str(content);
                out.push_str(&tool_block);
            }
            Turn::User { parts, .. } => {
                out.push_str(USER);
                out.push_str(&parts.join("\n\n"));
            }
            Turn::Reminder(content) => {
                out.push_str(REMINDER);
                out.push_str(content);
            }
            Turn::Assistant { reasoning, rest } => {
                if thinking && (!drop || last_ask.is_none_or(|u| i > u)) {
                    out.push_str(reasoning);
                    out.push_str("</think>");
                }
                out.push_str(rest);
                out.push_str(EOS);
            }
        }
        let next_answers = matches!(turns.get(i + 1), None | Some(Turn::Assistant { .. } | Turn::Reminder(_)));
        if next_answers && matches!(turn, Turn::User { .. }) {
            out.push_str(ASSISTANT);
            let open = thinking && (!drop || last_ask.is_none_or(|u| i >= u));
            out.push_str(if open { "<think>" } else { "</think>" });
        }
    }
    Ok(())
}

/// Puts each picture's run of positions where the template wrote its placeholder. `order` = the pictures as
/// the prompt has them, `spans` = their lengths in the client's order.
fn place_pictures(tok: &Tokenizer, ids: Vec<u32>, order: &[u32], count: u32, spans: &[u32]) -> Result<Vec<PromptUnit>, ApiError> {
    let mismatch = || msg_error("the prompt and its images do not match");
    if count as usize != spans.len() {
        return Err(mismatch());
    }
    if count == 0 {
        return Ok(ids.into_iter().map(PromptUnit::Tok).collect());
    }
    let mark = tok.token_id(PICTURE).ok_or_else(mismatch)?;
    let mut next = order.iter();
    let mut out = Vec::with_capacity(ids.len() + spans.iter().map(|&s| s as usize).sum::<usize>());
    for id in ids {
        if id != mark {
            out.push(PromptUnit::Tok(id));
            continue;
        }
        let &pic = next.next().ok_or_else(mismatch)?;
        out.extend((0..spans[pic as usize]).map(|idx| PromptUnit::Pic { pic, idx, tok: id }));
    }
    if next.next().is_some() {
        return Err(mismatch());
    }
    Ok(out)
}
