//! DeepSeek V4.1 replies: thinking, answer, DSML tool calls.
//!
//! Two layers, as in the Strata server: [`Dsml`] rewrites the model's DSML call block into the template form
//! `<tool_call><function=NAME><parameter=P>..`, and [`CallParser`] splits that into [`Piece`]s. The behaviour is
//! that of the old parser fed one character at a time with the server's settings (recovery and argument
//! streaming on, calls only for declared tools), so the result does not depend on how the text is cut.

use crate::chat::{ChatInput, Piece, ReplyParser};
use ds_core::json::{Json, Style};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hasher};

const THINK_END: &str = "</think>";
const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";
const PARAM_START: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";
/// How much text after a closing sequence is looked at before a value is taken as ended there (characters).
const CLOSE_LOOKAHEAD: usize = 1500;
/// The most of a `<tool_call>` inside the thinking that is held while waiting for its end (characters).
const RCALL_MAX: usize = 32768;
/// The longest value the lenient JSON reader tries (characters).
const LENIENT_MAX: usize = 1 << 20;
/// A DSML tag longer than this is text (characters).
const TAG_MAX: usize = 600;
/// Past this many spaces or name characters in a row (more than [`CLOSE_LOOKAHEAD`]) one more changes no decision.
const QUIET: usize = 1600;
const OPEN: &str = "<｜DSML｜";
const CLOSE: &str = "</｜DSML｜";

/// Splits a DeepSeek V4.1 reply. [`ReplyParser::finish`] is the end of a reply that stopped by itself;
/// a reply that was cut (max tokens, cancel, error) ends with [`DsParser::finish_cut`].
pub struct DsParser {
    dsml: Dsml,
    calls: CallParser,
    reasoning: String,
    answered: bool,
    done: bool,
}

impl DsParser {
    pub fn new(chat: &ChatInput, in_thinking: bool) -> DsParser {
        DsParser {
            dsml: Dsml::default(),
            calls: CallParser::new(chat, in_thinking),
            reasoning: String::new(),
            answered: false,
            done: false,
        }
    }

    /// Nothing is held back: a point where the thinking can be closed from outside.
    pub fn clean(&self) -> bool {
        self.calls.clean() && self.dsml.tag.is_empty()
    }

    /// (plain thinking, no text or call held, no text or tag held): what [`crate::control::Seen`] asks of a parser.
    pub fn holds(&self) -> (bool, bool, bool) {
        let look = self.calls.buf.is_empty() && self.calls.pending.is_empty();
        (self.calls.state == State::Reasoning, look, self.clean())
    }

    /// In the answer, with nothing held back: where a forced call can be opened.
    pub fn at_call_point(&self) -> bool {
        self.calls.state == State::Content && self.clean()
    }

    /// The end of a reply that did not stop by itself: calls written inside the thinking stay thinking.
    pub fn finish_cut(&mut self) -> Vec<Piece> {
        self.end(false)
    }

    fn feed(&mut self, text: &str, out: &mut Vec<Piece>) {
        let from = out.len();
        self.calls.feed(text, out);
        self.watch(&out[from..]);
    }

    fn watch(&mut self, pieces: &[Piece]) {
        for p in pieces {
            match p {
                Piece::Thinking(t) => self.reasoning.push_str(t),
                Piece::CallStart { .. } | Piece::CallEnd { .. } => self.answered = true,
                Piece::Text(t) if !strip(t).is_empty() => self.answered = true,
                _ => {}
            }
        }
    }

    fn end(&mut self, natural: bool) -> Vec<Piece> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        self.done = true;
        let rest = self.dsml.flush();
        if !rest.is_empty() {
            self.feed(&rest, &mut out);
        }
        let from = out.len();
        self.calls.finish(natural, &mut out);
        self.watch(&out[from..]);
        // The model often writes the whole answer inside <think> and stops: then that text is the answer.
        let text = strip(&self.reasoning);
        if natural && !text.is_empty() && !self.answered {
            self.answered = true;
            out.push(Piece::Text(text.to_string()));
        }
        merge(out)
    }
}

impl ReplyParser for DsParser {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        let mut piece = String::new();
        for c in text.chars() {
            piece.clear();
            if let Some((tool, name)) = self.dsml.push(c, &mut piece) {
                self.calls.declare_string(&tool, &name);
            }
            if !piece.is_empty() {
                self.feed(&piece, &mut out);
            }
        }
        merge(out)
    }

    fn finish(&mut self) -> Vec<Piece> {
        self.end(true)
    }

    fn in_thinking(&self) -> bool {
        self.calls.in_thinking()
    }

    fn has_calls(&self) -> bool {
        self.calls.has_calls()
    }
}

/// Joins neighbouring pieces of the same kind.
pub fn merge(pieces: Vec<Piece>) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::with_capacity(pieces.len().min(16));
    for p in pieces {
        match (out.last_mut(), p) {
            (Some(Piece::Thinking(a)), Piece::Thinking(b)) | (Some(Piece::Text(a)), Piece::Text(b)) => a.push_str(&b),
            (Some(Piece::CallArgs { index: i, json: a }), Piece::CallArgs { index: j, json: b }) if *i == j => a.push_str(&b),
            (_, p) => out.push(p),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------- DSML -> template form

#[derive(Clone, Copy, Default, PartialEq)]
enum DsmlState {
    #[default]
    Text,
    Calls,
    Invoke,
    Param,
}

/// Rewrites DSML call text into the template form, one character at a time.
#[derive(Default)]
struct Dsml {
    state: DsmlState,
    /// A tag that is still arriving (starts with `<`).
    tag: String,
    tag_chars: usize,
    /// Whitespace between tags of a call block: layout unless stray text follows it.
    space: String,
    stray: bool,
    tool: String,
}

enum Tag<'a> {
    Calls,
    CallsEnd,
    Invoke(&'a str),
    InvokeEnd,
    Param(&'a str, bool),
    ParamEnd,
}

/// `s` starts with `<` and has no `>`: it may still become a DSML tag.
fn partial_tag(s: &str) -> bool {
    let core = |s: &str| {
        let Some(r) = s.strip_prefix('<') else { return false };
        let r = r.strip_prefix('/').unwrap_or(r);
        match r.strip_prefix("｜DSML｜") {
            Some(rest) => !rest.contains(['<', '>']),
            None => "｜DSML".starts_with(r),
        }
    };
    core(s) || s.strip_suffix('\n').is_some_and(core)
}

/// `head` is a whole tag from `<` to its first `>`.
fn read_tag(head: &str) -> Option<Tag<'_>> {
    let (close, r) = match head.strip_prefix(CLOSE) {
        Some(r) => (true, r),
        None => (false, head.strip_prefix(OPEN)?),
    };
    let r = lstrip(r);
    let calls = ["tool_calls", "function_calls", "calls"].iter().find_map(|w| r.strip_prefix(w));
    if let Some(r) = calls {
        return (lstrip(r) == ">").then_some(if close { Tag::CallsEnd } else { Tag::Calls });
    }
    if close {
        return match r {
            _ if r.strip_prefix("invoke").is_some_and(|r| lstrip(r) == ">") => Some(Tag::InvokeEnd),
            _ if r.strip_prefix("parameter").is_some_and(|r| lstrip(r) == ">") => Some(Tag::ParamEnd),
            _ => None,
        };
    }
    // ` word = "value"` after at least one space
    fn attr<'a>(r: &'a str, word: &str) -> Option<(&'a str, &'a str)> {
        let s = lstrip(r);
        if s.len() == r.len() {
            return None;
        }
        let s = lstrip(s.strip_prefix(word)?).strip_prefix('=')?;
        lstrip(s).strip_prefix('"')?.split_once('"')
    }
    if let Some(r) = r.strip_prefix("invoke") {
        let (name, r) = attr(r, "name")?;
        return (lstrip(r) == ">").then_some(Tag::Invoke(name));
    }
    let (name, r) = attr(r.strip_prefix("parameter")?, "name")?;
    if lstrip(r) == ">" {
        return Some(Tag::Param(name, true));
    }
    let (kind, r) = attr(r, "string")?;
    (matches!(kind, "true" | "false") && lstrip(r) == ">").then_some(Tag::Param(name, kind == "true"))
}

impl Dsml {
    /// Adds the output for one more character to `out`; `Some((tool, parameter))` = a `string="true"` parameter opened.
    fn push(&mut self, c: char, out: &mut String) -> Option<(String, String)> {
        if self.tag.is_empty() {
            if c == '<' {
                self.tag.push(c);
                self.tag_chars = 1;
            } else {
                self.text(c.encode_utf8(&mut [0; 4]), out);
            }
            return None;
        }
        self.tag.push(c);
        self.tag_chars += 1;
        if c == '>' {
            let head = std::mem::take(&mut self.tag);
            return self.whole_tag(&head, out);
        }
        if self.tag_chars > TAG_MAX || !partial_tag(&self.tag) {
            // The '<' was ordinary text; what followed it is read again.
            let held = std::mem::take(&mut self.tag);
            self.text("<", out);
            let mut event = None;
            for c in held[1..].chars() {
                event = self.push(c, out).or(event);
            }
            return event;
        }
        None
    }

    fn flush(&mut self) -> String {
        let mut out = String::new();
        let held = std::mem::take(&mut self.tag);
        if !held.is_empty() {
            self.text(&held, &mut out);
        }
        out
    }

    fn text(&mut self, text: &str, out: &mut String) {
        if matches!(self.state, DsmlState::Calls | DsmlState::Invoke) && !self.stray {
            if strip(text).is_empty() {
                self.space.push_str(text);
                return;
            }
            self.stray = true;
            out.push_str(&self.space);
            self.space.clear();
        }
        out.push_str(text);
    }

    fn consumed(&mut self, state: DsmlState) {
        self.state = state;
        self.space.clear();
        self.stray = false;
    }

    fn whole_tag(&mut self, head: &str, out: &mut String) -> Option<(String, String)> {
        use DsmlState as S;
        match read_tag(head) {
            Some(Tag::ParamEnd) if self.state == S::Param => {
                self.consumed(S::Invoke);
                out.push_str("\n</parameter>\n");
                return None;
            }
            Some(tag @ (Tag::InvokeEnd | Tag::CallsEnd)) => {
                if self.state == S::Param {
                    out.push_str("\n</parameter>\n"); // the value's closing tag was left out
                    self.state = S::Invoke;
                }
                match (tag, self.state) {
                    (Tag::InvokeEnd, S::Invoke) => {
                        self.consumed(S::Calls);
                        out.push_str("</function>\n</tool_call>\n");
                        return None;
                    }
                    (Tag::CallsEnd, S::Calls | S::Invoke) => {
                        if self.state == S::Invoke {
                            out.push_str("</function>\n</tool_call>\n");
                        }
                        self.consumed(S::Text);
                        return None;
                    }
                    _ => {}
                }
            }
            // Inside a value only a closing tag means anything.
            Some(Tag::Calls) if self.state != S::Param => {
                self.consumed(S::Calls);
                return None;
            }
            Some(Tag::Invoke(name)) if self.state != S::Param => {
                if self.state == S::Invoke {
                    out.push_str("</function>\n</tool_call>\n"); // the previous call's closing tag was left out
                }
                self.tool = name.to_string();
                self.consumed(S::Invoke);
                let _ = write!(out, "<tool_call>\n<function={name}>\n");
                return None;
            }
            Some(Tag::Param(name, is_string)) if matches!(self.state, S::Calls | S::Invoke) => {
                self.consumed(S::Param);
                let _ = writeln!(out, "<parameter={name}>");
                return is_string.then(|| (self.tool.clone(), name.to_string()));
            }
            _ => {}
        }
        self.text(head, out);
        None
    }
}

// ---------------------------------------------------------------------------------------------- template form -> pieces

#[derive(Clone, Copy, PartialEq)]
enum State {
    Reasoning,
    /// A `<tool_call>` inside the thinking, held until it ends.
    Rcall,
    Content,
    Call,
    /// `{"name": .., "arguments": ..}` inside `<tool_call>`.
    Json,
}

/// What a tool's schema says a parameter is.
#[derive(Clone, Copy, PartialEq)]
enum Decl {
    Str,
    /// `"array"` or `"object"`.
    Container,
    /// A list of types with `"string"` among them.
    StrUnion,
    Other,
}

type Props = HashMap<String, Decl>;

#[derive(Clone, Copy, Default, PartialEq)]
enum Scanning {
    #[default]
    Name,
    Between,
    Str,
    Raw,
    FunctionDone,
    Done,
}

/// The streamed view of the call body in the buffer.
#[derive(Default)]
struct Scan {
    state: Scanning,
    /// How much of the buffer is consumed.
    at: usize,
    /// Index and tool name of the announced call.
    call: Option<(u32, String)>,
    later: bool,
    value_started: bool,
    value_at: usize,
    declared: Props,
    param: String,
}

/// What the reasoning or answer text so far says about code: the next `<tool_call>` may be a quotation.
#[derive(Clone, Default)]
struct Track {
    fence: Option<(char, usize)>,
    line: String,
    /// Backticks in `line`.
    line_ticks: usize,
    ticks: usize,
    prev_blank: bool,
    indented: bool,
}

impl Track {
    fn feed(&mut self, text: &str) {
        let mut parts = text.split('\n').peekable();
        while let Some(part) = parts.next() {
            self.line.push_str(part);
            self.line_ticks += part.matches('`').count();
            if parts.peek().is_some() {
                self.newline();
            }
        }
    }

    fn newline(&mut self) {
        let line = std::mem::take(&mut self.line);
        let line_ticks = std::mem::take(&mut self.line_ticks);
        let s = lstrip(&line);
        let was_fenced = self.fence.is_some();
        if let Some((c, n)) = self.fence {
            // closed only by at least as many of the same character
            if s.chars().take_while(|&x| x == c).count() >= n {
                self.fence = None;
            }
        } else if let Some(c) = ['`', '~'].into_iter().find(|&c| {
            let three = if c == '`' { "```" } else { "~~~" };
            s.strip_prefix(three).is_some_and(|r| !r.contains(three))
        }) {
            self.fence = Some((c, s.chars().take_while(|&x| x == c).count()));
        } else if s.is_empty() {
            self.ticks = 0;
        } else {
            self.ticks += line_ticks;
        }
        // an indented code block starts after a blank line and goes on until a line that is not indented
        if was_fenced || self.fence.is_some() {
            (self.prev_blank, self.indented) = (false, false);
        } else if s.is_empty() {
            self.prev_blank = true;
        } else if indented_line(&line) {
            self.indented |= self.prev_blank;
            self.prev_blank = false;
        } else {
            (self.prev_blank, self.indented) = (false, false);
        }
    }

    fn in_indented_block(&self) -> bool {
        (self.prev_blank || self.indented) && indented_line(&self.line)
    }

    /// [`Track::opener_ok`] as it would be after `text`, without a copy of a long line when the answer is plain.
    fn opener_ok_after(&self, text: &str) -> bool {
        if !text.contains('\n') && !strip(&self.line).is_empty() {
            return false;
        }
        let mut t = self.clone();
        t.feed(text);
        t.opener_ok()
    }

    /// A `<tool_call>` here is at the start of a line, outside a fence and outside inline code.
    fn opener_ok(&self) -> bool {
        self.fence.is_none() && strip(&self.line).is_empty() && self.ticks % 2 == 0 && !self.in_indented_block()
    }

    /// Whether what follows the text so far and then `text` is inside a fence, inline code or an indented block.
    fn in_code_after(&self, text: &str) -> bool {
        if text.contains('\n') {
            let mut t = self.clone();
            t.feed(text);
            return t.in_code_after("");
        }
        let indented = (self.prev_blank || self.indented) && {
            indented_line(&self.line.chars().chain(text.chars()).take(4).collect::<String>())
        };
        self.fence.is_some() || (self.ticks + self.line_ticks + text.matches('`').count()) % 2 == 1 || indented
    }
}

fn indented_line(line: &str) -> bool {
    line.starts_with("    ") || line.starts_with('\t')
}

struct Call {
    name: String,
    args: Json,
}

/// What is already known about one parameter value of the call in the buffer, so that each new character does not
/// read the whole value again. Positions count from the value's start.
#[derive(Default)]
struct Value {
    /// The `</parameter>` before this cannot end the value any more.
    next: usize,
    /// How far the quoted openers and `</function>` are counted.
    counted: usize,
    opens: usize,
    closes: usize,
    /// The first candidate that goes on only as long as no new `<tool_call>` follows it.
    waiting: Option<usize>,
    /// How far was looked for that `<tool_call>`.
    looked: usize,
}

/// By the value's position in the buffer.
type Values = HashMap<usize, Value>;

/// What a run is made of.
#[derive(Clone, Copy, Default, PartialEq)]
enum Kind {
    #[default]
    Spaces,
    /// ASCII characters of a tag or tool name.
    Name,
    /// Letters and digits outside ASCII.
    Letters,
}

/// The run of one [`Kind`] at the end of the text fed so far.
#[derive(Default)]
struct Run {
    len: usize,
    bytes: usize,
    kind: Kind,
    last: char,
}

impl Run {
    /// Adds a character: (the run it grows is long, it repeats the one before).
    fn add(&mut self, c: char) -> (bool, bool) {
        let kind = match c {
            _ if space(c) => Some(Kind::Spaces),
            _ if name_char(c) => Some(Kind::Name),
            _ if c.is_alphanumeric() => Some(Kind::Letters),
            _ => None,
        };
        match kind {
            None => (self.len, self.bytes) = (0, 0),
            Some(kind) => {
                if kind != self.kind {
                    (self.len, self.bytes, self.kind) = (0, 0, kind);
                }
                self.len += 1;
                self.bytes += c.len_utf8();
            }
        }
        (self.len > QUIET, std::mem::replace(&mut self.last, c) == c)
    }
}

/// Splits template-form text (`<tool_call><function=NAME><parameter=P>`, `</think>`) into pieces. Feed it one
/// character at a time (or one tag rewrite at a time) for a result that does not depend on the chunking.
pub struct CallParser {
    state: State,
    buf: String,
    /// Newlines right after `</think>` or a call are dropped.
    lead: bool,
    schemas: HashMap<String, Props>,
    aliases: HashMap<String, String>,
    /// The request defers tools: a call for an undeclared name is a call too.
    deferred: bool,
    /// Calls found inside the thinking, waiting to see whether they were acts: raw text and the call.
    pending: Vec<(String, Option<Call>)>,
    after_think: bool,
    track: Track,
    /// The call being read opened with `<function=` alone.
    bare: bool,
    /// The call being finished is followed by another in the same wrapper.
    batch: bool,
    /// The reply has ended: a call held for what might follow it is decided now.
    ended: bool,
    scan: Scan,
    next_index: u32,
    complete: bool,
    /// How far the buffer is known to hold no `</tool_call>`, `</function>`, `</think>`, `</parameter>`.
    searched: [usize; 4],
    values: Values,
    run: Run,
    /// How many looks at the buffer in a row changed nothing and sent nothing.
    idle: u32,
    /// The answer holds a `<tool_call>` that nothing but a `>` or a line break can decide.
    wants_end: bool,
}

const S_CALL_END: (usize, &str) = (0, CALL_END);
const S_FUNC_END: (usize, &str) = (1, FUNC_END);
const S_THINK_END: (usize, &str) = (2, THINK_END);
const S_PARAM_END: (usize, &str) = (3, PARAM_END);

impl CallParser {
    pub fn new(chat: &ChatInput, in_thinking: bool) -> CallParser {
        let none = match &chat.tool_choice {
            Some(c) => c.as_str() == Some("none") || c.get("type").and_then(Json::as_str) == Some("none"),
            None => false,
        };
        let mut schemas: HashMap<String, Props> = HashMap::new();
        let mut deferred = false;
        for t in chat.tools.iter().filter(|_| !none) {
            let f = match t.get("type").and_then(Json::as_str) {
                Some("function") => t.get("function").unwrap_or(t),
                _ => t,
            };
            deferred |= [t, f].iter().any(|x| x.get("defer_loading").and_then(Json::as_bool) == Some(true));
            let Some(name) = f.get("name").and_then(Json::as_str) else { continue };
            let props = f.get("parameters").and_then(|p| p.get("properties")).and_then(Json::as_obj).unwrap_or(&[]);
            schemas.insert(name.to_string(), props.iter().map(|(k, v)| (k.clone(), decl(v.get("type")))).collect());
        }
        // A tool this conversation called earlier counts as declared even if this turn does not list it.
        if !schemas.is_empty() {
            for m in &chat.messages {
                if m.get("role").and_then(Json::as_str) != Some("assistant") {
                    continue;
                }
                let calls = m.get("tool_calls").and_then(Json::as_arr).unwrap_or(&[]);
                let blocks = m.get("content").and_then(Json::as_arr).unwrap_or(&[]);
                let called = calls.iter().filter_map(|c| c.get("function")?.get("name"));
                let used = blocks.iter().filter(|b| b.get("type").and_then(Json::as_str) == Some("tool_use"));
                for name in called.chain(used.filter_map(|b| b.get("name"))).filter_map(Json::as_str) {
                    if !name.is_empty() {
                        schemas.entry(name.to_string()).or_default();
                    }
                }
            }
        }
        let aliases = aliases(&schemas);
        CallParser {
            state: if in_thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            lead: false,
            schemas,
            aliases,
            deferred,
            pending: Vec::new(),
            after_think: false,
            track: Track::default(),
            bare: false,
            batch: false,
            ended: false,
            scan: Scan::default(),
            next_index: 0,
            complete: false,
            searched: [0; 4],
            values: Values::new(),
            run: Run::default(),
            idle: 0,
            wants_end: false,
        }
    }

    pub fn in_thinking(&self) -> bool {
        matches!(self.state, State::Reasoning | State::Rcall)
    }

    pub fn has_calls(&self) -> bool {
        self.complete
    }

    pub fn clean(&self) -> bool {
        self.buf.is_empty()
    }

    /// `string="true"`: the parameter is a string whatever its value looks like.
    pub fn declare_string(&mut self, tool: &str, param: &str) {
        let Some(props) = self.schemas.get_mut(tool) else { return };
        props.insert(param.to_string(), Decl::Str);
        if self.scan.call.as_ref().is_some_and(|c| c.1 == tool) {
            self.scan.declared.insert(param.to_string(), Decl::Str);
        }
    }

    pub fn feed(&mut self, delta: &str, out: &mut Vec<Piece>) {
        let (mut long, mut again) = (true, true);
        for c in delta.chars() {
            let (l, a) = self.run.add(c);
            (long, again) = (long && l, again && a);
        }
        self.buf.push_str(delta);
        // Held text would otherwise be read again for every character.
        if self.wants_end && !delta.contains(['>', '\n']) || long && self.idle >= 2 && self.unchanged_by_run(again) {
            return;
        }
        self.wants_end = false;
        let before = (out.len(), self.buf.len(), self.state);
        self.run(out);
        self.idle = if before == (out.len(), self.buf.len(), self.state) { self.idle.saturating_add(1) } else { 0 };
    }

    /// Nothing that was held can change when the long run at the end of the buffer grows.
    fn unchanged_by_run(&self, again: bool) -> bool {
        match self.state {
            State::Rcall => false, // it has a length limit
            State::Call | State::Json => true,
            _ if again || self.run.kind != Kind::Spaces => true,
            // other spaces count only behind an opener: at the end of the answer they let held newlines go
            State::Content => {
                self.buf.len().checked_sub(self.run.bytes).is_some_and(|n| self.buf.as_bytes()[..n].ends_with(CALL_START.as_bytes()))
            }
            State::Reasoning => false,
        }
    }

    fn run(&mut self, out: &mut Vec<Piece>) {
        loop {
            let again = match self.state {
                State::Rcall => self.rcall(out),
                State::Reasoning => self.reasoning(out),
                State::Content => self.content(out),
                State::Json => self.json(out),
                State::Call => self.call(out),
            };
            if !again {
                return;
            }
        }
    }

    // ---- the buffer

    fn drop_front(&mut self, n: usize) {
        if n > 0 {
            self.buf.drain(..n);
            self.searched = [0; 4];
            self.values.clear();
        }
    }

    fn set_buf(&mut self, text: String) {
        self.buf = text;
        self.searched = [0; 4];
        self.values.clear();
    }

    /// Whether `buf[from..]` holds the tag, without searching the same text again (a long value arrives in
    /// thousands of pieces).
    fn has(&mut self, (slot, tag): (usize, &str), from: usize) -> bool {
        let mut start = from.max(self.searched[slot].saturating_sub(tag.len() - 1));
        while !self.buf.is_char_boundary(start) {
            start -= 1;
        }
        let found = self.buf[start..].contains(tag);
        self.searched[slot] = if found { start } else { self.buf.len() };
        found
    }

    fn think(&mut self, text: &str, out: &mut Vec<Piece>) {
        self.track.feed(text);
        if !text.is_empty() {
            out.push(Piece::Thinking(text.to_string()));
        }
    }

    fn answer(&mut self, text: &str, out: &mut Vec<Piece>) {
        self.track.feed(text);
        if !text.is_empty() {
            out.push(Piece::Text(text.to_string()));
        }
    }

    /// The first `n` bytes of the buffer go out as thinking.
    fn think_front(&mut self, n: usize, out: &mut Vec<Piece>) {
        let t = self.buf[..n].to_string();
        self.think(&t, out);
        self.drop_front(n);
    }

    fn answer_front(&mut self, n: usize, out: &mut Vec<Piece>) {
        let t = self.buf[..n].to_string();
        self.answer(&t, out);
        self.drop_front(n);
    }

    // ---- names

    fn resolve<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    fn callable(&self, name: &str) -> bool {
        !self.schemas.is_empty() && (self.schemas.contains_key(name) || self.aliases.contains_key(name) || self.deferred)
    }

    /// The call read with the schema of `name`: `None` when the body is not in the call format.
    fn parse_call(&self, body: &str, name: &str) -> Option<Call> {
        parse_tool_call(body, self.schemas.get(name))
    }

    fn whole_call(&mut self, call: &Call, out: &mut Vec<Piece>) {
        let index = self.next_index;
        self.next_index += 1;
        self.complete = true;
        out.push(Piece::CallStart { index, id: call_id(index), name: call.name.clone() });
        out.push(Piece::CallArgs { index, json: call.args.dump(Style::Python) });
        out.push(Piece::CallEnd { index });
    }

    fn end_call(&mut self, index: u32, out: &mut Vec<Piece>) {
        self.complete = true;
        out.push(Piece::CallEnd { index });
    }

    /// Settles the calls waiting from the thinking: real calls, or all of it back as thinking.
    fn release(&mut self, deliver: bool, out: &mut Vec<Piece>) {
        for (raw, call) in std::mem::take(&mut self.pending) {
            match call {
                Some(c) if deliver => self.whole_call(&c, out),
                _ => self.think(&raw, out),
            }
        }
    }

    // ---- the states

    fn rcall(&mut self, out: &mut Vec<Piece>) -> bool {
        let skip = CALL_START.len().min(self.buf.len());
        let has_call_end = self.has(S_CALL_END, skip);
        let has_func_end = self.has(S_FUNC_END, skip);
        let has_think_end = self.has(S_THINK_END, skip);
        let body = &self.buf[skip..];
        let mut end = if has_call_end { call_end(body, skip, false, false, &mut self.values) } else { None };
        let think = if has_think_end { body.find(THINK_END) } else { None };
        let mut drop = CALL_END.len();
        let f = if has_func_end { function_end(body, skip, &mut self.values) } else { None };
        if let Some(f) = f {
            // as in the answer, a following call opener confirms a closer that was left out
            if end.is_none_or(|e| f < e) && opens_wrapped_call(lstrip(&body[f..])) {
                (end, drop) = (Some(f), 0);
            }
        }
        if let Some(end) = end.filter(|&e| think.is_none_or(|t| t >= e)) {
            let head = &body[..end];
            let raw_name = strip(head).get(FUNC_START.len()..).unwrap_or("");
            let name = self.resolve(strip(raw_name.split('>').next().unwrap_or(""))).to_string();
            let call = if self.callable(&name) {
                self.parse_call(head, &name).map(|c| Call { name: name.clone(), ..c })
            } else {
                None
            };
            let raw = self.buf[..(skip + end + drop).min(self.buf.len())].to_string();
            let rest = body[(end + drop).min(body.len())..].to_string();
            if call.is_some() || !self.pending.is_empty() {
                self.pending.push((raw, call)); // settled by what follows it
            } else {
                self.think(&raw, out);
            }
            self.set_buf(rest);
        } else if let Some(t) = think {
            // the thinking ended inside it: it never was a call
            self.release(false, out);
            let raw = self.buf[..skip + t].to_string();
            self.think(&raw, out);
            self.drop_front(skip + t);
        } else if body.len() > RCALL_MAX && body.chars().count() > RCALL_MAX {
            self.release(false, out);
            self.think_front(self.buf.len(), out);
        } else {
            return false;
        }
        self.state = State::Reasoning;
        true
    }

    fn reasoning(&mut self, out: &mut Vec<Piece>) -> bool {
        if !self.pending.is_empty() {
            // more calls or whitespace keep them, `</think>` makes them acts, other text means they were quoted
            let space = self.buf.len() - lstrip(&self.buf).len();
            if space > 0 {
                if let Some(last) = self.pending.last_mut() {
                    last.0.push_str(&self.buf[..space]);
                }
                self.drop_front(space);
            }
            if self.buf.is_empty() {
                return false;
            }
            if self.buf.starts_with(CALL_START) {
                self.state = State::Rcall;
            } else if self.buf.starts_with(THINK_END) {
                self.release(true, out);
            } else if CALL_START.starts_with(&self.buf) || THINK_END.starts_with(&self.buf) {
                return false;
            } else {
                self.release(false, out);
            }
            return true;
        }
        let i = self.buf.find(THINK_END);
        let tool = if self.schemas.is_empty() { None } else { self.buf.find(CALL_START) };
        if let Some(tool) = tool.filter(|&t| i.is_none_or(|i| t < i)) {
            if tool > 0 {
                self.think_front(tool, out);
            }
            if self.track.opener_ok() {
                self.state = State::Rcall;
            } else {
                self.think_front(CALL_START.len(), out); // mid-sentence or in code: a quotation
            }
            return true;
        }
        let Some(i) = i else {
            let tags: &[&str] = if self.schemas.is_empty() { &[THINK_END] } else { &[THINK_END, CALL_START] };
            let n = self.buf.len() - hold(&self.buf, tags);
            if n > 0 {
                self.think_front(n, out);
            }
            return false;
        };
        // A `</think>` right after a quote and not followed by a line break is the model naming the tag.
        let before = self.buf[..i].chars().next_back().or_else(|| self.track.line.chars().next_back());
        if matches!(before, Some('"' | '\'' | '`')) {
            match self.buf[i + THINK_END.len()..].chars().next() {
                None => {
                    if i > 0 {
                        self.think_front(i, out);
                    }
                    return false;
                }
                Some('\r' | '\n') => {}
                Some(_) => {
                    self.think_front(i + THINK_END.len(), out);
                    return true;
                }
            }
        }
        if i > 0 {
            self.think_front(i, out);
        }
        self.drop_front(THINK_END.len());
        self.state = State::Content;
        (self.lead, self.after_think) = (true, true);
        self.track = Track::default(); // the answer's own text starts here
        true
    }

    /// The first `<function=` that opens a call without the wrapper: (position, its name has arrived).
    fn bare_opener(&self) -> Option<(usize, bool)> {
        let mut from = 0;
        while let Some(p) = self.buf[from..].find(FUNC_START).map(|p| p + from) {
            if self.track.opener_ok_after(&self.buf[..p]) {
                let gt = self.buf[p..].find('>').map(|g| g + p);
                let raw = &self.buf[p + FUNC_START.len()..gt.unwrap_or(self.buf.len())];
                match gt {
                    None if name_part(raw) == raw.len() => return Some((p, false)),
                    Some(_) if self.schemas.contains_key(self.resolve(strip(raw))) => return Some((p, true)),
                    _ => {}
                }
            }
            from = p + 1;
        }
        None
    }

    /// `after` (text after `<tool_call>`) opens a call in a drifted form: `<=NAME>`, `<function:NAME>`, `<NAME>`.
    fn loose_open(&self, after: &str) -> Loose {
        if let Some((name, len)) = loose_match(after) {
            return if self.callable(name) { Loose::Call(name.to_string(), len) } else { Loose::No };
        }
        if after.contains('>') || after.contains('\n') || !after.starts_with('<') || !loose_part(after) {
            return Loose::No;
        }
        let tail = &after[1..];
        let head = lstrip(tail);
        if head.starts_with('=') || head.starts_with("function") {
            return Loose::Wait;
        }
        let bare = strip(strip(tail).trim_start_matches('='));
        if self.schemas.keys().chain(self.aliases.keys()).any(|k| k.starts_with(bare)) {
            return Loose::Wait;
        }
        Loose::No
    }

    /// What a `<tool_call>` followed by `after` opens.
    fn follower(&self, after: &str) -> Follower {
        use Follower as F;
        if after.starts_with(FUNC_START) {
            return F::Call;
        }
        if let Some(rest) = after.strip_prefix(PARAM_START) {
            return match rest.split_once('>') {
                None if !after.contains('\n') => F::Wait,
                Some((name, _)) if self.schemas.contains_key(name) => F::Param,
                _ => F::Text,
            };
        }
        let json = if self.schemas.is_empty() { F::Text } else { F::Json };
        if after.starts_with('{') {
            return json;
        }
        if after.starts_with("```") || (!after.is_empty() && "```".starts_with(after)) {
            return match json_fence(after) {
                Some(end) if after[end..].starts_with('{') => json,
                Some(end) if end == after.len() => F::Wait,
                Some(_) => F::Text,
                None if !after.contains('\n') => F::Wait,
                None => F::Text,
            };
        }
        if after.is_empty() || FUNC_START.starts_with(after) || PARAM_START.starts_with(after) {
            return F::Wait;
        }
        F::Text
    }

    /// Sends what is before position `i` (less the newlines a call would drop) and holds the rest.
    fn hold_from(&mut self, i: usize, out: &mut Vec<Piece>) -> bool {
        let j = self.buf[..i].trim_end_matches('\n').len();
        if j > 0 {
            self.answer_front(j, out);
        }
        false
    }

    fn content(&mut self, out: &mut Vec<Piece>) -> bool {
        if self.lead {
            let n = self.buf.len() - self.buf.trim_start_matches('\n').len();
            self.drop_front(n);
            if self.buf.is_empty() {
                return false;
            }
            self.lead = false;
        }
        let i = self.buf.find(CALL_START);
        if self.after_think {
            // a second `</think>` at the start of a line: the first one was quoted; this one is dropped
            let stray = self.buf.match_indices(THINK_END).map(|(k, _)| k).find(|&k| {
                let before = &self.buf[..k];
                match before.rsplit_once('\n') {
                    Some((_, last)) => strip(last).is_empty(),
                    None => strip(&self.track.line).is_empty() && strip(before).is_empty(),
                }
            });
            if let Some(s) = stray.filter(|&s| i.is_none_or(|i| s < i)) {
                if s > 0 {
                    self.answer_front(s, out);
                }
                self.drop_front(THINK_END.len());
                self.track = Track::default();
                self.lead = true;
                return true;
            }
        }
        let bare = if self.schemas.is_empty() { None } else { self.bare_opener() };
        if let Some((b, decided)) = bare.filter(|&(b, _)| i.is_none_or(|i| b < i)) {
            let j = self.buf[..b].trim_end_matches('\n').len();
            if j > 0 && !strip(&self.buf[..j]).is_empty() {
                let t = self.buf[..j].to_string();
                self.answer(&t, out);
            }
            if !decided {
                self.drop_front(j);
                return false;
            }
            self.drop_front(b);
            (self.state, self.bare) = (State::Call, true);
            return true;
        }
        let Some(i) = i else {
            // hold a partial tag and the newlines before it
            let tags: &[&str] = if self.after_think { &[CALL_START, THINK_END] } else { &[CALL_START] };
            let mut j = self.buf.len() - hold(&self.buf, tags);
            if !self.schemas.is_empty() {
                let k = self.buf.rfind('\n').map_or(0, |k| k + 1);
                let tail = &self.buf[k..];
                if !tail.is_empty() && FUNC_START.starts_with(tail) && self.track.opener_ok_after(&self.buf[..k]) {
                    j = j.min(k);
                }
            }
            return self.hold_from(j, out);
        };
        let start = i + CALL_START.len();
        // a `<tool_call>` in a code fence or inline code is a quoted example
        if self.track.in_code_after(&self.buf[..i]) {
            self.answer_front(start, out);
            return true;
        }
        let after = lstrip(&self.buf[start..]);
        if !self.schemas.is_empty() && !after.starts_with(FUNC_START) {
            match self.loose_open(after) {
                Loose::Wait => return self.hold_from(i, out),
                Loose::Call(name, len) => {
                    let text = format!("{}{FUNC_START}{name}>{}", &self.buf[..self.buf.len() - after.len()], &after[len..]);
                    self.set_buf(text);
                    return true;
                }
                Loose::No => {}
            }
        }
        let after = lstrip(&self.buf[start..]);
        let kind = self.follower(after);
        if matches!(kind, Follower::Param | Follower::Json) {
            let rest = &self.buf[start..];
            let rest = if kind == Follower::Param {
                format!("{}{FUNC_START}{}", &rest[..rest.len() - after.len()], &after[PARAM_START.len()..])
            } else {
                rest.to_string()
            };
            if i > 0 && !strip(&self.buf[..i]).is_empty() {
                let t = self.buf[..i].trim_end_matches('\n').to_string();
                self.answer(&t, out);
            }
            self.set_buf(rest);
            self.state = if kind == Follower::Param { State::Call } else { State::Json };
            return true;
        }
        // a parameter opener without its `>`, or a code fence without its line break, both on one line so far
        self.wants_end = kind == Follower::Wait
            && (after.starts_with(PARAM_START) || after.starts_with("```") && !after.contains('\n'));
        let after = if kind == Follower::Wait { "" } else { after };
        let mut is_call = false;
        if let Some(r) = after.strip_prefix(FUNC_START) {
            let n = name_part(r);
            let raw = &r[..n];
            if r[n..].starts_with('>') && !strip(raw).is_empty() {
                // only declared names gain the trimming of spaces
                is_call = raw == strip(raw) || self.schemas.contains_key(self.resolve(strip(raw)));
            }
        }
        if !is_call {
            let partial = FUNC_START.starts_with(after)
                || after.strip_prefix(FUNC_START).is_some_and(|r| name_part(r) == r.len());
            if partial {
                return self.hold_from(i, out);
            }
            self.answer_front(start, out);
            return true;
        }
        // a call counts only for a declared tool
        if let Some(gt) = after.find('>') {
            let first = after.find('\n').is_none_or(|nl| gt < nl);
            if first && !self.callable(strip(&after[FUNC_START.len()..gt])) {
                self.answer_front(start, out);
                return true;
            }
        }
        if i > 0 && !strip(&self.buf[..i]).is_empty() {
            let t = self.buf[..i].trim_end_matches('\n').to_string();
            self.answer(&t, out);
        }
        self.drop_front(start);
        self.state = State::Call;
        true
    }

    fn json(&mut self, out: &mut Vec<Piece>) -> bool {
        if !self.has(S_CALL_END, 0) {
            return false;
        }
        let Some(i) = self.buf.find(CALL_END) else { return false };
        let end = i + CALL_END.len();
        match json_tool_call(strip(&self.buf[..i]), &self.schemas) {
            Some(call) => {
                self.whole_call(&call, out);
                self.lead = true;
            }
            None => {
                let t = format!("{CALL_START}{}", &self.buf[..end]);
                self.answer(&t, out);
                self.lead = false;
            }
        }
        self.drop_front(end);
        self.state = State::Content;
        true
    }

    fn call(&mut self, out: &mut Vec<Piece>) -> bool {
        // Without either closing tag the call cannot be complete.
        let has_call_end = self.has(S_CALL_END, 0);
        let has_func_end = self.has(S_FUNC_END, 0);
        let mut end = None;
        let mut drop = None;
        if self.bare {
            // the call ends at its </function>; a stray </tool_call> after it is dropped
            end = if has_func_end { function_end(&self.buf, 0, &mut self.values) } else { None };
            if let Some(i) = end {
                let after = lstrip(&self.buf[i..]);
                if after.starts_with(CALL_END) {
                    drop = Some(self.buf.len() - i - after.len() + CALL_END.len());
                } else if !after.is_empty() && !CALL_END.starts_with(after) {
                    drop = Some(0);
                }
            }
        } else {
            if has_call_end {
                end = call_end(&self.buf, 0, self.ended, true, &mut self.values);
                drop = end.map(|_| CALL_END.len());
            }
            if let Some(f) = if has_func_end { function_end(&self.buf, 0, &mut self.values) } else { None } {
                let nxt = lstrip(&self.buf[f..]);
                // only a following call opener confirms that the wrapper's closer was left out
                if opens_wrapped_call(nxt) {
                    (end, drop) = (Some(f), Some(0));
                }
                // a batch in one wrapper: the next call follows </function>
                let at = self.buf.len() - nxt.len();
                let mut next_call = nxt.starts_with(FUNC_START);
                if nxt.starts_with(PARAM_START) && self.follower(nxt) == Follower::Param {
                    let text = format!("{}{FUNC_START}{}", &self.buf[..at], &nxt[PARAM_START.len()..]);
                    self.set_buf(text);
                    next_call = true;
                }
                if next_call {
                    (end, drop, self.batch) = (Some(f), Some(0), true);
                }
            }
        }
        match end {
            Some(i) => {
                // scan only the body
                let tail = self.buf.split_off(i);
                self.run_scan(out);
                self.close_scan(out);
                self.buf.push_str(&tail);
            }
            None => self.run_scan(out),
        }
        let (Some(i), Some(drop)) = (end, drop) else { return false };
        let body = self.buf[..i].to_string();
        self.drop_front((i + drop).min(self.buf.len()));
        let batch = std::mem::take(&mut self.batch);
        if self.finish_call(&body, out) && batch {
            (self.state, self.lead) = (State::Call, false);
        }
        true
    }

    /// A whole call body; one that does not parse is the text it is (then `false`).
    fn finish_call(&mut self, body: &str, out: &mut Vec<Piece>) -> bool {
        let raw = strip(body).get(FUNC_START.len()..).unwrap_or("");
        let raw = raw.split('>').next().unwrap_or("");
        let name = self.resolve(strip(raw)).to_string();
        let bare = std::mem::take(&mut self.bare);
        let spaced = raw != strip(raw) && !self.schemas.contains_key(&name);
        let call = if spaced { None } else { self.parse_call(body, &name) };
        let announced = self.scan.call.as_ref().map(|c| c.0);
        self.scan = Scan::default();
        self.state = State::Content;
        let Some(call) = call else {
            let t = if bare { body.to_string() } else { format!("{CALL_START}{body}{CALL_END}") };
            self.answer(&t, out);
            return false;
        };
        match announced {
            Some(index) => self.end_call(index, out),
            None => self.whole_call(&Call { name, ..call }, out),
        }
        self.lead = true;
        true
    }

    // ---- the streamed view of a call

    fn args(&self, json: String, out: &mut Vec<Piece>) {
        if let Some((index, _)) = &self.scan.call {
            if !json.is_empty() {
                out.push(Piece::CallArgs { index: *index, json });
            }
        }
    }

    fn run_scan(&mut self, out: &mut Vec<Piece>) {
        loop {
            let at = self.scan.at.min(self.buf.len());
            match self.scan.state {
                Scanning::Name => {
                    let rest = &self.buf[at..];
                    let Some(a) = rest.find(FUNC_START) else { return };
                    let Some(b) = rest[a + FUNC_START.len()..].find('>').map(|b| b + a + FUNC_START.len()) else { return };
                    let raw = &rest[a + FUNC_START.len()..b];
                    let name = self.resolve(strip(raw)).to_string();
                    if raw != strip(raw) && !self.schemas.contains_key(&name) {
                        return;
                    }
                    let index = self.next_index;
                    self.next_index += 1;
                    self.scan.declared = self.schemas.get(&name).cloned().unwrap_or_default();
                    out.push(Piece::CallStart { index, id: call_id(index), name: name.clone() });
                    self.scan.call = Some((index, name));
                    self.args("{".into(), out);
                    self.scan.at += b + 1;
                    self.scan.state = Scanning::Between;
                }
                Scanning::Between => {
                    let rest = &self.buf[at..];
                    let s = lstrip(rest);
                    self.scan.at += rest.len() - s.len();
                    if s.starts_with(PARAM_START) {
                        let Some(b) = s.find('>') else { return };
                        let name = &s[PARAM_START.len()..b];
                        let mut json = String::from(if self.scan.later { "," } else { "" });
                        ascii_json(name, &mut json);
                        json.push(':');
                        let is_str = self.scan.declared.get(name) == Some(&Decl::Str);
                        let param = strip(name).to_string();
                        if is_str {
                            json.push('"');
                        }
                        self.scan.later = true;
                        self.scan.at += b + 1;
                        self.scan.param = param;
                        if is_str {
                            (self.scan.state, self.scan.value_started) = (Scanning::Str, false);
                        } else {
                            self.scan.state = Scanning::Raw;
                        }
                        self.args(json, out);
                    } else if s.starts_with(FUNC_END) {
                        self.scan.at += FUNC_END.len();
                        self.scan.state = Scanning::FunctionDone;
                    } else {
                        return; // a tag still arriving, or trailing text
                    }
                }
                Scanning::Str => {
                    let mut at = at;
                    if !self.scan.value_started {
                        if at == self.buf.len() {
                            return;
                        }
                        if self.buf[at..].starts_with('\n') {
                            self.scan.at += 1; // the value's leading newline is not part of it
                            at += 1;
                        }
                        self.scan.value_started = true;
                        self.scan.value_at = self.scan.at;
                    }
                    let rest = &self.buf[at..];
                    // the walk starts at the value; only a close in the new text can end it
                    let found = if rest.contains(PARAM_END) {
                        let v = self.scan.value_at.min(at);
                        let known = self.values.entry(v).or_default();
                        match param_end(&self.buf[v..], self.ended, Some(&self.scan.param), true, known) {
                            ParamEnd::At(e) => e as isize - (at - v) as isize,
                            ParamEnd::None => -1,
                            ParamEnd::Hold => -2,
                        }
                    } else {
                        -1
                    };
                    if found >= 0 {
                        let value = &rest[..found as usize];
                        let mut json = String::new();
                        ascii_escape(value.strip_suffix('\n').unwrap_or(value), &mut json);
                        json.push('"');
                        self.scan.at += found as usize + PARAM_END.len();
                        self.scan.state = Scanning::Between;
                        self.args(json, out);
                        continue;
                    }
                    // an undecided </parameter> is held from its start, like a tag still arriving
                    let mut safe = if found == -2 {
                        rest.find(PARAM_END).unwrap_or(0)
                    } else {
                        rest.len() - hold(rest, &[PARAM_END])
                    };
                    if rest[..safe].ends_with('\n') {
                        safe -= 1; // may be the newline before </parameter>
                    }
                    if safe > 0 {
                        let mut json = String::new();
                        ascii_escape(&rest[..safe], &mut json);
                        self.scan.at += safe;
                        self.args(json, out);
                    }
                    return;
                }
                Scanning::Raw => {
                    if !self.has(S_PARAM_END, at) {
                        return;
                    }
                    let rest = &self.buf[at..];
                    let known = self.values.entry(at).or_default();
                    let ParamEnd::At(end) = param_end(rest, self.ended, Some(&self.scan.param), true, known) else {
                        return;
                    };
                    let value = &rest[..end];
                    let value = value.strip_prefix('\n').unwrap_or(value);
                    let value = value.strip_suffix('\n').unwrap_or(value);
                    let declared = self.scan.declared.get(&self.scan.param).copied().unwrap_or(Decl::Other);
                    let json = coerce_value(value, declared).dump(Style::Python);
                    self.scan.at += end + PARAM_END.len();
                    self.scan.state = Scanning::Between;
                    self.args(json, out);
                }
                Scanning::FunctionDone | Scanning::Done => return,
            }
        }
    }

    /// Closes the streamed JSON once the call's end is certain.
    fn close_scan(&mut self, out: &mut Vec<Piece>) {
        if self.scan.call.is_none() || self.scan.state == Scanning::Done {
            return;
        }
        let mut tail = String::new();
        match self.scan.state {
            Scanning::Str => tail.push('"'),
            Scanning::Raw => ascii_json(self.buf[self.scan.at.min(self.buf.len())..].trim_matches('\n'), &mut tail),
            _ => {}
        }
        tail.push('}');
        self.scan.state = Scanning::Done;
        self.args(tail, out);
    }

    /// The reply has ended. `natural` = the model stopped by itself.
    pub fn finish(&mut self, natural: bool, out: &mut Vec<Piece>) {
        if !self.buf.is_empty() && matches!(self.state, State::Call | State::Rcall) {
            self.ended = true;
            self.run(out);
        }
        if self.state == State::Rcall && natural {
            // a call in the thinking whose </function> is the end of the output is whole
            let body = self.buf.get(CALL_START.len()..).unwrap_or("");
            if let Some(f) = function_end(body, CALL_START.len(), &mut self.values) {
                let name = lstrip(body).get(FUNC_START.len()..).unwrap_or("");
                let name = self.resolve(strip(name.split('>').next().unwrap_or(""))).to_string();
                if strip(&body[f..]).is_empty() && self.callable(&name) {
                    if let Some(c) = self.parse_call(&body[..f], &name) {
                        let raw = std::mem::take(&mut self.buf);
                        self.pending.push((raw, Some(Call { name, ..c })));
                        self.searched = [0; 4];
                        self.state = State::Reasoning;
                    }
                }
            }
        }
        if !self.pending.is_empty() {
            self.release(natural && self.state == State::Reasoning && self.buf.is_empty(), out);
        }
        if self.state == State::Call && self.bare {
            if let Some(i) = function_end(&self.buf, 0, &mut self.values) {
                let text = std::mem::take(&mut self.buf);
                self.finish_call(&text[..i], out);
                let rest = strip(&text[i..]);
                if !rest.is_empty() && !CALL_END.starts_with(rest) {
                    self.answer(rest, out);
                }
                return;
            }
        }
        if self.state == State::Call && self.scan.call.is_some() {
            self.run_scan(out); // the output ended inside a call that was already announced
            if self.scan.state == Scanning::FunctionDone {
                if strip(&self.buf[self.scan.at.min(self.buf.len())..]).is_empty() && natural {
                    self.close_scan(out);
                    if let Some(index) = self.scan.call.as_ref().map(|c| c.0) {
                        self.end_call(index, out);
                    }
                } else {
                    let t = format!("{CALL_START}{}", self.buf);
                    self.answer(&t, out);
                }
            }
            self.set_buf(String::new());
            self.scan = Scan::default();
            return;
        }
        if self.state == State::Reasoning && self.buf == THINK_END {
            self.set_buf(String::new());
            self.state = State::Content;
        }
        if !self.buf.is_empty() {
            // an unfinished call inside the thinking is thinking, never a call
            let t = std::mem::take(&mut self.buf);
            match self.state {
                State::Reasoning | State::Rcall => self.think(&t, out),
                State::Call | State::Json if !self.bare => self.answer(&format!("{CALL_START}{t}"), out),
                _ => self.answer(&t, out),
            }
        }
    }
}

enum Loose {
    No,
    Wait,
    Call(String, usize),
}

#[derive(Clone, Copy, PartialEq)]
enum Follower {
    Call,
    Param,
    Json,
    Wait,
    Text,
}

fn decl(t: Option<&Json>) -> Decl {
    match t {
        Some(Json::Str(s)) if s == "string" => Decl::Str,
        Some(Json::Str(s)) if s == "array" || s == "object" => Decl::Container,
        Some(Json::Arr(a)) if a.iter().any(|x| x.as_str() == Some("string")) => Decl::StrUnion,
        _ => Decl::Other,
    }
}

/// Other spellings of the declared names that mean one tool only.
fn aliases(schemas: &HashMap<String, Props>) -> HashMap<String, String> {
    let mut all: HashMap<String, HashSet<&String>> = HashMap::new();
    for name in schemas.keys() {
        if let Some((space, member)) = name.rsplit_once('.') {
            for a in [format!("{space}__{member}"), format!("{space}={member}"), format!("{space}_{member}"), member.to_string()] {
                all.entry(a).or_default().insert(name);
            }
        }
        if name.contains("__") {
            all.entry(name.replace("__", "_")).or_default().insert(name);
        }
        if !name.is_empty() {
            for prefix in ["tools.", "functions.", "default_api."] {
                all.entry(format!("{prefix}{name}")).or_default().insert(name);
            }
        }
    }
    all.into_iter()
        .filter(|(a, names)| names.len() == 1 && !schemas.contains_key(a))
        .filter_map(|(a, names)| names.into_iter().next().map(|n| (a, n.clone())))
        .collect()
}

/// A new call id: `call_` and 24 hex digits.
pub fn call_id(index: u32) -> String {
    let random = |x: u64| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(x);
        h.finish()
    };
    format!("call_{:016x}{:08x}", random(u64::from(index)), random(u64::from(index) + 1) as u32)
}

// ---------------------------------------------------------------------------------------------- text helpers

/// Python's `str.isspace`.
fn space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn lstrip(s: &str) -> &str {
    s.trim_start_matches(space)
}

fn strip(s: &str) -> &str {
    s.trim_matches(space)
}

/// Length of the longest end of `text` that is a proper start of one of `tags` (which are ASCII and start with `<`).
pub fn hold(text: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    let b = text.as_bytes();
    for tag in tags {
        for start in b.len().saturating_sub(tag.len() - 1)..b.len() {
            if b.len() - start <= best {
                break;
            }
            if tag.as_bytes().starts_with(&b[start..]) {
                best = b.len() - start;
                break;
            }
        }
    }
    best
}

/// Bytes of `\s*[^<>\s]*\s*` at the start of `s`.
fn name_part(s: &str) -> usize {
    let r = lstrip(s);
    let r = r.trim_start_matches(|c| c != '<' && c != '>' && !space(c));
    s.len() - lstrip(r).len()
}

/// `<tool_call>\s*<function=\s*NAME\s*>` at the start of `s`.
fn opens_wrapped_call(s: &str) -> bool {
    let Some(r) = s.strip_prefix(CALL_START).and_then(|r| lstrip(r).strip_prefix(FUNC_START)) else { return false };
    let n = name_part(r);
    !strip(&r[..n]).is_empty() && r[n..].starts_with('>')
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

/// `<\s*(?:function\s*[=:]\s*|=\s*)?NAME\s*>` at the start of `s`: (name, length).
fn loose_match(s: &str) -> Option<(&str, usize)> {
    let r = lstrip(s.strip_prefix('<')?);
    let name = |r: &str| -> Option<(usize, usize)> {
        let after = r.trim_start_matches(name_char);
        let n = r.len() - after.len();
        let rest = lstrip(after).strip_prefix('>')?;
        (n > 0).then_some((n, r.len() - rest.len()))
    };
    let function = r.strip_prefix("function").and_then(|x| lstrip(x).strip_prefix(['=', ':'])).map(lstrip);
    [function, r.strip_prefix('=').map(lstrip), Some(r)].into_iter().flatten().find_map(|x| {
        let (n, len) = name(x)?;
        Some((&x[..n], s.len() - x.len() + len))
    })
}

/// The whole of `s` may be the start of a loose opener.
fn loose_part(s: &str) -> bool {
    let Some(r) = s.strip_prefix('<') else { return false };
    let r = lstrip(r);
    let tail = |x: &str| lstrip(x.trim_start_matches(name_char)).is_empty();
    let function = r.strip_prefix("function").map(|x| {
        let x = x.trim_start_matches([' ', '\t']);
        lstrip(x.strip_prefix(['=', ':']).unwrap_or(x))
    });
    [function, r.strip_prefix('=').map(lstrip), Some(r)].into_iter().flatten().any(tail)
}

/// Where the text after a Markdown fence opener (```` ```json ````) starts.
fn json_fence(s: &str) -> Option<usize> {
    let r = s.strip_prefix("```")?.trim_start_matches([' ', '\t']);
    let r = match r.get(..4) {
        Some(w) if w.eq_ignore_ascii_case("json") => r[4..].trim_start_matches([' ', '\t']),
        _ => r,
    };
    let r = r.strip_prefix('\r').unwrap_or(r).strip_prefix('\n')?;
    Some(s.len() - lstrip(r).len())
}

// ---------------------------------------------------------------------------------------------- where a call ends

#[derive(Clone, Copy, PartialEq)]
enum Verdict {
    End,
    Continue,
    Hold,
}

/// `after` starts with `</function>` / `</tool_call>` right behind a `</parameter>`: does the value end there?
fn close_verdict(after: &str, ended: bool, no_new_call: bool) -> Verdict {
    let r = lstrip(after.strip_prefix(FUNC_END).unwrap_or(after));
    let Some(r) = r.strip_prefix(CALL_END) else { return Verdict::End };
    let rest = lstrip(r);
    if rest.is_empty() {
        return if ended { Verdict::End } else { Verdict::Hold };
    }
    if rest.starts_with(CALL_START) {
        return Verdict::End;
    }
    if !ended && CALL_START.starts_with(rest) {
        return Verdict::Hold;
    }
    if !no_new_call && rest.contains(CALL_START) {
        return Verdict::End;
    }
    if rest.contains(PARAM_END) || rest.contains(CALL_END) || rest.contains(FUNC_END) {
        return Verdict::Continue;
    }
    if ended || (rest.len() > CLOSE_LOOKAHEAD && rest.chars().count() > CLOSE_LOOKAHEAD) {
        return Verdict::End;
    }
    Verdict::Hold
}

#[derive(Clone, Copy, PartialEq)]
enum ParamEnd {
    At(usize),
    None,
    /// A candidate whose follower has not arrived.
    Hold,
}

/// How many calls `text` quotes: `<function=NAME>` followed by a parameter or its close.
fn quoted_opens(text: &str) -> usize {
    let (mut n, mut from) = (0, 0);
    while let Some(p) = text[from..].find(FUNC_START).map(|p| p + from) {
        let r = &text[p + FUNC_START.len()..];
        let after = r.trim_start_matches(|c| c != '<' && c != '>' && !space(c));
        from = p + 1;
        if after.len() < r.len() {
            if let Some(a) = after.strip_prefix('>').map(lstrip) {
                if a.starts_with(PARAM_START) || a.starts_with(FUNC_END) {
                    n += 1;
                }
            }
        }
    }
    n
}

/// The last character boundary at or before `i`.
fn boundary(text: &str, mut i: usize) -> usize {
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Where a parameter value ends. `text` starts at the value; `known` belongs to this value.
fn param_end(text: &str, ended: bool, name: Option<&str>, hold: bool, known: &mut Value) -> ParamEnd {
    if known.next > text.len() || known.counted > text.len() || known.waiting.is_some_and(|w| w >= text.len()) {
        *known = Value::default(); // the buffer was cut at the call's end
    }
    if let Some(at) = known.waiting {
        let from = boundary(text, known.looked.min(text.len()).saturating_sub(CALL_START.len() - 1)).max(at);
        if !hold || text[from..].contains(CALL_START) {
            return ParamEnd::At(at);
        }
        known.looked = text.len();
    }
    let undecided = |at| if ended { ParamEnd::At(at) } else { ParamEnd::Hold };
    while let Some(at) = text[known.next..].find(PARAM_END).map(|p| p + known.next) {
        if at > known.counted {
            let new = &text[known.counted..at]; // no opener or `</function>` runs across a `</parameter>`
            known.opens += quoted_opens(new);
            known.closes += new.matches(FUNC_END).count();
            known.counted = at;
        }
        if known.opens <= known.closes {
            let after = lstrip(&text[at + PARAM_END.len()..]);
            if after.starts_with(PARAM_START) {
                let Some(gt) = after.find('>') else { return undecided(at) };
                if name.is_none_or(|n| strip(&after[PARAM_START.len()..gt]) != n) {
                    return ParamEnd::At(at);
                }
            } else if after.starts_with(FUNC_END) || after.starts_with(CALL_END) {
                // the model left out its `</function>`, or this is the usual end of a call
                let waiting = known.waiting.is_some();
                match if hold { close_verdict(after, ended, waiting) } else { Verdict::End } {
                    Verdict::End => return ParamEnd::At(at),
                    Verdict::Hold => return ParamEnd::Hold,
                    Verdict::Continue => {
                        known.waiting.get_or_insert(at);
                        known.looked = text.len();
                    }
                }
            } else if after.is_empty()
                || PARAM_START.starts_with(after)
                || FUNC_END.starts_with(after)
                || CALL_END.starts_with(after)
            {
                return undecided(at);
            }
        }
        known.next = at + 1;
    }
    known.next = known.next.max(boundary(text, text.len().saturating_sub(PARAM_END.len() - 1)));
    ParamEnd::None
}

/// Walks the parameters from `pos` (just past `<function=NAME>`): `Ok` = the position of what follows the last one.
fn walk_params(text: &str, base: usize, mut pos: usize, ended: bool, hold: bool, values: &mut Values) -> Option<usize> {
    loop {
        pos = text.len() - lstrip(&text[pos..]).len();
        let s = &text[pos..];
        if !s.starts_with(PARAM_START) {
            return Some(pos);
        }
        let gt = pos + s.find('>')?;
        let name = strip(&text[pos + PARAM_START.len()..gt]);
        let known = values.entry(base + gt + 1).or_default();
        let ParamEnd::At(end) = param_end(&text[gt + 1..], ended, Some(name), hold, known) else { return None };
        pos = gt + 1 + end + PARAM_END.len();
    }
}

/// Where a `<tool_call>`'s body ends: the `</tool_call>` after the call's own `</function>`. `text` starts at
/// `base` in the buffer (the key of what is known about its values).
fn call_end(text: &str, base: usize, ended: bool, hold: bool, values: &mut Values) -> Option<usize> {
    let s = lstrip(text);
    if !s.starts_with(FUNC_START) {
        return if FUNC_START.starts_with(s) { None } else { text.find(CALL_END) };
    }
    let gt = text.len() - s.len() + s.find('>')?;
    let pos = walk_params(text, base, gt + 1, ended, hold, values)?;
    let s = &text[pos..];
    let later = || text[pos..].find(CALL_END).map(|p| p + pos);
    if let Some(rest) = s.strip_prefix(FUNC_END) {
        let after = lstrip(rest);
        if after.starts_with(CALL_END) {
            return Some(text.len() - after.len());
        }
        return if CALL_END.starts_with(after) { None } else { later() };
    }
    if s.is_empty() || PARAM_START.starts_with(s) || FUNC_END.starts_with(s) {
        return None;
    }
    later()
}

/// Where a `<function=NAME>...</function>` at the start of `text` ends (past `</function>`).
fn function_end(text: &str, base: usize, values: &mut Values) -> Option<usize> {
    let s = lstrip(text);
    if !s.starts_with(FUNC_START) {
        return None;
    }
    let gt = text.len() - s.len() + s.find('>')?;
    // a bare or unwrapped call: no waiting for what follows its closing tags
    let pos = walk_params(text, base, gt + 1, false, false, values)?;
    text[pos..].starts_with(FUNC_END).then_some(pos + FUNC_END.len())
}

// ---------------------------------------------------------------------------------------------- argument values

/// `<function=NAME>` and its parameters -> the call; `None` when the body is not in that form.
fn parse_tool_call(body: &str, props: Option<&Props>) -> Option<Call> {
    let body = strip(body);
    let r = body.strip_prefix(FUNC_START)?;
    let (name, mut rest) = r.split_once('>')?;
    let mut args = Vec::new();
    let mut at = HashMap::new();
    while let Some(p) = rest.find(PARAM_START) {
        let (param, after) = rest[p + PARAM_START.len()..].split_once('>')?;
        let (value, next) = match param_end(after, true, Some(strip(param)), true, &mut Value::default()) {
            ParamEnd::At(end) => (&after[..end], &after[end + PARAM_END.len()..]),
            _ => (after, ""),
        };
        rest = next;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let declared = props.and_then(|p| p.get(param)).copied().unwrap_or(Decl::Other);
        put(&mut args, &mut at, param.to_string(), coerce_value(value, declared));
    }
    Some(Call { name: strip(name).to_string(), args: Json::Obj(args) })
}

/// As in a Python dict: the last value of a repeated key wins and keeps the key's first place.
fn put(o: &mut Vec<(String, Json)>, at: &mut HashMap<String, usize>, key: String, value: Json) {
    match at.get(&key) {
        Some(&i) => o[i].1 = value,
        None => {
            at.insert(key.clone(), o.len());
            o.push((key, value));
        }
    }
}

/// `{"name": N, "arguments": {..}}` of a declared tool, maybe in a Markdown fence.
fn json_tool_call(body: &str, schemas: &HashMap<String, Props>) -> Option<Call> {
    let mut body = strip(body);
    if let Some(end) = json_fence(body) {
        body = body[end..].trim_end_matches(space);
        body = body.strip_suffix("```").unwrap_or(body);
    }
    let obj = loads(body)?;
    let name = obj.get("name")?.as_str().filter(|n| schemas.contains_key(*n))?.to_string();
    let args = match obj.get("arguments").or_else(|| obj.get("parameters")) {
        None => Json::Obj(Vec::new()),
        Some(Json::Str(s)) => loads(s)?,
        Some(v) => v.clone(),
    };
    let args = if args.is_null() { Json::Obj(Vec::new()) } else { args };
    args.as_obj()?;
    Some(Call { name, args })
}

/// Python's `json.loads`: JSON, and also `NaN`, `Infinity`, `-Infinity`.
fn loads(text: &str) -> Option<Json> {
    if let Ok(v) = Json::parse(text) {
        return Some(v);
    }
    if !text.contains("NaN") && !text.contains("Infinity") {
        return None;
    }
    // Stand-ins the reader takes: a number too large to hold, and a marked string for NaN.
    const MARK: &str = "\u{1}NaN";
    let (mut out, mut in_str, mut escaped, mut i) = (String::new(), false, false, 0);
    while let Some(c) = text[i..].chars().next() {
        let rest = &text[i..];
        if !in_str {
            let word = [("NaN", " \"\\u0001NaN\" "), ("-Infinity", " -1e999 "), ("Infinity", " 1e999 ")]
                .into_iter()
                .find(|(w, _)| rest.starts_with(w));
            if let Some((w, stand_in)) = word {
                out.push_str(stand_in);
                i += w.len();
                continue;
            }
        }
        if escaped {
            escaped = false;
        } else if c == '"' {
            in_str = !in_str;
        } else if c == '\\' && in_str {
            escaped = true;
        }
        out.push(c);
        i += c.len_utf8();
    }
    fn unmark(v: &mut Json) {
        match v {
            Json::Str(s) if s == MARK => *v = Json::Float(f64::NAN),
            Json::Arr(a) => a.iter_mut().for_each(unmark),
            Json::Obj(o) => o.iter_mut().for_each(|(_, v)| unmark(v)),
            _ => {}
        }
    }
    let mut v = Json::parse(&out).ok()?;
    // a stand-in may not take the place of a key
    fn marked_key(v: &Json) -> bool {
        match v {
            Json::Arr(a) => a.iter().any(marked_key),
            Json::Obj(o) => o.iter().any(|(k, v)| k == MARK || marked_key(v)),
            _ => false,
        }
    }
    if marked_key(&v) {
        return None;
    }
    unmark(&mut v);
    Some(v)
}

/// A reader for the slips a model makes inside an array or object: extra or missing commas, single quotes,
/// Python's `True`/`False`/`None`, a bare string between members, brackets left open or closed once too often.
struct Lenient<'a> {
    s: &'a str,
    i: usize,
}

impl Lenient<'_> {
    fn peek(&mut self) -> Option<char> {
        let rest = &self.s[self.i..];
        self.i = self.s.len() - rest.trim_start_matches([' ', '\t', '\r', '\n']).len();
        self.s[self.i..].chars().next()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.s[self.i..].chars().next()?;
        self.i += c.len_utf8();
        Some(c)
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        let h = self.s.get(at..at + 4)?;
        h.bytes().all(|b| b.is_ascii_hexdigit()).then(|| u32::from_str_radix(h, 16).ok())?
    }

    fn string(&mut self) -> Option<String> {
        let quote = self.next()?;
        let mut out = String::new();
        loop {
            let c = self.next()?;
            if c == quote {
                return Some(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let e = self.next()?;
            if e == 'u' {
                let mut v = self.hex4(self.i)?;
                self.i += 4;
                if (0xd800..0xdc00).contains(&v) && self.s[self.i..].starts_with("\\u") {
                    if let Some(low) = self.hex4(self.i + 2).filter(|l| (0xdc00..0xe000).contains(l)) {
                        v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                        self.i += 6;
                    }
                }
                out.push(char::from_u32(v).unwrap_or('\u{fffd}'));
                continue;
            }
            out.push(match e {
                '"' | '\'' | '\\' | '/' => e,
                'b' => '\u{8}',
                'f' => '\u{c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                _ => return None,
            });
        }
    }

    fn value(&mut self, depth: usize) -> Option<Json> {
        if depth > 64 {
            return None;
        }
        match self.peek()? {
            '{' => self.object(depth + 1),
            '[' => self.array(depth + 1),
            '"' | '\'' => self.string().map(Json::Str),
            _ => {
                let rest = &self.s[self.i..];
                let end = rest.find(|c| space(c) || matches!(c, ',' | ']' | '}' | ':')).unwrap_or(rest.len());
                let word = &rest[..end];
                self.i += end;
                match word {
                    "true" | "True" => Some(Json::Bool(true)),
                    "false" | "False" => Some(Json::Bool(false)),
                    "null" | "None" => Some(Json::Null),
                    "" => None,
                    _ => loads(word),
                }
            }
        }
    }

    fn object(&mut self, depth: usize) -> Option<Json> {
        self.i += 1;
        let mut out = Vec::new();
        let mut at = HashMap::new();
        loop {
            match self.peek() {
                None => return Some(Json::Obj(out)),
                Some('}') => {
                    self.i += 1;
                    return Some(Json::Obj(out));
                }
                Some(',') => self.i += 1,
                Some('"' | '\'') => {
                    let key = self.string()?;
                    match self.peek() {
                        Some(':') => {
                            self.i += 1;
                            let v = self.value(depth)?;
                            put(&mut out, &mut at, key, v);
                        }
                        None | Some(',' | '}') => {} // a bare string where a member belongs is dropped
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }

    fn array(&mut self, depth: usize) -> Option<Json> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None => return Some(Json::Arr(out)),
                Some(']') => {
                    self.i += 1;
                    return Some(Json::Arr(out));
                }
                Some(',') => self.i += 1,
                _ => {
                    out.push(self.value(depth)?);
                    if !matches!(self.peek(), None | Some(',' | ']')) {
                        return None;
                    }
                }
            }
        }
    }
}

/// The array or object `text` was meant to be.
fn lenient_json(text: &str) -> Option<Json> {
    let mut t = strip(text);
    if let Some(end) = json_fence(t) {
        t = t[end..].trim_end_matches(space);
        if let Some(x) = t.strip_suffix("```") {
            t = x.trim_end_matches(space);
        }
    }
    if !t.starts_with(['[', '{']) || (t.len() > LENIENT_MAX && t.chars().count() > LENIENT_MAX) {
        return None;
    }
    let mut r = Lenient { s: t, i: 0 };
    let v = r.value(0)?;
    t[r.i..].trim_matches([']', '}', ')', ' ', '\t', '\r', '\n']).is_empty().then_some(v)
}

/// A parameter's text -> its value by the declared type: JSON when it reads; a damaged array or object is read
/// leniently; else the text itself.
fn coerce_value(value: &str, declared: Decl) -> Json {
    let text = || Json::str(value);
    if declared == Decl::Str {
        return text();
    }
    match loads(value) {
        Some(Json::Str(s)) if declared == Decl::Container && lstrip(&s).starts_with(['[', '{']) => {
            loads(&s).unwrap_or_else(|| coerce_value(&s, declared))
        }
        Some(v) => v,
        None if !lstrip(value).starts_with(['[', '{', '`']) || declared == Decl::StrUnion => text(),
        None => lenient_json(value).unwrap_or_else(text),
    }
}

/// `text` as `json.dumps` writes it inside the quotes (ASCII only).
fn ascii_escape(text: &str, out: &mut String) {
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
}

fn ascii_json(text: &str, out: &mut String) {
    out.push('"');
    ascii_escape(text, out);
    out.push('"');
}
