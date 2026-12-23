//! The routes: chat completions, completions, messages (Anthropic), models, health, metrics.

use crate::chat::{ApiError, ChatInput, Effort, Piece, ReplyParser, Template};
use crate::control::{Act, Rules, Seen, StopStrings, Watch, WatchCfg};
use crate::family::{Family, Splitter};
use crate::http::{Conn, Handler, Limits, Reply, Request, Server};
use crate::messages::{self, Messages};
use crate::metrics::{now_s, Metrics, Record};
use crate::picture::{self, Source};
use crate::template_ds::DeepSeek;
use ds_core::engine::{Control, DoneReason, Engine, Event, Job, JobHandle, JobStats, Picture, PromptUnit, SubmitError, TokenOut};
use ds_core::json::Style;
use ds_core::Json;
use ds_sample::SamplerConfig;
use ds_tok::{StreamDecoder, Tokenizer};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::net::{IpAddr, ToSocketAddrs};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Positions kept free at the end of the context.
pub const CTX_SLACK: u32 = 8;
/// A prompt with no more than this left to read reports no progress.
const PP_DONE_TAIL: u32 = 64;
/// How often a waiting reply looks at its client.
const TICK: Duration = Duration::from_millis(100);
const MAX_TOP_LOGPROBS: i64 = 20;
/// Strings in `stop`, as OpenAI has it, and in `stop_sequences`; characters of one. Each is looked for at every token.
const MAX_STOP: usize = 4;
const MAX_STOP_SEQUENCES: usize = 32;
const STOP_CHARS: usize = 512;

#[derive(Clone, Debug)]
pub struct ApiCfg {
    /// The model family behind the chat format; `None` = a format that only has [`Template`] (the fake one).
    pub family: Option<Family>,
    pub model: String,
    /// Other names the model is listed and answers under.
    pub aliases: Vec<String>,
    /// Empty = no key; then the `Host` and `Origin` checks apply.
    pub api_keys: Vec<String>,
    /// Host names answered to besides IP addresses and localhost; `.example.com` takes every name below, `*` all.
    pub allowed_hosts: Vec<String>,
    /// Origins of web pages that may call `/v1/*`; `*` = any.
    pub cors_origins: Vec<String>,
    /// Pictures are taken.
    pub images: bool,
    /// The thinking level of a request that names none.
    pub default_effort: Option<Effort>,
    /// Sampling fields (by their request names) for requests that leave them out.
    pub sampling: Json,
    /// A stream with nothing to say sends a comment this often.
    pub keepalive: Duration,
    /// `max_tokens` beyond the room left is shortened instead of refused.
    pub fit_max_tokens: bool,
    /// A line for every finished request on the standard error output.
    pub log: bool,
    /// Characters of messages and tools together; more are refused before anything is done with them. More than a million tokens of any
    /// ordinary text.
    pub max_prompt_chars: usize,
}

impl Default for ApiCfg {
    fn default() -> ApiCfg {
        ApiCfg {
            family: None,
            model: "deepseek-v4.1-flash".into(),
            aliases: Vec::new(),
            api_keys: Vec::new(),
            allowed_hosts: Vec::new(),
            cors_origins: Vec::new(),
            images: true,
            default_effort: None,
            sampling: Json::Obj(Vec::new()),
            keepalive: Duration::from_secs(10),
            fit_max_tokens: true,
            log: false,
            max_prompt_chars: 4_500_000,
        }
    }
}

pub struct Api {
    pub cfg: ApiCfg,
    pub engine: Arc<dyn Engine>,
    pub tok: Arc<Tokenizer>,
    pub template: Box<dyn Template>,
    pub metrics: Metrics,
    bind: String,
}

impl Api {
    pub fn new(cfg: ApiCfg, engine: Arc<dyn Engine>, tok: Arc<Tokenizer>, template: Box<dyn Template>) -> Api {
        let metrics = Metrics::new(cfg.log);
        Api { cfg, engine, tok, template, metrics, bind: String::new() }
    }

    /// The server of one model family, with its chat format.
    pub fn of(family: Family, mut cfg: ApiCfg, engine: Arc<dyn Engine>, tok: Arc<Tokenizer>) -> Api {
        cfg.family = Some(family);
        Api::new(cfg, engine, tok, family.template())
    }

    fn takes_pictures(&self) -> bool {
        self.cfg.images && self.cfg.family.is_none_or(Family::pictures)
    }

    /// The model card's sampling under the config's.
    fn sampling_defaults(&self, family: Family, thinking: bool, req: &Json) -> Json {
        let temperature = |j: &Json| j.given("temperature").and_then(Json::as_f64);
        let greedy = temperature(req).or_else(|| temperature(&self.cfg.sampling)).is_some_and(|t| t <= 0.0);
        let mut out = Json::Obj(Vec::new());
        // a request for greedy decoding does not get the card's penalty
        for (k, v) in family.card(thinking).into_iter().filter(|(k, _)| !(greedy && k.ends_with("penalty"))) {
            out.set(k, v);
        }
        for (k, v) in self.cfg.sampling.as_obj().unwrap_or(&[]) {
            out.set(k, v.clone());
        }
        out
    }

    /// Listens on `addr` (`127.0.0.1:port`; port 0 picks a free one).
    pub fn serve(mut self, addr: &str, limits: Limits) -> io::Result<(Server, Arc<Api>)> {
        let first = addr.to_socket_addrs()?.next().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no address"))?;
        self.bind = if first.ip().is_unspecified() { String::new() } else { first.ip().to_string() };
        let api = Arc::new(self);
        let server = Server::start(first, limits, api.clone())?;
        Ok((server, api))
    }
}

// ---------------------------------------------------------------------------------------------- errors

/// An [`ApiError`] with what only this layer knows.
#[derive(Debug)]
pub(crate) struct Fail {
    pub err: ApiError,
    code: Option<&'static str>,
    retry_after: Option<u32>,
}

impl From<ApiError> for Fail {
    fn from(err: ApiError) -> Fail {
        Fail { err, code: None, retry_after: None }
    }
}

fn fail(status: u16, kind: &'static str, message: impl Into<String>) -> Fail {
    ApiError { status, kind, message: message.into(), param: None }.into()
}

fn error_json(kind: &str, message: &str, param: Option<&str>, code: Option<&str>) -> Json {
    let opt = |v: Option<&str>| v.map_or(Json::Null, Json::str);
    Json::obj([(
        "error",
        Json::obj([("message", Json::str(message)), ("type", Json::str(kind)), ("param", opt(param)), ("code", opt(code))]),
    )])
}

fn json_reply(status: u16, body: &Json) -> Reply {
    Reply::new(status, "application/json", body.dump(Style::Python))
}

fn fail_reply(f: &Fail) -> Reply {
    refusal(f, &error_json(f.err.kind, &f.err.message, f.err.param.as_deref(), f.code))
}

fn refusal(f: &Fail, body: &Json) -> Reply {
    let mut r = json_reply(f.err.status, body);
    if let Some(s) = f.retry_after {
        r.headers.push(("Retry-After", s.to_string()));
    }
    r
}

fn error(status: u16, kind: &'static str, message: impl Into<String>) -> Reply {
    fail_reply(&fail(status, kind, message))
}

// ---------------------------------------------------------------------------------------------- guards

fn host_name(value: &str) -> String {
    let mut v = value.trim().to_lowercase();
    if let Some(rest) = v.strip_prefix('[') {
        return match rest.split_once(']') {
            Some((name, tail)) if tail.is_empty() || tail.strip_prefix(':').is_some_and(is_digits) => name.to_string(),
            _ => String::new(),
        };
    }
    match v.matches(':').count() {
        0 => {}
        1 => {
            let (name, port) = v.split_once(':').unwrap_or((&v, ""));
            if !is_digits(port) {
                return String::new();
            }
            v = name.to_string();
        }
        _ => return v,
    }
    let v = v.trim_end_matches('.');
    if v.chars().all(|c| c.is_alphanumeric() || "-._".contains(c)) {
        v.to_string()
    } else {
        String::new()
    }
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

impl Api {
    fn known_name(&self, name: &str) -> bool {
        ["localhost", "127.0.0.1", "::1"].contains(&name)
            || (!self.bind.is_empty() && name == self.bind)
            || self.cfg.allowed_hosts.iter().any(|h| {
                h.eq_ignore_ascii_case(name) || (h.starts_with('.') && (name.ends_with(&h.to_lowercase()) || name == &h[1..]))
            })
    }

    /// Against DNS rebinding: only names this server answers to.
    fn host_allowed(&self, host: Option<&str>) -> bool {
        let host = host.unwrap_or("");
        if self.cfg.allowed_hosts.iter().any(|h| h == "*") || host.trim().is_empty() {
            return true;
        }
        let name = host_name(host);
        !name.is_empty() && (name.parse::<IpAddr>().is_ok() || name.ends_with(".localhost") || self.known_name(&name))
    }

    /// A browser page that may use the model without a key.
    fn origin_allowed(&self, origin: &str, host: Option<&str>) -> bool {
        let origin = origin.trim().trim_end_matches('/');
        if self.cfg.cors_origins.iter().any(|o| o == origin || o == "*") {
            return true;
        }
        let low = origin.to_lowercase();
        let Some((scheme, rest)) = low.split_once("://").filter(|(s, _)| !s.is_empty()) else { return false };
        // No web site can send another scheme (an extension, an app).
        if scheme != "http" && scheme != "https" {
            return true;
        }
        if host.is_some_and(|h| rest == h.trim().to_lowercase()) {
            return true;
        }
        let name = host_name(rest);
        !name.is_empty() && (name.ends_with(".localhost") || self.known_name(&name))
    }

    fn authorized(&self, req: &Request) -> bool {
        if self.cfg.api_keys.is_empty() {
            return true;
        }
        let auth = req.header("authorization").unwrap_or("");
        let given = match auth.get(..7) {
            Some(p) if p.eq_ignore_ascii_case("bearer ") => auth[7..].trim(),
            _ => req.header("x-api-key").unwrap_or(""),
        };
        // Header bytes came in one per character; a key arrives as UTF-8 from most clients, as Latin-1 from some.
        let raw: Vec<u8> = given.chars().map(|c| c as u32 as u8).collect();
        let same = |k: &[u8]| k.len() == raw.len() && k.iter().zip(&raw).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        let mut ok = false;
        for k in &self.cfg.api_keys {
            ok |= same(k.as_bytes());
            if k.chars().all(|c| (c as u32) < 256) {
                ok |= same(&k.chars().map(|c| c as u32 as u8).collect::<Vec<_>>());
            }
        }
        ok
    }

    fn cors(&self, req: &Request) -> Vec<(&'static str, String)> {
        if self.cfg.cors_origins.is_empty() || !req.target.starts_with("/v1/") {
            return Vec::new();
        }
        let origin = req.header("origin").unwrap_or("").trim_end_matches('/');
        let mut h = Vec::new();
        let allow = if self.cfg.cors_origins.iter().any(|o| o == "*") {
            "*"
        } else if !origin.is_empty() && self.cfg.cors_origins.iter().any(|o| o == origin) {
            h.push(("Vary", "Origin".to_string()));
            origin
        } else {
            return Vec::new();
        };
        h.push(("Access-Control-Allow-Origin", allow.to_string()));
        h.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS".to_string()));
        let asked = req.header("access-control-request-headers").filter(|a| !a.is_empty());
        h.push(("Access-Control-Allow-Headers", asked.unwrap_or("Authorization, Content-Type, x-api-key").to_string()));
        h.push(("Access-Control-Max-Age", "600".to_string()));
        h
    }
}

// ---------------------------------------------------------------------------------------------- fields

fn truthy(v: Option<&Json>) -> bool {
    match v {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(Json::Int(t)) => t != "0",
        Some(Json::Float(f)) => *f != 0.0,
        Some(Json::Str(s)) => !s.is_empty(),
        Some(Json::Arr(a)) => !a.is_empty(),
        Some(Json::Obj(o)) => !o.is_empty(),
    }
}

/// A value as Python's `repr` shows it in the Strata server's messages.
fn repr(v: &Json) -> String {
    match v {
        Json::Str(s) => format!("'{}'", s.chars().take(200).collect::<String>()),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        v => v.dump(Style::Python).chars().take(200).collect(),
    }
}

/// Characters of all strings in a value but for pictures.
fn chars(v: &Json) -> usize {
    match v {
        Json::Str(s) if s.starts_with("data:") => 0,
        Json::Str(s) => s.chars().count(),
        Json::Arr(a) => a.iter().map(chars).sum(),
        Json::Obj(o) => o.iter().map(|(k, v)| k.len() + chars(v)).sum(),
        _ => 0,
    }
}

/// A list of objects; some clients send it encoded once more, as a string.
pub(crate) fn object_list(value: Option<&Json>, name: &str) -> Result<Vec<Json>, ApiError> {
    let bad = || ApiError::field(name, format!("{name} must be a list of objects"));
    let list = match value {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Str(s)) => Json::parse(s)
            .map_err(|_| ApiError::field(name, format!("{name} must be a list of objects (a string was sent that is not JSON)")))?,
        Some(v) => v.clone(),
    };
    match list {
        Json::Arr(a) if a.iter().all(|m| m.as_obj().is_some()) => Ok(a),
        _ => Err(bad()),
    }
}

fn image_source(part: &Json) -> String {
    let text = |v: Option<&Json>| v.and_then(Json::as_str).unwrap_or("").to_string();
    if part.get("type").and_then(Json::as_str) == Some("image") {
        let Some(src) = part.get("source") else { return String::new() };
        if src.get("type").and_then(Json::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Json::as_str).unwrap_or("image/png");
            return format!("data:{media};base64,{}", text(src.get("data")));
        }
        return text(src.get("url"));
    }
    match part.get("image_url") {
        Some(o @ Json::Obj(_)) => text(o.get("url")),
        v => text(v),
    }
}

/// A picture of the request: message, content part, address.
struct Found {
    message: usize,
    part: usize,
    url: String,
}

/// The messages, checked, and the pictures in the order they appear.
///
/// `lenient`: the DeepSeek server reads an object as empty content, and passes a text that is no string on to the
/// template when the message also has a picture.
fn messages(req: &Json, lenient: bool) -> Result<(Vec<Json>, Vec<Found>), ApiError> {
    let mut list = object_list(req.get("messages"), "messages")?;
    let mut pictures = Vec::new();
    for (i, m) in list.iter_mut().enumerate() {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("");
        let takes_pictures = matches!(role, "user" | "tool" | "assistant");
        match m.get("content") {
            None | Some(Json::Null) | Some(Json::Str(_)) => {}
            Some(Json::Obj(_)) if lenient => {}
            Some(Json::Arr(parts)) => {
                let is_picture = |p: &Json| matches!(p.get("type").and_then(Json::as_str), Some("image_url" | "input_image" | "image"));
                let checked = !(lenient && takes_pictures && parts.iter().any(is_picture));
                for (n, part) in parts.iter().enumerate() {
                    let kind = part.get("type").and_then(Json::as_str);
                    if takes_pictures && is_picture(part) {
                        pictures.push(Found { message: i, part: n, url: image_source(part) });
                    } else if checked && matches!(kind, None | Some("text" | "input_text")) && part.get("text").is_some_and(|t| t.as_str().is_none()) {
                        return Err(ApiError::field("messages", format!("messages[{i}].content: a part's text must be a string")));
                    }
                }
            }
            Some(_) => {
                return Err(ApiError::field("messages", format!("messages[{i}].content must be a string or a list of parts")));
            }
        }
        if truthy(m.get("tool_calls")) {
            let calls = object_list(m.get("tool_calls"), "tool_calls")?;
            if calls.iter().any(|c| c.get("function").is_some_and(|f| f.as_obj().is_none())) {
                return Err(ApiError::bad("tool_calls must be a list of objects (each with a \"function\" object)"));
            }
            m.set("tool_calls", Json::Arr(calls));
        }
    }
    Ok((list, pictures))
}

/// A part of a message's content becomes a note that its picture was left out.
fn omit(message: &mut Json, part: usize, why: &str) {
    let Json::Obj(fields) = message else { return };
    for (key, value) in fields {
        if let (true, Json::Arr(parts)) = (key == "content", value) {
            if let Some(p) = parts.get_mut(part) {
                *p = Json::obj([("type", Json::str("text")), ("text", Json::str(format!("[image omitted: {why}]")))]);
            }
        }
    }
}

/// Reads the pictures. One a tool returned that cannot be read, or is over the request's limits, becomes a note
/// (a client sends its whole history each turn); any other such picture refuses the request.
fn read_pictures(messages: &mut [Json], found: &[Found], images: bool) -> Result<Vec<Picture>, ApiError> {
    let tool: Vec<bool> = found.iter().map(|f| messages[f.message].get("role").and_then(Json::as_str) == Some("tool")).collect();
    let mut notes: Vec<Option<String>> = vec![None; found.len()];
    let at: Vec<usize> = (0..found.len()).filter(|&i| tool[i]).collect();
    let mut out = Vec::new();
    if !images {
        if at.len() < found.len() {
            return Err(ApiError::bad("this server was started without pictures, so it cannot read images"));
        }
        notes.fill(Some("this server has no image encoder".into()));
    } else {
        let sources: Vec<Source> = found.iter().map(|f| Source::new(&f.url)).collect();
        let tools: Vec<&Source> = at.iter().map(|&i| &sources[i]).collect();
        let others: Vec<&Source> = (0..found.len()).filter(|&i| !tool[i]).map(|i| &sources[i]).collect();
        for (k, why) in picture::tool_picture_notes(&tools, &others) {
            notes[at[k]] = Some(why);
        }
        let kept: Vec<usize> = (0..found.len()).filter(|&i| notes[i].is_none()).collect();
        let sources: Vec<&Source> = kept.iter().map(|&i| &sources[i]).collect();
        picture::check_request(&sources)?;
        let fatal: Vec<bool> = kept.iter().map(|&i| !tool[i]).collect();
        // what was not started is behind the failure that ends the loop
        for (&i, read) in kept.iter().zip(picture::load_all(&sources, &fatal).into_iter().map_while(|r| r)) {
            match read {
                Ok(p) => out.push(p),
                Err(e) if tool[i] => notes[i] = Some(e.message),
                Err(e) => return Err(e),
            }
        }
    }
    for (f, why) in found.iter().zip(&notes) {
        if let Some(why) = why {
            omit(&mut messages[f.message], f.part, why);
        }
    }
    Ok(out)
}

fn tools(req: &Json) -> Result<Vec<Json>, ApiError> {
    let shape = "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}";
    if !truthy(req.get("tools")) {
        return Ok(Vec::new());
    }
    let list = object_list(req.get("tools"), "tools")
        .map_err(|_| ApiError::field("tools", format!("tools must be a list of tool objects, each {shape}")))?;
    list.into_iter()
        .enumerate()
        .map(|(i, t)| {
            let wrapped = t.get("type").and_then(Json::as_str) == Some("function") && t.get("function").is_some();
            let f = if wrapped { t.get("function").unwrap_or(&t) } else { &t };
            let name = f.get("name").and_then(Json::as_str).unwrap_or("");
            if name.is_empty() {
                return Err(ApiError::field("tools", format!("tools[{i}] has no name: each tool must be {shape}")));
            }
            if f.given("parameters").is_some_and(|p| p.as_obj().is_none()) {
                let message = format!("tools[{i}] ({name}): \"parameters\" must be an object (the JSON schema of its parameters)");
                return Err(ApiError::field("tools", message));
            }
            Ok(match t {
                // this mark is for the tools that `messages.rs` keeps out of the prompt
                Json::Obj(o) if wrapped => Json::Obj(o.into_iter().filter(|(k, _)| k != "defer_loading").collect()),
                t => Json::obj([("type", Json::str("function")), ("function", t)]),
            })
        })
        .collect()
}

/// A level as a client writes it, and the number it wrote; `numbers`: the family takes 1..=100.
fn effort_of(v: &Json, numbers: bool) -> Result<Option<(Effort, Option<u32>)>, ApiError> {
    let unknown = || ApiError::bad(format!("unknown reasoning effort {}: use none, low, medium or high, max or 1..100", repr(v)));
    let word = |e| Ok(Some((e, None)));
    match v {
        Json::Null => return Ok(None),
        Json::Str(s) if s.is_empty() => return Ok(None),
        Json::Bool(false) => return word(Effort::Off),
        // The levels: low 25, medium 50, high 75, xhigh 100.
        Json::Int(_) => {
            let level = match v.as_i64().filter(|_| numbers) {
                Some(1..=25) => Effort::Low,
                Some(26..=50) => Effort::Medium,
                Some(51..=75) => Effort::High,
                Some(76..=100) => Effort::XHigh,
                _ => return Err(unknown()),
            };
            return Ok(Some((level, v.as_i64().map(|n| n as u32))));
        }
        _ => {}
    }
    word(match v.as_str().ok_or_else(unknown)?.trim().to_lowercase().as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => Effort::Off,
        "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        "xhigh" => Effort::XHigh,
        "max" | "maximum" => Effort::Max,
        _ => return Err(unknown()),
    })
}

/// The level a request names.
#[derive(Clone, Copy, Default)]
struct Level {
    effort: Option<Effort>,
    /// The number written, for a template that takes it as it is.
    number: Option<u32>,
    /// The request itself says "max": only that thinks without a budget.
    named_max: bool,
}

/// `reasoning_effort`, else `reasoning.effort`, then `chat_template_kwargs` over both.
fn effort(req: &Json, numbers: bool) -> Result<Level, ApiError> {
    let given = req.given("reasoning_effort").filter(|v| v.as_str() != Some(""));
    let nested = req.get("reasoning").and_then(|r| r.get("effort"));
    let mut level = match given.or(nested) {
        Some(v) => effort_of(v, numbers)?,
        None => None,
    };
    if truthy(req.get("chat_template_kwargs")) {
        let kwargs = req.get("chat_template_kwargs").and_then(Json::as_obj);
        let kwargs = kwargs.ok_or_else(|| ApiError::field("chat_template_kwargs", "chat_template_kwargs must be an object"))?;
        for (k, v) in kwargs {
            let off = level.is_some_and(|l| l.0 == Effort::Off);
            if k == "enable_thinking" && !truthy(Some(v)) {
                level = Some((Effort::Off, None));
            } else if k == "reasoning_effort" && !off {
                level = effort_of(v, numbers)?.or(level);
            }
        }
    }
    let kwarg = req.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort"));
    let said = [kwarg, given, nested].into_iter().flatten().find(|v| !v.is_null() && v.as_str() != Some(""));
    let named_max = said.and_then(Json::as_str).is_some_and(|s| matches!(s.trim().to_lowercase().as_str(), "max" | "maximum"));
    Ok(Level { effort: level.map(|l| l.0), number: level.and_then(|l| l.1), named_max })
}

const SAMPLING: [(&str, bool); 9] = [
    ("temperature", false),
    ("top_p", false),
    ("min_p", false),
    ("presence_penalty", false),
    ("frequency_penalty", false),
    ("repetition_penalty", false),
    ("top_k", true),
    ("penalty_last_n", true),
    ("seed", true),
];

/// A sampling field's number; a numeric string is read. `None` for a missing or null field.
fn number(v: Option<&Json>, key: &str, integer: bool) -> Result<Option<f64>, ApiError> {
    let wrong = |what: &str| ApiError::field(key, format!("{key}: {what}"));
    let kind = if integer { "an integer" } else { "a number" };
    let x = match v {
        None | Some(Json::Null) => return Ok(None),
        Some(Json::Int(t)) => t.parse::<f64>().map_err(|_| wrong(kind))?,
        Some(Json::Float(f)) if !integer => *f,
        Some(Json::Str(s)) => {
            let x: f64 = s.trim().parse().map_err(|_| wrong(kind))?;
            if !x.is_finite() || (integer && x.fract() != 0.0) {
                return Err(wrong(kind));
            }
            x
        }
        Some(_) => return Err(wrong(kind)),
    };
    if !x.is_finite() {
        return Err(wrong("a finite number"));
    }
    let most = if key == "seed" { u64::MAX as f64 } else { i64::MAX as f64 };
    if x.abs() > most {
        return Err(wrong(&format!("{kind} of at most {}", if key == "seed" { u64::MAX } else { i64::MAX as u64 })));
    }
    Ok(Some(x))
}

fn random() -> u64 {
    RandomState::new().build_hasher().finish()
}

fn logit_bias(v: Option<&Json>, vocab: usize) -> Result<Vec<(u32, f32)>, ApiError> {
    let bad = |m: &str| ApiError::field("logit_bias", format!("logit_bias: {m}"));
    let entries: Vec<(Json, &Json, bool)> = match v {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Obj(o)) => o.iter().map(|(k, b)| (Json::str(k.clone()), b, false)).collect(),
        Some(Json::Arr(a)) => a
            .iter()
            .map(|e| match e.as_arr() {
                Some([t, b]) => Ok((t.clone(), b, true)),
                _ => Err(bad("each entry must be [token_id, bias]")),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(bad("expected an object or a list of [token_id, bias] pairs")),
    };
    let (mut out, mut seen) = (Vec::new(), HashSet::new());
    for (token, bias, pair) in entries {
        let text = match &token {
            Json::Str(s) | Json::Int(s) if is_digits(s) => s,
            _ => return Err(bad("token IDs must be non-negative integers")),
        };
        let id = text.parse::<u32>().ok().filter(|&id| id <= i32::MAX as u32 && (id as usize) < vocab);
        let id = id.ok_or_else(|| bad("token ID outside the model vocabulary"))?;
        if !seen.insert(id) {
            return Err(bad("duplicate token ID"));
        }
        let value = match bias {
            Json::Bool(false) if pair => Some(-100.0),
            Json::Int(_) | Json::Float(_) => bias.as_f64().filter(|b| (-100.0..=100.0).contains(b)),
            _ => None,
        };
        let value = value.ok_or_else(|| bad("biases must be finite numbers between -100 and 100; false is a pair-list ban"))?;
        out.push((id, value as f32));
    }
    if out.iter().filter(|e| e.1 == -100.0).count() == vocab {
        return Err(bad("cannot ban the entire vocabulary"));
    }
    out.sort_by_key(|e| e.0);
    Ok(out)
}

fn sampling(req: &Json, defaults: &Json, vocab: usize) -> Result<SamplerConfig, ApiError> {
    // llama.cpp's names for two of the fields; the OpenAI-style name wins.
    let mut req = req.clone();
    if req.given("repetition_penalty").is_none() {
        if let Some(v) = req.given("repeat_penalty").cloned() {
            req.set("repetition_penalty", v);
        }
    }
    if req.given("penalty_last_n").is_none() {
        if let Some(v) = req.get("repeat_last_n").filter(|v| matches!(v, Json::Int(_)) && v.as_i64().is_some_and(|n| n > 0)).cloned() {
            req.set("penalty_last_n", v);
        }
    }
    let mut got = [None; SAMPLING.len()];
    for (slot, (key, integer)) in got.iter_mut().zip(SAMPLING) {
        *slot = match number(req.get(key), key, integer)? {
            Some(x) => Some(x),
            None => number(defaults.get(key), key, integer)?,
        };
    }
    let [temperature, top_p, min_p, presence, frequency, repetition, top_k, last_n, seed] = got;
    let small = |x: f64| x.clamp(-1e30, 1e30) as f32;
    let temperature = small(temperature.unwrap_or(1.0).max(0.0));
    let top_p = match top_p {
        Some(p) if p < 1.0 => (p as f32).max(f32::MIN_POSITIVE),
        _ => 1.0,
    };
    let repeat_penalty = repetition.map(small).filter(|&r| r > 0.0).unwrap_or(1.0);
    let frequency_penalty = small(frequency.unwrap_or(0.0));
    let presence_penalty = small(presence.unwrap_or(0.0));
    let penalized = repeat_penalty != 1.0 || frequency_penalty != 0.0 || presence_penalty != 0.0;
    // The exact integer: a 64-bit seed does not survive a float.
    let seed = match req.given("seed") {
        Some(Json::Int(t)) => t.parse::<u64>().ok(),
        Some(Json::Str(t)) if t.trim().parse::<u64>().is_ok() => t.trim().parse().ok(),
        _ => seed.filter(|&s| s > 0.0).map(|s| s as u64),
    };
    Ok(SamplerConfig {
        temperature,
        top_k: match top_k {
            Some(k) if (1.0..=64.0).contains(&k) => k as usize,
            Some(k) if k >= 0.0 => 64,
            _ => 0,
        },
        top_p,
        min_p: min_p.filter(|&m| m > 0.0 && m <= 1.0).map_or(0.0, |m| m as f32),
        repeat_penalty,
        frequency_penalty,
        presence_penalty,
        penalty_window: match (penalized, last_n) {
            (false, _) => 0,
            (true, Some(n)) if n > 0.0 => n as usize,
            (true, _) => 64,
        },
        logit_bias: logit_bias(req.get("logit_bias"), vocab)?,
        seed: seed.filter(|&s| s > 0).unwrap_or_else(random),
    })
}

fn stop_strings(req: &Json) -> Result<Vec<String>, ApiError> {
    let strings = |v: &Json| v.as_arr().and_then(|a| a.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<Vec<_>>>());
    let list = if let Some(stop) = req.given("stop") {
        let bad = || ApiError::field("stop", "stop must be a string or a list of strings");
        let list = match stop.as_str() {
            Some(s) => vec![s.to_string()],
            None => strings(stop).ok_or_else(bad)?,
        };
        if list.len() > MAX_STOP {
            return Err(ApiError::field("stop", format!("stop takes at most {MAX_STOP} strings")));
        }
        list
    } else if let Some(stop) = req.given("stop_sequences") {
        let list = strings(stop).ok_or_else(|| ApiError::field("stop_sequences", "stop_sequences must be a list of strings"))?;
        if list.len() > MAX_STOP_SEQUENCES {
            return Err(ApiError::field("stop_sequences", format!("stop_sequences takes at most {MAX_STOP_SEQUENCES} strings here")));
        }
        list
    } else {
        Vec::new()
    };
    if list.iter().any(|s| s.chars().count() > STOP_CHARS) {
        return Err(ApiError::field("stop", format!("a stop string is at most {STOP_CHARS} characters here")));
    }
    Ok(list.into_iter().filter(|s| !s.is_empty()).collect())
}

/// The fields both routes read.
struct Common {
    model: String,
    /// 0 or less = the rest of the context.
    max_tokens: i64,
    sampling: SamplerConfig,
    stops: Vec<String>,
    top_logprobs: Option<u32>,
    stream: bool,
    progress: bool,
    /// The request's own thinking budget; 0 = it asks for none.
    budget: Option<u32>,
}

impl Api {
    fn common(&self, req: &Json) -> Result<Common, ApiError> {
        let asked = req.get("model").and_then(Json::as_str);
        let model = asked.filter(|m| self.cfg.aliases.iter().any(|a| a == m)).unwrap_or(&self.cfg.model).to_string();
        let given = ["max_completion_tokens", "max_tokens"].into_iter().find(|k| truthy(req.get(k)));
        let max_tokens = match given.and_then(|k| req.get(k).map(|v| (k, v))) {
            None => 0,
            Some((k, v)) => {
                let n = match v {
                    Json::Int(t) => t.parse().ok().or(Some(if t.starts_with('-') { -1 } else { i64::MAX })),
                    Json::Float(f) if f.is_finite() => Some(*f as i64),
                    Json::Bool(_) => Some(1),
                    Json::Str(s) => s.trim().parse().ok(),
                    _ => None,
                };
                n.ok_or_else(|| ApiError::field(k, format!("{k}: an integer")))?
            }
        };
        let mut budget = None;
        for &key in self.cfg.family.unwrap_or(Family::DeepSeek).budget_fields() {
            let Some(v) = req.given(key) else { continue };
            let whole = match v {
                Json::Float(f) if f.fract() == 0.0 => Some(*f as i64),
                v => v.as_i64(),
            };
            let Some(n) = whole else {
                let message = format!("reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)", repr(v));
                return Err(ApiError::field(key, message));
            };
            budget = Some(n.clamp(0, u32::MAX as i64) as u32);
            break;
        }
        let top_logprobs = match req.get("logprobs") {
            Some(Json::Bool(true)) => Some(match req.get("top_logprobs") {
                Some(v @ Json::Int(_)) => v.as_i64().unwrap_or(0).clamp(0, MAX_TOP_LOGPROBS) as u32,
                _ => 0,
            }),
            Some(v @ Json::Int(_)) => v.as_i64().filter(|&k| k >= 0).map(|k| k.min(MAX_TOP_LOGPROBS) as u32),
            _ => None,
        };
        if top_logprobs.is_some() && truthy(req.get("allowed_token_ids")) {
            return Err(ApiError::field("allowed_token_ids", "allowed_token_ids is not supported by this server"));
        }
        Ok(Common {
            model,
            max_tokens,
            sampling: sampling(req, &self.cfg.sampling, self.tok.vocab_size())?,
            stops: stop_strings(req)?,
            top_logprobs,
            stream: truthy(req.get("stream")),
            progress: truthy(req.get("return_progress")),
            budget,
        })
    }

    /// The context of a loaded model.
    fn context(&self) -> Result<u32, Fail> {
        let s = self.engine.status();
        if !s.ready || s.context == 0 {
            return Err(starting());
        }
        Ok(s.context)
    }

    /// (In the words that Claude Code looks for.)
    fn not_too_long(&self, n: usize) -> Result<(), ApiError> {
        let most = self.cfg.max_prompt_chars;
        if n > most {
            return Err(ApiError::bad(format!("prompt is too long: {n} characters > {most} maximum")));
        }
        Ok(())
    }

    /// Most tokens to write for a prompt of `len` positions.
    fn fit(&self, len: usize, max_tokens: i64, ctx: u32) -> Result<u32, ApiError> {
        let room = ctx as i64 - CTX_SLACK as i64 - len as i64;
        let fit = self.cfg.fit_max_tokens;
        if max_tokens <= 0 || (fit && room < 1) {
            if room < 1 {
                return Err(ApiError::bad(format!(
                    "request exceeds the context window: prompt ({len} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated"
                )));
            }
            return Ok(room as u32);
        }
        if max_tokens <= room {
            return Ok(max_tokens as u32);
        }
        if fit {
            return Ok(room.max(1) as u32);
        }
        Err(ApiError::bad(format!(
            "request exceeds the context window: prompt ({len} tokens) + max tokens ({max_tokens}) exceeds the context ({ctx}); requests are never truncated. Send a smaller max_tokens (at most {} here)",
            room.max(0)
        )))
    }

    fn submit(&self, job: Job) -> Result<JobHandle, Fail> {
        self.engine.submit(job).map_err(|e| match e {
            SubmitError::Loading => starting(),
            SubmitError::Busy { .. } => Fail {
                code: Some("admission_full"),
                retry_after: Some(1),
                ..fail(429, "rate_limit_error", "the inference admission limit is full; retry later")
            },
            SubmitError::TooLong { got, max } => ApiError::bad(format!(
                "request exceeds the context window: prompt ({got} tokens) does not fit the context ({max}); requests are never truncated"
            ))
            .into(),
            SubmitError::Bad(m) => ApiError::bad(m).into(),
            SubmitError::Down(m) => fail(503, "server_error", m),
        })
    }
}

fn starting() -> Fail {
    Fail { retry_after: Some(5), ..fail(503, "server_error", "the engine is starting (a minute or two); try again shortly") }
}

// ---------------------------------------------------------------------------------------------- logprobs

struct Entry {
    token: String,
    logprob: f64,
    bytes: Vec<u8>,
    top: Vec<(String, f64, Vec<u8>)>,
}

/// The tokens' probabilities, matched to the pieces of text they spell.
pub(crate) struct Logprobs<'a> {
    tok: &'a Tokenizer,
    decoder: StreamDecoder<'a>,
    pending: Vec<Entry>,
}

fn six(x: f32) -> f64 {
    (x as f64 * 1e6).round() / 1e6
}

impl Logprobs<'_> {
    fn add(&mut self, t: &TokenOut) {
        if !t.logprob.is_finite() || t.top.iter().any(|x| !x.1.is_finite()) {
            return;
        }
        let bytes = |id| self.tok.token_bytes(id).unwrap_or(&[]).to_vec();
        let top = t.top.iter().map(|&(id, lp)| {
            let b = bytes(id);
            (String::from_utf8_lossy(&b).into_owned(), six(lp), b)
        });
        let top = top.collect();
        let token = self.decoder.push(t.id).unwrap_or_default();
        self.pending.push(Entry { token, logprob: six(t.logprob), bytes: bytes(t.id), top });
    }

    /// The entries whose tokens spell `text`, the next piece of the reply; all that wait if no run does.
    fn spell(&mut self, text: &str) -> Vec<Entry> {
        let mut at = vec![0];
        let mut joined = String::new();
        for e in &self.pending {
            joined += &e.token;
            at.push(joined.len());
        }
        let mut from = 0;
        while !text.is_empty() && from < joined.len() {
            let Some(i) = joined[from..].find(text).map(|i| i + from) else { break };
            if let Some(a) = at.iter().position(|&p| p == i) {
                if let Some(b) = (a + 1..at.len()).find(|&j| at[j] == i + text.len()) {
                    return self.pending.drain(..b).skip(a).collect();
                }
            }
            from = i + joined[i..].chars().next().map_or(1, char::len_utf8);
        }
        std::mem::take(&mut self.pending)
    }
}

fn bytes_json(b: &[u8]) -> Json {
    Json::arr(b.iter().map(|&x| Json::uint(x as u64)))
}

fn chat_logprob(e: &Entry) -> Json {
    let one = |token: &str, lp: f64, bytes: &[u8]| {
        vec![("token".to_string(), Json::str(token)), ("logprob".to_string(), Json::Float(lp)), ("bytes".to_string(), bytes_json(bytes))]
    };
    let mut o = one(&e.token, e.logprob, &e.bytes);
    o.push(("top_logprobs".to_string(), Json::arr(e.top.iter().map(|(t, lp, b)| Json::Obj(one(t, *lp, b))))));
    Json::Obj(o)
}

/// The legacy completions form of `entries`; `offset` counts the characters of the reply before them.
#[derive(Default)]
struct TextLogprobs {
    tokens: Vec<Json>,
    logprobs: Vec<Json>,
    top: Vec<Json>,
    offsets: Vec<Json>,
    offset: u64,
}

impl TextLogprobs {
    fn add(&mut self, entries: &[Entry]) {
        for e in entries {
            self.tokens.push(Json::str(e.token.clone()));
            self.logprobs.push(Json::Float(e.logprob));
            self.top.push(Json::Obj(e.top.iter().map(|(t, lp, _)| (t.clone(), Json::Float(*lp))).collect()));
            self.offsets.push(Json::uint(self.offset));
            self.offset += e.token.chars().count() as u64;
        }
    }

    fn take(&mut self) -> Json {
        let t = std::mem::take(&mut self.tokens);
        Json::obj([
            ("tokens", Json::Arr(t)),
            ("token_logprobs", Json::Arr(std::mem::take(&mut self.logprobs))),
            ("top_logprobs", Json::Arr(std::mem::take(&mut self.top))),
            ("text_offset", Json::Arr(std::mem::take(&mut self.offsets))),
        ])
    }
}

// ---------------------------------------------------------------------------------------------- one reply

/// The reply of a raw completion: all of it is text.
struct Raw;

impl ReplyParser for Raw {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        if text.is_empty() {
            Vec::new()
        } else {
            vec![Piece::Text(text.to_string())]
        }
    }
    fn finish(&mut self) -> Vec<Piece> {
        Vec::new()
    }
    fn in_thinking(&self) -> bool {
        false
    }
    fn has_calls(&self) -> bool {
        false
    }
}

impl Splitter for Raw {}

/// The parser of a chat format that is no [`Family`].
struct Plain(Box<dyn ReplyParser>);

impl ReplyParser for Plain {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        self.0.push(text)
    }
    fn finish(&mut self) -> Vec<Piece> {
        self.0.finish()
    }
    fn in_thinking(&self) -> bool {
        self.0.in_thinking()
    }
    fn has_calls(&self) -> bool {
        self.0.has_calls()
    }
}

impl Splitter for Plain {}

enum Step {
    Idle,
    Reading { done: u32, reused: u32, total: u32 },
    Out(Vec<Piece>),
    Done { finish: &'static str, stats: JobStats },
    Failed(String),
}

/// What limits a running reply: [`Watch`] and [`StopStrings`].
trait Guard {
    fn pass(&mut self, pieces: Vec<Piece>) -> (Vec<Piece>, bool);
    fn finish(&mut self) -> Vec<Piece>;
    fn token(&mut self, n: u32, id: u32, text: &str, in_thinking: bool, seen: Option<Seen>) -> Act;
    /// Token `n` is not to be read at all.
    fn one_too_many(&self, _n: u32, _id: u32) -> bool {
        false
    }
    /// The stop string that ended the reply.
    fn stopped(&self) -> Option<&str> {
        None
    }
}

struct Limited {
    watch: Watch,
    stops: StopStrings,
}

impl Guard for Limited {
    fn pass(&mut self, pieces: Vec<Piece>) -> (Vec<Piece>, bool) {
        self.stops.pass(pieces)
    }
    fn finish(&mut self) -> Vec<Piece> {
        self.stops.finish()
    }
    fn token(&mut self, n: u32, id: u32, text: &str, in_thinking: bool, seen: Option<Seen>) -> Act {
        self.watch.token_seen(n, id, text, in_thinking, seen)
    }
    fn one_too_many(&self, n: u32, id: u32) -> bool {
        self.watch.one_too_many(n, id)
    }
    fn stopped(&self) -> Option<&str> {
        self.stops.hit()
    }
}

/// Engine events in, pieces of the reply out.
struct Run<'a> {
    job: JobHandle,
    decoder: StreamDecoder<'a>,
    parser: Box<dyn Splitter>,
    rules: Box<dyn Guard>,
    tok: &'a Tokenizer,
    /// The call `tool_choice` demands, while it is still to be opened after the thinking.
    opening: Option<String>,
    /// Newlines the reply's text ends with, at most 2.
    newlines: usize,
    max_tokens: u32,
    /// Tokens written while thinking, for the families whose old server reports them in `usage`.
    reasoning: Option<u32>,
    stop_ids: Vec<u32>,
    logprobs: Option<Logprobs<'a>>,
    /// Number of the last token of the reply.
    n: u32,
    ready: VecDeque<TokenOut>,
    /// After a force: the token it goes back to, until the engine says that it is there; and how the job had ended before that.
    rewinding: Option<u32>,
    early: Option<(DoneReason, JobStats)>,
    /// This side ended the reply: `Some(true)` = cut by a limit.
    ended: Option<bool>,
    stop_hit: bool,
    done: Option<(DoneReason, JobStats)>,
    flushed: bool,
    over: bool,
}

impl Run<'_> {
    fn next(&mut self, wait: Duration) -> Step {
        let from = Instant::now();
        loop {
            // Tokens that make no piece (held back, ignored) must not keep the caller from its client.
            if from.elapsed() >= wait {
                return Step::Idle;
            }
            if let Some(t) = self.ready.pop_front() {
                match self.token(t) {
                    Ok(p) if p.is_empty() => continue,
                    Ok(p) => return Step::Out(p),
                    Err(e) => return Step::Failed(e),
                }
            }
            if let Some((reason, stats)) = self.done {
                if !std::mem::replace(&mut self.flushed, true) {
                    let p = self.flush();
                    if !p.is_empty() {
                        return Step::Out(p);
                    }
                }
                let finish = match (self.ended, self.stop_hit, reason) {
                    (Some(true), _, _) => "length",
                    (Some(false), _, _) | (_, true, _) => "stop",
                    (_, _, DoneReason::MaxTokens | DoneReason::ContextFull) => "length",
                    _ => "stop",
                };
                return Step::Done { finish, stats };
            }
            match self.job.events.recv_timeout(wait) {
                Ok(Event::Reading { done, reused, total }) => return Step::Reading { done, reused, total },
                Ok(Event::Token(t)) => {
                    // what the engine wrote before it saw the force may still arrive
                    if self.ended.is_none() && !self.stop_hit && self.rewinding.is_none() {
                        self.ready.push_back(t);
                    }
                }
                Ok(Event::Rewound { after }) => {
                    if self.rewinding == Some(after) {
                        self.rewinding = None;
                        self.early = None;
                    }
                }
                Ok(Event::Done { reason, stats }) => match self.rewinding {
                    // the job ended before it saw the force: it goes on
                    Some(_) if self.ended.is_none() => self.early = Some((reason, stats)),
                    _ => {
                        self.over = true;
                        self.done = Some((reason, stats));
                    }
                },
                Ok(Event::Failed(m)) => {
                    self.over = true;
                    return Step::Failed(m);
                }
                Err(RecvTimeoutError::Timeout) => return Step::Idle,
                Err(RecvTimeoutError::Disconnected) if self.early.is_some() => {
                    // it did not: the reply is what it was
                    self.over = true;
                    self.done = self.early.take();
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.over = true;
                    return Step::Failed("the engine stopped without finishing the reply".into());
                }
            }
        }
    }

    fn token(&mut self, t: TokenOut) -> Result<Vec<Piece>, String> {
        self.n += 1;
        if self.stop_ids.contains(&t.id) {
            return Ok(Vec::new());
        }
        if let Some(n) = &mut self.reasoning {
            *n += u32::from(self.parser.in_thinking());
        }
        // Counted as written; its text never reaches the parser, which may hold newlines back.
        if self.rules.one_too_many(self.n, t.id) {
            let _ = self.job.control.send(Control::End { after: self.n - 1 });
            self.ended = Some(true);
            self.ready.clear();
            return Ok(Vec::new());
        }
        if let Some(lp) = &mut self.logprobs {
            lp.add(&t);
        }
        let text = self.decoder.push(t.id).map_err(|e| e.to_string())?;
        self.newlines = match text.trim_end_matches('\n').len() {
            0 => (self.newlines + text.len()).min(2),
            kept => (text.len() - kept).min(2),
        };
        let pieces = self.parser.push(&text);
        if pieces.iter().any(|p| matches!(p, Piece::CallStart { .. })) {
            self.opening = None; // the model writes a call of its own
        }
        let (mut pieces, hit) = self.rules.pass(pieces);
        if hit {
            self.stop_hit = true;
            let _ = self.job.control.send(Control::End { after: self.n });
            self.ready.clear();
            return Ok(pieces);
        }
        let whole = self.decoder.pending_bytes() == 0;
        let seen = self.parser.holds().map(|(reasoning, look, clean)| Seen { reasoning, look: look && whole, clean: clean && whole });
        let back_to = match self.rules.token(self.n, t.id, &text, self.parser.in_thinking(), seen) {
            Act::Go => {
                self.open_call();
                return Ok(pieces);
            }
            Act::Force { ids, .. } if ids.is_empty() => return Ok(pieces),
            Act::Force { after, ids } => {
                self.opening = None; // the forced ids of a wrap carry it
                let _ = self.job.control.send(Control::Force { after, ids });
                self.rewinding = Some(after);
                after
            }
            Act::End { after, length } => {
                let _ = self.job.control.send(Control::End { after });
                self.ended = Some(length);
                // `after` below this token (one repeated too often): its text is not sent, but the Strata server
                // counts it as written.
                if after < self.n {
                    pieces.clear();
                }
                self.n
            }
        };
        self.ready.clear();
        if back_to < self.n {
            // Taken back: what went out stays out, this token's pieces have not gone yet.
            pieces.clear();
            self.n = back_to;
        }
        Ok(pieces)
    }

    /// The thinking ended on its own: the demanded call is opened here, after the blank line the template puts
    /// before a call.
    fn open_call(&mut self) {
        if !self.parser.at_call_point() || self.decoder.pending_bytes() > 0 {
            return;
        }
        let Some(opening) = self.opening.take() else { return };
        let ids = self.tok.encode(&("\n".repeat(2 - self.newlines) + &opening), true);
        self.ready.clear();
        if ids.len() >= self.max_tokens.saturating_sub(self.n) as usize {
            let _ = self.job.control.send(Control::End { after: self.n });
            self.ended = Some(true);
        } else {
            let _ = self.job.control.send(Control::Force { after: self.n, ids });
            self.rewinding = Some(self.n);
        }
    }

    fn end(&self, finish: &'static str, stats: JobStats) -> End<'_> {
        End { finish, stop: self.rules.stopped().filter(|_| self.stop_hit), written: self.n, reasoning: self.reasoning, stats }
    }

    fn flush(&mut self) -> Vec<Piece> {
        if self.stop_hit {
            return Vec::new();
        }
        // (A character cut in two at the end is dropped, as by the Strata server.)
        let natural = self.ended == Some(false) || self.ended.is_none() && matches!(self.done, Some((DoneReason::Stop, _)));
        let pieces = if natural { self.parser.finish() } else { self.parser.finish_cut() };
        let (mut out, hit) = self.rules.pass(pieces);
        if hit {
            // A stop string that only shows now still ends the reply as "stop".
            self.stop_hit = true;
        } else {
            out.extend(self.rules.finish());
        }
        out
    }
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        if !self.over {
            let _ = self.job.control.send(Control::Cancel);
        }
    }
}

/// Books the request into the metrics however it ends.
struct Tracker<'a> {
    metrics: &'a Metrics,
    started: Instant,
    record: Option<Record>,
}

impl Tracker<'_> {
    fn close(&mut self, finish: &'static str, stats: Option<JobStats>, output: u32) {
        if let Some(mut r) = self.record.take() {
            r.finish = finish;
            r.output_tokens = output;
            r.duration_s = self.started.elapsed().as_secs_f64();
            r.stats = stats.unwrap_or(r.stats);
            self.metrics.finished(r);
        }
    }

    fn first_token(&mut self) {
        let s = self.started.elapsed().as_secs_f64();
        if let Some(r) = &mut self.record {
            r.first_token_s.get_or_insert(s);
        }
    }
}

impl Drop for Tracker<'_> {
    fn drop(&mut self) {
        self.close("cancel", None, 0);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Route {
    Chat,
    Text,
    /// Anthropic's.
    Messages,
}

fn usage(prompt: u32, written: u32, reused: u32) -> Json {
    Json::obj([
        ("prompt_tokens", Json::uint(prompt as u64)),
        ("completion_tokens", Json::uint(written as u64)),
        ("total_tokens", Json::uint(prompt as u64 + written as u64)),
        ("prompt_tokens_details", Json::obj([("cached_tokens", Json::uint(reused as u64))])),
    ])
}

/// llama.cpp's `timings`, from the engine's clock; `None` when it keeps none.
fn timings(prompt: u32, written: u32, s: &JobStats) -> Option<Json> {
    if s.read_s <= 0.0 && s.write_s <= 0.0 {
        return None;
    }
    let cache = s.reused.min(prompt);
    let read = prompt - cache;
    let (read_ms, write_ms) = (s.read_s * 1000.0, s.write_s * 1000.0);
    let decoded = if s.written > 0 { s.written } else { written };
    let num = |ok: bool, x: f64, k: f64| if ok { Json::Float((x * k).round() / k) } else { Json::Null };
    let mut o = vec![
        ("cache_n", Json::uint(cache as u64)),
        ("prompt_n", Json::uint(read as u64)),
        ("prompt_ms", num(true, read_ms, 10.0)),
        ("prompt_per_token_ms", num(read > 0, read_ms / read as f64, 1000.0)),
        ("prompt_per_second", num(read > 0 && read_ms > 0.0, read as f64 / s.read_s, 10.0)),
        ("predicted_n", Json::uint(written as u64)),
        ("predicted_ms", num(true, write_ms, 10.0)),
        ("predicted_per_token_ms", num(decoded > 0, write_ms / decoded as f64, 1000.0)),
        ("predicted_per_second", num(decoded > 0 && write_ms > 0.0, decoded as f64 / s.write_s, 10.0)),
    ];
    if s.drafted > 0 {
        o.push(("draft_n", Json::uint(s.drafted as u64)));
        o.push(("draft_n_accepted", Json::uint(s.accepted as u64)));
    }
    Some(Json::obj(o))
}

/// What every chunk and body of one reply carries.
struct Head {
    route: Route,
    id: String,
    created: u64,
    model: String,
    prompt: u32,
}

impl Head {
    fn wrap(&self, object: &str, choice: Json) -> Vec<(String, Json)> {
        [
            ("id", Json::str(self.id.clone())),
            ("object", Json::str(object)),
            ("created", Json::uint(self.created)),
            ("model", Json::str(self.model.clone())),
            ("choices", Json::arr([choice])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
    }

    fn chunk(&self, delta: Json, finish: Option<&str>, logprobs: Option<Json>) -> Json {
        let finish = finish.map_or(Json::Null, Json::str);
        let (object, choice) = match self.route {
            Route::Chat => {
                let mut c = vec![("index", Json::int(0)), ("delta", delta), ("finish_reason", finish)];
                if let Some(lp) = logprobs {
                    c.push(("logprobs", lp));
                }
                ("chat.completion.chunk", Json::obj(c))
            }
            _ => {
                let text = delta.get("content").cloned().unwrap_or_else(|| Json::str(""));
                let lp = logprobs.unwrap_or(Json::Null);
                ("text_completion", Json::obj([("index", Json::int(0)), ("text", text), ("logprobs", lp), ("finish_reason", finish)]))
            }
        };
        Json::Obj(self.wrap(object, choice))
    }

    fn end(&self, out: &mut Vec<(String, Json)>, written: u32, reasoning: Option<u32>, stats: &JobStats) {
        let mut used = usage(self.prompt, written, stats.reused);
        if let Some(n) = reasoning {
            used.set("completion_tokens_details", Json::obj([("reasoning_tokens", Json::uint(n.into()))]));
        }
        out.push(("usage".into(), used));
        if let Some(t) = timings(self.prompt, written, stats) {
            out.push(("timings".into(), t));
        }
    }
}

struct Call {
    id: String,
    name: String,
    args: String,
    ended: bool,
}

/// The reply as far as it has gone out.
#[derive(Default)]
struct Sofar {
    calls: BTreeMap<u32, Call>,
}

impl Sofar {
    fn finish<'a>(&self, finish: &'a str) -> &'a str {
        if finish == "stop" && !self.calls.is_empty() && self.calls.values().all(|c| c.ended) {
            "tool_calls"
        } else {
            finish
        }
    }

    /// Notes a tool piece; the delta it makes, if any.
    fn call(&mut self, piece: Piece) -> Option<Json> {
        let delta = |items: Vec<(&str, Json)>| Some(Json::obj([("tool_calls", Json::arr([Json::obj(items)]))]));
        match piece {
            Piece::CallStart { index, id, name } => {
                let d = delta(vec![
                    ("index", Json::uint(index as u64)),
                    ("id", Json::str(id.clone())),
                    ("type", Json::str("function")),
                    ("function", Json::obj([("name", Json::str(name.clone())), ("arguments", Json::str(""))])),
                ]);
                self.calls.insert(index, Call { id, name, args: String::new(), ended: false });
                d
            }
            Piece::CallArgs { index, json } => {
                self.calls.get_mut(&index)?.args += &json;
                delta(vec![("index", Json::uint(index as u64)), ("function", Json::obj([("arguments", Json::str(json))]))])
            }
            Piece::CallEnd { index } => {
                self.calls.get_mut(&index)?.ended = true;
                None
            }
            Piece::Thinking(_) | Piece::Text(_) => None,
        }
    }
}

fn event(json: &Json) -> Vec<u8> {
    let mut s = String::from("data: ");
    json.write(Style::Python, &mut s);
    s += "\n\n";
    s.into_bytes()
}

pub(crate) fn event_named(name: &str, json: &Json) -> Vec<u8> {
    [format!("event: {name}\n").into_bytes(), event(json)].concat()
}

/// How a reply ended.
pub(crate) struct End<'a> {
    /// "stop" or "length".
    pub finish: &'static str,
    /// The stop string that ended it.
    pub stop: Option<&'a str>,
    pub written: u32,
    /// Tokens written while thinking, for the families that report them.
    pub reasoning: Option<u32>,
    pub stats: JobStats,
}

/// A reply in the words of one API: as the events of a stream, or in one piece.
pub(crate) trait Words {
    fn begin(&mut self) -> Vec<u8>;
    /// How far the prompt is read. `None`: a comment shows that the line is open.
    fn reading(&mut self, _done: u32, _reused: u32, _total: u32) -> Option<Vec<u8>> {
        None
    }
    fn events(&mut self, pieces: Vec<Piece>, lp: Option<&mut Logprobs>) -> Vec<u8>;
    fn end(&mut self, end: &End) -> Vec<u8>;
    /// The stream breaks off.
    fn fail(&mut self, message: &str) -> Vec<u8>;
    /// More of a reply that goes out in one piece.
    fn add(&mut self, pieces: Vec<Piece>, lp: Option<&mut Logprobs>);
    fn whole(&mut self, end: &End) -> Json;
    /// The body for a reply that failed before anything of it went out.
    fn refusal(&self, f: &Fail) -> Json {
        error_json(f.err.kind, &f.err.message, f.err.param.as_deref(), f.code)
    }
}

/// The words of `/v1/chat/completions` and `/v1/completions`.
struct Completion {
    head: Head,
    /// The client wants to see how far its prompt is read, and since when it is.
    progress: bool,
    since: Option<Instant>,
    sofar: Sofar,
    logprobs: bool,
    text_lp: TextLogprobs,
    content: String,
    reasoning: String,
    content_lp: Vec<Json>,
    reasoning_lp: Vec<Json>,
}

impl Words for Completion {
    fn begin(&mut self) -> Vec<u8> {
        if self.head.route != Route::Chat {
            return Vec::new();
        }
        let first = Json::obj([("role", Json::str("assistant")), ("content", Json::str(""))]);
        event(&self.head.chunk(first, None, None))
    }

    fn reading(&mut self, done: u32, reused: u32, total: u32) -> Option<Vec<u8>> {
        let since = *self.since.get_or_insert_with(Instant::now);
        if !self.progress || total <= done.saturating_add(PP_DONE_TAIL) {
            return None;
        }
        let mut c = self.head.chunk(Json::Obj(Vec::new()), None, None);
        let p = Json::obj([
            ("total", Json::uint(total as u64)),
            ("cache", Json::uint(reused as u64)),
            ("processed", Json::uint(done as u64)),
            ("time_ms", Json::uint(since.elapsed().as_millis() as u64)),
        ]);
        c.set("prompt_progress", p);
        Some(event(&c))
    }

    fn events(&mut self, pieces: Vec<Piece>, mut lp: Option<&mut Logprobs>) -> Vec<u8> {
        let mut out = Vec::new();
        for piece in pieces {
            let (key, text) = match piece {
                Piece::Thinking(t) if self.head.route == Route::Chat => ("reasoning_content", t),
                Piece::Text(t) | Piece::Thinking(t) => ("content", t),
                other => {
                    if let Some(d) = self.sofar.call(other) {
                        out.extend(event(&self.head.chunk(d, None, None)));
                    }
                    continue;
                }
            };
            if text.is_empty() {
                continue;
            }
            let entries = lp.as_mut().map(|lp| lp.spell(&text)).unwrap_or_default();
            let lp = (!entries.is_empty()).then(|| {
                if self.head.route == Route::Chat {
                    return Json::obj([(key, Json::arr(entries.iter().map(chat_logprob)))]);
                }
                self.text_lp.add(&entries);
                self.text_lp.take()
            });
            out.extend(event(&self.head.chunk(Json::obj([(key, Json::str(text))]), None, lp)));
        }
        out
    }

    fn end(&mut self, end: &End) -> Vec<u8> {
        let mut last = self.head.chunk(Json::Obj(Vec::new()), Some(self.sofar.finish(end.finish)), None);
        if let Json::Obj(o) = &mut last {
            self.head.end(o, end.written, end.reasoning, &end.stats);
        }
        [event(&last), b"data: [DONE]\n\n".to_vec()].concat()
    }

    fn fail(&mut self, message: &str) -> Vec<u8> {
        [event(&error_json("server_error", message, None, None)), b"data: [DONE]\n\n".to_vec()].concat()
    }

    fn add(&mut self, pieces: Vec<Piece>, mut lp: Option<&mut Logprobs>) {
        for piece in pieces {
            let (thinking, text) = match piece {
                Piece::Thinking(t) => (self.head.route == Route::Chat, t),
                Piece::Text(t) => (false, t),
                other => {
                    self.sofar.call(other);
                    continue;
                }
            };
            if text.is_empty() {
                continue;
            }
            let entries = lp.as_mut().map(|lp| lp.spell(&text)).unwrap_or_default();
            let (to, lp) = if thinking { (&mut self.reasoning, &mut self.reasoning_lp) } else { (&mut self.content, &mut self.content_lp) };
            *to += &text;
            if self.head.route == Route::Chat {
                lp.extend(entries.iter().map(chat_logprob));
            } else {
                self.text_lp.add(&entries);
            }
        }
    }

    fn whole(&mut self, end: &End) -> Json {
        let finish = self.sofar.finish(end.finish);
        let (mut content, mut reasoning) = (std::mem::take(&mut self.content), std::mem::take(&mut self.reasoning));
        let (object, choice) = if self.head.route == Route::Chat {
            // A turn that never closed its thinking: the text is the answer, not also the reasoning.
            if !reasoning.trim().is_empty() && reasoning.trim() == content.trim() {
                reasoning.clear();
            }
            // A call the output ended inside has no arguments to give.
            let whole = |c: &&Call| finish == "tool_calls" || Json::parse(&c.args).is_ok();
            let call = |c: &Call| {
                Json::obj([
                    ("id", Json::str(c.id.clone())),
                    ("type", Json::str("function")),
                    ("function", Json::obj([("name", Json::str(c.name.clone())), ("arguments", Json::str(c.args.clone()))])),
                ])
            };
            let calls: Vec<Json> = self.sofar.calls.values().filter(whole).map(call).collect();
            // No text is null; a reply that counts its reasoning tokens gives "" unless there are calls beside it.
            let null = content.is_empty() && (end.reasoning.is_none() || !calls.is_empty());
            let content = if null { Json::Null } else { Json::Str(std::mem::take(&mut content)) };
            let mut message = vec![("role", Json::str("assistant")), ("content", content)];
            if !reasoning.is_empty() {
                message.push(("reasoning_content", Json::Str(reasoning)));
            }
            if !calls.is_empty() {
                message.push(("tool_calls", Json::Arr(calls)));
            }
            let mut choice = vec![("index", Json::int(0)), ("message", Json::obj(message)), ("finish_reason", Json::str(finish))];
            if !self.content_lp.is_empty() || !self.reasoning_lp.is_empty() {
                let mut lp = vec![("content", Json::Arr(std::mem::take(&mut self.content_lp))), ("refusal", Json::Null)];
                if !self.reasoning_lp.is_empty() {
                    lp.push(("reasoning_content", Json::Arr(std::mem::take(&mut self.reasoning_lp))));
                }
                choice.push(("logprobs", Json::obj(lp)));
            }
            ("chat.completion", Json::obj(choice))
        } else {
            let lp = if self.logprobs { self.text_lp.take() } else { Json::Null };
            let choice = [("index", Json::int(0)), ("text", Json::Str(content)), ("logprobs", lp), ("finish_reason", Json::str(finish))];
            ("text_completion", Json::obj(choice))
        };
        let mut body = self.head.wrap(object, choice);
        self.head.end(&mut body, end.written, end.reasoning, &end.stats);
        Json::Obj(body)
    }
}

const KEEP_ALIVE: &[u8] = b": keep-alive\n\n";

fn stream(api: &Api, conn: &mut Conn, mut run: Run, words: &mut dyn Words, mut tracker: Tracker) {
    if !conn.start_events() {
        return;
    }
    let first = words.begin();
    if !first.is_empty() {
        conn.event(&first);
    }
    let (mut wrote, mut looked) = (Instant::now(), Instant::now());
    let mut told: Option<Instant> = None;
    loop {
        if looked.elapsed() >= TICK {
            looked = Instant::now();
            if conn.gone() {
                return;
            }
        }
        if conn.stopping() {
            drop(run);
            conn.event(&words.fail("the server is shutting down"));
            conn.end_events();
            return;
        }
        let mut out = Vec::new();
        let last = match run.next(TICK) {
            Step::Idle => {
                if wrote.elapsed() >= api.cfg.keepalive {
                    out = KEEP_ALIVE.to_vec();
                }
                None
            }
            Step::Reading { done, reused, total } => {
                if told.is_none_or(|t| t.elapsed() >= Duration::from_secs(1)) {
                    told = Some(Instant::now());
                    out = words.reading(done, reused, total).unwrap_or_else(|| KEEP_ALIVE.to_vec());
                }
                None
            }
            Step::Out(pieces) => {
                tracker.first_token();
                out = words.events(pieces, run.logprobs.as_mut());
                None
            }
            Step::Done { finish, stats } => {
                tracker.close(finish, Some(stats), run.n);
                Some(words.end(&run.end(finish, stats)))
            }
            Step::Failed(message) => {
                tracker.close("error", None, run.n);
                Some(words.fail(&message))
            }
        };
        if let Some(last) = last {
            conn.event(&last);
            conn.end_events();
            return;
        }
        if !out.is_empty() {
            wrote = Instant::now();
            if !conn.event(&out) {
                return;
            }
        }
    }
}

fn collect(conn: &mut Conn, mut run: Run, words: &mut dyn Words, mut tracker: Tracker) {
    let mut looked = Instant::now();
    let failed = |words: &dyn Words, message: String| {
        let f = fail(503, "server_error", message);
        refusal(&f, &words.refusal(&f))
    };
    loop {
        if looked.elapsed() >= TICK {
            looked = Instant::now();
            if conn.gone() {
                return;
            }
        }
        if conn.stopping() {
            drop(run);
            conn.send(&failed(words, "the server is shutting down".into()));
            return;
        }
        match run.next(TICK) {
            Step::Idle | Step::Reading { .. } => {}
            Step::Out(pieces) => {
                tracker.first_token();
                words.add(pieces, run.logprobs.as_mut());
            }
            Step::Failed(message) => {
                tracker.close("error", None, run.n);
                conn.send(&failed(words, message));
                return;
            }
            Step::Done { finish, stats } => {
                tracker.close(finish, Some(stats), run.n);
                conn.send(&json_reply(200, &words.whole(&run.end(finish, stats))));
                return;
            }
        }
    }
}

/// A request that passed every check, ready for the engine.
struct Ready {
    common: Common,
    prompt: Vec<PromptUnit>,
    pictures: Vec<Picture>,
    ctx: u32,
    parser: Box<dyn Splitter>,
    effort: Effort,
    rules: Rules,
    /// Ids that close the thinking from outside.
    close: Vec<u32>,
    opening: Option<String>,
    stop_ids: Vec<u32>,
}

impl Api {
    /// `deferred`: tools the model may call though the prompt does not list them.
    fn chat(&self, req: &Json, deferred: Vec<Json>) -> Result<Ready, Fail> {
        let mut common = self.common(req)?;
        let (mut messages, found) = messages(req, self.cfg.family == Some(Family::DeepSeek))?;
        let choice = req.given("tool_choice").cloned();
        let mut tools = tools(req)?;
        self.not_too_long(messages.iter().chain(&tools).chain(&deferred).map(chars).sum())?;
        let family = self.cfg.family;
        // "none": no tools are offered. The families' templates see the list first, as the Strata server does: it
        // remembers the order of every list it was sent.
        let none = choice.as_ref().is_some_and(|c| c.as_str() == Some("none") || c.get("type").and_then(Json::as_str) == Some("none"));
        if none && family.is_none() {
            tools.clear();
        }
        // The DeepSeek template refuses this itself, after it has remembered the tool order.
        if messages.is_empty() && family != Some(Family::DeepSeek) {
            return Err(ApiError::field("messages", "messages must be a non-empty list: send at least one message").into());
        }
        if let Some(f) = req.given("response_format") {
            if truthy(Some(f)) && f.get("type").and_then(Json::as_str) != Some("text") {
                return Err(ApiError::field("response_format", "response_format is not supported by this server").into());
            }
        }
        let level = effort(req, family.is_none_or(|f| f == Family::DeepSeek))?;
        let effort = level.effort.or(self.cfg.default_effort);
        let ctx = self.context()?;
        let pictures = read_pictures(&mut messages, &found, self.takes_pictures())?;
        let mut chat = ChatInput { messages, tools, tool_choice: choice, effort, picture_spans: pictures.iter().map(|p| p.span).collect() };
        let prompt = match (family, level.number) {
            (Some(Family::DeepSeek), Some(n)) => DeepSeek { default_effort: Effort::High }.encode_numbered(&self.tok, &chat, Some(n))?,
            _ => self.template.encode(&self.tok, &chat)?,
        };
        // with thinking off the template has put it at the end of the prompt
        let opening = family.filter(|_| prompt.in_thinking && !none).and_then(|f| f.forced_opening(&chat));
        if none {
            chat.tools.clear();
        } else {
            chat.tools.extend(deferred);
        }
        let parser: Box<dyn Splitter> = match family {
            Some(f) => f.reply(&chat, prompt.in_thinking),
            None => Box::new(Plain(self.template.parser(&chat, prompt.in_thinking))),
        };
        let mut rules = family.map_or_else(Rules::default, Family::rules);
        rules.unlimited_at_max &= level.named_max;
        rules.request_budget = common.budget;
        rules.tools = !chat.tools.is_empty();
        let close = match family {
            Some(f) => self.tok.encode(&format!("{}{}", f.wrap_up(), opening.as_deref().unwrap_or("")), true),
            None => self.template.close_thinking(&self.tok),
        };
        if let Some(f) = family {
            common.sampling = sampling(req, &self.sampling_defaults(f, prompt.in_thinking, req), self.tok.vocab_size())?;
        }
        // Without a level from anywhere the model thinks as its template does by default: high.
        let effort = effort.unwrap_or(if prompt.in_thinking { Effort::High } else { Effort::Off });
        let stop_ids = self.template.stop_ids(&self.tok);
        Ok(Ready { common, prompt: prompt.units, pictures, ctx, parser, effort, rules, close, opening, stop_ids })
    }

    fn text(&self, req: &Json) -> Result<Ready, Fail> {
        let common = self.common(req)?;
        let bad = || ApiError::field("prompt", "prompt must be one string or one list of token ids");
        let mut prompt = req.get("prompt").ok_or_else(bad)?;
        if let Some([one @ (Json::Str(_) | Json::Arr(_))]) = prompt.as_arr() {
            prompt = one;
        }
        let ids = match prompt {
            Json::Str(s) => {
                self.not_too_long(s.chars().count())?;
                self.tok.encode(s, true)
            }
            Json::Arr(a) => a
                .iter()
                .map(|v| v.as_i64().and_then(|i| u32::try_from(i).ok()).filter(|&i| (i as usize) < self.tok.vocab_size()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(bad)?,
            _ => return Err(bad().into()),
        };
        if ids.is_empty() {
            return Err(ApiError::field("prompt", "the prompt is empty").into());
        }
        Ok(Ready {
            common,
            prompt: ids.into_iter().map(PromptUnit::Tok).collect(),
            pictures: Vec::new(),
            ctx: self.context()?,
            parser: Box::new(Raw),
            effort: Effort::Off,
            rules: Rules::default(),
            close: self.template.close_thinking(&self.tok),
            opening: None,
            stop_ids: self.template.stop_ids(&self.tok),
        })
    }

    fn reply(&self, route: Route, req: &Request, conn: &mut Conn) {
        let outcome = parse_body(&req.body).and_then(|body| {
            let r = match route {
                Route::Chat => self.chat(&body, Vec::new())?,
                Route::Text => self.text(&body)?,
                Route::Messages => {
                    let m = messages::to_chat(&body)?;
                    self.chat(&m.req, m.deferred)?
                }
            };
            let (len, most) = (r.prompt.len(), r.common.max_tokens);
            let max_tokens = self.fit(len, most, r.ctx).map_err(|e| match route {
                Route::Messages => messages::too_long(len, most, r.ctx, CTX_SLACK, &e.message),
                _ => e,
            })?;
            let prompt = r.prompt.len() as u32;
            let job = Job {
                prompt: r.prompt,
                pictures: r.pictures,
                sampling: r.common.sampling,
                max_tokens,
                stop_ids: r.stop_ids.clone(),
                top_logprobs: r.common.top_logprobs.unwrap_or(0),
            };
            let started = Instant::now();
            let handle = self.submit(job)?;
            let run = Run {
                job: handle,
                decoder: self.tok.stream_decoder(),
                parser: r.parser,
                rules: Box::new(Limited {
                    watch: Watch::with_rules(WatchCfg { effort: r.effort, close_thinking: r.close, max_tokens }, r.rules),
                    stops: StopStrings::new(r.common.stops),
                }),
                tok: &self.tok,
                opening: r.opening,
                newlines: 0,
                max_tokens,
                reasoning: None,
                stop_ids: r.stop_ids,
                logprobs: r.common.top_logprobs.map(|_| Logprobs { tok: &self.tok, decoder: self.tok.stream_decoder(), pending: Vec::new() }),
                n: 0,
                ready: VecDeque::new(),
                rewinding: None,
                early: None,
                ended: None,
                stop_hit: false,
                done: None,
                flushed: false,
                over: false,
            };
            let kind = match route {
                Route::Chat => "chatcmpl-",
                Route::Text => "cmpl-",
                Route::Messages => "msg_",
            };
            let id = format!("{kind}{:016x}{:08x}", random(), random() as u32);
            let record = Record { id: id.clone(), time: now_s(), stats: JobStats { prompt, ..JobStats::default() }, ..Record::default() };
            let tracker = Tracker { metrics: &self.metrics, started, record: Some(record) };
            let words: Box<dyn Words> = match route {
                Route::Messages => Box::new(Messages::new(id, r.common.model, prompt)),
                _ => Box::new(Completion {
                    head: Head { route, id, created: now_s() as u64, model: r.common.model, prompt },
                    progress: r.common.progress,
                    since: None,
                    sofar: Sofar::default(),
                    logprobs: r.common.top_logprobs.is_some(),
                    text_lp: TextLogprobs::default(),
                    content: String::new(),
                    reasoning: String::new(),
                    content_lp: Vec::new(),
                    reasoning_lp: Vec::new(),
                }),
            };
            Ok((run, words, tracker, r.common.stream))
        });
        match outcome {
            Ok((run, mut words, tracker, true)) => stream(self, conn, run, &mut *words, tracker),
            Ok((run, mut words, tracker, false)) => collect(conn, run, &mut *words, tracker),
            Err(f) if route == Route::Messages => {
                conn.send(&refusal(&f, &messages::refusal(&f)));
            }
            Err(f) => {
                conn.send(&fail_reply(&f));
            }
        }
    }

    /// How many positions the prompt of a request has: Claude Code asks for its picture of the context. The model does not run.
    fn count_tokens(&self, req: &Request) -> Reply {
        let count = parse_body(&req.body).and_then(|body| {
            let m = messages::to_chat(&body)?;
            Ok(self.chat(&m.req, m.deferred)?.prompt.len())
        });
        match count {
            Ok(n) => json_reply(200, &Json::obj([("input_tokens", Json::uint(n as u64))])),
            Err(f) => refusal(&f, &messages::refusal(&f)),
        }
    }

    fn health(&self) -> Reply {
        let s = self.engine.status();
        let body = Json::obj([
            ("status", Json::str(if s.ready { "ok" } else { "loading" })),
            ("max_context", Json::uint(s.context as u64)),
            ("model", Json::str(self.cfg.model.clone())),
            ("images", Json::Bool(self.takes_pictures())),
            ("api_key", Json::Bool(!self.cfg.api_keys.is_empty())),
            ("image_generation", Json::Bool(false)),
            ("loaded", Json::Bool(s.ready)),
            ("service", Json::str("strata")),
        ]);
        json_reply(if s.ready { 200 } else { 503 }, &body)
    }

    fn models(&self) -> Reply {
        let s = self.engine.status();
        let inputs = if self.takes_pictures() { &["text", "image"][..] } else { &["text"][..] };
        let mut model = Json::obj([
            ("id", Json::str(self.cfg.model.clone())),
            ("object", Json::str("model")),
            ("status", Json::obj([("value", Json::str("loaded"))])),
            ("meta", Json::obj([("n_ctx", Json::uint(s.context as u64))])),
            (
                "architecture",
                Json::obj([("input_modalities", Json::arr(inputs.iter().map(|&s| Json::str(s)))), ("output_modalities", Json::arr([Json::str("text")]))]),
            ),
        ]);
        let mut data = Vec::new();
        if s.ready {
            if !self.cfg.aliases.is_empty() {
                model.set("aliases", Json::arr(self.cfg.aliases.iter().map(|a| Json::str(a.clone()))));
            }
            data.push(model.clone());
            for alias in &self.cfg.aliases {
                let mut m = model.clone();
                m.set("id", Json::str(alias.clone()));
                m.set("alias_of", Json::str(self.cfg.model.clone()));
                data.push(m);
            }
        }
        json_reply(200, &Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))]))
    }

    fn metrics_reply(&self, req: &Request) -> Reply {
        let status = self.engine.status();
        let accept = req.header("accept").unwrap_or("");
        let query = req.query();
        if query.contains("format=prometheus") || accept.contains("openmetrics") || accept.contains("text/plain") {
            return Reply::new(200, "text/plain; version=0.0.4; charset=utf-8", self.metrics.vllm(&self.cfg.model, &status));
        }
        json_reply(200, &self.metrics.json(&self.cfg.model, &status, self.takes_pictures(), query.contains("requests=all")))
    }
}

fn parse_body(body: &[u8]) -> Result<Json, Fail> {
    let body = body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body);
    if body.is_empty() {
        return Ok(Json::Obj(Vec::new()));
    }
    let text = std::str::from_utf8(body).map_err(|_| ApiError::bad("the request body is not UTF-8"))?;
    let json = Json::parse(text).map_err(|e| ApiError::bad(format!("the request body is not JSON: {e}")))?;
    if json.as_obj().is_none() {
        return Err(ApiError::bad("send a JSON object").into());
    }
    Ok(json)
}

impl Handler for Api {
    fn check(&self, req: &Request) -> Option<Reply> {
        let refused = self.refused(req);
        refused.map(|mut r| {
            r.headers.extend(self.cors(req));
            r
        })
    }

    fn handle(&self, req: Request, conn: &mut Conn) {
        conn.headers = self.cors(&req);
        let reply = match (req.method.as_str(), req.path()) {
            ("POST", "/v1/chat/completions") => return self.reply(Route::Chat, &req, conn),
            ("POST", "/v1/completions") => return self.reply(Route::Text, &req, conn),
            ("POST", "/v1/messages") => return self.reply(Route::Messages, &req, conn),
            ("POST", "/v1/messages/count_tokens") => self.count_tokens(&req),
            ("GET", "/health" | "/api/health") => self.health(),
            ("GET", "/v1/models" | "/models") => self.models(),
            ("GET", "/metrics") => self.metrics_reply(&req),
            ("GET", "/metrics/prometheus") => {
                Reply::new(200, "text/plain; version=0.0.4; charset=utf-8", self.metrics.llamacpp(&self.engine.status()))
            }
            ("OPTIONS", _) => Reply::new(204, "", Vec::new()),
            ("GET" | "POST", _) => error(404, "invalid_request_error", "not found"),
            _ => error(501, "invalid_request_error", "unsupported method"),
        };
        conn.send(&reply);
    }

    fn refuse(&self, status: u16, message: &str) -> Reply {
        error(status, if status >= 500 { "server_error" } else { "invalid_request_error" }, message)
    }
}

impl Api {
    fn refused(&self, req: &Request) -> Option<Reply> {
        let open = self.cfg.api_keys.is_empty();
        let host = req.header("host");
        if open && !self.host_allowed(host) {
            let message = format!(
                "Host '{}' is not allowed (DNS rebinding protection). Add it to the allowed hosts or set an API key",
                host.unwrap_or("")
            );
            return Some(error(403, "forbidden", message));
        }
        let path = req.path();
        let keyed = req.method == "POST" || matches!(path, "/v1/models" | "/models" | "/metrics" | "/metrics/prometheus") && req.method == "GET";
        if keyed && !self.authorized(req) {
            return Some(error(401, "authentication_error", "missing or wrong API key"));
        }
        // Without a key, a page of another site could post here and burn GPU time.
        if open && req.method == "POST" && path.starts_with("/v1/") {
            if let Some(origin) = req.header("origin").filter(|o| !o.is_empty()) {
                if !self.origin_allowed(origin, host) {
                    return Some(error(403, "forbidden", format!("web pages of {origin} may not use this server without an API key")));
                }
                if !req.header("content-type").unwrap_or("").starts_with("application/json") {
                    return Some(error(415, "invalid_request_error", "send application/json"));
                }
            }
        }
        None
    }
}

/// How [`Run`] obeys its rules. The rules here are scripted, so this does not depend on `control.rs`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::byte_tokenizer;
    use std::sync::mpsc::{channel, Receiver};

    struct Scripted {
        at: u32,
        act: Act,
        stop_at: Option<char>,
    }

    impl Guard for Scripted {
        fn pass(&mut self, mut pieces: Vec<Piece>) -> (Vec<Piece>, bool) {
            let hit = self.stop_at.is_some_and(|c| pieces.iter().any(|p| matches!(p, Piece::Text(t) if t.contains(c))));
            if hit {
                pieces.clear();
            }
            (pieces, hit)
        }
        fn finish(&mut self) -> Vec<Piece> {
            Vec::new()
        }
        fn token(&mut self, n: u32, _id: u32, _text: &str, _in_thinking: bool, _seen: Option<Seen>) -> Act {
            if n == self.at {
                self.at = 0;
                self.act.clone()
            } else {
                Act::Go
            }
        }
    }

    /// Runs the engine's events through the rules: bytes as tokens, `|` for its answer to the force of the rules, `.` for a job that ends, and
    /// at last `Done` if `done`.
    fn run(rules: Scripted, tokens: impl AsRef<[u8]>, done: Option<DoneReason>) -> (String, u32, String, Receiver<Control>) {
        let tok = byte_tokenizer();
        let ((etx, events), (control, crx)) = (channel(), channel());
        for &b in tokens.as_ref() {
            let e = match (b, &rules.act) {
                (b'|', Act::Force { after, .. }) => Event::Rewound { after: *after },
                (b'.', _) => Event::Done { reason: DoneReason::Stop, stats: JobStats::default() },
                _ => Event::Token(TokenOut { id: b as u32, logprob: 0.0, top: Vec::new() }),
            };
            etx.send(e).unwrap();
        }
        if let Some(reason) = done {
            etx.send(Event::Done { reason, stats: JobStats::default() }).unwrap();
        }
        drop(etx);
        let mut r = Run {
            job: JobHandle { id: 1, events, control },
            decoder: tok.stream_decoder(),
            parser: Box::new(Raw),
            rules: Box::new(rules),
            tok: &tok,
            opening: None,
            newlines: 0,
            max_tokens: 1000,
            reasoning: None,
            stop_ids: Vec::new(),
            logprobs: None,
            n: 0,
            ready: VecDeque::new(),
            rewinding: None,
            early: None,
            ended: None,
            stop_hit: false,
            done: None,
            flushed: false,
            over: false,
        };
        let mut text = String::new();
        loop {
            match r.next(Duration::from_secs(1)) {
                Step::Out(p) => p.into_iter().for_each(|p| {
                    if let Piece::Text(t) = p {
                        text += &t;
                    }
                }),
                Step::Done { finish, .. } => return (text, r.n, finish.to_string(), crx),
                Step::Failed(m) => return (text, r.n, format!("failed: {m}"), crx),
                Step::Idle | Step::Reading { .. } => panic!("nothing to wait for"),
            }
        }
    }

    fn rules(at: u32, act: Act) -> Scripted {
        Scripted { at, act, stop_at: None }
    }

    fn force(after: u32, ids: &str) -> Act {
        Act::Force { after, ids: ids.bytes().map(u32::from).collect() }
    }

    #[test]
    fn a_force_drops_the_tokens_still_on_their_way() {
        // "cXYd" were written before the engine saw the force.
        let (text, n, finish, control) = run(rules(2, force(2, "XY")), "abcXYd|XYe", Some(DoneReason::Stop));
        assert_eq!((text.as_str(), n, finish.as_str()), ("abXYe", 5, "stop"));
        assert_eq!(control.try_iter().collect::<Vec<_>>(), [Control::Force { after: 2, ids: vec![88, 89] }]);
    }

    #[test]
    fn a_force_that_takes_the_token_back_does_not_send_it() {
        let (text, n, _, _) = run(rules(2, force(1, "XY")), "ab|XY", Some(DoneReason::Stop));
        assert_eq!((text.as_str(), n), ("aXY", 3));
    }

    #[test]
    fn a_job_that_had_ended_goes_on_after_a_force() {
        let (text, n, finish, _) = run(rules(2, force(2, "XY")), "abc.|XYe", Some(DoneReason::MaxTokens));
        assert_eq!((text.as_str(), n, finish.as_str()), ("abXYe", 5, "length"));
        // an engine that does not wait: the reply ends where the force would have gone on
        let (text, n, finish, _) = run(rules(2, force(2, "XY")), "abc.", None);
        assert_eq!((text.as_str(), n, finish.as_str()), ("ab", 2, "stop"));
    }

    #[test]
    fn a_job_that_ends_inside_the_forced_ids() {
        let (text, n, finish, _) = run(rules(2, force(2, "XY")), "abc|X", Some(DoneReason::MaxTokens));
        assert_eq!((text.as_str(), n, finish.as_str()), ("abX", 3, "length"));
    }

    #[test]
    fn an_end_ignores_what_follows() {
        let (text, n, finish, control) = run(rules(2, Act::End { after: 2, length: true }), "abcd", Some(DoneReason::Stop));
        assert_eq!((text.as_str(), n, finish.as_str()), ("ab", 2, "length"));
        assert_eq!(control.try_iter().collect::<Vec<_>>(), [Control::End { after: 2 }]);
        let (_, _, finish, _) = run(rules(2, Act::End { after: 2, length: false }), "abcd", Some(DoneReason::MaxTokens));
        assert_eq!(finish, "stop");
    }

    #[test]
    fn a_stop_string_ends_the_job() {
        let mut r = rules(0, Act::Go);
        r.stop_at = Some('c');
        let (text, n, finish, control) = run(r, "abcd", Some(DoneReason::Stop));
        assert_eq!((text.as_str(), n, finish.as_str()), ("ab", 3, "stop"));
        assert_eq!(control.try_iter().collect::<Vec<_>>(), [Control::End { after: 3 }]);
    }

    #[test]
    fn the_model_cards_sampling_fills_what_nobody_names() {
        let tok = Arc::new(byte_tokenizer());
        let engine = Arc::new(crate::fake::FakeEngine::new(Default::default(), |_| Default::default()));
        let sampling = Json::obj([("top_k", Json::int(5))]);
        let api = Api::of(Family::DeepSeek, ApiCfg { sampling, ..ApiCfg::default() }, engine, tok);
        let of = |thinking: bool, req: &str| {
            let d = api.sampling_defaults(Family::DeepSeek, thinking, &Json::parse(req).unwrap());
            ["temperature", "top_p", "top_k"].map(|k| d.get(k).and_then(Json::as_f64))
        };
        // the config over the card
        assert_eq!(of(true, "{}"), [Some(1.0), Some(1.0), Some(5.0)]);
        assert_eq!(of(false, "{}"), [Some(1.0), Some(1.0), Some(5.0)]);
    }

    #[test]
    fn a_character_cut_in_two_at_the_end_is_dropped() {
        // As by the Strata server: half a character left when the tokens run out is not sent.
        let (text, _, finish, _) = run(rules(0, Act::Go), b"ab\xe4", Some(DoneReason::MaxTokens));
        assert_eq!((text.as_str(), finish.as_str()), ("ab", "length"));
    }

    #[test]
    fn an_engine_that_vanishes_is_an_error() {
        let (text, _, finish, _) = run(rules(0, Act::Go), "ab", None);
        assert_eq!(text, "ab");
        assert!(finish.starts_with("failed: "), "{finish}");
    }
}
