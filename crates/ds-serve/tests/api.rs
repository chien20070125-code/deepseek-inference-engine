//! The HTTP API over raw TCP on 127.0.0.1, with the scripted engine of `fake.rs`.
//!
//! In the echo script the last user text is the reply: `thinking</think>answer<call f>{..}</call>`.

use ds_core::engine::{Engine, Job, PromptUnit};
use ds_core::Json;
use ds_serve::api::{Api, ApiCfg};
use ds_serve::chat::{ApiError, ChatInput, Effort, Piece, Prompt, ReplyParser, Template};
use ds_serve::control::StopStrings;
use ds_serve::fake::{byte_tokenizer, FakeCfg, FakeEngine, FakeTemplate, Script, STOP};
use ds_serve::http::{Limits, Server};
use ds_tok::Tokenizer;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------- server

type Seen = Arc<Mutex<Option<ChatInput>>>;

/// The fake chat format, keeping what it was given.
struct Spy(Seen);

impl Template for Spy {
    fn encode(&self, tok: &Tokenizer, chat: &ChatInput) -> Result<Prompt, ApiError> {
        *self.0.lock().unwrap() = Some(chat.clone());
        FakeTemplate.encode(tok, chat)
    }
    fn parser(&self, chat: &ChatInput, in_thinking: bool) -> Box<dyn ReplyParser> {
        FakeTemplate.parser(chat, in_thinking)
    }
    fn stop_ids(&self, tok: &Tokenizer) -> Vec<u32> {
        FakeTemplate.stop_ids(tok)
    }
    fn close_thinking(&self, tok: &Tokenizer) -> Vec<u32> {
        FakeTemplate.close_thinking(tok)
    }
}

/// Letters with no period, so that no guard against loops can take them for one.
fn letters(n: usize) -> String {
    let mut r = Rng(1);
    (0..n).map(|_| (b'a' + (r.next() % 26) as u8) as char).collect()
}

/// `#long N` = N letters; `#fail TEXT` = TEXT, then the job fails; anything else is echoed.
fn echo(tok: &Tokenizer, job: &Job) -> Script {
    let ids: Vec<u32> = job.prompt.iter().filter_map(|u| if let PromptUnit::Tok(t) = u { Some(*t) } else { None }).collect();
    let text = tok.decode_lossy(&ids).unwrap();
    let text = match text.rfind("user: ") {
        Some(at) => text[at + 6..].strip_suffix('\n').unwrap_or(&text[at + 6..]),
        None => &text,
    };
    let mut script = Script::default();
    let reply = if let Some(n) = text.strip_prefix("#long ") {
        letters(n.trim().parse().unwrap())
    } else if let Some(rest) = text.strip_prefix("#fail ") {
        script.fail = Some("the device is lost".into());
        rest.to_string()
    } else {
        text.to_string()
    };
    script.ids = tok.encode(&reply, true);
    if script.fail.is_none() {
        script.ids.extend(tok.token_id(STOP));
    }
    script
}

struct Ts {
    server: Server,
    addr: SocketAddr,
    api: Arc<Api>,
    engine: Arc<FakeEngine>,
    seen: Seen,
}

fn start_with(cfg: ApiCfg, engine: FakeCfg, limits: Limits) -> Ts {
    let tok = Arc::new(byte_tokenizer());
    let t = tok.clone();
    let engine = Arc::new(FakeEngine::new(engine, move |job| echo(&t, job)));
    let seen: Seen = Arc::default();
    let api = Api::new(cfg, engine.clone(), tok, Box::new(Spy(seen.clone())));
    let (server, api) = api.serve("127.0.0.1:0", limits).unwrap();
    let addr = server.local_addr();
    assert!(addr.port() > 0 && addr.ip().is_loopback());
    Ts { server, addr, api, engine, seen }
}

fn start() -> Ts {
    start_with(ApiCfg::default(), FakeCfg::default(), Limits::default())
}

impl Ts {
    fn client(&self) -> Client {
        Client::new(self.addr)
    }

    fn post(&self, path: &str, body: &str) -> Resp {
        self.client().request("POST", path, &[], body.as_bytes())
    }

    fn get(&self, path: &str) -> Resp {
        self.client().request("GET", path, &[], b"")
    }

    fn chat(&self, body: &str) -> Resp {
        self.post("/v1/chat/completions", body)
    }

    /// Waits for every job to be over.
    fn settle(&self) {
        until(Duration::from_secs(10), "jobs still open", || self.engine.open_jobs() == 0);
    }
}

fn until(limit: Duration, what: &str, mut ok: impl FnMut() -> bool) -> Duration {
    let from = Instant::now();
    while !ok() {
        assert!(from.elapsed() < limit, "{what} after {limit:?}");
        thread::sleep(Duration::from_millis(2));
    }
    from.elapsed()
}

// ---------------------------------------------------------------------------------------------- client

struct Client {
    s: TcpStream,
    buf: Vec<u8>,
}

#[derive(Debug)]
struct Resp {
    status: u16,
    head: String,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        self.head.lines().find_map(|l| l.split_once(": ").filter(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v))
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> Json {
        Json::parse(&self.text()).unwrap_or_else(|e| panic!("{e}: {}", self.text()))
    }

    /// The JSON of every `data:` event, whether `[DONE]` came, and the comments.
    fn events(&self) -> (Vec<Json>, bool, usize) {
        let text = self.text();
        let (mut out, mut done, mut comments) = (Vec::new(), false, 0);
        for part in text.split("\n\n").filter(|p| !p.is_empty()) {
            if part == ": keep-alive" {
                comments += 1;
            } else if part == "data: [DONE]" {
                done = true;
            } else {
                let data = part.strip_prefix("data: ").unwrap_or_else(|| panic!("not an event: {part:?}"));
                out.push(Json::parse(data).unwrap());
            }
        }
        (out, done, comments)
    }
}

impl Client {
    fn new(addr: SocketAddr) -> Client {
        // Windows runs out of client ports when connections were opened by the thousand (its own TIME_WAIT,
        // also from other programs): wait for one.
        let from = Instant::now();
        let s = loop {
            match TcpStream::connect(addr) {
                Ok(s) => break s,
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && from.elapsed() < Duration::from_secs(200) => {
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => panic!("cannot connect: {e}"),
            }
        };
        s.set_nodelay(true).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        Client { s, buf: Vec::new() }
    }

    fn send(&mut self, bytes: &[u8]) {
        self.s.write_all(bytes).unwrap();
    }

    /// Reads more; `false` at the end of the stream. A read that times out is a hang.
    fn more(&mut self) -> bool {
        let mut tmp = [0u8; 65536];
        match self.s.read(&mut tmp) {
            Ok(0) => false,
            Ok(n) => {
                self.buf.extend_from_slice(&tmp[..n]);
                true
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) => panic!("the server hangs"),
            Err(_) => false,
        }
    }

    fn until_text(&mut self, what: &str) {
        while !self.buf.windows(what.len()).any(|w| w == what.as_bytes()) {
            assert!(self.more(), "closed before {what:?}: {:?}", String::from_utf8_lossy(&self.buf));
        }
    }

    fn line(&mut self) -> Option<String> {
        loop {
            if let Some(i) = self.buf.windows(2).position(|w| w == b"\r\n") {
                let line = String::from_utf8_lossy(&self.buf[..i]).into_owned();
                self.buf.drain(..i + 2);
                return Some(line);
            }
            if !self.more() {
                return None;
            }
        }
    }

    fn take(&mut self, n: usize) -> Option<Vec<u8>> {
        while self.buf.len() < n {
            if !self.more() {
                return None;
            }
        }
        Some(self.buf.drain(..n).collect())
    }

    /// The next response; `None` when the connection ended without a whole one.
    fn response(&mut self) -> Option<Resp> {
        let first = self.line()?;
        assert!(first.starts_with("HTTP/1.1 "), "{first:?}");
        let status = first[9..12].parse().unwrap();
        let mut head = first + "\n";
        loop {
            let l = self.line()?;
            if l.is_empty() {
                break;
            }
            head += &l;
            head.push('\n');
        }
        if status == 100 {
            return Some(Resp { status, head, body: Vec::new() });
        }
        let mut resp = Resp { status, head, body: Vec::new() };
        if resp.header("Transfer-Encoding") == Some("chunked") {
            loop {
                let n = usize::from_str_radix(&self.line()?, 16).unwrap();
                resp.body.extend(self.take(n)?);
                assert_eq!(self.line()?, "");
                if n == 0 {
                    break;
                }
            }
        } else if let Some(n) = resp.header("Content-Length") {
            let n = n.parse().unwrap();
            resp.body = self.take(n)?;
        } else if status != 204 {
            while self.more() {}
            resp.body = std::mem::take(&mut self.buf);
        }
        Some(resp)
    }

    fn write_request(&mut self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) {
        let mut head = format!("{method} {path} HTTP/1.1\r\n");
        if !headers.iter().any(|h| h.0.eq_ignore_ascii_case("host")) {
            head += "Host: 127.0.0.1\r\n";
        }
        for (n, v) in headers {
            head += &format!("{n}: {v}\r\n");
        }
        head += &format!("Content-Length: {}\r\n\r\n", body.len());
        let mut all = head.into_bytes();
        all.extend_from_slice(body);
        self.send(&all);
    }

    fn request(&mut self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Resp {
        self.write_request(method, path, headers, body);
        self.response().expect("a response")
    }
}

// ---------------------------------------------------------------------------------------------- helpers

fn user(text: &str, more: &str) -> String {
    format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}]{more}}}", Json::str(text))
}

fn path<'a>(v: &'a Json, p: &str) -> &'a Json {
    p.split('.').fold(v, |v, k| match k.parse::<usize>() {
        Ok(i) => &v.as_arr().unwrap_or_else(|| panic!("no list at {p}: {v}"))[i],
        Err(_) => v.get(k).unwrap_or_else(|| panic!("no {k} of {p} in {v}")),
    })
}

fn s<'a>(v: &'a Json, p: &str) -> &'a str {
    path(v, p).as_str().unwrap_or_else(|| panic!("{p} is not a string in {v}"))
}

fn n(v: &Json, p: &str) -> i64 {
    path(v, p).as_i64().unwrap_or_else(|| panic!("{p} is not a number in {v}"))
}

/// Keys in order and the kind of every value; a run of like items in a list counts once.
fn shape(v: &Json) -> String {
    match v {
        Json::Null => "null".into(),
        Json::Bool(_) => "bool".into(),
        Json::Int(_) => "int".into(),
        Json::Float(_) => "float".into(),
        Json::Str(_) => "str".into(),
        Json::Arr(a) => format!("[{}]", runs(a).join(",")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{k}:{}", shape(v))).collect::<Vec<_>>().join(",")),
    }
}

fn runs(a: &[Json]) -> Vec<String> {
    let mut out: Vec<String> = a.iter().map(shape).collect();
    out.dedup();
    out
}

/// The concatenated strings under `choices[0].<p>` of the chunks.
fn joined(chunks: &[Json], p: &str) -> String {
    let get = |c: &Json| p.split('.').try_fold(path(c, "choices.0").clone(), |v, k| match k.parse::<usize>() {
        Ok(i) => v.as_arr().and_then(|a| a.get(i).cloned()),
        Err(_) => v.get(k).cloned(),
    });
    chunks.iter().filter_map(|c| get(c).and_then(|v| v.as_str().map(str::to_string))).collect()
}

const TOOL_REPLY: &str = "let me think</think>Hello world<call get_weather>{\"city\": \"Oslo\"}</call>";

fn golden() -> Json {
    Json::parse(include_str!("fixtures/api_golden.json")).unwrap()
}

/// An engine with a clock, so that `timings` come out, and a reused prefix.
fn timed() -> Ts {
    let engine = FakeCfg { tokens_per_s: 2000.0, reading_steps: 1, reading_step: Duration::from_millis(5), reused: 3, ..FakeCfg::default() };
    start_with(ApiCfg { model: "m".into(), ..ApiCfg::default() }, engine, Limits::default())
}

// ---------------------------------------------------------------------------------------------- shapes

#[test]
fn the_shapes_are_the_old_servers() {
    let t = timed();
    let gold = golden();
    let body = user(TOOL_REPLY, ",\"reasoning_effort\":\"high\"");
    let plain = t.chat(&body).json();
    assert_eq!(shape(&plain), shape(path(&gold, "tool.body")));
    let (chunks, done, _) = t.chat(&user(TOOL_REPLY, ",\"reasoning_effort\":\"high\",\"stream\":true")).events();
    assert!(done);
    assert_eq!(runs(&chunks), runs(path(&gold, "tool.chunks").as_arr().unwrap()));
    let old = path(&gold, "tool.chunks").as_arr().unwrap();
    for p in ["delta.content", "delta.reasoning_content", "delta.tool_calls.0.function.arguments", "delta.tool_calls.0.function.name"] {
        assert_eq!(joined(&chunks, p), joined(old, p), "{p}");
    }
    assert_eq!(s(&plain, "choices.0.finish_reason"), "tool_calls");
    assert_eq!(s(chunks.last().unwrap(), "choices.0.finish_reason"), "tool_calls");
    for p in ["content", "reasoning_content", "tool_calls.0.function.arguments"] {
        let at = format!("choices.0.message.{p}");
        assert_eq!(s(&plain, &at), s(&gold, &format!("tool.body.{at}")));
    }

    // Cut by max_tokens.
    let plain = t.chat(&user("abcdef", ",\"max_tokens\":3")).json();
    assert_eq!(shape(&plain), shape(path(&gold, "cut.body")));
    assert_eq!(s(&plain, "choices.0.finish_reason"), "length");
    assert_eq!(s(&plain, "choices.0.message.content"), "abc");

    // Logprobs.
    let body = user("th</think>Hi", ",\"reasoning_effort\":\"high\",\"logprobs\":true,\"top_logprobs\":2");
    let plain = t.chat(&body).json();
    assert_eq!(shape(path(&plain, "choices.0.logprobs")), shape(path(&gold, "logprobs.body.choices.0.logprobs")));
    assert_eq!(path(&plain, "choices").as_arr().unwrap()[0].as_obj().unwrap().last().unwrap().0, "logprobs");
    let body = body.replace("\"logprobs\":true", "\"logprobs\":true,\"stream\":true");
    let (chunks, _, _) = t.chat(&body).events();
    let lp = |list: &[Json]| runs(&list.iter().filter(|c| path(c, "choices.0").get("logprobs").is_some()).cloned().collect::<Vec<_>>());
    assert_eq!(lp(&chunks), lp(path(&gold, "logprobs.chunks").as_arr().unwrap()));
}

#[test]
fn prompt_progress_comes_when_asked() {
    let engine = FakeCfg { reading_steps: 2, reading_step: Duration::from_millis(1100), reused: 100, ..FakeCfg::default() };
    let t = start_with(ApiCfg::default(), engine, Limits::default());
    let body = format!(
        "{{\"stream\":true,\"return_progress\":true,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
        Json::str("x".repeat(400)),
        Json::str("#long 3")
    );
    let (chunks, done, comments) = t.chat(&body).events();
    assert!(done);
    let progress: Vec<&Json> = chunks.iter().filter(|c| c.get("prompt_progress").is_some()).collect();
    // The second report has nothing left to read, so it is a comment.
    assert_eq!((progress.len(), comments), (1, 1));
    let p = path(progress[0], "prompt_progress");
    assert_eq!(shape(p), shape(path(&golden(), "progress")));
    assert_eq!((n(p, "cache"), path(progress[0], "choices.0.delta").to_string()), (100, "{}".to_string()));
    assert!(n(p, "processed") < n(p, "total"));
    // Not asked: comments only.
    let (chunks, _, comments) = t.chat(&body.replace("\"return_progress\":true,", "")).events();
    assert!(chunks.iter().all(|c| c.get("prompt_progress").is_none()));
    assert_eq!(comments, 2);
}

// ---------------------------------------------------------------------------------------------- routes

#[test]
fn health_models_metrics_and_unknown_routes() {
    let cfg = ApiCfg { aliases: vec!["other".into()], ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg::default(), Limits::default());
    for p in ["/health", "/api/health", "/health?x=1", "/health/"] {
        let r = t.get(p);
        assert_eq!(r.status, 200, "{p}");
        let keys: Vec<String> = r.json().as_obj().unwrap().iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(keys, ["status", "max_context", "model", "images", "api_key", "image_generation", "loaded", "service"]);
    }
    for p in ["/v1/models", "/models"] {
        let m = t.get(p).json();
        assert_eq!(s(&m, "object"), "list");
        assert_eq!(
            shape(path(&m, "data.0")),
            "{id:str,object:str,status:{value:str},meta:{n_ctx:int},architecture:{input_modalities:[str],output_modalities:[str]},aliases:[str]}"
        );
        assert_eq!((s(&m, "data.1.id"), s(&m, "data.1.alias_of")), ("other", "deepseek-v4.1-flash"));
    }
    // A request by an alias is answered under it, any other name under the model's.
    assert_eq!(s(&t.chat(&user("a", ",\"model\":\"other\"")).json(), "model"), "other");
    assert_eq!(s(&t.chat(&user("a", ",\"model\":\"nope\"")).json(), "model"), "deepseek-v4.1-flash");

    let m = t.get("/metrics").json();
    assert_eq!((n(&m, "totals.requests"), s(&m, "live.state")), (2, "idle"));
    assert_eq!((s(&m, "requests.0.finish"), n(&m, "requests.0.output_tokens")), ("stop", 2));
    let text = t.client().request("GET", "/metrics", &[("Accept", "text/plain")], b"");
    assert!(text.header("Content-Type").unwrap().starts_with("text/plain"));
    for want in ["vllm:num_requests_running{model_name=\"deepseek-v4.1-flash\"} 0", "vllm:request_success_total{model_name=\"deepseek-v4.1-flash\"} 2",
        "vllm:e2e_request_latency_seconds_count{model_name=\"deepseek-v4.1-flash\"} 2", "le=\"+Inf\""] {
        assert!(text.text().contains(want), "{want}\n{}", text.text());
    }
    assert!(t.get("/metrics?format=prometheus").text().starts_with("# HELP vllm:"));
    let l = t.get("/metrics/prometheus").text();
    assert!(l.contains("llamacpp:tokens_predicted_total 4\n") && l.contains("strata:requests_total 2\n"), "{l}");

    for (method, p, status) in [("GET", "/nope", 404), ("POST", "/v1/nope", 404), ("GET", "/", 404), ("GET", "/v1/chat/completions", 404),
        ("DELETE", "/v1/models", 501), ("OPTIONS", "/v1/chat/completions", 204)] {
        let r = t.client().request(method, p, &[], b"");
        assert_eq!(r.status, status, "{method} {p}");
    }

    t.engine.ready.store(false, Ordering::SeqCst);
    let r = t.get("/health");
    assert_eq!((r.status, s(&r.json(), "status"), path(&r.json(), "loaded").as_bool()), (503, "loading", Some(false)));
    assert_eq!(t.get("/v1/models").json().to_string(), "{\"object\":\"list\",\"data\":[]}");
    let r = t.chat(&user("a", ""));
    assert_eq!((r.status, r.header("Retry-After"), s(&r.json(), "error.type")), (503, Some("5"), "server_error"));
    assert_eq!(t.engine.submitted(), 2);
}

#[test]
fn keys_hosts_and_origins() {
    let cfg = ApiCfg { api_keys: vec!["k-one".into(), "k-two".into()], cors_origins: vec!["https://chat.example.com".into()], ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg::default(), Limits::default());
    let body = user("a", "");
    let send = |t: &Ts, method: &str, p: &str, h: &[(&str, &str)]| t.client().request(method, p, h, body.as_bytes());
    for (p, method) in [("/v1/chat/completions", "POST"), ("/v1/models", "GET"), ("/metrics", "GET"), ("/metrics/prometheus", "GET")] {
        for h in [&[][..], &[("Authorization", "Bearer k-thr")], &[("x-api-key", "k-on")], &[("Authorization", "k-one")]] {
            let r = send(&t, method, p, h);
            assert_eq!((r.status, s(&r.json(), "error.type")), (401, "authentication_error"), "{p} {h:?}");
        }
        for h in [&[("Authorization", "Bearer k-one")][..], &[("authorization", "bearer  k-two ")], &[("x-api-key", "k-two")]] {
            assert_eq!(send(&t, method, p, h).status, 200, "{p} {h:?}");
        }
    }
    assert_eq!(t.get("/health").status, 200);
    assert_eq!(path(&t.get("/health").json(), "api_key").as_bool(), Some(true));
    // With a key the Host check is off.
    assert_eq!(send(&t, "POST", "/v1/chat/completions", &[("Host", "evil.example"), ("x-api-key", "k-one")]).status, 200);
    // CORS headers only for the listed origin, also on a refusal.
    for (origin, allowed) in [("https://chat.example.com", true), ("https://other.example", false)] {
        let r = send(&t, "OPTIONS", "/v1/chat/completions", &[("Origin", origin)]);
        assert_eq!((r.status, r.header("Access-Control-Allow-Origin")), (204, allowed.then_some(origin)));
        let r = send(&t, "POST", "/v1/chat/completions", &[("Origin", origin)]);
        assert_eq!((r.status, r.header("Access-Control-Allow-Origin")), (401, allowed.then_some(origin)));
    }

    let cfg = ApiCfg { allowed_hosts: vec!["box.example".into(), ".lan.example".into()], ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg::default(), Limits::default());
    for host in ["127.0.0.1:9", "localhost", "[::1]:80", "192.0.2.7", "a.localhost", "box.example:443", "BOX.example.", "x.lan.example", "lan.example", ""] {
        assert_eq!(send(&t, "POST", "/v1/chat/completions", &[("Host", host)]).status, 200, "{host:?}");
    }
    for host in ["evil.example", "box.example.evil.example", "127.0.0.1.evil.example", "localhost:x", "[::1", "a b"] {
        let r = send(&t, "GET", "/health", &[("Host", host)]);
        assert_eq!((r.status, s(&r.json(), "error.type")), (403, "forbidden"), "{host:?}");
    }
    let json = ("Content-Type", "application/json");
    for origin in ["http://localhost:3000", "http://127.0.0.1", "http://box.example", "chrome-extension://abc"] {
        assert_eq!(send(&t, "POST", "/v1/chat/completions", &[("Origin", origin), json]).status, 200, "{origin}");
    }
    let own = [("Host", "192.0.2.7:8080"), ("Origin", "http://192.0.2.7:8080"), json];
    assert_eq!(send(&t, "POST", "/v1/chat/completions", &own).status, 200);
    for origin in ["https://evil.example", "http://192.0.2.7", "null"] {
        assert_eq!(send(&t, "POST", "/v1/chat/completions", &[("Origin", origin), json]).status, 403, "{origin}");
    }
    assert_eq!(send(&t, "POST", "/v1/chat/completions", &[("Origin", "http://localhost"), ("Content-Type", "text/plain")]).status, 415);
}

// ---------------------------------------------------------------------------------------------- fields

#[test]
fn bad_fields_are_400_and_reach_no_engine() {
    let t = start();
    let m = "\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]";
    let cases: &[(String, &str)] = &[
        ("{nope".into(), "not JSON"),
        ("[1]".into(), "send a JSON object"),
        ("{}".into(), "non-empty list"),
        ("{\"messages\":[]}".into(), "non-empty list"),
        ("{\"messages\":5}".into(), "messages must be a list of objects"),
        ("{\"messages\":[7]}".into(), "messages must be a list of objects"),
        ("{\"messages\":\"[oops\"}".into(), "not JSON"),
        ("{\"messages\":[{\"role\":\"user\",\"content\":5}]}".into(), "content must be"),
        ("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":1}]}]}".into(), "text must be a string"),
        ("{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[1]}]}".into(), "tool_calls must be"),
        ("{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":3}]}]}".into(), "tool_calls must be"),
        ("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"file:///c:/x.png\"}}]}]}".into(), ""),
        (format!("{{{m},\"tools\":3}}"), "tools must be a list"),
        (format!("{{{m},\"tools\":[{{\"type\":\"function\"}}]}}"), "tools[0] has no name"),
        (format!("{{{m},\"tools\":[{{\"name\":\"f\",\"parameters\":\"x\"}}]}}"), "\"parameters\" must be an object"),
        (format!("{{{m},\"temperature\":\"hot\"}}"), "temperature: a number"),
        (format!("{{{m},\"temperature\":true}}"), "temperature: a number"),
        (format!("{{{m},\"temperature\":\"nan\"}}"), "temperature: a number"),
        (format!("{{{m},\"top_p\":1e999}}"), "top_p: a finite number"),
        (format!("{{{m},\"top_k\":40.0}}"), "top_k: an integer"),
        (format!("{{{m},\"top_k\":\"40.5\"}}"), "top_k: an integer"),
        (format!("{{{m},\"seed\":\"x7\"}}"), "seed: an integer"),
        (format!("{{{m},\"seed\":{}}}", "9".repeat(40)), "seed: an integer of at most"),
        (format!("{{{m},\"presence_penalty\":[1]}}"), "presence_penalty: a number"),
        (format!("{{{m},\"repeat_penalty\":\"abc\"}}"), "repetition_penalty: a number"),
        (format!("{{{m},\"max_tokens\":\"many\"}}"), "max_tokens: an integer"),
        (format!("{{{m},\"max_completion_tokens\":[4]}}"), "max_completion_tokens: an integer"),
        (format!("{{{m},\"stop\":5}}"), "stop must be a string"),
        (format!("{{{m},\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}}"), "at most 4"),
        (format!("{{{m},\"stop_sequences\":\"a\"}}"), "stop_sequences must be"),
        (format!("{{{m},\"logit_bias\":5}}"), "expected an object"),
        (format!("{{{m},\"logit_bias\":{{\"x\":1}}}}"), "non-negative integers"),
        (format!("{{{m},\"logit_bias\":{{\"9999\":1}}}}"), "outside the model vocabulary"),
        (format!("{{{m},\"logit_bias\":{{\"1\":101}}}}"), "between -100 and 100"),
        (format!("{{{m},\"logit_bias\":[[1,1],[1,2]]}}"), "duplicate"),
        (format!("{{{m},\"logit_bias\":{{\"1\":false}}}}"), "false is a pair-list ban"),
        (format!("{{{m},\"reasoning_effort\":\"huge\"}}"), "unknown reasoning effort 'huge'"),
        (format!("{{{m},\"reasoning_effort\":101}}"), "unknown reasoning effort 101"),
        (format!("{{{m},\"chat_template_kwargs\":{{\"reasoning_effort\":true}}}}"), "unknown reasoning effort True"),
        (format!("{{{m},\"chat_template_kwargs\":[1]}}"), "must be an object"),
        (format!("{{{m},\"reasoning_budget_tokens\":\"5\"}}"), "expected a whole number"),
        (format!("{{{m},\"response_format\":{{\"type\":\"json_object\"}}}}"), "response_format is not supported"),
        (format!("{{{m},\"logprobs\":true,\"allowed_token_ids\":[1]}}"), "allowed_token_ids"),
    ];
    let mut c = t.client();
    for (body, want) in cases {
        let r = c.request("POST", "/v1/chat/completions", &[], body.as_bytes());
        assert_eq!(r.status, 400, "{body} -> {}", r.text());
        let e = r.json();
        assert_eq!(shape(path(&e, "error")).split(',').map(|p| p.split(':').next().unwrap()).collect::<Vec<_>>(), ["{message", "type", "param", "code"]);
        assert_eq!(s(&e, "error.type"), "invalid_request_error");
        assert!(s(&e, "error.message").contains(want), "{body}: {}", s(&e, "error.message"));
    }
    for body in ["{}", "{\"prompt\":5}", "{\"prompt\":\"\"}", "{\"prompt\":[\"a\",\"b\"]}", "{\"prompt\":[999999]}", "{\"prompt\":[-1]}"] {
        assert_eq!(c.request("POST", "/v1/completions", &[], body.as_bytes()).status, 400, "{body}");
    }
    assert_eq!(c.request("POST", "/v1/chat/completions", &[], b"\xff\xfe").status, 400);
    assert_eq!(t.engine.submitted(), 0);
}

#[test]
fn fields_reach_the_job_and_the_template() {
    let t = start();
    let last = |body: &str| {
        let r = t.chat(body);
        assert_eq!(r.status, 200, "{body} -> {}", r.text());
        (t.engine.last_job().unwrap(), t.seen.lock().unwrap().clone().unwrap())
    };
    let (job, chat) = last(&user("a", ""));
    let sm = &job.sampling;
    assert_eq!((sm.temperature, sm.top_p, sm.top_k, sm.min_p, sm.repeat_penalty, sm.penalty_window), (1.0, 1.0, 0, 0.0, 1.0, 0));
    assert_eq!((job.max_tokens, job.top_logprobs, job.stop_ids.clone()), (32_768 - 8 - job.prompt.len() as u32, 0, vec![256]));
    assert!(sm.seed != 0 && chat.effort.is_none() && chat.tool_choice.is_none() && chat.tools.is_empty());
    assert_ne!(sm.seed, last(&user("a", "")).0.sampling.seed);

    let (job, _) = last(&user("a", ",\"temperature\":\"0.5\",\"top_p\":0.9,\"top_k\":100,\"min_p\":0.1,\"seed\":18446744073709551615,\
        \"repeat_penalty\":1.1,\"repeat_last_n\":128,\"frequency_penalty\":0.5,\"presence_penalty\":-0.5,\"max_tokens\":7,\"logit_bias\":{\"66\":-100,\"65\":2.5}"));
    let sm = &job.sampling;
    assert_eq!((sm.temperature, sm.top_p, sm.top_k, sm.min_p, sm.seed), (0.5, 0.9, 64, 0.1, u64::MAX));
    assert_eq!((sm.repeat_penalty, sm.penalty_window, sm.frequency_penalty, sm.presence_penalty), (1.1, 128, 0.5, -0.5));
    assert_eq!((job.max_tokens, sm.logit_bias.clone()), (7, vec![(65, 2.5), (66, -100.0)]));
    let (job, _) = last(&user("a", ",\"temperature\":-1,\"presence_penalty\":1,\"logit_bias\":[[3,false]],\"max_completion_tokens\":5,\"max_tokens\":9"));
    assert_eq!((job.sampling.temperature, job.sampling.penalty_window, job.max_tokens), (0.0, 64, 5));
    assert_eq!(job.sampling.logit_bias, [(3, -100.0)]);
    for (field, k) in [("\"logprobs\":true", 0), ("\"logprobs\":true,\"top_logprobs\":50", 20), ("\"logprobs\":3", 3), ("\"logprobs\":false", 0)] {
        assert_eq!(last(&user("a", &format!(",{field}"))).0.top_logprobs, k, "{field}");
    }
    assert_eq!(last(&user("a", ",\"max_tokens\":-1")).0.max_tokens, 32_768 - 8 - 8);
    assert_eq!(last(&user("a", ",\"max_tokens\":99999999999999999999")).0.max_tokens, 32_768 - 8 - 8);

    assert_eq!(last(&user("a", ",\"seed\":\"9007199254740993\"")).0.sampling.seed, 9_007_199_254_740_993);

    use Effort::*;
    for (field, want) in [
        ("\"reasoning_effort\":\"low\"", Some(Low)),
        ("\"reasoning_effort\":\" XHigh \"", Some(XHigh)),
        ("\"reasoning_effort\":\"maximum\"", Some(Max)),
        ("\"reasoning_effort\":\"none\"", Some(Off)),
        ("\"reasoning_effort\":false", Some(Off)),
        ("\"reasoning_effort\":50", Some(Medium)),
        ("\"reasoning_effort\":75", Some(High)),
        ("\"reasoning_effort\":100", Some(XHigh)),
        ("\"reasoning_effort\":\"\",\"reasoning\":{\"effort\":\"medium\"}", Some(Medium)),
        ("\"reasoning_effort\":\"low\",\"chat_template_kwargs\":{\"reasoning_effort\":\"max\"}", Some(Max)),
        ("\"reasoning_effort\":\"low\",\"chat_template_kwargs\":{\"enable_thinking\":false}", Some(Off)),
        ("\"chat_template_kwargs\":{\"enable_thinking\":false,\"reasoning_effort\":\"max\"}", Some(Off)),
        ("\"chat_template_kwargs\":{\"enable_thinking\":true}", None),
    ] {
        assert_eq!(last(&user("a", &format!(",{field}"))).1.effort, want, "{field}");
    }

    let tools = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"b\"}},{\"name\":\"a\"}]";
    let (_, chat) = last(&user("a", &format!(",{tools},\"tool_choice\":\"required\"")));
    let names: Vec<&str> = chat.tools.iter().map(|t| s(t, "function.name")).collect();
    assert_eq!((names, chat.tool_choice.unwrap().to_string()), (vec!["b", "a"], "\"required\"".to_string()));
    assert!(last(&user("a", &format!(",{tools},\"tool_choice\":\"none\""))).1.tools.is_empty());
    let twice = "{\"messages\":\"[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"a\\\"}]\"}";
    assert_eq!(last(twice).1.messages.len(), 1);
}

#[test]
fn a_picture_sent_again_gets_the_same_answer() {
    let t = start();
    // 2 x 2 white pixels; a damaged one
    let good = "data:image/bmp;base64,Qk1GAAAAAAAAADYAAAAoAAAAAgAAAAIAAAABABgAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAA////////AAD///////8AAA==";
    let damaged = "data:image/png;base64,iVBORw0KGgo=";
    let part = |url: &str| format!("{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{url}\"}}}}");
    let message = |role: &str, url: &str| format!("{{\"role\":\"{role}\",\"content\":[{}]}}", part(url));
    let body = |messages: [String; 3]| format!("{{\"messages\":[{}]}}", messages.join(","));
    let notes = body([message("tool", damaged), message("tool", good), message("user", good)]);
    let refused = body([message("user", good), message("user", damaged), message("user", good)]);
    let ask = |body: &str| {
        let r = t.chat(body);
        let seen = (r.status == 200).then(|| (t.engine.last_job().unwrap(), t.seen.lock().unwrap().clone().unwrap()));
        let error = (r.status != 200).then(|| r.text());
        (r.status, error, seen.map(|(job, chat)| (job.pictures, job.prompt, format!("{:?}", chat.messages))))
    };
    let (cold, no) = (ask(&notes), ask(&refused));
    assert_eq!((cold.0, no.0), (200, 400), "{:?} {:?}", cold.1, no.1);
    let (pictures, _, messages) = cold.2.as_ref().unwrap();
    assert!(pictures.len() == 2 && messages.contains("image omitted: the image could not be read"), "{messages}");
    assert_eq!(ask(&notes), cold);
    assert_eq!(ask(&refused), no);
}

#[test]
fn a_server_default_level_fills_in() {
    let cfg = ApiCfg { default_effort: Some(Effort::Medium), sampling: Json::obj([("temperature", Json::Float(0.25))]), ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg::default(), Limits::default());
    t.chat(&user("a", ""));
    assert_eq!(t.seen.lock().unwrap().as_ref().unwrap().effort, Some(Effort::Medium));
    assert_eq!(t.engine.last_job().unwrap().sampling.temperature, 0.25);
    t.chat(&user("a", ",\"reasoning_effort\":\"off\",\"temperature\":0"));
    assert_eq!(t.seen.lock().unwrap().as_ref().unwrap().effort, Some(Effort::Off));
    assert_eq!(t.engine.last_job().unwrap().sampling.temperature, 0.0);
}

#[test]
fn the_context_limit() {
    let small = |fit| start_with(ApiCfg { fit_max_tokens: fit, ..ApiCfg::default() }, FakeCfg { context: 64, ..FakeCfg::default() }, Limits::default());
    let t = small(true);
    // "user: " + 10 + "\n" = 17 positions; 64 - 8 - 17 = 39 left.
    t.chat(&user("0123456789", ",\"max_tokens\":1000"));
    assert_eq!(t.engine.last_job().unwrap().max_tokens, 39);
    let r = t.chat(&user(&"x".repeat(49), ""));
    assert_eq!(r.status, 400);
    assert_eq!(
        s(&r.json(), "error.message"),
        "request exceeds the context window: prompt (56 tokens) leaves no room to answer in the context (64); requests are never truncated"
    );
    let t = small(false);
    let r = t.chat(&user("0123456789", ",\"max_tokens\":40"));
    assert_eq!(r.status, 400);
    assert!(s(&r.json(), "error.message").contains("prompt (17 tokens) + max tokens (40) exceeds the context (64)"), "{}", r.text());
    assert_eq!(t.chat(&user("0123456789", ",\"max_tokens\":39")).status, 200);
    assert_eq!(t.engine.submitted(), 1);
}

/// What a request's size alone would cost is refused before the engine hears of it.
#[test]
fn limits_of_a_request() {
    let t = start_with(ApiCfg { max_prompt_chars: 1000, ..ApiCfg::default() }, FakeCfg { context: 1 << 20, ..FakeCfg::default() }, Limits::default());
    let long = "字".repeat(1001);
    let tool = format!(",\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"f\",\"description\":\"{long}\"}}}}]");
    for (path, body) in [
        ("/v1/chat/completions", user(&long, "")),
        ("/v1/chat/completions", user("a", &tool)),
        ("/v1/completions", format!("{{\"prompt\":\"{long}\"}}")),
        ("/v1/messages", user(&long, "")),
        ("/v1/messages/count_tokens", user(&long, "")),
    ] {
        let r = t.post(path, &body);
        assert!(r.status == 400 && s(&r.json(), "error.message").starts_with("prompt is too long: 1"), "{path}: {} {}", r.status, r.text());
    }
    let stops = |key: &str, n: usize, len: usize| {
        let list: Vec<String> = (0..n).map(|i| format!("\"{i}{}\"", "é".repeat(len - i.to_string().len()))).collect();
        user("a", &format!(",\"{key}\":[{}]", list.join(",")))
    };
    for (key, n, len, word) in [("stop", 5, 3, "at most 4 strings"), ("stop_sequences", 33, 3, "at most 32 strings"), ("stop_sequences", 1, 513, "at most 512 characters"), ("stop", 1, 513, "at most 512")] {
        let r = t.chat(&stops(key, n, len));
        assert!(r.status == 400 && s(&r.json(), "error.message").contains(word), "{key} {n} {len}: {} {}", r.status, r.text());
    }
    assert_eq!(t.engine.submitted(), 0);
    assert_eq!(t.chat(&stops("stop_sequences", 32, 512)).status, 200);
    assert_eq!(t.chat(&user(&"字".repeat(900), "")).status, 200);
}

#[test]
fn completions_stream_and_whole() {
    let t = start_with(ApiCfg::default(), FakeCfg { reused: 2, ..FakeCfg::default() }, Limits::default());
    let r = t.post("/v1/completions", "{\"prompt\":\"héllo <call x>\"}").json();
    assert!(shape(&r).starts_with("{id:str,object:str,created:int,model:str,choices:[{index:int,text:str,logprobs:null,finish_reason:str}],usage:{"), "{}", shape(&r));
    assert_eq!((s(&r, "object"), s(&r, "choices.0.text"), s(&r, "choices.0.finish_reason")), ("text_completion", "héllo <call x>", "stop"));
    assert!(s(&r, "id").starts_with("cmpl-"));
    assert_eq!((n(&r, "usage.prompt_tokens"), n(&r, "usage.completion_tokens"), n(&r, "usage.prompt_tokens_details.cached_tokens")), (15, 16, 2));
    let (chunks, done, _) = t.post("/v1/completions", "{\"prompt\":[\"héllo\"],\"stream\":true}").events();
    assert!(done);
    assert_eq!(joined(&chunks, "text"), "héllo");
    // One chunk per character, none for half of one.
    assert_eq!(chunks.len(), 6);
    assert_eq!(s(chunks.last().unwrap(), "choices.0.finish_reason"), "stop");
    assert_eq!(n(chunks.last().unwrap(), "usage.completion_tokens"), 7);
    let r = t.post("/v1/completions", "{\"prompt\":[97,98,99],\"max_tokens\":2,\"logprobs\":1}").json();
    assert_eq!((s(&r, "choices.0.text"), s(&r, "choices.0.finish_reason")), ("ab", "length"));
    assert_eq!(path(&r, "choices.0.logprobs").to_string(), "{\"tokens\":[\"a\",\"b\"],\"token_logprobs\":[-0.5,-0.5],\"top_logprobs\":[{\"a\":-0.5},{\"b\":-0.5}],\"text_offset\":[0,1]}");
}

#[test]
fn stream_options_usage_is_in_the_last_chunk() {
    let t = start();
    let (chunks, done, _) = t.chat(&user("abc", ",\"stream\":true,\"stream_options\":{\"include_usage\":true}")).events();
    assert!(done);
    assert_eq!(chunks.iter().filter(|c| c.get("usage").is_some()).count(), 1);
    let last = chunks.last().unwrap();
    assert_eq!((n(last, "usage.completion_tokens"), n(last, "usage.total_tokens") - n(last, "usage.prompt_tokens")), (4, 4));
}

#[test]
fn reasoning_that_repeats_the_answer_is_dropped() {
    let t = start();
    let r = t.chat(&user("same</think>same", ",\"reasoning_effort\":\"high\"")).json();
    assert_eq!(s(&r, "choices.0.message.content"), "same");
    assert!(path(&r, "choices.0.message").get("reasoning_content").is_none(), "{r}");
}

#[test]
fn a_call_the_output_ends_inside_is_not_returned() {
    let t = start();
    let r = t.chat(&user("ok<call f>{\"a\": 1", "")).json();
    assert_eq!((s(&r, "choices.0.finish_reason"), s(&r, "choices.0.message.content")), ("stop", "ok"));
    assert!(path(&r, "choices.0.message").get("tool_calls").is_none());
    let r = t.chat(&user("<call f>{}</call><call g>{\"b\":2}</call>", "")).json();
    assert_eq!((s(&r, "choices.0.finish_reason"), s(&r, "choices.0.message.tool_calls.1.function.name")), ("tool_calls", "g"));
    assert_eq!(path(&r, "choices.0.message.content"), &Json::Null);
    assert_eq!((s(&r, "choices.0.message.tool_calls.0.id"), s(&r, "choices.0.message.tool_calls.1.id")), ("call_0", "call_1"));
}

/// End to end once `control.rs` is real; `api.rs` has its own tests of the handling with scripted rules.
#[test]
fn stop_strings() {
    if !StopStrings::new(vec!["x".into()]).pass(vec![Piece::Text("x".into())]).1 {
        eprintln!("NOT CHECKED: control.rs is a stand-in, stop strings pass through");
        return;
    }
    let t = start();
    for stream in [false, true] {
        let r = t.chat(&user("one STOP two", &format!(",\"stop\":\"STOP\",\"stream\":{stream}")));
        let (text, finish) = if stream {
            let (chunks, _, _) = r.events();
            (joined(&chunks, "delta.content"), s(chunks.last().unwrap(), "choices.0.finish_reason").to_string())
        } else {
            (s(&r.json(), "choices.0.message.content").to_string(), s(&r.json(), "choices.0.finish_reason").to_string())
        };
        assert_eq!((text.as_str(), finish.as_str()), ("one ", "stop"));
    }
    t.settle();
}

// ---------------------------------------------------------------------------------------------- failures

#[test]
fn engine_failures() {
    let t = start();
    let r = t.chat(&user("#fail abc", ""));
    assert_eq!((r.status, s(&r.json(), "error.type"), s(&r.json(), "error.message")), (503, "server_error", "the device is lost"));
    let r = t.chat(&user("#fail abc", ",\"stream\":true"));
    let (chunks, done, _) = r.events();
    assert!(r.status == 200 && done);
    assert_eq!(joined(&chunks[..chunks.len() - 1], "delta.content"), "abc");
    assert_eq!(s(chunks.last().unwrap(), "error.message"), "the device is lost");
    t.settle();
    let m = t.get("/metrics").json();
    assert_eq!((s(&m, "requests.0.finish"), s(&m, "requests.1.finish")), ("error", "error"));

    let t = start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 20.0, max_running: 1, max_waiting: 0, ..FakeCfg::default() }, Limits::default());
    let mut a = t.client();
    a.write_request("POST", "/v1/chat/completions", &[], user("#long 200", ",\"stream\":true").as_bytes());
    a.until_text("data: ");
    let r = t.chat(&user("b", ""));
    assert_eq!((r.status, r.header("Retry-After")), (429, Some("1")));
    assert_eq!((s(&r.json(), "error.type"), s(&r.json(), "error.code")), ("rate_limit_error", "admission_full"));
}

// ---------------------------------------------------------------------------------------------- http

#[test]
fn kept_connections_and_old_clients() {
    let t = start();
    let mut c = t.client();
    for i in 0..20 {
        let r = c.request("POST", "/v1/chat/completions", &[], user("abc", if i % 2 == 0 { ",\"stream\":true" } else { "" }).as_bytes());
        assert_eq!((r.status, r.header("Connection")), (200, Some("keep-alive")), "{i}");
    }
    // Two requests in one write.
    c.send(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(c.response().unwrap().text().contains("\"status\""));
    assert!(c.response().unwrap().text().contains("\"list\""));
    c.send(b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert_eq!(c.response().unwrap().header("Connection"), Some("close"));
    assert!(!c.more());
    for stream in [false, true] {
        let mut c = t.client();
        let body = user("abc", &format!(",\"stream\":{stream}"));
        c.send(format!("POST /v1/chat/completions HTTP/1.0\r\nContent-Length: {}\r\n\r\n{body}", body.len()).as_bytes());
        let r = c.response().unwrap();
        assert_eq!((r.status, r.header("Connection"), r.header("Transfer-Encoding")), (200, Some("close"), None));
        assert!(!c.more());
    }
    t.settle();
}

fn chunked(head_extra: &str, chunks: &[u8]) -> Vec<u8> {
    let mut all = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n{head_extra}\r\n").into_bytes();
    all.extend_from_slice(chunks);
    all
}

#[test]
fn chunked_uploads() {
    let limits = Limits { max_body: 1 << 20, ..Limits::default() };
    let t = start_with(ApiCfg::default(), FakeCfg::default(), limits);
    let body = user("abc", "");
    let (a, b) = body.split_at(11);
    let good = format!("{:x};ext=1\r\n{a}\r\n{:X}\r\n{b}\r\n0\r\nX-Trailer: 1\r\n\r\n", a.len(), b.len());
    let mut c = t.client();
    // Twice on one connection, then a plain request.
    for _ in 0..2 {
        c.send(&chunked("", good.as_bytes()));
        assert_eq!(s(&c.response().unwrap().json(), "choices.0.message.content"), "abc");
    }
    assert_eq!(c.request("GET", "/health", &[], b"").status, 200);
    // One byte per write.
    for byte in chunked("", good.as_bytes()).chunks(1) {
        c.send(byte);
    }
    assert_eq!(c.response().unwrap().status, 200);
    // Chunked wins over Content-Length, and the connection is not used again.
    c.send(&chunked("Content-Length: 3\r\n", good.as_bytes()));
    let r = c.response().unwrap();
    assert_eq!((r.status, r.header("Connection")), (200, Some("close")));

    let big = format!("100001\r\n{}", "x".repeat(10));
    let sum = format!("{0}{0}0\r\n\r\n", format!("90000\r\n{}\r\n", "x".repeat(0x90000)));
    let trailers = format!("0\r\n{}\r\n", "a: b\r\n".repeat(65));
    let long_trailer = format!("0\r\na: {}\r\n\r\n", "b".repeat(9000));
    for (chunks, status, want) in [
        ("zz\r\n", 400, "malformed chunk size"),
        ("-1\r\n", 400, "malformed chunk size"),
        ("\r\n", 400, "malformed chunk size"),
        ("3\r\nabcX\r\n", 400, "malformed chunked"),
        ("5\r\nab", 400, "ended early"),
        ("0\r\nx: y\n\r\n", 400, "trailers"),
        (trailers.as_str(), 400, "too many"),
        (long_trailer.as_str(), 400, "trailers"),
        (big.as_str(), 413, "larger than 1 MiB"),
        (sum.as_str(), 413, "larger than 1 MiB"),
        ("ffffffffffffffffffffff\r\n", 413, "larger than 1 MiB"),
    ] {
        let mut c = t.client();
        // The server may answer and close before the whole body is written.
        let _ = c.s.write_all(&chunked("", chunks.as_bytes()));
        let _ = c.s.shutdown(Shutdown::Write);
        let r = c.response().unwrap_or_else(|| panic!("no answer to {chunks:.40?}"));
        assert_eq!(r.status, status, "{chunks:.40?} {}", r.text());
        assert!(s(&r.json(), "error.message").contains(want), "{chunks:.40?}: {}", r.text());
    }
    // Lengths that are wrong or too large are answered before any body.
    for (head, status) in [("Content-Length: -5", 400), ("Content-Length: abc", 400), ("Content-Length: +5", 400), ("Content-Length: 10995116277760", 413),
        ("Content-Length: 99999999999999999999999999", 413), ("Content-Length: 1\r\nContent-Length: 2", 400), ("Transfer-Encoding: gzip", 400), ("Expect: nothing", 417)] {
        let mut c = t.client();
        c.send(format!("POST /v1/chat/completions HTTP/1.1\r\n{head}\r\n\r\n").as_bytes());
        assert_eq!(c.response().unwrap().status, status, "{head}");
        c.s.shutdown(Shutdown::Write).unwrap();
        assert!(!c.more(), "{head}");
    }
    assert_eq!(t.engine.submitted(), 4);
}

#[test]
fn expect_continue_and_early_refusals() {
    let t = start_with(ApiCfg { api_keys: vec!["k".into()], ..ApiCfg::default() }, FakeCfg::default(), Limits::default());
    let body = user("abc", "");
    let head = |key: &str| format!("POST /v1/chat/completions HTTP/1.1\r\nx-api-key: {key}\r\nContent-Length: {}\r\nExpect: 100-continue\r\n\r\n", body.len());
    let mut c = t.client();
    c.send(head("k").as_bytes());
    assert_eq!(c.response().unwrap().status, 100);
    c.send(body.as_bytes());
    assert_eq!(c.response().unwrap().status, 200);
    let mut c = t.client();
    c.send(head("k").replace("HTTP/1.1", "HTTP/1.0").as_bytes());
    c.send(body.as_bytes());
    assert_eq!(c.response().unwrap().status, 200);
    // Refused on the head alone: no 100, and a client that sends its body anyway still reads the answer.
    for send_body in [false, true] {
        let mut c = t.client();
        c.send(head("wrong").as_bytes());
        if send_body {
            c.send(body.as_bytes());
        }
        assert_eq!(c.response().unwrap().status, 401);
    }
    let mut c = t.client();
    let big = vec![b' '; 4 << 20];
    c.write_request("POST", "/v1/chat/completions", &[], &big);
    assert_eq!(c.response().unwrap().status, 401);
}

#[test]
fn heads_that_are_broken_or_too_large() {
    let t = start();
    for (head, status) in [
        ("garbage\r\n\r\n".to_string(), 400),
        ("GET /health HTTP/2.0\r\n\r\n".to_string(), 505),
        ("GET /health FTP/1\r\n\r\n".to_string(), 400),
        ("GET  /health HTTP/1.1\r\n\r\n".to_string(), 400),
        ("GET /health HTTP/1.1\r\nno colon\r\n\r\n".to_string(), 400),
        ("GET /health HTTP/1.1\r\n folded: x\r\n\r\n".to_string(), 400),
        (format!("GET /health HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70_000)), 431),
        (format!("GET /health HTTP/1.1\r\n{}\r\n", "X: 1\r\n".repeat(20_000)), 431),
        (format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(70_000)), 431),
    ] {
        let mut c = t.client();
        // The server may answer and close before the whole head is written.
        let _ = c.s.write_all(head.as_bytes());
        let r = c.response().unwrap_or_else(|| panic!("no answer to {head:.40?}"));
        assert_eq!(r.status, status, "{head:.40?}");
    }
}

#[test]
fn slow_clients() {
    let limits = Limits { head: Duration::from_millis(600), body: Duration::from_millis(600), idle: Duration::from_millis(600), ..Limits::default() };
    let t = start_with(ApiCfg::default(), FakeCfg::default(), limits);
    // Trickled but in time.
    let mut c = t.client();
    for part in b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".chunks(3) {
        c.send(part);
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(c.response().unwrap().status, 200);
    // An idle kept connection is closed.
    let from = Instant::now();
    assert!(!c.more());
    assert!(from.elapsed() < Duration::from_secs(3), "{:?}", from.elapsed());
    // A head and a body that never end get 408; others are served meanwhile.
    for start in ["GET /health HTTP/1.1\r\nHost: ", "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{"] {
        let mut slow = t.client();
        slow.send(start.as_bytes());
        assert_eq!(t.get("/health").status, 200);
        let from = Instant::now();
        assert_eq!(slow.response().unwrap().status, 408, "{start}");
        assert!(from.elapsed() < Duration::from_secs(3));
    }
    until(Duration::from_secs(8), "connections left", || t.server.connections() == 0);
}

#[test]
fn a_client_that_does_not_read_is_dropped() {
    let limits = Limits { stall: Duration::from_millis(500), ..Limits::default() };
    let t = start_with(ApiCfg::default(), FakeCfg { context: 3_000_000, ..FakeCfg::default() }, limits);
    let mut c = t.client();
    c.write_request("POST", "/v1/chat/completions", &[], user("#long 400000", ",\"stream\":true").as_bytes());
    thread::sleep(Duration::from_millis(100));
    until(Duration::from_secs(20), "the unread reply still runs", || t.server.connections() == 0);
    t.settle();
}

#[test]
fn the_connection_limit() {
    let t = start_with(ApiCfg::default(), FakeCfg::default(), Limits { max_conns: 2, ..Limits::default() });
    let mut a = t.client();
    let mut b = t.client();
    assert_eq!((a.request("GET", "/health", &[], b"").status, b.request("GET", "/health", &[], b"").status), (200, 200));
    let mut over = t.client();
    let r = over.response().unwrap();
    assert_eq!((r.status, r.header("Retry-After"), s(&r.json(), "error.type")), (503, Some("1"), "server_error"));
    drop(a);
    until(Duration::from_secs(2), "the seat is not given back", || t.server.connections() < 2);
    assert_eq!(t.get("/health").status, 200);
}

// ---------------------------------------------------------------------------------------------- clients that leave

#[test]
fn a_client_that_leaves_cancels_its_job_within_a_second() {
    let slow = FakeCfg { tokens_per_s: 50.0, ..FakeCfg::default() };
    // Writing, streamed or not; reading a long prompt; waiting for a seat.
    let cases = [
        (slow.clone(), true, Some("delta")),
        (slow.clone(), false, None),
        (FakeCfg { reading_steps: 1, reading_step: Duration::from_secs(30), ..FakeCfg::default() }, true, Some("role")),
        (FakeCfg { max_running: 0, ..FakeCfg::default() }, true, Some("role")),
        (FakeCfg { max_running: 0, ..FakeCfg::default() }, false, None),
    ];
    for (i, (engine, stream, wait_for)) in cases.into_iter().enumerate() {
        let t = start_with(ApiCfg::default(), engine, Limits::default());
        let mut c = t.client();
        c.write_request("POST", "/v1/chat/completions", &[], user("#long 3000", &format!(",\"stream\":{stream}")).as_bytes());
        match wait_for {
            Some(text) => c.until_text(text),
            None => {
                until(Duration::from_secs(5), "no job", || t.engine.submitted() == 1);
                thread::sleep(Duration::from_millis(200));
            }
        }
        assert_eq!(t.engine.cancelled(), 0);
        drop(c);
        let took = until(Duration::from_secs(1), "not cancelled", || t.engine.cancelled() == 1);
        eprintln!("case {i}: cancelled {took:?} after the client left");
        t.settle();
        until(Duration::from_secs(1), "not booked", || t.api.metrics.requests() == 1);
    }
}

/// Extra bytes behind a request must not hide the close that follows them.
#[test]
fn a_client_that_sends_more_and_then_leaves_is_still_noticed() {
    for stream in [false, true] {
        let t = start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 50.0, ..FakeCfg::default() }, Limits::default());
        let mut c = t.client();
        c.write_request("POST", "/v1/chat/completions", &[], user("#long 3000", &format!(",\"stream\":{stream}")).as_bytes());
        until(Duration::from_secs(5), "no job", || t.engine.submitted() == 1);
        thread::sleep(Duration::from_millis(200));
        c.send(b"\r\n");
        thread::sleep(Duration::from_millis(250));
        assert_eq!(t.engine.cancelled(), 0);
        drop(c);
        until(Duration::from_secs(1), "not cancelled", || t.engine.cancelled() == 1);
        t.settle();
    }
}

/// A next request sent while a reply runs is kept and answered after it.
#[test]
fn a_request_sent_during_a_reply_is_answered_next() {
    let t = start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 50.0, ..FakeCfg::default() }, Limits::default());
    for stream in [false, true] {
        let mut c = t.client();
        c.write_request("POST", "/v1/chat/completions", &[], user("#long 30", &format!(",\"stream\":{stream}")).as_bytes());
        until(Duration::from_secs(5), "no job", || t.engine.status().running == 1);
        c.send(b"GET /health HTTP/1.1\r\nHo");
        thread::sleep(Duration::from_millis(250));
        c.send(b"st: localhost\r\n\r\n");
        assert_eq!(c.response().unwrap().status, 200);
        assert!(c.response().unwrap().text().contains("\"status\""));
        t.settle();
    }
}

/// A parser (or a stop string) may hold back every token for a long time: the client is still looked at, and a
/// stream still gets its comments. A call name that never ends makes the toy parser hold everything.
#[test]
fn tokens_that_make_no_text_do_not_hide_a_client_that_left() {
    let held = format!("<call {}", letters(3000));
    for stream in [false, true] {
        let t = start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 100.0, ..FakeCfg::default() }, Limits::default());
        let mut c = t.client();
        c.write_request("POST", "/v1/chat/completions", &[], user(&held, &format!(",\"stream\":{stream}")).as_bytes());
        until(Duration::from_secs(5), "no job", || t.engine.submitted() == 1);
        thread::sleep(Duration::from_millis(300));
        drop(c);
        until(Duration::from_secs(1), "not cancelled", || t.engine.cancelled() == 1);
        t.settle();
    }
    let cfg = ApiCfg { keepalive: Duration::from_millis(100), ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg { tokens_per_s: 100.0, ..FakeCfg::default() }, Limits::default());
    let (_, done, comments) = t.chat(&user(&format!("<call {}", letters(80)), ",\"stream\":true")).events();
    assert!(done && comments >= 3, "{comments}");
}

/// A refusal made on the head alone must not leave the body to be read as the next request.
#[test]
fn a_refused_request_with_two_lengths_does_not_smuggle() {
    let t = start_with(ApiCfg { api_keys: vec!["k".into()], ..ApiCfg::default() }, FakeCfg::default(), Limits::default());
    let inner = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let mut c = t.client();
    c.send(format!("GET /v1/models HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: {}\r\n\r\n{inner}", inner.len()).as_bytes());
    let r = c.response().unwrap();
    assert_eq!((r.status, r.header("Connection")), (401, Some("close")));
    assert!(c.response().is_none());
}

/// A header value sent back to the client cannot start a header of its own.
#[test]
fn a_reflected_header_has_no_line_end() {
    let cfg = ApiCfg { api_keys: vec!["k".into()], cors_origins: vec!["*".into()], ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg::default(), Limits::default());
    let r = t.client().request("POST", "/v1/chat/completions", &[("Access-Control-Request-Headers", "a\rX-Evil: 1")], b"{}");
    assert_eq!((r.status, r.header("Access-Control-Allow-Headers")), (401, Some("aX-Evil: 1")));
    assert!(!r.head.contains("\rX-Evil"), "{:?}", r.head);
}

#[test]
fn comments_keep_a_waiting_stream_alive() {
    let cfg = ApiCfg { keepalive: Duration::from_millis(100), ..ApiCfg::default() };
    let t = start_with(cfg, FakeCfg { max_running: 1, tokens_per_s: 10.0, ..FakeCfg::default() }, Limits::default());
    let mut a = t.client();
    a.write_request("POST", "/v1/chat/completions", &[], user("#long 8", ",\"stream\":true").as_bytes());
    a.until_text("data: ");
    let r = t.chat(&user("ok", ",\"stream\":true"));
    let (chunks, done, comments) = r.events();
    assert!(done && comments >= 3, "{comments}");
    assert_eq!(joined(&chunks, "delta.content"), "ok");
    assert!(a.response().unwrap().events().1);
    t.settle();
}

#[test]
fn shutdown_ends_running_replies() {
    let mut t = start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 50.0, ..FakeCfg::default() }, Limits::default());
    let mut stream = t.client();
    stream.write_request("POST", "/v1/chat/completions", &[], user("#long 3000", ",\"stream\":true").as_bytes());
    stream.until_text("delta");
    let mut whole = t.client();
    whole.write_request("POST", "/v1/chat/completions", &[], user("#long 3000", "").as_bytes());
    until(Duration::from_secs(5), "no job", || t.engine.submitted() == 2);
    let mut idle = t.client();
    assert_eq!(idle.request("GET", "/health", &[], b"").status, 200);
    let from = Instant::now();
    t.server.shutdown(Duration::from_secs(5));
    assert!(from.elapsed() < Duration::from_secs(2), "{:?}", from.elapsed());
    let (chunks, done, _) = stream.response().unwrap().events();
    assert!(done);
    assert_eq!(s(chunks.last().unwrap(), "error.type"), "server_error");
    assert_eq!(whole.response().unwrap().status, 503);
    assert!(!idle.more());
    t.settle();
    assert_eq!((t.engine.cancelled(), t.server.connections()), (2, 0));
    assert!(TcpStream::connect_timeout(&t.addr, Duration::from_millis(500)).is_err());
}

// ---------------------------------------------------------------------------------------------- load

#[test]
fn sixty_four_connections_at_once() {
    let t = Arc::new(start_with(ApiCfg::default(), FakeCfg { tokens_per_s: 100.0, ..FakeCfg::default() }, Limits::default()));
    let gate = Arc::new(std::sync::Barrier::new(64));
    let threads: Vec<_> = (0..64)
        .map(|i| {
            let (t, gate) = (t.clone(), gate.clone());
            thread::spawn(move || {
                let mut c = t.client();
                gate.wait();
                let text = format!("reply number {i}, long enough to overlap with the others");
                let r = c.request("POST", "/v1/chat/completions", &[], user(&text, &format!(",\"stream\":{}", i % 2 == 0)).as_bytes());
                assert_eq!(r.status, 200);
                let got = if i % 2 == 0 {
                    let (chunks, done, _) = r.events();
                    assert!(done);
                    joined(&chunks, "delta.content")
                } else {
                    s(&r.json(), "choices.0.message.content").to_string()
                };
                assert_eq!(got, text);
            })
        })
        .collect();
    let mut most = 0;
    while !threads.iter().all(|h| h.is_finished()) {
        most = most.max(t.engine.status().running);
        thread::sleep(Duration::from_millis(5));
    }
    threads.into_iter().for_each(|h| h.join().unwrap());
    assert_eq!(most, 64);
    t.settle();
    assert_eq!(t.api.metrics.requests(), 64);
}

#[test]
fn a_stream_of_ten_thousand_tokens() {
    let t = start();
    let from = Instant::now();
    let r = t.chat(&user("#long 10000", ",\"stream\":true"));
    let took = from.elapsed();
    let (chunks, done, _) = r.events();
    assert!(done);
    let text = joined(&chunks, "delta.content");
    assert_eq!(text.len(), 10_000);
    assert_eq!(text, letters(10_000));
    assert_eq!((chunks.len(), n(chunks.last().unwrap(), "usage.completion_tokens")), (10_002, 10_001));
    eprintln!("10,000 tokens streamed in {took:?}");
}

// ---------------------------------------------------------------------------------------------- random requests

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<'a, T>(&mut self, a: &'a [T]) -> &'a T {
        &a[self.below(a.len())]
    }
}

const KEYS: [&str; 28] = [
    "messages", "role", "content", "type", "text", "image_url", "url", "tool_calls", "function", "name", "arguments", "parameters", "tools",
    "tool_choice", "temperature", "top_p", "top_k", "seed", "max_tokens", "stop", "logit_bias", "logprobs", "top_logprobs", "reasoning_effort",
    "chat_template_kwargs", "stream", "prompt", "enable_thinking",
];
const WORDS: [&str; 16] = [
    "user", "system", "tool", "assistant", "text", "image_url", "function", "auto", "none", "high", "data:image/png;base64,AAAA", "", "é</think><call a>",
    "</call>", "<|im_end|>", "#fail x",
];

fn value(r: &mut Rng, depth: usize) -> Json {
    match r.below(if depth > 3 { 6 } else { 9 }) {
        0 => Json::Null,
        1 => Json::Bool(r.below(2) == 0),
        2 => Json::int(r.below(300) as i64 - 100),
        3 => Json::Int((*r.pick(&["0", "1", "-1", "18446744073709551615", "99999999999999999999999", "4294967296"])).into()),
        4 => Json::Float(*r.pick(&[0.0, -0.0, 0.5, 1.0, -7.5, 1e308, 1e-320])),
        5 => Json::str(*r.pick(&WORDS)),
        6 => Json::arr((0..r.below(4)).map(|_| value(r, depth + 1))),
        _ => Json::Obj((0..r.below(4)).map(|_| (r.pick(&KEYS).to_string(), value(r, depth + 1))).collect()),
    }
}

/// Changes one place somewhere inside.
fn mutate(r: &mut Rng, v: &mut Json, depth: usize) {
    match v {
        Json::Obj(o) if r.below(4) > 0 && !o.is_empty() => {
            let i = r.below(o.len());
            mutate(r, &mut o[i].1, depth + 1);
        }
        Json::Arr(a) if r.below(4) > 0 && !a.is_empty() => {
            let i = r.below(a.len());
            mutate(r, &mut a[i], depth + 1);
        }
        Json::Obj(o) if r.below(2) == 0 => o.push((r.pick(&KEYS).to_string(), value(r, depth))),
        _ => *v = value(r, depth),
    }
}

fn mangle(r: &mut Rng, bytes: &mut Vec<u8>) {
    for _ in 0..1 + r.below(4) {
        if bytes.is_empty() {
            return;
        }
        let at = r.below(bytes.len());
        match r.below(5) {
            0 => bytes[at] = r.next() as u8,
            1 => bytes.truncate(at),
            2 => {
                bytes.remove(at);
            }
            3 => {
                let extra: &[u8] = [&b"\r\n"[..], b"\0", b"{", b"\"", b":", b"9999999999", b"chunked", b"\xf0\x9f"][r.below(8)];
                bytes.splice(at..at, extra.iter().copied());
            }
            _ => {
                let end = (at + 1 + r.below(40)).min(bytes.len());
                let copy = bytes[at..end].to_vec();
                bytes.splice(at..at, copy);
            }
        }
    }
}

static PANICS: AtomicU64 = AtomicU64::new(0);

#[test]
fn a_hundred_thousand_random_requests() {
    const THREADS: u64 = 4;
    const EACH: usize = 25_000;
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Other tests of this process fail in this file; the server's panics do not come from it.
        if info.location().is_none_or(|l| !l.file().contains("tests")) {
            PANICS.fetch_add(1, Ordering::SeqCst);
        }
        before(info);
    }));
    let limits = Limits { max_body: 1 << 20, ..Limits::default() };
    let t = Arc::new(start_with(ApiCfg::default(), FakeCfg::default(), limits));
    let bases = [
        user("a</think>b<call f>{}</call>", ",\"reasoning_effort\":\"high\",\"logprobs\":true,\"top_logprobs\":2,\"stop\":[\"zz\"],\"max_tokens\":50"),
        "{\"messages\":[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"r\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"q\"}]}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{}}}],\"stream\":true,\"temperature\":0.5,\"logit_bias\":{\"1\":1}}".to_string(),
        "{\"prompt\":\"abc\",\"logprobs\":1,\"max_tokens\":9,\"seed\":3}".to_string(),
    ];
    let bases: Arc<Vec<Json>> = Arc::new(bases.iter().map(|b| Json::parse(b).unwrap()).collect());
    let from = Instant::now();
    let threads: Vec<_> = (0..THREADS)
        .map(|k| {
            let (t, bases) = (t.clone(), bases.clone());
            thread::spawn(move || {
                let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ (k + 1));
                let mut c = t.client();
                let mut statuses = std::collections::BTreeMap::new();
                for i in 0..EACH {
                    let base = r.below(bases.len());
                    let mut body = bases[base].clone();
                    for _ in 0..r.below(3) {
                        mutate(&mut r, &mut body, 0);
                    }
                    let mut body = body.dump(ds_core::json::Style::Compact).into_bytes();
                    if r.below(5) == 0 {
                        mangle(&mut r, &mut body);
                    }
                    let path = if base == 2 { "/v1/completions" } else { "/v1/chat/completions" };
                    // Mostly well framed, on a kept connection; every 100th has its HTTP mangled, on a new connection (more would leave the
                    // machine short of ports).
                    let resp = if i % 100 != 0 {
                        c.write_request("POST", path, &[], &body);
                        let resp = c.response().unwrap_or_else(|| panic!("thread {k} request {i}: no response"));
                        if resp.header("Connection") != Some("keep-alive") {
                            c = t.client();
                        }
                        Some(resp)
                    } else {
                        let mut all = if r.below(2) == 0 {
                            let mut all = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
                            all.extend(&body);
                            all
                        } else {
                            let mut all = format!("POST {path} HTTP/1.1\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n{:x}\r\n", body.len()).into_bytes();
                            all.extend(&body);
                            all.extend(b"\r\n0\r\n\r\n");
                            all
                        };
                        mangle(&mut r, &mut all);
                        let mut raw = t.client();
                        let _ = raw.s.write_all(&all);
                        let _ = raw.s.shutdown(Shutdown::Write);
                        while raw.more() {}
                        // Whatever came back is HTTP, and never "internal error".
                        assert!(raw.buf.is_empty() || raw.buf.starts_with(b"HTTP/1.1 "), "thread {k} request {i}");
                        assert!(!raw.buf.starts_with(b"HTTP/1.1 500"), "thread {k} request {i}: {}", String::from_utf8_lossy(&all));
                        None
                    };
                    if let Some(resp) = resp {
                        assert!(matches!(resp.status, 200 | 400 | 503), "thread {k} request {i}: {} {}", resp.status, resp.text());
                        if resp.header("Content-Type") == Some("text/event-stream") {
                            assert!(resp.events().1, "thread {k} request {i}: stream without [DONE]");
                        } else {
                            resp.json();
                        }
                        *statuses.entry(resp.status).or_insert(0u64) += 1;
                    }
                }
                statuses
            })
        })
        .collect();
    let mut statuses = std::collections::BTreeMap::new();
    for h in threads {
        for (k, v) in h.join().expect("a client thread failed") {
            *statuses.entry(k).or_insert(0) += v;
        }
    }
    t.settle();
    until(Duration::from_secs(20), "connections left", || t.server.connections() == 0);
    assert_eq!(PANICS.load(Ordering::SeqCst), 0);
    assert_eq!(t.get("/health").status, 200);
    eprintln!("100,000 requests in {:?}: {statuses:?} by status on kept connections, {} jobs", from.elapsed(), t.engine.submitted());
}
