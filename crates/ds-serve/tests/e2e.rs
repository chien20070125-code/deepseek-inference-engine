//! The whole path: request JSON in, through the server with the DeepSeek parts, to the fake engine and back.
//! Expected values come from the Strata server's own code (the scripts that made them are not copied).
//! A larger set in the same format is run when `DS_TEMPLATE_GOLDEN` names it.

mod common;

use ds_core::engine::PromptUnit;
use ds_core::Json;
use ds_serve::api::{Api, ApiCfg};
use ds_serve::chat::Effort;
use ds_serve::fake::{FakeCfg, FakeEngine, Script};
use ds_serve::family::Family;
use ds_serve::http::{Limits, Server};
use ds_serve::template_ds::forget_tool_orders;
use ds_tok::Tokenizer;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[allow(dead_code)]
#[path = "../../ds-tok/tests/common/mod.rs"]
mod tokfix;

fn tok() -> Arc<Tokenizer> {
    static TOK: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    TOK.get_or_init(|| Arc::new(tokfix::load_dstk("../../ds-tok/fixtures/ds.dstk").tokenizer())).clone()
}

/// The remembered tool orders are shared by the whole process.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Ts {
    _server: Server,
    addr: SocketAddr,
    engine: Arc<FakeEngine>,
}

fn start(cfg: ApiCfg, script: impl Fn() -> Script + Send + Sync + 'static) -> Ts {
    let engine = Arc::new(FakeEngine::new(FakeCfg { context: 1 << 22, ..FakeCfg::default() }, move |_| script()));
    let (server, _) = Api::of(Family::DeepSeek, cfg, engine.clone(), tok()).serve("127.0.0.1:0", Limits::default()).unwrap();
    Ts { addr: server.local_addr(), _server: server, engine }
}

// ------------------------------------------------------------------------------------------------ request -> ids

fn base64(bytes: &[u8]) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = c.iter().enumerate().fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { SET[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// (positions, a PNG of that length) for every size the request generator uses.
fn pictures() -> &'static [(u32, String)] {
    static ALL: OnceLock<Vec<(u32, String)>> = OnceLock::new();
    ALL.get_or_init(|| {
        [(30, 30), (640, 480), (544, 544), (900, 300), (100, 1200), (1600, 1200), (61, 777), (64, 64)]
            .into_iter()
            .map(|(w, h)| {
                let mut png = std::io::Cursor::new(Vec::new());
                image::RgbImage::new(w, h).write_to(&mut png, image::ImageFormat::Png).unwrap();
                let data = base64(png.get_ref());
                let span = ds_serve::picture::load(&format!("data:image/png;base64,{data}")).unwrap().span;
                (span, data)
            })
            .collect()
    })
}

fn field<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Obj(o) => o.iter_mut().find(|x| x.0 == key).map(|x| &mut x.1),
        _ => None,
    }
}

/// The fixtures hold `data:x,N` for the N-th picture: puts a real picture of the recorded length there.
fn real_pictures(req: &mut Json, spans: &[u32]) {
    let mut k = 0;
    let Some(Json::Arr(messages)) = field(req, "messages") else { return };
    for m in messages {
        if !matches!(m.get("role").and_then(Json::as_str), Some("user" | "tool" | "assistant")) {
            continue;
        }
        let Some(Json::Arr(parts)) = field(m, "content") else { continue };
        for p in parts {
            if !matches!(p.get("type").and_then(Json::as_str), Some("image_url" | "input_image" | "image")) {
                continue;
            }
            let span = spans.get(k).copied();
            k += 1;
            let data = span.and_then(|s| pictures().iter().find(|x| x.0 == s)).map_or(&pictures()[0].1, |x| &x.1);
            let url = format!("data:image/png;base64,{data}");
            if let Some(src) = field(p, "source") {
                if let Some(d) = field(src, "data").filter(|d| d.as_str().is_some_and(|d| d.starts_with("data:x,"))) {
                    *d = Json::str(data.clone());
                }
                continue;
            }
            let Some(v) = field(p, "image_url") else { continue };
            let v = match v {
                Json::Obj(_) => match field(v, "url") {
                    Some(u) => u,
                    None => continue,
                },
                v => v,
            };
            if v.as_str().is_some_and(|u| u.starts_with("data:x,")) {
                *v = Json::str(url);
            }
        }
    }
}

fn id_of(u: &PromptUnit) -> u32 {
    match *u {
        PromptUnit::Tok(t) | PromptUnit::Pic { tok: t, .. } => t,
    }
}

/// FNV-1a over (id, picture number + 1 or 0) of every position, as the maker script computes it.
fn hash(units: &[PromptUnit]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for u in units {
        let (id, pic) = match *u {
            PromptUnit::Tok(t) => (t, 0),
            PromptUnit::Pic { pic, tok, .. } => (tok, pic + 1),
        };
        for b in id.to_le_bytes().into_iter().chain(pic.to_le_bytes()) {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// Posts a file of cases in order; returns (equal ids, refused alike, with pictures).
fn requests(path: &str) -> (usize, usize, usize) {
    forget_tool_orders();
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut servers: Vec<(String, Ts)> = Vec::new();
    let (mut ok, mut refused, mut with_pictures, mut bad) = (0, 0, 0, Vec::new());
    for (n, line) in text.lines().enumerate() {
        let case = Json::parse(line).unwrap();
        let word = |k: &str| case.get(k).and_then(Json::as_str);
        let default = word("default").unwrap().to_string();
        let at = servers.iter().position(|s| s.0 == default).unwrap_or_else(|| {
            let default_effort = match default.as_str() {
                "high" => None, // the Strata server with no configured level
                "none" => Some(Effort::Off),
                "low" => Some(Effort::Low),
                "medium" => Some(Effort::Medium),
                "max" => Some(Effort::Max),
                other => panic!("default {other}"),
            };
            let ts = start(ApiCfg { default_effort, ..ApiCfg::default() }, || Script { ids: vec![1], ..Script::default() });
            servers.push((default.clone(), ts));
            servers.len() - 1
        });
        let ts = &servers[at].1;
        let spans: Vec<u32> = case.get("spans").and_then(Json::as_arr).unwrap_or(&[]).iter().map(|x| x.as_i64().unwrap() as u32).collect();
        let mut req = case.get("req").unwrap().clone();
        real_pictures(&mut req, &spans);
        let before = ts.engine.submitted();
        let (status, body) = common::post(ts.addr, "/v1/chat/completions", &req.dump(ds_core::json::Style::Compact));
        let want = case.get("status").and_then(Json::as_i64).unwrap();
        if i64::from(status) != want {
            bad.push(format!("line {}: status {status}, the Strata server {want} ({}): {body:.300}", n + 1, word("why").unwrap_or("")));
        } else if status == 200 {
            assert_eq!(ts.engine.submitted(), before + 1, "line {}", n + 1);
            let job = ts.engine.last_job().unwrap();
            let want_n = case.get("n").unwrap().as_i64().unwrap() as usize;
            if hash(&job.prompt) != word("hash").unwrap() || job.prompt.len() != want_n {
                let got: Vec<u32> = job.prompt.iter().map(id_of).collect();
                let want: Vec<u32> = case.get("ids").and_then(Json::as_arr).unwrap_or(&[]).iter().map(|x| x.as_i64().unwrap() as u32).collect();
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                let around = |v: &[u32]| tok().decode_lossy(&v[at.saturating_sub(12).min(v.len())..(at + 12).min(v.len())]).unwrap();
                bad.push(format!("line {}: ids differ (got {} want {want_n}; at {at}: got {:?} want {:?})", n + 1, got.len(), around(&got), around(&want)));
            }
            assert_eq!(job.pictures.iter().map(|p| p.span).collect::<Vec<_>>(), spans, "line {}", n + 1);
            with_pictures += usize::from(!spans.is_empty());
            ok += 1;
        } else {
            assert_eq!(ts.engine.submitted(), before, "line {}: a refused request reached the engine", n + 1);
            refused += 1;
        }
    }
    let shown: Vec<&String> = bad.iter().take(12).collect();
    assert!(bad.is_empty(), "{path}: {} differences\n{shown:#?}", bad.len());
    println!("{path}: {ok} requests with equal ids ({with_pictures} with pictures), {refused} refused alike");
    (ok, refused, with_pictures)
}

#[test]
fn prompts_through_the_server_match_the_old_server() {
    let _one = alone();
    let (ok, refused, pictures) = requests(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/template_ds/cases.jsonl"));
    assert!(ok >= 200 && refused >= 10 && pictures >= 20, "{ok} {refused} {pictures}");
    if let Ok(path) = std::env::var("DS_TEMPLATE_GOLDEN") {
        requests(&path);
    }
}

// ---------------------------------------------------------------------------------- scripted tokens -> replies

#[test]
fn replies_match_the_old_server() {
    let _one = alone();
    forget_tool_orders();
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/e2e_ds.jsonl");
    assert!(common::replies(fixture, "ds", Family::DeepSeek, tok()) >= 120);
    if let Ok(path) = std::env::var("DS_E2E_GOLDEN") {
        forget_tool_orders();
        common::replies(&path, "ds", Family::DeepSeek, tok());
    }
}

#[test]
fn messages_match_the_old_server() {
    let _one = alone();
    forget_tool_orders();
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/messages_ds.jsonl");
    assert!(common::messages(fixture, tok()) >= 120);
    if let Ok(path) = std::env::var("DS_MESSAGES_GOLDEN") {
        forget_tool_orders();
        common::messages(&path, tok());
    }
}

// ------------------------------------------------------------------------- what the fixtures do not hold

#[test]
fn what_messages_refuses_and_how() {
    let _one = alone();
    let ts = start(ApiCfg::default(), || Script { ids: vec![1], ..Script::default() });
    let ask = |path: &str, body: &str| {
        let (status, body) = common::post(ts.addr, path, body);
        let j = Json::parse(&body).unwrap_or_else(|e| panic!("{body}: {e}"));
        let of = |k: &str| j.get("error").and_then(|e| e.get(k)).and_then(Json::as_str).unwrap_or("").to_string();
        (status, j.get("type").and_then(Json::as_str).unwrap_or("").to_string(), of("type"), of("message"))
    };
    for (body, word) in [
        (r#"{"messages":5}"#, "messages must be a list"),
        (r#"{"messages":[{"role":"user","content":5}]}"#, "messages[0].content must be"),
        (r#"{"messages":[{"role":"user","content":["x"]}]}"#, "messages[0].content must be"),
        (r#"{"messages":[{"content":"x"}]}"#, "messages[0] has no role"),
        (r#"{"messages":[{"role":"user","content":[{"type":"text","text":5}]}]}"#, "text must be a string"),
        (r#"{"messages":[{"role":"user","content":"x"}],"tools":["a"]}"#, "tools must be a list"),
        (r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"description":"a"}]}"#, "tools[0] has no name"),
        (r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"name":"a","input_schema":"b"}]}"#, "\"input_schema\" must be an object"),
        (r#"{"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"huge"}}"#, "unknown reasoning effort"),
        (r#"{"messages":[{"role":"user","content":"x"}],"stop_sequences":"a"}"#, "stop_sequences must be a list"),
        ("{", "not JSON"),
    ] {
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (status, kind, error, message) = ask(path, body);
            assert_eq!((status, kind.as_str(), error.as_str()), (400, "error", "invalid_request_error"), "{body}");
            assert!(message.contains(word), "{body}: {message}");
        }
    }
    let long = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"max_tokens":{}}}"#, 1 << 23);
    // a large max_tokens takes what room there is, unless the server is told to refuse it
    assert_eq!(ask("/v1/messages", &long).0, 200);
    let ts = start(ApiCfg { fit_max_tokens: false, ..ApiCfg::default() }, || Script { ids: vec![1], ..Script::default() });
    let (status, body) = common::post(ts.addr, "/v1/messages", &long);
    assert!(status == 400 && body.contains("input length and `max_tokens` exceed context limit: 31 + 8388608 > 4194296"), "{body}");
    assert_eq!(ts.engine.submitted(), 0);
}

#[test]
fn a_tool_picture_that_cannot_be_read_becomes_a_note() {
    let _one = alone();
    let ts = start(ApiCfg::default(), || Script { ids: vec![1], ..Script::default() });
    let ask = |role: &str, content: &str| {
        let call = r#"{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}"#;
        let messages = match role {
            "tool" => format!(r#"{{"role":"user","content":"q"}},{{"role":"assistant","tool_calls":[{call}]}},{{"role":"tool","tool_call_id":"c","content":{content}}}"#),
            _ => format!(r#"{{"role":"user","content":{content}}}"#),
        };
        let (status, body) = common::post(ts.addr, "/v1/chat/completions", &format!(r#"{{"messages":[{messages}]}}"#));
        (status, body, ts.engine.last_job().map(|j| j.prompt))
    };
    for url in ["data:image/png;base64,AAAA", "http://127.0.0.1:1/x.png"] {
        let why = ds_serve::picture::load(url).unwrap_err().message;
        let picture = format!(r#"[{{"type":"image_url","image_url":{{"url":"{url}"}}}},{{"type":"text","text":"t"}}]"#);
        let note = Json::str(format!("[image omitted: {why}]")).dump(ds_core::json::Style::Compact);
        let noted = format!(r#"[{{"type":"text","text":{note}}},{{"type":"text","text":"t"}}]"#);
        let (status, body, got) = ask("tool", &picture);
        assert_eq!(status, 200, "{body}");
        assert_eq!(got, ask("tool", &noted).2);
        // in the user's own message it refuses the request
        let before = ts.engine.submitted();
        let (status, body, _) = ask("user", &picture);
        assert_eq!(status, 400, "{body}");
        assert_eq!(ts.engine.submitted(), before);
    }
}

/// The replies above are only a test of Force and stop strings while the fixture holds them.
#[test]
fn the_reply_fixture_wraps_loops_and_stops() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/e2e_ds.jsonl")).unwrap();
    let count = |name: &str, mark: &str| text.lines().filter(|l| l.starts_with(&format!("{{\"name\":\"{name} ")) && l.contains(mark)).count();
    assert!(count("loop", "I have thought about this long enough") >= 3);
    assert!(count("stop", "\"stop\":") >= 10);
    assert!(count("forced", "\"tool_calls\":[") >= 10);
}
