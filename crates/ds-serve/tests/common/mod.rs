//! A bare HTTP client for the tests that go through the whole server.

use ds_core::Json;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

/// One POST on its own connection: the status and the body.
pub fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).unwrap();
    s.write_all(body.as_bytes()).unwrap();
    let mut all = Vec::new();
    s.read_to_end(&mut all).unwrap();
    let at = all.windows(4).position(|w| w == b"\r\n\r\n").expect("no end of the headers");
    let head = String::from_utf8_lossy(&all[..at]).to_ascii_lowercase();
    let status = head[9..12].parse().unwrap();
    let mut rest = &all[at + 4..];
    if !head.contains("transfer-encoding: chunked") {
        return (status, String::from_utf8(rest.to_vec()).unwrap());
    }
    let mut body = Vec::new();
    loop {
        let line = rest.windows(2).position(|w| w == b"\r\n").expect("no chunk size");
        let n = usize::from_str_radix(std::str::from_utf8(&rest[..line]).unwrap(), 16).unwrap();
        if n == 0 {
            break;
        }
        body.extend_from_slice(&rest[line + 2..line + 2 + n]);
        rest = &rest[line + 4 + n..];
    }
    (status, String::from_utf8(body).unwrap())
}

/// The chunks of a streamed reply that ended with `[DONE]`.
pub fn chunks(body: &str) -> Vec<Json> {
    assert!(body.ends_with("data: [DONE]\n\n"), "the stream did not end: {body}");
    body.split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| Json::parse(d).unwrap())
        .collect()
}

// ------------------------------------------------------------------------------- scripted tokens -> the reply

use ds_core::engine::PromptUnit;
use ds_serve::api::{Api, ApiCfg};
use ds_serve::fake::{FakeCfg, FakeEngine, Script};
use ds_serve::family::Family;
use ds_serve::http::Limits;
use ds_tok::Tokenizer;
use std::sync::{Arc, Mutex};

pub fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

fn at<'a>(v: &'a Json, path: &str) -> &'a Json {
    path.split('.').fold(v, |v, k| match k.parse::<usize>() {
        Ok(i) => v.as_arr().and_then(|a| a.get(i)).unwrap_or(&Json::Null),
        Err(_) => v.get(k).unwrap_or(&Json::Null),
    })
}

fn text<'a>(v: &'a Json, path: &str) -> &'a str {
    at(v, path).as_str().unwrap_or("")
}

/// Object keys in order, so that two replies compare by content.
fn sorted(v: &Json) -> Json {
    match v {
        Json::Arr(a) => Json::Arr(a.iter().map(sorted).collect()),
        Json::Obj(o) => {
            let mut o: Vec<(String, Json)> = o.iter().map(|(k, v)| (k.clone(), sorted(v))).collect();
            o.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Obj(o)
        }
        v => v.clone(),
    }
}

/// `[[repeats, [ids]], ...]`
fn ids(v: &Json) -> Vec<u32> {
    let mut out = Vec::new();
    for seg in v.as_arr().unwrap() {
        let part: Vec<u32> = at(seg, "1").as_arr().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        for _ in 0..at(seg, "0").as_i64().unwrap() {
            out.extend(&part);
        }
    }
    out
}

/// What the reply says, as the maker script writes a stream: the pieces joined.
fn said(content: String, reasoning: String, calls: Vec<Json>, finish: &Json, usage: &Json) -> Json {
    Json::obj([
        ("content", Json::str(content)),
        ("reasoning", Json::str(reasoning)),
        ("calls", Json::Arr(calls)),
        ("finish", finish.clone()),
        ("usage", usage.clone()),
    ])
}

fn streamed(chunks: &[Json]) -> Json {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<(i64, String, String)> = Vec::new();
    for c in chunks {
        content += text(c, "choices.0.delta.content");
        reasoning += text(c, "choices.0.delta.reasoning_content");
        for tc in at(c, "choices.0.delta.tool_calls").as_arr().unwrap_or(&[]) {
            let index = at(tc, "index").as_i64().unwrap();
            if !calls.iter().any(|x| x.0 == index) {
                calls.push((index, String::new(), String::new()));
            }
            let call = calls.iter_mut().find(|x| x.0 == index).unwrap();
            call.1 += text(tc, "function.name");
            call.2 += text(tc, "function.arguments");
        }
    }
    calls.sort_by_key(|c| c.0);
    let calls = calls.into_iter().map(|c| Json::arr([Json::str(c.1), Json::str(c.2)])).collect();
    let last = chunks.last().unwrap();
    said(content, reasoning, calls, at(last, "choices.0.finish_reason"), at(last, "usage"))
}

/// A plain reply with its call ids replaced, as `{"message", "finish", "usage"}`.
fn plain(reply: &Json) -> Json {
    let mut message = at(reply, "choices.0.message").clone();
    if let Some(mut calls) = message.get("tool_calls").and_then(Json::as_arr).map(<[Json]>::to_vec) {
        for (k, c) in calls.iter_mut().enumerate() {
            assert!(!text(c, "id").is_empty(), "a call without an id");
            c.set("id", Json::str(format!("#{k}")));
        }
        message.set("tool_calls", Json::Arr(calls));
    }
    Json::obj([("message", message), ("finish", at(reply, "choices.0.finish_reason").clone()), ("usage", at(reply, "usage").clone())])
}

/// The events of a streamed reply of `/v1/messages`, checked for their order, as the maker script writes them: the message it starts with,
/// every block with its pieces joined, the end.
fn message_stream(body: &str) -> Json {
    let events: Vec<(&str, Json)> = body
        .split("\n\n")
        .filter(|e| !e.is_empty() && !e.starts_with(':'))
        .map(|e| {
            let (name, data) = e.split_once('\n').unwrap();
            let data = Json::parse(data.strip_prefix("data: ").unwrap()).unwrap();
            let name = name.strip_prefix("event: ").unwrap();
            assert_eq!(text(&data, "type"), name);
            (name, data)
        })
        .collect();
    let (mut start, mut blocks, mut last, mut open) = (Json::Null, Vec::new(), Json::Null, false);
    for (i, (name, e)) in events.iter().enumerate() {
        let index = at(e, "index").as_i64();
        match *name {
            "message_start" => {
                assert_eq!(i, 0);
                start = at(e, "message").clone();
                assert!(text(&start, "id").starts_with("msg_"));
                start.set("id", Json::str(""));
                start.set("model", Json::str(""));
            }
            "content_block_start" => {
                assert!(!std::mem::replace(&mut open, true) && index == Some(blocks.len() as i64), "{body}");
                let mut b = at(e, "content_block").clone();
                if b.get("id").is_some() {
                    b.set("id", Json::str(format!("#{}", blocks.len())));
                }
                blocks.push((b, String::new()));
            }
            "content_block_delta" => {
                assert!(open && index == Some(blocks.len() as i64 - 1), "{body}");
                let d = at(e, "delta");
                let piece = ["text", "thinking", "partial_json"].iter().find_map(|k| d.get(k)?.as_str()).unwrap();
                blocks.last_mut().unwrap().1 += piece;
            }
            "content_block_stop" => assert!(std::mem::take(&mut open) && index == Some(blocks.len() as i64 - 1), "{body}"),
            "message_delta" => last = e.clone(),
            "message_stop" => assert!(i + 1 == events.len() && !open),
            other => panic!("an event {other}"),
        }
    }
    let blocks = blocks.into_iter().map(|(b, t)| Json::arr([b, Json::str(t)])).collect();
    Json::arr([start, Json::Arr(blocks), last])
}

/// Posts the cases of a file like `data/messages_ds.jsonl` to `/v1/messages`, plain and streamed, and asks for their token count.
pub fn messages(path: &str, tok: Arc<Tokenizer>) -> usize {
    let file = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let script: Arc<Mutex<(Vec<u32>, Vec<u32>)>> = Arc::default();
    let next = script.clone();
    let engine = Arc::new(FakeEngine::new(FakeCfg { context: 200_000, lockstep: true, ..FakeCfg::default() }, move |_| {
        let (ids, after_force) = next.lock().unwrap().clone();
        Script { ids, after_force, ..Script::default() }
    }));
    let (server, _) = Api::of(Family::DeepSeek, ApiCfg::default(), engine.clone(), tok).serve("127.0.0.1:0", Limits::default()).unwrap();
    let style = ds_core::json::Style::Compact;
    let (mut n, mut bad) = (0, Vec::new());
    for line in file.lines() {
        let case = Json::parse(line).unwrap();
        n += 1;
        let label = text(&case, "name").to_string();
        *script.lock().unwrap() = (ids(at(&case, "first")), ids(at(&case, "after")));
        let mut req = at(&case, "req").clone();
        let (status, body) = post(server.local_addr(), "/v1/messages/count_tokens", &req.dump(style));
        let count = Json::parse(&body).unwrap().get("input_tokens").and_then(Json::as_i64);
        if status != 200 || count != at(&case, "prompt.0").as_i64() {
            bad.push(format!("{label}: count {status} {body:.200}"));
        }
        for stream in [false, true] {
            req.set("stream", Json::Bool(stream));
            let (status, body) = post(server.local_addr(), "/v1/messages", &req.dump(style));
            if status != 200 {
                bad.push(format!("{label}: status {status}: {body:.300}"));
                break;
            }
            let job = engine.last_job().unwrap();
            let prompt: Vec<u8> = job.prompt.iter().flat_map(|u| match *u {
                PromptUnit::Tok(t) | PromptUnit::Pic { tok: t, .. } => t.to_le_bytes(),
            }).collect();
            if at(&case, "prompt.0").as_i64() != Some(job.prompt.len() as i64) || text(&case, "prompt.1") != format!("{:016x}", fnv(&prompt)) {
                bad.push(format!("{label}: prompt ids differ (got {}, want {:?})", job.prompt.len(), at(&case, "prompt.0")));
            }
            let got = if stream {
                message_stream(&body)
            } else {
                let mut m = Json::parse(&body).unwrap();
                m.set("id", Json::str(""));
                m.set("model", Json::str(""));
                let mut blocks = at(&m, "content").as_arr().unwrap().to_vec();
                blocks.iter_mut().enumerate().filter(|(_, b)| b.get("id").is_some()).for_each(|(k, b)| b.set("id", Json::str(format!("#{k}"))));
                m.set("content", Json::Arr(blocks));
                m
            };
            let want = at(&case, if stream { "stream" } else { "plain" });
            if sorted(&got) != sorted(want) {
                let (got, want) = (sorted(&got).dump(style), sorted(want).dump(style));
                let same = got.chars().zip(want.chars()).take_while(|(a, b)| a == b).count();
                let around = |s: &str| format!("[{}] {}", s.chars().count(), s.chars().skip(same.saturating_sub(80)).take(200).collect::<String>());
                bad.push(format!("{label} stream={stream}:\n  got  {}\n  want {}", around(&got), around(&want)));
            }
        }
    }
    assert!(bad.is_empty(), "{path}: {} differences in {n} cases\n{}", bad.len(), bad[..bad.len().min(10)].join("\n"));
    println!("{path}: {n} messages equal, plain, streamed and counted");
    n
}

/// Posts the cases of a file like `data/e2e_ds.jsonl` that are of `name`, plain and streamed, to a server of `family`
/// whose engine writes the case's tokens, and compares prompt and replies with the Strata server's. Returns how
/// many there were.
pub fn replies(path: &str, name: &str, family: Family, tok: Arc<Tokenizer>) -> usize {
    let file = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let script: Arc<Mutex<(Vec<u32>, Vec<u32>)>> = Arc::default();
    let next = script.clone();
    let engine = Arc::new(FakeEngine::new(FakeCfg { context: 200_000, lockstep: true, ..FakeCfg::default() }, move |_| {
        let (ids, after_force) = next.lock().unwrap().clone();
        Script { ids, after_force, ..Script::default() }
    }));
    let (server, _) = Api::of(family, ApiCfg::default(), engine.clone(), tok).serve("127.0.0.1:0", Limits::default()).unwrap();
    let (mut n, mut bad) = (0, Vec::new());
    for line in file.lines() {
        let case = Json::parse(line).unwrap();
        if text(&case, "family") != name {
            continue;
        }
        n += 1;
        let label = text(&case, "name").to_string();
        *script.lock().unwrap() = (ids(at(&case, "first")), ids(at(&case, "after")));
        let want_plain = at(&case, "plain");
        let want_stream = match case.get("stream") {
            Some(s) => s.clone(),
            None => {
                let m = at(want_plain, "message");
                let calls = at(m, "tool_calls").as_arr().unwrap_or(&[]).iter();
                let calls = calls.map(|c| Json::arr([at(c, "function.name").clone(), at(c, "function.arguments").clone()])).collect();
                said(text(m, "content").into(), text(m, "reasoning_content").into(), calls, at(want_plain, "finish"), at(want_plain, "usage"))
            }
        };
        for stream in [false, true] {
            let mut req = at(&case, "req").clone();
            req.set("stream", Json::Bool(stream));
            let (status, body) = post(server.local_addr(), "/v1/chat/completions", &req.dump(ds_core::json::Style::Compact));
            if status != 200 {
                bad.push(format!("{label}: status {status}: {body:.300}"));
                break;
            }
            let job = engine.last_job().unwrap();
            let prompt: Vec<u8> = job.prompt.iter().flat_map(|u| match *u {
                PromptUnit::Tok(t) | PromptUnit::Pic { tok: t, .. } => t.to_le_bytes(),
            }).collect();
            if at(&case, "prompt.0").as_i64() != Some(job.prompt.len() as i64) || text(&case, "prompt.1") != format!("{:016x}", fnv(&prompt)) {
                bad.push(format!("{label}: prompt ids differ (got {}, want {:?})", job.prompt.len(), at(&case, "prompt.0")));
            }
            let (got, want) = if stream {
                (streamed(&chunks(&body)), want_stream.clone())
            } else {
                (plain(&Json::parse(&body).unwrap()), want_plain.clone())
            };
            if sorted(&got) != sorted(&want) {
                let (got, want) = (sorted(&got).dump(ds_core::json::Style::Compact), sorted(&want).dump(ds_core::json::Style::Compact));
                let same = got.chars().zip(want.chars()).take_while(|(a, b)| a == b).count();
                let around = |s: &str| format!("[{}] {}", s.chars().count(), s.chars().skip(same.saturating_sub(80)).take(200).collect::<String>());
                bad.push(format!("{label} stream={stream}:\n  got  {}\n  want {}", around(&got), around(&want)));
            }
        }
    }
    assert!(bad.is_empty(), "{path}: {} differences in {n} cases\n{}", bad.len(), bad[..bad.len().min(10)].join("\n"));
    println!("{path} ({name}): {n} replies equal, plain and streamed");
    n
}
