//! Sends one chat request to a running server and prints the stream, for trying things by hand.
//!
//! ds-chat [--addr 127.0.0.1:28080] [--key KEY] [--model NAME] [--system TEXT] [--effort none|low|..|max|1..100]
//!         [--max-tokens N] [--raw] [PROMPT ...]
//!
//! Without a PROMPT it is read from standard input. `--raw` prints the event lines as they come.

use ds_core::json::Style;
use ds_core::Json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

struct Args {
    addr: String,
    key: Option<String>,
    raw: bool,
    body: Json,
}

fn args() -> Args {
    let (mut addr, mut key, mut raw) = ("127.0.0.1:28080".to_string(), None, false);
    let (mut system, mut words) = (None, Vec::new());
    let mut body = Json::obj([("stream", Json::Bool(true))]);
    let mut given = std::env::args().skip(1);
    while let Some(a) = given.next() {
        let mut value = || given.next().unwrap_or_else(|| usage());
        match a.as_str() {
            "--addr" => addr = value(),
            "--key" => key = Some(value()),
            "--model" => body.set("model", Json::str(value())),
            "--system" => system = Some(value()),
            "--effort" => {
                let level = value();
                let level = level.parse::<i64>().map_or_else(|_| Json::str(level), Json::int);
                body.set("reasoning_effort", level);
            }
            "--max-tokens" => body.set("max_tokens", Json::int(value().parse::<i64>().unwrap_or_else(|_| usage()))),
            "--raw" => raw = true,
            "--" => words.extend(given.by_ref()),
            a if a.starts_with("--") => usage(),
            _ => words.push(a),
        }
    }
    let prompt = if words.is_empty() {
        let mut all = Vec::new();
        std::io::stdin().read_to_end(&mut all).unwrap_or_else(|e| fail(&format!("cannot read the prompt: {e}")));
        String::from_utf8_lossy(&all).trim_start_matches('\u{feff}').trim_end().to_string()
    } else {
        words.join(" ")
    };
    if prompt.is_empty() {
        usage();
    }
    let message = |role: &str, text: String| Json::obj([("role", Json::str(role)), ("content", Json::str(text))]);
    let messages: Vec<Json> = system.map(|s| message("system", s)).into_iter().chain([message("user", prompt)]).collect();
    body.set("messages", Json::Arr(messages));
    Args { addr, key, raw, body }
}

fn usage() -> ! {
    fail("usage: ds-chat [--addr HOST:PORT] [--key KEY] [--model NAME] [--system TEXT] [--effort LEVEL] [--max-tokens N] [--raw] [PROMPT ...]")
}

fn fail(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(2)
}

/// Writes at once; a closed pipe ends the program.
fn show(text: &str) {
    let mut out = std::io::stdout().lock();
    if out.write_all(text.as_bytes()).and_then(|()| out.flush()).is_err() {
        std::process::exit(0);
    }
}

fn main() {
    let a = args();
    let body = a.body.dump(Style::Compact);
    let mut stream = TcpStream::connect(&a.addr).unwrap_or_else(|e| fail(&format!("cannot connect to {}: {e}", a.addr)));
    // HTTP/1.0: the reply is not chunked and ends when the server closes.
    let auth = a.key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.0\r\nHost: {}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        a.addr,
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(body.as_bytes())).unwrap_or_else(|e| fail(&format!("cannot send: {e}")));

    let mut lines = BufReader::new(stream);
    // Whole lines only, so a character is never cut in two.
    let mut next = move || {
        let mut line = Vec::new();
        match lines.read_until(b'\n', &mut line) {
            Ok(0) => None,
            Ok(_) => Some(String::from_utf8_lossy(&line).trim_end().to_string()),
            Err(e) => fail(&format!("\nthe connection broke: {e}")),
        }
    };
    let status = next().unwrap_or_else(|| fail("the server closed without a reply"));
    while next().is_some_and(|l| !l.is_empty()) {}
    if status.split_whitespace().nth(1) != Some("200") {
        let rest: Vec<String> = std::iter::from_fn(next).collect();
        fail(&format!("{status}\n{}", rest.join("\n")));
    }
    let mut part = "";
    let mut done = false;
    while let Some(line) = next() {
        if a.raw {
            show(&format!("{line}\n"));
            done |= line == "data: [DONE]";
            continue;
        }
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            done = true;
            break;
        }
        let Ok(chunk) = Json::parse(data) else { fail(&format!("\nnot JSON: {data}")) };
        if let Some(e) = chunk.get("error") {
            fail(&format!("\nerror: {}", e.dump(Style::Compact)));
        }
        let Some(choice) = chunk.get("choices").and_then(Json::as_arr).and_then(|c| c.first()) else { continue };
        let delta = choice.get("delta").cloned().unwrap_or(Json::Null);
        let mut say = |name: &'static str, text: &str| {
            if !text.is_empty() {
                if part != name {
                    show(&format!("{}[{name}]\n", if part.is_empty() { "" } else { "\n" }));
                    part = name;
                }
                show(text);
            }
        };
        say("thinking", delta.get("reasoning_content").and_then(Json::as_str).unwrap_or(""));
        say("answer", delta.get("content").and_then(Json::as_str).unwrap_or(""));
        for call in delta.get("tool_calls").and_then(Json::as_arr).unwrap_or(&[]) {
            let of = |k: &str| call.get("function").and_then(|f| f.get(k)).and_then(Json::as_str).unwrap_or("");
            if !of("name").is_empty() {
                say("tool calls", &format!("\n{} ", of("name")));
            }
            say("tool calls", of("arguments"));
        }
        if let Some(finish) = choice.get("finish_reason").and_then(Json::as_str) {
            let usage = chunk.get("usage").map(|u| u.dump(Style::Compact)).unwrap_or_default();
            show(&format!("\n[{finish}] {usage}\n"));
        }
    }
    if !done {
        fail("\nthe stream ended before [DONE]");
    }
}
