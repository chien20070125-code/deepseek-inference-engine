//! The DeepSeek chat format against the Strata server's own Python code.
//!
//! The tokenizer is ds-tok's DeepSeek vocabulary fixture.
//! A larger set, made with `--full` under runs/, is run when `DS_TEMPLATE_GOLDEN` names it.

use ds_core::engine::PromptUnit;
use ds_core::Json;
use ds_serve::chat::{ChatInput, Effort, Piece, ReplyParser, Template};
use ds_serve::parse_ds::DsParser;
use ds_serve::template_ds::{forced_opening, forget_tool_orders, DeepSeek, WRAP_UP};
use ds_tok::Tokenizer;
use std::sync::{Mutex, MutexGuard, OnceLock};

#[allow(dead_code)]
#[path = "../../ds-tok/tests/common/mod.rs"]
mod tokfix;

fn tok() -> &'static Tokenizer {
    static TOK: OnceLock<Tokenizer> = OnceLock::new();
    TOK.get_or_init(|| tokfix::load_dstk("../../ds-tok/fixtures/ds.dstk").tokenizer())
}

/// The remembered tool orders are shared by the whole process.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn effort(word: Option<&str>) -> Option<Effort> {
    Some(match word? {
        "none" => Effort::Off,
        "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        "xhigh" => Effort::XHigh,
        "max" => Effort::Max,
        other => panic!("effort {other}"),
    })
}

fn list(v: Option<&Json>) -> Vec<Json> {
    v.and_then(Json::as_arr).map(<[Json]>::to_vec).unwrap_or_default()
}

fn input(req: &Json, said: Option<&str>, spans: Vec<u32>) -> ChatInput {
    ChatInput {
        messages: list(req.get("messages")),
        tools: list(req.get("tools")),
        tool_choice: req.given("tool_choice").cloned(),
        effort: effort(said),
        picture_spans: spans,
    }
}

fn numbers(v: Option<&Json>) -> Vec<u32> {
    list(v).iter().map(|x| x.as_i64().unwrap() as u32).collect()
}

fn id_of(u: &PromptUnit) -> u32 {
    match *u {
        PromptUnit::Tok(t) | PromptUnit::Pic { tok: t, .. } => t,
    }
}

/// FNV-1a over (id, picture number + 1 or 0) of every position, as the maker script computes it.
fn hash(units: &[PromptUnit]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    let mut next_row = (u32::MAX, 0);
    for u in units {
        let pic = match *u {
            PromptUnit::Tok(_) => 0,
            PromptUnit::Pic { pic, idx, .. } => {
                if next_row.0 != pic {
                    next_row = (pic, 0);
                }
                assert_eq!(idx, next_row.1, "rows of a picture count from 0");
                next_row.1 += 1;
                pic + 1
            }
        };
        for b in id_of(u).to_le_bytes().into_iter().chain(pic.to_le_bytes()) {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// Runs a file of cases in order; returns (accepted, refused).
fn run(path: &str) -> (usize, usize) {
    forget_tool_orders();
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut ok, mut refused, mut bad) = (0, 0, Vec::new());
    for (n, line) in text.lines().enumerate() {
        let case = Json::parse(line).unwrap_or_else(|e| panic!("line {}: {e}", n + 1));
        let word = |k: &str| case.get(k).and_then(Json::as_str);
        let req = case.get("req").unwrap();
        // a request whose "messages" or "tools" is not a list never reaches the template
        if req.given("tools").is_some_and(|t| t.as_arr().is_none()) {
            continue;
        }
        let ds = DeepSeek { default_effort: effort(word("default")).unwrap() };
        let chat = input(req, word("effort"), numbers(case.get("spans")));
        let want_ok = case.get("status").and_then(Json::as_i64) == Some(200);
        match ds.encode(tok(), &chat) {
            Ok(p) if want_ok => {
                ok += 1;
                let same = hash(&p.units) == word("hash").unwrap() && p.units.len() == case.get("n").unwrap().as_i64().unwrap() as usize;
                if !same {
                    let got: Vec<u32> = p.units.iter().map(id_of).collect();
                    let want = numbers(case.get("ids"));
                    let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                    let around = |v: &[u32]| String::from_utf8_lossy(&tok().decode(&v[at.saturating_sub(30).min(v.len())..(at + 30).min(v.len())]).unwrap()).into_owned();
                    bad.push(format!("line {}: ids differ (got {}, want {}; first at {at}: got {:?} want {:?})",
                        n + 1, got.len(), case.get("n").unwrap(), around(&got), around(&want)));
                }
                if Some(p.in_thinking) != case.get("thinking").and_then(Json::as_bool) {
                    bad.push(format!("line {}: in_thinking {}", n + 1, p.in_thinking));
                }
            }
            Ok(_) => bad.push(format!("line {}: accepted, the Strata server refuses: {}", n + 1, word("why").unwrap_or(""))),
            Err(e) if want_ok => bad.push(format!("line {}: refused ({e}), the Strata server accepts", n + 1)),
            Err(e) => {
                refused += 1;
                let param = e.param.as_deref().unwrap_or("");
                let field = word("field").unwrap();
                let same = param == field || (field == "name" && matches!(param, "tools" | "tool_calls"));
                if e.status != 400 || !same {
                    bad.push(format!("line {}: status {} field {param}, want 400 {field}: {}", n + 1, e.status, word("why").unwrap_or("")));
                }
            }
        }
    }
    let shown: Vec<&String> = bad.iter().take(12).collect();
    assert!(bad.is_empty(), "{path}: {} differences\n{shown:#?}", bad.len());
    println!("{path}: {ok} accepted with equal ids, {refused} refused alike");
    (ok, refused)
}

#[test]
fn generated_conversations() {
    let _one = alone();
    let (ok, refused) = run(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/template_ds/cases.jsonl"));
    assert!(ok + refused >= 250 && ok >= 220 && refused >= 15, "{ok} + {refused}");
    if let Ok(path) = std::env::var("DS_TEMPLATE_GOLDEN") {
        run(&path);
    }
}

#[test]
fn shipped_golden_requests() {
    let _one = alone();
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/template_ds/shipped.json")).unwrap();
    let cases = Json::parse(&text).unwrap();
    let cases = cases.as_arr().unwrap();
    assert_eq!(cases.len(), 6);
    for c in cases {
        let req = c.get("req").unwrap();
        let off = req.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).and_then(Json::as_bool) == Some(false);
        let p = DeepSeek { default_effort: Effort::High }.encode(tok(), &input(req, off.then_some("none"), Vec::new())).unwrap();
        assert_eq!(p.units.iter().map(id_of).collect::<Vec<_>>(), numbers(c.get("ids")), "{}", c.get("id").unwrap());
        assert_eq!(Some(p.in_thinking), c.get("thinking").and_then(Json::as_bool));
    }
}

#[test]
fn outside_the_prompt() {
    let _one = alone();
    let ds = DeepSeek { default_effort: Effort::High };
    assert_eq!(ds.stop_ids(tok()), [1]);
    let close = ds.close_thinking(tok());
    assert_eq!(close, tok().encode(WRAP_UP, true));
    assert!(close.contains(&tok().token_id("</think>").unwrap()));

    let req = Json::parse(r#"{"messages":[{"role":"user","content":"q"}],"tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"f"}}]}"#).unwrap();
    let off = input(&req, Some("none"), Vec::new());
    let opening = forced_opening(&off).unwrap();
    assert_eq!(opening, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n");
    let ids: Vec<u32> = ds.encode(tok(), &off).unwrap().units.iter().map(id_of).collect();
    assert!(ids.ends_with(&tok().encode(&opening, true)));
    // the reply's parser has seen the opening exactly when thinking is off (call ids are random: blanked)
    let replies = |p: &mut dyn ReplyParser, first: &str| {
        let mut out = if first.is_empty() { Vec::new() } else { p.push(first) };
        out.extend(p.push("x"));
        out.extend(p.finish());
        out.into_iter()
            .map(|p| match p {
                Piece::CallStart { index, name, .. } => Piece::CallStart { index, id: String::new(), name },
                other => other,
            })
            .collect::<Vec<_>>()
    };
    for thinking in [false, true] {
        let want = replies(&mut DsParser::new(&off, thinking), if thinking { "" } else { &opening });
        assert_eq!(replies(ds.parser(&off, thinking).as_mut(), ""), want, "thinking {thinking}");
    }
    // the same request without pictures' spans but with a picture is not encoded
    let pic = Json::parse(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:x,0"}}]}]}"#).unwrap();
    assert_eq!(ds.encode(tok(), &input(&pic, None, Vec::new())).unwrap_err().status, 400);
}

/// A long history with a literal in every message: the time of `encode`, printed.
#[test]
fn long_prompt() {
    let _one = alone();
    let turn = "Plain text, 中文內容, `a<b`, </think> and <｜User｜> quoted. ".repeat(40);
    let messages: Vec<Json> = (0..400)
        .map(|i| Json::obj([("role", Json::str(if i % 2 == 0 { "user" } else { "assistant" })), ("content", Json::str(turn.clone()))]))
        .collect();
    let chat = ChatInput { messages, tools: Vec::new(), tool_choice: None, effort: None, picture_spans: Vec::new() };
    let ds = DeepSeek { default_effort: Effort::High };
    let start = std::time::Instant::now();
    let p = ds.encode(tok(), &chat).unwrap();
    println!("{} bytes of content, {} tokens, {:?}", turn.len() * 400, p.units.len(), start.elapsed());
    let short = ChatInput { messages: chat.messages[..1].to_vec(), ..chat.clone() };
    let start = std::time::Instant::now();
    for _ in 0..100 {
        ds.encode(tok(), &short).unwrap();
    }
    println!("one turn of {} bytes, 100 times: {:?}", turn.len(), start.elapsed());
}

/// 64 tool sets are remembered and the one used longest ago goes first, as in the Strata server.
#[test]
fn remembered_tool_orders() {
    let _one = alone();
    forget_tool_orders();
    let ds = DeepSeek { default_effort: Effort::High };
    let ids = |set: usize, names: [&str; 2]| {
        let tools = names.map(|n| format!(r#"{{"type":"function","function":{{"name":"{n}{set}"}}}}"#)).join(",");
        let req = Json::parse(&format!(r#"{{"messages":[{{"role":"user","content":"q"}}],"tools":[{tools}]}}"#)).unwrap();
        ds.encode(tok(), &input(&req, None, Vec::new())).unwrap().units
    };
    let first: Vec<_> = (0..64).map(|set| ids(set, ["a", "b"])).collect();
    assert_eq!(ids(0, ["b", "a"]), first[0], "all 64 are kept");
    ids(64, ["a", "b"]);
    assert_eq!(ids(0, ["b", "a"]), first[0], "the one just used stays");
    assert_ne!(ids(1, ["b", "a"]), first[1], "the oldest one is gone: taken as sent");
}
