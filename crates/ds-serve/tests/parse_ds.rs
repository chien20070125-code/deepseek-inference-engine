//! `DsParser` against the Strata server's parser: `fixtures/parse_ds.golden` (made from Strata's parser,
//! which also explains the lines). `PARSE_DS_GOLDEN=<file>` checks another file made by it.

use ds_core::Json;
use ds_serve::chat::{ChatInput, Piece, ReplyParser};
use ds_serve::parse_ds::{merge, CallParser, DsParser};

fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn chat(tools: &[Json], called: &[Json], deferred: bool) -> ChatInput {
    let mut tools = tools.to_vec();
    if deferred {
        tools[0].set("defer_loading", Json::Bool(true));
    }
    let calls = called.iter().map(|n| Json::obj([("function", Json::obj([("name", n.clone())]))]));
    let history = Json::obj([("role", Json::str("assistant")), ("tool_calls", Json::arr(calls))]);
    ChatInput { messages: vec![history], tools, tool_choice: None, effort: None, picture_spans: Vec::new() }
}

/// The reply joined: (kind, call, text), and the sizes that had come out after each input piece.
#[derive(Default)]
struct Got {
    segments: Vec<(char, u32, String)>,
    sizes: [usize; 5],
    trace: Vec<(usize, [usize; 5])>,
}

impl Got {
    fn add(&mut self, pieces: Vec<Piece>) {
        for p in pieces {
            let (kind, slot, index, text) = match p {
                Piece::Thinking(t) => ('T', 0, 0, t),
                Piece::Text(t) => ('C', 1, 0, t),
                Piece::CallArgs { index, json } => ('A', 2, index, json),
                Piece::CallStart { index, id, name } => {
                    assert!(id.len() == 29 && id.starts_with("call_"), "{id}");
                    ('S', 3, index, name)
                }
                Piece::CallEnd { index } => ('E', 4, index, String::new()),
            };
            let joins = slot < 3;
            self.sizes[slot] += if joins { text.len() } else { 1 };
            match self.segments.last_mut() {
                Some(s) if joins && s.0 == kind && s.1 == index => s.2.push_str(&text),
                _ => self.segments.push((kind, index, text)),
            }
        }
    }

    fn mark(&mut self, i: usize) {
        if self.trace.last().is_none_or(|t| t.1 != self.sizes) {
            self.trace.push((i, self.sizes));
        }
    }

    fn hash(&self) -> u64 {
        let mut out = Vec::new();
        for (kind, index, text) in &self.segments {
            out.extend_from_slice(format!("{kind}{index}\0{text}\u{1}").as_bytes());
        }
        fnv(&out)
    }

    fn trace_hash(&self) -> u32 {
        let rows = self.trace.iter().map(|(i, r)| format!("{i}:{},{},{},{},{};", r[0], r[1], r[2], r[3], r[4]));
        fnv(rows.collect::<String>().as_bytes()) as u32
    }
}

fn run(chat: &ChatInput, thinking: bool, cut: bool, chunks: &[&str]) -> Got {
    let mut p = DsParser::new(chat, thinking);
    let mut got = Got::default();
    for (i, c) in chunks.iter().enumerate() {
        got.add(p.push(c));
        got.mark(i);
    }
    got.add(if cut { p.finish_cut() } else { p.finish() });
    got.mark(chunks.len());
    let ended = got.segments.iter().any(|s| s.0 == 'E');
    assert_eq!(p.has_calls(), ended);
    got
}

fn random_chunks<'a>(text: &'a str, rng: &mut Rng, most: usize) -> Vec<&'a str> {
    let mut cuts: Vec<usize> = text.char_indices().map(|c| c.0).collect();
    cuts.push(text.len());
    let (mut out, mut i) = (Vec::new(), 0);
    while i + 1 < cuts.len() {
        let j = (i + 1 + rng.below(most)).min(cuts.len() - 1);
        out.push(&text[cuts[i]..cuts[j]]);
        i = j;
    }
    out
}

#[test]
fn equals_the_old_parser_however_the_text_is_cut() {
    let golden = match std::env::var("PARSE_DS_GOLDEN") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("fixtures/parse_ds.golden").to_string(),
    };
    let (mut atoms, mut sets, mut cases, mut calls) = (Vec::new(), Vec::new(), 0, 0);
    let mut wrong = Vec::new();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let number = |p: &[u8]| usize::from(p[0] - b'!') * 94 + usize::from(p[1] - b'!');
    for line in golden.lines() {
        let Some((kind, rest)) = line.split_once(' ') else { continue };
        match kind {
            "A" => atoms.push(Json::parse(rest).unwrap().as_str().unwrap().to_string()),
            "P" => {
                let (a, b) = rest.as_bytes().split_at(2);
                atoms.push(format!("{}{}", atoms[number(a)], atoms[number(b)]));
            }
            "S" => sets.push(Json::parse(rest).unwrap()),
            "C" => {
                let f: Vec<&str> = rest.split(' ').collect();
                let set: &Json = &sets[f[0].parse::<usize>().unwrap()];
                let flags = f[1];
                let text: String = f[2]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|p| atoms[number(p)].as_str())
                    .collect();
                let hash = u64::from_str_radix(f[3], 16).unwrap();
                let trace = u32::from_str_radix(f[4], 16).unwrap();
                let list = |key: &str| set.get(key).and_then(Json::as_arr).unwrap().to_vec();
                let chat = chat(&list("tools"), &list("called"), flags.contains('d'));
                let (thinking, cut) = (flags.contains('t'), flags.contains('c'));
                cases += 1;

                let chars: Vec<&str> = text.char_indices().map(|(i, c)| &text[i..i + c.len_utf8()]).collect();
                let single = run(&chat, thinking, cut, &chars);
                calls += usize::from(single.segments.iter().any(|s| s.0 == 'S'));
                let mut bad = Vec::new();
                if single.hash() != hash {
                    bad.push("output");
                }
                if single.trace_hash() != trace {
                    bad.push("held back differently");
                }
                let whole: &[&str] = &[&text];
                if run(&chat, thinking, cut, if text.is_empty() { &[] } else { whole }).hash() != single.hash() {
                    bad.push("whole text differs");
                }
                for most in [3, 9, 60] {
                    if run(&chat, thinking, cut, &random_chunks(&text, &mut rng, most)).hash() != single.hash() {
                        bad.push("random chunks differ");
                    }
                }
                if !bad.is_empty() {
                    wrong.push(format!("case {cases} {bad:?} set {} flags {flags}\n {text:?}\n {:?}", f[0], single.segments));
                }
            }
            _ => {}
        }
    }
    for w in wrong.iter().take(8) {
        println!("{w}");
    }
    println!("{cases} cases, {calls} with a tool call, {} wrong", wrong.len());
    assert!(wrong.is_empty());
    assert!(std::env::var("PARSE_DS_GOLDEN").is_ok() || cases >= 3000, "{cases}");
}

const BITS: &[&str] = &[
    "<", ">", "/", "=", "\"", "'", "`", "\n", " ", "\t", "\u{1c}", "a", "1", ",", ":", "[", "]", "{", "}", "\\", "u",
    "｜", "DSML", "｜DSML｜", "中", "😀", "\u{85}", "```", "json", "NaN", "-Infinity", "<tool_call>", "</tool_call>",
    "<function=", "</function>", "<parameter=", "</parameter>", "</think>", "write", "set", "path", "a>", "<｜DSML｜ ",
    "</｜DSML｜ ", "calls>", "invoke name=\"", "parameter name=\"", "\" string=\"false\">", "true\">", "function:",
    "<tool_call>\n<function=write>\n<parameter=path>\n", "</parameter>\n</function>\n</tool_call>",
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"set\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">",
];

#[test]
fn random_strings_never_panic() {
    let prop = |t: &str| Json::obj([("type", Json::str(t))]);
    let props = Json::obj([("path", prop("string")), ("a", prop("array")), ("o", prop("object"))]);
    let params = Json::obj([("properties", props)]);
    let tools: Vec<Json> = ["write", "set", "ns.a"]
        .iter()
        .map(|n| {
            let f = Json::obj([("name", Json::str(*n)), ("parameters", params.clone())]);
            Json::obj([("type", Json::str("function")), ("function", f)])
        })
        .collect();
    let with = chat(&tools, &[], false);
    let without = chat(&[], &[], false);
    let mut rng = Rng(12345);
    let mut calls = 0;
    for n in 0..200_000 {
        let text: String = (0..rng.below(40)).map(|_| BITS[rng.below(BITS.len())]).collect();
        let chunks = random_chunks(&text, &mut rng, [1, 7, 200][n % 3]);
        let got = run(if n % 8 == 0 { &without } else { &with }, n % 2 == 0, n % 5 == 0, &chunks);
        calls += usize::from(got.segments.iter().any(|s| s.0 == 'S'));
    }
    println!("200000 random strings, {calls} opened a call");
}

/// A long file in one call, a long call in the thinking and a long one-line answer full of `<`, fed in
/// token-sized pieces: time must stay linear.
#[test]
fn long_replies_stay_fast() {
    let tools = [Json::obj([
        ("name", Json::str("write")),
        ("parameters", Json::parse(r#"{"properties":{"path":{"type":"string"},"a":{"type":"array"}}}"#).unwrap()),
    ])];
    let chat = chat(&tools, &[], false);
    let body = "let x = 1; // <b>\n".repeat(20_000);
    let list = format!("[{}0]", "1, ".repeat(100_000));
    for (name, kind, value, thinking) in [("path", "true", &body, false), ("a", "false", &list, false), ("path", "true", &body, true)] {
        let text = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"{name}\" string=\"{kind}\">{value}\
             </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let chars: Vec<usize> = text.char_indices().map(|c| c.0).chain([text.len()]).collect();
        let chunks: Vec<&str> = chars.iter().step_by(4).zip(chars.iter().skip(4).step_by(4).chain([&text.len()])).map(|(&a, &b)| &text[a..b]).collect();
        let t = std::time::Instant::now();
        let got = run(&chat, thinking, false, &chunks);
        println!("{} chars, thinking {thinking}: {:?}", text.len(), t.elapsed());
        assert!(t.elapsed().as_secs() < 30);
        assert!(got.segments.iter().any(|s| s.0 == if thinking && value.len() > 33_000 { 'T' } else { 'E' }));
    }
    let text = "<b>x</b>".repeat(50_000);
    let t = std::time::Instant::now();
    let got = run(&chat, false, false, &[&text]);
    println!("{} chars of one-line markup: {:?}", text.len(), t.elapsed());
    assert!(t.elapsed().as_secs() < 30);
    assert_eq!(got.segments, [('C', 0, text)]);
}

/// Shapes that make a parser read its held text again for every character. Each is 200,000 characters or so, fed
/// in token-sized pieces; read again every time it takes many seconds.
#[test]
fn held_text_is_not_read_again_for_every_character() {
    let tools = [Json::obj([
        ("name", Json::str("write")),
        ("parameters", Json::parse(r#"{"properties":{"content":{"type":"string"},"a":{"type":"array"}}}"#).unwrap()),
    ])];
    let chat = chat(&tools, &[], false);
    let open = "<tool_call>\n<function=write>\n<parameter=content>\n";
    let many = |unit: &str| unit.repeat(200_000 / unit.len());
    let shapes = [
        ("newlines", many("\n")),
        ("spaces after <tool_call>", format!("<tool_call>{}", many(" "))),
        ("mixed spaces after <tool_call>", format!("<tool_call>{}", many(" \n"))),
        ("spaces in a fence opener", format!("<tool_call>```json{}", many(" "))),
        ("a long name", format!("<tool_call><function={}", many("n"))),
        ("a long name outside ASCII", format!("<function={}", many("\u{4e2d}"))),
        ("words after a parameter opener", format!("<tool_call><parameter={}", many("some words "))),
        ("words after a fence opener", format!("<tool_call>```{}", many("some words "))),
        ("mixed spaces after a parameter", format!("{open}v</parameter>{}", many(" \n"))),
        ("</tool_call> in a value", format!("{open}</tool_call>\n{}", many("abc\n"))),
        ("</function> in a value", format!("{open}</function>\n{}", many("abc\n"))),
        ("many </parameter> in a value", format!("{open}{}", many("<a></parameter> x\n"))),
        ("many </parameter> in an array", format!("<tool_call>\n<function=write>\n<parameter=a>\n{}", many("<a></parameter> x\n"))),
        ("many quoted calls", format!("{open}{}", many("<function=write>\n</function>\n</parameter> x\n"))),
        ("many closing triples", format!("{open}{}", many("</parameter>\n</function>\n</tool_call>\n</parameter> x\n"))),
        ("<tool_call> along one line", many("a <tool_call> b ")),
        ("`<tool_call>` along one line", many("`<tool_call>` ")),
    ];
    for (name, text) in &shapes {
        let cuts: Vec<usize> = text.char_indices().map(|c| c.0).step_by(4).chain([text.len()]).collect();
        let mut p = DsParser::new(&chat, false);
        let t = std::time::Instant::now();
        for w in cuts.windows(2) {
            p.push(&text[w[0]..w[1]]);
            assert!(t.elapsed().as_secs() < 5, "{name}: {} of {} bytes", w[1], text.len());
        }
        p.finish();
        println!("{name}: {:?}", t.elapsed());
    }
}

/// A caller may feed [`CallParser`] more than a character at a time: an indentation that arrives in two
/// pieces still makes the line a code block.
#[test]
fn indentation_split_over_two_pieces_is_still_code() {
    let tools = [Json::obj([("name", Json::str("write"))])];
    let chat = chat(&tools, &[], false);
    let call = "<tool_call><function=write></function></tool_call>";
    for (indent, is_call) in [("  ", false), ("", true)] {
        let mut p = CallParser::new(&chat, false);
        let mut out = Vec::new();
        p.feed(&format!("a\n\n{indent}"), &mut out);
        p.feed(&format!("{indent}{call}"), &mut out);
        p.finish(true, &mut out);
        assert_eq!(p.has_calls(), is_call, "{:?}", merge(out));
    }
}
