//! `control` against the Strata server's decisions (tests/data, made from Strata's server code).

use std::time::Instant;

use ds_serve::chat::{Effort, Piece};
use ds_serve::control::{Act, LoopMode, Rules, StopStrings, Watch, WatchCfg};

const THINK_END: u32 = 2;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn pick(&mut self, lo: u64, hi: u64) -> u32 {
        (lo + self.next() % (hi - lo)) as u32
    }
}

/// The stream a case describes; `expand` in the golden maker.
fn expand(spec: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for seg in spec.split('/').filter(|s| !s.is_empty()) {
        let (kind, rest) = seg.split_once(' ').unwrap_or((seg, ""));
        let a: Vec<i64> = rest.split_whitespace().map(|x| x.parse().unwrap()).collect();
        match kind {
            "L" => out.extend(a.iter().map(|x| *x as u32)),
            "R" => {
                let mut r = Lcg(a[0] as u64);
                out.extend((0..a[1]).map(|_| r.pick(a[2] as u64, a[3] as u64)));
            }
            "P" | "M" => {
                let mut r = Lcg(a[0] as u64);
                let unit: Vec<u32> = (0..a[1]).map(|_| r.pick(a[3] as u64, a[4] as u64)).collect();
                let mut part: Vec<u32> = (0..a[2] as usize).map(|i| unit[i % unit.len()]).collect();
                if kind == "M" {
                    let (mut other, every) = (Lcg(a[0] as u64 + 1), a[5] as usize);
                    for i in (every - 1..part.len()).step_by(every) {
                        part[i] = other.pick(a[3] as u64, a[4] as u64);
                    }
                }
                out.extend(part);
            }
            "T" => {
                let mut r = Lcg(a[1] as u64);
                for row in 0..a[0] {
                    for &item in &a[4..] {
                        match item {
                            0.. => out.push(item as u32),
                            -1 => out.extend(row.to_string().bytes().map(|d| 10 + (d - b'0') as u32)),
                            _ => out.push(r.pick(a[2] as u64, a[3] as u64)),
                        }
                    }
                }
            }
            _ => panic!("segment {kind}"),
        }
    }
    out
}

/// Token bytes to text, a split character held until it is whole (the Strata server's `Detokenizer`).
#[derive(Default)]
struct Detok(Vec<u8>);

impl Detok {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.0) {
                Ok(s) => {
                    out.push_str(s);
                    self.0.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.0[..good]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{fffd}');
                            self.0.drain(..good + bad);
                        }
                        None => {
                            self.0.drain(..good);
                            return out;
                        }
                    }
                }
            }
        }
    }
}

/// One reply as the serving side runs it: feed tokens to the watch, obey it, list what it decided.
struct Reply<'a> {
    watch: Watch,
    vocab: &'a [Vec<u8>],
    detok: Detok,
    in_thinking: bool,
    end: String,
    n: u32,
}

impl Reply<'_> {
    fn token(&mut self, id: u32) -> Act {
        self.n += 1;
        let text = self.detok.push(&self.vocab[id as usize]);
        if self.in_thinking {
            self.end.push_str(&text);
            self.in_thinking = !self.end.contains("</think>");
            let mut cut = self.end.len().saturating_sub(16);
            while !self.end.is_char_boundary(cut) {
                cut += 1;
            }
            self.end.drain(..cut);
        }
        self.watch.token(self.n, id, &text, self.in_thinking)
    }
}

fn run_case(vocab: &[Vec<u8>], close: &[u32], line: &str) -> (String, String) {
    let parts: Vec<&str> = line.split('|').collect();
    let head: Vec<i64> = parts[0].split(' ').map(|x| x.parse().unwrap()).collect();
    let [effort, max, budget, tools, mode, room, closes] = head[..] else { panic!("head") };
    let effort = [Effort::Off, Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max][effort as usize];
    let max = max as u32;
    let rules = Rules {
        request_budget: (budget >= 0).then_some(budget as u32),
        tools: tools == 1,
        loop_mode: [LoopMode::Off, LoopMode::Stop, LoopMode::Wrap][mode as usize],
        loop_share: 0.25, // the Strata server's
        answer_room: room == 1,
        ..Rules::default()
    };
    let cfg = WatchCfg { effort, close_thinking: close.to_vec(), max_tokens: max };
    let mut first = expand(parts[1]);
    if closes == 1 {
        first.push(THINK_END);
    }
    first.extend(expand(parts[2]));
    let after = expand(if parts[3] == "=" { parts[2] } else { parts[3] });

    let mut reply = Reply {
        watch: Watch::with_rules(cfg, rules),
        vocab,
        detok: Detok::default(),
        in_thinking: effort != Effort::Off,
        end: String::new(),
        n: 0,
    };
    let mut decisions = Vec::new();
    let mut stream = first;
    let mut i = 0;
    while i < stream.len() && reply.n < max {
        let act = reply.token(stream[i]);
        i += 1;
        match act {
            Act::Go => {}
            Act::Force { after: at, ids } => {
                assert_eq!((at, &ids[..]), (reply.n, close));
                decisions.push(format!("W{at}"));
                for &id in &ids {
                    assert_eq!(reply.token(id), Act::Go);
                }
                (stream, i) = (after.clone(), 0);
            }
            Act::End { after: at, length } => {
                assert!(length);
                // at max_tokens the engine ends the reply itself
                if at < max {
                    decisions.push(format!("E{at}"));
                }
                break;
            }
        }
    }
    (decisions.join(";"), parts[4].to_string())
}

#[test]
fn the_watch_decides_as_the_old_server() {
    let file = include_str!("data/control_watch.txt");
    let mut lines = file.lines().filter(|l| !l.starts_with('#'));
    let vocab: Vec<Vec<u8>> = lines.next().unwrap()[2..]
        .split(' ')
        .map(|h| {
            let h = if h == "-" { "" } else { h };
            (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect()
        })
        .collect();
    let close: Vec<u32> = lines.next().unwrap()[2..].split(' ').map(|x| x.parse().unwrap()).collect();
    let cases: Vec<&str> = lines.collect();
    assert!(cases.len() >= 1500);
    let wrong: Vec<String> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let (cases, vocab, close) = (&cases, &vocab, &close);
                s.spawn(move || {
                    let mut wrong = Vec::new();
                    for (k, line) in cases.iter().enumerate().skip(t).step_by(4) {
                        let (got, want) = run_case(vocab, close, line);
                        if got != want {
                            wrong.push(format!("case {k}: got {got:?}, old {want:?}: {line}"));
                        }
                    }
                    wrong
                })
            })
            .collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), cases.len(), wrong[..wrong.len().min(15)].join("\n"));
    println!("watch: {} streams equal", cases.len());
}

fn piece(event: &str) -> Piece {
    let text = event[1..].replace('_', "\n");
    match &event[..1] {
        "c" => Piece::Text(text),
        "r" => Piece::Thinking(text),
        _ => Piece::CallArgs { index: 0, json: text },
    }
}

fn shown(p: &Piece) -> String {
    let (kind, text) = match p {
        Piece::Text(t) => ('c', t),
        Piece::Thinking(t) => ('r', t),
        Piece::CallArgs { json, .. } => ('t', json),
        other => panic!("{other:?}"),
    };
    format!("{kind}{}", text.replace('\n', "_"))
}

#[test]
fn stop_strings_cut_and_hold_back_as_the_old_server() {
    let mut cases = 0;
    for line in include_str!("data/control_stop.txt").lines().filter(|l| !l.starts_with('#')) {
        let parts: Vec<&str> = line.split(';').collect();
        let mut stops = StopStrings::new(parts[0].split(',').map(|s| s.replace('_', "\n")).collect());
        let (mut got, mut n, mut hit) = (Vec::new(), 0, false);
        for token in parts[1].split(' ').filter(|t| !t.is_empty()) {
            n += 1;
            // a token without events is an empty group
            let pieces = token.split(',').filter(|e| !e.is_empty()).map(piece).collect();
            let (out, stop) = stops.pass(pieces);
            got.extend(out.iter().map(|p| format!("{n}:{}", shown(p))));
            if stop {
                hit = true;
                break;
            }
        }
        if !hit {
            got.extend(stops.finish().iter().map(|p| format!("{}:{}", n + 1, shown(p))));
        }
        let stop = stops.hit().unwrap_or("").replace('\n', "_");
        assert_eq!((got.join(" "), stop), (parts[2].to_string(), parts[3].to_string()), "{line}");
        cases += 1;
    }
    assert_eq!(cases, 1000);
}

/// 200,000 tokens through one watch or one set of stop strings; prints the cost per token of each 20,000.
fn blocks(name: &str, mut token: impl FnMut(u32)) {
    const BLOCK: u32 = 20_000;
    let mut cost = Vec::new();
    for b in 0..10 {
        let start = Instant::now();
        for i in 0..BLOCK {
            token(b * BLOCK + i + 1);
        }
        cost.push(start.elapsed().as_secs_f64() * 1e6 / BLOCK as f64);
    }
    println!("{name}: us/token per 20k block {:?}", cost.iter().map(|c| (c * 100.0).round() / 100.0).collect::<Vec<_>>());
    if !cfg!(debug_assertions) {
        // flat: the kept text is full by the middle of the reply; after that the cost must not grow
        // the best of three blocks: one block alone is at the mercy of the other programs on the PC
        let best = |b: &[f64]| b.iter().copied().fold(f64::MAX, f64::min);
        assert!(best(&cost[7..]) < 2.0 * best(&cost[3..6]) + 1.0, "{name}: {cost:?}");
    }
}

/// Words of 2 to 9 letters that never repeat as a passage.
fn words(seed: u64) -> impl FnMut() -> String {
    let mut r = Lcg(seed);
    move || {
        let len = 2 + r.next() % 8;
        let mut w = String::from(" ");
        w.extend((0..len).map(|_| (b'a' + (r.next() % 26) as u8) as char));
        if r.next().is_multiple_of(12) {
            w.push_str(".\n");
        }
        w
    }
}

#[test]
fn the_cost_per_token_stays_flat() {
    let cfg = |effort| WatchCfg { effort, close_thinking: vec![THINK_END], max_tokens: 400_000 };
    // thinking at max: the loop look every 512 tokens
    let (mut watch, mut word) = (Watch::new(cfg(Effort::Max)), words(1));
    blocks("thinking, loop looks", |n| {
        assert_eq!(watch.token(n, n, &word(), true), Act::Go);
    });
    // the answer after a loop wrap: the stricter look
    let (mut watch, mut word) = (Watch::new(cfg(Effort::Max)), words(2));
    let mut n = 0;
    while !matches!(watch.token(n + 1, n % 7, [" a", " b", " c", " d", " e", " f", " g"][n as usize % 7], true), Act::Force { .. }) {
        n += 1;
    }
    let base = n + 2;
    assert_eq!(watch.token(base, THINK_END, "</think>", false), Act::Go);
    blocks("answer after a wrap", |k| {
        assert_eq!(watch.token(base + k, base + k, &word(), false), Act::Go);
    });
    let mut stops = StopStrings::new(["<|end|>", "\nUser:", "</s>", "stop here please"].map(String::from).to_vec());
    let mut word = words(3);
    blocks("stop strings", |_| {
        assert!(!stops.pass(vec![Piece::Text(word())]).1);
    });
}

/// Thinking that drafts the same passage again between new thoughts goes on; one that goes round in circles is closed.
#[test]
fn drafts_may_come_again_and_circles_are_closed() {
    let new = || Watch::new(WatchCfg { effort: Effort::Max, close_thinking: vec![THINK_END], max_tokens: 400_000 });
    let mut word = words(4);
    let draft: Vec<String> = (0..700).map(|_| word()).collect();
    let (mut watch, mut n) = (new(), 0);
    for _ in 0..6 {
        for w in (0..1300).map(|_| word()).collect::<Vec<_>>().iter().chain(&draft) {
            n += 1;
            assert_eq!(watch.token(n, n, w, true), Act::Go, "at word {n}: a third of the last words is a draft that has been there before");
        }
    }
    let (mut watch, mut n) = (new(), 0);
    while watch.token(n + 1, n, &draft[n as usize % 700], true) == Act::Go {
        n += 1;
        assert!(n < 700 * 2 + 2000 + 512, "a circle of 700 words is still going");
    }
}
