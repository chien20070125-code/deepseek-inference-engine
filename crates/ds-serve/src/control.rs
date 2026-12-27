//! Limits on a running reply: thinking levels, loops, stop strings, most tokens.
//!
//! Ported from Strata DSV41 `serve/server.py` (`Service._run`, `reasoning_repeat_coverage`, `StopMatcher`) and the
//! hold-back rules of `serve/frontend.py` / `serve/dsml.py` (MIT). The old code asks its reply parser whether
//! something is held back; [`Watch`] sees only the raw text, so it works that out itself.

use std::collections::{HashMap, VecDeque};

use crate::chat::{Effort, Piece};

/// What the serving side does after a token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    Go,
    /// Take the reply back to token number `after` and write `ids` next.
    Force { after: u32, ids: Vec<u32> },
    /// The reply ends after token number `after`; `length` = it was cut (`finish_reason: "length"`).
    End { after: u32, length: bool },
}

#[derive(Clone, Debug)]
pub struct WatchCfg {
    pub effort: Effort,
    /// Ids that close a thinking block ([`crate::chat::Template::close_thinking`]).
    pub close_thinking: Vec<u32>,
    pub max_tokens: u32,
}

/// What happens to thinking that repeats itself (the old config's `reasoning_loop_recovery`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    Off,
    /// The reply ends as `length`.
    Stop,
    /// The thinking is closed and the model answers; an answer that then repeats too ends the reply.
    Wrap,
}

/// The settings behind the limits. The defaults are for DeepSeek.
#[derive(Clone, Debug)]
pub struct Rules {
    /// The request's own thinking budget (`reasoning_budget_tokens`, Anthropic `budget_tokens`); 0 = none.
    pub request_budget: Option<u32>,
    /// Thinking budget of a request that names none; 0 = none.
    pub default_budget: u32,
    /// [`Effort::Max`] thinks without the default budget and has [`LoopMode::Wrap`]. The Strata server did this only
    /// when the client itself named the level: pass [`Effort::High`] for a request that names none.
    pub unlimited_at_max: bool,
    /// A `max_tokens` of 48..1023 caps the thinking at half of it (DeepSeek only).
    pub small_cap: bool,
    /// From `max_tokens` 1024 on, thinking without a budget is closed early enough to leave room to answer.
    pub answer_room: bool,
    /// For every level; with [`LoopMode::Off`] only `Max` looks for loops.
    pub loop_mode: LoopMode,
    /// Thinking is a loop when this share of its last [`WINDOW`] words lies in passages that have been there. The Strata server
    /// had 0.25: a mind that drafts a program again and again gets there without going round in circles (0.37 was measured
    /// once, and the cut made the model lose its job); a circle goes to 1 within a window.
    pub loop_share: f64,
    /// The same token this many times in a row ends the reply; 0 = off.
    pub repeat_stop: u32,
    /// The request declares tools: a DSML call is not counted as thinking or looked at for loops.
    pub tools: bool,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules {
            request_budget: None,
            default_budget: 32768,
            unlimited_at_max: true,
            small_cap: true,
            answer_room: true,
            loop_mode: LoopMode::Off,
            loop_share: 0.6,
            repeat_stop: 256,
            tools: true,
        }
    }
}

const ANSWER_ROOM_MIN_CAP: u32 = 1024;
const SMALL_CAP_MIN: u32 = 48;
const ANSWER_RESERVE_MIN: u32 = 512;
const CHECK_EVERY: u32 = 512;
const THINK_WIDTH: usize = 12;
const ANSWER_COVERAGE: f64 = 0.9;
const ANSWER_WIDTH: usize = 48;
const WINDOW: usize = 2000;
const HISTORY: usize = 30_000;
/// Chars of text the looks go back over: trimmed to this once twice as much has come.
const TEXT_KEEP: usize = 300_000;
const TAIL_CHARS: usize = 2048;
const TAIL_PERIOD: usize = 64;
/// A DSML tag longer than this many chars is text.
const TAG_MAX: usize = 600;
/// A call inside the thinking that is still open after this many chars was not one.
const CALL_MAX: usize = 32768;
/// A call in the answer with parameters is over only when another call opens, or this many chars of prose follow it
/// (they might still be part of a value).
const CLOSE_LOOKAHEAD: usize = 1500;
/// Bytes of the reply kept for the hold-back rules (more than `TAG_MAX` chars).
const HOLD_KEEP: usize = 4096;
const DSML_OPEN: &str = "<｜DSML｜";
const DSML_CLOSE: &str = "</｜DSML｜";

fn thinking_budget(cfg: &WatchCfg, r: &Rules) -> Option<u32> {
    if cfg.effort == Effort::Off {
        return None;
    }
    let max = cfg.max_tokens;
    let mut budget = if r.unlimited_at_max && cfg.effort == Effort::Max && r.request_budget.is_none() {
        0
    } else {
        r.request_budget.unwrap_or(r.default_budget)
    };
    if budget == 0 && r.answer_room && max >= ANSWER_ROOM_MIN_CAP {
        budget = max - (max / 4).max(ANSWER_RESERVE_MIN).min(max / 2);
    }
    if budget == 0 && r.answer_room && r.small_cap && (SMALL_CAP_MIN..ANSWER_ROOM_MIN_CAP).contains(&max) {
        budget = max / 2;
    }
    if budget > 0 && max > 0 {
        let reserve = (max / 4).max(ANSWER_RESERVE_MIN).min(max / 2);
        if budget > max - reserve {
            budget = (max - reserve).max(1);
        }
    }
    (budget > 0).then_some(budget)
}

/// Watches the tokens of one reply.
///
/// What the reply parser and the decoder hold after a token.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// In the thinking and not inside a call written there.
    pub reasoning: bool,
    /// No text and no call is held, no character is cut in two.
    pub look: bool,
    /// No text and no tag is held, no character is cut in two: the thinking may be closed here.
    pub clean: bool,
}

/// Call [`Watch::token`] for every token that stays part of the reply, the forced ones included, but not for a stop
/// id. After [`Act::End`] with `after` one below the token just given (a token repeated too often), that token's
/// text is not sent.
pub struct Watch {
    cfg: WatchCfg,
    rules: Rules,
    mode: LoopMode,
    budget: Option<u32>,
    thought: u32,
    run: (u32, u32),
    /// Tokens up to this number are the ones forced by a wrap.
    forced_until: u32,
    next_check: u32,
    /// The thinking was closed because it repeated itself.
    loop_wrap: bool,
    ended: bool,
    thinking: Words,
    answer: Words,
    /// The end of the reply's text, for the hold-back rules.
    hold: String,
    /// Bytes of `hold` already given to the words the looks count.
    fed: usize,
    /// The answer has something other than newlines.
    answered: bool,
    /// Chars of the DSML call being written.
    call: Option<usize>,
    /// The DSML call being written has a parameter.
    param: bool,
    /// Chars of prose after such a call in the answer, while the old parser would still hold it.
    after_call: Option<usize>,
}

impl Watch {
    pub fn new(cfg: WatchCfg) -> Watch {
        Watch::with_rules(cfg, Rules::default())
    }

    pub fn with_rules(cfg: WatchCfg, rules: Rules) -> Watch {
        let unlimited = rules.unlimited_at_max && cfg.effort == Effort::Max;
        let mode = match rules.loop_mode {
            LoopMode::Off if unlimited => LoopMode::Wrap,
            m => m,
        };
        Watch {
            budget: thinking_budget(&cfg, &rules),
            mode,
            thinking: Words::new(false),
            answer: Words::new(true),
            cfg,
            rules,
            thought: 0,
            run: (0, 0),
            forced_until: 0,
            next_check: CHECK_EVERY,
            loop_wrap: false,
            ended: false,
            hold: String::new(),
            fed: 0,
            answered: false,
            call: None,
            param: false,
            after_call: None,
        }
    }

    /// Token number `n` (1 = first) with id `id` added `text`; `in_thinking` = the reply is inside a thinking block after it.
    pub fn token(&mut self, n: u32, id: u32, text: &str, in_thinking: bool) -> Act {
        self.token_seen(n, id, text, in_thinking, None)
    }

    /// [`Watch::token`] for a caller that can say what its reply parser and decoder hold, as the Strata server asked
    /// them; without `seen` this is inferred from the text.
    pub fn token_seen(&mut self, n: u32, id: u32, text: &str, in_thinking: bool, seen: Option<Seen>) -> Act {
        if self.ended || n <= self.forced_until {
            return Act::Go;
        }
        self.run = if self.run.1 > 0 && self.run.0 == id { (id, self.run.1 + 1) } else { (id, 1) };
        if self.rules.repeat_stop > 0 && self.run.1 >= self.rules.repeat_stop {
            return self.end(n.saturating_sub(1));
        }
        self.follow(text, in_thinking);
        // The Strata server's two questions. `look`: nothing held by the reply parser and no character cut in two.
        // `clean`: also no tag still arriving; only there may the thinking be closed.
        // a tag still arriving is not text yet: it may turn out to be a call's
        let tag = self.tag_arriving();
        self.feed(tag.unwrap_or(self.hold.len()), in_thinking);
        // (a call in the answer is held whole until it is over)
        let in_answer_call = !in_thinking && (self.call.is_some() || self.after_call.is_some());
        let look = !text.is_empty() && !in_answer_call && !self.held(tag.unwrap_or(self.hold.len()), in_thinking);
        let (look, clean, in_call) = match seen {
            Some(s) => (s.look, s.clean, in_thinking && !s.reasoning),
            None => (look, look && tag.is_none(), in_thinking && self.call.is_some()),
        };
        self.trim_hold();
        if self.mode != LoopMode::Off && in_thinking && !in_call && n >= self.next_check && look {
            self.next_check = n + CHECK_EVERY;
            if self.thinking.periodic_tail() || self.thinking.coverage(THINK_WIDTH) >= self.rules.loop_share {
                if self.mode == LoopMode::Stop {
                    return self.end(n);
                }
                if clean {
                    self.loop_wrap = true;
                    return self.wrap(n);
                }
                self.next_check = n + 1;
            }
        }
        if self.loop_wrap && !in_thinking && n >= self.next_check && look {
            self.next_check = n + CHECK_EVERY;
            if self.answer.coverage(ANSWER_WIDTH) >= ANSWER_COVERAGE {
                return self.end(n);
            }
        }
        if let Some(budget) = self.budget {
            if in_thinking && !in_call {
                self.thought += 1;
                if self.thought >= budget && clean {
                    return self.wrap(n);
                }
            }
        }
        Act::Go
    }

    /// Token number `n` would be one repetition too many: the Strata server ends the reply without reading it.
    pub fn one_too_many(&self, n: u32, id: u32) -> bool {
        let limit = self.rules.repeat_stop;
        !self.ended && n > self.forced_until && limit > 0 && self.run.1 > 0 && self.run.0 == id && self.run.1 + 1 >= limit
    }

    fn end(&mut self, after: u32) -> Act {
        self.ended = true;
        Act::End { after, length: true }
    }

    fn wrap(&mut self, n: u32) -> Act {
        self.budget = None;
        let len = self.cfg.close_thinking.len() as u32;
        if n.saturating_add(len) >= self.cfg.max_tokens {
            return self.end(n); // no room left to answer
        }
        self.forced_until = n + len;
        self.hold.clear();
        self.fed = 0;
        self.answered = false;
        self.call = None;
        self.after_call = None;
        Act::Force { after: n, ids: self.cfg.close_thinking.clone() }
    }

    /// Keeps the end of the text, and follows DSML calls in it.
    fn follow(&mut self, text: &str, in_thinking: bool) {
        let from = self.hold.len();
        self.hold.push_str(text);
        if let Some(chars) = &mut self.call {
            *chars += text.chars().count();
            if in_thinking && *chars > CALL_MAX {
                self.call = None;
            }
        }
        if self.rules.tools {
            for (i, _) in text.match_indices('>') {
                let end = from + i + 1;
                let Some(open) = self.hold[..end].rfind('<') else { continue };
                let tag = &self.hold[open..end];
                let (rest, closing) = match tag.strip_prefix(DSML_OPEN) {
                    Some(rest) => (rest, false),
                    None => match tag.strip_prefix(DSML_CLOSE) {
                        Some(rest) => (rest, true),
                        None => continue,
                    },
                };
                let invoke = rest.trim_start().starts_with("invoke");
                let calls = rest.trim_end_matches('>').trim_end().ends_with("calls");
                if closing && (invoke || calls) {
                    self.drop_tag(open, end, in_thinking);
                    if self.call.take().is_some() && self.param && !in_thinking {
                        self.after_call = Some(0);
                    }
                } else if !closing && rest.trim_start().starts_with("parameter") {
                    self.param |= self.call.is_some();
                } else if !closing && calls {
                    self.drop_tag(open, end, in_thinking);
                } else if !closing && invoke {
                    let before = self.hold[..open].trim_end_matches([' ', '\t']);
                    if before.is_empty() || before.ends_with(['\n', '>']) {
                        // the Strata server counts from its translated form: "\n<function=NAME>\n" comes first
                        let name = rest.split('"').nth(1).map_or(0, |n| n.chars().count());
                        self.drop_tag(open, end, in_thinking);
                        self.call = Some(13 + name);
                        self.param = false;
                        self.after_call = None;
                    }
                }
            }
        }
    }

    /// Gives the kept text up to byte `to` to the words of the block it is in; a call's text is not counted.
    fn feed(&mut self, to: usize, in_thinking: bool) {
        if self.fed >= to {
            return;
        }
        if self.call.is_none() {
            let text = &self.hold[self.fed..to];
            if let Some(chars) = self.after_call.filter(|_| !in_thinking) {
                let text = if chars == 0 { text.trim_start() } else { text };
                let chars = chars + text.chars().count();
                self.after_call = (chars <= CLOSE_LOOKAHEAD).then_some(chars);
            }
            if !in_thinking && !self.answered {
                self.answered = text.bytes().any(|b| b != b'\n') && !text.ends_with("</think>");
            }
            if in_thinking && self.mode != LoopMode::Off {
                self.thinking.push(text, self.mode == LoopMode::Wrap);
            } else if !in_thinking && self.loop_wrap {
                self.answer.push(text, true);
            }
        }
        self.fed = to;
    }

    /// The tag at bytes `open..end` is a call's: what came before it is counted, the tag is not.
    fn drop_tag(&mut self, open: usize, end: usize, in_thinking: bool) {
        self.feed(open, in_thinking);
        self.fed = self.fed.max(end);
        // newlines right after a call's tag are swallowed, not held
        self.answered = false;
    }

    fn trim_hold(&mut self) {
        if self.hold.len() > 2 * HOLD_KEEP {
            let mut cut = self.hold.len() - HOLD_KEEP;
            while !self.hold.is_char_boundary(cut) {
                cut += 1;
            }
            self.hold.drain(..cut);
            self.fed = self.fed.saturating_sub(cut);
        }
    }

    /// Where a DSML tag that is still arriving starts.
    fn tag_arriving(&self) -> Option<usize> {
        let i = self.hold.rfind('<')?;
        let tag = &self.hold[i..];
        let body = &tag[1..];
        let body = body.strip_prefix('/').unwrap_or(body);
        let mark = &DSML_OPEN[1..];
        // (the old pattern's `$` also lets one newline follow: "<\n" is held)
        let begun = body.strip_suffix('\n').unwrap_or(body);
        let may_be = mark.starts_with(begun) || (body.starts_with(mark) && !body.contains('>'));
        (may_be && tag.chars().count() <= TAG_MAX).then_some(i)
    }

    /// Would the old reply parser hold back some of the text before byte `end`?
    fn held(&self, end: usize, in_thinking: bool) -> bool {
        let t = &self.hold[..end];
        let partial = |tag: &str| (1..tag.len()).any(|k| t.ends_with(&tag[..k]));
        if in_thinking {
            partial("</think>") || t.ends_with("</think>") || (self.rules.tools && partial("<tool_call>"))
        } else {
            let line = &t[t.rfind('\n').map_or(0, |i| i + 1)..];
            (self.answered && t.ends_with('\n'))
                || partial("<tool_call>")
                || partial("</think>")
                || (self.rules.tools && !line.is_empty() && "<function=".starts_with(line))
        }
    }
}

fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}'
        | '\u{ac00}'..='\u{d7af}' | '\u{f900}'..='\u{faff}')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Run {
    None,
    Word,
    Cjk,
}

const HASH_START: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_char(h: u64, c: char) -> u64 {
    (h ^ c as u64).wrapping_mul(0x100_0000_01b3)
}

/// The last words of a text, split as it arrives. A word is kept as its hash.
struct Words {
    /// The answer's split: CJK two chars a word, other word runs 16 chars a word. Otherwise a run is one word.
    answer: bool,
    /// Hash and the text position (chars) where the word ends.
    words: VecDeque<(u64, usize)>,
    run: Run,
    hash: u64,
    len: usize,
    /// Chars pushed, and the first one still counted.
    chars: usize,
    start: usize,
    /// The last [`TAIL_CHARS`] chars (the thinking's split only).
    tail: VecDeque<char>,
}

impl Words {
    fn new(answer: bool) -> Words {
        Words { answer, words: VecDeque::new(), run: Run::None, hash: 0, len: 0, chars: 0, start: 0, tail: VecDeque::new() }
    }

    fn close(&mut self) {
        if self.run != Run::None {
            self.run = Run::None;
            self.add(self.hash, self.chars);
        }
    }

    fn add(&mut self, hash: u64, end: usize) {
        if self.words.len() == HISTORY {
            self.words.pop_front();
        }
        self.words.push_back((hash, end));
    }

    fn push(&mut self, text: &str, trim: bool) {
        for c in text.chars() {
            if !self.answer {
                if self.tail.len() == TAIL_CHARS {
                    self.tail.pop_front();
                }
                self.tail.push_back(c);
            }
            for l in c.to_lowercase() {
                let kind = if self.answer && is_cjk(l) {
                    Run::Cjk
                } else if l.is_alphanumeric() || l == '_' {
                    Run::Word
                } else {
                    Run::None
                };
                if kind == Run::None {
                    self.close();
                    // Python's `\s` also takes U+001C..U+001F
                    if !l.is_whitespace() && !('\u{1c}'..='\u{1f}').contains(&l) {
                        self.add(hash_char(HASH_START, l), self.chars + 1);
                    }
                    continue;
                }
                let most = match kind {
                    Run::Cjk => 2,
                    _ if self.answer => 16,
                    _ => usize::MAX,
                };
                if kind != self.run || self.len == most {
                    self.close();
                    (self.run, self.hash, self.len) = (kind, HASH_START, 0);
                }
                self.hash = hash_char(self.hash, l);
                self.len += 1;
            }
            self.chars += 1;
        }
        if trim && self.chars - self.start > 2 * TEXT_KEEP {
            self.start = self.chars - TEXT_KEEP;
            while self.words.front().is_some_and(|w| w.1 <= self.start) {
                self.words.pop_front();
            }
        }
    }

    /// The last [`TAIL_CHARS`] chars repeat with a short period (a loop that is one long word).
    fn periodic_tail(&self) -> bool {
        if self.tail.len() < TAIL_CHARS {
            return false;
        }
        let end: Vec<char> = self.tail.iter().flat_map(|c| c.to_lowercase()).collect();
        (1..=TAIL_PERIOD).any(|p| end[p..] == end[..end.len() - p])
    }

    /// The share of the last [`WINDOW`] words inside passages of `width` words seen at least three times.
    fn coverage(&self, width: usize) -> f64 {
        let open = (self.run != Run::None).then_some((self.hash, self.chars));
        // the answer's look takes the end of the text only
        let from = if self.answer { self.chars.saturating_sub(16 * HISTORY) } else { 0 };
        let skip = (self.words.len() + open.is_some() as usize).saturating_sub(HISTORY);
        let words: Vec<u64> =
            self.words.iter().copied().chain(open).skip(skip).filter(|w| w.1 > from).map(|w| w.0).collect();
        if words.len() < WINDOW {
            return 0.0;
        }
        const K: u64 = 0x9e37_79b9_7f4a_7c15;
        let out = (1..width).fold(1u64, |p, _| p.wrapping_mul(K));
        let mut gram = 0u64;
        let mut grams = Vec::with_capacity(words.len() - width + 1);
        for (i, w) in words.iter().enumerate() {
            if i >= width {
                gram = gram.wrapping_sub(words[i - width].wrapping_mul(out));
            }
            gram = gram.wrapping_mul(K).wrapping_add(*w);
            if i + 1 >= width {
                grams.push(gram);
            }
        }
        let mut count: HashMap<u64, u32> = HashMap::with_capacity(grams.len());
        for g in &grams {
            *count.entry(*g).or_insert(0) += 1;
        }
        let start = words.len() - WINDOW;
        let (mut covered, mut upto) = (0, start);
        for (i, g) in grams.iter().enumerate().skip(start) {
            if count[g] >= 3 {
                covered += i + width - upto.max(i);
                upto = i + width;
            }
        }
        covered as f64 / WINDOW as f64
    }
}

/// One stop string with its Knuth-Morris-Pratt table and how much of it the text ends with.
struct Stop {
    text: String,
    back: Vec<usize>,
    at: usize,
}

/// Ends the reply at a stop string. Text that may be the start of one is held back.
///
/// Stop strings are looked for in answer text only, and do not run across thinking or a tool call.
pub struct StopStrings {
    stops: Vec<Stop>,
    held: String,
    hit: Option<usize>,
}

impl StopStrings {
    /// Empty strings are left out. How many there may be is the request checks' rule (OpenAI `stop`: 4).
    pub fn new(stops: Vec<String>) -> StopStrings {
        let stops = stops
            .into_iter()
            .filter(|s| !s.is_empty())
            .map(|text| {
                let b = text.as_bytes();
                let mut back = vec![0; b.len()];
                let mut k = 0;
                for i in 1..b.len() {
                    while k > 0 && b[i] != b[k] {
                        k = back[k - 1];
                    }
                    k += (b[i] == b[k]) as usize;
                    back[i] = k;
                }
                Stop { text, back, at: 0 }
            })
            .collect();
        StopStrings { stops, held: String::new(), hit: None }
    }

    /// The stop string that ended the reply.
    pub fn hit(&self) -> Option<&str> {
        self.hit.map(|i| self.stops[i].text.as_str())
    }

    /// The pieces that may go out, and whether a stop string was hit (nothing after it goes out).
    pub fn pass(&mut self, pieces: Vec<Piece>) -> (Vec<Piece>, bool) {
        if self.stops.is_empty() {
            return (pieces, false);
        }
        let mut out = Vec::with_capacity(pieces.len());
        for piece in pieces {
            if self.hit.is_some() {
                break;
            }
            match piece {
                Piece::Text(t) => {
                    let safe = self.text(&t);
                    if !safe.is_empty() {
                        out.push(Piece::Text(safe));
                    }
                }
                other => {
                    out.extend(self.release());
                    out.push(other);
                }
            }
        }
        (out, self.hit.is_some())
    }

    /// The reply has ended: whatever was held back.
    pub fn finish(&mut self) -> Vec<Piece> {
        self.release().into_iter().collect()
    }

    fn release(&mut self) -> Option<Piece> {
        for s in &mut self.stops {
            s.at = 0;
        }
        (!self.held.is_empty()).then(|| Piece::Text(std::mem::take(&mut self.held)))
    }

    /// The text that is safe to send now.
    fn text(&mut self, text: &str) -> String {
        let before = self.held.len();
        self.held.push_str(text);
        // the match that starts first; of two at one place, the one listed first
        let mut first: Option<(usize, usize)> = None;
        let mut keep = 0;
        for (n, s) in self.stops.iter_mut().enumerate() {
            let pat = s.text.as_bytes();
            for (i, &c) in text.as_bytes().iter().enumerate() {
                while s.at > 0 && c != pat[s.at] {
                    s.at = s.back[s.at - 1];
                }
                s.at += (c == pat[s.at]) as usize;
                if s.at == pat.len() {
                    let start = before + i + 1 - pat.len();
                    if first.is_none_or(|(at, _)| start < at) {
                        first = Some((start, n));
                    }
                    s.at = 0;
                    break;
                }
            }
            keep = keep.max(s.at);
        }
        if let Some((start, n)) = first {
            self.hit = Some(n);
            let mut safe = std::mem::take(&mut self.held);
            safe.truncate(start);
            return safe;
        }
        let rest = self.held.split_off(self.held.len() - keep);
        std::mem::replace(&mut self.held, rest)
    }
}
