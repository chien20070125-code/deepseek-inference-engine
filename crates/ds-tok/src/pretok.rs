//! Pre-tokenizers: the rules that cut text into pieces before byte-pair merging.
//!
//! Both rules are written by hand (no regex engine). They reproduce the regular expressions of the reference
//! tokenizer (`strata_tokenizer.py` of Strata, Python `regex` package) piece for piece,
//! including the backtracking behaviour of `\s*[\r\n]+` and `\s+(?!\S)`.

use crate::charclass::{cls, L, M, N, P, S, WS};

/// Which splitting rule a vocabulary uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// DeepSeek V4.1 (`tokenizer.ggml.pre` = `joyai-llm`, pack name `deepseek3`): three regexes in sequence
    /// (digit groups of at most 3, Han/Hiragana/Katakana runs, then the general rule).
    Joyai,
    /// Qwen3.8 (`qwen35`) and Qwen4 (`qwen4`): one regex, single digits.
    Qwen35,
}

impl PreTokenizer {
    /// The rule for a GGUF `tokenizer.ggml.pre` name (`joyai-llm`, `deepseek3`, `qwen35`, `qwen4`).
    pub fn from_name(name: &str) -> Option<PreTokenizer> {
        match name {
            "joyai-llm" | "deepseek3" => Some(PreTokenizer::Joyai),
            "qwen35" | "qwen4" => Some(PreTokenizer::Qwen35),
            _ => None,
        }
    }

    /// Cut `text` into pieces, calling `f` for each in order. The pieces cover the whole text.
    pub fn split<'a>(self, text: &'a str, f: &mut dyn FnMut(&'a str)) {
        match self {
            PreTokenizer::Qwen35 => split_qwen(text, f),
            PreTokenizer::Joyai => split_joyai(text, f),
        }
    }
}

#[inline]
fn first_char(s: &str, p: usize) -> Option<char> {
    s[p..].chars().next()
}

/// End of the run of characters (from byte `p`) whose class has any bit of `mask`.
#[inline]
fn run(s: &str, p: usize, mask: u8) -> usize {
    let mut e = p;
    for c in s[p..].chars() {
        if cls(c) & mask == 0 {
            break;
        }
        e += c.len_utf8();
    }
    e
}

/// End of the run of characters (from `p`) that are not in the classes of `mask`.
#[inline]
fn run_not(s: &str, p: usize, mask: u8) -> usize {
    let mut e = p;
    for c in s[p..].chars() {
        if cls(c) & mask != 0 {
            break;
        }
        e += c.len_utf8();
    }
    e
}

/// `[\r\n]*` from `p`.
#[inline]
fn crlf_run(s: &str, mut p: usize) -> usize {
    let b = s.as_bytes();
    while p < b.len() && (b[p] == b'\r' || b[p] == b'\n') {
        p += 1;
    }
    p
}

/// The whitespace alternatives shared by both rules, for a position whose first char is `\s`:
/// `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`. Returns the end of the match.
fn whitespace_match(s: &str, p: usize) -> usize {
    let wend = run(s, p, WS);
    // \s*[\r\n]+ : backtracks to the last CR/LF inside the whitespace run
    let b = s.as_bytes();
    let mut i = wend;
    while i > p {
        i -= 1;
        if b[i] == b'\r' || b[i] == b'\n' {
            return i + 1;
        }
    }
    // \s+(?!\S) : the whole run at the end of the text, else all but the last char
    if wend == s.len() {
        return wend;
    }
    let last = s[p..wend].chars().next_back().map(char::len_utf8).unwrap_or(1);
    if wend - last > p {
        return wend - last;
    }
    // \s+
    wend
}

/// Case-insensitive (ASCII) contraction after an apostrophe: s t m d re ve ll. Returns its length.
#[inline]
fn contraction(b: &[u8]) -> Option<usize> {
    let c0 = *b.first()? | 0x20;
    match c0 {
        b's' | b't' | b'm' | b'd' => Some(1),
        b'r' | b'v' | b'l' => {
            let c1 = *b.get(1)? | 0x20;
            let want = match c0 {
                b'r' => b'e',
                b'v' => b'e',
                _ => b'l',
            };
            if c1 == want {
                Some(2)
            } else {
                None
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------- Qwen

/// One match of the qwen35 regex at `p` (never empty: every character is covered by some alternative).
fn qwen_match(s: &str, p: usize) -> usize {
    let c0 = first_char(s, p).expect("p is inside the text");
    let l0 = c0.len_utf8();
    let k0 = cls(c0);
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    if c0 == '\'' {
        if let Some(n) = contraction(&s.as_bytes()[p + 1..]) {
            return p + 1 + n;
        }
    }
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if k0 & (L | M) != 0 {
        return run(s, p, L | M);
    }
    if c0 != '\r' && c0 != '\n' && k0 & (L | N) == 0 {
        if let Some(c1) = first_char(s, p + l0) {
            if cls(c1) & (L | M) != 0 {
                return run(s, p + l0, L | M);
            }
        }
    }
    // \p{N}
    if k0 & N != 0 {
        return p + l0;
    }
    //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    const NOT_OTHER: u8 = WS | L | M | N;
    let mut q = p;
    if c0 == ' ' {
        if let Some(c1) = first_char(s, p + 1) {
            if cls(c1) & NOT_OTHER == 0 {
                q = p + 1;
            }
        }
    }
    if q > p || k0 & NOT_OTHER == 0 {
        let e = run_not(s, q, NOT_OTHER);
        return crlf_run(s, e);
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+   (c0 is whitespace here)
    whitespace_match(s, p)
}

fn split_qwen<'a>(text: &'a str, f: &mut dyn FnMut(&'a str)) {
    let mut p = 0;
    while p < text.len() {
        let e = qwen_match(text, p);
        debug_assert!(e > p);
        f(&text[p..e]);
        p = e;
    }
}

// --------------------------------------------------------------------------------------------- Joyai

#[inline]
fn is_ascii_punct_class(c: char) -> bool {
    matches!(c,
        '!' | '"' | '#' | '$' | '%' | '&' | '\'' | '(' | ')' | '*' | '+' | ',' | '-' | '.' | '/' | ':' | ';'
        | '<' | '=' | '>' | '?' | '@' | '[' | '\\' | ']' | '^' | '_' | '`' | '{' | '|' | '}' | '~')
}

/// One match of the third DeepSeek regex at `p` inside piece `s`, or `None` when nothing matches there.
fn joyai_general_match(s: &str, p: usize) -> Option<usize> {
    let c0 = first_char(s, p).expect("p is inside the piece");
    let l0 = c0.len_utf8();
    let k0 = cls(c0);
    // [!"#...~][A-Za-z]+
    if is_ascii_punct_class(c0) {
        let b = s.as_bytes();
        let mut e = p + 1;
        while e < b.len() && b[e].is_ascii_alphabetic() {
            e += 1;
        }
        if e > p + 1 {
            return Some(e);
        }
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if k0 & (L | M) != 0 {
        return Some(run(s, p, L | M));
    }
    if c0 != '\r' && c0 != '\n' && k0 & (L | P | S) == 0 {
        if let Some(c1) = first_char(s, p + l0) {
            if cls(c1) & (L | M) != 0 {
                return Some(run(s, p + l0, L | M));
            }
        }
    }
    //  ?[\p{P}\p{S}]+[\r\n]*
    let mut q = p;
    if c0 == ' ' {
        if let Some(c1) = first_char(s, p + 1) {
            if cls(c1) & (P | S) != 0 {
                q = p + 1;
            }
        }
    }
    if q > p || k0 & (P | S) != 0 {
        let e = run(s, q, P | S);
        return Some(crlf_run(s, e));
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if k0 & WS != 0 {
        return Some(whitespace_match(s, p));
    }
    None
}

/// The third regex applied to one piece: matches are pieces, and each span between matches is a piece too.
fn joyai_general<'a>(piece: &'a str, f: &mut dyn FnMut(&'a str)) {
    let mut p = 0;
    let mut unmatched = 0;
    while p < piece.len() {
        match joyai_general_match(piece, p) {
            Some(e) => {
                if unmatched < p {
                    f(&piece[unmatched..p]);
                }
                f(&piece[p..e]);
                p = e;
                unmatched = e;
            }
            None => {
                p += first_char(piece, p).map(char::len_utf8).unwrap_or(1);
            }
        }
    }
    if unmatched < piece.len() {
        f(&piece[unmatched..]);
    }
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

fn split_joyai<'a>(text: &'a str, f: &mut dyn FnMut(&'a str)) {
    // Regex 1 (\p{N}{1,3}) and regex 2 ([一-龥぀-ゟ゠-ヿ]+) cut digit groups and CJK runs out of the text; the
    // spans between them are "rest" spans. Regex 3 then runs on every piece (rest spans, CJK runs; a digit
    // group never matches it and stays whole).
    let mut p = 0;
    let mut rest = 0;
    while p < text.len() {
        let c = first_char(text, p).expect("p is inside the text");
        if cls(c) & N != 0 {
            if rest < p {
                joyai_general(&text[rest..p], f);
            }
            let mut e = p;
            let mut n = 0;
            for c in text[p..].chars() {
                if n == 3 || cls(c) & N == 0 {
                    break;
                }
                e += c.len_utf8();
                n += 1;
            }
            f(&text[p..e]);
            p = e;
            rest = e;
        } else if is_cjk(c) {
            if rest < p {
                joyai_general(&text[rest..p], f);
            }
            let mut e = p;
            for c in text[p..].chars() {
                if !is_cjk(c) {
                    break;
                }
                e += c.len_utf8();
            }
            joyai_general(&text[p..e], f);
            p = e;
            rest = e;
        } else {
            p += c.len_utf8();
        }
    }
    if rest < text.len() {
        joyai_general(&text[rest..], f);
    }
}

/// Collect the pieces into a vector (convenience for tests and callers that need them all).
pub fn pieces(rule: PreTokenizer, text: &str) -> Vec<&str> {
    let mut v = Vec::new();
    rule.split(text, &mut |s| v.push(s));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(t: &str) -> Vec<&str> {
        pieces(PreTokenizer::Qwen35, t)
    }
    fn d(t: &str) -> Vec<&str> {
        pieces(PreTokenizer::Joyai, t)
    }

    // Expected values below are the output of the reference regexes (Python `regex`), recorded by hand from
    // the reference tokenizer, by running it; the large comparison is in tests/golden.rs.
    #[test]
    fn deepseek_digits_and_cjk() {
        assert_eq!(d("abc123456 你好，世界"), ["abc", "123", "456", " ", "你好", "，", "世界"]);
        assert_eq!(d("1234567890"), ["123", "456", "789", "0"]);
    }

    #[test]
    fn deepseek_whitespace() {
        assert_eq!(d("  leading and trailing  "), [" ", " leading", " and", " trailing", "  "]);
        assert_eq!(d("\r\n\r\n"), ["\r\n\r\n"]);
        assert_eq!(d("a\n\n\nb"), ["a", "\n\n\n", "b"]);
    }

    #[test]
    fn qwen_basics() {
        assert_eq!(q("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(q("1234"), ["1", "2", "3", "4"]);
        assert_eq!(q("don't I'M we'll"), ["don", "'t", " I", "'M", " we", "'ll"]);
        assert_eq!(q("\r\n\r\n"), ["\r\n\r\n"]);
        assert_eq!(q("x  y"), ["x", " ", " y"]);
        assert_eq!(q("a \n b"), ["a", " \n", " b"]);
    }

    #[test]
    fn qwen_apostrophe_long_s_is_not_a_contraction() {
        // the reference engines spell the contraction out (ASCII only): 'ſ is NOT a contraction
        assert_eq!(q("'ſ"), ["'ſ"]);
    }

    #[test]
    fn pieces_cover_text() {
        let t = "a\u{301}\u{0}\u{200d} \t\r\n  日本語のテキスト, 한국어 😀 'x_y";
        for rule in [PreTokenizer::Joyai, PreTokenizer::Qwen35] {
            let v = pieces(rule, t);
            assert_eq!(v.concat(), t);
            assert!(v.iter().all(|s| !s.is_empty()));
        }
        assert!(pieces(PreTokenizer::Joyai, "").is_empty());
        assert!(pieces(PreTokenizer::Qwen35, "").is_empty());
    }

    #[test]
    fn names() {
        assert_eq!(PreTokenizer::from_name("joyai-llm"), Some(PreTokenizer::Joyai));
        assert_eq!(PreTokenizer::from_name("deepseek3"), Some(PreTokenizer::Joyai));
        assert_eq!(PreTokenizer::from_name("qwen35"), Some(PreTokenizer::Qwen35));
        assert_eq!(PreTokenizer::from_name("qwen4"), Some(PreTokenizer::Qwen35));
        assert_eq!(PreTokenizer::from_name("deepseek-llm"), None);
        assert_eq!(PreTokenizer::from_name(""), None);
    }
}
