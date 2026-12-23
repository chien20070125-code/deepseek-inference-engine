//! Second-reviewer tests: an independent naive BPE implementation (written in this file, sharing no code with
//! the crate) checked against `encode` on the shipped DeepSeek fixture, plus whole-Unicode robustness runs.

mod common;

use common::*;
use ds_tok::{byte_to_char, pieces, PreTokenizer};
use std::collections::HashMap;

/// Naive BPE: repeat { find the lowest-rank adjacent pair (leftmost on ties), merge it } on token texts.
/// Works on strings in the byte alphabet, merges are looked up by text, like the reference's dict.
struct Naive {
    rank: HashMap<(String, String), usize>,
}

impl Naive {
    fn new(v: &Vocab) -> Naive {
        let text = |i: u32| String::from_utf8(v.tokens[i as usize].clone()).unwrap();
        let mut rank = HashMap::new();
        for (i, &(l, r)) in v.merge_ids.iter().enumerate() {
            rank.insert((text(l), text(r)), i); // a repeated pair keeps its last rank (dict semantics)
        }
        Naive { rank }
    }

    fn piece(&self, piece: &str, v: &Vocab, by_text: &HashMap<Vec<u8>, u32>) -> Vec<u32> {
        let mut syms: Vec<String> = piece.bytes().map(|b| byte_to_char(b).to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.rank.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            match best {
                Some((_, i)) => {
                    let m = format!("{}{}", syms[i], syms[i + 1]);
                    syms[i] = m;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        let _ = v;
        syms.iter().map(|s| *by_text.get(s.as_bytes()).expect("merge result is a token")).collect()
    }
}

fn lcg(x: &mut u64) -> u64 {
    *x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *x >> 33
}

/// `encode` (merge scan for short pieces, heap for pieces over 48 bytes) vs. the naive BPE above, on pieces of
/// every length from 1 to 400 bytes cut from the DeepSeek corpus text. Independent implementation of the
/// merge rule, same vocabulary and same merge list.
#[test]
fn encode_matches_naive_bpe_including_long_pieces() {
    let v = load_dstk("ds.dstk");
    let tok = v.tokenizer();
    let naive = Naive::new(&v);
    let by_text: HashMap<Vec<u8>, u32> = v.tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
    // source text: the corpus strings of the ids file, glued without separators so that pieces get long
    let corpus: Vec<String> = load_ids("ids_ds.dsgd").into_iter().filter(|c| !c.0).map(|c| c.1).collect();
    let mut glued = String::new();
    for c in &corpus {
        glued.extend(c.chars().filter(|ch| ch.is_alphabetic() || ch.is_ascii_digit()));
    }
    let chars: Vec<char> = glued.chars().collect();
    assert!(chars.len() > 20_000, "corpus too small: {}", chars.len());
    let mut x = 99u64;
    let (mut n, mut long) = (0, 0);
    for len in (1..=400usize).chain([1000, 3000]) {
        for _ in 0..6 {
            let start = lcg(&mut x) as usize % (chars.len() - len);
            let s: String = chars[start..start + len].iter().collect();
            // pre-tokenize, then the naive merge on every piece
            let mut want = Vec::new();
            for p in pieces(PreTokenizer::Joyai, &s) {
                want.extend(naive.piece(p, &v, &by_text));
                if p.len() > 48 {
                    long += 1;
                }
            }
            assert_eq!(tok.encode(&s, false), want, "text {s:?}");
            n += 1;
        }
    }
    // pure-letter strings of one repeated / periodic pattern stress ties
    for pat in ["a", "ab", "abc", " ", "the", "你", "e\u{301}"] {
        for reps in [1, 7, 30, 60, 200] {
            let s = pat.repeat(reps);
            let mut want = Vec::new();
            for p in pieces(PreTokenizer::Joyai, &s) {
                want.extend(naive.piece(p, &v, &by_text));
            }
            assert_eq!(tok.encode(&s, false), want, "pattern {pat:?} x{reps}");
            n += 1;
        }
    }
    println!("naive BPE: {n} strings compared, {long} pieces over 48 bytes, 0 differ");
    assert!(long > 500, "too few long pieces ({long}) to exercise the heap path");
}

/// Every Unicode scalar value, in shuffled chunks: pieces always cover the text exactly (no empty piece), and
/// decode(encode) is the identity. Self-consistency only; checks that nothing panics on any code point.
#[test]
fn every_scalar_value_pieces_and_roundtrip() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let all: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
    let mut x = 5u64;
    for chunk in all.chunks(997) {
        let mut cs = chunk.to_vec();
        // interleave with ASCII glue so that letter / punctuation / space neighbours vary
        for i in (1..cs.len()).rev() {
            let j = lcg(&mut x) as usize % (i + 1);
            cs.swap(i, j);
        }
        let mut s = String::new();
        for (i, c) in cs.iter().enumerate() {
            s.push(*c);
            if i % 5 == 0 {
                s.push([' ', '\n', 'a', '1', '\'', '!', '\r'][lcg(&mut x) as usize % 7]);
            }
        }
        for rule in [PreTokenizer::Joyai, PreTokenizer::Qwen35] {
            let ps = pieces(rule, &s);
            assert_eq!(ps.concat(), s);
            assert!(ps.iter().all(|p| !p.is_empty()));
        }
        let ids = tok.encode(&s, true);
        assert_eq!(tok.decode(&ids).unwrap(), s.as_bytes());
        let mut d = tok.stream_decoder();
        let mut out = String::new();
        for &id in &ids {
            out.push_str(&d.push(id).unwrap());
        }
        out.push_str(&d.finish());
        assert_eq!(out, s);
    }
}

/// The real DeepSeek merge list has no pair listed twice, so "last rank wins" never matters for it.
#[test]
fn deepseek_merges_have_no_duplicate_pairs() {
    let v = load_dstk("ds.dstk");
    let mut seen = std::collections::HashSet::new();
    for &m in &v.merge_ids {
        assert!(seen.insert(m), "pair {m:?} appears twice");
    }
}

/// No merge line is listed twice in either Qwen vocabulary (so "last rank wins" never matters), and every
/// Unicode scalar value survives encode -> decode on both, with and without the whole-piece shortcut of qwen4.
/// Needs the model files (header only); #[ignore].
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN35 and DSTOK_GGUF_QWEN4"]
fn qwen_merges_unique_and_every_scalar_roundtrips_gguf() {
    for path in [gguf("DSTOK_GGUF_QWEN35"), gguf("DSTOK_GGUF_QWEN4")] {
        let g = read_gguf_tokenizer(&path);
        let mut seen = std::collections::HashSet::new();
        for m in &g.merges {
            assert!(seen.insert(m.as_str()), "merge {m:?} listed twice in {path}");
        }
        let tok = g.tokenizer();
        let all: Vec<char> = (0..=0x10FFFFu32).filter_map(char::from_u32).collect();
        let mut x = 11u64;
        for chunk in all.chunks(1500) {
            let mut cs = chunk.to_vec();
            for i in (1..cs.len()).rev() {
                let j = lcg(&mut x) as usize % (i + 1);
                cs.swap(i, j);
            }
            let s: String = cs.into_iter().collect();
            assert_eq!(pieces(PreTokenizer::Qwen35, &s).concat(), s);
            assert_eq!(tok.decode(&tok.encode(&s, true)).unwrap(), s.as_bytes());
        }
    }
}
