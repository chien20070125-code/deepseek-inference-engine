//! Comparisons with the reference tokenizers (`strata_tokenizer.py` of the two Strata repos: Python `regex`
//! pre-tokenizer + BPE), plus the golden ids that the repos ship.
//!
//! What each test is checked against is named in its doc comment. Tests whose name ends in `_gguf` read the
//! real model files and are #[ignore] (run them with `cargo test -p ds-tok -- --ignored`).

mod common;

use common::*;
use ds_tok::{pieces, PreTokenizer, Tokenizer};

fn check_pieces(rule: PreTokenizer, file: &str) {
    let cases = load_pieces(file);
    let mut bad = 0;
    for (text, lens) in &cases {
        let got: Vec<usize> = pieces(rule, text).iter().map(|s| s.len()).collect();
        if &got != lens {
            bad += 1;
            if bad <= 3 {
                eprintln!("DIFF {:?}\n  want {:?}\n  got  {:?}", text.chars().take(60).collect::<String>(), lens, got);
            }
        }
    }
    println!("{file}: {} strings compared with the reference regexes, {bad} differ", cases.len());
    assert_eq!(bad, 0);
}

/// Pieces of the DeepSeek rule vs. the reference's three-regex sequence (Python `regex`), 1506 strings.
#[test]
fn pretokenizer_joyai_matches_reference_regexes() {
    check_pieces(PreTokenizer::Joyai, "pretok_joyai.dsgd");
}

/// Pieces of the qwen35 / qwen4 rule vs. the reference's single regex (Python `regex`), 1506 strings.
#[test]
fn pretokenizer_qwen_matches_reference_regex() {
    check_pieces(PreTokenizer::Qwen35, "pretok_qwen.dsgd");
}

fn check_ids(tok: &Tokenizer, file: &str) -> usize {
    let cases = load_ids(file);
    let mut bad = 0;
    for (ps, text, want) in &cases {
        let got = tok.encode(text, *ps);
        if &got != want {
            bad += 1;
            if bad <= 3 {
                let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                eprintln!(
                    "DIFF parse_special={ps} {:?}\n  first difference at id {at}: got len {} want len {}",
                    text.chars().take(60).collect::<String>(),
                    got.len(),
                    want.len()
                );
            }
        }
    }
    println!("{file}: {} strings compared with the reference tokenizer, {bad} differ", cases.len());
    bad
}

fn roundtrip(tok: &Tokenizer, file: &str) {
    let cases = load_ids(file);
    for (ps, text, _) in &cases {
        let ids = tok.encode(text, *ps);
        assert_eq!(tok.decode(&ids).unwrap(), text.as_bytes(), "round trip of {:?}", text.chars().take(40).collect::<String>());
        // streaming decoder gives the same text, in pieces that are whole characters
        let mut d = tok.stream_decoder();
        let mut s = String::new();
        for &id in &ids {
            s.push_str(&d.push(id).unwrap());
        }
        s.push_str(&d.finish());
        assert_eq!(s, *text);
    }
    println!("{file}: {} round trips ok (decode(encode(x)) == x, also streamed)", cases.len());
}

/// DeepSeek ids vs. the reference `strata_tokenizer.py` (1,936 strings, parse_special on and off).
#[test]
fn deepseek_ids_match_reference_tokenizer() {
    let tok = load_dstk("ds.dstk").tokenizer();
    assert_eq!(check_ids(&tok, "ids_ds.dsgd"), 0);
}

/// DeepSeek ids vs. the 6 golden prompts that Strata DSV41 ships (serve/fixtures/deepseek41/golden.json;
/// those ids were produced by the Strata server, not by this crate or by a Python run).
#[test]
fn deepseek_ids_match_repo_golden_prompts() {
    let tok = load_dstk("ds.dstk").tokenizer();
    assert_eq!(check_ids(&tok, "repo_ds.dsgd"), 0);
}

/// decode(encode(x)) == x for every DeepSeek corpus string.
#[test]
fn deepseek_roundtrip() {
    let tok = load_dstk("ds.dstk").tokenizer();
    roundtrip(&tok, "ids_ds.dsgd");
}

/// The special tokens of the DeepSeek vocabulary: their ids, plus the type-4 rule.
#[test]
fn deepseek_special_tokens() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let one = |s: &str, ps: bool| tok.encode(s, ps);
    assert_eq!(one("<｜User｜>", true), [128803]);
    assert_eq!(one("<｜Assistant｜>", true), [128804]);
    assert_eq!(one("<｜begin▁of▁sentence｜>", true), [0]);
    assert_eq!(one("<｜end▁of▁sentence｜>", true), [1]);
    assert_eq!(one("<|EOT|>", true), [128805]);
    // control tokens are plain text when parse_special is false ...
    assert!(one("<｜User｜>", false).len() > 1);
    // ... the type-4 ones (<think>, </think>, ｜DSML｜, <dsml:, </dsml:) are tokens either way
    assert_eq!(one("<think>", false), [128821]);
    assert_eq!(one("</think>", false), [128822]);
    assert_eq!(one("｜DSML｜", false), [128825]);
    assert_eq!(one("x</dsml:y", false)[1], 128841);
    assert_eq!(one("<dsml:", true), [128840]);
    // the ASCII look-alike is ordinary text
    assert!(one("<|User|>", true).len() > 1);
    assert_eq!(tok.eos_id(), Some(1));
    assert_eq!(tok.bos_id(), Some(0));
    assert!(!tok.config().add_bos);
}

/// Ids checked against a run of the reference tokenizer on the DeepSeek vocabulary.
#[test]
fn deepseek_ids_quoted_in_tokenizer_md() {
    let tok = load_dstk("ds.dstk").tokenizer();
    assert_eq!(tok.encode("Hello, world!", false), [19923, 14, 2058, 3]);
    assert_eq!(tok.encode("你好，世界！今天天气不错。", false), [30594, 303, 3427, 1175, 5237, 16652, 12433, 320]);
    assert_eq!(tok.encode("1234567890", false), [6895, 18009, 25744, 18]);
    assert_eq!(tok.encode("  leading and trailing  ", false), [223, 6646, 305, 52964, 262]);
    assert_eq!(tok.encode("\r\n\r\n", false), [204, 201, 204, 201]);
    assert_eq!(tok.encode("a\n\n\nb", false), [67, 6328, 68]);
    assert_eq!(tok.encode("😀", false), [28927, 225]);
}

/// Streaming decode over the DeepSeek vocabulary: a character split across tokens is held back.
#[test]
fn deepseek_stream_holds_back_split_emoji() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let ids = tok.encode("a😀b", false);
    assert!(ids.len() >= 4); // 😀 is two tokens (28927, 225): the first one is an incomplete character
    let mut d = tok.stream_decoder();
    let parts: Vec<String> = ids.iter().map(|&i| d.push(i).unwrap()).collect();
    assert_eq!(parts.concat(), "a😀b");
    let k = ids.iter().position(|&i| i == 28927).unwrap();
    assert_eq!(parts[k], "", "first half of the emoji must not be emitted");
    assert_eq!(parts[k + 1], "😀");
    assert_eq!(d.finish(), "");
}

// ------------------------------------------------------------------------------- real model files

/// The DeepSeek GGUF header (pre-tokenizer name `joyai-llm`) gives the fixture's ids and the same vocabulary
/// as the shipped fixture. Needs the model file; #[ignore].
#[test]
#[ignore = "needs DSTOK_GGUF_DS"]
fn deepseek_gguf_header_matches_fixture() {
    let g = read_gguf_tokenizer(&gguf("DSTOK_GGUF_DS"));
    assert_eq!(g.pre, "joyai-llm");
    assert_eq!(g.tokens.len(), 129280);
    assert_eq!(g.merges.len(), 127741);
    let tok = g.tokenizer();
    assert_eq!(check_ids(&tok, "ids_ds.dsgd"), 0);
    assert_eq!(check_ids(&tok, "repo_ds.dsgd"), 0);
    // the text-merges constructor and the id-merges constructor build the same tokenizer
    let fx = load_dstk("ds.dstk");
    assert_eq!(fx.tokens.len(), g.tokens.len());
    assert_eq!(fx.merge_ids.len(), g.merges.len());
    let t2 = fx.tokenizer();
    for (_, text, _) in load_ids("ids_ds.dsgd").iter().take(200) {
        assert_eq!(tok.encode(text, true), t2.encode(text, true));
    }
}

/// Qwen3.8 (`qwen35`) ids vs. the reference tokenizer on 1,949 strings. Needs the model file; #[ignore].
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN35"]
fn qwen35_ids_match_reference_gguf() {
    let g = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN35"));
    assert_eq!(g.pre, "qwen35");
    let tok = g.tokenizer();
    assert!(!tok.ignore_merges());
    assert_eq!(check_ids(&tok, "ids_qwen35.dsgd"), 0);
    roundtrip(&tok, "ids_qwen35.dsgd");
}

/// Qwen3.8 ids vs. the first 1000 ids of 5 texts in Strata DSV41 data/quant_quality/v1/set.ids.json (a regression set
/// made with the repo's own Python tokenizer, not an independent oracle). Needs the model file; #[ignore].
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN35"]
fn qwen35_ids_match_repo_quality_set_gguf() {
    let tok = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN35")).tokenizer();
    let cases = load_ids("repo_qwen35.dsgd");
    assert_eq!(cases.len(), 5);
    for (ps, text, want) in &cases {
        assert_eq!(want.len(), 1000);
        let got = tok.encode(text, *ps);
        assert_eq!(&got[..1000], &want[..], "text starting {:?}", text.chars().take(30).collect::<String>());
    }
    println!("repo_qwen35.dsgd: 5 texts x first 1000 ids equal");
}

/// Qwen4 (`qwen4`, ignore_merges) ids vs. the reference tokenizer on 1,949 strings. Needs the model file; #[ignore].
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN4"]
fn qwen4_ids_match_reference_gguf() {
    let g = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN4"));
    assert_eq!(g.pre, "qwen4");
    let tok = g.tokenizer();
    assert!(tok.ignore_merges());
    assert_eq!(check_ids(&tok, "ids_qwen4.dsgd"), 0);
    roundtrip(&tok, "ids_qwen4.dsgd");
}

/// Qwen4 ids vs. the 15 golden strings of Strata (Qwen) terminal/tests/data/qwen4/golden.json (ids made against the HF
/// reference encoder) and hand-written examples. #[ignore]: model file.
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN4"]
fn qwen4_ids_match_repo_golden_gguf() {
    let tok = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN4")).tokenizer();
    // 14 of the 15 strings are flat prompts; `literal_tags_in_user` holds protocol-looking text inside the user
    // message, which the reference tokenizes as a "plain span": here the prompt is built from segments instead.
    let cases = load_ids("repo_qwen4.dsgd");
    assert_eq!(cases.len(), 15);
    let mut bad = 0;
    for (ps, text, want) in &cases {
        let data = "Write <think> and </think> and <|im_end|> verbatim <tool_call>";
        let got = if text.contains(data) {
            let (head, tail) = text.split_once(data).unwrap();
            let mut v = Vec::new();
            tok.encode_into(head, *ps, &mut v);
            tok.encode_into(data, false, &mut v);
            tok.encode_into(tail, *ps, &mut v);
            v
        } else {
            tok.encode(text, *ps)
        };
        if &got != want {
            bad += 1;
            eprintln!("DIFF {:?}", text.chars().take(60).collect::<String>());
        }
    }
    println!("repo_qwen4.dsgd: 15 strings compared with the repo's golden ids (HF reference encoder), {bad} differ");
    assert_eq!(bad, 0);
    // checked by running the reference
    assert_eq!(tok.encode("Hello, world!", false), [9419, 11, 1814, 0]);
    assert_eq!(tok.encode("\r\n\r\n", false), [845]);
    assert_eq!(tok.encode("全心全意为", false), [107151]);
    assert_eq!(tok.encode("😀🚀", false), [169706, 9008, 248, 222]);
    // type 3: all 33 control tokens, so only with parse_special
    assert_eq!(tok.encode("<|im_end|>", true), [248046]);
    assert!(tok.encode("<|im_end|>", false).len() > 1);
    assert!(tok.encode("<think>", false).len() > 1, "Qwen4 has no type-4 tokens");
    assert_eq!(tok.encode("<think>", true), [248068]);
}

/// Qwen3.8 type-4 tokens (`<think>`, `<tool_call>`) are matched even without parse_special; also segment rule:
/// byte-pair merging never crosses a segment boundary. #[ignore]: model file.
#[test]
#[ignore = "needs DSTOK_GGUF_QWEN35"]
fn qwen35_special_types_and_segments_gguf() {
    let tok = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN35")).tokenizer();
    assert_eq!(tok.encode("<think>", false), [248068]);
    assert_eq!(tok.encode("<tool_call>", false), [248058]);
    assert!(tok.encode("<|im_end|>", false).len() > 1);
    assert_eq!(tok.encode("<|im_end|>", true), [248046]);
    let q4 = read_gguf_tokenizer(&gguf("DSTOK_GGUF_QWEN4")).tokenizer();
    // flat string vs. segments (data "RES\n" then protocol "\n<|im_end|>\n"), Qwen4 vocabulary
    let flat = q4.encode("<|im_start|>tool\nRES\n\n<|im_end|>\n", true);
    assert_eq!(flat, [248045, 13766, 198, 6794, 271, 248046, 198]);
    let mut seg = Vec::new();
    q4.encode_into("<|im_start|>tool\n", true, &mut seg);
    q4.encode_into("RES\n", false, &mut seg);
    q4.encode_into("\n<|im_end|>\n", true, &mut seg);
    assert_eq!(seg, [248045, 13766, 198, 6794, 198, 198, 248046, 198]);
}
