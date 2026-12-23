//! Speed and complexity checks on the DeepSeek vocabulary (the shipped fixture). The rate is printed
//! (`cargo test -p ds-tok --release -- --nocapture perf`). The assertion is "well under a second per MB" in
//! optimised builds and a loose ten-second bound in the unoptimised-assertions test profile.

mod common;

use common::*;
use std::time::Instant;

fn limit_s_per_mb() -> f64 {
    if cfg!(debug_assertions) {
        10.0
    } else {
        1.0
    }
}

fn measure(tok: &ds_tok::Tokenizer, name: &str, text: &str) -> f64 {
    let t0 = Instant::now();
    let ids = tok.encode(text, false);
    let dt = t0.elapsed().as_secs_f64();
    let mb = text.len() as f64 / 1e6;
    println!("perf {name:<22} {:>8.2} MB in {:>7.3} s = {:>7.1} MB/s, {} ids", mb, dt, mb / dt, ids.len());
    // the ids must still decode to the text
    assert_eq!(tok.decode(&ids).unwrap(), text.as_bytes());
    dt / mb
}

/// 1 MB of mixed English / Chinese / code encodes in well under a second.
#[test]
fn perf_mixed_text_one_mb() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let text = mixed_text(1_000_000);
    let s_per_mb = measure(&tok, "mixed 1 MB", &text);
    assert!(s_per_mb < limit_s_per_mb(), "{s_per_mb} s/MB");
}

/// Worst cases for a merge loop: one huge piece (no pre-token boundary) must not be quadratic.
#[test]
fn perf_no_quadratic_behaviour_on_single_huge_pieces() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let cases: Vec<(&str, String)> = vec![
        ("letters a x 1 MB", "a".repeat(1_000_000)),
        ("abab.. 1 MB", "ab".repeat(500_000)),
        ("Han run 1 MB", "你好世界".repeat(83_334)),
        ("spaces 1 MB", " ".repeat(1_000_000)),
        ("newlines 1 MB", "\n".repeat(1_000_000)),
        ("digits 1 MB", "1234567890".repeat(100_000)),
        ("punct 1 MB", "!?.,;:".repeat(166_667)),
    ];
    for (name, text) in &cases {
        let s_per_mb = measure(&tok, name, text);
        assert!(s_per_mb < limit_s_per_mb() * 2.0, "{name}: {s_per_mb} s/MB");
    }
}

/// Doubling the input of a single piece roughly doubles the time (a quadratic loop would quadruple it).
#[test]
fn perf_scaling_is_near_linear() {
    let tok = load_dstk("ds.dstk").tokenizer();
    let time = |n: usize| {
        let text = "x".repeat(n);
        let best = (0..3)
            .map(|_| {
                let t0 = Instant::now();
                std::hint::black_box(tok.encode(&text, false));
                t0.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        best
    };
    let t1 = time(200_000);
    let t2 = time(800_000);
    println!("perf scaling: 200k chars {t1:.4} s, 800k chars {t2:.4} s, ratio {:.2} (4.0 = linear, 16 = quadratic)", t2 / t1);
    assert!(t2 / t1 < 9.0, "ratio {}", t2 / t1);
}

/// Loading the vocabulary (129,280 tokens, 127,741 merges) takes well under a few seconds.
#[test]
fn perf_construction() {
    let v = load_dstk("ds.dstk");
    let t0 = Instant::now();
    let tok = v.tokenizer();
    let dt = t0.elapsed().as_secs_f64();
    println!("perf construct DeepSeek tokenizer: {dt:.3} s ({} tokens, {} merges)", tok.vocab_size(), tok.merge_count());
    assert!(dt < 5.0);
}
