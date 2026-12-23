//! Unit tests. Expected values are hand-computed closed forms (written out in
//! each test) unless a test says otherwise; no test depends on external data.

use crate::rng::Xoshiro256StarStar;
use crate::{argmax, SampleError, Sampler, SamplerConfig};

fn top(logits: &[f32], cfg: SamplerConfig, history: &[u32], n: usize) -> Vec<(u32, f32)> {
    let mut s = Sampler::new(cfg).unwrap();
    let mut out = Vec::new();
    s.top_n(logits, history, n, &mut out).unwrap();
    out
}

fn assert_close(a: f32, b: f64, tol: f64) {
    assert!(
        (a as f64 - b).abs() <= tol,
        "got {a}, expected {b}, tolerance {tol}"
    );
}

/// Probabilities used by several tests: 0.5, 0.3, 0.15, 0.05 as logits ln(p).
fn four_probs_logits() -> Vec<f32> {
    [0.5f64, 0.3, 0.15, 0.05].iter().map(|p| p.ln() as f32).collect()
}

// ---- argmax -------------------------------------------------------------

#[test]
fn argmax_ties_go_to_lowest_index() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
}

#[test]
fn argmax_skips_nan_and_reports_none_without_candidates() {
    assert_eq!(argmax(&[f32::NAN, 0.0, f32::NAN]), Some(1));
    assert_eq!(argmax(&[f32::NAN, f32::NAN]), None);
    assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), None);
    assert_eq!(argmax(&[]), None);
    assert_eq!(argmax(&[f32::INFINITY, 5.0, f32::INFINITY]), Some(0));
}

// ---- configuration errors -------------------------------------------------

#[test]
fn malformed_configs_are_rejected() {
    let bad: Vec<SamplerConfig> = vec![
        SamplerConfig { temperature: -0.1, ..Default::default() },
        SamplerConfig { temperature: f32::NAN, ..Default::default() },
        SamplerConfig { temperature: f32::INFINITY, ..Default::default() },
        SamplerConfig { top_p: 0.0, ..Default::default() },
        SamplerConfig { top_p: 1.5, ..Default::default() },
        SamplerConfig { top_p: f32::NAN, ..Default::default() },
        SamplerConfig { min_p: -0.5, ..Default::default() },
        SamplerConfig { min_p: 1.5, ..Default::default() },
        SamplerConfig { repeat_penalty: 0.0, ..Default::default() },
        SamplerConfig { repeat_penalty: f32::NAN, ..Default::default() },
        SamplerConfig { frequency_penalty: f32::INFINITY, ..Default::default() },
        SamplerConfig { presence_penalty: f32::NAN, ..Default::default() },
        SamplerConfig { logit_bias: vec![(0, f32::NAN)], ..Default::default() },
        SamplerConfig { logit_bias: vec![(0, f32::INFINITY)], ..Default::default() },
    ];
    for cfg in bad {
        assert!(
            matches!(Sampler::new(cfg), Err(SampleError::InvalidConfig(_))),
            "config should be rejected"
        );
    }
    // -inf bias is allowed (it bans a token); top_p = 1 and min_p = 1 are allowed.
    assert!(Sampler::new(SamplerConfig { logit_bias: vec![(0, f32::NEG_INFINITY)], ..Default::default() }).is_ok());
    assert!(Sampler::new(SamplerConfig { top_p: 1.0, min_p: 1.0, ..Default::default() }).is_ok());
}

#[test]
fn empty_logits_and_bad_bias_id_return_errors() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    assert_eq!(s.sample(&[], &[]), Err(SampleError::EmptyLogits));
    let mut s = Sampler::new(SamplerConfig {
        logit_bias: vec![(3, 1.0)],
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        s.sample(&[0.0, 0.0, 0.0], &[]),
        Err(SampleError::BiasOutOfRange { token: 3, vocab: 3 })
    );
}

#[test]
fn all_nan_or_neg_inf_logits_return_no_candidates() {
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    assert_eq!(s.sample(&[f32::NAN, f32::NEG_INFINITY], &[]), Err(SampleError::NoCandidates));
    let mut s = Sampler::new(SamplerConfig::greedy()).unwrap();
    assert_eq!(s.sample(&[f32::NAN], &[]), Err(SampleError::NoCandidates));
}

// ---- greedy, temperature 0, top-k 1 --------------------------------------

#[test]
fn temperature_zero_is_greedy_with_probability_one() {
    let logits = [0.1f32, 2.0, 1.5];
    let mut s = Sampler::new(SamplerConfig::greedy()).unwrap();
    for _ in 0..10 {
        let r = s.sample(&logits, &[]).unwrap();
        assert_eq!(r.id, 1);
        assert_eq!(r.prob, 1.0);
    }
    assert_eq!(top(&logits, SamplerConfig::greedy(), &[], 5), vec![(1, 1.0)]);
}

#[test]
fn top_k_one_equals_greedy_for_any_seed() {
    let mut rng = Xoshiro256StarStar::new(99);
    for trial in 0..200u64 {
        let logits: Vec<f32> = (0..50).map(|_| (rng.next_f64() as f32) * 10.0 - 5.0).collect();
        let want = argmax(&logits).unwrap() as u32;
        let mut s = Sampler::new(SamplerConfig {
            top_k: 1,
            temperature: 1.3,
            seed: trial,
            ..Default::default()
        })
        .unwrap();
        let r = s.sample(&logits, &[]).unwrap();
        assert_eq!(r.id, want);
        assert_eq!(r.prob, 1.0);
    }
}

// ---- temperature, bias, penalties (closed-form values) ---------------------

#[test]
fn temperature_scales_logits() {
    // logits [0, ln 2], T = 0.5 -> scaled [0, 2 ln 2] -> weights [1, 4] -> probs [0.2, 0.8].
    let logits = [0.0f32, 2f32.ln()];
    let out = top(&logits, SamplerConfig { temperature: 0.5, ..Default::default() }, &[], 2);
    assert_eq!(out[0].0, 1);
    assert_close(out[0].1, 0.8, 1e-6);
    assert_close(out[1].1, 0.2, 1e-6);
}

#[test]
fn logit_bias_adds_to_logits() {
    // Uniform logits, bias ln 3 on token 1 -> weights [1, 3] -> probs [0.25, 0.75].
    let out = top(
        &[0.0, 0.0],
        SamplerConfig { logit_bias: vec![(1, 3f32.ln())], ..Default::default() },
        &[],
        2,
    );
    assert_eq!(out[0].0, 1);
    assert_close(out[0].1, 0.75, 1e-6);
    assert_close(out[1].1, 0.25, 1e-6);
}

#[test]
fn negative_infinity_bias_bans_a_token() {
    let out = top(
        &[0.0, 0.0, 0.0],
        SamplerConfig { logit_bias: vec![(0, f32::NEG_INFINITY)], ..Default::default() },
        &[],
        3,
    );
    assert_eq!(out.len(), 2);
    assert!(out.iter().all(|&(id, _)| id != 0));
    assert_close(out[0].1, 0.5, 1e-6);
}

#[test]
fn repetition_penalty_divides_positive_and_multiplies_negative() {
    // logits [2, -1, 1], history {0, 1}, repeat 2 -> [1, -2, 1].
    // weights exp(l) : [e, e^-2, e], total 2e + e^-2.
    let e = std::f64::consts::E;
    let z = 2.0 * e + (-2.0f64).exp();
    let out = top(
        &[2.0, -1.0, 1.0],
        SamplerConfig { repeat_penalty: 2.0, ..Default::default() },
        &[0, 1],
        3,
    );
    let get = |id: u32| out.iter().find(|p| p.0 == id).unwrap().1;
    assert_close(get(0), e / z, 1e-6);
    assert_close(get(1), (-2.0f64).exp() / z, 1e-6);
    assert_close(get(2), e / z, 1e-6);
}

#[test]
fn frequency_and_presence_penalties_are_subtracted() {
    // logits [1,1,1], history {0,0,2}, freq 0.5, presence 0.25.
    // token 0: count 2 -> 1 - 2*0.5 - 0.25 = -0.25; token 1: 1; token 2: count 1 -> 1 - 0.5 - 0.25 = 0.25.
    let z = (-0.25f64).exp() + 1f64.exp() + 0.25f64.exp();
    let out = top(
        &[1.0, 1.0, 1.0],
        SamplerConfig { frequency_penalty: 0.5, presence_penalty: 0.25, ..Default::default() },
        &[0, 0, 2],
        3,
    );
    let get = |id: u32| out.iter().find(|p| p.0 == id).unwrap().1;
    assert_close(get(0), (-0.25f64).exp() / z, 1e-6);
    assert_close(get(1), 1f64.exp() / z, 1e-6);
    assert_close(get(2), 0.25f64.exp() / z, 1e-6);
}

#[test]
fn penalty_window_limits_history_lookback() {
    // Six tokens at logit 1; history [0, 5, 5, 5], window 1 -> only the last
    // token (5) counts. Its logit becomes 1 - 1 * 1 = 0; the other five stay 1.
    // weights: five tokens at e, token 5 at 1 -> p5 = 1 / (5e + 1).
    let logits = [1.0f32; 6];
    let e = std::f64::consts::E;
    let out = top(
        &logits,
        SamplerConfig { frequency_penalty: 1.0, penalty_window: 1, ..Default::default() },
        &[0, 5, 5, 5],
        6,
    );
    let p5 = out.iter().find(|p| p.0 == 5).unwrap().1;
    assert_close(p5, 1.0 / (5.0 * e + 1.0), 1e-6);
    // Window 0 (whole history): token 0 has count 1 (logit 0), token 5 has
    // count 3 (logit -2), tokens 1..4 stay at e. p5 = e^-2 / (4e + 1 + e^-2).
    let out_all = top(
        &logits,
        SamplerConfig { frequency_penalty: 1.0, ..Default::default() },
        &[0, 5, 5, 5],
        6,
    );
    let p5_all = out_all.iter().find(|p| p.0 == 5).unwrap().1;
    assert_close(p5_all, (-2.0f64).exp() / (4.0 * e + 1.0 + (-2.0f64).exp()), 1e-6);
}

#[test]
fn history_ids_outside_vocab_are_ignored() {
    let out = top(
        &[0.0, 0.0],
        SamplerConfig { frequency_penalty: 1.0, ..Default::default() },
        &[7, 100_000],
        2,
    );
    assert_close(out[0].1, 0.5, 1e-6);
}

// ---- top-k, top-p, min-p (closed-form) ----------------------------------

#[test]
fn top_k_keeps_the_k_largest_and_renormalises() {
    // logits 1..5, k = 2 -> kept 5 and 4 with weights e^5 and e^4.
    // probs: 1 / (1 + e^-1) and e^-1 / (1 + e^-1).
    let out = top(
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        SamplerConfig { top_k: 2, ..Default::default() },
        &[],
        5,
    );
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].0, 4);
    assert_eq!(out[1].0, 3);
    let p = 1.0 / (1.0 + (-1.0f64).exp());
    assert_close(out[0].1, p, 1e-6);
    assert_close(out[1].1, 1.0 - p, 1e-6);
}

#[test]
fn top_p_keeps_smallest_nucleus() {
    // probs [0.5, 0.3, 0.15, 0.05]. top_p 0.75: cumulative 0.5, 0.8 -> keep 2,
    // renormalised 0.5/0.8 = 0.625 and 0.3/0.8 = 0.375.
    let logits = four_probs_logits();
    let out = top(&logits, SamplerConfig { top_p: 0.75, ..Default::default() }, &[], 4);
    assert_eq!(out.len(), 2);
    assert_close(out[0].1, 0.625, 1e-6);
    assert_close(out[1].1, 0.375, 1e-6);
    // top_p 0.4: the first token alone (0.5 >= 0.4) -> probability 1.
    let out = top(&logits, SamplerConfig { top_p: 0.4, ..Default::default() }, &[], 4);
    assert_eq!(out, vec![(0, 1.0)]);
}

#[test]
fn top_p_over_many_tokens_uses_growing_prefix() {
    // 1000 equal logits, top_p 0.5 -> exactly 500 tokens kept, each 1/500 = 0.002.
    let logits = vec![0.0f32; 1000];
    let out = top(&logits, SamplerConfig { top_p: 0.5, ..Default::default() }, &[], 1000);
    assert_eq!(out.len(), 500);
    for &(_, p) in &out {
        assert_close(p, 0.002, 1e-7);
    }
}

#[test]
fn min_p_keeps_tokens_above_fraction_of_max() {
    let logits = four_probs_logits();
    // min_p 0.4: threshold 0.4 * 0.5 = 0.2 -> keep 0.5, 0.3 -> 0.625, 0.375.
    let out = top(&logits, SamplerConfig { min_p: 0.4, ..Default::default() }, &[], 4);
    assert_eq!(out.len(), 2);
    assert_close(out[0].1, 0.625, 1e-6);
    // min_p 0.2: threshold 0.1 -> keep 0.5, 0.3, 0.15 -> divide by 0.95.
    let out = top(&logits, SamplerConfig { min_p: 0.2, ..Default::default() }, &[], 4);
    assert_eq!(out.len(), 3);
    assert_close(out[0].1, 0.5 / 0.95, 1e-6);
    assert_close(out[2].1, 0.15 / 0.95, 1e-6);
    // min_p 1.0 keeps only the maximum.
    let out = top(&logits, SamplerConfig { min_p: 1.0, ..Default::default() }, &[], 4);
    assert_eq!(out, vec![(0, 1.0)]);
}

#[test]
fn chain_order_top_k_then_top_p() {
    // top_k 3 -> weights 0.5, 0.3, 0.15 (sum 0.95); renormalised 0.526, 0.316, 0.158.
    // top_p 0.75 on that set: cumulative 0.526, 0.842 -> keep 2 -> 0.625, 0.375.
    let logits = four_probs_logits();
    let cfg = SamplerConfig { top_k: 3, top_p: 0.75, ..Default::default() };
    let out = top(&logits, cfg, &[], 4);
    assert_eq!(out.len(), 2);
    assert_close(out[0].1, 0.625, 1e-6);
}

#[test]
fn nan_and_inf_logits_do_not_panic() {
    // NaN is never chosen; +inf becomes f32::MAX and dominates; the 1.0 gets weight 0.
    let logits = [f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY];
    let out = top(&logits, SamplerConfig::default(), &[], 4);
    assert_eq!(out, vec![(2, 1.0)]);
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    assert_eq!(s.sample(&logits, &[]).unwrap(), crate::Sampled { id: 2, prob: 1.0 });
    // Every logit finite except NaN: still works.
    let r = s.sample(&[f32::NAN, 0.0], &[]).unwrap();
    assert_eq!(r.id, 1);
}

#[test]
fn draw_is_reproducible_with_seed() {
    let logits: Vec<f32> = (0..300).map(|i| ((i * 37 % 101) as f32) * 0.05).collect();
    let cfg = SamplerConfig { temperature: 0.9, top_k: 40, top_p: 0.95, seed: 1234, ..Default::default() };
    let mut a = Sampler::new(cfg.clone()).unwrap();
    let mut b = Sampler::new(cfg.clone()).unwrap();
    let mut other = Sampler::new(SamplerConfig { seed: 1235, ..cfg.clone() }).unwrap();
    let mut seq_a = Vec::new();
    let mut seq_b = Vec::new();
    let mut seq_c = Vec::new();
    for _ in 0..1000 {
        seq_a.push(a.sample(&logits, &[]).unwrap());
        seq_b.push(b.sample(&logits, &[]).unwrap());
        seq_c.push(other.sample(&logits, &[]).unwrap());
    }
    assert_eq!(seq_a, seq_b);
    assert_ne!(seq_a, seq_c);
    // reseed restarts the stream.
    a.reseed(1234);
    let again: Vec<_> = (0..1000).map(|_| a.sample(&logits, &[]).unwrap()).collect();
    assert_eq!(again, seq_a);
}

#[test]
fn sampled_prob_matches_final_distribution() {
    let logits = four_probs_logits();
    let cfg = SamplerConfig { top_k: 3, ..Default::default() };
    let dist = top(&logits, cfg.clone(), &[], 4);
    let mut s = Sampler::new(cfg).unwrap();
    for _ in 0..200 {
        let r = s.sample(&logits, &[]).unwrap();
        let want = dist.iter().find(|p| p.0 == r.id).unwrap().1;
        assert_eq!(r.prob, want);
    }
}

#[test]
fn empirical_distribution_of_200k_draws_matches_exact() {
    // 5 tokens, exact probabilities p, drawn 200,000 times with a fixed seed.
    // Check: |empirical - exact| <= 0.01 (absolute, one percentage point) per token.
    let p = [0.4f64, 0.25, 0.2, 0.1, 0.05];
    let logits: Vec<f32> = p.iter().map(|x| x.ln() as f32).collect();
    let mut s = Sampler::new(SamplerConfig { seed: 2026, ..Default::default() }).unwrap();
    let n = 200_000usize;
    let mut counts = [0usize; 5];
    for _ in 0..n {
        counts[s.sample(&logits, &[]).unwrap().id as usize] += 1;
    }
    for i in 0..5 {
        let freq = counts[i] as f64 / n as f64;
        assert!(
            (freq - p[i]).abs() <= 0.01,
            "token {i}: empirical {freq}, exact {}",
            p[i]
        );
    }
}

#[test]
fn empirical_distribution_with_top_k_matches_renormalised() {
    // top_k 3 keeps 0.4, 0.25, 0.2 -> renormalised by 0.85.
    let p = [0.4f64, 0.25, 0.2, 0.1, 0.05];
    let logits: Vec<f32> = p.iter().map(|x| x.ln() as f32).collect();
    let mut s = Sampler::new(SamplerConfig { top_k: 3, seed: 7, ..Default::default() }).unwrap();
    let n = 200_000usize;
    let mut counts = [0usize; 5];
    for _ in 0..n {
        counts[s.sample(&logits, &[]).unwrap().id as usize] += 1;
    }
    let kept = [0.4 / 0.85, 0.25 / 0.85, 0.2 / 0.85, 0.0, 0.0];
    for i in 0..5 {
        let freq = counts[i] as f64 / n as f64;
        assert!((freq - kept[i]).abs() <= 0.01, "token {i}: {freq} vs {}", kept[i]);
    }
}

#[test]
fn large_vocab_top_n_finds_the_spike() {
    let vocab = 250_000usize;
    let mut logits = vec![0.0f32; vocab];
    logits[249_999] = 30.0;
    logits[12] = 5.0;
    let out = top(&logits, SamplerConfig { top_k: 5, ..Default::default() }, &[], 5);
    assert_eq!(out[0].0, 249_999);
    assert_eq!(out[1].0, 12);
    assert_eq!(out.len(), 5);
}

#[test]
fn top_n_does_not_advance_the_stream() {
    let logits = [0.0f32, 0.0, 0.0];
    let mut a = Sampler::new(SamplerConfig { seed: 5, ..Default::default() }).unwrap();
    let mut b = Sampler::new(SamplerConfig { seed: 5, ..Default::default() }).unwrap();
    let mut out = Vec::new();
    a.top_n(&logits, &[], 3, &mut out).unwrap();
    assert_eq!(a.sample(&logits, &[]).unwrap(), b.sample(&logits, &[]).unwrap());
}

#[test]
#[ignore = "timing benchmark: run with --release --nocapture"]
fn benchmark_250k_vocab_time_per_call() {
    const V: usize = 250_000;
    let mut rng = Xoshiro256StarStar::new(7);
    let logits: Vec<f32> = (0..V).map(|_| (rng.next_f64() as f32) * 20.0 - 10.0).collect();
    let history: Vec<u32> = (0..1000).map(|i| ((i * 7919) % V) as u32).collect();
    let configs = [
        (
            "chat: top_k 40, top_p 0.9, min_p 0.05, T 0.8, rep 1.1",
            SamplerConfig {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
                repeat_penalty: 1.1,
                penalty_window: 256,
                seed: 1,
                ..Default::default()
            },
        ),
        (
            "nucleus only: top_p 0.95, T 1.0 (no top_k)",
            SamplerConfig { top_p: 0.95, seed: 2, ..Default::default() },
        ),
    ];
    for (name, cfg) in configs {
        let mut s = Sampler::new(cfg).unwrap();
        let mut last = s.sample(&logits, &history).unwrap();
        let iters = 20u32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            last = s.sample(&logits, &history).unwrap();
            assert!((last.id as usize) < V);
            assert!(last.prob > 0.0 && last.prob <= 1.0);
        }
        let per = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("[ds-sample bench] {name}: {per:.3} ms per call (vocab {V}), last id {}", last.id);
    }
}

// ---- review additions -------------------------------------------------------

#[test]
fn xoshiro_stream_matches_independent_python_implementation() {
    // Reference values computed with a separate straight-from-the-paper Python
    // implementation (SplitMix64 seeding + xoshiro256**), not with this crate.
    let mut g = Xoshiro256StarStar::new(0);
    let want = [
        0x99ec5f36cb75f2b4u64,
        0xbf6e1f784956452a,
        0x1a5f849d4933e6e0,
        0x6aa594f1262d2d2c,
        0xbba5ad4a1f842e59,
    ];
    for w in want {
        assert_eq!(g.next_u64(), w);
    }
    let mut g = Xoshiro256StarStar::new(12345);
    assert_eq!(g.next_u64(), 0xbe6a36374160d49b);
    let mut last = 0;
    for _ in 0..999 {
        last = g.next_u64();
    }
    assert_eq!(last, 0x3cbb8486529694b8); // 1000th output
}

#[test]
fn extreme_temperatures_do_not_produce_nan() {
    let logits = [1.0f32, 3.0, 2.0, f32::MAX, -f32::MAX];
    for t in [f32::MIN_POSITIVE, 1e-45, 1e-30, 1e30, f32::MAX] {
        let mut s = Sampler::new(SamplerConfig { temperature: t, ..Default::default() }).unwrap();
        for _ in 0..20 {
            let r = s.sample(&logits, &[]).unwrap();
            assert!(r.prob.is_finite() && r.prob > 0.0 && r.prob <= 1.0, "T={t}: {r:?}");
        }
    }
    // Tiny temperature behaves as greedy.
    let mut s = Sampler::new(SamplerConfig { temperature: 1e-30, ..Default::default() }).unwrap();
    assert_eq!(s.sample(&[1.0, 3.0, 2.0], &[]).unwrap().id, 1);
}

#[test]
fn flat_huge_vocab_with_top_p_just_below_one_is_valid() {
    // Rounding in the cumulative sum must not leave the nucleus empty or panic.
    let logits = vec![0.5f32; 250_000];
    for top_p in [0.5f32, 0.9, 0.999_999, 1.0] {
        let mut s = Sampler::new(SamplerConfig { top_p, ..Default::default() }).unwrap();
        let r = s.sample(&logits, &[]).unwrap();
        assert!((r.id as usize) < logits.len());
        assert!(r.prob > 0.0 && r.prob <= 1.0);
    }
    // Flat 250k, top_p 0.5: nucleus is half the vocabulary (125,000 tokens).
    let mut s = Sampler::new(SamplerConfig { top_p: 0.5, ..Default::default() }).unwrap();
    let r = s.sample(&logits, &[]).unwrap();
    assert_close(r.prob, 1.0 / 125_000.0, 1e-9);
}

#[test]
fn top_n_edge_sizes_and_output_is_cleared() {
    let logits = four_probs_logits();
    let mut s = Sampler::new(SamplerConfig::default()).unwrap();
    let mut out = vec![(99, 9.0)];
    s.top_n(&logits, &[], 0, &mut out).unwrap();
    assert!(out.is_empty());
    s.top_n(&logits, &[], 100, &mut out).unwrap();
    assert_eq!(out.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    let sum: f64 = out.iter().map(|p| p.1 as f64).sum();
    assert!((sum - 1.0).abs() < 1e-6);
    s.top_n(&logits, &[], 2, &mut out).unwrap();
    assert_eq!(out.len(), 2);
    // Errors leave the previous content unspecified but must not panic.
    assert_eq!(s.top_n(&[], &[], 2, &mut out), Err(SampleError::EmptyLogits));
}

#[test]
fn top_n_ties_order_by_lower_id() {
    let out = top(&[1.0, 1.0, 1.0, 0.0], SamplerConfig::default(), &[], 3);
    assert_eq!(out.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1, 2]);
}

#[test]
fn duplicate_biases_add_and_cannot_revive_nan_tokens() {
    // ids 0,1 equal; bias +ln2 twice on id 1 => weight 4 vs 1.
    let ln2 = std::f64::consts::LN_2 as f32;
    let cfg = SamplerConfig { logit_bias: vec![(1, ln2), (1, ln2)], ..Default::default() };
    let out = top(&[0.0, 0.0], cfg, &[], 2);
    assert_eq!(out[0].0, 1);
    assert_close(out[0].1, 0.8, 1e-6);
    // A NaN logit stays banned even with a large positive bias.
    let cfg = SamplerConfig { logit_bias: vec![(0, 100.0)], ..Default::default() };
    let out = top(&[f32::NAN, 0.0], cfg, &[], 2);
    assert_eq!(out, vec![(1, 1.0)]);
    // f32::MAX plus a positive bias overflows to +inf and is clamped, not NaN.
    let cfg = SamplerConfig { logit_bias: vec![(0, f32::MAX)], ..Default::default() };
    let out = top(&[f32::MAX, 0.0], cfg, &[], 2);
    assert_eq!(out, vec![(0, 1.0)]);
    // -inf bias then +bias on the same id keeps the ban.
    let cfg = SamplerConfig { logit_bias: vec![(0, f32::NEG_INFINITY), (0, 50.0)], ..Default::default() };
    let out = top(&[9.0, 0.0], cfg, &[], 2);
    assert_eq!(out, vec![(1, 1.0)]);
}

#[test]
fn penalty_overflow_excludes_token_without_panic() {
    // -3e38 * 10 overflows to -inf: token excluded, documented behaviour.
    let cfg = SamplerConfig { repeat_penalty: 10.0, ..Default::default() };
    let out = top(&[-3.0e38, 0.0], cfg, &[0], 2);
    assert_eq!(out, vec![(1, 1.0)]);
    // Penalising the only candidate away reports NoCandidates, not a panic.
    let cfg = SamplerConfig { repeat_penalty: 10.0, ..Default::default() };
    let mut s = Sampler::new(cfg).unwrap();
    assert_eq!(s.sample(&[-3.0e38], &[0]), Err(SampleError::NoCandidates));
}

#[test]
fn penalty_window_larger_than_history_and_huge_ids() {
    let cfg = SamplerConfig {
        presence_penalty: 1.0,
        penalty_window: 1_000_000,
        ..Default::default()
    };
    let out = top(&[1.0, 0.0], cfg, &[0, u32::MAX, 7], 2);
    // token 0 gets 1.0 - 1.0 = 0.0, equal to token 1: tie -> 0.5 each, lower id first.
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].0, 0);
    assert_close(out[0].1, 0.5, 1e-6);
}

#[test]
fn greedy_applies_penalties_and_bias_and_ties_go_to_lowest_index() {
    let cfg = SamplerConfig {
        temperature: 0.0,
        presence_penalty: 5.0,
        logit_bias: vec![(2, 1.0)],
        ..Default::default()
    };
    let mut s = Sampler::new(cfg).unwrap();
    // token 1 is penalised from 3 to -2; token 0 = 1, token 2 = 0 + 1 = 1 -> tie -> 0.
    assert_eq!(s.sample(&[1.0, 3.0, 0.0], &[1]).unwrap().id, 0);
}

#[test]
fn min_p_one_keeps_only_maximal_ties_and_top_p_min_p_combine() {
    let out = top(&[2.0, 2.0, 1.0], SamplerConfig { min_p: 1.0, ..Default::default() }, &[], 3);
    assert_eq!(out.len(), 2);
    assert_close(out[0].1, 0.5, 1e-6);
    // top_p 0.9 on 0.5/0.3/0.15/0.05 keeps 3 (cum 0.95); min_p 0.5 then needs p >= 0.25
    // (0.5 * 0.5): keeps 0.5 and 0.3 only -> 0.625, 0.375.
    let cfg = SamplerConfig { top_p: 0.9, min_p: 0.5, ..Default::default() };
    let out = top(&four_probs_logits(), cfg, &[], 4);
    assert_eq!(out.len(), 2);
    assert_close(out[0].1, 0.625, 1e-6);
    assert_close(out[1].1, 0.375, 1e-6);
}

#[test]
fn empirical_distribution_within_five_sigma() {
    // Tighter than the 0.01 absolute check: 5 standard deviations of a binomial.
    let p = [0.4f64, 0.25, 0.2, 0.1, 0.05];
    let logits: Vec<f32> = p.iter().map(|x| x.ln() as f32).collect();
    let mut s = Sampler::new(SamplerConfig { seed: 31337, ..Default::default() }).unwrap();
    let n = 200_000usize;
    let mut counts = [0usize; 5];
    for _ in 0..n {
        counts[s.sample(&logits, &[]).unwrap().id as usize] += 1;
    }
    for i in 0..5 {
        let sigma = (p[i] * (1.0 - p[i]) / n as f64).sqrt();
        let freq = counts[i] as f64 / n as f64;
        assert!((freq - p[i]).abs() <= 5.0 * sigma, "token {i}: {freq} vs {}", p[i]);
    }
}

mod alloc_count {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! { pub static ALLOCS: Cell<usize> = const { Cell::new(0) }; }
    pub struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l)
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            System.realloc(p, l, n)
        }
    }
}

#[global_allocator]
static COUNTING: alloc_count::Counting = alloc_count::Counting;

#[test]
fn no_allocation_per_call_after_first() {
    let mut rng = Xoshiro256StarStar::new(3);
    let logits: Vec<f32> = (0..50_000).map(|_| rng.next_f64() as f32 * 10.0).collect();
    let history: Vec<u32> = (0..500).map(|i| (i * 31 % 50_000) as u32).collect();
    let cfgs = [
        SamplerConfig {
            top_k: 40, top_p: 0.9, min_p: 0.05, repeat_penalty: 1.1,
            frequency_penalty: 0.1, presence_penalty: 0.1,
            logit_bias: vec![(5, 1.0)], ..Default::default()
        },
        SamplerConfig { top_p: 0.95, ..Default::default() },
    ];
    for cfg in cfgs {
        let mut s = Sampler::new(cfg).unwrap();
        let mut out = Vec::with_capacity(64);
        s.sample(&logits, &history).unwrap();
        s.top_n(&logits, &history, 16, &mut out).unwrap();
        let before = alloc_count::ALLOCS.with(|c| c.get());
        for _ in 0..20 {
            s.sample(&logits, &history).unwrap();
            s.top_n(&logits, &history, 16, &mut out).unwrap();
        }
        let after = alloc_count::ALLOCS.with(|c| c.get());
        assert_eq!(after - before, 0, "allocations in steady state");
    }
}

// ---- the likely tokens alone ----------------------------------------------

/// The final distribution from all logits and from those near the best one, and whether the short way was taken.
fn both_ways(logits: &[f32], within: f32, cfg: &SamplerConfig, history: &[u32]) -> (Vec<(u32, f32)>, Option<Vec<(u32, f32)>>) {
    let all = top(logits, cfg.clone(), history, usize::MAX);
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let near: Vec<(u32, f32)> = (0..logits.len() as u32).zip(logits.iter().copied()).filter(|x| x.1 >= best - within).collect();
    let rest = logits.iter().filter(|&&l| !near.iter().any(|n| n.1 == l)).map(|&l| ((l - best) as f64).exp()).sum();
    let mut s = Sampler::new(cfg.clone()).unwrap();
    let mut out = vec![(7, 0.5)];
    let took = s.of_likely(&near, best - within, rest, logits.len(), history, &mut out).unwrap();
    assert!(took || out.is_empty());
    (all, took.then_some(out))
}

/// Half the summed difference of two distributions.
fn apart(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
    let mut m = std::collections::HashMap::new();
    a.iter().for_each(|x| *m.entry(x.0).or_insert(0f64) += x.1 as f64);
    b.iter().for_each(|x| *m.entry(x.0).or_insert(0f64) -= x.1 as f64);
    m.values().map(|v| v.abs()).sum::<f64>() / 2.0
}

#[test]
fn likely_tokens_give_the_same_distribution() {
    let mut rng = Xoshiro256StarStar::new(77);
    let (mut short, mut long, mut worst) = (0, 0, 0f64);
    for case in 0..3000 {
        // logits like a language model's: a wide bulk, and a few tokens above it
        let n = 400 + (rng.next_u64() % 1600) as usize;
        let mut l: Vec<f32> = (0..n).map(|_| ((0..12).map(|_| rng.next_f64()).sum::<f64>() * 3.0 - 18.0) as f32).collect();
        for _ in 0..1 + rng.next_u64() % 9 {
            let i = (rng.next_u64() % n as u64) as usize;
            l[i] = 8.0 + 9.0 * rng.next_f64() as f32;
        }
        let pick = |rng: &mut Xoshiro256StarStar, v: &[f32]| v[(rng.next_u64() % v.len() as u64) as usize];
        let mut cfg = SamplerConfig {
            temperature: pick(&mut rng, &[0.0, 0.3, 0.6, 1.0, 1.0, 1.3]),
            top_p: pick(&mut rng, &[1.0, 1.0, 0.95, 0.5]),
            min_p: pick(&mut rng, &[0.0, 0.0, 0.05]),
            top_k: pick(&mut rng, &[0.0, 0.0, 3.0, 20.0]) as usize,
            repeat_penalty: pick(&mut rng, &[1.0, 1.0, 1.1, 0.9]),
            frequency_penalty: pick(&mut rng, &[0.0, 0.0, 0.3]),
            presence_penalty: pick(&mut rng, &[0.0, 0.0, 0.5]),
            penalty_window: (rng.next_u64() % 40) as usize,
            ..Default::default()
        };
        if rng.next_u64() % 3 == 0 {
            cfg.logit_bias = (0..3).map(|_| ((rng.next_u64() % n as u64) as u32, pick(&mut rng, &[-2.0, 3.0, f32::NEG_INFINITY]))).collect();
        }
        let history: Vec<u32> = (0..rng.next_u64() % 60).map(|_| (rng.next_u64() % n as u64) as u32).collect();
        let (all, some) = both_ways(&l, 13.0, &cfg, &history);
        let Some(some) = some else {
            long += 1;
            continue;
        };
        short += 1;
        let d = apart(&all, &some);
        worst = worst.max(d);
        assert!(d < 2e-3, "case {case}: {d:.2e} apart with {cfg:?}");
        assert_eq!(all[0].0, some[0].0, "case {case}");
    }
    assert!(short > 1500 && long > 100, "{short} {long}");
    println!("{short} by the likely tokens, at most {worst:.1e} apart; {long} need all");
}

#[test]
fn likely_tokens_are_refused_when_others_could_matter() {
    let mut l = vec![0.0f32; 1000];
    l[3] = 20.0;
    l[4] = 19.0;
    let base = SamplerConfig::default();
    let took = |cfg: SamplerConfig, h: &[u32]| both_ways(&l, 13.0, &cfg, h).1.is_some();
    assert!(took(base.clone(), &[]));
    assert!(took(SamplerConfig { temperature: 0.0, ..base.clone() }, &[]));
    // a token far down is raised, by a bias or by a penalty that rewards
    assert!(!took(SamplerConfig { logit_bias: vec![(9, 30.0)], ..base.clone() }, &[]));
    assert!(took(SamplerConfig { logit_bias: vec![(9, -30.0), (3, 1.0)], ..base.clone() }, &[]));
    assert!(!took(SamplerConfig { repeat_penalty: 0.5, ..base.clone() }, &[9]));
    // both likely ones are banned: the best of the others is not known
    let ban = vec![(3, f32::NEG_INFINITY), (4, f32::NEG_INFINITY)];
    assert!(!took(SamplerConfig { logit_bias: ban.clone(), ..base.clone() }, &[]));
    assert!(!took(SamplerConfig { logit_bias: ban, temperature: 0.0, ..base.clone() }, &[]));
    // so hot that the others weigh more than the likely ones, unless top-k or min-p leaves them out
    let hot = SamplerConfig { temperature: 4.0, ..base.clone() };
    assert!(!took(hot.clone(), &[]));
    assert!(took(SamplerConfig { top_k: 2, ..hot.clone() }, &[]) && !took(SamplerConfig { top_k: 5, ..hot.clone() }, &[]));
    assert!(took(SamplerConfig { min_p: 0.1, ..hot }, &[]));
    let mut s = Sampler::new(SamplerConfig { logit_bias: vec![(1000, 1.0)], ..base }).unwrap();
    assert!(matches!(s.of_likely(&[(3, 20.0)], 7.0, 0.0, 1000, &[], &mut Vec::new()), Err(SampleError::BiasOutOfRange { token: 1000, vocab: 1000 })));
    assert!(!s.of_likely(&[], 7.0, 0.0, 2000, &[], &mut Vec::new()).unwrap());
}
