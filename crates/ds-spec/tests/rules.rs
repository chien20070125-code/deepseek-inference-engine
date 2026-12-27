//! The rules against a reference script (not copied): a small port of its `replay_reply` (mode eq) on
//! many made-up streams, and a fixture that the script itself produced (gen_d3_fixture.py). Then the engine's rules the
//! script does not model (cool down, two conversations, room, a lost guess).

use ds_sample::{Sampler, SamplerConfig};
use ds_spec::*;

struct Reply {
    tok: Vec<u32>,
    blk: Vec<([u32; 5], [f32; 5])>,
}

/// (p, k, m, n, hit, from_guess): p the position of the round's `y`.
type Row = (usize, usize, usize, usize, bool, bool);
const TAIL: usize = 12;

/// The script's loop, in f64 as there.
fn port(r: &Reply) -> Vec<Row> {
    let (mut p, mut first_ok) = (0usize, 0.5f64);
    let mut g: Option<Vec<u32>> = None;
    let mut out = Vec::new();
    while p + TAIL < r.tok.len() {
        let toks = r.blk[p].0;
        let cf = r.blk[p].1.map(|x| x as f64);
        let from_guess = g.is_some();
        let d: Vec<u32> = match g.take() {
            Some(t) => t[1..].to_vec(),
            None => {
                let (mut k, mut cum) = (0, 1.0);
                if first_ok >= 0.75 {
                    while k < 5 && k < 3 && cf[k] >= 0.5 && {
                        cum *= cf[k];
                        cum >= 0.4
                    } {
                        k += 1;
                    }
                }
                toks[..k].to_vec()
            }
        };
        let k = d.len();
        let mut m = 0;
        while m < k && d[m] == r.tok[p + 1 + m] {
            m += 1;
        }
        let nxt = r.tok[p + m + 1];
        let mut n = 0;
        if (!from_guess || (0..k).all(|i| toks[i] == d[i])) && k < 5 && cf[k] >= 0.2 {
            n = 1;
            let mut cu = 1.0;
            while k + n < 5 && n < 3 && cf[k + n] >= 0.5 && {
                cu *= cf[k + n];
                cu >= 0.4
            } {
                n += 1;
            }
        }
        let hit = n > 0 && m == k && toks[k] == nxt;
        if k > 0 || n > 0 {
            let ok = if k > 0 { m > 0 } else { hit };
            first_ok += 0.1 * if ok { 1.0 - first_ok } else { -first_ok };
        }
        out.push((p, k, m, n, hit, from_guess));
        if hit {
            g = Some(toks[k..k + n].to_vec());
        }
        p += m + 1;
    }
    out
}

/// The thresholds of the reference script.
fn old() -> Config {
    Config { conf_min: 0.5, cum_min: 0.4, max_drafts: 3, skip_below: 0.75, cool_down: true, guess_rows: 3, guess_min: 0.2, guess_floor: 0.5, guess_cum: 0.4, duo_draft: 0.4, shared_skips: false, draft_temp: 0.0, solo: false }
}

/// The same stream through the library, the engine's calls in order.
fn library(r: &Reply) -> Vec<Row> {
    // (the script's logs were made with the cool down off)
    let mut rounds = Rounds::new(Config { cool_down: false, ..old() });
    let (mut p, room) = (0usize, 1 << 20);
    let mut out = Vec::new();
    while p + TAIL < r.tok.len() {
        let block = Block { drafts: r.blk[p].0.iter().map(|&t| Draft::certain(t)).collect(), conf: r.blk[p].1.to_vec() };
        let plan = rounds.begin(room, false);
        assert_eq!(plan.discard, 0);
        let w = match plan.ahead {
            Some(w) => w,
            None if plan.draft => rounds.window(&block, room, false),
            None => Window::default(),
        };
        let g = rounds.guess(&w, &block, room, false);
        let n = g.as_ref().map_or(0, |g| g.rows.len());
        let o = rounds.finish(&w, g, 1, p as u64 + 1, |i| Dist::point(r.tok[p + 1 + i]));
        assert_eq!(o.tokens, &r.tok[p + 1..p + 2 + o.accepted]);
        assert_eq!((o.keep_rows, o.drop_rows), (o.accepted + 1, w.drafts.len() - o.accepted));
        assert_eq!(o.discard, if o.guess_hit { 0 } else { n });
        out.push((p, w.drafts.len(), o.accepted, n, o.guess_hit, w.from_guess));
        p += o.accepted + 1;
    }
    out
}

fn made_up(seed: u64) -> Reply {
    let mut at = 0;
    let mut u = move || {
        at += 1;
        uniform(seed, at, Stream::Plain)
    };
    let len = 400;
    let tok: Vec<u32> = (0..len).map(|_| (u() * 5.0) as u32).collect();
    let mut good = true;
    let blk = (0..len)
        .map(|p| {
            good ^= u() < 0.03;
            let hit = if good { 0.93 } else { 0.4 };
            let t = std::array::from_fn(|i| {
                let right = tok.get(p + 1 + i).copied().unwrap_or(0);
                if u() < hit { right } else { (u() * 5.0) as u32 }
            });
            let c = std::array::from_fn(|_| (if good { 0.3 + 0.7 * u() } else { 0.05 + 0.85 * u() }) as f32);
            (t, c)
        })
        .collect();
    Reply { tok, blk }
}

#[test]
fn replay_matches_the_port_on_made_up_streams() {
    let (mut windows, mut hits, mut ahead, mut k) = (0, 0, 0, [0; 4]);
    for seed in 0..500 {
        let r = made_up(seed);
        let (a, b) = (port(&r), library(&r));
        assert_eq!(a, b, "stream {seed}");
        windows += a.len();
        for x in &a {
            hits += x.4 as usize;
            ahead += x.5 as usize;
            k[x.1] += 1;
        }
    }
    println!("500 streams, {windows} windows, {hits} right guesses, {ahead} windows from a guess, drafts 0..3: {k:?}");
    assert!(hits > 1000 && k.iter().all(|&x| x > 1000));
}

#[test]
fn replay_matches_the_reference_script() {
    let text = include_str!("fixtures/d3_replay.txt");
    let (mut replies, mut total) = (0, 0);
    for part in text.split("R\n").skip(1) {
        let mut r = Reply { tok: Vec::new(), blk: Vec::new() };
        let mut want: Vec<Row> = Vec::new();
        for line in part.lines() {
            let f: Vec<&str> = line.split(' ').collect();
            let int = |i: usize| f[i].parse::<usize>().unwrap();
            if f[0] == "B" {
                r.tok.push(int(2) as u32);
                r.blk.push((std::array::from_fn(|i| int(3 + i) as u32), std::array::from_fn(|i| f[8 + i].parse().unwrap())));
            } else {
                want.push((int(1), int(2), int(3), int(4), int(5) == 1, int(6) == 1));
            }
        }
        let got = library(&r);
        assert_eq!(&got[..want.len()], &want[..], "reply {replies}");
        assert_eq!(port(&r), got);
        replies += 1;
        total += want.len();
    }
    assert_eq!((replies, total), (4, 579));
}

#[test]
fn cuts() {
    assert_eq!(keep_drafts(&[0.9, 0.9, 0.9, 0.9], 0.5, 0.4, 3), 3);
    assert_eq!(keep_drafts(&[0.5, 0.8, 0.9], 0.5, 0.4, 3), 2); // products 0.5, 0.4 (kept: not below), 0.36
    assert_eq!(keep_drafts(&[0.49, 0.99], 0.5, 0.4, 3), 0);
    let c = old();
    assert_eq!(guess_len(&[0.19, 0.9], &c, 3), 0);
    assert_eq!(guess_len(&[0.2, 0.9, 0.9, 0.9], &c, 5), 3); // the guessed token is not in the product
    assert_eq!(guess_len(&[0.9, 0.6, 0.6], &c, 3), 2);
    assert_eq!(guess_len(&[0.9, 0.9], &c, 0), 0);
}

fn sure_block() -> Block {
    Block { drafts: (0..5).map(Draft::certain).collect(), conf: vec![0.9; 5] }
}

/// A round whose model agrees with the first `agree` drafts.
fn round(r: &mut Rounds, w: &Window, g: Option<Guess>, agree: usize) -> Outcome {
    let d: Vec<u32> = w.drafts.iter().map(|x| x.tok).collect();
    r.finish(w, g, 1, 0, |i| Dist::point(if i < agree && i < d.len() { d[i] } else { 99 }))
}

/// A drafter that stops at `Config::least` changes neither a window nor a guess.
#[test]
fn a_block_may_end_at_the_least_confidence() {
    let mut x = 1u32;
    let mut next = || {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        ((x >> 8) as f32 / (1 << 24) as f32).sqrt()
    };
    let mut guesses = 0;
    for i in 0..3000 {
        let c = [Config { guess_rows: 0, ..old() }, old(), Config { guess_min: 0.3, ..Config::default() }][i % 3];
        let r = Rounds::new(c);
        let all = Block { drafts: (0..5).map(Draft::certain).collect(), conf: (0..5).map(|_| next()).collect() };
        for shared in [false, true] {
            let n = all.conf.iter().position(|&v| v < c.least(shared)).unwrap_or(5);
            let cut = Block { drafts: all.drafts[..n].to_vec(), conf: all.conf[..n].to_vec() };
            let w = r.window(&all, 100, shared);
            assert_eq!(w, r.window(&cut, 100, shared));
            let g = r.guess(&w, &all, 100, shared);
            assert_eq!(g, r.guess(&w, &cut, 100, shared));
            guesses += g.is_some() as usize;
        }
    }
    assert!(guesses > 500 && old().least(false) == 0.2 && old().least(true) == 0.4 && Config { guess_rows: 0, ..old() }.least(false) == 0.5);
}

#[test]
fn skip_until_first_drafts_are_right() {
    // no guess (shared skips kept): the share only moves by checked first drafts
    let mut r = Rounds::new(Config { shared_skips: true, cool_down: false, ..old() });
    assert!(!r.begin(100, false).draft, "starts at 0.5");
    let w = r.window(&sure_block(), 100, false);
    for i in 1..=7 {
        round(&mut r, &w, None, 1);
        assert_eq!(r.begin(100, true).draft, i == 7, "0.5 passes 0.75 after seven right in a row");
    }
    round(&mut r, &w, None, 0);
    assert!(!r.begin(100, true).draft);
}

#[test]
fn cool_down_after_a_round_without_drafts() {
    let mut r = Rounds::new(Config { skip_below: 0.0, ..old() });
    assert!(r.begin(100, false).draft);
    round(&mut r, &Window::default(), None, 0); // the block offered nothing
    assert!(!r.begin(100, false).draft);
    round(&mut r, &Window::default(), None, 0); // a round that did not try does not cool the next
    assert!(r.begin(100, false).draft);
}

#[test]
fn two_conversations() {
    let mut r = Rounds::new(old());
    let mut b = sure_block();
    b.conf = vec![0.45, 0.95, 0.95, 0.9, 0.9];
    assert!(r.begin(100, true).draft, "every round drafts, whatever the share of right ones");
    assert_eq!(r.window(&b, 100, false).drafts.len(), 0, "alone: 0.45 is under 0.5");
    let w = r.window(&b, 100, true);
    assert_eq!(w.drafts.len(), 3, "shared: both cuts 0.4; products 0.45, 0.43, 0.41");
    assert_eq!(r.guess(&w, &b, 100, true), None);
    assert_eq!(r.window(&b, 3, true).drafts.len(), 2, "room");
}

#[test]
fn room_and_a_guess_that_cannot_be_used() {
    let mut r = Rounds::new(old());
    let b = sure_block();
    let w = Window::default();
    assert_eq!(r.guess(&w, &b, 1, false), None, "no token left behind this window");
    assert_eq!(r.guess(&w, &b, 3, false).unwrap().rows.len(), 2);
    let g = r.guess(&w, &b, 100, false);
    let o = r.finish(&w, g, 1, 0, |_| Dist::point(0));
    assert!(o.guess_hit);
    let plan = r.begin(100, true);
    assert!(plan.ahead.is_none() && plan.discard == 3);
    let g = r.guess(&w, &b, 100, false);
    r.finish(&w, g, 1, 0, |_| Dist::point(0));
    let w = r.begin(100, false).ahead.unwrap();
    assert!(w.from_guess && w.drafts.iter().map(|d| d.tok).eq([1, 2]));
    let other = Block { drafts: (7..12).map(Draft::certain).collect(), conf: vec![0.9; 5] };
    assert_eq!(r.guess(&w, &other, 100, false), None, "a block that follows other tokens than the window");
}

/// A right guess of `[0, 1, 2]`, waiting for the next round.
fn guessed() -> Rounds {
    let mut r = Rounds::new(old());
    let w = Window::default();
    let g = r.guess(&w, &sure_block(), 100, false);
    assert!(!round(&mut r, &w, g, 0).guess_hit);
    let g = r.guess(&w, &sure_block(), 100, false);
    assert!(r.finish(&w, g, 1, 0, |_| Dist::point(0)).guess_hit);
    r
}

#[test]
fn room_less_than_the_guess_was_made_with() {
    for room in 1..5 {
        let mut r = guessed();
        let plan = r.begin(room, false);
        let w = plan.ahead.unwrap();
        assert_eq!((w.drafts.len(), plan.discard), ((room - 1).min(2), 3 - room.min(3)));
        let o = round(&mut r, &w, None, 9);
        assert!(o.tokens.len() <= room, "room {room}: {:?}", o.tokens);
    }
    let mut r = guessed();
    let plan = r.begin(0, false);
    assert!(plan.ahead.is_none() && !plan.draft && plan.discard == 3);
    assert_eq!(guessed().drop_guess(), 3);
}

#[test]
fn no_block_without_room_for_a_draft() {
    let mut r = Rounds::new(Config { skip_below: 0.0, ..old() });
    assert!(!r.begin(1, false).draft);
    assert!(r.begin(2, false).draft);
}

#[test]
fn a_window_from_a_guess_does_not_cool() {
    let mut r = Rounds::new(Config { skip_below: 0.0, ..old() });
    let mut block = sure_block();
    block.conf = vec![0.9, 0.9, 0.1, 0.1, 0.1];
    let w = Window { drafts: vec![Draft::certain(0)], from_guess: false };
    assert!(r.begin(100, false).draft);
    // a round with a draft, and one guessed row behind it: the next window is from the guess and has no drafts
    let g = r.guess(&w, &block, 100, false);
    assert_eq!(g.as_ref().unwrap().rows.len(), 1);
    assert!(r.finish(&w, g, 1, 0, |i| Dist::point(i as u32)).guess_hit);
    let w = r.begin(100, false).ahead.unwrap();
    assert!(w.drafts.is_empty() && w.from_guess);
    round(&mut r, &w, None, 0);
    assert!(r.begin(100, false).draft);
}

#[test]
fn shared_without_duo_draft_and_a_lower_one() {
    // DUO_DRAFT off: a shared round skips as a lone one does
    let mut r = Rounds::new(Config { duo_draft: 0.0, ..old() });
    assert!(!r.begin(100, true).draft);
    // below both cuts: confidence and product are cut to it
    let r = Rounds::new(Config { duo_draft: 0.3, ..old() });
    let mut b = sure_block();
    b.conf = vec![0.6, 0.6, 0.9, 0.9, 0.9]; // products 0.6, 0.36, 0.32
    assert_eq!(r.window(&b, 100, false).drafts.len(), 1);
    assert_eq!(r.window(&b, 100, true).drafts.len(), 3);
}

#[test]
fn drafts_without_a_distribution() {
    // greedy and every one of the three penalties: the drafter's argmax, as the engine drafts
    let d = SamplerConfig::default;
    for c in [
        SamplerConfig::greedy(),
        SamplerConfig { repeat_penalty: 1.1, ..d() },
        SamplerConfig { frequency_penalty: 0.1, ..d() },
        SamplerConfig { presence_penalty: 0.1, ..d() },
    ] {
        let mut s = Sampler::new(c).unwrap();
        for pos in 0..20 {
            assert_eq!(Draft::propose(&mut s, &[0.0, 1.0, 0.9], 1, pos).unwrap(), Draft::certain(1));
        }
    }
}

#[test]
fn which_requests_draw_their_drafts() {
    let d = SamplerConfig::default;
    let c = Config { draft_temp: 0.5, ..old() };
    assert_eq!(c.draws_at(&d()), 0.5);
    assert_eq!(c.draws_at(&SamplerConfig { temperature: 0.6, top_k: 64, top_p: 0.9, min_p: 0.1, ..d() }), 0.3);
    for s in [
        SamplerConfig::greedy(),
        SamplerConfig { top_k: 1, ..d() },
        SamplerConfig { repeat_penalty: 1.1, ..d() },
        SamplerConfig { frequency_penalty: 0.1, ..d() },
        SamplerConfig { presence_penalty: 0.1, ..d() },
        SamplerConfig { logit_bias: vec![(3, 1.0)], ..d() },
    ] {
        assert_eq!(c.draws_at(&s), 0.0, "{s:?}");
    }
    assert_eq!(old().draws_at(&d()), 0.0, "off if nobody asks for it");
}

#[test]
fn how_likely_a_draft_is_kept() {
    let p = Dist::from_pairs(&[(3, 1.0), (5, 2.0), (9, 1.0)]);
    let q = Dist::from_pairs(&[(2, 1.0), (3, 2.0), (9, 1.0)]);
    assert_eq!((p.best(), q.best(), Dist::from_pairs(&[(7, 1.0), (4, 1.0)]).best()), (5, 3, 4));
    assert_eq!((p.keeps(&q), q.keeps(&p), p.keeps(&p), p.keeps(&Dist::point(5))), (0.5, 0.5, 1.0, 0.5));
    let kept = (0..100_000).filter(|&seed| { let d = Draft::drawn(q.clone(), seed, 0); check(&p, Some(&d), seed, 0) == d.tok }).count();
    // a refused draft cannot come back as the token drawn from the rest
    assert!((kept as f64 / 1e5 - 0.5).abs() < 0.01, "{kept}");
}

/// The thresholds of a single reply say nothing about pairs: these draft, and check, as with the old ones.
#[test]
fn pairs_are_as_with_the_old_thresholds() {
    let (mut a, mut b, mut drafts) = (Rounds::new(old()), Rounds::new(Config::default()), 0);
    for i in 0..20_000u64 {
        let u = |k: u64| uniform(i, k, Stream::Plain);
        let room = 1 + (u(0) * 6.0) as usize;
        let (x, y) = (a.begin(room, true), b.begin(room, true));
        assert_eq!(x, y);
        let block = Block { drafts: (0..5).map(Draft::certain).collect(), conf: (1..6).map(|k| u(k).sqrt() as f32).collect() };
        let (v, w) = if x.draft { (a.window(&block, room, true), b.window(&block, room, true)) } else { Default::default() };
        assert_eq!(v, w);
        assert!(a.guess(&v, &block, room, true).is_none() && b.guess(&w, &block, room, true).is_none());
        drafts += v.drafts.len();
        let agree = (u(6) * 4.0) as usize;
        assert_eq!(round(&mut a, &v, None, agree), round(&mut b, &w, None, agree));
    }
    assert!(drafts > 10_000);
}
