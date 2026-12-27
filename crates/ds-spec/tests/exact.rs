//! The sampled check writes exactly what plain sampling writes. A toy model over 6 tokens whose distribution depends on
//! the last 3, six sampler settings, five drafters from good to useless; the whole round protocol (drafts, guesses,
//! skips, two conversations) runs in front of chi-square tests. Run in release: ~1 min on 4 threads.

use ds_sample::{Sampler, SamplerConfig};
use ds_spec::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const V: usize = 6;
const CTX: usize = V * V * V;
const START: usize = 1 * 36 + 4 * 6 + 2;
const DRAWS: u64 = 1_000_000;
const THREADS: usize = 4;
/// One-sided 1e-4 point of the normal law: the chance that a right rule fails one of the statistics.
const Z: f64 = 3.719;

fn next(ctx: usize, t: u32) -> usize {
    (ctx * V + t as usize) % CTX
}
fn last3(ctx: usize) -> [u32; 3] {
    [(ctx / 36) as u32, (ctx / 6 % 6) as u32, (ctx % 6) as u32]
}

/// Fixed pseudo-random logits in [-2, 2].
fn noise(salt: u64, key: usize, t: usize) -> f32 {
    (uniform(salt, (key * V + t) as u64, Stream::Plain) * 4.0 - 2.0) as f32
}
fn model_logits(ctx: usize) -> Vec<f32> {
    (0..V).map(|t| noise(11, ctx % 36, t)).collect()
}

fn settings() -> [SamplerConfig; 6] {
    let d = SamplerConfig::default;
    [
        d(),
        SamplerConfig { temperature: 0.7, top_k: 4, ..d() },
        SamplerConfig { temperature: 1.3, top_p: 0.8, ..d() },
        SamplerConfig { min_p: 0.05, ..d() },
        SamplerConfig {
            temperature: 0.9,
            repeat_penalty: 1.3,
            frequency_penalty: 0.3,
            presence_penalty: 0.2,
            penalty_window: 3,
            ..d()
        },
        SamplerConfig {
            temperature: 0.8,
            top_k: 5,
            top_p: 0.95,
            min_p: 0.05,
            logit_bias: vec![(1, 1.0), (3, f32::NEG_INFINITY)],
            ..d()
        },
    ]
}
const SETTINGS: [&str; 6] = ["t1", "t0.7 top_k4", "t1.3 top_p0.8", "min_p0.05", "penalties", "bias+k+p+min_p"];
const DRAFTERS: [&str; 5] = ["good", "medium", "useless", "adversarial", "argmax"];

struct Toy {
    /// Tokens.
    v: usize,
    p: Vec<Dist>,
    /// None: argmax drafter. If there are several for a context, blocks that begin at other positions draw from another one.
    q: Vec<Option<Arc<Dist>>>,
    top: Vec<u32>,
    conf: Vec<f32>,
}

/// The confidence of a draft, a function of the context before its position only: mostly high, sometimes under every cut.
fn confidence(ctx: usize) -> f32 {
    let u = uniform(31, ctx as u64, Stream::Plain) as f32;
    if u < 0.15 { u } else { 0.45 + 0.55 * u }
}

impl Toy {
    fn new(cfg: &SamplerConfig, drafter: usize) -> Self {
        let mut s = Sampler::new(cfg.clone()).unwrap();
        let p = (0..CTX).map(|c| Dist::from_logits(&mut s, &model_logits(c), &last3(c)).unwrap()).collect();
        let (mut q, mut top) = (Vec::new(), Vec::new());
        for c in 0..CTX {
            let m = model_logits(c);
            let logits: Vec<f32> = (0..V)
                .map(|t| match drafter {
                    0 => m[t] + 0.15 * noise(21, c, t),
                    1 => m[t] + 0.8 * noise(22, c, t),
                    2 => noise(23, c, t),
                    3 => -2.0 * m[t],
                    _ => m[t] + 0.5 * noise(24, c, t),
                })
                .collect();
            let d = Dist::from_logits(&mut s, &logits, &[]).unwrap();
            top.push(d.iter().fold((0, 0.0), |b, x| if x.1 > b.1 { x } else { b }).0);
            q.push((drafter != 4).then(|| Arc::new(d)));
        }
        Self { v: V, p, q, top, conf: (0..CTX).map(confidence).collect() }
    }

    /// The context behind another token: the last tokens, as many as there are contexts for.
    fn next(&self, ctx: usize, t: u32) -> usize {
        (ctx * self.v + t as usize) % self.p.len()
    }

    fn block(&self, mut ctx: usize, seed: u64, pos: u64) -> Block {
        let q = &self.q[pos as usize % (self.q.len() / self.p.len()) * self.p.len()..];
        let mut b = Block::default();
        for i in 0..5 {
            let d = match &q[ctx] {
                Some(q) => Draft { tok: q.draw(uniform(seed, pos + i, Stream::Draft)), q: Some(q.clone()) },
                None => Draft::certain(self.top[ctx]),
            };
            b.conf.push(self.conf[ctx]);
            ctx = self.next(ctx, d.tok);
            b.drafts.push(d);
        }
        b
    }
}

/// What the runs went through, to show the tests reached every path.
#[derive(Default, Clone, Copy)]
struct Paths {
    rounds: u64,
    drafted: u64,
    accepted: u64,
    guesses: u64,
    hits: u64,
    ahead: u64,
    /// New blocks that follow other tokens than the windows under way.
    other: u64,
}

/// One round, the calls in the engine's order. `rest`: what is left of the block that a window run ahead is from. Returns the tokens written.
fn round(t: &Toy, r: &mut Rounds, rest: &mut Option<Block>, ctx: usize, seed: u64, pos: u64, shared: bool, n: &mut Paths) -> Vec<u32> {
    let room = 64;
    let plan = r.begin(room, shared);
    let mut block = rest.take().filter(|_| plan.ahead.is_some());
    let w = match plan.ahead {
        Some(w) => w,
        None if plan.draft => r.window(block.insert(t.block(ctx, seed, pos)), room, shared),
        None => Window::default(),
    };
    // Behind a window run ahead the next one is guessed from the rest of its block. A new block is made meanwhile, with the same numbers. It takes the
    // place of the old one if it follows the tokens under way: also those of that next window, if that was begun before the block came.
    let guess = |b: &Option<Block>| b.as_ref().and_then(|b| r.guess(&w, b, room, shared));
    let mut g = if pos % 3 > 0 && !r.config.solo { guess(&block) } else { None };
    if !shared && (block.is_none() || w.from_guess) {
        let b = t.block(ctx, seed, pos);
        let mut under_way = w.drafts.iter().chain(g.iter().flat_map(|g| &g.rows)).enumerate();
        if under_way.all(|(i, d)| b.drafts.get(i).is_some_and(|x| x.tok == d.tok)) {
            block = Some(b);
        } else {
            n.other += 1;
        }
    }
    if g.is_none() {
        g = guess(&block);
    }
    n.rounds += 1;
    n.drafted += w.drafts.len() as u64;
    n.guesses += g.is_some() as u64;
    n.ahead += w.from_guess as u64;
    let drafts = &w.drafts;
    let o = r.finish(&w, g, seed, pos, |i| &t.p[drafts[..i].iter().fold(ctx, |c, d| t.next(c, d.tok))]);
    n.accepted += o.accepted as u64;
    n.hits += o.guess_hit as u64;
    let k = w.drafts.len() + 1;
    *rest = block.filter(|b| o.guess_hit && b.drafts.len() > k).map(|b| Block { drafts: b.drafts[k..].to_vec(), conf: b.conf[k..].to_vec() });
    o.tokens
}

/// The present rules; the old ones, which skip drafts and guess from the rest of a block; more rows.
fn config(i: u64) -> Config {
    match i % 3 {
        0 => Config::default(),
        1 => Config { conf_min: 0.5, cum_min: 0.4, skip_below: 0.75, cool_down: true, guess_min: 0.2, guess_floor: 0.5, guess_cum: 0.4, solo: false, ..Config::default() },
        _ => Config { cum_min: 0.4, max_drafts: 5, guess_rows: 5, guess_cum: 0.4, solo: false, ..Config::default() },
    }
}

/// Chi-square of counts against probabilities, small expected cells pooled: (statistic, degrees of freedom).
fn chi2(counts: &[u64], probs: &[f64]) -> (f64, f64) {
    let n: u64 = counts.iter().sum();
    let (mut x, mut cells, mut o, mut e) = (0.0, 0, 0.0, 0.0);
    for (&c, &p) in counts.iter().zip(probs) {
        assert!(p > 0.0 || c == 0, "a token plain sampling never writes");
        if p * (n as f64) < 10.0 {
            o += c as f64;
            e += p * n as f64;
        } else {
            x += (c as f64 - p * n as f64).powi(2) / (p * n as f64);
            cells += 1;
        }
    }
    if e > 0.0 {
        x += (o - e).powi(2) / e;
        cells += 1;
    }
    (x, (cells as f64 - 1.0).max(0.0))
}
/// The 1e-4 critical value (Wilson-Hilferty).
fn critical(df: f64) -> f64 {
    let a = 2.0 / (9.0 * df);
    df * (1.0 - a + Z * a.sqrt()).powi(3)
}

/// DRAWS independent replies of 3 tokens from the same start. Returns (first token, three tokens) statistics.
fn triples(t: &Toy, seed0: u64, pairs: bool, n: &mut Paths) -> [(f64, f64); 2] {
    let mut counts = vec![0u64; CTX];
    let mut rounds: [Rounds; 3] = std::array::from_fn(|i| Rounds::new(config(i as u64)));
    for trial in 0..DRAWS {
        // the rules' state (share, cool down) comes from earlier replies, so it is independent of this one's numbers
        let r = &mut rounds[(trial % 3) as usize];
        r.drop_guess();
        let seed = seed0 + trial;
        let (mut ctx, mut out, mut rest) = (START, Vec::new(), None);
        while out.len() < 3 {
            for tok in round(t, r, &mut rest, ctx, seed, out.len() as u64, pairs || trial % 16 >= 14, n) {
                ctx = next(ctx, tok);
                out.push(tok);
            }
        }
        counts[out[0] as usize * 36 + out[1] as usize * 6 + out[2] as usize] += 1;
    }
    let mut probs = vec![0.0; CTX];
    for (a, pa) in t.p[START].iter() {
        for (b, pb) in t.p[next(START, a)].iter() {
            for (c, pc) in t.p[next(next(START, a), b)].iter() {
                probs[a as usize * 36 + b as usize * 6 + c as usize] = pa * pb * pc;
            }
        }
    }
    let first = |v: &[u64]| v.chunks(36).map(|c| c.iter().sum()).collect::<Vec<u64>>();
    let pfirst: Vec<f64> = probs.chunks(36).map(|c| c.iter().sum()).collect();
    [chi2(&first(&counts), &pfirst), chi2(&counts, &probs)]
}

/// One reply of DRAWS tokens (guesses behind guessed windows and all): every context's next tokens against its row.
fn chain(t: &Toy, i: u64, seed: u64, pairs: bool, n: &mut Paths) -> (f64, f64) {
    let mut counts = vec![0u64; t.p.len() * t.v];
    let (mut r, mut rest) = (Rounds::new(config(i)), None);
    let (mut ctx, mut pos) = (START % t.p.len(), 0u64);
    while pos < DRAWS {
        for tok in round(t, &mut r, &mut rest, ctx, seed, pos, pairs || pos / 1000 % 8 == 7, n) {
            counts[ctx * t.v + tok as usize] += 1;
            ctx = t.next(ctx, tok);
            pos += 1;
        }
    }
    let (mut x, mut df) = (0.0, 0.0);
    for (p, row) in t.p.iter().zip(counts.chunks(t.v)) {
        if row.iter().sum::<u64>() > 0 {
            let probs: Vec<f64> = (0..t.v as u32).map(|v| p.prob(v)).collect();
            let (a, b) = chi2(row, &probs);
            x += a;
            df += b;
        }
    }
    (x, df)
}

#[test]
fn sampled_checks_write_what_plain_sampling_writes() {
    writes_what_plain_sampling_writes(false);
}

#[test]
fn in_pairs_too() {
    writes_what_plain_sampling_writes(true);
}

/// `pairs`: another conversation writes too all the time, else in an eighth of it.
fn writes_what_plain_sampling_writes(pairs: bool) {
    let next_job = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| loop {
                let job = next_job.fetch_add(1, Ordering::Relaxed);
                if job >= 30 {
                    break;
                }
                let (s, d) = (job / 5, job % 5);
                let t = Toy::new(&settings()[s], d);
                let mut n = Paths::default();
                let [first, three] = triples(&t, (job as u64 + 1) << 32, pairs, &mut n);
                let long = chain(&t, job as u64 % 3, 1000 + job as u64, pairs, &mut n);
                let mut text = format!("{:15} {:11}", SETTINGS[s], DRAFTERS[d]);
                let mut ok = true;
                for (name, (x, df)) in [("first", first), ("3 tokens", three), ("chain", long)] {
                    text += &format!(" | {name} {x:7.1} / {:6.1} (df {df})", critical(df));
                    ok &= x <= critical(df);
                }
                text += &format!(
                    " | rounds {} drafts/round {:.2} accepted {:.2} guesses {} right {} from guess {}",
                    n.rounds,
                    n.drafted as f64 / n.rounds as f64,
                    n.accepted as f64 / n.drafted.max(1) as f64,
                    n.guesses,
                    n.hits,
                    n.ahead
                );
                assert!(n.drafted > 100_000 && (pairs && n.guesses == 0 || n.hits > 1_000 && n.ahead > 1_000), "a path was not reached: {text}");
                lines.lock().unwrap().push((job, ok, text));
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    for l in &lines {
        println!("{} {}", if l.1 { "ok  " } else { "FAIL" }, l.2);
    }
    assert_eq!(lines.len(), 30);
    assert!(lines.iter().all(|l| l.1), "chi-square above its 1e-4 critical value");
}

/// The test above can fail: a check that draws a refused row from `p` itself instead of from the rest.
#[test]
fn a_wrong_rule_is_caught() {
    for (drafter, name) in DRAFTERS.iter().enumerate().take(4) {
        let t = Toy::new(&settings()[0], drafter);
        let (p, q) = (&t.p[START], t.q[START].clone().unwrap());
        let mut counts = vec![0u64; V];
        for seed in 0..DRAWS {
            let d = q.draw(uniform(seed, 0, Stream::Draft));
            let kept = uniform(seed, 0, Stream::Accept) * q.prob(d) < p.prob(d);
            counts[if kept { d } else { p.draw(uniform(seed, 0, Stream::Rest)) } as usize] += 1;
        }
        let probs: Vec<f64> = (0..V as u32).map(|v| p.prob(v)).collect();
        let (x, df) = chi2(&counts, &probs);
        println!("wrong rule, {name}: chi-square {x:.0}, critical {:.1}", critical(df));
        assert!(x > critical(df));
    }
}

/// Tokens of [`wide`], more than a draft is drawn from on the GPU.
const WIDE: usize = 100;

/// The drafter's distribution as the GPU cuts it: the `n` best tokens, with weights that are whole numbers.
fn cut(logits: &[f32], temp: f32, n: usize) -> Dist {
    let mut best: Vec<u32> = (0..logits.len() as u32).collect();
    best.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b)));
    let top = logits[best[0] as usize];
    let weights: Vec<(u32, f32)> = best[..n].iter().map(|&i| (i, (((logits[i as usize] - top) / temp).exp() * 16777216.0).round())).collect();
    Dist::from_pairs(&weights)
}

/// A model over 100 tokens whose distribution depends on the last one. Its drafter knows its logits up to noise, another one in every second block, and
/// draws at a temperature of its own from its 64 best tokens, so the model writes tokens that no draft can be.
fn wide(cfg: &SamplerConfig, off: f32, temp: f32) -> Toy {
    let mut s = Sampler::new(cfg.clone()).unwrap();
    let logits = |salt: u64, c: usize| -> Vec<f32> { (0..WIDE).map(|t| (uniform(salt, (c * WIDE + t) as u64, Stream::Plain) * 3.0 - 1.5) as f32).collect() };
    let mut t = Toy { v: WIDE, p: Vec::new(), q: Vec::new(), top: vec![0; WIDE], conf: (0..WIDE).map(confidence).collect() };
    t.p.extend((0..WIDE).map(|c| Dist::from_logits(&mut s, &logits(12, c), &[]).unwrap()));
    for noise in [25, 26] {
        for c in 0..WIDE {
            let l: Vec<f32> = logits(12, c).iter().zip(logits(noise, c)).map(|(m, x)| m + off * x).collect();
            t.q.push(Some(Arc::new(cut(&l, temp, 64))));
        }
    }
    t
}

#[test]
fn drafts_from_the_64_best_tokens_write_what_plain_sampling_writes() {
    let d = SamplerConfig::default;
    // the request, how far off the drafter is, and its temperature
    let cases = [
        (d(), 0.2, 1.0),
        (SamplerConfig { top_k: 64, ..d() }, 0.2, 1.0),
        (SamplerConfig { top_k: 64, ..d() }, 1.5, 0.8),
        (SamplerConfig { temperature: 0.7, top_p: 0.9, ..d() }, 0.5, 0.7),
        (SamplerConfig { temperature: 1.3, min_p: 0.05, ..d() }, 5.0, 1.0),
        (d(), 0.5, 0.3),
    ];
    std::thread::scope(|scope| {
        for (i, (c, off, temp)) in cases.iter().enumerate() {
            scope.spawn(move || {
                let (t, mut n) = (wide(c, *off, *temp), Paths::default());
                // the share of a token that no draft can be
                let never = |(p, q): (&Dist, &Option<Arc<Dist>>)| p.iter().filter(|x| q.as_ref().unwrap().prob(x.0) == 0.0).map(|x| x.1).sum::<f64>();
                let never = t.p.iter().zip(&t.q).map(never).sum::<f64>() / WIDE as f64;
                let (x, df) = chain(&t, i as u64 % 3, 2000 + i as u64, false, &mut n);
                println!(
                    "t{} top_k{} top_p{} min_p{}, off by {off}, drawn at {temp} | chain {x:.0} / {:.0} (df {df}) | no draft for {never:.3} | accepted {:.2} right {:.2}, \
                     {} blocks with other tokens",
                    c.temperature, c.top_k, c.top_p, c.min_p, critical(df), n.accepted as f64 / n.drafted as f64, n.hits as f64 / n.guesses as f64, n.other
                );
                assert!(x <= critical(df) && df > 3000.0);
                assert!(never > 0.01 && n.drafted > 100_000 && n.hits > 1_000 && n.other > 500, "a path was not reached");
            });
        }
    });
    // it would show if the check were told of another distribution than the drafts are drawn from: of all tokens, or of another temperature
    let t = wide(&d(), 0.2, 1.0);
    let (p, real) = (&t.p[START % WIDE], t.q[START % WIDE].clone().unwrap());
    let l: Vec<f32> = (0..WIDE as u32).map(|i| real.prob(i).max(1e-3).ln() as f32).collect();
    let probs = |p: &Dist| (0..WIDE as u32).map(|v| p.prob(v)).collect::<Vec<_>>();
    for (what, said) in [("as they are", real.clone()), ("from all tokens", Arc::new(cut(&l, 1.0, WIDE))), ("colder", Arc::new(cut(&l, 0.9, 64)))] {
        let mut counts = vec![0u64; WIDE];
        for seed in 0..DRAWS {
            let draft = Draft { tok: real.draw(uniform(seed, 0, Stream::Draft)), q: Some(said.clone()) };
            counts[check(p, Some(&draft), seed, 0) as usize] += 1;
        }
        let (x, df) = chi2(&counts, &probs(p));
        println!("said to be drawn {what}: chi-square {x:.0}, critical {:.0}", critical(df));
        assert_eq!(x > critical(df), what != "as they are");
    }
    // and if a reply took a block that was made for the position before: the number of its first draft has been used
    let (y, mut counts) = (real.best(), vec![0u64; WIDE]);
    for seed in 0..DRAWS {
        let late = Draft { tok: real.draw(uniform(seed, 0, Stream::Draft)), q: Some(real.clone()) };
        if check(p, Some(&late), seed, 0) == y {
            counts[check(&t.p[y as usize], Some(&late), seed, 1) as usize] += 1;
        }
    }
    let (x, df) = chi2(&counts, &probs(&t.p[y as usize]));
    println!("a position too late: chi-square {x:.0}, critical {:.0}", critical(df));
    assert!(x > critical(df));
}

#[test]
fn greedy_never_depends_on_drafts() {
    let penalties = SamplerConfig { temperature: 0.0, ..settings()[4].clone() };
    for cfg in [SamplerConfig::greedy(), penalties] {
        // the model's chain without drafts
        let mut want = Vec::new();
        let mut ctx = START;
        let mut s = Sampler::new(cfg.clone()).unwrap();
        for _ in 0..2000 {
            let t = s.sample(&model_logits(ctx), &last3(ctx)).unwrap().id;
            want.push(t);
            ctx = next(ctx, t);
        }
        for drafter in 0..5 {
            // sampled proposals at temperature 1 too: their q has nothing to do with the request
            for from in [&cfg, &SamplerConfig::default()] {
                let mut t = Toy::new(from, drafter);
                t.p = Toy::new(&cfg, drafter).p;
                for i in 0..3 {
                    let (mut r, mut rest) = (Rounds::new(config(i)), None);
                    let (mut ctx, mut got, mut n) = (START, Vec::new(), Paths::default());
                    while got.len() < want.len() {
                        for tok in round(&t, &mut r, &mut rest, ctx, 5, got.len() as u64, false, &mut n) {
                            got.push(tok);
                            ctx = next(ctx, tok);
                        }
                    }
                    assert_eq!(&got[..want.len()], &want[..], "drafter {drafter}");
                }
            }
        }
    }
}

#[test]
fn proposals_and_edges() {
    let logits = [0.0, 3.0, 1.0, 2.0, 0.5, -1.0];
    let mut s = Sampler::new(SamplerConfig { repeat_penalty: 1.5, ..SamplerConfig::default() }).unwrap();
    assert_eq!(Draft::propose(&mut s, &logits, 1, 2).unwrap(), Draft::certain(1));
    let mut s = Sampler::new(SamplerConfig { top_k: 2, ..SamplerConfig::default() }).unwrap();
    let d = Draft::propose(&mut s, &logits, 1, 2).unwrap();
    let q = d.q.unwrap();
    assert!(q.iter().map(|x| x.0).eq([1, 3]));
    assert_eq!(d.tok, q.draw(uniform(1, 2, Stream::Draft)));
    // a draft its own q gives no mass (forced, or from another chain) is not used: a plain draw
    let p = Dist::from_pairs(&[(0, 0.5), (1, 0.5)]);
    let odd = Draft { tok: 7, q: Some(Arc::new(Dist::point(3))) };
    for seed in 0..100 {
        assert_eq!(check(&p, Some(&odd), seed, 0), check(&p, None, seed, 0));
    }
}
