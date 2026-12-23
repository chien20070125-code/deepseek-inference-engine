//! Rows and tokens per window of the rules for given hit rates; `spec_sim time`: the cost of one `Dist` on the CPU.
//!
//! Model: every drafted position has a confidence, uniform around the hit rate h (mean h, half width at most 0.25), and
//! the draft of that position is kept with exactly that probability (a calibrated confidence head, GUESS_OFFLINE
//! section 2). A block drafted again sees the same drafts and confidences.

use ds_sample::{Sampler, SamplerConfig};
use ds_spec::*;

const WINDOWS: u64 = 200_000;
const MISS: u32 = u32::MAX;

fn run(h: f64, config: Config, shared: bool) {
    let conf = |pos: u64| {
        let w = h.min(1.0 - h).min(0.25);
        (h + w * (2.0 * uniform(2, pos, Stream::Plain) - 1.0)) as f32
    };
    let block = |pos: u64| Block {
        drafts: (0..5).map(|i| Draft::certain((pos + i) as u32)).collect(),
        conf: (0..5).map(|i| conf(pos + i)).collect(),
    };
    let mut r = Rounds::new(config);
    let (mut pos, room) = (0u64, 1 << 20);
    let (mut rows, mut tokens, mut guessed, mut hits, mut guess_rows) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for _ in 0..WINDOWS {
        let plan = r.begin(room, shared);
        let mut b = None;
        let w = match plan.ahead {
            Some(w) => w,
            None if plan.draft => r.window(b.insert(block(pos)), room, shared),
            None => Window::default(),
        };
        let g = if shared { None } else { r.guess(&w, b.get_or_insert_with(|| block(pos)), room, shared) };
        if let Some(g) = &g {
            guessed += 1;
            guess_rows += g.rows.len() as u64;
        }
        let o = r.finish(&w, g, 1, pos, |i| {
            let c = conf(pos + i as u64);
            Dist::from_pairs(&[((pos + i as u64) as u32, c), (MISS, 1.0 - c)])
        });
        rows += 1 + w.drafts.len() as u64;
        tokens += o.tokens.len() as u64;
        hits += o.guess_hit as u64;
        pos += o.tokens.len() as u64;
    }
    let n = WINDOWS as f64;
    let per = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    println!(
        "{h:4.2} | {:5.2} {:6.2} | {:6.1}% {:6.1}% {:6.1}% {:5.2}",
        rows as f64 / n,
        tokens as f64 / n,
        100.0 * guessed as f64 / n,
        100.0 * per(hits, guessed),
        100.0 * hits as f64 / n,
        per(guess_rows, guessed)
    );
}

fn time_dist() {
    const VOCAB: usize = 129_280;
    let logits: Vec<f32> = (0..VOCAB).map(|i| (uniform(3, i as u64, Stream::Plain) * 12.0) as f32).collect();
    let d = SamplerConfig::default;
    for (name, c) in [
        ("temperature 1, no filter", d()),
        ("top_k 40", SamplerConfig { top_k: 40, ..d() }),
        ("top_p 0.95", SamplerConfig { top_p: 0.95, ..d() }),
    ] {
        let mut s = Sampler::new(c).unwrap();
        let (mut mass, runs) = (0, 20);
        let t = std::time::Instant::now();
        for _ in 0..runs {
            mass = Dist::from_logits(&mut s, &logits, &[]).unwrap().iter().count();
        }
        println!("Dist::from_logits, {VOCAB} logits, {name}: {:.3} ms (mean of {runs}), {mass} ids", t.elapsed().as_secs_f64() * 1e3 / runs as f64);
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("time") {
        return time_dist();
    }
    let deployed = Config::default();
    for (name, config, shared) in [
        ("one conversation, deployed rules", deployed, false),
        ("one conversation, no skips", Config { skip_below: 0.0, cool_down: false, ..deployed }, false),
        ("two conversations (every round drafts, cuts 0.4, no guess)", deployed, true),
        ("two conversations, skips kept", Config { shared_skips: true, ..deployed }, true),
    ] {
        println!("\n{name}; {WINDOWS} windows a line");
        println!("   h |  rows tokens | guessed  right/g right/w rows/g   (rows, tokens: a window)");
        for h in [0.3, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95] {
            run(h, config, shared);
        }
    }
}
