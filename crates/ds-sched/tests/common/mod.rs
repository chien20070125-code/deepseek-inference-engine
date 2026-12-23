//! What the tests share: the expected text of a job, computed from the fake model alone (no scheduler, no store).
#![allow(dead_code)]

use ds_core::engine::{DoneReason, Job, JobHandle, Picture, PromptUnit, TokenOut};
use ds_sample::{Sampler, SamplerConfig};
use ds_sched::fake::Model;
use ds_sched::{token_seed, Row};
use ds_state::{Key128, PointPolicy, Store, StoreConfig};
use std::sync::Arc;

pub fn row(job: &Job, p: usize) -> Row {
    match job.prompt[p] {
        PromptUnit::Tok(t) => Row::Tok(t),
        PromptUnit::Pic { pic, idx, tok } => Row::Pic { picture: Arc::new(job.pictures[pic as usize].clone()), key: Key128::ZERO, idx, tok },
    }
}

pub fn picture(n: u8, span: u32) -> Picture {
    Picture { rgb: Arc::new(vec![n, n.wrapping_mul(7), 3]), w: 1, h: 1, span, key: Default::default() }
}

pub fn job(prompt: Vec<PromptUnit>, max_tokens: u32) -> Job {
    Job { prompt, pictures: Vec::new(), sampling: SamplerConfig::greedy(), max_tokens, stop_ids: Vec::new(), top_logprobs: 0 }
}

pub fn toks(ids: impl IntoIterator<Item = u32>) -> Vec<PromptUnit> {
    ids.into_iter().map(PromptUnit::Tok).collect()
}

/// The reply a fresh single run gives, with `fixed[k]` forced as token `k`.
pub fn expected(job: &Job, fixed: &[Option<u32>], vocab: usize, context: usize) -> (Vec<(u32, f32)>, DoneReason) {
    let mut m = Model::default();
    for p in 0..job.prompt.len() {
        m.push(&row(job, p));
    }
    let mut sampler = Sampler::new(job.sampling.clone()).unwrap();
    let mut ids: Vec<u32> = Vec::new();
    let mut out = Vec::new();
    if job.max_tokens == 0 {
        return (out, DoneReason::MaxTokens);
    }
    loop {
        let k = ids.len();
        let logits = m.logits(vocab);
        let id = fixed.get(k).copied().flatten().unwrap_or_else(|| {
            sampler.reseed(token_seed(job.sampling.seed, k));
            sampler.sample(&logits, &ids).unwrap().id
        });
        let z: f64 = logits.iter().map(|&x| (x as f64).exp()).sum();
        ids.push(id);
        out.push((id, (logits[id as usize] as f64 - z.ln()) as f32));
        if job.stop_ids.contains(&id) {
            return (out, DoneReason::Stop);
        }
        if ids.len() >= job.max_tokens as usize {
            return (out, DoneReason::MaxTokens);
        }
        if job.prompt.len() + ids.len() >= context {
            return (out, DoneReason::ContextFull);
        }
        m.push(&Row::Tok(id));
    }
}

pub fn matches(got: &[TokenOut], want: &[(u32, f32)]) -> bool {
    got.len() <= want.len() && got.iter().zip(want).all(|(g, w)| g.id == w.0 && (g.logprob - w.1).abs() < 1e-4)
}

pub fn ids(t: &[TokenOut]) -> Vec<u32> {
    t.iter().map(|t| t.id).collect()
}

/// Read what has arrived: tokens into `got`; the last event, if it came.
pub fn drain(h: &JobHandle, got: &mut Vec<TokenOut>, reading: &mut Vec<(u32, u32)>) -> Option<ds_core::engine::Event> {
    use ds_core::engine::Event;
    while let Ok(e) = h.events.try_recv() {
        match e {
            Event::Token(t) => got.push(t),
            Event::Reading { done, reused, .. } => reading.push((done, reused)),
            Event::Rewound { .. } => {}
            last => {
                assert!(h.events.try_recv().is_err(), "an event after the last one");
                return Some(last);
            }
        }
    }
    None
}

pub fn store(seats: usize, block: usize, stride: usize) -> Store {
    let mut cfg = StoreConfig { seats, block, points: PointPolicy::uniform(stride), ..Default::default() };
    cfg.cost.tail_rows = 0;
    Store::new(cfg)
}
