//! What a model says about the token at one position: the distribution it is drawn from, and later its log-probability.

use ds_engine::write::{Next, Top};
use ds_sample::Sampler;
use ds_spec::Dist;

pub(crate) enum Line {
    /// The likely tokens; the token drawn is one of them.
    Likely(Top),
    All(Vec<f32>),
}

/// The distribution `sampler` draws from, and the line. `n`: so many of the best tokens will be asked for.
pub(crate) fn look(next: &Next, sampler: &mut Sampler, reply: &[u32], n: usize) -> Result<(Dist, Line), String> {
    let e = |e: ds_sample::SampleError| e.to_string();
    if let Next::Likely(Some(t), _, vocab) = next {
        if t.best.len() >= n {
            if let Some(d) = Dist::from_likely(sampler, &t.best, t.limit, t.rest, *vocab, reply).map_err(e)? {
                return Ok((d, Line::Likely((*t).clone())));
            }
        }
    }
    let all = next.all()?.into_owned();
    Ok((Dist::from_logits(sampler, &all, reply).map_err(e)?, Line::All(all)))
}

impl Line {
    /// The natural-log probability of `id` at temperature 1, before any filter, and the `n` best tokens with theirs.
    pub(crate) fn logprob(&self, id: u32, n: usize) -> Result<(f32, Vec<(u32, f32)>), String> {
        match self {
            Line::Likely(t) => {
                let best = t.best.first().ok_or("no likely token")?.1 as f64;
                let z = (t.best.iter().map(|x| (x.1 as f64 - best).exp()).sum::<f64>() + t.rest).ln();
                let lp = |l: f32| (l as f64 - best - z) as f32;
                let own = t.best.iter().find(|x| x.0 == id).ok_or_else(|| format!("token {id} is not one of the likely ones"))?.1;
                Ok((lp(own), t.best.iter().take(n).map(|&(i, l)| (i, lp(l))).collect()))
            }
            Line::All(l) => {
                let clean = |x: f32| if x.is_nan() { f64::NEG_INFINITY } else { (x as f64).min(f32::MAX as f64) };
                let own = *l.get(id as usize).ok_or_else(|| format!("token {id} is outside the vocabulary of {}", l.len()))?;
                let best = l.iter().map(|&x| clean(x)).fold(f64::NEG_INFINITY, f64::max);
                if best == f64::NEG_INFINITY {
                    return Err("the logits hold no number".into());
                }
                let z = l.iter().map(|&x| (clean(x) - best).exp()).sum::<f64>().ln();
                let lp = |x: f32| (clean(x) - best - z) as f32;
                let mut order: Vec<u32> = Vec::new();
                if n > 0 {
                    let by = |a: &u32, b: &u32| clean(l[*b as usize]).total_cmp(&clean(l[*a as usize])).then(a.cmp(b));
                    order = (0..l.len() as u32).collect();
                    if n < order.len() {
                        order.select_nth_unstable_by(n - 1, by);
                        order.truncate(n);
                    }
                    order.sort_unstable_by(by);
                }
                Ok((lp(own), order.into_iter().map(|i| (i, lp(l[i as usize]))).collect()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_sample::SamplerConfig;

    /// The short way and the long one agree about the draw and the probabilities.
    #[test]
    fn likely_tokens_say_the_same_as_all_logits() {
        let logits: Vec<f32> = (0..5000u32).map(|i| if i % 97 == 5 { 20.0 + (i % 11) as f32 * 0.7 } else { ((i * 7919) % 1000) as f32 / 500.0 }).collect();
        let mut best: Vec<(u32, f32)> = logits.iter().enumerate().filter(|x| *x.1 > 14.0).map(|(i, &l)| (i as u32, l)).collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let rest = logits.iter().filter(|&&l| l <= 14.0).map(|&l| ((l - best[0].1) as f64).exp()).sum();
        let top = Top { best, limit: 14.0, rest };
        let whole = || Ok(logits.clone());
        for (cfg, n) in [(SamplerConfig::greedy(), 0), (SamplerConfig { temperature: 0.8, top_p: 0.9, ..Default::default() }, 3), (SamplerConfig { temperature: 0.8, top_k: 40, ..Default::default() }, 200)] {
            let s = || Sampler::new(cfg.clone()).unwrap();
            let (a, x) = look(&Next::Likely(Some(&top), &whole, 5000), &mut s(), &[], n).unwrap();
            let (b, y) = look(&Next::All(&logits), &mut s(), &[], n).unwrap();
            assert_eq!(matches!(x, Line::Likely(_)), n < 100, "{n} best tokens");
            for u in [0.01, 0.4, 0.77, 0.999] {
                assert_eq!(a.draw(u), b.draw(u));
                let ((p, v), (q, w)) = (x.logprob(a.draw(u), n).unwrap(), y.logprob(a.draw(u), n).unwrap());
                assert!((p - q).abs() < 1e-4 && v.len() == n && v.iter().zip(&w).all(|(v, w)| v.0 == w.0 && (v.1 - w.1).abs() < 1e-4));
            }
        }
    }
}
