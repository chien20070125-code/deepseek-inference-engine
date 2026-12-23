//! The first resident set: which experts get VRAM, from a use-count file if there is one, else evenly.
//!
//! Use-count file (text): `#` starts a comment line; every other line is `layer expert count` in decimal,
//! layer and expert counted from 0. An expert that is not listed has count 0. A pair may appear once.
//!
//! ```text
//! # decode picks since the last start
//! 0 17 5321
//! 0 201 88
//! ```

use crate::model::ModelFacts;

#[derive(Clone, Debug, PartialEq)]
pub struct UseCounts {
    /// `[layer][expert]`
    pub counts: Vec<Vec<u64>>,
}

impl UseCounts {
    pub fn zero(facts: &ModelFacts) -> UseCounts {
        UseCounts { counts: facts.layers.iter().map(|l| vec![0; l.n_experts]).collect() }
    }

    pub fn parse(text: &str, facts: &ModelFacts) -> Result<UseCounts, String> {
        let mut out = UseCounts::zero(facts);
        let mut seen: Vec<Vec<bool>> = facts.layers.iter().map(|l| vec![false; l.n_experts]).collect();
        for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let bad = |why: &str| Err(format!("line {}: {why}", i + 1));
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let v: Vec<u64> = line.split_whitespace().map_while(|w| w.parse().ok()).collect();
            if v.len() != 3 || line.split_whitespace().count() != 3 {
                return bad("expected `layer expert count`");
            }
            let (l, e) = (v[0] as usize, v[1] as usize);
            if out.counts.get(l).is_none_or(|x| e >= x.len()) {
                return bad("no such layer and expert in this model");
            }
            if std::mem::replace(&mut seen[l][e], true) {
                return bad("this expert is listed twice");
            }
            out.counts[l][e] = v[2];
        }
        Ok(out)
    }

    pub fn to_text(&self) -> String {
        let mut s = String::from("# ds-plan use counts: layer expert count\n");
        for (l, layer) in self.counts.iter().enumerate() {
            for (e, &c) in layer.iter().enumerate().filter(|(_, &c)| c > 0) {
                s.push_str(&format!("{l} {e} {c}\n"));
            }
        }
        s
    }
}

/// All trunk experts, the one most worth a VRAM slot first: uses per byte; among equals one expert of every layer
/// in turn, so that without counts the layers get the same number.
#[derive(Clone, Debug)]
pub struct Ranking {
    pub order: Vec<(u16, u16)>,
}

impl Ranking {
    pub fn new(facts: &ModelFacts, counts: &UseCounts) -> Ranking {
        // (uses, blob bytes, rank inside the layer, layer, expert)
        let mut all: Vec<(u64, u64, u16, u16, u16)> = Vec::new();
        for (l, layer) in facts.layers.iter().enumerate() {
            let Some(x) = &layer.expert else { continue };
            let count = |e: usize| counts.counts.get(l).and_then(|c| c.get(e)).copied().unwrap_or(0);
            let mut ids: Vec<usize> = (0..layer.n_experts).collect();
            ids.sort_by_key(|&e| (std::cmp::Reverse(count(e)), e));
            all.extend(ids.iter().enumerate().map(|(rank, &e)| (count(e), x.blob_bytes().max(1), rank as u16, l as u16, e as u16)));
        }
        all.sort_by(|a, b| {
            let (da, db) = (a.0 as u128 * b.1 as u128, b.0 as u128 * a.1 as u128);
            db.cmp(&da).then((a.2, a.3, a.4).cmp(&(b.2, b.3, b.4)))
        });
        Ranking { order: all.into_iter().map(|x| (x.3, x.4)).collect() }
    }
}
