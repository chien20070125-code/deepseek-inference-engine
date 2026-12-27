//! What the drafter says at every position of a reply, and what the trunk says there: the chances that `tools/flow` tries rules for drafts with.
//!
//! The reply is written in windows of one row. At each position the drafter makes its block along the text that came (its drafts are the tokens that came, whatever it
//! would have drawn), and once more behind each place where a draft of its own would have been refused.

use crate::Engine;
use ds_cuda::dspark::{Draft, BLOCK, TOP};
use ds_sample::{Sampler, SamplerConfig};
use ds_spec::{uniform, Dist, Stream};

/// First word of the record of a reply.
pub const MAGIC: u32 = 0x3143_4c46;

impl Engine {
    /// Write up to `n` tokens behind what a seat holds and `first`, the token that follows it, each drawn as `sampling` says; the drafts at `draft_temp`. `out` gets
    /// [`MAGIC`], the number of positions, [`BLOCK`] and [`TOP`], then for each position (all numbers have 4 bytes):
    /// - the [`BLOCK`] tokens that came after it, and how likely the trunk had each;
    /// - for each row of the block [`TOP`] times token, chance in the drafter's row, chance in the trunk's;
    /// - the confidence of each row;
    /// - for each row but the last: a draft that would have been refused there (or `u32::MAX`: none would), and the confidences of all rows if it is the draft.
    pub fn chances(&mut self, seat: usize, first: u32, n: usize, sampling: &SamplerConfig, draft_temp: f32, eos: Option<u32>, out: &mut Vec<u8>) -> Result<Vec<u32>, String> {
        let e = |e: ds_sample::SampleError| e.to_string();
        let mut sampler = Sampler::new(sampling.clone()).map_err(e)?;
        let p0 = self.pos(seat);
        let (mut text, mut said, mut places) = (vec![first], Vec::new(), 0u32);
        let at = out.len();
        [MAGIC, 0, BLOCK as u32, TOP as u32].iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        while places < n as u32 && text.last().copied() != eos {
            let k = text.len() - 1;
            let x = self.windows(seat, &text[k..], 1, false)?;
            let p = Dist::from_logits(&mut sampler, self.logits(&x.x)?, &text).map_err(e)?;
            text.push(p.draw(uniform(sampling.seed, (p0 + k + 1) as u64, Stream::Plain)));
            said.push(p);
            if let Some(k) = (k + 1).checked_sub(BLOCK) {
                self.place(seat, p0 + k, &text[k..], &said[k..], draft_temp, sampling.seed, out)?;
                places += 1;
            }
        }
        out[at + 4..at + 8].copy_from_slice(&places.to_le_bytes());
        Ok(text)
    }

    /// The position `pos` of the token `text[0]`; `said[i]`: what `text[i + 1]` was drawn from.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, seat: usize, pos: usize, text: &[u32], said: &[Dist], temp: f32, seed: u64, out: &mut Vec<u8>) -> Result<(), String> {
        let emb = self.host.embed(text[0])?;
        let d = self.drafter.as_mut().ok_or("no drafter")?;
        let mut block = |u: [f64; BLOCK]| -> Result<Draft, String> {
            d.start(seat, pos, text[0], &emb, 0.0, BLOCK, Some((temp, u)))?;
            d.wait()
        };
        let given = |t: u32| 1.0 + t as f64;
        let came = block(std::array::from_fn(|i| given(text[i + 1])))?;
        if came.tokens != text[1..] {
            return Err(format!("the drafter was given {:?} and drafted {:?}", &text[1..], came.tokens));
        }
        let rows: Vec<Dist> = came.from.iter().map(|f| Dist::from_pairs(f)).collect();
        let mut put = |x: [u8; 4]| out.extend_from_slice(&x);
        text[1..].iter().for_each(|t| put(t.to_le_bytes()));
        said.iter().zip(&text[1..]).for_each(|(p, &t)| put((p.prob(t) as f32).to_le_bytes()));
        for (q, p) in rows.iter().zip(said) {
            for (id, x) in q.iter().map(|(id, x)| (id, x)).chain(std::iter::repeat((u32::MAX, 0.0))).take(TOP) {
                put(id.to_le_bytes());
                put((x as f32).to_le_bytes());
                put((p.prob(id) as f32).to_le_bytes());
            }
        }
        came.conf.iter().for_each(|c| put(c.to_le_bytes()));
        for i in 0..BLOCK - 1 {
            let over: Vec<(u32, f32)> = rows[i].iter().map(|(id, x)| (id, (x - said[i].prob(id)).max(0.0) as f32)).collect();
            let wrong = over.iter().any(|o| o.1 > 0.0).then(|| Dist::from_pairs(&over).draw(uniform(seed, (pos * BLOCK + i) as u64, Stream::Rest)));
            let conf = match wrong {
                Some(w) => block(std::array::from_fn(|j| if j < i { given(text[j + 1]) } else if j == i { given(w) } else { uniform(seed, (pos + 1 + j) as u64, Stream::Draft) }))?.conf,
                None => came.conf.clone(),
            };
            put(wrong.unwrap_or(u32::MAX).to_le_bytes());
            conf.iter().for_each(|c| put(c.to_le_bytes()));
        }
        Ok(())
    }
}
