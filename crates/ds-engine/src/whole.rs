//! Whole texts through the whole trunk, for what every position leaves: what the drafter gets there, and what the trunk says about the next token. `dsrs gpu-generate --dump-taps` writes it down, for the
//! training of a drafter.
//!
//! A read takes several texts, each for itself (read.rs). While the worker has the rows of one read, the layers here make those of the next one.

use crate::read::{read_on, ReadOut};
use crate::rows::Taken;
use crate::stage::D;
use crate::{log, Engine};
use ds_cuda::dspark::{Draft, BLOCK, SEED_MAX};
pub use ds_cuda::likely::{Likely, TOP};
use ds_cuda::likely::LikelyHead;
use ds_cuda::stage::TAPS;
use ds_cuda::DqFmt;
use std::ops::Range;
use std::sync::Arc;

/// The texts of one read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Block {
    tokens: Vec<u32>,
    /// The rows of each text. Where a text has an odd length, a row follows that belongs to none: in some layers two positions share a compressed row.
    texts: Vec<Range<usize>>,
}

impl Block {
    /// Put a text behind the others, if there are no more than `most` rows then.
    pub fn add(&mut self, text: &[u32], most: usize) -> bool {
        let (at, n) = (self.tokens.len(), text.len());
        if n == 0 || at + n.next_multiple_of(2) > most {
            return false;
        }
        self.tokens.extend_from_slice(text);
        self.tokens.extend((n % 2 == 1).then(|| text[n - 1]));
        self.texts.push(at..at + n);
        true
    }

    pub fn texts(&self) -> &[Range<usize>] {
        &self.texts
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// What the rows of a block left.
pub struct Left {
    pub block: Block,
    /// The taps (parts 0 to 2), and the rows that go to the final norm.
    pub rows: Arc<Taken>,
    pub likely: Likely,
    /// All tokens there are.
    pub vocab: usize,
}

/// A block behind the layers here: its answer, or its number at the worker and how many messages it went in.
enum Half {
    Here(Arc<Taken>),
    There((u32, u32)),
}

impl Engine {
    /// Read the blocks that `next` gives and hand what they left to `done`, in their order. The conversations of all seats are gone then.
    pub fn whole(&mut self, next: &mut dyn FnMut() -> Option<Block>, done: &mut dyn FnMut(Left) -> Result<(), String>) -> Result<(), String> {
        let e = |e: ds_gguf::Error| e.to_string();
        let (out, norm) = (self.host.set.require_tensor("output.weight").map_err(e)?, self.host.set.require_tensor("output_norm.weight").map_err(e)?);
        let norm: Vec<f32> = self.host.set.read_tensor(norm).map_err(e)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let fmt = DqFmt::from_ggml(out.ty.id()).ok_or("output.weight: no format of the reader")?;
        let mut head = LikelyHead::new(&self.head.matrix(), fmt, self.head.vocab(), &norm, self.host.cfg.eps).map_err(|e| format!("no room for the output matrix in fp16: {e}"))?;
        let r = self.blocks(&mut head, next, done);
        self.reset();
        r
    }

    /// The same for one text in windows of `window` rows, for comparison: the taps of all positions, and all logits of each, by the matrix as it is in the file, handed to `each`.
    pub fn in_windows(&mut self, text: &[u32], window: usize, each: &mut dyn FnMut(usize, &[f32])) -> Result<[Vec<f32>; TAPS], String> {
        self.reset();
        let o = self.windows(0, text, window, true)?;
        for (p, x) in o.x.chunks(SEED_MAX * D).enumerate() {
            let v = self.head.vocab();
            self.logits(x)?.chunks_exact(v).enumerate().for_each(|(i, l)| each(p * SEED_MAX + i, l));
        }
        Ok(o.taps)
    }

    /// What the drafter writes behind each position of `text` from the second one on, by its best tokens, if the positions before it have left `taps`.
    pub fn drafts(&mut self, text: &[u32], taps: &[Vec<f32>; TAPS]) -> Result<Vec<Draft>, String> {
        let mut all = Vec::new();
        for p in 1..text.len() {
            self.seed(0, p - 1, &std::array::from_fn(|k| taps[k][(p - 1) * D..p * D].to_vec()), 1)?;
            let row = self.host.embed(text[p])?;
            let d = self.drafter.as_mut().ok_or("no drafter: --draft")?;
            d.start(0, p, text[p], &row, 0.0, BLOCK, None)?;
            all.push(d.wait()?);
        }
        Ok(all)
    }

    fn blocks(&mut self, head: &mut LikelyHead, next: &mut dyn FnMut() -> Option<Block>, done: &mut dyn FnMut(Left) -> Result<(), String>) -> Result<(), String> {
        let vocab = self.head.vocab();
        let mut finish = |block: Block, rows: Arc<Taken>| {
            let (v, s) = rows.part(TAPS, 0..rows.rows());
            let likely = head.run(v, s)?;
            log(|| format!("whole: likely tokens of {} rows", s.len()));
            done(Left { block, rows, likely, vocab })
        };
        let mut away: Option<(u32, Block)> = None;
        loop {
            let new = next().map(|b| Ok::<_, String>((self.half(&b)?, b))).transpose()?;
            let last = new.is_none();
            let back = match (away.take(), &mut self.remote) {
                (Some((number, b)), Some(m)) => Some((b, Arc::new(m.whole_ends(number, &self.cancel)?))),
                _ => None,
            };
            log(|| "whole: the worker's part is here".into());
            let mut here = None;
            match (new, &mut self.remote) {
                (Some((Half::There(w), b)), Some(m)) => {
                    m.whole_begins(w, b.texts.len(), b.tokens.len())?;
                    away = Some((w.0, b));
                }
                (Some((Half::Here(rows), b)), _) => here = Some((b, rows)),
                _ => {}
            }
            back.into_iter().chain(here).try_for_each(|(b, rows)| finish(b, rows))?;
            if last {
                return Ok(());
            }
        }
    }

    /// A block through the layers here.
    fn half(&mut self, b: &Block) -> Result<Half, String> {
        self.reset();
        let starts: Vec<usize> = b.texts.iter().map(|t| t.start).collect();
        let mut cuts = Vec::new();
        for s in self.stages.iter_mut().rev() {
            s.texts = starts.clone();
            cuts = s.read_begin(0, &b.tokens, self.read_block, false)?;
        }
        log(|| format!("whole: {} texts, {} rows, in blocks {cuts:?}", starts.len(), b.tokens.len()));
        let mut out = ReadOut::default();
        for r in cuts {
            let (first, rest) = self.stages.split_first_mut().ok_or("no stage")?;
            first.read_enter(r, None)?;
            let o = loop {
                self.remote.as_mut().map_or(Ok(()), |m| m.look())?;
                if let Some(o) = first.read_layer(&self.cancel)? {
                    break o;
                }
            };
            out.append(read_on(rest, 0, o, &self.cancel)?);
        }
        self.stages.iter_mut().try_for_each(|s| s.read_end(true))?;
        log(|| "whole: done here".into());
        match &mut self.remote {
            Some(m) => m.whole(&b.tokens, &starts, &out).map(Half::There),
            None => self.stages.last_mut().and_then(|s| s.left.take()).map(Half::Here).ok_or_else(|| "the last stage has left nothing".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_begin_at_even_rows() {
        let mut b = Block::default();
        assert!(b.add(&[1, 2, 3], 10) && b.add(&[4, 5], 10) && !b.add(&[6; 5], 10) && b.add(&[7; 3], 10) && !b.add(&[8], 10) && !b.add(&[], 10));
        assert_eq!((b.tokens(), b.texts()), (&[1, 2, 3, 3, 4, 5, 7, 7, 7, 7][..], &[0..3, 4..6, 6..9][..]));
    }
}
