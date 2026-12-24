//! DeepSeek V4.1 as a [`Model`]: ds-engine with its conversation store and its writer.

use crate::eyes::Eyes;
use crate::{Model, Shown, Talk};
use ds_engine::sessions::{Files, Local, Open, Sessions, Unit};
use ds_engine::write::{Choose, Counts, Reply, Writer};
use ds_engine::{Engine, PictureRows};
use ds_sample::SamplerConfig;
use ds_spec::Config;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub struct DeepSeek {
    e: Engine,
    s: Sessions,
    w: Writer,
    /// Rules for drafts and guesses.
    config: Config,
    /// Most rows of a block of a read that has the model for itself.
    block: usize,
    open: Vec<Option<Open>>,
    /// The read that is under way.
    reading: Option<Reading>,
    /// None: pictures are refused.
    eyes: Option<Eyes>,
    dead: bool,
}

struct Reading {
    seat: usize,
    /// Up to where it goes.
    to: usize,
    /// None: the engine is at it. Before that its pictures are encoded.
    looks: Option<Looks>,
}

/// A prompt whose pictures are being encoded.
struct Looks {
    units: Vec<Unit>,
    ids: Vec<u32>,
    /// The next picture is the last one here.
    left: Vec<Shown>,
    rows: Vec<PictureRows>,
}

/// Most rows of a block of a read beside replies: its steps, during which they stand still, are shorter, and it takes less of the VRAM from
/// their experts.
const BESIDE: usize = 8192;

/// Are `n` positions read in windows, 3 ms each, rather than that they wait for the block of `rows` rows that is under way? Always if they are few, and more of them (up to
/// [`crate::core`]'s `QUICK`) beside a large block, which takes seconds.
fn beside(n: usize, rows: usize) -> bool {
    n <= 160 || rows >= 4096
}

/// So long the encoder works in one step.
const LOOK: Duration = Duration::from_millis(10);

impl DeepSeek {
    /// `max_bytes`: host memory for conversations that are not in a seat.
    pub fn new(mut e: Engine, config: Config, max_bytes: u64, eyes: Option<Eyes>) -> DeepSeek {
        let s = Sessions::new(&mut e, max_bytes);
        DeepSeek { open: vec![None; e.stages()[0].seats()], reading: None, block: e.read_block, e, s, w: Writer::default(), config, eyes, dead: false }
    }

    /// Read `ids` and write a little behind them, so that no request has to wait for kernels, libraries and work memory that are used for the
    /// first time. For an engine that has no conversations yet.
    pub fn warm_up(&mut self, ids: &[u32]) -> Result<(), String> {
        self.eyes.as_mut().map_or(Ok(()), Eyes::warm_up)?;
        let logits = self.e.read(0, ids)?;
        let first = ds_sample::argmax(&logits).ok_or("no finite logit")? as u32;
        // a sampled one, as most replies are: drafts that are drawn have kernels of their own
        self.w.add(&self.e, Reply::new(0, [ids, &[first]].concat(), 48, &SamplerConfig::default(), self.config))?;
        let mut choose = |_: usize, n: &ds_engine::write::Next, _: &[u32]| n.best().map(ds_spec::Dist::point);
        let mut n = 0;
        while n < 48 {
            n += self.w.step(&mut self.e, &mut choose)?.1.tokens.len();
        }
        self.w.end(&mut self.e, 0)?;
        self.e.take_left();
        self.e.reset();
        self.e.take_times();
        Ok(())
    }

    /// Keep the conversations on the disk too, in this folder here or, if it is None, in the one that the worker offers: [`Sessions::keep_on_disk`].
    pub fn keep_on_disk(&mut self, dir: Option<&Path>, identity: ds_state::Key128, max_bytes: u64) -> Result<String, String> {
        let files: Arc<dyn Files> = match dir {
            Some(d) => Arc::new(Local::new(d)),
            None => Arc::new(self.e.worker_folder().ok_or("there is no worker")?),
        };
        self.s.keep_on_disk(files, identity, max_bytes)
    }

    pub fn engine(&mut self) -> &mut Engine {
        &mut self.e
    }

    /// An error of the CUDA runtime stays: every later call fails too.
    fn seen<T>(&mut self, r: Result<T, String>) -> Result<T, String> {
        self.dead |= r.as_ref().is_err_and(|e| e.contains("CUDA error"));
        r
    }

    /// Windows since the last call, and the experts that the CPUs computed for them, here and on the worker. (Without a worker the windows are not counted.)
    fn windows(&mut self) -> (usize, [usize; 2]) {
        let here = self.e.take_times().cache.cpu_experts;
        let there = self.e.take_remote_times();
        (there.len(), [here as usize, there.iter().map(|t| t.work.cache.cpu_experts).sum::<u64>() as usize])
    }

    /// Most rows of a block of a read as things are.
    fn block(&self) -> usize {
        if self.w.replies().is_empty() { self.block } else { self.block.min(BESIDE) }
    }

    /// Encode the next picture, or some of it; after the last one the read begins.
    fn look(&mut self, seat: usize, to: usize, mut l: Looks) -> Result<Option<Vec<f32>>, String> {
        let eyes = self.eyes.as_mut().ok_or("this server takes no pictures")?;
        while let Some(p) = l.left.last() {
            match eyes.look(p, LOOK) {
                Ok(Some(rows)) => {
                    l.rows.push(PictureRows { at: p.at, rows });
                    l.left.pop();
                }
                Ok(None) => {
                    self.reading = Some(Reading { seat, to, looks: Some(l) });
                    return Ok(None);
                }
                Err(e) => {
                    // as after a read that failed: the seat is free
                    eyes.rest();
                    self.open[seat] = None;
                    let r = self.s.give_up(&mut self.e, seat).and(Err(e));
                    return self.seen(r);
                }
            }
        }
        eyes.rest();
        self.e.show(l.rows);
        let o = self.open[seat].ok_or("nothing is being read in this seat")?;
        self.e.read_block = self.block();
        let r = self.s.begin(&mut self.e, &o, &l.units, &l.ids, to);
        self.read_to(seat, to, r)
    }

    /// Give up the encoding of pictures, if that is what the read is at.
    fn look_away(&mut self) -> bool {
        let looks = matches!(self.reading, Some(Reading { looks: Some(_), .. }));
        if looks {
            self.reading = None;
            self.eyes.as_mut().unwrap().rest();
        }
        looks
    }

    /// A read has come to its end, or is under way (None).
    fn read_to(&mut self, seat: usize, to: usize, r: Result<Option<Vec<f32>>, String>) -> Result<Option<Vec<f32>>, String> {
        self.reading = matches!(r, Ok(None)).then_some(Reading { seat, to, looks: None });
        if self.reading.is_none() {
            self.e.show(Vec::new());
        }
        if let (Ok(Some(_)), Some(o)) = (&r, &mut self.open[seat]) {
            o.pos = to;
        }
        self.seen(r)
    }
}

impl Model for DeepSeek {
    fn seats(&self) -> usize {
        self.open.len()
    }

    fn context(&self) -> usize {
        self.e.max_pos()
    }

    fn open(&mut self, talk: Talk) -> Result<(usize, usize), String> {
        if !talk.pictures.is_empty() && self.eyes.is_none() {
            return Err("this server takes no pictures".into());
        }
        let o = self.s.open(&mut self.e, talk.units, talk.ids);
        let o = self.seen(o)?;
        self.open[o.seat] = Some(o);
        Ok((o.seat, o.pos))
    }

    fn read(&mut self, seat: usize, talk: Talk, to: usize) -> Result<Option<Vec<f32>>, String> {
        let o = self.open.get(seat).copied().flatten().ok_or("nothing is being read in this seat")?;
        if self.reading.is_some() {
            // beside another read: only what needs no memory of its own
            let r = self.s.begin(&mut self.e, &o, talk.units, talk.ids, to);
            if let (Ok(Some(_)), Some(o)) = (&r, &mut self.open[seat]) {
                o.pos = to;
            }
            return self.seen(r);
        }
        let of = |p: &&Shown| p.at < to && p.at + p.picture.span as usize > o.pos;
        let left: Vec<Shown> = talk.pictures.iter().rev().filter(of).cloned().collect();
        if !left.is_empty() {
            return self.look(seat, to, Looks { units: talk.units.to_vec(), ids: talk.ids.to_vec(), left, rows: Vec::new() });
        }
        self.e.read_block = self.block();
        let r = self.s.begin(&mut self.e, &o, talk.units, talk.ids, to);
        self.read_to(seat, to, r)
    }

    fn read_on(&mut self, wait: Duration) -> Result<Option<Vec<f32>>, String> {
        match self.reading.take().ok_or("no read is under way")? {
            Reading { seat, to, looks: Some(l) } => self.look(seat, to, l),
            Reading { seat, to, .. } => {
                let r = self.s.step(&mut self.e, wait);
                self.read_to(seat, to, r)
            }
        }
    }

    fn read_reached(&self) -> usize {
        match &self.reading {
            Some(Reading { seat, looks: Some(_), .. }) => self.open[*seat].map_or(0, |o| o.pos),
            _ => self.e.read_reached(),
        }
    }

    fn read_pause(&mut self) -> Result<Option<usize>, String> {
        let seat = self.reading.as_ref().ok_or("no read is under way")?.seat;
        if self.look_away() {
            return Ok(self.open[seat].map(|o| o.pos));
        }
        let r = self.s.pause(&mut self.e);
        if !matches!(r, Ok(None)) {
            self.reading = None;
            self.e.show(Vec::new());
        }
        if let (Ok(Some(at)), Some(o)) = (&r, &mut self.open[seat]) {
            o.pos = *at;
        }
        self.seen(r)
    }

    fn read_anew(&self) -> bool {
        let left = |to: usize| to.saturating_sub(self.e.read_reached());
        matches!(self.reading, Some(Reading { looks: None, to, .. }) if self.e.read_block != self.block() && left(to) > BESIDE)
    }

    fn read_begun(&self) -> Option<(usize, f64)> {
        self.e.read_begun()
    }

    fn read_stop(&mut self) -> Result<(), String> {
        let seat = self.reading.as_ref().ok_or("no read is under way")?.seat;
        self.open[seat] = None;
        if self.look_away() {
            return self.s.give_up(&mut self.e, seat);
        }
        self.reading = None;
        self.e.show(Vec::new());
        let r = self.s.stop(&mut self.e);
        self.seen(r)
    }

    fn quick(&self, seat: usize, talk: Talk) -> bool {
        let Some(o) = self.open[seat] else { return false };
        let rest = &talk.ids[o.pos..];
        !self.e.in_bulk(seat, rest) && beside(rest.len(), self.e.read_rows())
    }

    fn write(&mut self, seat: usize, tokens: Vec<u32>, room: usize, sampling: &SamplerConfig) -> Result<(), String> {
        if self.w.replies().is_empty() {
            self.windows(); // what was read before does not count
        }
        self.w.add(&self.e, Reply::new(seat, tokens, room, sampling, self.config))
    }

    fn step(&mut self, choose: &mut Choose) -> Result<(usize, Vec<u32>), String> {
        let r = self.w.step(&mut self.e, choose).map(|(seat, o)| (seat, o.tokens));
        self.seen(r)
    }

    fn stop(&mut self, seat: usize) -> Result<Counts, String> {
        let r = self.w.end(&mut self.e, seat).map(|r| r.counts);
        let (windows, on_cpu) = self.windows();
        self.seen(r).map(|c| Counts { meanwhile: windows.max(c.windows), on_cpu, ..c })
    }

    fn held(&self, seat: usize) -> usize {
        self.e.pos(seat)
    }

    fn cut(&mut self, seat: usize, n: usize) -> Result<bool, String> {
        self.e.go_back(seat, n)
    }

    fn told(&mut self, seat: usize, last: u32, ids: &[u32]) -> Result<Vec<f32>, String> {
        let r = self.e.told(seat, last, ids);
        self.seen(r)
    }

    fn close(&mut self, seat: usize, units: &[Unit]) -> Result<(), String> {
        self.open[seat] = None;
        let r = self.s.close(&mut self.e, seat, units);
        self.seen(r)
    }

    fn give_up(&mut self, seat: usize) -> Result<(), String> {
        self.open[seat] = None;
        self.s.give_up(&mut self.e, seat)
    }

    fn dead(&self) -> bool {
        self.dead
    }
}

#[cfg(test)]
mod tests {
    use super::beside;

    #[test]
    fn few_positions_never_wait_and_more_only_for_a_small_block() {
        assert!(beside(1, 0) && beside(160, 1900) && beside(161, 4096) && beside(512, 32768));
        assert!(!beside(161, 0) && !beside(161, 4095));
    }
}
