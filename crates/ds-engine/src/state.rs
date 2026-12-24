//! The state of a conversation, taken out of the GPUs and put back.
//!
//! A conversation can go on at position p when VRAM holds
//! - for every KV source the compressed rows and index keys of all positions before p. They never change, so they can be copied at any
//!   time ([`Stage::rows`]);
//! - for every layer the window rows of the 128 positions before p ([`Stage::window_rows`]). A layer has them for its newest 256 positions
//!   only, so p has to be chosen while it is new. A bulk read that is long enough needs them only in the layers before the last KV
//!   source: the rows it makes in later layers do not look back behind p (see [`crate::read::Span`]). It takes such states on its way;
//! - the drafter's window rows (without them it drafts worse for a while, the text stays right).
//!
//! p is even, so no compressor group is half full there.

use crate::read::SourceBytes;
use crate::stage::{Seat, Stage, RING};
use crate::Engine;
use ds_cuda::comp::GRP_SLOTS;
use ds_cuda::pack::{ring_parts, Fmt};
use ds_cuda::read;
use std::ffi::c_void;
use std::ops::Range;

/// Positions whose window rows belong to a state.
const BACK: usize = 128;
/// Bytes of a window row.
const ROW: usize = Fmt::Fp8.row_bytes();

/// The positions whose window rows belong to the state at `pos`.
pub fn back(pos: usize) -> Range<usize> {
    pos.saturating_sub(BACK)..pos
}

/// Rows of a KV source that lie in somebody else's memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceRef<'a> {
    pub layer: usize,
    /// Number of the first compressed row.
    pub first: usize,
    pub rows: &'a [u8],
    pub keys: &'a [u8],
}

impl<'a> SourceRef<'a> {
    pub fn len(&self) -> usize {
        self.rows.len() / Fmt::Fp4.row_bytes()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Only the compressed rows `n` (numbers as `first`), as far as they are there.
    pub fn part(self, n: Range<usize>) -> SourceRef<'a> {
        let end = self.first + self.len();
        let (a, b) = (n.start.clamp(self.first, end), n.end.clamp(self.first, end));
        let at = |w: usize| (a - self.first) * w..(b.max(a) - self.first) * w;
        SourceRef { first: a, rows: &self.rows[at(Fmt::Fp4.row_bytes())], keys: &self.keys[at(Fmt::Fp4p.row_bytes())], ..self }
    }
}

impl SourceBytes {
    pub fn view(&self) -> SourceRef<'_> {
        SourceRef { layer: self.layer, first: self.first, rows: &self.rows, keys: &self.keys }
    }
}

/// The compressed rows `n` of a source out of pieces that follow each other.
fn join<'a>(layer: usize, n: Range<usize>, pieces: impl Iterator<Item = SourceRef<'a>>) -> Result<SourceBytes, String> {
    let mut s = SourceBytes { layer, first: n.start, rows: Vec::with_capacity(n.len() * Fmt::Fp4.row_bytes()), keys: Vec::with_capacity(n.len() * Fmt::Fp4p.row_bytes()) };
    let mut at = n.start;
    for p in pieces.filter(|p| p.layer == layer).map(|p| p.part(n.clone())).filter(|p| !p.is_empty()) {
        if p.first != at {
            break;
        }
        s.rows.extend_from_slice(p.rows);
        s.keys.extend_from_slice(p.keys);
        at += p.len();
    }
    if at == n.end { Ok(s) } else { Err(format!("compressed rows {n:?} of layer {layer}: there up to {at}")) }
}

/// Window rows of the positions before `pos`, layer after layer. An empty part was not there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub pos: usize,
    /// Of the layers in this process: all of them, or those before the last KV source.
    pub here: Vec<u8>,
    /// Of the worker's layers.
    pub worker: Vec<u8>,
    pub drafter: Vec<u8>,
}

impl State {
    pub fn bytes(&self) -> usize {
        self.here.len() + self.worker.len() + self.drafter.len()
    }
}

/// What a bulk read leaves for the store: the compressed rows of `rows`, as far as they are not in the stages here or on the worker,
/// and the states it passed.
#[derive(Clone, Debug, Default)]
pub struct Left {
    pub seat: usize,
    pub rows: Range<usize>,
    pub sources: Vec<SourceBytes>,
    pub points: Vec<State>,
}

impl Seat {
    /// Can the conversation be cut back to its first `n` positions? The window rows are a ring, the compressor's inputs a smaller one, and a
    /// saved state brings only what the positions behind it need.
    pub fn holds(&self, n: usize) -> bool {
        let [rows, halves] = self.gone();
        n <= self.pos && (n == 0 || (n.saturating_sub(BACK) >= rows && (n % 2 == 0 || n > halves) && self.sees(n)))
    }

    /// Before which positions the two rings have lost what they held.
    fn gone(&self) -> [usize; 2] {
        [self.lost[0].max(self.top.saturating_sub(RING)), self.lost[1].max(self.top.saturating_sub(GRP_SLOTS))]
    }

    /// Cut it back to its first `n` positions, which it holds.
    pub fn cut(&mut self, n: usize) {
        if n == 0 {
            return *self = Seat::default();
        }
        // what comes after them is written anew before anybody looks for it
        self.lost = self.gone().map(|g| g.min(n));
        self.tokens.truncate(n);
        (self.pos, self.top) = (n, n);
    }

    /// Does position `n` find the window rows of the 127 positions before it, and the first half of its compressor group?
    pub fn sees(&self, n: usize) -> bool {
        self.from == 0 || n >= self.from + if self.short { BACK - 1 } else { 0 }
    }
}

impl Stage {
    /// Can a seat be cut back to its first `n` positions as it stands?
    pub fn holds(&self, seat: usize, n: usize) -> bool {
        self.seats.get(seat).is_some_and(|s| s.holds(n))
    }

    /// The window rows of the state at `pos`, for every layer here.
    pub fn window_rows(&self, seat: usize, pos: usize) -> Result<Vec<u8>, String> {
        if pos % 2 != 0 || !self.holds(seat, pos) {
            return Err(format!("seat {seat} has no state at position {pos}"));
        }
        let card = self.card(0)?;
        let at = back(pos);
        let mut v = Vec::with_capacity(self.layers.len() * at.len() * ROW);
        for i in 0..self.layers.len() {
            let ring = card.ring(i, seat)?;
            for (slot, _, n) in ring_parts(at.clone(), RING) {
                let a = v.len();
                v.resize(a + n * ROW, 0);
                // SAFETY: rows of the seat's ring, written by work launched before.
                unsafe { read::get(at_row(ring, slot, ROW), &mut v[a..])? };
            }
        }
        Ok(v)
    }

    /// The compressed rows of the positions `at`, for every KV source that is a layer here.
    pub fn rows(&self, seat: usize, at: Range<usize>) -> Result<Vec<SourceBytes>, String> {
        let mut v = Vec::new();
        for (l, store) in self.card(0)?.reader.stores.iter().filter(|s| self.layers.contains(&s.0)) {
            let r = self.host.cfg.ratios[*l];
            let (first, n) = (at.start / r, at.end / r - at.start / r);
            if seat >= self.seats.len() || first + n > store.max_rows() {
                return Err(format!("compressed rows of positions {at:?} of seat {seat}"));
            }
            let s = store.at(seat);
            let (mut rows, mut keys) = (vec![0u8; n * Fmt::Fp4.row_bytes()], vec![0u8; n * Fmt::Fp4p.row_bytes()]);
            // SAFETY: inside the seat's part of the store, as just checked.
            unsafe {
                read::get(at_row(s.rows, first, Fmt::Fp4.row_bytes()), &mut rows)?;
                read::get(at_row(s.keys, first, Fmt::Fp4p.row_bytes()), &mut keys)?;
            }
            v.push(SourceBytes { layer: *l, first, rows, keys });
        }
        Ok(v)
    }

    /// Compressed rows of a KV source for a seat; those of sources that no layer here reads are ignored.
    pub fn put_source(&mut self, seat: usize, s: SourceRef) -> Result<(), String> {
        for i in 0..self.cards.len() {
            let Some((_, store)) = self.card(i)?.reader.stores.iter().find(|x| x.0 == s.layer) else { return Ok(()) };
            let (r, k) = (Fmt::Fp4.row_bytes(), Fmt::Fp4p.row_bytes());
            let n = s.len();
            if seat >= self.seats.len() || s.rows.len() != n * r || s.keys.len() != n * k || s.first + n > store.max_rows() {
                return Err(format!("{n} compressed rows from {} on for seat {seat}", s.first));
            }
            let at = store.at(seat);
            // SAFETY: the rows lie inside the seat's part of the store, as just checked.
            unsafe {
                read::put(at_row(at.rows, s.first, r), s.rows)?;
                read::put(at_row(at.keys, s.first, k), s.keys)?;
            }
        }
        Ok(())
    }

    /// Make a seat stand behind its first `keep` positions and `tokens`. `window`: what [`Stage::window_rows`] gave there, or the first part
    /// of it, for the layers before the last KV source; then only a bulk read can follow that is long enough. The compressed rows from
    /// `keep` on come by [`Stage::put_source`].
    pub fn restore(&mut self, seat: usize, keep: usize, tokens: &[u32], window: &[u8]) -> Result<(), String> {
        let src = self.last_source();
        let early = self.layers.clone().filter(|&l| l < src).count();
        let pos = keep + tokens.len();
        let at = back(pos);
        let given = window.len() / (at.len() * ROW).max(1);
        if keep > self.seats.get(seat).ok_or("no such seat")?.pos || pos > self.max_pos || pos % 2 != 0 {
            return Err(format!("a state at position {pos}, of which the seat keeps {keep}"));
        }
        if window.len() != given * at.len() * ROW || (at.len() > 0 && ![0, early, self.layers.len()].contains(&given)) {
            return Err(format!("{} bytes of window rows for {} layers", window.len(), self.layers.len()));
        }
        for c in 0..self.cards.len() {
            let card = self.card(c)?;
            for (i, rows) in window.chunks_exact((at.len() * ROW).max(1)).enumerate() {
                let ring = card.ring(i, seat)?;
                for (slot, k, n) in ring_parts(at.clone(), RING) {
                    // SAFETY: rows of the seat's ring; no work of this seat is under way.
                    unsafe { read::put(at_row(ring, slot, ROW), &rows[k * ROW..(k + n) * ROW])? };
                }
            }
        }
        self.card(0)?;
        let s = &mut self.seats[seat];
        s.tokens.truncate(keep);
        s.tokens.extend_from_slice(tokens);
        (s.pos, s.top, s.from, s.lost) = (pos, pos, pos, [0; 2]);
        s.short = given < self.layers.len();
        Ok(())
    }
}

/// Address `n` rows of `bytes` behind `p`.
fn at_row(p: *mut c_void, n: usize, bytes: usize) -> *mut c_void {
    (p as *mut u8).wrapping_add(n * bytes) as *mut c_void
}

impl Engine {
    /// Can a conversation be cut back to its first `n` positions as it stands, here and on the worker?
    pub fn holds(&self, seat: usize, n: usize) -> bool {
        let blind = n > 0 && self.blind.get(seat) != Some(&false);
        !blind && self.stages.iter().all(|s| s.holds(seat, n)) && self.remote.as_ref().is_none_or(|r| n <= r.held(seat))
    }

    /// Keep what the bulk reads from now on leave for the store ([`Engine::take_left`]).
    pub fn keep_states(&mut self, on: bool) {
        self.keep_states = on;
    }

    /// What the last bulk read left. After a failed one that is all there is of the rows it had finished.
    pub fn take_left(&mut self) -> Option<Left> {
        self.left.take()
    }

    /// After a failed read: with the rows of the sources here, one piece per source.
    pub(crate) fn rest_of(&self, seat: usize, mut l: Left) -> Result<Left, String> {
        for s in &self.stages {
            l.sources.extend(s.rows(seat, l.rows.clone())?);
        }
        let mut layers: Vec<usize> = l.sources.iter().map(|s| s.layer).collect();
        layers.sort();
        layers.dedup();
        let all = layers.into_iter().map(|layer| {
            let r = self.host.cfg.ratios[layer];
            join(layer, l.rows.start / r..l.rows.end / r, l.sources.iter().map(|s| s.view()))
        });
        l.sources = all.collect::<Result<_, _>>()?;
        l.points.retain(|p| p.pos <= l.rows.end);
        Ok(l)
    }

    /// Copy the compressed rows of the positions `rows` out of a seat and, unless `pos` is 0, its state at `pos`. `left`: of the bulk
    /// read that made them, if it was one. No window of the seat may be under way.
    pub fn save(&mut self, seat: usize, rows: Range<usize>, pos: usize, left: Option<&Left>) -> Result<(Vec<SourceBytes>, State), String> {
        if rows.end > self.pos(seat) || pos > rows.end {
            return Err(format!("rows {rows:?} and a state at {pos}: the seat holds {} positions", self.pos(seat)));
        }
        if let Some(l) = left.filter(|l| l.seat != seat) {
            return Err(format!("what a read left in seat {} is not of the conversation in seat {seat}", l.seat));
        }
        // the first part of the rows that the worker reads was made here
        let made = left.filter(|l| !l.sources.is_empty() && l.rows.contains(&rows.start)).map_or(rows.start, |l| l.rows.end.min(rows.end));
        let number = match &mut self.remote {
            Some(m) => Some(m.save(seat, made..rows.end, pos)?),
            None => None,
        };
        let (mut sources, mut state) = (Vec::new(), State { pos, ..Default::default() });
        for s in &self.stages {
            sources.extend(s.rows(seat, rows.clone())?);
            if pos > 0 {
                state.here.extend(s.window_rows(seat, pos)?);
            }
        }
        if let Some(d) = self.drafter.as_mut().filter(|_| pos > 0) {
            state.drafter = d.window(seat, back(pos))?;
        }
        if let Some(n) = number {
            let (window, more) = self.remote.as_mut().ok_or("no worker")?.saved(n)?;
            state.worker = window;
            for m in &more {
                let r = self.host.cfg.ratios[m.layer];
                let pieces = left.iter().flat_map(|l| &l.sources).map(|s| s.view()).chain([m.view()]);
                sources.push(join(m.layer, rows.start / r..rows.end / r, pieces)?);
            }
        }
        Ok((sources, state))
    }

    /// Make a seat hold the first `state.pos` of `tokens`. `same`: so many of them it holds already. `sources`: the compressed rows of
    /// every KV source from position 0 on, in pieces. After an error the seat is empty.
    pub fn put_back(&mut self, seat: usize, tokens: &[u32], same: usize, sources: &[SourceRef], state: &State) -> Result<(), String> {
        let r = self.put_state(seat, tokens.get(..state.pos).ok_or("a state behind the end of the tokens")?, same, sources, state);
        if r.is_err() {
            self.truncate(seat, 0)?;
        }
        let layers = self.stages.iter().map(|s| s.layers().len()).sum::<usize>();
        let whole = state.here.len() == layers * back(state.pos).len() * ROW && (self.remote.is_none() || !state.worker.is_empty());
        self.blind[seat] = r.is_ok() && !whole;
        r
    }

    fn put_state(&mut self, seat: usize, tokens: &[u32], same: usize, sources: &[SourceRef], state: &State) -> Result<(), String> {
        let ratios = &self.host.cfg.ratios;
        for &l in self.host.cfg.kv_src.iter().filter(|&&l| ratios[l] > 0) {
            let there = sources.iter().filter(|s| s.layer == l).fold(0, |n, s| if s.first == n { n + s.len() } else { n });
            if there < state.pos / ratios[l] {
                return Err(format!("compressed rows of layer {l}: {there}, too few for a state at {}", state.pos));
            }
        }
        let from = |keep: usize| sources.iter().map(move |s| s.part(keep / ratios[s.layer]..usize::MAX)).filter(|s| !s.is_empty());
        if let Some(m) = &mut self.remote {
            let keep = same.min(m.held(seat)).min(tokens.len());
            let first = m.first_layer();
            m.load(seat, keep, &tokens[keep..], &from(keep).filter(|s| s.layer >= first).collect::<Vec<_>>(), &state.worker)?;
        }
        let mut here = &state.here[..];
        for s in &mut self.stages {
            let keep = same.min(s.pos(seat)).min(tokens.len());
            for x in from(keep) {
                s.put_source(seat, x)?;
            }
            let (window, rest) = here.split_at(here.len().min(s.layers().len() * back(state.pos).len() * ROW));
            s.restore(seat, keep, &tokens[keep..], window)?;
            here = rest;
        }
        if let Some(d) = self.drafter.as_mut().filter(|_| !state.drafter.is_empty()) {
            d.set_window(seat, back(state.pos), &state.drafter)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(first: usize, n: usize) -> SourceBytes {
        let fill = |w: usize| (first..first + n).flat_map(|i| vec![i as u8; w]).collect();
        SourceBytes { layer: 20, first, rows: fill(Fmt::Fp4.row_bytes()), keys: fill(Fmt::Fp4p.row_bytes()) }
    }

    #[test]
    fn pieces_of_a_source_are_cut_and_joined() {
        let (a, b, other) = (rows(3, 4), rows(7, 5), SourceBytes { layer: 14, ..rows(7, 1) });
        assert_eq!(a.view().part(5..usize::MAX), rows(5, 2).view());
        assert!(a.view().part(0..3).is_empty() && a.view().part(9..12).is_empty());
        let all = || [a.view(), other.view(), b.view()].into_iter();
        assert_eq!(join(20, 4..10, all()).unwrap(), rows(4, 6));
        assert_eq!(join(20, 9..9, all()).unwrap(), rows(9, 0));
        assert!(join(20, 4..13, all()).unwrap_err().contains("up to 12"));
        assert!(join(20, 2..5, all()).is_err());
    }

    #[test]
    fn how_far_a_seat_can_be_cut_back() {
        let new = Seat { pos: 100, top: 100, ..Default::default() };
        assert!((0..=100).filter(|n| n % 2 == 0).all(|n| new.holds(n)) && new.holds(99) && !new.holds(71) && !new.holds(101));
        let long = Seat { pos: 1010, top: 1010, ..Default::default() };
        assert!(long.holds(882) && !long.holds(880) && long.holds(995) && !long.holds(993));
        // from a state at 1,000: the first half of the group of position 999 was in another seat's memory
        let s = Seat { from: 1000, ..long };
        assert!(s.holds(1000) && s.holds(1001) && !s.holds(999) && !s.holds(998) && s.holds(0));
        let s = Seat { pos: 5000, top: 5000, from: 1000, short: true, ..Default::default() };
        assert!(!s.sees(1000) && !s.sees(1126) && s.sees(1127) && s.holds(4872) && !s.holds(4870));
        // another conversation goes on from the first two positions, and takes back a guess
        let mut s = Seat { pos: 90, top: 90, ..Default::default() };
        s.cut(2);
        (s.pos, s.top) = (31, 31);
        assert!(s.holds(29) && s.holds(17) && !s.holds(1));
    }

    /// Against two rings that remember which position was written last: what is said to be there is there, and nearly all that is there is
    /// said to be.
    #[test]
    fn a_seat_knows_what_its_rings_hold() {
        let mut x = 88172645463325252u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as usize % n
        };
        let (mut cuts, mut refused) = (0, 0);
        for _ in 0..300 {
            let (mut s, mut rows, mut halves) = (Seat::default(), [usize::MAX; RING], [usize::MAX; GRP_SLOTS]);
            for _ in 0..40 {
                // on: a window, or a long read; sometimes more is written than stays
                let n = if below(3) == 0 { below(600) } else { 1 + below(8) };
                let more = below(4);
                for p in s.pos..s.pos + n + more {
                    (rows[p % RING], halves[p % GRP_SLOTS]) = (p, p);
                }
                (s.pos, s.top) = (s.pos + n, s.top.max(s.pos + n + more));
                let there = |m: usize| (m.saturating_sub(BACK - 1)..m).all(|q| rows[q % RING] == q) && (m % 2 == 0 || halves[(m - 1) % GRP_SLOTS] == m - 1);
                for m in (0..=s.pos).filter(|&m| m < 40 || m + 300 > s.pos) {
                    assert!(!s.holds(m) || m == 0 || there(m), "position {m} of {} ({:?}, top {})", s.pos, s.lost, s.top);
                    refused += (there(m) && !s.holds(m)) as usize;
                }
                let to = if below(4) == 0 { below(s.pos + 1) } else { s.pos - below(s.pos.min(20) + 1) };
                if s.holds(to) {
                    s.cut(to);
                    cuts += 1;
                }
            }
        }
        assert!(cuts > 5000 && refused < 3 * cuts, "{cuts} cuts, {refused} refused without need");
    }
}
