//! Which experts of one device sit in which VRAM slot. No CUDA: the caller does the copies this returns.
//!
//! Experts are ids `0..n` (the caller's numbering). Each belongs to a size class; a class has its own slots.
//! Slot numbers are global: first a part of the slots of class 0, of class 1, and so on, then the rest of class 0, of class 1, ...
//!
//! Host memory may be too small for all experts. Then some have their only copy in VRAM and stay there, until
//! [`ExpertCache::plan_saves`] gives them the place of another one that is in VRAM as well; and some are in neither, which should be the
//! least used ones.
//!
//! Plans are made between windows, when nothing reads the slots. [`ExpertCache::plan`] marks a slot's old expert absent at once and
//! the new one present only at [`ExpertCache::copy_done`].
//!
//! While a window runs, experts may only come, into slots that were free when it began ([`ExpertCache::take`], [`ExpertCache::plan_beside`]): slots become
//! free between windows alone, so the table that the window has names none of them, and what it names stays where it is until it is over.

use crate::{Error, Result};
use std::ops::Range;

/// Table value of an expert that is not (yet) in VRAM.
pub const NO_SLOT: i32 = -1;

#[derive(Clone, Copy, Debug)]
pub struct ClassCfg {
    pub slot_bytes: u64,
    pub slots: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct CacheConfig {
    /// What is left of a use after one more token.
    pub keep: f32,
    /// An expert takes the slot of another one if it has more than this many recent uses more.
    pub bonus: f32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig { keep: 0.99, bonus: 1.0 }
    }
}

/// Copy expert `expert` from host memory into `slot`, then call `copy_done(expert)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub expert: u32,
    pub slot: u32,
    pub evicted: Option<u32>,
}

/// Copy expert `expert` from `slot` (None: from the files) to host memory, over the copy of `instead_of`, then call `saved(expert)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Save {
    pub expert: u32,
    pub slot: Option<u32>,
    pub instead_of: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Free,
    /// Holds (or is being filled with) this expert.
    Held(u32),
    Lent,
    GivenUp,
}

struct Class {
    /// Its slots. The second pieces of all classes follow each other: that place can be lent as a whole.
    front: Range<u32>,
    back: Range<u32>,
    experts: Vec<u32>,
}

impl Class {
    fn slots(&self) -> impl DoubleEndedIterator<Item = u32> {
        self.front.clone().chain(self.back.clone())
    }
}

pub struct ExpertCache {
    cfg: CacheConfig,
    classes: Vec<Class>,
    class_of: Vec<u8>,
    slots: Vec<Slot>,
    /// Slot holding (or receiving) each expert.
    place: Vec<i32>,
    table: Vec<i32>,
    /// Has a copy in host memory, so that its slot can go to another one.
    host: Vec<bool>,
    /// On its way there.
    saving: Vec<bool>,
    /// Slots of each class to keep free ([`ExpertCache::keep_free`]), and the ones that were free at the last [`ExpertCache::make_room`].
    spare: Vec<u32>,
    ready: Vec<Vec<u32>>,
    /// By class the least used experts, the least used first, chosen while a window ran: they go next ([`ExpertCache::leave`]).
    leaving: Vec<Vec<u32>>,
    /// Recent uses, in units of `one`: instead of every old use shrinking with each token, a new one weighs more.
    heat: Vec<f32>,
    one: f32,
}

impl ExpertCache {
    /// `front[c]`: how many slots of class `c` come before the place that can be lent; `class_of[e]` = size class of expert `e`.
    pub fn new(cfg: CacheConfig, classes: &[ClassCfg], front: &[u32], class_of: &[u8]) -> ExpertCache {
        let mut first = 0;
        let mut next = |n: u32| {
            first += n;
            first - n..first
        };
        let mut cl: Vec<Class> = front.iter().map(|&n| Class { front: next(n), back: 0..0, experts: Vec::new() }).collect();
        cl.iter_mut().zip(classes).zip(front).for_each(|((k, c), &n)| k.back = next(c.slots - n));
        for (e, &c) in class_of.iter().enumerate() {
            cl[c as usize].experts.push(e as u32);
        }
        let n = class_of.len();
        ExpertCache {
            cfg,
            spare: vec![0; cl.len()],
            ready: vec![Vec::new(); cl.len()],
            leaving: vec![Vec::new(); cl.len()],
            classes: cl,
            class_of: class_of.to_vec(),
            slots: vec![Slot::Free; first as usize],
            place: vec![NO_SLOT; n],
            table: vec![NO_SLOT; n],
            host: vec![true; n],
            saving: vec![false; n],
            heat: vec![0.0; n],
            one: 1.0,
        }
    }

    /// Slot counts per class for `budget` bytes, in proportion to the bytes of each class's experts.
    /// `window[c]` = the most different experts of class `c` that one window can pick (per layer of the class:
    /// min(top-k x tokens, experts)); a budget that gives a class fewer slots than that is refused.
    pub fn split_budget(budget: u64, class_bytes: &[u64], experts: &[u32], window: &[u32]) -> Result<Vec<ClassCfg>> {
        let total: u128 = class_bytes.iter().zip(experts).map(|(&b, &n)| b as u128 * n as u128).sum();
        if class_bytes.len() != experts.len() || window.len() != experts.len() {
            return Err(Error::Bad("class_bytes, experts and window need one entry per class".into()));
        }
        (0..experts.len())
            .map(|c| {
                let (b, n) = (class_bytes[c], experts[c]);
                let slots = if total == 0 { 0 } else { (budget as u128 * n as u128 / total).min(n as u128) as u32 };
                if slots < window[c].min(n) {
                    return Err(Error::Bad(format!("expert budget of {budget} bytes gives class {c} {slots} slots, one window needs {}", window[c].min(n))));
                }
                Ok(ClassCfg { slot_bytes: b, slots })
            })
            .collect()
    }

    /// Expert -> slot, [`NO_SLOT`] if absent: what the kernels read.
    pub fn table(&self) -> &[i32] {
        &self.table
    }

    /// `expert` has no copy in host memory.
    pub fn not_in_host(&mut self, expert: u32) {
        self.host[expert as usize] = false;
    }

    /// Its recent uses.
    pub fn heat(&self, expert: u32) -> f32 {
        self.heat[expert as usize] / self.one
    }

    /// Start counts (a decode profile), so that the first `plan` fills something sensible.
    pub fn seed(&mut self, counts: &[f32]) {
        self.heat.iter_mut().zip(counts).for_each(|(h, c)| *h += c * self.one);
    }

    /// `tokens` new tokens: earlier uses count less.
    fn age(&mut self, tokens: u32) {
        let left = (self.cfg.keep as f64).powf(tokens as f64);
        let one = self.one as f64 / left;
        if one < 1e30 {
            self.one = one as f32;
        } else {
            let k = (left / self.one as f64) as f32;
            self.heat.iter_mut().for_each(|h| *h *= k);
            self.one = 1.0;
        }
    }

    /// `tokens` tokens are read in bulk: follow with [`count_read`](Self::count_read) for the experts they use.
    pub fn begin_read(&mut self, tokens: u32) {
        self.age(tokens);
    }

    /// Uses (expert, how often) by the tokens of a read from `far` to `near` tokens before its end, weighed as if they were spread
    /// evenly over them.
    pub fn count_read(&mut self, uses: impl Iterator<Item = (u32, u32)>, far: u32, near: u32) {
        let keep = self.cfg.keep as f64;
        let rate = -keep.ln();
        let w = if rate <= 0.0 || far <= near { 1.0 } else { (keep.powf(near as f64) - keep.powf(far as f64)) / (rate * (far - near) as f64) } as f32;
        for (e, n) in uses {
            self.heat[e as usize] += n as f32 * w * self.one;
        }
    }

    /// A window of `tokens` new tokens used the experts `picks` (repeats count).
    pub fn count(&mut self, picks: &[u32], tokens: u32) {
        self.count_weighed(picks.iter().map(|&e| (e, 1.0)), tokens);
    }

    /// The same, each use with a weight.
    pub fn count_weighed(&mut self, picks: impl Iterator<Item = (u32, f32)>, tokens: u32) {
        self.age(tokens);
        picks.for_each(|(e, w)| self.heat[e as usize] += w * self.one);
    }

    /// From now on so many slots of each class stay free for the experts that a running window is about to need. A small class keeps fewer.
    pub fn keep_free(&mut self, slots: &[u32]) {
        self.spare = self.classes.iter().zip(slots).map(|(c, &n)| n.min(c.slots().count() as u32 / 4)).collect();
    }

    /// The free slots of a class.
    fn free(&self, class: usize) -> Vec<u32> {
        self.classes[class].slots().filter(|&s| self.slots[s as usize] == Slot::Free).collect()
    }

    /// Between windows: drop the least used experts until every class has its free slots again; returns them.
    pub fn make_room(&mut self) -> Vec<u32> {
        let mut out = Vec::new();
        for c in 0..self.classes.len() {
            self.leaving[c].clear();
            let mut free = self.free(c);
            let need = (self.spare[c] as usize).saturating_sub(free.len());
            if need > 0 {
                for e in self.most(&self.classes[c], need, true, f32::NEG_INFINITY, |e| self.table[e] != NO_SLOT && self.host[e]) {
                    let slot = self.place[e as usize] as u32;
                    self.drop_slot(slot);
                    free.push(slot);
                    out.push(e);
                }
            }
            self.ready[c] = free;
        }
        out
    }

    /// Is it neither in VRAM nor on its way there, with a copy in host memory?
    pub fn lacks(&self, expert: u32) -> bool {
        self.place[expert as usize] == NO_SLOT && self.host[expert as usize]
    }

    /// While a window runs: a free slot for an expert that VRAM [`lacks`](Self::lacks). The slot was free when the window began.
    pub fn take(&mut self, expert: u32) -> Option<Copy> {
        let e = expert as usize;
        if !self.lacks(expert) {
            return None;
        }
        while let Some(slot) = self.ready[self.class_of[e] as usize].pop() {
            if self.slots[slot as usize] == Slot::Free {
                self.slots[slot as usize] = Slot::Held(expert);
                self.place[e] = slot as i32;
                return Some(Copy { expert, slot, evicted: None });
            }
        }
        None
    }

    /// While a window runs: at most `max` of the copies that [`plan`](Self::plan) would start, into free slots; half of these stay for what the window itself
    /// will ask for. Nothing is dropped, because the window may use it. Who has to make room is only chosen, and goes when it is over ([`leave`](Self::leave)).
    pub fn plan_beside(&mut self, max: usize) -> Vec<Copy> {
        let mut moves: Vec<(f32, u32, u32)> = Vec::new(); // gain, expert, one that leaves
        for c in 0..self.classes.len() {
            let (class, free) = (&self.classes[c], self.free(c));
            // more than are free at the end of a window, since some will be in use by then
            let least = self.most(class, 2 * self.spare[c] as usize, true, f32::NEG_INFINITY, |e| self.table[e] != NO_SLOT && self.host[e]);
            let absent = self.most(class, max.min(free.len().div_ceil(2)), false, self.cfg.bonus * self.one, |e| self.place[e] == NO_SLOT && self.host[e]);
            moves.extend(self.pairs(absent, |k| least[..k.min(least.len())].to_vec()));
            (self.ready[c], self.leaving[c]) = (free, least);
        }
        if moves.len() > max {
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            moves.truncate(max);
        }
        moves.into_iter().filter_map(|m| self.take(m.1)).collect()
    }

    /// Between windows: of the experts that were chosen while the last one ran, as many go as it takes until every class has its free slots again; returns them.
    /// `stays`: has the last window used it? (That is not counted yet.)
    pub fn leave(&mut self, stays: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for c in 0..self.classes.len() {
            for e in std::mem::take(&mut self.leaving[c]) {
                if self.ready[c].len() >= self.spare[c] as usize {
                    break;
                }
                // its copy in host memory may have been given away since
                if self.here(e) && self.host[e as usize] && !stays(e) {
                    let slot = self.place[e as usize] as u32;
                    self.drop_slot(slot);
                    self.ready[c].push(slot);
                    out.push(e);
                }
            }
        }
        out
    }

    /// May the slot's content be dropped or overwritten now?
    fn movable(&self, slot: u32) -> bool {
        match self.slots[slot as usize] {
            Slot::Free => true,
            Slot::Held(e) => self.here(e) && self.host[e as usize],
            Slot::Lent | Slot::GivenUp => false,
        }
    }

    /// Is it in VRAM (not only on its way)?
    fn here(&self, expert: u32) -> bool {
        self.table[expert as usize] != NO_SLOT
    }

    /// Of the experts of a class with more uses than `over` for which `f` holds: the `k` most used ones, the most used first; `least`: the least
    /// used ones, the least used first. This runs between two windows, several times over thousands of experts, so nearly all of them have to
    /// drop out at the first look, which is at their uses.
    fn most(&self, c: &Class, k: usize, least: bool, over: f32, f: impl Fn(usize) -> bool) -> Vec<u32> {
        let mut v: Vec<(f32, u32)> = Vec::new(); // the last one is the first to go
        if k == 0 {
            return Vec::new();
        }
        let before = |a: (f32, u32), b: (f32, u32)| if least { a.0 < b.0 } else { a.0 > b.0 } || a.0 == b.0 && a.1 < b.1;
        // many are wanted when everything is filled: at the start, after a read
        if k > 64 {
            v.extend(c.experts.iter().map(|&e| (self.heat[e as usize], e)).filter(|x| x.0 > over && f(x.1 as usize)));
            let by = |a: &(f32, u32), b: &(f32, u32)| if before(*a, *b) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater };
            if k < v.len() {
                v.select_nth_unstable_by(k - 1, by);
                v.truncate(k);
            }
            v.sort_unstable_by(by);
            return v.into_iter().map(|x| x.1).collect();
        }
        let mut last = if least { f32::INFINITY } else { f32::NEG_INFINITY };
        for &e in &c.experts {
            let h = self.heat[e as usize];
            if if least { h > last } else { h < last } || h <= over || !f(e as usize) {
                continue;
            }
            let at = v.partition_point(|&x| before(x, (h, e)));
            if at < k {
                v.truncate(k - 1);
                v.insert(at, (h, e));
                if v.len() == k {
                    last = v[k - 1].0;
                }
            }
        }
        v.into_iter().map(|x| x.1).collect()
    }

    /// Pairs of one of `up`, which are sorted, and one of `down(how many)` that is used less by more than the bonus, with the difference. Only
    /// experts with more recent uses than the bonus can be in a pair as the first one.
    fn pairs(&self, up: Vec<u32>, down: impl Fn(usize) -> Vec<u32>) -> Vec<(f32, u32, u32)> {
        if up.is_empty() {
            return Vec::new();
        }
        let gain = |a: u32, b: u32| self.heat[a as usize] - self.heat[b as usize];
        let down = down(up.len());
        up.into_iter().zip(down).map(|(a, b)| (gain(a, b), a, b)).take_while(|p| p.0 > self.cfg.bonus * self.one).collect()
    }

    /// At most `max` copies: free slots get the most used absent experts, then an absent expert replaces the least used movable one.
    /// `usize::MAX` fills everything (start, after a read). Experts without a host copy are left out.
    pub fn plan(&mut self, max: usize) -> Vec<Copy> {
        let mut moves: Vec<(f32, u32, u32)> = Vec::new(); // gain, expert, slot
        let bonus = self.cfg.bonus * self.one;
        for (c, &spare) in self.classes.iter().zip(&self.spare) {
            let mut free: Vec<u32> = c.slots().filter(|&s| self.slots[s as usize] == Slot::Free).collect();
            free.truncate(free.len().saturating_sub(spare as usize));
            // for a free slot any expert will do
            let any = !free.is_empty();
            let absent = self.most(c, max, false, if any { f32::NEG_INFINITY } else { bonus }, |e| self.place[e] == NO_SLOT && self.host[e]);
            let (first, rest) = absent.split_at(free.len().min(absent.len()));
            moves.extend(first.iter().zip(free).map(|(&e, s)| (f32::INFINITY, e, s)));
            let swaps = self.pairs(rest.to_vec(), |k| self.most(c, k, true, f32::NEG_INFINITY, |e| self.table[e] != NO_SLOT && self.host[e]));
            moves.extend(swaps.into_iter().map(|(gain, e, old)| (gain, e, self.place[old as usize] as u32)));
        }
        if moves.len() > max {
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            moves.truncate(max);
        }
        moves
            .into_iter()
            .map(|(_, expert, slot)| {
                let evicted = self.drop_slot(slot);
                self.slots[slot as usize] = Slot::Held(expert);
                self.place[expert as usize] = slot as i32;
                Copy { expert, slot, evicted }
            })
            .collect()
    }

    /// At most `max` copies to host memory. The least used experts whose only copy is in VRAM get the places of the most used ones there, so
    /// that the slots which can go to other experts are always those of the least used ones; and experts that are in neither memory
    /// replace less used ones that are not in VRAM.
    pub fn plan_saves(&mut self, max: usize) -> Vec<Save> {
        let mut moves: Vec<(f32, u32, u32)> = Vec::new(); // gain, expert, instead of
        if max == 0 || self.host.iter().all(|&h| h) {
            return Vec::new();
        }
        let bonus = self.cfg.bonus * self.one;
        for c in &self.classes {
            // in one of the lists above, with or without a copy in host memory: the most used ones, or the least used ones
            let of = |place: &[i32], there: bool, host: bool, k: usize, least: bool| {
                self.most(c, k, least, if least { -1.0 } else { bonus }, |e| (place[e] != NO_SLOT) == there && self.host[e] == host && !self.saving[e])
            };
            let here = self.pairs(of(&self.table, true, true, max, false), |k| of(&self.table, true, false, k, true));
            moves.extend(here.into_iter().map(|(gain, more, less)| (gain, less, more)));
            moves.extend(self.pairs(of(&self.place, false, false, max, false), |k| of(&self.place, false, true, k, true)));
        }
        if moves.len() > max {
            moves.sort_by(|a, b| b.0.total_cmp(&a.0));
            moves.truncate(max);
        }
        moves.into_iter().map(|(_, e, old)| self.save(e, old)).collect()
    }

    /// The copies back to host memory after which the place at the end can be lent. Nothing may be on its way.
    pub fn plan_loan(&mut self) -> Vec<Save> {
        let mut moves = Vec::new();
        for c in &self.classes {
            let held = |r: &Range<u32>, host: bool| {
                let at = |s: u32| if let Slot::Held(e) = self.slots[s as usize] { Some(e) } else { None };
                r.clone().filter_map(at).filter(|&e| self.here(e) && self.host[e as usize] == host).collect::<Vec<u32>>()
            };
            moves.extend(held(&c.back, false).into_iter().zip(held(&c.front, true)));
        }
        moves.into_iter().map(|(e, a)| self.save(e, a)).collect()
    }

    fn save(&mut self, expert: u32, instead_of: u32) -> Save {
        self.host[instead_of as usize] = false;
        self.saving[expert as usize] = true;
        Save { expert, slot: u32::try_from(self.table[expert as usize]).ok(), instead_of }
    }

    pub fn saved(&mut self, expert: u32) {
        self.saving[expert as usize] = false;
        self.host[expert as usize] = true;
    }

    pub fn copy_done(&mut self, expert: u32) {
        let e = expert as usize;
        self.table[e] = self.place[e];
    }

    fn drop_slot(&mut self, slot: u32) -> Option<u32> {
        let Slot::Held(e) = self.slots[slot as usize] else { return None };
        self.slots[slot as usize] = Slot::Free;
        self.place[e as usize] = NO_SLOT;
        self.table[e as usize] = NO_SLOT;
        Some(e)
    }

    /// The desktop needs VRAM: give up up to `n` slots from the top of a class, stopping at the first one in use. Returns the slots,
    /// ascending.
    pub fn give_up(&mut self, class: usize, n: u32) -> Vec<u32> {
        let mut got = Vec::new();
        for s in self.classes[class].slots().rev().collect::<Vec<_>>() {
            if got.len() == n as usize {
                break;
            }
            if matches!(self.slots[s as usize], Slot::Lent | Slot::GivenUp) {
                continue;
            }
            if !self.movable(s) {
                break;
            }
            self.drop_slot(s);
            self.slots[s as usize] = Slot::GivenUp;
            got.push(s);
        }
        got.reverse();
        got
    }

    /// The slots [`lend`](Self::lend) could take now: every run of them that is as long as possible.
    pub fn lendable(&self) -> Vec<Range<u32>> {
        let mut runs: Vec<Range<u32>> = Vec::new();
        for s in (0..self.slots.len() as u32).filter(|&s| self.movable(s)) {
            match runs.last_mut() {
                Some(r) if r.end == s => r.end += 1,
                _ => runs.push(s..s + 1),
            }
        }
        runs
    }

    /// Lend slots that follow each other, of one class or of neighbouring ones, to a long read; their experts are dropped.
    /// `enough(first, end)`: would these slots do? (If they do, so must any place around them.) Of the smallest places that do, the one
    /// whose experts were used least is taken. None: no place is free now.
    pub fn lend(&mut self, enough: impl Fn(u32, u32) -> bool) -> Option<Range<u32>> {
        let heat = |s: u32| match self.slots[s as usize] {
            Slot::Held(e) => self.heat[e as usize] as f64,
            _ => 0.0,
        };
        let mut best: Option<(f64, Range<u32>)> = None;
        for run in self.lendable() {
            let (mut to, mut sum) = (run.start, 0.0);
            for from in run.clone() {
                while to < run.end && (to < from || !enough(from, to)) {
                    sum += heat(to);
                    to += 1;
                }
                if !enough(from, to) {
                    break;
                }
                if best.as_ref().is_none_or(|b| sum < b.0) {
                    best = Some((sum, from..to));
                }
                sum -= heat(from);
            }
        }
        let (_, place) = best?;
        for s in place.clone() {
            self.drop_slot(s);
            self.slots[s as usize] = Slot::Lent;
        }
        Some(place)
    }

    /// The read is over: its slots are free again (call `plan(usize::MAX)` to refill).
    pub fn take_back(&mut self) {
        self.slots.iter_mut().filter(|s| **s == Slot::Lent).for_each(|s| *s = Slot::Free);
    }

    /// Get back up to `n` given-up slots of a class (lowest first).
    pub fn restore(&mut self, class: usize, n: u32) -> u32 {
        let given: Vec<u32> = self.classes[class].slots().filter(|&s| self.slots[s as usize] == Slot::GivenUp).take(n as usize).collect();
        given.iter().for_each(|&s| self.slots[s as usize] = Slot::Free);
        given.len() as u32
    }

    pub fn class_of(&self, expert: u32) -> usize {
        self.class_of[expert as usize] as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The short way to the most and the least used experts, which every window takes, finds those of the whole sorted list.
    #[test]
    fn most_is_the_start_of_the_sorted_list() {
        let n = 5000;
        let mut c = ExpertCache::new(CacheConfig::default(), &[ClassCfg { slot_bytes: 1, slots: 10 }, ClassCfg { slot_bytes: 1, slots: 10 }], &[5, 5], &(0..n).map(|e| (e % 3 == 0) as u8).collect::<Vec<_>>());
        let mut x = 88172645463325252u64;
        for round in 0..60 {
            for h in &mut c.heat {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *h = if round % 2 == 0 { (x % 40) as f32 } else { (x % 1_000_003) as f32 * 0.001 }; // many equal ones, or few
            }
            let f = |e: usize| (e * 7 + round) % 5 != 0;
            for (k, least, over) in [(1, true, f32::NEG_INFINITY), (4, false, 3.0), (16, true, -1.0), (64, false, f32::NEG_INFINITY), (65, true, -1.0), (900, false, 20.0), (0, true, 0.0)] {
                for class in &c.classes {
                    let mut all: Vec<u32> = class.experts.iter().copied().filter(|&e| f(e as usize) && c.heat[e as usize] > over).collect();
                    all.sort_by(|&a, &b| {
                        let o = c.heat[a as usize].total_cmp(&c.heat[b as usize]);
                        if least { o } else { o.reverse() }.then(a.cmp(&b))
                    });
                    all.truncate(k);
                    assert_eq!(c.most(class, k, least, over, f), all, "round {round}, {k} experts, the least used: {least}");
                }
            }
        }
    }
}
