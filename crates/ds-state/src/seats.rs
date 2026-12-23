//! Seats (conversations active at once, bounded pool) and side buffers for guessed / speculative windows.

use crate::page::KvPage;
use crate::store::*;
use crate::unit::Unit;
use std::collections::VecDeque;
use std::sync::Arc;

pub struct SideBuf {
    pub seq: u64,
    pub spec: bool,
    pub units: Vec<Unit>,
    pub page: Option<Arc<dyn KvPage>>,
    pub points: Vec<NewPoint>,
}

pub struct SeatSlot {
    pub cur: NodeId,
    pub off: usize,
    pub busy: bool,
    pub last_used: u64,
    pub thin_pos: usize,
    pub pins: Vec<NodeId>,
    pub sides: VecDeque<SideBuf>,
    pub next_side: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SideId {
    pub seat: SeatId,
    pub seq: u64,
}

/// What `open_seat` decided (for the diagnostics line).
#[derive(Clone, Debug)]
pub struct SeatOpen {
    pub seat: SeatId,
    /// rows of the new prompt already in the seat's own KV (no copy needed)
    pub seat_reuse: usize,
    /// another conversation lost this seat
    pub evicted: bool,
}

impl Store {
    pub(crate) fn seat_ref(&self, seat: SeatId) -> Result<&SeatSlot, StateError> {
        self.seats.get(seat).and_then(|s| s.as_ref()).ok_or(StateError::BadSeat)
    }

    /// Committed length of the seat's conversation.
    pub fn seat_pos(&self, seat: SeatId) -> Result<usize, StateError> {
        let s = self.seat_ref(seat)?;
        Ok(self.n(s.cur).start + s.off)
    }
    pub fn seat_busy(&self, seat: SeatId) -> bool {
        self.seats.get(seat).and_then(|s| s.as_ref()).map_or(false, |s| s.busy)
    }
    pub fn seats_in_use(&self) -> usize {
        self.seats.iter().filter(|s| s.as_ref().map_or(false, |s| s.busy)).count()
    }
    pub fn seats_held(&self) -> usize {
        self.seats.iter().filter(|s| s.is_some()).count()
    }

    fn seat_path(&self, cur: NodeId) -> Vec<NodeId> {
        let mut v = Vec::new();
        let mut id = cur;
        while id != ROOT {
            v.push(id);
            id = self.n(id).parent.unwrap();
        }
        v.reverse();
        v
    }

    fn seat_reuse_with(&self, s: &SeatSlot, plan: &Resume) -> usize {
        let sp = self.seat_path(s.cur);
        let mut common = 0;
        while common < sp.len() && common < plan.path.len() && sp[common] == plan.path[common] {
            common += 1;
        }
        let pos = self.n(s.cur).start + s.off;
        let r = if common == sp.len() { pos } else { self.n(sp[common]).start };
        r.min(plan.match_len)
    }

    pub(crate) fn seat_move(&mut self, seat: SeatId, new_cur: NodeId, new_off: usize, _now: f64) {
        let old = self.seats[seat].as_ref().unwrap().cur;
        if old != new_cur {
            self.nm(old).refs -= 1;
            self.nm(new_cur).refs += 1;
        }
        let tick = self.tick;
        let s = self.seats[seat].as_mut().unwrap();
        s.cur = new_cur;
        s.off = new_off;
        s.last_used = tick;
        if old != new_cur {
            self.gc_if_dominated(old);
        }
    }

    fn seat_score(&self, s: &SeatSlot) -> f64 {
        let rows = (self.n(s.cur).start + s.off) as f64;
        let age = self.tick.saturating_sub(s.last_used) as f64;
        rows / (1.0 + age / self.cfg.seat_age_scale)
    }

    pub(crate) fn cheapest_idle_seat(&self) -> Option<usize> {
        let mut v: Option<(f64, usize)> = None;
        for (i, s) in self.seats.iter().enumerate() {
            if let Some(s) = s {
                if !s.busy {
                    let sc = self.seat_score(s);
                    if v.map_or(true, |(b, _)| sc < b) {
                        v = Some((sc, i));
                    }
                }
            }
        }
        v.map(|(_, i)| i)
    }

    pub(crate) fn release_seat_slot(&mut self, idx: usize) {
        if let Some(s) = self.seats[idx].take() {
            self.nm(s.cur).refs -= 1;
            self.gc_if_dominated(s.cur);
        }
    }

    /// Take a seat for a request whose resume plan is `plan`. Preference: the idle seat that already holds
    /// the most of the prompt; a free seat; else the idle seat that is cheapest to lose (rows weighted by
    /// age). A seat in use is never taken.
    pub fn open_seat(&mut self, plan: &Resume, now: f64) -> Result<SeatOpen, StateError> {
        if !self.plan_is_current(plan) {
            return Err(StateError::StalePlan);
        }
        let mut best_reuse: Option<(usize, usize, u64)> = None;
        let mut free: Option<usize> = None;
        let mut victim: Option<(f64, usize)> = None;
        for i in 0..self.seats.len() {
            match &self.seats[i] {
                None => {
                    if free.is_none() {
                        free = Some(i);
                    }
                }
                Some(s) if !s.busy => {
                    let r = self.seat_reuse_with(s, plan);
                    if r > 0 && best_reuse.map_or(true, |(_, br, bt)| (r, s.last_used) > (br, bt)) {
                        best_reuse = Some((i, r, s.last_used));
                    }
                    let rows = (self.n(s.cur).start + s.off) as f64;
                    let age = self.tick.saturating_sub(s.last_used) as f64;
                    let score = rows / (1.0 + age / self.cfg.seat_age_scale);
                    if victim.map_or(true, |(vs, _)| score < vs) {
                        victim = Some((score, i));
                    }
                }
                _ => {}
            }
        }
        let (idx, seat_reuse, evicted) = if let Some((i, r, _)) = best_reuse {
            (i, r, false)
        } else if let Some(i) = free {
            (i, 0, false)
        } else if let Some((_, i)) = victim {
            self.stats.seat_evictions += 1;
            (i, 0, true)
        } else {
            return Err(StateError::NoSeat);
        };
        // position the seat at the restore point
        let pos = plan.restore.pos;
        let (mut cur, mut off) = (ROOT, 0usize);
        if pos > 0 {
            for &id in &plan.path {
                let nd = self.n(id);
                if nd.start < pos && pos <= nd.start + nd.len() {
                    cur = id;
                    off = pos - nd.start;
                    break;
                }
            }
        }
        self.tick += 1;
        self.touch_path(&plan.path.clone(), now);
        // pin the matched path while the request runs: it cannot be evicted or merged under the plan
        for &id in &plan.path {
            self.nm(id).refs += 1;
        }
        self.nm(cur).refs += 1;
        self.release_seat_slot(idx);
        self.seats[idx] = Some(SeatSlot { cur, off, busy: true, last_used: self.tick, thin_pos: pos, pins: plan.path.clone(), sides: VecDeque::new(), next_side: 0 });
        self.stats.requests += 1;
        self.stats.prompt_rows += plan.n as u64;
        self.stats.matched_rows += plan.match_len as u64;
        self.stats.reread_rows += plan.reread as u64;
        self.last_activity = now;
        Ok(SeatOpen { seat: idx, seat_reuse, evicted })
    }

    /// The rows up to `pos` (at most the plan's match) are in the engine's seat already: go on behind them instead of behind the
    /// restore point. For the request that `open_seat` was called with this plan for.
    pub fn advance(&mut self, seat: SeatId, plan: &Resume, pos: usize, now: f64) -> Result<(), StateError> {
        if !self.seat_ref(seat)?.busy {
            return Err(StateError::NotBusy);
        }
        if pos > plan.match_len || pos < self.seat_pos(seat)? {
            return Err(StateError::BadPoint);
        }
        if let Some(&id) = plan.path.iter().find(|&&id| pos > self.n(id).start && pos <= self.n(id).start + self.n(id).len()) {
            let off = pos - self.n(id).start;
            self.seat_move(seat, id, off, now);
        }
        Ok(())
    }

    fn finish_request(&mut self, seat: SeatId, now: f64) -> Result<usize, StateError> {
        let tick = self.tick + 1;
        let s = self.seats.get_mut(seat).and_then(|s| s.as_mut()).ok_or(StateError::BadSeat)?;
        let dropped = s.sides.len() as u64;
        s.sides.clear();
        let pins = std::mem::take(&mut s.pins);
        s.busy = false;
        s.last_used = tick;
        self.tick = tick;
        for &id in &pins {
            self.nm(id).refs -= 1;
        }
        for &id in &pins {
            self.gc_if_dominated(id);
        }
        self.stats.side_discarded += dropped;
        self.last_activity = now;
        let pos = self.seat_pos(seat);
        self.enforce_caps();
        if self.cfg.flush_on_commit {
            self.flush_dirty();
        }
        pos
    }

    /// The request ended normally. The conversation stays on the seat (idle) for the next turn.
    pub fn end_request(&mut self, seat: SeatId, now: f64) -> Result<usize, StateError> {
        self.finish_request(seat, now)
    }

    /// The request was cancelled: windows in flight are discarded, everything committed stays.
    /// Returns the committed length.
    pub fn cancel(&mut self, seat: SeatId, now: f64) -> Result<usize, StateError> {
        self.finish_request(seat, now)
    }

    /// Give a seat back and forget its binding (its blocks stay in the store).
    pub fn release_seat(&mut self, seat: SeatId) -> Result<(), StateError> {
        if self.seat_busy(seat) {
            return Err(StateError::NotBusy);
        }
        self.seat_ref(seat)?;
        self.release_seat_slot(seat);
        Ok(())
    }

    // ---- side buffers ----

    pub fn side_begin(&mut self, seat: SeatId, spec: bool) -> Result<SideId, StateError> {
        let max = self.cfg.side_windows;
        // window ids are unique for the whole store: a late message of a finished request cannot name
        // the window of a request that later got the same seat
        let seq = self.side_counter;
        let s = self.seats.get_mut(seat).and_then(|s| s.as_mut()).ok_or(StateError::BadSeat)?;
        if !s.busy {
            return Err(StateError::NotBusy);
        }
        if s.sides.len() >= max {
            return Err(StateError::SideFull);
        }
        s.next_side += 1;
        s.sides.push_back(SideBuf { seq, spec, units: Vec::new(), page: None, points: Vec::new() });
        self.side_counter += 1;
        Ok(SideId { seat, seq })
    }

    /// Stage the rows of a guessed / speculative window. Nothing is visible to `plan` and the seat's
    /// committed length does not move until `side_commit`.
    pub fn side_stage(&mut self, id: SideId, units: &[Unit], page: Arc<dyn KvPage>, points: Vec<NewPoint>) -> Result<(), StateError> {
        let max_rows = self.cfg.side_rows;
        let s = self.seats.get_mut(id.seat).and_then(|s| s.as_mut()).ok_or(StateError::BadSeat)?;
        let sb = s.sides.iter_mut().find(|b| b.seq == id.seq).ok_or(StateError::SideUnknown)?;
        if sb.page.is_some() {
            return Err(StateError::AlreadyStaged);
        }
        if units.len() > max_rows {
            return Err(StateError::SideRows);
        }
        if page.rows() != units.len() {
            return Err(StateError::BadPage);
        }
        sb.units = units.to_vec();
        sb.page = Some(page);
        sb.points = points;
        Ok(())
    }

    /// Verdict accepted. Windows commit in order: only the oldest in flight can be committed.
    pub fn side_commit(&mut self, id: SideId, now: f64) -> Result<(), StateError> {
        let sb = {
            let s = self.seats.get_mut(id.seat).and_then(|s| s.as_mut()).ok_or(StateError::BadSeat)?;
            match s.sides.front() {
                None => return Err(StateError::SideUnknown),
                Some(f) if f.seq != id.seq => {
                    return Err(if s.sides.iter().any(|b| b.seq == id.seq) { StateError::SideOrder } else { StateError::SideUnknown })
                }
                _ => {}
            }
            s.sides.pop_front().unwrap()
        };
        let page = sb.page.ok_or(StateError::SideRows)?;
        self.commit_rows(id.seat, RowsCommit { units: &sb.units, page, points: sb.points }, now)?;
        self.stats.side_committed += 1;
        Ok(())
    }

    /// Miss, DISCARD or cancel: the window and every later one (computed on top of it) are dropped.
    /// Returns how many windows were dropped.
    pub fn side_discard(&mut self, id: SideId) -> Result<usize, StateError> {
        let s = self.seats.get_mut(id.seat).and_then(|s| s.as_mut()).ok_or(StateError::BadSeat)?;
        let at = s.sides.iter().position(|b| b.seq == id.seq).ok_or(StateError::SideUnknown)?;
        let n = s.sides.len() - at;
        s.sides.truncate(at);
        self.stats.side_discarded += n as u64;
        Ok(n)
    }

    pub fn side_in_flight(&self, seat: SeatId) -> usize {
        self.seats.get(seat).and_then(|s| s.as_ref()).map_or(0, |s| s.sides.len())
    }
}
