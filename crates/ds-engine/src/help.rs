//! The CPU's part of a read. A read of some hundred tokens is bound by the bus: an expert of 8 MB is copied into VRAM for every one that a row wants,
//! and 40 % of them are wanted by one or two rows. In that time the CPU can compute such an expert from host memory, while
//! the bus brings the others.

use crate::experts::Experts;
use ds_cuda::read_moe::{Entry, Help, HelpRoom, D};
use ds_lane::{Arith, Lane, Pick, MAX_ROWS};
use std::ops::Range;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};

/// Rows of X that the CPU gets for one layer.
const ROOM: usize = 512;
/// Most experts of one call of the lane.
const EXPERTS: usize = 48;
/// Milliseconds of the CPU for an expert that one row wants, and for each further row, while the bus works too.
const FIRST_ROW: f32 = 0.15;
const NEXT_ROW: f32 = 0.05;

const ENDED: &str = "the thread for the CPU's part of a read has ended";

/// One call of the CPU's expert kernels: up to 8 rows (numbers among the rows of the work), and the experts that they want.
#[derive(Debug, PartialEq)]
struct Call {
    rows: Vec<usize>,
    /// An expert, and its weight for each of the rows (0: it is not wanted).
    experts: Vec<(usize, [f32; MAX_ROWS])>,
}

/// Put the experts together into calls: an expert is computed once, with all rows that want it. What comes out hangs on the entries alone, and so
/// do the sums.
fn calls(entries: &[Entry]) -> Vec<Call> {
    let mut groups: Vec<&[Entry]> = entries.chunk_by(|a, b| a.expert == b.expert).collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let mut v: Vec<Call> = Vec::new();
    for g in groups {
        let new = |c: &Call| g.iter().filter(|e| !c.rows.contains(&e.row)).count();
        let fits = |c: &&mut Call| c.experts.len() < EXPERTS && c.rows.len() + new(c) <= MAX_ROWS;
        // the call that has most of the rows already, then the fullest one
        let c = match v.iter_mut().filter(fits).min_by_key(|c| (new(c), MAX_ROWS - c.rows.len())) {
            Some(c) => c,
            None => {
                v.push(Call { rows: Vec::new(), experts: Vec::new() });
                v.last_mut().unwrap()
            }
        };
        let mut w = [0.0; MAX_ROWS];
        for e in g {
            let at = c.rows.iter().position(|&r| r == e.row).unwrap_or_else(|| {
                c.rows.push(e.row);
                c.rows.len() - 1
            });
            w[at] = e.w;
        }
        c.experts.push((g[0].expert, w));
    }
    v
}

/// How many of the experts the CPU takes that `rows` rows want each, fewest first, when `all` would be copied in `copy_ms` each: as many as it has done by the
/// time that the others are in VRAM.
fn share(rows: impl Iterator<Item = i32>, all: usize, copy_ms: f32) -> usize {
    let (mut cpu, mut n) = (0.0, 0);
    for r in rows {
        cpu += FIRST_ROW + NEXT_ROW * (r - 1) as f32;
        if cpu > copy_ms * (all - n - 1) as f32 {
            break;
        }
        n += 1;
    }
    n
}

/// What the thread has to do: `y[row] += w * expert(x[row])` for every expert of every call.
struct Work {
    lane: Arc<Mutex<Lane>>,
    calls: Vec<(Vec<usize>, Vec<Pick<'static>>)>,
    x: *const f32,
    y: *mut f32,
    rows: usize,
}
// SAFETY: whoever sends it waits until it is done, before the memory that it points to changes.
unsafe impl Send for Work {}

/// The thread that sees to the CPU's kernels while the one that reads launches the GPU's.
pub(crate) struct Desk {
    work: Sender<Work>,
    done: Receiver<Result<(), String>>,
    /// It has work.
    busy: bool,
}

/// It, and the memory in between.
pub(crate) struct Helper {
    pub desk: Desk,
    pub room: HelpRoom,
}

impl Helper {
    pub fn new() -> Result<Helper, String> {
        let room = HelpRoom::new(ROOM).map_err(|e| format!("page-locked memory for the CPU's part of a read: {e}"))?;
        let (work, todo) = channel::<Work>();
        let (tell, done) = channel();
        // it ends when the helper is dropped
        let run = move || todo.iter().map(compute).try_for_each(|r| tell.send(r));
        std::thread::Builder::new().name("read-help".into()).spawn(run).map_err(|e| e.to_string())?;
        Ok(Helper { desk: Desk { work, done, busy: false }, room })
    }
}

fn compute(w: Work) -> Result<(), String> {
    // SAFETY: `rows` rows each, which nobody else touches now.
    let (x, y) = unsafe { (std::slice::from_raw_parts(w.x, w.rows * D), std::slice::from_raw_parts_mut(w.y, w.rows * D)) };
    let row = |r: usize| -> Range<usize> { r * D..(r + 1) * D };
    y.fill(0.0);
    let mut lane = w.lane.lock().unwrap_or_else(PoisonError::into_inner);
    let (mut xs, mut ys) = (vec![0.0; MAX_ROWS * D], vec![0.0; MAX_ROWS * D]);
    for (rows, picks) in &w.calls {
        let n = rows.len() * D;
        for (to, &r) in xs.chunks_exact_mut(D).zip(rows) {
            to.copy_from_slice(&x[row(r)]);
        }
        lane.run(&xs[..n], picks, Arith::Exact, &mut ys[..n]).map_err(|e| e.to_string())?;
        for (from, &r) in ys.chunks_exact(D).zip(rows) {
            y[row(r)].iter_mut().zip(from).for_each(|(a, b)| *a += b);
        }
    }
    Ok(())
}

/// The CPU helps with layer `l` of a stage.
pub(crate) struct ByCpu<'a> {
    pub experts: &'a Experts,
    pub l: usize,
    pub desk: &'a mut Desk,
    /// Rows that fit into the memory in between.
    pub room: usize,
    pub lane: &'a Arc<Mutex<Lane>>,
    /// Milliseconds for a copy of an expert, or of what each card has of it.
    pub copy_ms: f32,
    /// Hears which experts are taken.
    pub tell: &'a dyn Fn(&[u8]),
}

impl Help for ByCpu<'_> {
    fn choose(&mut self, rows: &[i32], copy: &[u8], take: &mut [u8]) -> Result<(), String> {
        let copies = |e: &usize| copy[*e] == 1;
        let all = (0..rows.len()).filter(copies).count();
        // by the rows alone, not by where the experts are now: the same read has the same bits again
        let mut few: Vec<usize> = (0..rows.len()).filter(copies).filter(|&e| rows[e] as usize <= MAX_ROWS).collect();
        few.sort_by_key(|&e| rows[e]);
        let mut left = self.room as i32;
        for &e in &few[..share(few.iter().map(|&e| rows[e]), all, self.copy_ms)] {
            left -= rows[e];
            if left < 0 {
                break;
            }
            take[e] = 1;
        }
        (self.tell)(take);
        Ok(())
    }

    fn start(&mut self, x: *const f32, y: *mut f32, n: usize, entries: &[Entry]) -> Result<(), String> {
        let calls = calls(entries).into_iter().map(|c| {
            let k = c.rows.len();
            // SAFETY: the experts stay where they are while `self` has them borrowed, and the call of the reader ends with `wait`.
            let pick = |(e, w): &(usize, [f32; MAX_ROWS])| Ok(unsafe { std::mem::transmute::<Pick<'_>, Pick<'static>>(self.experts.pick(self.l, *e, &w[..k])?) });
            Ok((c.rows, c.experts.iter().map(pick).collect::<Result<_, String>>()?))
        });
        let work = Work { lane: self.lane.clone(), calls: calls.collect::<Result<_, String>>()?, x, y, rows: n };
        self.desk.work.send(work).map_err(|_| ENDED)?;
        self.desk.busy = true;
        Ok(())
    }

    fn wait(&mut self) -> Result<(), String> {
        match std::mem::take(&mut self.desk.busy) {
            true => self.desk.done.recv().unwrap_or_else(|_| Err(ENDED.into())),
            false => Ok(()), // the start has failed
        }
    }
}

/// On the second card: the first one's thread says which experts the CPU computes for both.
pub(crate) struct Told<'a>(pub &'a dyn Fn() -> Result<Vec<u8>, String>);

impl Help for Told<'_> {
    fn choose(&mut self, _: &[i32], _: &[u8], take: &mut [u8]) -> Result<(), String> {
        take.copy_from_slice(&(self.0)()?);
        Ok(())
    }
    fn start(&mut self, _: *const f32, _: *mut f32, _: usize, _: &[Entry]) -> Result<(), String> {
        Err("the first card has the CPU's part".into())
    }
    fn wait(&mut self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(v: &[(usize, &[usize])]) -> Vec<Entry> {
        v.iter().flat_map(|(expert, rows)| rows.iter().map(move |&row| Entry { expert: *expert, row, w: (expert * 100 + row) as f32 })).collect()
    }

    /// Every entry is in one call, that of its expert, with its weight at the place of its row.
    #[test]
    fn every_expert_is_in_one_call_with_all_its_rows() {
        let mut seed = 7u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..300 {
            let rows = 1 + below(400);
            let mut list = Vec::new();
            for expert in 0..below(120) {
                let mut of: Vec<usize> = (0..1 + below(MAX_ROWS.min(rows))).map(|_| below(rows)).collect();
                of.sort();
                of.dedup();
                list.extend(of.into_iter().map(|row| Entry { expert, row, w: 0.1 + (expert * 1000 + row) as f32 }));
            }
            let v = calls(&list);
            let mut seen = Vec::new();
            for c in &v {
                assert!(!c.rows.is_empty() && c.rows.len() <= MAX_ROWS && c.experts.len() <= EXPERTS);
                assert!((1..c.rows.len()).all(|i| !c.rows[..i].contains(&c.rows[i])), "a row twice");
                for (e, w) in &c.experts {
                    seen.extend(w.iter().enumerate().filter(|x| *x.1 != 0.0).map(|(i, &w)| (*e, c.rows[i], w.to_bits())));
                }
            }
            let mut want: Vec<_> = list.iter().map(|e| (e.expert, e.row, e.w.to_bits())).collect();
            want.sort();
            seen.sort();
            assert_eq!(seen, want);
            assert_eq!(v, calls(&list), "the same entries, the same calls");
        }
    }

    #[test]
    fn rows_that_want_the_same_experts_share_calls() {
        let v = calls(&entries(&[(1, &[0, 1]), (2, &[0]), (3, &[1, 2]), (4, &[9]), (5, &[0, 1, 2])]));
        assert_eq!(v.len(), 1);
        assert_eq!((&v[0].rows[..], v[0].experts.len()), (&[0, 1, 2, 9][..], 5));
        // eight rows a call
        let far: Vec<(usize, Vec<usize>)> = (0..6).map(|e| (e, vec![3 * e, 3 * e + 1, 3 * e + 2])).collect();
        let far: Vec<(usize, &[usize])> = far.iter().map(|(e, r)| (*e, &r[..])).collect();
        assert_eq!(calls(&entries(&far)).len(), 3);
    }

    #[test]
    fn the_cpu_is_done_when_the_bus_is() {
        assert_eq!(share([].into_iter(), 0, 0.2), 0);
        // nothing is gained for one expert alone
        assert_eq!(share([1].into_iter(), 1, 0.2), 0);
        for (all, copy_ms) in [(2, 0.2), (40, 0.17), (174, 0.18), (174, 0.08)] {
            let n = share((0..all as i32).map(|i| 1 + i / 40), all, copy_ms);
            let cpu = |n: usize| (0..n).map(|i| FIRST_ROW + NEXT_ROW * (i / 40) as f32).sum::<f32>();
            assert!(cpu(n) <= copy_ms * (all - n) as f32 && cpu(n + 1) > copy_ms * (all - n - 1) as f32, "{all} {copy_ms}: {n}");
        }
    }
}
