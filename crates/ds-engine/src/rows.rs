//! Streams of the rows of a bulk read on their way to the next stage: fp16 with a scale per row, in page-locked memory that the GPUs write and
//! read themselves. In pieces of 64 rows, each of which can go to the worker over a connection of its own.
//!
//! fp16 moves a value by 2^-12 of itself, as each product of the reader does. (Windows pass their rows in fp32: they must give the same bits.)

use crate::experts::Locked;
use crate::stage::{D, HC};
use ds_cuda::stage::TAPS;
use ds_cuda::HostBuf;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Rows of a piece.
pub const PIECE: usize = 64;
/// Values of a row.
pub const VALUES: usize = HC * D;
const BYTES: usize = (PIECE * (VALUES * 2 + 4)).next_multiple_of(4096);
/// Pieces of one allocation (42 MB).
const SLAB: usize = 16;

enum Memory {
    Locked(Locked),
    /// Without a GPU, or when no more memory can be locked: for tests and for the wire only.
    Plain(Vec<u64>),
}

impl Memory {
    fn new() -> Memory {
        match HostBuf::new(SLAB * BYTES) {
            Ok(b) => Memory::Locked(Locked(b)),
            Err(_) => Memory::Plain(vec![0; SLAB * BYTES / 8]),
        }
    }
    fn ptr(&self) -> *mut u8 {
        match self {
            Memory::Locked(b) => b.0.ptr(),
            Memory::Plain(v) => v.as_ptr() as *mut u8,
        }
    }
}

/// Places for pieces that nobody uses now. Page-locking takes a millisecond per 10 MB, so the memory is kept.
static FREE: Mutex<Vec<(Arc<Memory>, usize)>> = Mutex::new(Vec::new());

/// Up to 64 rows in one place.
pub struct Piece {
    mem: Arc<Memory>,
    slot: usize,
    rows: usize,
}

// SAFETY: a piece is the only one that uses its slot until it is dropped.
unsafe impl Send for Piece {}
unsafe impl Sync for Piece {}

impl Piece {
    /// The contents are whatever was there before.
    pub fn new(rows: usize) -> Piece {
        assert!((1..=PIECE).contains(&rows));
        let mut free = FREE.lock().unwrap_or_else(PoisonError::into_inner);
        if free.is_empty() {
            let m = Arc::new(Memory::new());
            free.extend((0..SLAB).map(|i| (m.clone(), i)));
        }
        let (mem, slot) = free.pop().unwrap();
        Piece { mem, slot, rows }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Can a GPU read and write it?
    pub fn locked(&self) -> bool {
        matches!(*self.mem, Memory::Locked(_))
    }

    /// Where the values of row `row` lie, and its scale.
    pub fn at(&self, row: usize) -> (*mut u16, *mut f32) {
        assert!(row <= self.rows);
        let p = self.mem.ptr().wrapping_add(self.slot * BYTES);
        (p.wrapping_add(row * VALUES * 2).cast(), p.wrapping_add(PIECE * VALUES * 2 + row * 4).cast())
    }

    pub fn values(&self) -> &[u16] {
        // SAFETY: inside the slot; whoever writes it has a &mut or is waited for.
        unsafe { std::slice::from_raw_parts(self.at(0).0, self.rows * VALUES) }
    }

    pub fn scales(&self) -> &[f32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(self.at(0).1, self.rows) }
    }

    pub fn parts_mut(&mut self) -> (&mut [u16], &mut [f32]) {
        let (v, s) = self.at(0);
        // SAFETY: as above; the two do not overlap.
        unsafe { (std::slice::from_raw_parts_mut(v, self.rows * VALUES), std::slice::from_raw_parts_mut(s, self.rows)) }
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        FREE.lock().unwrap_or_else(PoisonError::into_inner).push((self.mem.clone(), self.slot));
    }
}

/// The streams of consecutive rows.
#[derive(Clone, Default)]
pub struct Streams(Vec<Arc<Piece>>);

impl Streams {
    pub fn rows(&self) -> usize {
        self.0.iter().map(|p| p.rows).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn pieces(&self) -> &[Arc<Piece>] {
        &self.0
    }

    pub fn push(&mut self, p: Piece) {
        self.0.push(Arc::new(p));
    }

    pub fn append(&mut self, o: Streams) {
        self.0.extend(o.0);
    }

    /// The pieces that hold the rows `r`: each with the part of its own rows, and how many rows of `r` lie before it.
    pub fn over(&self, r: Range<usize>) -> impl Iterator<Item = (&Piece, Range<usize>, usize)> {
        let mut first = 0;
        self.0.iter().filter_map(move |p| {
            let at = first;
            first += p.rows;
            let (a, z) = (r.start.max(at), r.end.min(first));
            (a < z).then(|| (&**p, a - at..z - at, a - r.start))
        })
    }

    pub fn from_f32(h: &[f32]) -> Streams {
        assert_eq!(h.len() % VALUES, 0);
        let mut s = Streams::default();
        for c in h.chunks(PIECE * VALUES) {
            let mut p = Piece::new(c.len() / VALUES);
            let (v, scale) = p.parts_mut();
            for ((row, out), s) in c.chunks(VALUES).zip(v.chunks_mut(VALUES)).zip(scale) {
                *s = ds_link::rows::to_halves(row, out);
            }
            s.push(p);
        }
        s
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let row = |(v, s): (&[u16], &f32)| v.iter().map(|&x| ds_quant::fp::f16_to_f32(x) * s).collect::<Vec<_>>();
        self.0.iter().flat_map(|p| p.values().chunks(VALUES).zip(p.scales()).flat_map(row)).collect()
    }
}

impl std::fmt::Debug for Streams {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "streams of {} rows", self.rows())
    }
}

impl PartialEq for Streams {
    fn eq(&self, o: &Streams) -> bool {
        self.rows() == o.rows() && self.to_f32() == o.to_f32()
    }
}

/// Parts of a row of [`Taken`]: the drafter's taps, and the row that goes to the final norm.
pub const PARTS: usize = TAPS + 1;

/// What all rows of a read of whole texts leave at the end of the trunk ([`crate::whole`]): [`PARTS`] times 5120 values each, fp16 with a scale, as the taps of a window travel. Part after part,
/// in page-locked memory.
pub struct Taken {
    /// None: it is being dropped.
    mem: Option<Locked>,
    rows: usize,
}

/// Memory of earlier ones: to lock it takes a millisecond per 10 MB.
static KEPT: Mutex<Vec<Locked>> = Mutex::new(Vec::new());

impl Taken {
    pub fn new(rows: usize) -> Result<Taken, String> {
        let bytes = rows * PARTS * (D * 2 + 4);
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        let old = kept.iter().position(|m| m.0.len() >= bytes).map(|i| kept.swap_remove(i));
        let mem = match old {
            Some(m) => m,
            None => {
                kept.clear();
                Locked(HostBuf::new(bytes).map_err(|e| format!("page-locked memory for what {rows} rows leave: {e}"))?)
            }
        };
        Ok(Taken { mem: Some(mem), rows })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Where part `k` of row `r` lies, and its scale. Those of the next rows follow.
    pub fn at(&self, k: usize, r: usize) -> (*mut u16, *mut f32) {
        assert!(k < PARTS && r <= self.rows);
        let p = self.mem.as_ref().map_or(std::ptr::null_mut(), |m| m.0.ptr());
        let n = k * self.rows + r;
        (p.wrapping_add(n * D * 2).cast(), p.wrapping_add(PARTS * self.rows * D * 2 + n * 4).cast())
    }

    /// Part `k` of the rows `r`: values and scales.
    pub fn part(&self, k: usize, r: Range<usize>) -> (&[u16], &[f32]) {
        assert!(r.start <= r.end && r.end <= self.rows);
        let (v, s) = self.at(k, r.start);
        // SAFETY: inside the memory; whoever writes it is waited for.
        unsafe { (std::slice::from_raw_parts(v, r.len() * D), std::slice::from_raw_parts(s, r.len())) }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        KEPT.lock().unwrap_or_else(PoisonError::into_inner).extend(self.mem.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_in_pieces() {
        let h: Vec<f32> = (0..150 * VALUES).map(|i| if i / VALUES == 70 { 1e6 } else { (i / VALUES) as f32 + (i % 8) as f32 * 0.125 }).collect();
        let s = Streams::from_f32(&h);
        assert_eq!((s.rows(), s.pieces().len()), (150, 3));
        let back = s.to_f32();
        assert!(h.iter().zip(&back).all(|(a, b)| (a - b).abs() <= a.abs() * 2.5e-4), "fp16 with a scale for large rows");
        let v: Vec<_> = s.over(60..130).map(|(p, r, at)| (p.rows(), r, at)).collect();
        assert_eq!(v, [(64, 60..64, 0), (64, 0..64, 4), (22, 0..2, 68)]);
        let (a, b) = (s.pieces()[1].at(3).0 as usize, s.pieces()[1].at(0).0 as usize);
        assert_eq!(a - b, 3 * VALUES * 2);
    }
}
