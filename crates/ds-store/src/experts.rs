//! The host expert arena: one blob per expert, gate | up | down.

use crate::loader::{read_ranges, FileRead, LoadOpts, LoadStats};
use crate::{Error, HostMem, Result};
use ds_gguf::{GgufSet, TensorInfo};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::mpsc::channel;
use std::time::Instant;

pub const MATRIX_ALIGN: usize = 256;
pub const BLOB_ALIGN: usize = 4096;
pub const MAX_PIECE: usize = 16 << 30;

/// Lengths of the three matrices; each starts on a 256-byte boundary of a 4 KiB aligned blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobLayout {
    pub gate: usize,
    pub up: usize,
    pub down: usize,
}

impl BlobLayout {
    pub fn up_offset(&self) -> usize {
        self.gate.next_multiple_of(MATRIX_ALIGN)
    }
    pub fn down_offset(&self) -> usize {
        (self.up_offset() + self.up).next_multiple_of(MATRIX_ALIGN)
    }
    /// Bytes the blob occupies (rounded to 4 KiB).
    pub fn bytes(&self) -> usize {
        (self.down_offset() + self.down).next_multiple_of(BLOB_ALIGN)
    }
    /// (offset, length) of gate, up, down.
    pub fn parts(&self) -> [(usize, usize); 3] {
        [(0, self.gate), (self.up_offset(), self.up), (self.down_offset(), self.down)]
    }
}

/// The three expert tensors of a layer (gate, up, down) and the blob layout they give.
pub fn layer_experts(set: &GgufSet, layer: u32) -> Result<([&TensorInfo; 3], BlobLayout)> {
    let t = |k: &str| set.require_tensor(&format!("blk.{layer}.ffn_{k}_exps.weight"));
    let ts = [t("gate")?, t("up")?, t("down")?];
    let layout = BlobLayout { gate: ts[0].expert_len()? as usize, up: ts[1].expert_len()? as usize, down: ts[2].expert_len()? as usize };
    Ok((ts, layout))
}

struct Blob {
    layer: u32,
    expert: u32,
    piece: usize,
    offset: usize,
    layout: BlobLayout,
}

/// A matrix of a blob: where it is in the files and in its piece.
struct Place {
    shard: usize,
    offset: u64,
    at: usize,
    len: usize,
}

fn piece(alloc: &mut impl FnMut(usize) -> Result<Box<dyn HostMem>>, n: usize) -> Result<Box<dyn HostMem>> {
    let m = alloc(n)?;
    if m.len() < n || m.ptr() as usize % BLOB_ALIGN != 0 {
        return Err(Error::Bad(format!("arena piece: wanted {n} bytes on a 4 KiB boundary, got {} at {:p}", m.len(), m.ptr())));
    }
    Ok(m)
}

/// Blobs for a chosen list of experts. The ids of all other methods are positions in that list.
pub struct ExpertArena {
    pieces: Vec<Box<dyn HostMem>>,
    blobs: Vec<Blob>,
    ids: HashMap<(u32, u32), u32>,
}

impl ExpertArena {
    /// Lay out `experts` = (layer, expert) pairs and get the memory from `alloc` in pieces of at most `piece_max`
    /// bytes (<= 16 GiB). A blob never crosses pieces. `alloc` may fall back from page-locked to ordinary memory.
    pub fn new(set: &GgufSet, experts: &[(u32, u32)], piece_max: usize, mut alloc: impl FnMut(usize) -> Result<Box<dyn HostMem>>) -> Result<ExpertArena> {
        let (mut arena, sizes) = ExpertArena::lay_out(set, experts, piece_max)?;
        for n in sizes {
            arena.pieces.push(piece(&mut alloc, n)?);
        }
        Ok(arena)
    }

    /// [`ExpertArena::new`] and [`ExpertArena::load`] at the same time: `alloc` gets the pieces one after the other on the calling thread
    /// (page-locking takes about as long as reading), and a second thread fills those that are there. Also returns the seconds until the
    /// last piece was there. An error of either side ends the other; that of `alloc` is the one returned.
    pub fn new_loaded(set: &GgufSet, experts: &[(u32, u32)], piece_max: usize, opts: LoadOpts, mut alloc: impl FnMut(usize) -> Result<Box<dyn HostMem>>) -> Result<(ExpertArena, f64)> {
        let t0 = Instant::now();
        let (mut arena, sizes) = ExpertArena::lay_out(set, experts, piece_max)?;
        let places = arena.places(set)?;
        let paths: Vec<PathBuf> = set.shards().iter().map(|s| s.path.clone()).collect();
        let stop = AtomicBool::new(false);
        // outside the scope: no piece may be freed while the reader is at work
        let pieces = &mut arena.pieces;
        let blobs = &arena.blobs;
        let there = std::thread::scope(|s| {
            let (tx, rx) = channel::<Vec<FileRead>>();
            let (paths, stop) = (&paths, &stop);
            let reader = s.spawn(move || {
                while let Ok(mut reads) = rx.recv() {
                    // all that has become ready meanwhile goes in one run: fewer starts and ends of the disk's queue
                    rx.try_iter().for_each(|r| reads.extend(r));
                    read_ranges(paths, reads, opts, stop, &mut |_, _| {})?;
                }
                Ok::<_, Error>(())
            });
            let mut first = 0;
            let mut failed = None;
            for (i, n) in sizes.into_iter().enumerate() {
                if reader.is_finished() {
                    break; // a read has failed: no more memory is locked for nothing
                }
                match piece(&mut alloc, n) {
                    Ok(m) => pieces.push(m),
                    Err(e) => {
                        failed = Some(e);
                        stop.store(true, SeqCst);
                        break;
                    }
                }
                // the blobs lie in the order of the pieces
                let end = first + blobs[first..].iter().take_while(|b| b.piece == i).count();
                let base = pieces[i].ptr();
                let reads = places[3 * first..3 * end].iter().map(|p| {
                    // SAFETY: the range lies inside piece i (laid out in lay_out) and overlaps no other; the piece stays until the reader
                    // has ended, and nobody else has it before that.
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(p.at), p.len) };
                    FileRead { shard: p.shard, offset: p.offset, dst }
                });
                let _ = tx.send(reads.collect()); // a reader that has gone says why below
                first = end;
            }
            let there = t0.elapsed().as_secs_f64();
            drop(tx);
            let read = reader.join().expect("the thread that reads the experts");
            match failed {
                Some(e) => Err(e),
                None => read.map(|_| there),
            }
        })?;
        Ok((arena, there))
    }

    /// Where every blob goes; returns the arena without its memory, and the sizes of the pieces it needs.
    fn lay_out(set: &GgufSet, experts: &[(u32, u32)], piece_max: usize) -> Result<(ExpertArena, Vec<usize>)> {
        if piece_max > MAX_PIECE {
            return Err(Error::Bad(format!("piece of {piece_max} bytes is above 16 GiB")));
        }
        let mut blobs = Vec::with_capacity(experts.len());
        let mut ids = HashMap::with_capacity(experts.len());
        let mut sizes: Vec<usize> = vec![0];
        for (i, &(layer, expert)) in experts.iter().enumerate() {
            let (ts, layout) = layer_experts(set, layer)?;
            ts[0].expert_range(expert as u64)?;
            let b = layout.bytes();
            if b > piece_max {
                return Err(Error::Bad(format!("expert blob of {b} bytes does not fit a piece of {piece_max}")));
            }
            if sizes[sizes.len() - 1] + b > piece_max {
                sizes.push(0);
            }
            let piece = sizes.len() - 1;
            blobs.push(Blob { layer, expert, piece, offset: sizes[piece], layout });
            sizes[piece] += b;
            if ids.insert((layer, expert), i as u32).is_some() {
                return Err(Error::Bad(format!("expert ({layer}, {expert}) listed twice")));
            }
        }
        sizes.retain(|&n| n > 0);
        Ok((ExpertArena { pieces: Vec::with_capacity(sizes.len()), blobs, ids }, sizes))
    }

    /// The three reads of every blob, in the order of the blobs.
    fn places(&self, set: &GgufSet) -> Result<Vec<Place>> {
        let mut places = Vec::with_capacity(self.blobs.len() * 3);
        for b in &self.blobs {
            let (ts, _) = layer_experts(set, b.layer)?;
            for (t, (at, len)) in ts.into_iter().zip(b.layout.parts()) {
                if t.expert_len()? as usize != len {
                    return Err(Error::WrongSize { what: t.name.clone(), want: len as u64, got: t.expert_len()? });
                }
                let file = t.expert_file_range(b.expert as u64)?;
                places.push(Place { shard: t.shard, offset: file.start, at: b.offset + at, len });
            }
        }
        Ok(places)
    }

    /// Fill every blob from the files (unbuffered). The padding between matrices is left as `alloc` gave it.
    /// After an error or a cancel the contents are partial.
    pub fn load(&mut self, set: &GgufSet, opts: LoadOpts, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<LoadStats> {
        let paths: Vec<PathBuf> = set.shards().iter().map(|s| s.path.clone()).collect();
        let places = self.places(set)?;
        let reads = places.iter().zip(self.blobs.iter().flat_map(|b| [b.piece; 3])).map(|(p, piece)| {
            // SAFETY: each range is inside its piece (laid out in lay_out) and overlaps no other; &mut self keeps anyone else out while
            // the slices live.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.pieces[piece].ptr().add(p.at), p.len) };
            FileRead { shard: p.shard, offset: p.offset, dst }
        });
        read_ranges(&paths, reads.collect(), opts, cancel, progress)
    }

    /// Let `f` change every blob in place, on `threads` threads: `f(layer, blob, scratch)`, where `scratch` belongs to the thread.
    pub fn rewrite<E: Send>(&mut self, threads: usize, f: impl Fn(u32, &mut [u8], &mut Vec<u8>) -> std::result::Result<(), E> + Sync) -> std::result::Result<(), E> {
        let next = AtomicUsize::new(0);
        let all = &*self;
        let work = || {
            let mut scratch = Vec::new();
            while let Some(b) = all.blobs.get(next.fetch_add(1, Relaxed)) {
                // SAFETY: the blobs do not overlap, `next` gives each to one thread, and &mut self keeps everyone else out.
                let bytes = unsafe { std::slice::from_raw_parts_mut(all.pieces[b.piece].ptr().add(b.offset), b.layout.bytes()) };
                f(b.layer, bytes, &mut scratch)?;
            }
            Ok(())
        };
        std::thread::scope(|s| {
            let all: Vec<_> = (0..threads.max(1)).map(|_| s.spawn(work)).collect();
            all.into_iter().try_for_each(|t| t.join().expect("a thread of rewrite"))
        })
    }

    pub fn len(&self) -> usize {
        self.blobs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.blobs.is_empty()
    }
    /// Bytes of all blobs.
    pub fn bytes(&self) -> u64 {
        self.blobs.iter().map(|b| b.layout.bytes() as u64).sum()
    }
    pub fn id(&self, layer: u32, expert: u32) -> Option<u32> {
        self.ids.get(&(layer, expert)).copied()
    }
    pub fn expert(&self, id: u32) -> (u32, u32) {
        let b = &self.blobs[id as usize];
        (b.layer, b.expert)
    }
    pub fn layout(&self, id: u32) -> BlobLayout {
        self.blobs[id as usize].layout
    }
    /// The whole blob: the source of a copy to a VRAM slot, and what a CPU lane reads.
    pub fn blob(&self, id: u32) -> &[u8] {
        // SAFETY: the range lies inside the piece; writes need &mut self (load), or the caller of blob_ptr sees to it.
        unsafe { std::slice::from_raw_parts(self.blob_ptr(id), self.layout(id).bytes()) }
    }

    /// Where a blob begins, to put another expert of the same layout there. Whoever writes must be sure that nobody reads.
    pub fn blob_ptr(&self, id: u32) -> *mut u8 {
        let b = &self.blobs[id as usize];
        // SAFETY: the blob lies inside its piece.
        unsafe { self.pieces[b.piece].ptr().add(b.offset) }
    }
}
