//! A global allocator that keeps large blocks.
//!
//! Windows maps a large block page by page: the first touch of every 4 KB is a fault that takes longer than filling them, and freeing the
//! block gives the pages back. A window of the engine makes a dozen blocks of 20 KB to 1 MB every few milliseconds, so it would pay for them
//! again and again. Here a freed block of 16 KB to 16 MB goes into the list of its size class and is the next one of it to be handed out.
//! All else goes to the system's allocator.
//!
//! ```ignore
//! #[global_allocator]
//! static A: ds_alloc::Keep = ds_alloc::Keep;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

const SMALL: usize = 16 << 10;
const LARGE: usize = 16 << 20;
/// Size classes: four for each doubling.
const CLASSES: usize = 44;
/// Bytes in the lists at most.
const LIMIT: usize = 256 << 20;
const ALIGN: usize = 16;

/// The class of blocks of `size` bytes, and what a block of it holds.
fn class(size: usize) -> Option<(usize, usize)> {
    if !(SMALL..=LARGE).contains(&size) {
        return None;
    }
    let k = (size - 1).ilog2();
    let step = 1 << (k - 2);
    let s = (size - 1 - (1 << k)) / step;
    Some((4 * (k as usize - 13) + s, (1 << k) + (s + 1) * step))
}

/// Free blocks; the first bytes of each say where the next one is.
struct List {
    busy: AtomicBool,
    first: UnsafeCell<*mut u8>,
}

// SAFETY: `first` is used only by whoever has set `busy`.
unsafe impl Sync for List {}

static LISTS: [List; CLASSES] = [const { List { busy: AtomicBool::new(false), first: UnsafeCell::new(null_mut()) } }; CLASSES];
static KEPT: AtomicUsize = AtomicUsize::new(0);

impl List {
    /// Nobody waits for a list: a thread that finds it in use asks the system.
    fn with<R>(&self, f: impl FnOnce(&mut *mut u8) -> R) -> Option<R> {
        if self.busy.swap(true, Acquire) {
            return None;
        }
        // SAFETY: `busy` was free.
        let r = f(unsafe { &mut *self.first.get() });
        self.busy.store(false, Release);
        Some(r)
    }

    fn take(&self, bytes: usize) -> *mut u8 {
        let p = self.with(|first| {
            let p = *first;
            if !p.is_null() {
                // SAFETY: a free block of the list, aligned to 16.
                *first = unsafe { p.cast::<*mut u8>().read() };
            }
            p
        });
        let p = p.unwrap_or(null_mut());
        if !p.is_null() {
            KEPT.fetch_sub(bytes, Relaxed);
        }
        p
    }

    fn put(&self, p: *mut u8, bytes: usize) -> bool {
        if KEPT.fetch_add(bytes, Relaxed) + bytes <= LIMIT {
            // SAFETY: nobody uses the block any more, and it has room for a pointer.
            let put = self.with(|first| unsafe { p.cast::<*mut u8>().write(std::mem::replace(first, p)) });
            if put.is_some() {
                return true;
            }
        }
        KEPT.fetch_sub(bytes, Relaxed);
        false
    }
}

pub struct Keep;

fn kept(l: &Layout) -> Option<(usize, usize)> {
    if l.align() > ALIGN { None } else { class(l.size()) }
}

const fn block(bytes: usize) -> Layout {
    // SAFETY: a power of two, and far from isize::MAX.
    unsafe { Layout::from_size_align_unchecked(bytes, ALIGN) }
}

// SAFETY: a block of a class always comes from the system, and goes back to it, with the layout of its class.
unsafe impl GlobalAlloc for Keep {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let Some((i, bytes)) = kept(&l) else { return System.alloc(l) };
        let p = LISTS[i].take(bytes);
        if p.is_null() { System.alloc(block(bytes)) } else { p }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let Some((i, bytes)) = kept(&l) else { return System.alloc_zeroed(l) };
        let p = LISTS[i].take(bytes);
        if p.is_null() {
            return System.alloc_zeroed(block(bytes));
        }
        p.write_bytes(0, l.size());
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        match kept(&l) {
            None => System.dealloc(p, l),
            Some((i, bytes)) if LISTS[i].put(p, bytes) => {}
            Some((_, bytes)) => System.dealloc(p, block(bytes)),
        }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        let new = Layout::from_size_align_unchecked(size, l.align());
        let (a, b) = (kept(&l), kept(&new));
        if a.is_some() && a == b {
            return p;
        }
        if a.is_none() && b.is_none() {
            return System.realloc(p, l, size);
        }
        let q = self.alloc(new);
        if !q.is_null() {
            q.copy_from_nonoverlapping(p, l.size().min(size));
            self.dealloc(p, l);
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[global_allocator]
    static A: Keep = Keep;

    #[test]
    fn classes() {
        assert!(class(SMALL - 1).is_none() && class(LARGE + 1).is_none());
        let mut last = (0, 0);
        for size in (SMALL..=LARGE).step_by(1021).chain([SMALL, SMALL + 1, 20480, 20481, 32768, 32769, LARGE - 1, LARGE]) {
            let (i, bytes) = class(size).unwrap();
            assert!(i < CLASSES && bytes >= size && bytes - size <= size / 4, "{size}: class {i} of {bytes} bytes");
            assert_eq!(class(bytes), Some((i, bytes)));
            last = last.max((i, bytes));
        }
        assert_eq!(last, (CLASSES - 1, LARGE));
        assert_eq!((class(SMALL), class(SMALL + 1)), (Some((3, SMALL)), Some((4, 20480))));
    }

    /// Eight threads make, fill, grow and hand over blocks: every one keeps its bytes.
    #[test]
    fn blocks_are_nobody_elses() {
        let (tx, rx) = std::sync::mpsc::channel::<(u8, Vec<u8>)>();
        let rx = std::sync::Mutex::new(rx);
        std::thread::scope(|sc| {
            for t in 0..8u8 {
                let tx = tx.clone();
                let rx = &rx;
                sc.spawn(move || {
                    let mut x = 1 + t as u64;
                    let mut own: Vec<(u8, Vec<u8>)> = Vec::new();
                    for i in 0..3000u32 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let n = (x >> 20) as usize % (300 << 10);
                        let k = (i as u8).wrapping_mul(8) + t;
                        if x & 3 == 0 {
                            let z = vec![0u8; n];
                            assert!(z.iter().step_by(97).all(|&b| b == 0));
                        }
                        let mut v = vec![k; n];
                        if x & 4 != 0 {
                            v.resize(n + (x >> 40) as usize % 50000, k);
                        }
                        own.push((k, v));
                        if own.len() > 6 {
                            let o = own.swap_remove((x >> 8) as usize % 6);
                            if x & 8 != 0 { tx.send(o).unwrap() } else { assert!(o.1.iter().all(|&b| b == o.0)) }
                        }
                        if let Ok(o) = rx.lock().unwrap().try_recv() {
                            assert!(o.1.iter().all(|&b| b == o.0));
                        }
                    }
                    assert!(own.iter().all(|o| o.1.iter().all(|&b| b == o.0)));
                });
            }
        });
        assert!(KEPT.load(Relaxed) <= LIMIT && KEPT.load(Relaxed) > 0);
    }
}
