//! No allocation per call: a counting allocator around whole calls (the lane's threads included).

use ds_lane::{Arith, Expert, Lane, LaneConfig, Pick, QuantFormat};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Count;
static N: AtomicUsize = AtomicUsize::new(0);

// SAFETY: passes everything on to the system allocator.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        N.fetch_add(1, SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: Count = Count;

#[test]
fn calls_do_not_allocate() {
    let n = 768 * 256;
    let bytes = |f: QuantFormat| vec![0x11u8; f.row_bytes(n).unwrap()];
    let (g, d) = (bytes(QuantFormat::IQ2XXS), bytes(QuantFormat::IQ1M));
    let e = Expert { gate: &g, up: &g, down: &d, gate_up: QuantFormat::IQ2XXS, down_fmt: QuantFormat::IQ1M };
    let mut lane = Lane::new(LaneConfig { threads: 4, dim: 768, ff: 256, max_experts: 6, ..Default::default() }).unwrap();
    let x = vec![0.5f32; 8 * 768];
    let mut out = vec![0.0f32; 8 * 768];
    let picks = [Pick::new(e, &[0.5; 8]); 6];
    lane.run(&x, &picks, Arith::Exact, &mut out).unwrap();
    // The test harness has a thread of its own that allocates now and then; an allocation in the calls would show in
    // every round, so the smallest count decides.
    let least = (0..5)
        .map(|_| {
            let before = N.load(SeqCst);
            for i in 0..200 {
                lane.run(&x, &picks, if i % 2 == 0 { Arith::Exact } else { Arith::Q8 }, &mut out).unwrap();
                if i % 20 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1)); // past the spin time: parking too
                }
            }
            N.load(SeqCst) - before
        })
        .min();
    assert_eq!(least, Some(0));
}
