mod common;
use common::{tmp, Rng};
use ds_gguf::GgufSet;
use ds_store::*;
use std::sync::atomic::{AtomicBool, Ordering};

fn page_alloc(n: usize) -> Result<Box<dyn HostMem>> {
    Ok(Box::new(PageMem::new(n)?))
}

#[test]
fn unaligned_ranges_of_two_files() {
    let mut rng = Rng(1);
    let data = [rng.bytes(9_000_001), rng.bytes(3_333_333)];
    let paths = [tmp("ranges-a.bin"), tmp("ranges-b.bin")];
    for (p, d) in paths.iter().zip(&data) {
        std::fs::write(p, d).unwrap();
    }
    for request_bytes in [4096usize, 1 << 20] {
        // the last byte of a file, a range longer than a request, and random ones
        let mut want = vec![(0usize, data[0].len() - 1, 1usize), (1, 5, 3_000_000), (1, data[1].len() - 4097, 4097)];
        for _ in 0..300 {
            let f = rng.below(2) as usize;
            let len = 1 + rng.below(40_000) as usize;
            want.push((f, rng.below((data[f].len() - len) as u64) as usize, len));
        }
        let mut bufs: Vec<Vec<u8>> = want.iter().map(|w| vec![0; w.2]).collect();
        let reads = bufs.iter_mut().zip(&want).map(|(b, w)| FileRead { shard: w.0, offset: w.1 as u64, dst: b }).collect();
        let mut last = (0, 0);
        let st = read_ranges(&paths, reads, LoadOpts { request_bytes, depth: 8, threads: 3 }, &AtomicBool::new(false), &mut |d, t| {
            assert!(d >= last.0 && d <= t);
            last = (d, t);
        })
        .unwrap();
        let total: u64 = want.iter().map(|w| w.2 as u64).sum();
        assert_eq!((st.bytes, last), (total, (total, total)));
        for (b, w) in bufs.iter().zip(&want) {
            assert_eq!(b[..], data[w.0][w.1..w.1 + w.2]);
        }
    }
}

#[test]
fn short_file_is_an_error() {
    let p = tmp("short.bin");
    std::fs::write(&p, vec![7u8; 10_000]).unwrap();
    let mut buf = vec![0u8; 5000];
    let e = read_ranges(&[p], vec![FileRead { shard: 0, offset: 6000, dst: &mut buf }], LoadOpts::default(), &AtomicBool::new(false), &mut |_, _| {}).unwrap_err();
    assert!(matches!(e, Error::ShortFile { need: 11_000, have: 10_000, .. }), "{e}");
}

#[test]
fn cancel_leaves_no_request_running() {
    let p = tmp("cancel.bin");
    let n = 256 << 20;
    std::fs::write(&p, vec![3u8; n]).unwrap();
    let mut buf = vec![0u8; n];
    let opts = LoadOpts { request_bytes: 64 << 10, depth: 32, threads: 4 };
    for _ in 0..5 {
        let cancel = AtomicBool::new(false);
        let r = read_ranges(std::slice::from_ref(&p), vec![FileRead { shard: 0, offset: 0, dst: &mut buf }], opts, &cancel, &mut |d, _| {
            if d > 0 {
                cancel.store(true, Ordering::SeqCst);
            }
        });
        match r {
            Err(Error::Cancelled { issued, completed }) => {
                assert_eq!(issued, completed);
                assert!(issued >= 1 && issued < (n / (64 << 10)) as u64, "{issued}");
            }
            other => panic!("{other:?}"),
        }
    }
    // cancelled before the start: nothing is issued
    let r = read_ranges(&[p.clone()], vec![FileRead { shard: 0, offset: 0, dst: &mut buf }], opts, &AtomicBool::new(true), &mut |_, _| {});
    assert!(matches!(r, Err(Error::Cancelled { issued: 0, completed: 0 })), "{r:?}");
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_cancel_flag_cleared_again_still_reports_the_cancel() {
    let p = tmp("cancel-cleared.bin");
    let n = 64 << 20;
    std::fs::write(&p, vec![3u8; n]).unwrap();
    let mut buf = vec![0u8; n];
    let cancel = AtomicBool::new(false);
    let mut once = false;
    let r = read_ranges(std::slice::from_ref(&p), vec![FileRead { shard: 0, offset: 0, dst: &mut buf }], LoadOpts { request_bytes: 4096, depth: 4, threads: 2 }, &cancel, &mut |d, _| {
        if d > 0 && !once {
            once = true;
            cancel.store(true, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(100));
            cancel.store(false, Ordering::SeqCst);
        }
    });
    assert!(matches!(r, Err(Error::Cancelled { issued, completed }) if issued == completed), "{r:?}");
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_file_cut_while_it_is_read_is_a_short_read() {
    let p = tmp("cut.bin");
    let n = 64 << 20;
    std::fs::write(&p, vec![3u8; n]).unwrap();
    let mut buf = vec![0u8; n];
    let mut once = false;
    // one small request at a time, so that the read is far from done at the first progress call
    let r = read_ranges(std::slice::from_ref(&p), vec![FileRead { shard: 0, offset: 0, dst: &mut buf }], LoadOpts { request_bytes: 4096, depth: 1, threads: 1 }, &AtomicBool::new(false), &mut |d, _| {
        if d > 0 && !once {
            once = true;
            std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(d + 100_001).unwrap();
        }
    });
    assert!(matches!(r, Err(Error::ShortRead { want: 4096, got, .. }) if got < 4096), "{r:?}");
    std::fs::remove_file(p).unwrap();
}

/// A one-file GGUF with expert tensors of 2 layers, 5 experts, I8 with lengths that need the padding.
fn tiny_gguf(path: &std::path::Path) {
    let mut rng = Rng(2);
    let mut head = Vec::new();
    let mut data = Vec::new();
    let tensors: Vec<(String, [u64; 3])> = (0..2)
        .flat_map(|l| ["gate", "up", "down"].iter().map(move |k| (format!("blk.{l}.ffn_{k}_exps.weight"), [100 + l, if *k == "down" { 7 } else { 3 }, 5])))
        .collect();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&0u64.to_le_bytes());
    for (name, dims) in &tensors {
        head.extend_from_slice(&(name.len() as u64).to_le_bytes());
        head.extend_from_slice(name.as_bytes());
        head.extend_from_slice(&3u32.to_le_bytes());
        for d in dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&24u32.to_le_bytes()); // I8
        head.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend(rng.bytes((dims[0] * dims[1] * dims[2]) as usize));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    head.resize(head.len().next_multiple_of(32), 0);
    head.extend(data);
    std::fs::write(path, head).unwrap();
}

#[test]
fn arena_and_dense_tensors_match_ds_gguf() {
    let p = tmp("tiny.gguf");
    tiny_gguf(&p);
    let set = GgufSet::open(&p).unwrap();
    let experts: Vec<(u32, u32)> = [1, 0].iter().flat_map(|&l| (0..5).map(move |e| (l, e))).collect();
    // two blobs of 4 KiB per piece
    let mut arena = ExpertArena::new(&set, &experts, 2 * 4096, |n| {
        assert!(n <= 2 * 4096, "piece of {n} bytes");
        page_alloc(n)
    })
    .unwrap();
    assert_eq!((arena.len(), arena.bytes()), (10, 10 * 4096));
    let cancel = AtomicBool::new(false);
    arena.load(&set, LoadOpts::default(), &cancel, &mut |_, _| {}).unwrap();
    for &(l, e) in &experts {
        let id = arena.id(l, e).unwrap();
        let (ts, layout) = layer_experts(&set, l).unwrap();
        let blob = arena.blob(id);
        assert_eq!(blob.as_ptr() as usize % BLOB_ALIGN, 0);
        for (t, (at, len)) in ts.iter().zip(layout.parts()) {
            assert_eq!(at % MATRIX_ALIGN, 0);
            let mut want = vec![0u8; len];
            set.read_expert_into(t, e as u64, &mut want).unwrap();
            assert_eq!(blob[at..at + len], want[..]);
        }
    }
    // every blob is changed once, whatever the number of threads; an error comes back
    let all = |a: &ExpertArena| experts.iter().map(|&(l, e)| a.blob(a.id(l, e).unwrap()).to_vec()).collect::<Vec<_>>();
    let before = all(&arena);
    for threads in [1, 3, 20] {
        let turn = |l: u32, b: &mut [u8], scratch: &mut Vec<u8>| -> std::result::Result<(), String> {
            scratch.clear();
            scratch.extend_from_slice(b);
            b.iter_mut().zip(scratch.iter().rev()).for_each(|(b, s)| *b = s ^ (l as u8 + 1));
            Ok(())
        };
        arena.rewrite(threads, turn).unwrap();
        for ((l, _), (a, b)) in experts.iter().zip(all(&arena).iter().zip(&before)) {
            assert!(a.iter().zip(b.iter().rev()).all(|(x, y)| *x == y ^ (*l as u8 + 1)), "layer {l}, {threads} threads");
        }
        arena.rewrite(threads, turn).unwrap();
        assert!(all(&arena) == before, "{threads} threads");
    }
    assert_eq!(arena.rewrite(2, |l, _, _| if l == 0 { Err("layer 0") } else { Ok(()) }), Err("layer 0"));
    let t = set.require_tensor("blk.1.ffn_up_exps.weight").unwrap();
    let mut whole = vec![0u8; t.len as usize];
    load_tensors(&set, vec![(t, &mut whole)], LoadOpts::default(), &cancel, &mut |_, _| {}).unwrap();
    assert_eq!(whole, set.read_tensor(t).unwrap());
    let e = load_tensors(&set, vec![(t, &mut whole[1..])], LoadOpts::default(), &cancel, &mut |_, _| {}).unwrap_err();
    assert!(matches!(e, Error::WrongSize { .. }), "{e}");
    // the file shrinks after it was opened
    let len = std::fs::metadata(&p).unwrap().len();
    drop(arena);
    let mut arena = ExpertArena::new(&set, &experts, MAX_PIECE, page_alloc).unwrap();
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(len - 2000).unwrap();
    let e = arena.load(&set, LoadOpts::default(), &cancel, &mut |_, _| {}).unwrap_err();
    assert!(matches!(e, Error::ShortFile { .. }), "{e}");
}

#[test]
fn an_arena_is_filled_while_its_pieces_come() {
    let p = tmp("tiny-coming.gguf");
    tiny_gguf(&p);
    let set = GgufSet::open(&p).unwrap();
    let experts: Vec<(u32, u32)> = [1, 0].iter().flat_map(|&l| (0..5).map(move |e| (l, e))).collect();
    let mut first_gate = vec![0u8; layer_experts(&set, 1).unwrap().1.gate];
    set.read_expert_into(layer_experts(&set, 1).unwrap().0[0], 0, &mut first_gate).unwrap();
    // two blobs a piece; every later piece is "locked" only when the first one has been filled
    let (mut sizes, mut first) = (Vec::new(), std::ptr::null_mut::<u8>());
    let (arena, there) = ExpertArena::new_loaded(&set, &experts, 2 * 4096, LoadOpts::default(), |n| {
        let m = page_alloc(n)?;
        if sizes.is_empty() {
            first = m.ptr();
        } else {
            let t0 = std::time::Instant::now();
            // SAFETY: inside the first piece, which lives as long as the arena.
            while first_gate.iter().enumerate().any(|(i, &b)| unsafe { first.add(i).read_volatile() } != b) {
                assert!(t0.elapsed().as_secs() < 10, "the first piece is not read before the last one is there");
                std::thread::yield_now();
            }
        }
        sizes.push(n);
        Ok(m)
    })
    .unwrap();
    assert_eq!(sizes, [2 * 4096; 5]);
    assert!(there >= 0.0);
    // the same bytes as with all pieces first and the read after them
    let mut other = ExpertArena::new(&set, &experts, 2 * 4096, page_alloc).unwrap();
    other.load(&set, LoadOpts::default(), &AtomicBool::new(false), &mut |_, _| {}).unwrap();
    for &(l, e) in &experts {
        assert_eq!(arena.blob(arena.id(l, e).unwrap()), other.blob(other.id(l, e).unwrap()), "layer {l}, expert {e}");
    }
    let (empty, _) = ExpertArena::new_loaded(&set, &[], 2 * 4096, LoadOpts::default(), |_| panic!("no memory is needed")).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn an_error_of_the_memory_or_of_the_disk_ends_both() {
    let p = tmp("tiny-failing.gguf");
    tiny_gguf(&p);
    let set = GgufSet::open(&p).unwrap();
    let experts: Vec<(u32, u32)> = [1, 0].iter().flat_map(|&l| (0..5).map(move |e| (l, e))).collect();
    // the third piece does not come: its error is the one returned
    let mut asked = 0;
    let e = ExpertArena::new_loaded(&set, &experts, 2 * 4096, LoadOpts::default(), |n| {
        asked += 1;
        if asked == 3 {
            return Err(Error::Bad("no more memory".into()));
        }
        page_alloc(n)
    })
    .err()
    .unwrap();
    assert_eq!((e.to_string().as_str(), asked), ("no more memory", 3));
    // the file shrinks after it was opened: the pieces after the failed read are not asked for
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(100).unwrap();
    let mut asked = 0;
    let e = ExpertArena::new_loaded(&set, &experts, 2 * 4096, LoadOpts::default(), |n| {
        asked += 1;
        std::thread::sleep(std::time::Duration::from_millis(200)); // as long as page-locking a large piece
        page_alloc(n)
    })
    .err()
    .unwrap();
    assert!(matches!(e, Error::ShortFile { .. }), "{e}");
    assert!(asked <= 2, "{asked} pieces");
}
