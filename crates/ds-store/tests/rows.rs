mod common;
use common::{tmp, Rng};
use ds_store::*;
use std::sync::{Arc, Mutex};

#[test]
fn batches_equal_the_file_with_a_small_cache() {
    let mut rng = Rng(3);
    let (rb, n, offset) = (144usize, 20_000u64, 1234u64);
    let data = rng.bytes(offset as usize + rb * n as usize);
    let p = tmp("rows.bin");
    std::fs::write(&p, &data).unwrap();
    // room for 100 rows, so the clock turns
    let r = RowReader::new(&p, offset, rb, n, 100 * rb, ROW_THREADS).unwrap();
    for i in 0..500 {
        // two batches in flight at once, with repeats and a small hot set
        let batch = |rng: &mut Rng| -> Vec<u64> { (0..48).map(|k| if k % 3 == 0 { rng.below(150) } else if k == 1 { n - 1 } else { rng.below(n) }).collect() };
        let (a, b) = (batch(&mut rng), batch(&mut rng));
        let (ta, tb) = (r.start(&a).unwrap(), r.start(&b).unwrap());
        for (rows, t) in [(b, tb), (a, ta)] {
            let got = r.wait(t).unwrap();
            for (row, g) in rows.iter().zip(got.chunks(rb)) {
                let at = offset as usize + *row as usize * rb;
                assert_eq!(g, &data[at..at + rb], "batch {i} row {row}");
            }
        }
    }
    assert!(r.start(&[n]).is_err());
    let again = [1u64, 2, 3];
    let t = r.start(&again).unwrap();
    r.wait(t).unwrap();
    let t = r.start(&again).unwrap();
    assert_eq!(t.misses, 0);
    r.wait(t).unwrap();
    assert!(RowReader::new(&p, offset, rb, n + 1, 0, 1).is_err());
}

/// What a batch put where, and how often it said that it had ended.
#[derive(Default)]
struct Seen {
    rows: Mutex<Vec<(usize, Vec<u8>)>>,
    ends: Mutex<Vec<usize>>,
}

impl RowSink for Seen {
    fn put(&self, at: usize, row: &[u8]) {
        std::thread::sleep(std::time::Duration::from_micros(200)); // so that a batch that ended early would be seen
        self.rows.lock().unwrap().push((at, row.to_vec()));
    }
    fn end(&self) {
        let n = self.rows.lock().unwrap().len();
        self.ends.lock().unwrap().push(n);
    }
}

#[test]
fn rows_go_to_their_places_and_the_end_comes_last() {
    let mut rng = Rng(7);
    let (rb, n) = (144usize, 5_000u64);
    let data = rng.bytes(rb * n as usize);
    let p = tmp("rows-sink.bin");
    std::fs::write(&p, &data).unwrap();
    let r = RowReader::new(&p, 0, rb, n, 2_000 * rb, ROW_THREADS).unwrap();
    for i in 0..60 {
        let mut rows: Vec<u64> = (0..48).map(|k| if k % 3 == 0 { rng.below(40) } else { rng.below(n) }).collect();
        if i % 4 == 3 {
            // all of them are in the cache already
            r.fetch(&rows).unwrap();
            rows.truncate(20);
            let t = r.start(&rows).unwrap();
            r.wait(t).unwrap();
        }
        let to = Arc::new(Seen::default());
        let t = r.start_to(&rows, to.clone()).unwrap();
        let misses = t.misses;
        assert!(i % 4 != 3 || misses == 0, "batch {i}: {misses} rows of a batch that was read before");
        assert!(r.wait(t).unwrap().is_empty());
        let mut got = to.rows.lock().unwrap().clone();
        assert_eq!(*to.ends.lock().unwrap(), [rows.len()], "batch {i} with {misses} misses");
        got.sort();
        for (at, (k, b)) in got.iter().enumerate() {
            let from = rows[at] as usize * rb;
            assert!(at == *k && *b == data[from..from + rb], "batch {i} place {at}");
        }
    }
    let to = Arc::new(Seen::default());
    r.wait(r.start_to(&[], to.clone()).unwrap()).unwrap();
    assert_eq!(*to.ends.lock().unwrap(), [0]);
}

#[test]
fn fetched_rows_are_in_the_cache_when_they_are_asked_for() {
    let data = Rng(9).bytes(100 * 1000);
    let p = tmp("rows-fetch.bin");
    std::fs::write(&p, &data).unwrap();
    let r = RowReader::new(&p, 0, 100, 1000, 100 * 100, 4).unwrap();
    r.fetch(&[3, 500, 3, 999]).unwrap();
    assert!(r.fetch(&[1000]).is_err());
    let t0 = std::time::Instant::now();
    loop {
        let t = r.start(&[500, 3, 999]).unwrap();
        let misses = t.misses;
        assert_eq!(r.wait(t).unwrap(), [&data[50_000..50_100], &data[300..400], &data[99_900..]].concat());
        if misses == 0 {
            break;
        }
        assert!(t0.elapsed().as_secs() < 5);
    }
    // a row that cannot be read is an error only for those who need it
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(50_050).unwrap();
    r.fetch(&[700]).unwrap();
    let to = Arc::new(Seen::default());
    let t = r.start_to(&[3, 700, 10], to.clone()).unwrap();
    assert!(matches!(r.wait(t), Err(Error::Io { .. })));
    assert_eq!(*to.ends.lock().unwrap(), [2]);
}

#[test]
fn a_file_cut_after_open_is_an_error_for_that_batch() {
    let data = Rng(5).bytes(100 * 1000);
    let p = tmp("rows-cut.bin");
    std::fs::write(&p, &data).unwrap();
    let r = RowReader::new(&p, 0, 100, 1000, 0, 4).unwrap();
    // the middle of row 500
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(50_050).unwrap();
    let t = r.start(&[1, 500, 999]).unwrap();
    assert!(matches!(r.wait(t), Err(Error::Io { .. })));
    let t = r.start(&[1, 499]).unwrap();
    assert_eq!(r.wait(t).unwrap(), [&data[100..200], &data[49_900..50_000]].concat());
}

/// A reply asks for a few rows while those of a long prompt are read: they do not wait for them.
#[test]
fn rows_of_a_long_prompt_let_others_pass() {
    let mut rng = Rng(11);
    let (rb, n) = (144usize, 40_000u64);
    let data = rng.bytes(rb * n as usize);
    let p = tmp("rows_bulk.bin");
    std::fs::write(&p, &data).unwrap();
    let r = RowReader::new(&p, 0, rb, n, 1_000 * rb, 8).unwrap();
    let many: Vec<u64> = (0..6).flat_map(|_| 0..n).collect();
    let t0 = std::time::Instant::now();
    let bulk: Vec<RowTicket> = many.chunks(20_000).map(|c| r.start_bulk(c).unwrap()).collect();
    let mut times = Vec::new();
    while times.len() < 40 {
        let rows: Vec<u64> = (0..24).map(|_| rng.below(n)).collect();
        let t = std::time::Instant::now();
        let got = r.wait(r.start(&rows).unwrap()).unwrap();
        times.push(t.elapsed());
        assert!(rows.iter().zip(got.chunks(rb)).all(|(&k, g)| *g == data[k as usize * rb..][..rb]));
    }
    let beside = t0.elapsed();
    for (t, c) in bulk.into_iter().zip(many.chunks(20_000)) {
        assert!(r.wait(t).unwrap().chunks(rb).zip(c).all(|(g, &k)| *g == data[k as usize * rb..][..rb]));
    }
    let all = t0.elapsed();
    times.sort();
    println!("{} rows in {all:?}; 24 others beside them in {:?}, the slowest of 40 in {:?}", many.len(), times[20], times[39]);
    assert!(beside < all && times[36] < all / 10, "{times:?} beside {all:?}");
    // they have not emptied the row cache: a row that was asked for before is still there
    let hot: Vec<u64> = (0..24).collect();
    r.wait(r.start(&hot).unwrap()).unwrap();
    r.wait(r.start_bulk(&many[..30_000]).unwrap()).unwrap();
    assert_eq!(r.start(&hot).unwrap().misses, 0);
}
