//! Table rows of long prompts read through a mapping give what the reading threads give.

mod common;
use common::{tmp, Rng};
use ds_store::*;

#[test]
fn a_mapping_reads_the_same_bytes() {
    let mut rng = Rng(31);
    // rows that cross pages, and a last row that ends with the file
    let (rb, n, offset) = (144usize, 20_000u64, 1234u64);
    let data = rng.bytes(offset as usize + rb * n as usize);
    let p = tmp("rows-map.bin");
    std::fs::write(&p, &data).unwrap();
    let mut r = RowReader::new(&p, offset, rb, n, 100 * rb, 4).unwrap();
    r.map_bulk(3).unwrap();
    assert!(r.map_bulk(3).is_err());
    let want = |rows: &[u64]| -> Vec<u8> { rows.iter().flat_map(|&k| data[offset as usize + k as usize * rb..][..rb].to_vec()).collect() };
    // enough rows for several views, with repeats, batches of many sizes and windows in between
    for i in 0..80 {
        let mut many: Vec<u64> = (0..[0, 1, 255, 256, 257, 30_000][i % 6]).map(|_| rng.below(n)).collect();
        many.extend([0, n - 1, n - 1]);
        let few: Vec<u64> = (0..48).map(|_| rng.below(n)).collect();
        let (a, b) = (r.start_bulk(&many).unwrap(), r.start(&few).unwrap());
        assert_eq!(r.wait(b).unwrap(), want(&few), "batch {i}");
        assert!(r.wait(a).unwrap() == want(&many), "batch {i}");
    }
    for _ in 0..40 {
        let many: Vec<u64> = (0..30_000).map(|_| rng.below(n)).collect();
        assert!(r.wait(r.start_bulk(&many).unwrap()).unwrap() == want(&many));
    }
    assert!(r.start_bulk(&[n]).is_err());
    assert_eq!(r.wait(r.start_bulk(&[]).unwrap()).unwrap(), Vec::<u8>::new());
    // many callers at once
    std::thread::scope(|s| {
        for k in 0..8u64 {
            let (r, want) = (&r, &want);
            s.spawn(move || {
                let mut rng = Rng(200 + k);
                for _ in 0..20 {
                    let rows: Vec<u64> = (0..2_000).map(|_| rng.below(n)).collect();
                    assert!(r.wait(r.start_bulk(&rows).unwrap()).unwrap() == want(&rows));
                }
            });
        }
    });
    // dropped with chunks still queued: the threads finish them and end
    let left = r.start_bulk(&(0..n).collect::<Vec<_>>()).unwrap();
    drop(r);
    drop(left);
}

#[test]
fn a_file_that_is_too_short_is_not_mapped() {
    let data = Rng(33).bytes(100 * 1000);
    let p = tmp("rows-map-cut.bin");
    std::fs::write(&p, &data).unwrap();
    let mut r = RowReader::new(&p, 0, 100, 1000, 0, 2).unwrap();
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(50_050).unwrap();
    assert!(matches!(r.map_bulk(2), Err(Error::ShortFile { .. })));
    let t = r.start_bulk(&[1, 499]).unwrap();
    assert_eq!(r.wait(t).unwrap(), [&data[100..200], &data[49_900..50_000]].concat());
}
