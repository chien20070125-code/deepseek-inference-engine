//! What a store of conversations ([`Keep`]) does, wherever its folder is: the tests of ds-state run this with a folder of this PC, those of
//! ds-engine with one at a worker.

use ds_state::page::fake::{make_page, prefix_hashes, row_hashes, FakeBlob};
use ds_state::*;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

/// Opens the store in a folder, for an identity and at most so many bytes, with the codec of `page::fake`.
pub type Open<'a> = &'a dyn Fn(&Path, Key128, u64) -> Result<(Keep, KeepReport), String>;

const MARK: &str = "store.dsrs";
const DAY: Duration = Duration::from_secs(86400);

pub fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dsrs-keep-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn ours(open: Open, d: &Path, max: u64) -> (Keep, KeepReport) {
    open(d, Key128(1, 2), max).unwrap()
}

pub fn talk(seed: u32, n: usize) -> Vec<Unit> {
    units_from_tokens(&(0..n as u32).map(|i| seed * 100_000 + i).collect::<Vec<_>>())
}

/// The rows `from..` of `units`, with a state a few before their end.
pub fn add(k: &mut Keep, units: &[Unit], from: usize) {
    let page = make_page(&prefix_hashes(units), from, units.len(), 16);
    let pos = units.len() - 4;
    let points = if pos > from { vec![NewPoint { pos, kind: PointKind::F, page: Arc::new(FakeBlob(vec![7; 100])) }] } else { Vec::new() };
    k.add(units, from, page, points);
}

/// What a new store gets of a prompt: its match and the position of its state. Every row must be the prompt's.
pub fn brought(k: &mut Keep, units: &[Unit]) -> (usize, usize) {
    let mut s = Store::new(StoreConfig::default());
    k.bring(&mut s, units, 0.0);
    s.check_invariants().unwrap();
    let p = s.plan(units);
    let seat = s.open_seat(&p, 0.0).unwrap().seat;
    let rows: Vec<u64> = s.kv_for(&p, p.match_len).iter().flat_map(|r| row_hashes(r.page.as_ref())).collect();
    assert_eq!(rows, prefix_hashes(units)[..p.match_len]);
    s.release_seat(seat).unwrap_err();
    (p.match_len, p.restore.pos)
}

fn names(d: &Path) -> Vec<String> {
    let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

pub fn files(d: &Path) -> Vec<PathBuf> {
    names(d).into_iter().filter(|n| n.ends_with(".conv")).map(|n| d.join(n)).collect()
}

/// A conversation of two turns (three files) and another one of one.
fn two(open: Open, d: &Path) -> (Vec<Unit>, Vec<Unit>) {
    let (mut k, r) = ours(open, d, 1 << 30);
    assert_eq!(r, KeepReport::default());
    let (a, b) = (talk(1, 900), talk(2, 300));
    add(&mut k, &a[..600], 0);
    add(&mut k, &a[..700], 600);
    add(&mut k, &b, 0);
    add(&mut k, &a, 592);
    (a, b)
}

pub fn conversations_come_back(open: Open) {
    let d = folder("back");
    let (a, b) = two(open, &d);
    let (mut k, r) = ours(open, &d, 1 << 30);
    assert_eq!((r.files, r.damaged, r.old), (4, 0, 0));
    assert_eq!(brought(&mut k, &a), (900, 896));
    assert_eq!(brought(&mut k, &b), (300, 296));
    // a prompt that leaves the reply out, or differs early
    assert_eq!(brought(&mut k, &[&a[..600], &talk(3, 9)[..]].concat()), (600, 596));
    assert_eq!(brought(&mut k, &talk(4, 50)), (0, 0));
    // what is there already is not written again
    add(&mut k, &a[..600], 0);
    k.sync();
    assert_eq!(files(&d).len(), 4);
    // a turn that goes on from what was brought
    let c = [&a[..], &talk(5, 40)[..]].concat();
    add(&mut k, &c, 896);
    drop(k);
    assert_eq!(brought(&mut ours(open, &d, 1 << 30).0, &c), (940, 936));
    std::fs::remove_dir_all(&d).unwrap();
}

pub fn a_whole_state_is_kept_where_part_of_one_was(open: Open) {
    let d = folder("kind");
    let mut k = ours(open, &d, 1 << 30).0;
    let a = talk(1, 600);
    let at = |kind| vec![NewPoint { pos: 596, kind, page: Arc::new(FakeBlob(vec![7; 100])) as _ }];
    k.add(&a, 0, make_page(&prefix_hashes(&a), 0, 600, 16), at(PointKind::M));
    k.add(&a, 592, make_page(&prefix_hashes(&a), 592, 600, 16), at(PointKind::F));
    drop(k);
    assert_eq!(brought(&mut ours(open, &d, 1 << 30).0, &a), (600, 596));
    std::fs::remove_dir_all(&d).unwrap();
}

pub fn pictures_come_back(open: Open) {
    let d = folder("pictures");
    let mut a = talk(1, 20);
    a.extend(picture_units(Key128(5, 6), 30));
    a.extend(talk(2, 20));
    add(&mut ours(open, &d, 1 << 30).0, &a, 0);
    let mut k = ours(open, &d, 1 << 30).0;
    assert_eq!(brought(&mut k, &a), (70, 66));
    let mut other = a.clone();
    other[20..50].copy_from_slice(&picture_units(Key128(5, 7), 30));
    assert_eq!(brought(&mut k, &other).0, 20);
    drop(k);
    std::fs::remove_dir_all(&d).unwrap();
}

pub fn a_damaged_file_costs_only_what_goes_on_from_it(open: Open) {
    // cut off in the head or the body, as a kill in the middle of writing leaves it; or one bit other than written
    for hurt in 0..3 {
        // the first file, which all of the conversation goes on from, or its last one
        for (which, left) in [(0, (0, 0)), (3, (700, 696))] {
            let d = folder(&format!("hurt{hurt}{which}"));
            let (a, b) = two(open, &d);
            let file = files(&d)[which].clone();
            let mut bytes = std::fs::read(&file).unwrap();
            match hurt {
                0 => bytes.truncate(30),
                1 => bytes.truncate(bytes.len() - 7),
                _ => {
                    let at = bytes.len() - 40;
                    bytes[at] ^= 1;
                }
            }
            std::fs::write(&file, bytes).unwrap();
            std::fs::write(d.join("00000000000000ff.conv.tmp"), b"half").unwrap();
            let (mut k, r) = ours(open, &d, 1 << 30);
            let remain = if which == 0 { 1 } else { 3 };
            // a turned bit shows when the rows are read, the rest at the start
            assert_eq!((r.files, r.damaged), if hurt == 2 { (4, 1) } else { (remain, 5 - remain) }, "{hurt} {which}");
            assert_eq!(brought(&mut k, &a), left, "{hurt} {which}");
            assert_eq!(brought(&mut k, &b), (300, 296), "{hurt} {which}");
            k.sync();
            assert_eq!(names(&d).len(), remain + 1, "{hurt} {which}: {:?}", names(&d));
            drop(k);
            std::fs::remove_dir_all(&d).unwrap();
        }
    }
}

pub fn another_identity_is_left_alone(open: Open) {
    let d = folder("identity");
    two(open, &d);
    std::fs::write(d.join("00000000000000ff.conv.tmp"), b"half").unwrap();
    let before = names(&d);
    let e = open(&d, Key128(1, 3), 1 << 30).err().unwrap();
    assert!(e.contains("left alone") && e.contains(&d.display().to_string()), "{e}");
    assert_eq!(names(&d), before);
    std::fs::remove_file(d.join(MARK)).unwrap();
    assert!(open(&d, Key128(1, 2), 1 << 30).err().unwrap().contains("no store.dsrs"));
    assert_eq!(names(&d).len(), before.len() - 1);
    std::fs::remove_dir_all(&d).unwrap();
}

pub fn the_size_and_the_age_are_kept(open: Open) {
    let d = folder("size");
    let mut k = ours(open, &d, 30_000).0;
    let all: Vec<_> = (1..=6).map(|s| talk(s, 500)).collect();
    for a in &all {
        add(&mut k, a, 0);
        std::thread::sleep(Duration::from_millis(5));
    }
    k.sync();
    let on_disk = |d: &Path| files(d).iter().map(|f| std::fs::metadata(f).unwrap().len()).sum::<u64>();
    assert!(on_disk(&d) <= 30_000 && files(&d).len() == 2, "{} bytes", on_disk(&d));
    assert_eq!(brought(&mut k, &all[5]).0, 500);
    assert_eq!(brought(&mut k, &all[0]).0, 0);
    drop(k);
    // a smaller size at the next start, and then nothing used for more than the age
    let (k, r) = ours(open, &d, 15_000);
    assert_eq!((r.files, r.old), (1, 1));
    drop(k);
    let long_ago = SystemTime::now() - 7 * DAY - Duration::from_secs(60);
    files(&d).iter().for_each(|f| File::options().write(true).open(f).unwrap().set_modified(long_ago).unwrap());
    let (k, r) = ours(open, &d, 15_000);
    assert_eq!((r.files, r.old), (0, 1));
    drop(k);
    assert!(files(&d).is_empty());
    std::fs::remove_dir_all(&d).unwrap();
}

/// The one that was gone on with last stays, also when that was before a restart.
pub fn what_was_used_last_stays(open: Open) {
    let d = folder("used");
    let mut k = ours(open, &d, 1 << 30).0;
    let all: Vec<_> = (1..=3).map(|s| talk(s, 500)).collect();
    all.iter().for_each(|a| add(&mut k, a, 0));
    k.sync();
    // days ago, the first one longest
    for (f, days) in files(&d).iter().zip([6, 5, 4]) {
        File::options().write(true).open(f).unwrap().set_modified(SystemTime::now() - days * DAY).unwrap();
    }
    drop(k);
    let mut k = ours(open, &d, 1 << 30).0;
    assert_eq!(brought(&mut k, &all[0]).0, 500);
    drop(k);
    let used = std::fs::metadata(&files(&d)[0]).unwrap().modified().unwrap();
    assert!(used.elapsed().is_ok_and(|t| t < Duration::from_secs(60)), "{used:?}");
    let (mut k, r) = ours(open, &d, 15_000);
    assert_eq!((r.files, r.old), (1, 2));
    assert_eq!(brought(&mut k, &all[0]).0, 500);
    drop(k);
    std::fs::remove_dir_all(&d).unwrap();
}

pub fn forget_deletes_the_store_and_nothing_else(open: Open) {
    let d = folder("forget");
    let (a, _) = two(open, &d);
    std::fs::write(d.join("notes.txt"), b"mine").unwrap();
    std::fs::write(d.join("other.conv"), b"mine").unwrap();
    // under the feet of a store that is open: that one writes nothing more
    let mut k = ours(open, &d, 1 << 30).0;
    assert_eq!(Keep::forget(&d), Ok(4));
    assert_eq!(names(&d), ["notes.txt", "other.conv"]);
    add(&mut k, &[&a[..], &talk(5, 40)[..]].concat(), 900);
    add(&mut k, &talk(6, 100), 0);
    drop(k);
    assert_eq!(names(&d), ["notes.txt", "other.conv"]);
    assert!(Keep::forget(&d).unwrap_err().contains("not a store"));
    assert!(Keep::forget(&folder("nothing")).is_err());
    std::fs::remove_dir_all(&d).unwrap();
}
