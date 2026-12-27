//! What a store of conversations ([`Keep`]) does, wherever its folder is: the tests of ds-state run this with a folder of this PC, those of
//! ds-engine with one at a worker.

use ds_state::keep::{Files, Local};
use ds_state::page::fake::{make_page, prefix_hashes, row_hashes, FakeBlob};
use ds_state::*;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

/// Opens the store in a folder, for an identity and at most so many bytes, with the codec of `page::fake`.
pub type Open<'a> = &'a dyn Fn(&Path, Key128, u64) -> Result<(Keep, KeepReport), String>;

const MARK: &str = "store.dsrs";
/// The heads of all files, for the next start.
pub const INDEX: &str = "ffffffffffffffff.conv.tmp";
const DAY: Duration = Duration::from_secs(86400);

pub fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dsrs-keep-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

pub fn ours(open: Open, d: &Path, max: u64) -> (Keep, KeepReport) {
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

pub fn names(d: &Path) -> Vec<String> {
    let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

pub fn files(d: &Path) -> Vec<PathBuf> {
    names(d).into_iter().filter(|n| n.ends_with(".conv")).map(|n| d.join(n)).collect()
}

/// A conversation of two turns (three files) and another one of one.
pub fn two(open: Open, d: &Path) -> (Vec<Unit>, Vec<Unit>) {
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
    // One that is taken for the first one, as only a part of its key is compared before a file is read. Rows depend on all that lies before them:
    // what comes behind the first one is not for this one, whether the store has nothing yet or has all that lies before
    add(&mut k, &[&a[..], &talk(3, 20)[..]].concat(), 70);
    k.sync();
    let mut like = [&a[..], &talk(3, 20)[..]].concat();
    like[20..50].copy_from_slice(&picture_units(Key128(5 | 1 << 40, 6), 30));
    assert_eq!(brought(&mut k, &like).0, 20);
    let mut s = Store::new(StoreConfig::default());
    s.put_rows(&[], RowsCommit { units: &like[..70], page: make_page(&prefix_hashes(&like), 0, 70, 16), points: Vec::new() }, 0.0).unwrap();
    assert_eq!((k.bring(&mut s, &like, 0.0), s.plan(&like).raw_match), (0, 70));
    assert_eq!(brought(&mut k, &[&a[..], &talk(3, 20)[..]].concat()).0, 90);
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
            // (and the mark and the index)
            assert_eq!(names(&d).len(), remain + 2, "{hurt} {which}: {:?}", names(&d));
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

pub fn set_time(f: &Path, t: SystemTime) {
    File::options().write(true).open(f).unwrap().set_modified(t).unwrap();
}

/// What a folder shows of its files: name, size, time and beginning. `index`: with its index, or without one.
fn shown(d: &Path, index: bool) -> Vec<(String, u64, u64, Vec<u8>)> {
    let l = if index { Local::new(d) } else { Local::with_index(d, &d.join("nowhere").join("index")) };
    let mut v = Vec::new();
    l.list(&mut |f| {
        v.push((f.name.to_string(), f.bytes, f.time, f.start.to_vec()));
        true
    })
    .unwrap();
    v.sort();
    v
}

/// The index of a folder has what its files say, and has all of it: it shows the same for a copy whose files hold nonsense. And there is nothing
/// in it but entries.
pub fn index_is_right(d: &Path, what: &str) {
    let (index, mut at) = (std::fs::read(d.join(INDEX)).unwrap(), 0);
    while at < index.len() {
        assert!(index[at..].starts_with(b"DSHEAD01"), "{what}: something else at {at}");
        at += 52 + u32::from_le_bytes(index[at + 16..at + 20].try_into().unwrap()) as usize;
    }
    assert_eq!(at, index.len(), "{what}");
    let copy = d.with_extension("copy");
    let _ = std::fs::remove_dir_all(&copy);
    std::fs::create_dir_all(&copy).unwrap();
    for n in [MARK, INDEX] {
        std::fs::write(copy.join(n), std::fs::read(d.join(n)).unwrap()).unwrap();
    }
    for f in files(d) {
        let (m, to) = (std::fs::metadata(&f).unwrap(), copy.join(f.file_name().unwrap()));
        std::fs::write(&to, vec![0; m.len() as usize]).unwrap();
        set_time(&to, m.modified().unwrap());
    }
    let of = |v: Vec<(String, u64, u64, Vec<u8>)>| v.into_iter().filter(|f| f.0 != MARK).collect::<Vec<_>>();
    let (index, files) = (of(shown(&copy, true)), of(shown(d, false)));
    assert!(!files.is_empty() && files.iter().all(|f| f.3.starts_with(b"DSKEEP01")), "{what}");
    assert!(index == files, "{what}: {} files, {} are not so in the index", files.len(), files.iter().filter(|f| !index.contains(f)).count());
    std::fs::remove_dir_all(&copy).unwrap();
}

/// Is there any text of a conversation in the index?
pub fn in_the_index(d: &Path, units: &[Unit]) -> bool {
    let index = std::fs::read(d.join(INDEX)).unwrap();
    units.windows(4).step_by(units.len() / 10).any(|u| {
        let text: Vec<u8> = u.iter().flat_map(|u| if let Unit::Tok(t) = u { [&[0][..], &t.to_le_bytes()].concat() } else { panic!() }).collect();
        index.windows(20).any(|w| w == text)
    })
}

/// After writes, uses, deletions and a restart no file has to be opened, and nothing is left of what was deleted.
pub fn the_index_has_what_the_files_say(open: Open) {
    let d = folder("index");
    let (a, b) = two(open, &d);
    index_is_right(&d, "after writes");
    let mut k = ours(open, &d, 1 << 30).0;
    assert_eq!(brought(&mut k, &a).0, 900);
    k.sync();
    index_is_right(&d, "after a use");
    // a head of more than one message on its way to a worker, and one that is as long as a piece of the index
    let (c, e) = ([&a[..], &talk(5, 70_000)[..]].concat(), talk(8, 850_000));
    add(&mut k, &c, 896);
    add(&mut k, &b, 0);
    let small = |k: &mut Keep, u: &[Unit]| k.add(u, 0, make_page(&prefix_hashes(u), 0, u.len(), 8), Vec::new());
    small(&mut k, &e);
    add(&mut k, &talk(9, 10), 0);
    drop(k);
    index_is_right(&d, "after a restart, uses and writes");
    // a smaller size at the next start
    let (mut k, r) = ours(open, &d, 6_000_000);
    assert_eq!((r.files + r.old, r.damaged), (7, 0));
    assert!(r.old > 0 && r.files > 0, "{r:?}");
    k.sync();
    index_is_right(&d, "after deletions");
    let all = [&a, &b, &c, &e, &talk(9, 10)];
    let gone: Vec<bool> = all.iter().map(|u| brought(&mut k, u).0 == 0).collect();
    assert!(gone.contains(&true) && gone.contains(&false), "{gone:?}");
    all.iter().zip(&gone).for_each(|(u, gone)| assert!(in_the_index(&d, u) != *gone));
    let f = talk(7, 300);
    add(&mut k, &f, 0);
    drop(k);
    index_is_right(&d, "after a write behind deletions");
    // deleted by somebody else, and a file that is written once more
    std::fs::remove_file(files(&d).last().unwrap()).unwrap();
    assert!(in_the_index(&d, &f));
    let mut k = ours(open, &d, 1 << 30).0;
    assert!(!in_the_index(&d, &f));
    add(&mut k, &f, 0);
    drop(k);
    let last = files(&d).last().unwrap().clone();
    let l = Local::new(&d);
    l.list(&mut |_| true).unwrap();
    for _ in 0..2 {
        l.write(last.file_name().unwrap().to_str().unwrap(), &[&std::fs::read(&last).unwrap()]).unwrap();
    }
    index_is_right(&d, "written once more");
    l.delete(last.file_name().unwrap().to_str().unwrap()).unwrap();
    assert!(!in_the_index(&d, &f));
    // by a program that has not looked through the folder yet
    let last = files(&d).last().unwrap().clone();
    Local::new(&d).touch(last.file_name().unwrap().to_str().unwrap(), 1_800_000_000_123_456_789).unwrap();
    index_is_right(&d, "a use without a look before");
    std::fs::remove_dir_all(&d).unwrap();
}

/// Files that somebody has changed: what counts is what they say, not the index.
pub fn files_that_change_behind_its_back(open: Open) {
    let (d, other) = (folder("behind"), folder("behind-other"));
    let all: Vec<_> = (1..=8).map(|s| talk(s, 500)).collect();
    let mut k = ours(open, &d, 1 << 30).0;
    all[..6].iter().for_each(|a| add(&mut k, a, 0));
    drop(k);
    let mut k = ours(open, &other, 1 << 30).0;
    all.iter().for_each(|a| add(&mut k, a, 0));
    drop(k);
    index_is_right(&d, "before");
    // all are of the same size. Two change their names with each other, one is a copy of another, one is gone, one is new, and one is damaged
    let f = files(&d);
    let (x, new) = (d.join("x"), files(&other)[6].clone());
    [(&f[0], &x), (&f[1], &f[0]), (&x, &f[1])].into_iter().for_each(|(a, b)| std::fs::rename(a, b).unwrap());
    std::fs::copy(&f[2], &f[3]).unwrap();
    std::fs::remove_file(&f[4]).unwrap();
    std::fs::copy(&new, d.join(new.file_name().unwrap())).unwrap();
    let mut b = std::fs::read(&f[5]).unwrap();
    b[60] ^= 4;
    std::fs::write(&f[5], b).unwrap();
    let (mut k, r) = ours(open, &d, 1 << 30);
    assert_eq!((r.files, r.damaged, r.old), (5, 1, 0));
    let there = all.iter().map(|a| brought(&mut k, a).0).collect::<Vec<_>>();
    assert_eq!(there, [500, 500, 500, 0, 0, 0, 500, 0]);
    drop(k);
    index_is_right(&d, "after");
    all.iter().zip(there).for_each(|(a, n)| assert!(in_the_index(&d, a) == (n > 0)));
    // damage that nothing shows, not even the time: it comes out when the file is read, and nothing wrong comes back
    let f = files(&d)[0].clone();
    let (time, mut b) = (std::fs::metadata(&f).unwrap().modified().unwrap(), std::fs::read(&f).unwrap());
    b[60] ^= 4;
    std::fs::write(&f, b).unwrap();
    set_time(&f, time);
    let (mut k, r) = ours(open, &d, 1 << 30);
    assert_eq!((r.files, r.damaged), (5, 0));
    assert_eq!((brought(&mut k, &all[1]).0, brought(&mut k, &all[0]).0), (0, 500));
    drop(k);
    assert!(!f.exists());
    // of another size, though the time is the same: that shows at the start
    let f = files(&d)[0].clone();
    let (time, b) = (std::fs::metadata(&f).unwrap().modified().unwrap(), std::fs::read(&f).unwrap());
    std::fs::write(&f, &b[..b.len() - 1]).unwrap();
    set_time(&f, time);
    let r = ours(open, &d, 1 << 30).1;
    assert_eq!((r.files, r.damaged), (3, 1));
    [d, other].iter().for_each(|d| std::fs::remove_dir_all(d).unwrap());
}

/// A folder that an older program has used: it has no index, and what that one has written, used and deleted is as the files say.
pub fn a_folder_without_an_index(open: Open) {
    let d = folder("older");
    let (a, b) = two(open, &d);
    let old = std::fs::read(d.join(INDEX)).unwrap();
    // to such a program the index is half a file, whose name it knows and which it deletes
    let id = u64::from_str_radix(INDEX.strip_suffix(".conv.tmp").unwrap(), 16).unwrap();
    assert!(id > 0 && format!("{id:016x}.conv.tmp") == INDEX && !old.starts_with(b"DSKEEP01"));
    std::fs::remove_file(d.join(INDEX)).unwrap();
    let c = talk(6, 400);
    add(&mut ours(open, &d, 1 << 30).0, &c, 0);
    std::fs::remove_file(d.join(INDEX)).unwrap();
    for _ in 0..2 {
        let (mut k, r) = ours(open, &d, 1 << 30);
        assert_eq!((r.files, r.damaged, r.old), (5, 0, 0));
        assert_eq!((brought(&mut k, &a), brought(&mut k, &b), brought(&mut k, &c)), ((900, 896), (300, 296), (400, 396)));
        drop(k);
        index_is_right(&d, "learned from the files");
    }
    // an index from before, as after a copy from somewhere: what has changed since is read from the files
    std::fs::write(d.join(INDEX), old).unwrap();
    assert_eq!(ours(open, &d, 1 << 30).1.files, 5);
    index_is_right(&d, "an old index");
    std::fs::remove_dir_all(&d).unwrap();
}

/// What is no more there does not stay in the index for ever.
pub fn the_index_is_written_anew(open: Open) {
    let d = folder("index-anew");
    let size = || std::fs::metadata(d.join(INDEX)).unwrap().len();
    let mut k = ours(open, &d, 60_000).0;
    let all: Vec<_> = (1..=60).map(|s| talk(s, 500)).collect();
    all.iter().for_each(|a| add(&mut k, a, 0));
    drop(k);
    let (before, n) = (size(), files(&d).len());
    assert!(before > 60 * 2500 && n == 5, "{before} bytes, {n} files");
    let mut k = ours(open, &d, 60_000).0;
    assert!(size() < 6 * 2600, "{} bytes", size());
    index_is_right(&d, "written anew");
    // and it goes on
    assert_eq!(brought(&mut k, &all[59]).0, 500);
    add(&mut k, &talk(70, 500), 0);
    k.sync();
    index_is_right(&d, "gone on with");
    assert_eq!(names(&d).len(), 5 + 2);
    drop(k);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Two starts at once, and one that comes while another one writes.
pub fn two_starts_at_once(open: Open) {
    let d = folder("twice");
    let (a, b) = two(open, &d);
    for index in [true, false] {
        if !index {
            std::fs::remove_file(d.join(INDEX)).unwrap();
        }
        let mut k = ours(open, &d, 1 << 30).0;
        (0..20).for_each(|s| add(&mut k, &talk(10 + s, 300), 0));
        let mut l = ours(open, &d, 1 << 30).0;
        assert_eq!((brought(&mut l, &a), brought(&mut l, &b)), ((900, 896), (300, 296)));
        drop(k);
        drop(l);
        // (the second start deletes what is half written, and that may be the file that the first one is writing)
        let (mut k, r) = ours(open, &d, 1 << 30);
        let there = (0..20).filter(|s| brought(&mut k, &talk(10 + s, 300)).0 == 300).count();
        assert!(there >= 19 && (r.files, r.damaged) == (4 + there, 0), "{there} {r:?}");
        assert_eq!((brought(&mut k, &a).0, brought(&mut k, &b).0), (900, 300));
        drop(k);
        index_is_right(&d, "after both");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
