//! The store of conversations with a folder of this PC. (With one at a worker: the tests of ds-engine's far.rs.)

use ds_state::page::fake::FakeCodec;
use ds_state::{Key128, Keep, KeepReport};
use rules::{add, brought, files, folder, index_is_right, names, ours, set_time, talk, two, INDEX};
use std::path::Path;
use std::sync::Arc;

#[path = "common/keep.rs"]
mod rules;

fn open(dir: &Path, identity: Key128, max: u64) -> Result<(Keep, KeepReport), String> {
    Keep::open(dir, identity, max, Arc::new(FakeCodec))
}

macro_rules! rules {
    ($($name:ident)*) => { $(
        #[test]
        fn $name() {
            rules::$name(&open);
        }
    )* };
}

rules! {
    conversations_come_back
    a_whole_state_is_kept_where_part_of_one_was
    pictures_come_back
    a_damaged_file_costs_only_what_goes_on_from_it
    another_identity_is_left_alone
    the_size_and_the_age_are_kept
    what_was_used_last_stays
    forget_deletes_the_store_and_nothing_else
    the_index_has_what_the_files_say
    files_that_change_behind_its_back
    a_folder_without_an_index
    the_index_is_written_anew
    two_starts_at_once
}

/// Whoever does not like the mark wants to see no more: then nothing is opened, and there is no index afterwards. (A worker has looked further by
/// the time it hears of that.)
#[test]
fn a_store_of_another_one_gets_no_index() {
    let d = folder("unwanted");
    two(&open, &d);
    std::fs::remove_file(d.join(INDEX)).unwrap();
    let before = names(&d);
    assert!(open(&d, Key128(1, 3), 1 << 30).is_err());
    assert_eq!(names(&d), before);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Damaged in whatever way, or of another folder: the same conversations are there, and the index is right again afterwards.
#[test]
fn a_damaged_index_costs_nothing() {
    let (d, other) = (folder("index-hurt"), folder("index-other"));
    let (a, b) = two(&open, &d);
    // of the same sizes, and with the same names
    let mut k = ours(&open, &other, 1 << 30).0;
    let x = talk(3, 900);
    [(0, 600), (600, 700)].into_iter().for_each(|(from, to)| add(&mut k, &x[..to], from));
    add(&mut k, &talk(4, 300), 0);
    add(&mut k, &x, 592);
    drop(k);
    let (path, foreign) = (d.join(INDEX), std::fs::read(other.join(INDEX)).unwrap());
    std::fs::remove_dir_all(&other).unwrap();
    let good = std::fs::read(&path).unwrap();
    let times: Vec<_> = files(&d).into_iter().map(|f| (std::fs::metadata(&f).unwrap().modified().unwrap(), f)).collect();
    let n = good.len();
    assert_eq!(n, foreign.len());
    // the entries, in another order
    let mut at: Vec<usize> = good.windows(8).enumerate().filter(|w| w.1 == b"DSHEAD01").map(|w| w.0).collect();
    assert_eq!(at.len(), 4);
    at.push(n);
    let turned: Vec<u8> = at.windows(2).rev().flat_map(|w| &good[w[0]..w[1]]).copied().collect();
    let mut bad = vec![Vec::new(), vec![0; n], vec![0xff; 3 * n], b"DSHEAD01".repeat(n / 8), foreign.clone(), turned];
    bad.extend([[&foreign[..], &good].concat(), [&good[..], &foreign].concat(), [&good[..], &good].concat()]);
    // written halfway, and then went on
    bad.extend((1..n).step_by(n / 19).flat_map(|k| [good[..k].to_vec(), [&good[..k], &good[..]].concat(), good[k..].to_vec()]));
    // other bits than written: the fields of the first entry, and here and there
    bad.extend((0..40).chain((40..n).step_by(n / 41)).map(|k| {
        let mut b = good.clone();
        b[k] ^= 1 << (k % 8);
        b
    }));
    for (k, index) in bad.iter().enumerate() {
        std::fs::write(&path, index).unwrap();
        times.iter().for_each(|(t, f)| set_time(f, *t));
        let (mut s, r) = ours(&open, &d, 1 << 30);
        assert_eq!((r.files, r.damaged, r.old), (4, 0, 0), "{k}");
        assert_eq!((brought(&mut s, &a), brought(&mut s, &b)), ((900, 896), (300, 296)), "{k}");
        drop(s);
        index_is_right(&d, &k.to_string());
    }
    // not there; not to be opened; and what a kill leaves that comes while it is written anew
    std::fs::remove_file(&path).unwrap();
    std::fs::write(d.join("fffffffffffffffe.conv.tmp"), &good[..n / 2]).unwrap();
    let (s, r) = ours(&open, &d, 1 << 30);
    assert_eq!((r.files, r.damaged, r.old), (4, 1, 0));
    drop(s);
    index_is_right(&d, "a new one");
    assert_eq!(names(&d).len(), 4 + 2);
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    for _ in 0..2 {
        let (mut s, r) = ours(&open, &d, 1 << 30);
        assert_eq!((r.files, r.damaged, r.old), (4, 0, 0));
        assert_eq!(brought(&mut s, &a), (900, 896));
    }
    std::fs::remove_dir_all(&d).unwrap();
}
