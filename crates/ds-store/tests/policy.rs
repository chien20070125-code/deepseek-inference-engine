//! Property test of the expert cache: random uses, plans, copies, lends and give-ups.

mod common;
use common::Rng;
use ds_store::*;
use std::collections::HashMap;

const STEPS: u64 = 1_000_000;

#[test]
fn a_slot_holds_what_the_table_says() {
    let mut rng = Rng(4);
    let class_of: Vec<u8> = (0..200).map(|e| (e % 5 == 0) as u8).collect();
    let classes = [ClassCfg { slot_bytes: 100, slots: 40 }, ClassCfg { slot_bytes: 200, slots: 8 }];
    let mut c = ExpertCache::new(CacheConfig { keep: 0.96, ..Default::default() }, &classes, &[40, 8], &class_of);
    // what the test believes: slot -> expert, lent and given-up slots
    let mut held: HashMap<u32, u32> = HashMap::new();
    let mut pending: Vec<u32> = Vec::new();
    let mut lent: Vec<u32> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut swaps, mut evictions, mut lends) = (0u64, 0u64, 0u64);
    for step in 0..STEPS {
        match rng.below(10) {
            0..=4 => {
                let shift = (step / 50_000) * 17;
                let picks: Vec<u32> = (0..1 + rng.below(12)).map(|_| ((rng.below(200) * rng.below(200) / 200 + shift) % 200) as u32).collect();
                c.count(&picks, 1 + rng.below(4) as u32);
            }
            5 => {
                let max = if rng.below(10) == 0 { usize::MAX } else { rng.below(6) as usize };
                let copies = c.plan(max);
                assert!(copies.len() <= max, "step {step}");
                for k in copies {
                    assert!(!lent.contains(&k.slot) && !given.contains(&k.slot), "step {step}: copy into a lent slot");
                    let old = held.insert(k.slot, k.expert);
                    assert_eq!(old, k.evicted, "step {step}");
                    evictions += old.is_some() as u64;
                    assert_eq!(c.class_of(k.expert), (k.slot >= 40) as usize, "step {step}: wrong class");
                    swaps += 1;
                    pending.push(k.expert);
                }
            }
            6..=7 => {
                if !pending.is_empty() {
                    let e = pending.swap_remove(rng.below(pending.len() as u64) as usize);
                    c.copy_done(e);
                    assert!(c.table()[e as usize] >= 0, "step {step}");
                }
            }
            8 => {
                if rng.below(20) == 0 {
                    // the place of n slots whose experts have the least heat: compared with all places
                    let n = rng.below(30) as u32;
                    let free = |s: u32| !lent.contains(&s) && !given.contains(&s) && held.get(&s).is_none_or(|e| !pending.contains(e));
                    let heat = |r: std::ops::Range<u32>| r.filter_map(|s| held.get(&s)).map(|&e| c.heat(e) as f64).sum::<f64>();
                    let least = (0..=48 - n).filter(|&a| (a..a + n).all(free)).map(|a| heat(a..a + n)).min_by(f64::total_cmp);
                    let heats: Vec<f64> = (0..48).map(|s| heat(s..s + 1)).collect();
                    let got = c.lend(|a, b| b - a >= n);
                    if n > 0 {
                        assert_eq!(got.is_some(), least.is_some(), "step {step}: {n} slots");
                    }
                    if let (Some(r), Some(least)) = (&got, least) {
                        let mine: f64 = heats[r.start as usize..r.end as usize].iter().sum();
                        assert!(r.len() == n as usize && mine <= least + 1e-6 * (1.0 + least), "step {step}: {r:?} has heat {mine}, the least is {least}");
                    }
                    for s in got.into_iter().flatten() {
                        lends += 1;
                        held.remove(&s);
                        lent.push(s);
                    }
                } else if rng.below(10) == 0 {
                    c.take_back();
                    lent.clear();
                }
            }
            _ => {
                let class = rng.below(2) as usize;
                if rng.below(50) == 0 {
                    for s in c.give_up(class, rng.below(10) as u32) {
                        held.remove(&s);
                        given.push(s);
                    }
                } else if rng.below(20) == 0 {
                    let n = c.restore(class, rng.below(10) as u32);
                    let mut mine: Vec<u32> = given.iter().copied().filter(|&s| (s >= 40) as usize == class).collect();
                    mine.sort();
                    mine.truncate(n as usize);
                    given.retain(|s| !mine.contains(s));
                }
            }
        }
        // table and belief agree; an expert is in at most one slot
        let shown = c.table().iter().filter(|&&s| s != NO_SLOT).count();
        let waiting = held.values().filter(|&&e| pending.contains(&e)).count();
        assert_eq!(shown + waiting, held.len(), "step {step}");
        for (&s, &e) in &held {
            let t = c.table()[e as usize];
            assert!(t == s as i32 || (t == NO_SLOT && pending.contains(&e)), "step {step}: expert {e} slot {s} table {t}");
        }
    }
    println!("{STEPS} steps: {swaps} copies, {evictions} evictions, {lends} slots lent");
    assert!(swaps > 10_000 && evictions > 5_000 && lends > 1_000);
}

/// What the caller of the cache does: the bytes in VRAM and in host memory (here just the expert's number), and the copies.
struct Memory {
    vram: Vec<Option<u32>>,
    host: Vec<Option<u32>>,
    /// Where each expert's host copy is.
    home: Vec<Option<usize>>,
    /// Copies on their way: expert, slot (None: the files), host place, to host memory?
    way: Vec<(u32, Option<u32>, usize, bool)>,
}

impl Memory {
    fn start(&mut self, copies: Vec<Copy>, saves: Vec<Save>) {
        for k in copies {
            self.vram[k.slot as usize] = None;
            self.way.push((k.expert, Some(k.slot), self.home[k.expert as usize].expect("a copy without a source"), false));
        }
        for k in saves {
            let at = self.home[k.instead_of as usize].take().expect("a save without a place");
            self.host[at] = None;
            self.way.push((k.expert, k.slot, at, true));
        }
    }

    /// Copy `i` arrives; its source must have stayed as it was all the time.
    fn arrive(&mut self, c: &mut ExpertCache, i: usize) {
        match self.land(i) {
            (e, true) => c.saved(e),
            (e, false) => c.copy_done(e),
        }
    }

    /// Its bytes are there. Returns the expert, and whether it is back in host memory.
    fn land(&mut self, i: usize) -> (u32, bool) {
        let (e, slot, at, back) = self.way.swap_remove(i);
        let (from, to) = match slot {
            None => (Some(e), &mut self.host[at]),
            Some(s) if back => (self.vram[s as usize], &mut self.host[at]),
            Some(s) => (self.host[at], &mut self.vram[s as usize]),
        };
        assert_eq!((from, *to), (Some(e), None));
        *to = from;
        if back {
            self.home[e as usize] = Some(at);
        }
        (e, back)
    }

    fn settle(&mut self, c: &mut ExpertCache) {
        while !self.way.is_empty() {
            self.arrive(c, 0);
        }
    }

    /// Every expert can be computed: from its slot, from its host copy, or if it has neither from the files. That goes for four, and for
    /// two more while one of them changes.
    fn check(&self, c: &ExpertCache) -> Vec<u32> {
        let mut nowhere = Vec::new();
        for (e, &s) in c.table().iter().enumerate() {
            let e = e as u32;
            let bytes = match self.home[e as usize] {
                _ if s != NO_SLOT => self.vram[s as usize],
                Some(at) => self.host[at],
                None => {
                    nowhere.push(e);
                    Some(e)
                }
            };
            assert_eq!(bytes, Some(e), "slot {s}");
        }
        let loads = self.way.iter().filter(|w| w.1.is_none()).count();
        assert_eq!(nowhere.len(), 4 + loads);
        nowhere
    }
}

#[test]
fn experts_without_a_host_copy_move_too() {
    let mut rng = Rng(7);
    // 96 experts, 40 slots, 70 host copies: 26 experts are in VRAM only, or (4 of them) in the files only
    let class_of: Vec<u8> = (0..96).map(|e| (e % 4 == 0) as u8).collect();
    let classes = [ClassCfg { slot_bytes: 10, slots: 30 }, ClassCfg { slot_bytes: 20, slots: 10 }];
    let mut c = ExpertCache::new(CacheConfig { keep: 0.9, bonus: 0.5 }, &classes, &[17, 5], &class_of);
    let mut m = Memory { vram: vec![None; 40], host: Vec::new(), home: vec![None; 96], way: Vec::new() };
    for k in c.plan(usize::MAX) {
        m.vram[k.slot as usize] = Some(k.expert);
        c.copy_done(k.expert);
    }
    // the last slots of both classes lie together
    assert!((0..40).all(|s| class_of[m.vram[s].unwrap() as usize] == [0, 1, 0, 1][[17, 22, 35, 40].iter().position(|&end| s < end).unwrap()]));
    let nowhere = [1, 2, 3, 4].map(|k| (0..96).filter(|&e| c.table()[e as usize] == NO_SLOT).nth(k * 7).unwrap());
    let alone: Vec<u32> = m.vram[..22].iter().map(|e| e.unwrap()).chain(nowhere).collect();
    for e in 0..96 {
        if alone.contains(&e) {
            c.not_in_host(e);
        } else {
            m.home[e as usize] = Some(m.host.len());
            m.host.push(Some(e));
        }
    }
    assert_eq!(m.host.len(), 70);
    let (mut copies, mut saves, mut loads, mut loans) = (0, 0, 0, 0);
    let (mut seen, mut without) = (vec![false; 40], vec![false; 96]);
    for step in 0..200_000u64 {
        match rng.below(8) {
            0..=2 => {
                let shift = (step / 1_000) * 13;
                let picks: Vec<u32> = (0..6).map(|_| ((rng.below(96) * rng.below(96) / 96 + shift) % 96) as u32).collect();
                c.count(&picks, 1);
                let (up, back) = (c.plan(rng.below(4) as usize), c.plan_saves(rng.below(4) as usize));
                copies += up.len();
                loads += back.iter().filter(|s| s.slot.is_none()).count();
                saves += back.iter().filter(|s| s.slot.is_some()).count();
                up.iter().for_each(|k| seen[k.slot as usize] = true);
                m.start(up, back);
            }
            3..=6 => {
                if !m.way.is_empty() {
                    m.arrive(&mut c, rng.below(m.way.len() as u64) as usize);
                }
            }
            _ => {
                if rng.below(50) == 0 {
                    // a read borrows the place at the end
                    m.settle(&mut c);
                    let back = c.plan_loan();
                    m.start(Vec::new(), back);
                    m.settle(&mut c);
                    let r = c.lend(|a, b| b - a >= 18).unwrap();
                    assert_eq!(r, 22..40);
                    r.for_each(|s| m.vram[s as usize] = None);
                    m.check(&c);
                    c.take_back();
                    let up = c.plan(usize::MAX);
                    assert_eq!(up.len(), 18);
                    m.start(up, Vec::new());
                    loans += 1;
                }
            }
        }
        m.check(&c).iter().for_each(|&e| without[e as usize] = true);
    }
    println!("{copies} copies, {saves} saves, {loads} from the files, {loans} loans");
    assert!(copies > 10_000 && saves > 5_000 && loads > 1_000 && loans > 100);
    assert!(seen.iter().chain(&without).all(|&s| s)); // no slot is stuck with its first expert, and no expert in the files
}

#[test]
fn a_budget_below_one_window_is_refused() {
    // 8 experts of 10 bytes and 2 of 20; a window picks up to 4 and 6 (only 2 exist) of them
    let split = |budget| ExpertCache::split_budget(budget, &[10, 20], &[8, 2], &[4, 6]);
    let c = split(120).unwrap();
    assert_eq!((c[0].slots, c[1].slots, c[0].slot_bytes, c[1].slot_bytes), (8, 2, 10, 20));
    assert_eq!(split(0).unwrap_err().to_string(), "expert budget of 0 bytes gives class 0 0 slots, one window needs 4");
    assert!(split(119).is_err()); // class 1 gets one slot of the two it needs
    assert!(ExpertCache::split_budget(120, &[10, 20], &[8, 2], &[4]).is_err());
}

#[test]
fn uses_fade_with_the_tokens() {
    let cfg = CacheConfig { keep: 0.5, bonus: 0.0 };
    let mut c = ExpertCache::new(cfg, &[ClassCfg { slot_bytes: 1, slots: 1 }], &[0], &[0; 2]);
    c.seed(&[64.0, 0.0]);
    let mut after = |tokens| {
        c.count(&[1], tokens);
        (c.heat(0), c.heat(1))
    };
    assert_eq!(after(3), (8.0, 1.0));
    assert_eq!(after(1), (4.0, 1.5));
    assert_eq!(after(102), (4.0 * 0.5f32.powi(102), 1.0 + 1.5 * 0.5f32.powi(102))); // the unit starts anew
    assert_eq!(after(u32::MAX), (0.0, 1.0));
    assert_eq!(after(1), (0.0, 1.5));
}

#[test]
fn a_use_can_weigh_less() {
    let mut c = ExpertCache::new(CacheConfig { keep: 0.5, bonus: 0.0 }, &[ClassCfg { slot_bytes: 1, slots: 1 }], &[0], &[0; 3]);
    c.count_weighed([(0, 0.25), (1, 1.0), (0, 0.5), (2, 0.0)].into_iter(), 1);
    assert_eq!([c.heat(0), c.heat(1), c.heat(2)], [0.75, 1.0, 0.0]);
    c.count(&[2], 1);
    assert_eq!([c.heat(0), c.heat(1), c.heat(2)], [0.375, 0.5, 1.0]);
}

#[test]
fn a_read_counts_like_the_same_tokens_in_windows() {
    let new = || {
        let mut c = ExpertCache::new(CacheConfig { keep: 0.998, bonus: 0.0 }, &[ClassCfg { slot_bytes: 1, slots: 1 }], &[0], &[0; 3]);
        c.seed(&[100.0, 0.0, 0.0]);
        c
    };
    // expert 1 is used by every token, expert 2 by the first half
    let mut a = new();
    for t in 0..1000 {
        a.count(if t < 500 { &[1, 2] } else { &[1] }, 1);
    }
    let mut b = new();
    b.begin_read(1000);
    b.count_read([(1, 500), (2, 500)].into_iter(), 1000, 500);
    b.count_read([(1, 500)].into_iter(), 500, 0);
    for e in 0..3 {
        assert!((a.heat(e) / b.heat(e) - 1.0).abs() < 0.002, "expert {e}: {} in windows, {} read", a.heat(e), b.heat(e));
    }
}

#[test]
fn lent_slots_follow_each_other() {
    let mut c = ExpertCache::new(CacheConfig::default(), &[ClassCfg { slot_bytes: 1, slots: 4 }], &[0], &[0; 4]);
    for k in c.plan(usize::MAX) {
        c.copy_done(k.expert);
    }
    let in_slot_1 = c.table().iter().position(|&s| s == 1).unwrap() as u32;
    c.not_in_host(in_slot_1);
    assert_eq!(c.lendable(), [0..1, 2..4]);
    assert_eq!(c.lend(|a, b| b - a >= 3), None); // slot 0 is free to move as well, but slot 1 is not
    assert_eq!(c.lend(|a, b| b - a >= 2), Some(2..4));
    assert_eq!(c.lend(|a, b| b - a >= 1), Some(0..1));
    assert_eq!((c.lendable(), c.lend(|a, b| b - a >= 1)), (vec![], None));
    c.take_back();
    assert_eq!(c.lendable(), [0..1, 2..4]);
}

#[test]
fn a_place_may_lie_in_two_classes() {
    let classes = [ClassCfg { slot_bytes: 10, slots: 3 }, ClassCfg { slot_bytes: 30, slots: 2 }];
    let mut c = ExpertCache::new(CacheConfig::default(), &classes, &[0, 0], &[0, 0, 0, 1, 1]);
    c.seed(&[9.0, 5.0, 1.0, 2.0, 7.0]);
    for k in c.plan(usize::MAX) {
        c.copy_done(k.expert);
    }
    // slots: experts 0, 1, 2 (10 bytes each) and 4, 3 (30 bytes each)
    assert_eq!(c.table(), [0, 1, 2, 4, 3]);
    let at = |s: u32| if s < 3 { s * 10 } else { 30 + (s - 3) * 30 };
    let place = |bytes: u32| move |a: u32, b: u32| at(b) - at(a) >= bytes;
    assert_eq!(c.lend(place(40)), Some(2..4)); // heat 1 + 7; slots 3 and 4 have 9, 1 .. 3 have 13
    c.take_back();
    assert_eq!(c.lend(place(30)), Some(2..4)); // their slots are empty now
}

#[test]
fn the_most_used_ones_move_in() {
    let mut c = ExpertCache::new(CacheConfig { keep: 1.0, bonus: 0.5 }, &[ClassCfg { slot_bytes: 10, slots: 2 }], &[0], &[0; 5]);
    c.seed(&[5.0, 4.0, 3.0, 0.0, 0.0]);
    let mut first: Vec<u32> = c.plan(usize::MAX).iter().map(|k| k.expert).collect();
    first.sort();
    assert_eq!(first, [0, 1]);
    assert_eq!(c.table(), [NO_SLOT; 5]);
    c.copy_done(0);
    c.copy_done(1);
    c.count(&[3, 3, 3, 3], 1);
    assert!(c.plan(8).is_empty()); // as often as expert 1, which stays
    c.count(&[3, 2, 2, 2, 2], 1);
    // two uses more than expert 0 and one more than expert 1: the first of the two goes to the slot that loses least
    assert_eq!(c.plan(1), [Copy { expert: 2, slot: 1, evicted: Some(1) }]);
    assert!(c.plan(8).is_empty()); // expert 3 has as many uses as expert 0
}

/// Slots kept free: experts that a window sends for go there, and between windows the least used ones make room again.
#[test]
fn free_slots_for_what_a_window_needs() {
    let class_of: Vec<u8> = (0..300).map(|e| (e % 3 == 0) as u8).collect();
    let classes = [ClassCfg { slot_bytes: 100, slots: 60 }, ClassCfg { slot_bytes: 200, slots: 30 }];
    let mut c = ExpertCache::new(CacheConfig::default(), &classes, &[20, 0], &class_of);
    c.keep_free(&[8, 50]); // a class gives away no more than a quarter: 7 of 30
    c.seed(&(0..300).map(|e| (300 - e) as f32 * 0.1).collect::<Vec<_>>());
    let all = c.plan(usize::MAX);
    assert_eq!(all.len(), 60 - 8 + 30 - 7);
    all.iter().for_each(|k| c.copy_done(k.expert));
    assert!(c.plan(usize::MAX).is_empty(), "the free slots stay free");
    assert!(c.make_room().is_empty());
    let mut rng = Rng(9);
    let (mut taken, mut full, mut dropped) = (0, 0, 0);
    for round in 0..2000 {
        // experts that are on their way or in VRAM are not sent for again, and no slot is used twice
        let mut on_way: Vec<Copy> = Vec::new();
        let picks: Vec<u32> = (0..rng.below(40)).map(|_| rng.below(300) as u32).collect();
        for &e in &picks {
            let lacks = c.lacks(e);
            assert_eq!(lacks, c.table()[e as usize] == NO_SLOT && on_way.iter().all(|k| k.expert != e), "round {round}");
            match c.take(e) {
                Some(k) => {
                    assert!(lacks && k.expert == e && k.evicted.is_none() && (k.slot >= 60) == (c.class_of(e) == 1), "round {round}: {k:?}");
                    assert!(!c.table().contains(&(k.slot as i32)) && on_way.iter().all(|o| o.slot != k.slot), "round {round}: a slot in use");
                    on_way.push(k);
                    taken += 1;
                }
                None => full += lacks as usize,
            }
        }
        let of = |on_way: &[Copy], class: usize| on_way.iter().filter(|k| c.class_of(k.expert) == class).count();
        assert!(of(&on_way, 0) <= 8 && of(&on_way, 1) <= 7, "round {round}");
        on_way.iter().for_each(|k| c.copy_done(k.expert));
        c.count(&picks, 1);
        let before = c.table().to_vec();
        let gone = c.make_room();
        dropped += gone.len();
        assert_eq!(gone.len(), on_way.len(), "round {round}: as many as came");
        for &e in &gone {
            assert!(before[e as usize] != NO_SLOT && c.table()[e as usize] == NO_SLOT);
            let least = (0..300u32).filter(|&o| c.class_of(o) == c.class_of(e) && c.table()[o as usize] != NO_SLOT).map(|o| c.heat(o)).fold(f32::MAX, f32::min);
            assert!(c.heat(e) <= least, "round {round}: expert {e} was used more than one that stayed");
        }
    }
    assert!(taken > 1000 && full > 1000 && dropped > 1000, "{taken} {full} {dropped}");
}

/// Windows without a pause between them: what the cache has to do after one is done while the next one runs. At any time that one must find every expert where its table
/// says, and the bytes of the others in host memory, unless they are in the files only.
#[test]
fn a_running_window_keeps_its_experts() {
    let mut rng = Rng(11);
    // 96 experts, 40 slots of which 9 stay free, 62 host copies: 30 experts are in VRAM only, 4 in the files only
    let class_of: Vec<u8> = (0..96).map(|e| (e % 4 == 0) as u8).collect();
    let classes = [ClassCfg { slot_bytes: 10, slots: 30 }, ClassCfg { slot_bytes: 20, slots: 10 }];
    let mut c = ExpertCache::new(CacheConfig { keep: 0.9, bonus: 0.5 }, &classes, &[17, 5], &class_of);
    c.keep_free(&[7, 9]); // the second class gives a quarter
    let mut m = Memory { vram: vec![None; 40], host: Vec::new(), home: vec![None; 96], way: Vec::new() };
    let first = c.plan(usize::MAX);
    assert_eq!(first.len(), 40 - 9);
    for k in first {
        m.vram[k.slot as usize] = Some(k.expert);
        c.copy_done(k.expert);
    }
    let (inside, outside): (Vec<u32>, Vec<u32>) = (0..96).partition(|&e| c.table()[e as usize] != NO_SLOT);
    let alone: Vec<u32> = inside[..22].iter().chain(&outside[..4]).copied().collect();
    for e in 0..96 {
        if alone.contains(&e) {
            c.not_in_host(e);
        } else {
            m.home[e as usize] = Some(m.host.len());
            m.host.push(Some(e));
        }
    }
    c.make_room();
    // copies whose bytes are there; the cache hears of them when no window runs
    let mut came: Vec<(u32, bool)> = Vec::new();
    let mut last: Option<Vec<u32>> = None;
    let (mut beside, mut between, mut left, mut kept, mut ahead) = (0, 0, 0, 0, 0);
    for step in 0..60_000u64 {
        for (e, back) in came.drain(..) {
            if back { c.saved(e) } else { c.copy_done(e) }
        }
        let before = c.table().to_vec();
        if rng.below(4) == 0 {
            // a pause: all of it is done before the next window
            if let Some(picks) = last.take() {
                c.count(&picks, 1);
                let (up, _, back) = (c.plan(3), c.make_room(), c.plan_saves(2));
                between += up.len();
                m.start(up, back);
            }
        }
        let used = last.clone().unwrap_or_default();
        let gone = c.leave(|e| used.contains(&e));
        kept += used.iter().filter(|&&e| before[e as usize] != NO_SLOT && c.table()[e as usize] != NO_SLOT).count();
        assert!(gone.iter().all(|e| !used.contains(e) && before[*e as usize] != NO_SLOT && c.table()[*e as usize] == NO_SLOT), "step {step}");
        left += gone.len();
        m.check(&c);
        // a window begins with this table
        let table = c.table().to_vec();
        let shift = (step / 1_000) * 13;
        let picks: Vec<u32> = (0..6).map(|_| ((rng.below(96) * rng.below(96) / 96 + shift) % 96) as u32).collect();
        let look = |m: &Memory, c: &ExpertCache| {
            assert_eq!(c.table(), table, "step {step}: nothing comes or goes for the cache while a window runs");
            for (e, &s) in table.iter().enumerate() {
                match m.home[e] {
                    _ if s != NO_SLOT => assert_eq!(m.vram[s as usize], Some(e as u32), "step {step}: slot {s} of the running window"),
                    Some(at) => assert_eq!(m.host[at], Some(e as u32), "step {step}: the host copy of expert {e}"),
                    None => {}
                }
            }
        };
        let mut due = last.take();
        for i in 0..6 {
            match rng.below(4) {
                0 => {
                    if let Some(picks) = due.take() {
                        c.count(&picks, 1);
                        let (up, back) = (c.plan_beside(3), c.plan_saves(2));
                        assert!(up.iter().all(|k| k.evicted.is_none() && !table.contains(&(k.slot as i32))), "step {step}: {up:?}");
                        beside += up.len();
                        m.start(up, back);
                    }
                }
                1 => {
                    if let Some(k) = c.take(picks[i]) {
                        ahead += 1;
                        m.start(vec![k], Vec::new());
                    }
                }
                _ if !m.way.is_empty() => {
                    let at = rng.below(m.way.len() as u64) as usize;
                    came.push(m.land(at));
                }
                _ => {}
            }
            look(&m, &c);
        }
        if let Some(earlier) = due {
            c.count(&earlier, 1); // the window had no time for it
        }
        last = Some(picks);
    }
    println!("{beside} copies beside windows, {between} between them, {ahead} for the window itself; {left} experts left");
    assert!(beside > 5_000 && between > 1_000 && ahead > 10_000 && left > 10_000 && kept > 10_000, "{beside} {between} {ahead} {left} {kept}");
}

/// What the planning after a window costs with the sizes of a real stage. Run with -- --ignored --nocapture
#[test]
#[ignore = "a timing"]
fn time_of_a_plan() {
    let n = 7680u32;
    for host in [n, 5129] {
        let class_of: Vec<u8> = (0..n).map(|e| (e % 20 / 7) as u8).collect();
        let count = |k: u8| class_of.iter().filter(|&&c| c == k).count() as u32;
        let classes = [0, 1, 2].map(|k| ClassCfg { slot_bytes: 100, slots: count(k) * 2782 / n });
        let mut c = ExpertCache::new(CacheConfig::default(), &classes, &[0; 3], &class_of);
        c.keep_free(&[8; 3]);
        let mut rng = Rng(3);
        // a few experts are used often, most of them hardly ever
        let mut pick = move || {
            let r = rng.below(1 << 20) as f64 / (1 << 20) as f64;
            ((r * r * r * n as f64) as u32 * 2657) % n
        };
        (0..3000).for_each(|_| c.count(&(0..120).map(|_| pick()).collect::<Vec<_>>(), 1));
        c.plan(usize::MAX).iter().for_each(|k| c.copy_done(k.expert));
        let mut out: Vec<u32> = (0..n).filter(|&e| c.table()[e as usize] != NO_SLOT).collect();
        out.sort_by(|a, b| c.heat(*b).total_cmp(&c.heat(*a)));
        out.iter().take((n - host) as usize).for_each(|&e| c.not_in_host(e));
        let mut t = [0f64; 4];
        let mut moved = [0usize; 3];
        const ROUNDS: usize = 2000;
        for _ in 0..ROUNDS {
            let picks: Vec<u32> = (0..120).map(|_| pick()).collect();
            for &e in picks.iter().filter(|&&e| e % 4 == 0) {
                if let Some(k) = c.take(e) {
                    c.copy_done(k.expert);
                }
            }
            let mut last = std::time::Instant::now();
            let mut lap = |i: usize| {
                let now = std::time::Instant::now();
                t[i] += (now - last).as_secs_f64();
                last = now;
            };
            c.count(&picks, 1);
            lap(0);
            let copies = c.plan(16);
            lap(1);
            let gone = c.make_room();
            lap(2);
            let saves = c.plan_saves(8);
            lap(3);
            moved = [moved[0] + copies.len(), moved[1] + gone.len(), moved[2] + saves.len()];
            copies.iter().for_each(|k| c.copy_done(k.expert));
            saves.iter().for_each(|k| c.saved(k.expert));
        }
        println!("{host} of {n} in host memory: count {:.1} us, plan {:.1} ({:.1} copies), make_room {:.1} ({:.1}), saves {:.1} ({:.1})", t[0] * 1e6 / ROUNDS as f64, t[1] * 1e6 / ROUNDS as f64, moved[0] as f64 / ROUNDS as f64, t[2] * 1e6 / ROUNDS as f64, moved[1] as f64 / ROUNDS as f64, t[3] * 1e6 / ROUNDS as f64, moved[2] as f64 / ROUNDS as f64);
    }
}
