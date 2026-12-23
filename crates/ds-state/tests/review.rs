//! Skeptic's tests (review): wrong-hit hunting, concurrency, costs.
mod common;
use common::*;
use ds_state::page::fake::*;
use ds_state::replay::*;
use ds_state::*;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

static GLOBAL: Mutex<()> = Mutex::new(());

struct Guard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
fn guard(mask: u64) -> Guard {
    let g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    BLOCK_KEY_MASK.store(mask, Ordering::SeqCst);
    Guard(g)
}
impl Drop for Guard {
    fn drop(&mut self) {
        BLOCK_KEY_MASK.store(u64::MAX, Ordering::SeqCst);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// the restore blob must be the one taken at exactly `plan.restore.pos`, of the right kind
fn check_blob(plan: &Resume) {
    match (&plan.restore.kind, &plan.restore.page) {
        (RestoreKind::Root, None) => assert_eq!(plan.restore.pos, 0),
        (k, Some(p)) => {
            let mut v = Vec::new();
            p.encode(&mut v);
            let mut x = [0u8; 8];
            x.copy_from_slice(&v[..8]);
            assert_eq!(u64::from_le_bytes(x) as usize, plan.restore.pos, "restore blob belongs to another position");
            assert_eq!(v[8], if *k == RestoreKind::F { 1 } else { 0 });
        }
        _ => panic!("kind/page mismatch"),
    }
    assert!(plan.restore.pos <= plan.match_len);
    assert!(plan.restore.pos < plan.n);
}

fn run_check(s: &mut Store, prompt: &[Unit], reply: &[Unit], now: f64, sb: usize) -> Outcome {
    let plan = s.plan(prompt);
    check_blob(&plan);
    run_request(s, prompt, reply, now, &opts(sb)).unwrap()
}

fn random_seq(r: &mut Rng, stored: &[Vec<Unit>]) -> Vec<Unit> {
    let len = 20 + r.below(200);
    if stored.is_empty() || r.below(5) == 0 {
        return (0..len).map(|_| Unit::Tok(r.below(5) as u32)).collect();
    }
    let base = &stored[r.below(stored.len())];
    let cut = r.below(base.len() + 1);
    let mut v = base[..cut].to_vec();
    if r.below(4) == 0 {
        // a picture
        v.extend(pic(r.below(3) as u64, 1 + r.below(12) as u32));
    }
    for _ in 0..1 + r.below(60) {
        v.push(Unit::Tok(r.below(5) as u32));
    }
    v
}

fn brute_lcp(stored: &[Vec<Unit>], p: &[Unit]) -> usize {
    stored.iter().map(|s| lcp(s, p)).max().unwrap_or(0)
}

fn collision_run(mask: u64, seed: u64, persist: bool) {
    let _g = guard(mask);
    let mut r = Rng(seed);
    let mut c = cfg(8, 8, 16);
    if persist {
        c.dir = Some(tmpdir(&format!("coll{}-{}", mask, seed)));
        c.identity.settings = Key128(seed, 1);
    }
    let codec: Arc<dyn PageCodec> = Arc::new(FakeCodec);
    let mut s = if persist { Store::open(c.clone(), codec.clone(), 0.0).unwrap().0 } else { Store::new(c.clone()) };
    let mut stored: Vec<Vec<Unit>> = Vec::new();
    for round in 0..3 {
        for k in 0..25 {
            let p = random_seq(&mut r, &stored);
            // the match must never be longer than the brute-force longest common prefix of what was stored
            let plan = s.plan(&p);
            assert!(plan.match_len <= brute_lcp(&stored, &p), "seed {} round {} k {}: match {} > lcp {}", seed, round, k, plan.match_len, brute_lcp(&stored, &p));
            let reply: Vec<Unit> = (0..r.below(20)).map(|_| Unit::Tok(r.below(5) as u32)).collect();
            // opts verify=true: every stored row handed back is checked against the prefix
            let out = run_check(&mut s, &p, &reply, (round * 100 + k) as f64, 1 + r.below(40));
            assert!(out.committed >= p.len().min(out.committed));
            let mut full = p.clone();
            full.extend(reply);
            stored.push(full);
        }
        if persist {
            s.sync();
            drop(s);
            let (s2, _rep) = Store::open(c.clone(), codec.clone(), 1000.0).unwrap();
            s = s2;
        }
    }
}

#[test]
fn forced_hash_collisions_in_memory_never_give_a_wrong_hit() {
    for mask in [0u64, 0x3, 0xff] {
        for seed in 1..=30u64 {
            collision_run(mask, seed * 7919 + mask, false);
        }
    }
}

#[test]
fn forced_hash_collisions_across_restart_never_give_a_wrong_hit() {
    for mask in [0u64, 0x3, 0xff] {
        for seed in 1..=15u64 {
            collision_run(mask, seed * 104729 + mask, true);
        }
    }
}

#[test]
fn identical_up_to_a_picture_then_different_picture_or_same() {
    let _g = guard(u64::MAX);
    let mut s = Store::new(cfg(16, 16, 32));
    let pre = toks(0..100);
    let a = cat(&[&pre, &pic(1, 40), &toks(500..560)]);
    let b = cat(&[&pre, &pic(2, 40), &toks(500..560)]);
    run_check(&mut s, &a, &toks(900..910), 0.0, 20);
    let pb = s.plan(&b);
    assert_eq!(pb.match_len, 100, "different picture must not match");
    assert!(pb.restore.pos <= 100);
    run_check(&mut s, &b, &toks(901..911), 1.0, 20);
    // the same picture again, text after it edited: keeps the picture's rows
    let c = cat(&[&pre, &pic(1, 40), &toks(600..630)]);
    let pc = s.plan(&c);
    assert_eq!(pc.match_len, 140);
    check_blob(&pc);
    run_check(&mut s, &c, &[], 2.0, 20);
    // same picture key but cut short (span 10 instead of 40) then a token: back to span start
    let d = cat(&[&pre, &pic(1, 10), &toks(7..20)]);
    let pd = s.plan(&d);
    assert_eq!(pd.match_len, 100);
    check_blob(&pd);
    run_check(&mut s, &d, &[], 3.0, 20);
    // and now the original again must still be intact
    let pa = s.plan(&cat(&[&a, &toks(900..910), &toks(1..5)]));
    assert_eq!(pa.match_len, a.len() + 10);
}

#[test]
fn a_b_a_edit_restores_old_text() {
    let _g = guard(u64::MAX);
    let mut s = Store::new(cfg(16, 16, 32));
    let a = toks(0..300);
    run_check(&mut s, &a, &toks(1000..1010), 0.0, 64);
    let mut b = a.clone();
    b[150] = Unit::Tok(7777);
    run_check(&mut s, &b, &toks(2000..2010), 1.0, 64);
    // A again (plus a new turn): must resume from A's own state, not B's
    let a2 = cat(&[&a, &toks(1000..1010), &toks(50..60)]);
    let p = s.plan(&a2);
    assert_eq!(p.match_len, 310);
    assert_eq!(p.restore.pos, 310);
    check_blob(&p);
    run_check(&mut s, &a2, &[], 2.0, 64);
    // B again
    let b2 = cat(&[&b, &toks(2000..2010), &toks(50..60)]);
    let p = s.plan(&b2);
    assert_eq!(p.match_len, 310);
    check_blob(&p);
    run_check(&mut s, &b2, &[], 3.0, 64);
    // a third text that agrees with A up to 150 and with B afterwards is not a match of either beyond 150
    let mut c = a.clone();
    c[150] = Unit::Tok(7777);
    c[151] = Unit::Tok(8888);
    let p = s.plan(&c);
    assert_eq!(p.match_len, 151);
}

#[test]
fn restore_point_exactly_at_the_edit_position() {
    let _g = guard(u64::MAX);
    for edit in [255usize, 256, 257, 1023, 1024, 1025, 2047, 2048] {
        let mut s = Store::new(cfg(256, 256, 64));
        let a = toks(0..3000);
        run_check(&mut s, &a, &toks(5000..5100), 0.0, 700);
        let mut b = a.clone();
        b[edit] = Unit::Tok(424242);
        let p = s.plan(&b);
        assert_eq!(p.match_len, edit);
        check_blob(&p);
        // the best point is at most `edit`; with stride 256 it is edit rounded down
        assert_eq!(p.restore.pos, edit / 256 * 256, "edit {}", edit);
        run_check(&mut s, &b, &toks(6000..6010), 1.0, 700);
    }
}

#[test]
fn stale_plan_after_other_request_evicts_nodes() {
    // plan() is read-only; between plan() and open_seat() another request may evict the planned nodes
    // (their ids are recycled). The engine must not be able to bind KV that is not the prefix's.
    let _g = guard(u64::MAX);
    let mut c = cfg(16, 16, 32);
    c.max_bytes = 20_000;
    let mut s = Store::new(c);
    let a = toks(0..400);
    run_request(&mut s, &a, &toks(900..905), 0.0, &opts(64)).unwrap();
    let a2 = cat(&[&a, &toks(900..905), &toks(1..9)]);
    let stale = s.plan(&a2);
    assert!(stale.match_len > 300);
    // a different conversation fills the store and pushes A out
    let b = toks(10_000..10_600);
    run_request(&mut s, &b, &toks(11_000..11_005), 1.0, &opts(64)).unwrap();
    // now the stale plan is used
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let open = match s.open_seat(&stale, 2.0) {
            Err(StateError::StalePlan) => return, // refused: correct
            other => other.expect("seat"),
        };
        let full = cat(&[&a, &toks(900..905), &toks(1..9)]);
        let ph = prefix_hashes(&full);
        for run in s.kv_for(&stale, stale.restore.pos) {
            let hs = row_hashes(run.page.as_ref());
            for (k, h) in hs.iter().enumerate() {
                assert_eq!(*h, ph[run.from + k], "WRONG HIT: row {} of a stale plan belongs to another prefix", run.from + k);
            }
        }
        let _ = open;
    }));
    assert!(r.is_ok(), "stale plan: panic or wrong rows (see message above)");
}

#[test]
fn stale_side_id_after_seat_reuse() {
    let _g = guard(u64::MAX);
    let mut s = Store::new(cfg(16, 16, 32));
    let a = toks(0..100);
    let pa = s.plan(&a);
    let oa = s.open_seat(&pa, 0.0).unwrap();
    let ida = s.side_begin(oa.seat, false).unwrap();
    // request A ends with the window still pending; the seat is then taken by request B
    s.end_request(oa.seat, 1.0).unwrap();
    s.release_seat(oa.seat).unwrap();
    let b = toks(5000..5100);
    let pb = s.plan(&b);
    let ob = s.open_seat(&pb, 2.0).unwrap();
    assert_eq!(ob.seat, oa.seat);
    let idb = s.side_begin(ob.seat, false).unwrap();
    // B has opened its window but not yet staged it
    // A's late message for ITS window must be refused (it belongs to a request that is gone)
    let pha = prefix_hashes(&a);
    let r = s.side_stage(ida, &toks(0..4), make_page(&pha, 0, 4, 8), vec![]);
    assert!(r.is_err(), "WRONG: a stale side id from a finished request addressed the new request's window (ids collide: {:?} vs {:?})", ida, idb);
}

#[test]
fn identity_stride_and_block_changes_across_restart() {
    let _g = guard(u64::MAX);
    let mut c = cfg(32, 32, 64);
    c.dir = Some(tmpdir("idchg"));
    let codec: Arc<dyn PageCodec> = Arc::new(FakeCodec);
    let (mut s, _) = Store::open(c.clone(), codec.clone(), 0.0).unwrap();
    let a = toks(0..1000);
    run_check(&mut s, &a, &toks(2000..2010), 0.0, 100);
    s.sync();
    drop(s);
    let full = cat(&[&a, &toks(2000..2010), &toks(1..20)]);
    // other stride: loads; points are still the right states
    let mut c2 = c.clone();
    c2.points = PointPolicy::uniform(1024);
    let (s2, rep) = Store::open(c2.clone(), codec.clone(), 1.0).unwrap();
    assert!(rep.loaded > 0);
    check_blob(&s2.plan(&full));
    drop(s2);
    // other block size: nothing wrong may come out of it
    for b in [16usize, 64, 31] {
        let mut c3 = c.clone();
        c3.block = b;
        let (mut s3, rep) = Store::open(c3, codec.clone(), 2.0).unwrap();
        let p = s3.plan(&full);
        check_blob(&p);
        eprintln!("block {} -> loaded {} corrupt {} orphans {} match {}", b, rep.loaded, rep.corrupt, rep.orphans, p.match_len);
        run_request(&mut s3, &full, &[], 3.0, &opts(100)).unwrap();
        drop(s3);
    }
    // other identity: all misses
    let mut c4 = c.clone();
    c4.identity.tensor_table = Key128(9, 9);
    let (s4, rep) = Store::open(c4, codec.clone(), 4.0).unwrap();
    assert_eq!(rep.loaded, 0);
    assert_eq!(s4.plan(&full).match_len, 0);
}

fn block_files(d: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(d).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "blk")).collect();
    v.sort();
    v
}

#[test]
fn truncated_and_swapped_files() {
    let _g = guard(u64::MAX);
    let codec: Arc<dyn PageCodec> = Arc::new(FakeCodec);
    for variant in 0..6 {
        let mut c = cfg(32, 32, 64);
        c.dir = Some(tmpdir(&format!("swap{}", variant)));
        let (mut s, _) = Store::open(c.clone(), codec.clone(), 0.0).unwrap();
        let a = toks(0..600);
        let b = toks(10_000..10_600);
        run_check(&mut s, &a, &toks(2000..2010), 0.0, 100);
        run_check(&mut s, &b, &toks(3000..3010), 1.0, 100);
        s.sync();
        drop(s);
        let files = block_files(c.dir.as_ref().unwrap());
        assert!(files.len() > 10);
        let (fa, fb) = (files[2].clone(), files[files.len() - 3].clone());
        match variant {
            0 => {
                // swap contents of two files (a block of A in B's name and the other way)
                let (x, y) = (std::fs::read(&fa).unwrap(), std::fs::read(&fb).unwrap());
                std::fs::write(&fa, y).unwrap();
                std::fs::write(&fb, x).unwrap();
            }
            1 => {
                let x = std::fs::read(&fa).unwrap();
                std::fs::write(&fa, &x[..x.len() - 1]).unwrap();
            }
            2 => {
                let x = std::fs::read(&fa).unwrap();
                std::fs::write(&fa, &x[..x.len() / 2]).unwrap();
            }
            3 => {
                // flip one byte inside a KV page
                let mut x = std::fs::read(&fa).unwrap();
                let i = x.len() / 2;
                x[i] ^= 0x55;
                std::fs::write(&fa, x).unwrap();
            }
            4 => {
                // a block file of conversation A placed under the name of a block of B (same depth)
                let x = std::fs::read(&files[1]).unwrap();
                std::fs::write(&fb, x).unwrap();
            }
            _ => {
                std::fs::write(&fa, b"").unwrap();
            }
        }
        let (mut s2, rep) = Store::open(c.clone(), codec.clone(), 5.0).unwrap();
        eprintln!("variant {}: {:?}", variant, rep);
        for prompt in [cat(&[&a, &toks(2000..2010), &toks(1..9)]), cat(&[&b, &toks(3000..3010), &toks(1..9)])] {
            let p = s2.plan(&prompt);
            check_blob(&p);
            // row verification inside run_request
            run_request(&mut s2, &prompt, &[], 6.0, &opts(100)).unwrap();
        }
    }
}

// ----------------------------------------------------------------------------- concurrency

/// Each store call takes the lock separately, so requests interleave at every step the real engine
/// would interleave them (plan, seat, bind, commit..., end/cancel).
fn staged_request(m: &Mutex<Store>, prompt: &[Unit], reply: &[Unit], sb: usize, cancel_after: Option<usize>, now: f64, rng: &mut Rng) -> Result<usize, StateError> {
    let (plan, open) = {
        let mut s = m.lock().unwrap();
        let plan = s.plan(prompt);
        drop(s);
        std::thread::yield_now();
        (plan, ())
    };
    let _ = open;
    let (seat, restore) = {
        let mut s = m.lock().unwrap();
        let open = match s.open_seat(&plan, now) {
            Err(StateError::StalePlan) => return Ok(0),
            o => o?,
        };
        (open.seat, plan.restore.pos)
    };
    let mut full = prompt.to_vec();
    full.extend_from_slice(reply);
    let ph = prefix_hashes(&full);
    {
        let s = m.lock().unwrap();
        for r in s.kv_for(&plan, restore) {
            for (k, h) in row_hashes(r.page.as_ref()).iter().enumerate() {
                assert_eq!(*h, ph[r.from + k], "WRONG HIT in concurrent run");
            }
        }
    }
    let n = prompt.len();
    let mut pos = restore;
    let mut blocks = 0;
    while pos < full.len() {
        let end = (pos + sb).min(full.len());
        if let Some(c) = cancel_after {
            if blocks >= c {
                break;
            }
        }
        let mut pts = vec![];
        if end == n || end == full.len() {
            pts.push(NewPoint { pos: end, kind: PointKind::F, page: make_blob(end, 1, 16) });
        }
        {
            let mut s = m.lock().unwrap();
            // a side window now and then
            if rng.below(3) == 0 && end - pos <= 16 {
                let id = s.side_begin(seat, false)?;
                s.side_stage(id, &full[pos..end], make_page(&ph, pos, end, 8), pts)?;
                if rng.below(4) == 0 {
                    s.side_discard(id)?;
                    s.commit_rows(seat, RowsCommit { units: &full[pos..end], page: make_page(&ph, pos, end, 8), points: vec![] }, now)?;
                } else {
                    s.side_commit(id, now)?;
                }
            } else {
                s.commit_rows(seat, RowsCommit { units: &full[pos..end], page: make_page(&ph, pos, end, 8), points: pts }, now)?;
            }
        }
        std::thread::yield_now();
        pos = end;
        blocks += 1;
    }
    let mut s = m.lock().unwrap();
    if cancel_after.is_some() {
        s.cancel(seat, now)
    } else {
        s.end_request(seat, now)
    }
}

fn concurrent_trial(seed: u64, tight: bool) {
    let mut c = cfg(16, 16, 32);
    if tight {
        c.max_bytes = 30_000;
    }
    c.seats = 2;
    let m = Arc::new(Mutex::new(Store::new(c)));
    let base: Vec<Unit> = toks(0..300);
    let mut handles = vec![];
    for t in 0..4u64 {
        let m = m.clone();
        let base = base.clone();
        handles.push(std::thread::spawn(move || {
            let mut r = Rng(seed * 31 + t + 1);
            let mut noseat = 0;
            for it in 0..12 {
                // same conversation from several threads, edits, forks
                let cut = if r.below(3) == 0 { base.len() } else { r.below(base.len()) };
                let mut p = base[..cut].to_vec();
                for _ in 0..r.below(40) {
                    p.push(Unit::Tok(1000 + r.below(3) as u32));
                }
                let reply: Vec<Unit> = (0..r.below(10)).map(|_| Unit::Tok(5000 + r.below(3) as u32)).collect();
                let cancel = if r.below(4) == 0 { Some(r.below(3)) } else { None };
                match staged_request(&m, &p, &reply, 1 + r.below(30), cancel, (t * 100 + it) as f64, &mut r) {
                    Ok(_) => {}
                    Err(StateError::NoSeat) => noseat += 1,
                    Err(e) => panic!("seed {} thread {}: {:?}", seed, t, e),
                }
            }
            noseat
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let s = m.lock().unwrap();
    s.check_invariants().unwrap_or_else(|e| panic!("seed {}: invariants: {}", seed, e));
    assert_eq!(s.seats_in_use(), 0, "no seat may stay busy");
}

#[test]
fn concurrent_requests_many_interleavings() {
    let _g = guard(u64::MAX);
    let iters: u64 = std::env::var("REVIEW_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let base: u64 = std::env::var("REVIEW_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for i in 0..iters {
        concurrent_trial(base * 1000 + i, false);
        concurrent_trial(base * 1000 + i, true);
    }
}

#[test]
fn cost_of_lookup_10k_blocks_1m_tokens() {
    let _g = guard(u64::MAX);
    let mut c = cfg(256, 256, 2816);
    c.points = PointPolicy::design();
    let mut s = Store::new(c);
    let n = 1_000_000u32;
    let p = toks(0..n);
    let mut o = opts(2048);
    o.row_bytes = 8;
    o.verify = false;
    run_request(&mut s, &p, &toks(n..n + 50), 0.0, &o).unwrap();
    // 10,000 blocks: add 6,100 blocks as forks of the long conversation
    for k in 0..61u32 {
        let cut = 5000 + k as usize * 15000;
        let mut q = p[..cut].to_vec();
        q.extend((0..25_000u32).map(|i| Unit::Tok(2_000_000 + k * 100_000 + i)));
        run_request(&mut s, &q, &[], 1.0, &o).unwrap();
    }
    eprintln!("blocks {}", s.node_count());
    let full = cat(&[&p, &toks(n..n + 50), &toks(1..201)]);
    let t = std::time::Instant::now();
    let reps = 20;
    let mut mm = 0;
    for _ in 0..reps {
        mm = s.plan(&full).match_len;
    }
    eprintln!("LOOKUP plan() 1M-token prompt, {} blocks: {:?} per call (match {})", s.node_count(), t.elapsed() / reps, mm);
    // an edit near the start (fails early)
    let mut e = full.clone();
    e[300] = Unit::Tok(77);
    let t = std::time::Instant::now();
    for _ in 0..reps {
        s.plan(&e);
    }
    eprintln!("LOOKUP plan() edit at 300: {:?}", t.elapsed() / reps);
    // open+kv_for+end on the 1M conversation
    let t = std::time::Instant::now();
    let pl = s.plan(&full);
    let op = s.open_seat(&pl, 2.0).unwrap();
    let runs = s.kv_for(&pl, pl.restore.pos);
    s.end_request(op.seat, 3.0).unwrap();
    eprintln!("open_seat+kv_for({} runs)+end: {:?}", runs.len(), t.elapsed());
}

#[test]
fn picture_key_is_content_addressed() {
    let a = vec![7u8; 3 * 64 * 64];
    let mut b = a.clone();
    b[1000] ^= 1;
    assert_eq!(picture_key(&a, 64, 64, 1), picture_key(&a, 64, 64, 1));
    assert_ne!(picture_key(&a, 64, 64, 1), picture_key(&b, 64, 64, 1));
    assert_ne!(picture_key(&a, 64, 64, 1), picture_key(&a, 64, 64, 2));
    assert_ne!(picture_key(&a, 64, 64, 1), picture_key(&a, 32, 128, 1));
    // the folded-multiply mixer used to collapse its state on w == a; two images that differ in an early word
    // must not be able to collide by construction any more (SHA-256): sanity only
    let mut keys = std::collections::HashSet::new();
    for i in 0..2000u32 {
        let mut x = a.clone();
        x[..4].copy_from_slice(&i.to_le_bytes());
        assert!(keys.insert(picture_key(&x, 64, 64, 1)));
    }
}

#[test]
fn disk_written_per_turn_at_real_sizes_and_cap_holds() {
    let _g = guard(u64::MAX);
    let mut c = StoreConfig::default();
    c.points = PointPolicy::design();
    c.dir = Some(tmpdir("amp"));
    c.max_bytes = 600 << 20;
    c.disk_max_bytes = 600 << 20;
    let codec: Arc<dyn PageCodec> = Arc::new(FakeCodec);
    let (mut s, _) = Store::open(c.clone(), codec, 0.0).unwrap();
    let mut o = opts(2048);
    o.row_bytes = 920; // 552 + 368 B per token
    o.point_bytes = 1_450_000; // M point (1.42 MB + partials); an F point is really ~3 MB, here also 1.45 MB
    o.verify = false;
    let mut conv = toks(0..30_000);
    let r1 = toks(100_000..100_100);
    let t = std::time::Instant::now();
    run_request(&mut s, &conv, &r1, 0.0, &o).unwrap();
    s.sync();
    eprintln!("first read of 30K tokens: wrote {:.1} MB in {} files, {:?}, live disk {:.1} MB", s.stats.disk_written as f64 / 1e6, s.stats.files_written, t.elapsed(), s.disk_bytes() as f64 / 1e6);
    assert!(s.disk_bytes() <= c.disk_max_bytes);
    let mut total_turn = 0u64;
    for turn in 0..5u32 {
        conv.extend_from_slice(&r1);
        conv.extend(toks(200_000 + turn * 1000..200_000 + turn * 1000 + 300));
        let before = s.stats.disk_written;
        let t = std::time::Instant::now();
        run_request(&mut s, &conv, &toks(300_000 + turn * 100..300_000 + turn * 100 + 100), 1.0 + turn as f64, &o).unwrap();
        s.sync();
        let w = s.stats.disk_written - before;
        total_turn += w;
        eprintln!("turn {}: +300 prompt +100 reply: wrote {:.2} MB, {:?}", turn, w as f64 / 1e6, t.elapsed());
        conv.extend(toks(300_000 + turn * 100..300_000 + turn * 100 + 100));
        assert!(s.disk_bytes() <= c.disk_max_bytes);
        assert!(dir_bytes(c.dir.as_ref().unwrap()) <= c.disk_max_bytes, "files on disk exceed the cap");
    }
    eprintln!("average per 400-row turn: {:.2} MB", total_turn as f64 / 5.0 / 1e6);
    assert_eq!(s.write_errors(), 0);
}
