mod common;
use common::*;
use ds_state::page::fake::FakeCodec;
use ds_state::replay::*;
use ds_state::*;
use std::sync::Arc;

fn open(c: &StoreConfig, now: f64) -> (Store, LoadReport) {
    Store::open(c.clone(), Arc::new(FakeCodec), now).unwrap()
}

fn pcfg(name: &str) -> StoreConfig {
    let mut c = cfg(256, 256, 64);
    c.dir = Some(tmpdir(name));
    c
}

fn files(c: &StoreConfig, ext: &str) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(c.dir.as_ref().unwrap()).unwrap().flatten().map(|e| e.path()).filter(|p| p.to_string_lossy().ends_with(ext)).collect();
    v.sort();
    v
}

fn fill(s: &mut Store) -> (Vec<Unit>, Vec<Unit>) {
    let a = toks(0..3000);
    let ra = toks(5000..5100);
    run_request(s, &a, &ra, 0.0, &opts(1024)).unwrap();
    let b = cat(&[&a[..1000], &toks(9000..9600)]);
    run_request(s, &b, &toks(9700..9710), 1.0, &opts(1024)).unwrap();
    (cat(&[&a, &ra]), cat(&[&b, &toks(9700..9710)]))
}

#[test]
fn reload_after_restart_gives_the_same_plans() {
    let c = pcfg("reload");
    let (mut s, rep) = open(&c, 0.0);
    assert_eq!(rep.loaded, 0);
    let (fa, fb) = fill(&mut s);
    s.sync();
    assert_eq!(s.write_errors(), 0);
    let (na, nb) = (cat(&[&fa, &toks(1..30)]), cat(&[&fb, &toks(1..30)]));
    let (pa, pb) = (s.plan(&na), s.plan(&nb));
    let nodes = s.node_count();
    let disk = s.disk_bytes();
    drop(s);

    let (mut s2, rep) = open(&c, 10.0);
    assert_eq!(rep.loaded as usize, nodes);
    assert_eq!(rep.corrupt + rep.identity_mismatch + rep.orphans + rep.tmp_removed, 0);
    assert_eq!(s2.node_count(), nodes);
    assert_eq!(s2.disk_bytes(), disk);
    for (n, p) in [(&na, &pa), (&nb, &pb)] {
        let q = s2.plan(n);
        assert_eq!((q.match_len, q.restore.kind, q.restore.pos, q.reread), (p.match_len, p.restore.kind, p.restore.pos, p.reread));
    }
    // the reloaded KV rows are the right rows (verify=true checks every row against the prefix)
    run_request(&mut s2, &na, &[], 11.0, &opts(1024)).unwrap();
    run_request(&mut s2, &nb, &[], 12.0, &opts(1024)).unwrap();
    assert_eq!(s2.plan(&cat(&[&na, &na[..0]])).match_len, na.len());
}

#[test]
fn crash_in_the_middle_of_a_write_is_detected() {
    let c = pcfg("crash");
    let (mut s, _) = open(&c, 0.0);
    let (fa, _fb) = fill(&mut s);
    s.sync();
    let total = s.node_count();
    drop(s);

    // (a) a torn file: the chain file of block 2 (units 512..768) cut in half
    let probe = {
        let (s, _) = open(&c, 1.0);
        s.node_count()
    };
    assert_eq!(probe, total);
    let blk = {
        // find the node whose start is 512 on the first conversation: the one with the largest file whose
        // content we can identify by truncating and reloading; use the third-oldest by size order instead
        let mut f = files(&c, ".blk");
        f.sort_by_key(|p| std::fs::metadata(p).unwrap().len());
        f
    };
    // truncate every file of one chain level in turn: pick the biggest file (a full block with points)
    let victim = blk.last().unwrap().clone();
    let bytes = std::fs::read(&victim).unwrap();
    std::fs::write(&victim, &bytes[..bytes.len() / 2]).unwrap();
    // (b) a leftover temp file of an interrupted write
    std::fs::write(c.dir.as_ref().unwrap().join("deadbeef.blk.tmp"), b"half a file").unwrap();

    let (mut s2, rep) = open(&c, 2.0);
    assert_eq!(rep.corrupt, 1);
    assert_eq!(rep.tmp_removed, 1);
    assert!(s2.node_count() < total);
    assert_eq!(s2.node_count() as u64, rep.loaded - rep.expired);
    // whatever is still there resumes correctly; what was lost is a miss, never a wrong hit
    let na = cat(&[&fa, &toks(1..30)]);
    let plan = s2.plan(&na);
    assert!(plan.match_len <= fa.len());
    run_request(&mut s2, &na, &[], 3.0, &opts(1024)).unwrap();
    assert!(files(&c, ".tmp").is_empty());

    // (c) a flipped byte inside a good file
    s2.sync();
    drop(s2);
    let f = files(&c, ".blk");
    let victim = f[f.len() / 2].clone();
    let mut b = std::fs::read(&victim).unwrap();
    let mid = b.len() / 2;
    b[mid] ^= 0x55;
    std::fs::write(&victim, &b).unwrap();
    let (_s3, rep3) = open(&c, 4.0);
    assert_eq!(rep3.corrupt, 1);
}

#[test]
fn orphans_of_a_lost_block_are_skipped() {
    let c = pcfg("orphan");
    let (mut s, _) = open(&c, 0.0);
    let a = toks(0..2000);
    run_request(&mut s, &a, &[], 0.0, &opts(1024)).unwrap();
    s.sync();
    let nodes = s.node_count(); // 8 blocks (7 full + partial)
    drop(s);
    // remove the file of the third block (units 512..768): find it as the one whose removal orphans 5
    let all = files(&c, ".blk");
    assert_eq!(all.len(), nodes);
    let mut hit = false;
    for f in &all {
        let keep = std::fs::read(f).unwrap();
        std::fs::remove_file(f).unwrap();
        let (s, rep) = open(&c, 1.0);
        let m = s.plan(&a).match_len;
        drop(s);
        if m == 512 {
            assert_eq!(rep.orphans, 5);
            hit = true;
        }
        // restore all files deleted by the load (orphans) and the one removed
        for g in &all {
            if !g.exists() {
                // the orphans were deleted by the load: they are rebuilt below from the run
            }
        }
        // rebuild the directory for the next try
        let _ = std::fs::remove_dir_all(c.dir.as_ref().unwrap());
        std::fs::create_dir_all(c.dir.as_ref().unwrap()).unwrap();
        let (mut s, _) = open(&c, 0.0);
        run_request(&mut s, &a, &[], 0.0, &opts(1024)).unwrap();
        s.sync();
        drop(s);
        drop(keep);
        if hit {
            break;
        }
    }
    assert!(hit, "removing block 3 must leave a match of exactly 512 rows");
}

#[test]
fn identity_mismatch_is_a_miss_never_a_wrong_hit() {
    let c = pcfg("ident");
    let (mut s, _) = open(&c, 0.0);
    let (fa, _) = fill(&mut s);
    s.sync();
    let nodes = s.node_count();
    drop(s);
    for variant in 0..3 {
        let mut c2 = c.clone();
        c2.delete_stale = false;
        match variant {
            0 => c2.identity.engine_version = "ds-rs-other".into(),
            1 => c2.identity.tensor_table = Key128(99, 99),
            _ => c2.identity.settings = Key128(5, 6),
        }
        let (s2, rep) = open(&c2, 1.0);
        eprintln!("{:?}", rep);
        assert_eq!(rep.identity_mismatch as usize, nodes);
        assert_eq!(rep.loaded, 0);
        assert_eq!(s2.node_count(), 0);
        assert_eq!(s2.plan(&fa).match_len, 0);
    }
    // the right identity still loads (the files were kept above)
    let (s3, rep3) = open(&c, 2.0);
    assert_eq!(rep3.loaded as usize, nodes);
    assert!(s3.plan(&fa).match_len > 2000);
}

#[test]
fn disk_cap_and_age_limit() {
    let mut c = pcfg("cap");
    c.disk_max_bytes = 60_000;
    let (mut s, _) = open(&c, 0.0);
    for i in 0..6u32 {
        run_request(&mut s, &toks(i * 50_000..i * 50_000 + 2500), &[], i as f64, &opts(1024)).unwrap();
    }
    s.sync();
    let on_disk = dir_bytes(c.dir.as_ref().unwrap());
    assert!(on_disk <= 60_000, "on disk {}", on_disk);
    assert_eq!(on_disk, s.disk_bytes());
    assert!(s.stats.evicted_nodes > 0);
    drop(s);
    // 7-day age limit: everything written at t < 5 expires when the store is opened 8 days later
    let c2 = StoreConfig { disk_max_bytes: 0, ..c.clone() };
    let (s2, rep) = open(&c2, 8.0 * 86400.0);
    assert!(rep.loaded > 0 && s2.node_count() == 0, "{:?}", rep);
    assert!(files(&c2, ".blk").is_empty());
}

#[test]
fn write_behind_flushes_on_commit_or_after_idle() {
    let mut c = pcfg("idle");
    c.flush_on_commit = false;
    let (mut s, _) = open(&c, 0.0);
    run_request(&mut s, &toks(0..600), &[], 0.0, &opts(512)).unwrap();
    s.idle_tick(2.0);
    s.wait_writer();
    assert!(files(&c, ".blk").is_empty(), "nothing written before the idle time");
    s.idle_tick(6.0);
    s.wait_writer();
    assert!(!files(&c, ".blk").is_empty());
}

#[test]
fn one_million_tokens_of_fake_pages_within_the_cap() {
    let n = 1_000_000u32;
    let mut c = pcfg("scale");
    c.points = PointPolicy::design();
    c.max_bytes = 150 << 20;
    c.disk_max_bytes = 150 << 20;
    let (mut s, _) = open(&c, 0.0);
    let p = toks(0..n);
    let mut o = opts(2048);
    o.row_bytes = 64;
    o.point_bytes = 4096;
    o.verify = false;
    let t = std::time::Instant::now();
    run_request(&mut s, &p, &toks(n..n + 100), 0.0, &o).unwrap();
    let took = t.elapsed();
    s.sync();
    assert_eq!(s.write_errors(), 0);
    assert!(s.ram_bytes() <= c.max_bytes, "ram {}", s.ram_bytes());
    assert_eq!(s.stats.evicted_nodes, 0, "1M tokens of 64 B rows fit in 150 MB");
    let disk = dir_bytes(c.dir.as_ref().unwrap());
    assert!(disk <= c.disk_max_bytes, "disk {}", disk);
    eprintln!("1M tokens: {} blocks, {} points, ram {:.1} MB, disk {:.1} MB, {:?}", s.node_count(), s.point_count(), s.ram_bytes() as f64 / 1e6, disk as f64 / 1e6, took);
    // next turn of the 1M conversation: all of it matches and only the new part is read
    let full = cat(&[&p, &toks(n..n + 100), &toks(1..201)]);
    let plan = s.plan(&full);
    assert_eq!(plan.match_len, 1_000_100);
    assert_eq!(plan.reread, 200);
    let mut o2 = opts(2048);
    o2.row_bytes = 64;
    run_request(&mut s, &full, &[], 1.0, &o2).unwrap();
    // restart and resume from disk
    drop(s);
    let t = std::time::Instant::now();
    let (s2, rep) = open(&c, 2.0);
    eprintln!("reload of 1M tokens: {:?}, {:?}", t.elapsed(), rep);
    assert_eq!(rep.corrupt + rep.orphans + rep.identity_mismatch, 0);
    assert_eq!(s2.plan(&full).match_len, full.len());
    drop(s2);

    // a tighter cap: the store stays under it and what remains still resumes correctly
    let mut c3 = pcfg("scale-tight");
    c3.max_bytes = 40 << 20;
    c3.disk_max_bytes = 40 << 20;
    let (mut s3, _) = open(&c3, 0.0);
    run_request(&mut s3, &p, &[], 0.0, &o).unwrap();
    s3.sync();
    assert!(s3.ram_bytes() <= c3.max_bytes, "ram {}", s3.ram_bytes());
    assert!(dir_bytes(c3.dir.as_ref().unwrap()) <= c3.disk_max_bytes);
    let plan = s3.plan(&p);
    assert!(plan.match_len > 0 && plan.match_len < p.len(), "match {}", plan.match_len);
    let mut o3 = opts(2048);
    o3.row_bytes = 64;
    run_request(&mut s3, &p, &[], 1.0, &o3).unwrap();
}
