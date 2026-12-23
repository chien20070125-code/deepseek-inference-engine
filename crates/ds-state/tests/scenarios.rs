mod common;
use common::*;
use ds_state::replay::*;
use ds_state::*;

fn st() -> Store {
    Store::new(cfg(256, 256, 64))
}

#[test]
fn append() {
    let mut s = st();
    let a = toks(0..3000);
    let r = toks(5000..5100);
    run_request(&mut s, &a, &r, 0.0, &opts(1024)).unwrap();
    let p2 = cat(&[&a, &r, &toks(7000..7200)]);
    let plan = s.plan(&p2);
    assert_eq!(plan.match_len, 3100);
    assert_eq!(plan.cause, DiffCause::Append);
    assert_eq!(plan.restore.kind, RestoreKind::F);
    assert_eq!(plan.restore.pos, 3100);
    assert_eq!(plan.reread, 200);
    run_request(&mut s, &p2, &[], 1.0, &opts(1024)).unwrap();
}

#[test]
fn edit_in_the_middle_keeps_everything_before_the_edit() {
    let mut s = st();
    let a = toks(0..3000);
    let r = toks(5000..5100);
    run_request(&mut s, &a, &r, 0.0, &opts(1024)).unwrap();
    let full = cat(&[&a, &r]);
    let p2 = cat(&[&full[..1500], &toks(8000..8300)]);
    let plan = s.plan(&p2);
    assert_eq!(plan.match_len, 1500);
    assert_eq!(plan.cause, DiffCause::EditToken);
    assert_eq!(plan.restore.kind, RestoreKind::M);
    assert_eq!(plan.restore.pos, 1280);
    run_request(&mut s, &p2, &toks(9000..9010), 1.0, &opts(1024)).unwrap();
    // the original conversation is still all there
    let again = cat(&[&full, &toks(7000..7100)]);
    let plan = s.plan(&again);
    assert_eq!(plan.match_len, 3100);
    assert_eq!(plan.restore.pos, 3100);
    run_request(&mut s, &again, &[], 2.0, &opts(1024)).unwrap();
}

#[test]
fn a_seat_that_holds_more_than_the_restore_point_goes_on_there() {
    let mut s = st();
    let a = toks(0..3000);
    run_request(&mut s, &a, &toks(5000..5100), 0.0, &opts(1024)).unwrap();
    let p2 = cat(&[&a[..1500], &toks(8000..8300)]);
    let plan = s.plan(&p2);
    assert_eq!((plan.match_len, plan.restore.pos), (1500, 1280));
    let seat = s.open_seat(&plan, 1.0).unwrap().seat;
    assert!(s.advance(seat, &plan, 1501, 1.0).is_err(), "behind the match");
    s.advance(seat, &plan, 1400, 1.0).unwrap();
    assert_eq!(s.seat_pos(seat).unwrap(), 1400);
    assert!(s.advance(seat, &plan, 1399, 1.0).is_err(), "backwards");
    s.advance(seat, &plan, 1500, 1.0).unwrap();
    let page = std::sync::Arc::new(page::fake::FakePage { row_bytes: 8, data: vec![7; 300 * 8] });
    s.commit_rows(seat, RowsCommit { units: &p2[1500..], page, points: Vec::new() }, 1.0).unwrap();
    s.check_invariants().unwrap();
    s.end_request(seat, 1.0).unwrap();
    s.check_invariants().unwrap();
    assert!(s.advance(seat, &plan, 1500, 1.0).is_err(), "no request");
    // both conversations are all there
    assert_eq!(s.plan(&cat(&[&p2, &toks(1..2)])).match_len, 1800);
    assert_eq!(s.plan(&cat(&[&a, &toks(5000..5101)])).match_len, 3100);
}

#[test]
fn edit_at_the_start_matches_nothing() {
    let mut s = st();
    let a = toks(0..2000);
    run_request(&mut s, &a, &toks(5000..5010), 0.0, &opts(1024)).unwrap();
    let mut p2 = a.clone();
    p2[0] = Unit::Tok(99999);
    let plan = s.plan(&p2);
    assert_eq!(plan.match_len, 0);
    assert_eq!(plan.restore.kind, RestoreKind::Root);
    assert_eq!(plan.reread, 2000);
    assert_eq!(plan.cause, DiffCause::NoMatch);
}

#[test]
fn branch_two_continuations_of_one_prefix() {
    let mut s = st();
    let p = toks(0..2000);
    let rp = toks(3000..3050);
    run_request(&mut s, &p, &rp, 0.0, &opts(1024)).unwrap();
    let base = cat(&[&p, &rp]);
    let b1 = cat(&[&base, &toks(10000..10500)]);
    let b2 = cat(&[&base, &toks(20000..20700)]);
    run_request(&mut s, &b1, &toks(11000..11010), 1.0, &opts(1024)).unwrap();
    run_request(&mut s, &b2, &toks(21000..21010), 2.0, &opts(1024)).unwrap();
    // each continuation is found whole
    let n1 = cat(&[&b1, &toks(11000..11010), &toks(1..30)]);
    let n2 = cat(&[&b2, &toks(21000..21010), &toks(1..30)]);
    assert_eq!(s.plan(&n1).match_len, b1.len() + 10);
    assert_eq!(s.plan(&n2).match_len, b2.len() + 10);
    // a third continuation shares the common prefix only
    let b3 = cat(&[&base, &toks(30000..30100)]);
    let plan = s.plan(&b3);
    assert_eq!(s.ways(&plan), 2);
    assert_eq!(plan.match_len, base.len());
    assert_eq!(plan.restore.kind, RestoreKind::F);
    assert_eq!(plan.restore.pos, base.len());
    run_request(&mut s, &b3, &[], 3.0, &opts(1024)).unwrap();
    assert_eq!(s.ways(&s.plan(&cat(&[&base, &toks(40000..40100)]))), 3);
    // the end of a conversation is no way on; one that stops in the middle of what is stored has the rest of it before it
    assert_eq!(s.ways(&s.plan(&n1[..n1.len() - 5])), 0);
    assert_eq!(s.ways(&s.plan(&b1[..1500])), 1);
}

#[test]
fn same_picture_in_two_conversations() {
    let mut s = st();
    let k = pic(77, 100);
    let a = cat(&[&toks(0..500), &k, &toks(600..800)]);
    run_request(&mut s, &a, &toks(900..910), 0.0, &opts(512)).unwrap();
    let b = cat(&[&toks(0..500), &k, &toks(1600..1900)]);
    let plan = s.plan(&b);
    assert_eq!(plan.match_len, 600, "text before the picture and the picture itself are shared");
    run_request(&mut s, &b, &[], 1.0, &opts(512)).unwrap();
    // a second conversation with its own picture of the same bytes elsewhere in the text
    let c = cat(&[&toks(0..500), &k, &toks(600..800), &toks(900..910), &toks(5..40)]);
    assert_eq!(s.plan(&c).match_len, 810);
}

#[test]
fn different_picture_at_the_same_position_must_not_match() {
    let mut s = st();
    let a = cat(&[&toks(0..500), &pic(1, 100), &toks(600..800)]);
    run_request(&mut s, &a, &toks(900..910), 0.0, &opts(512)).unwrap();
    let b = cat(&[&toks(0..500), &pic(2, 100), &toks(600..800)]);
    let plan = s.plan(&b);
    assert_eq!(plan.match_len, 500);
    assert_eq!(plan.cause, DiffCause::PictureStart);
    assert!(plan.restore.pos <= 500);
    run_request(&mut s, &b, &[], 1.0, &opts(512)).unwrap();
    // and the KV rows now stored for the new picture are its own
    let b2 = cat(&[&b, &toks(1..20)]);
    run_request(&mut s, &b2, &[], 2.0, &opts(512)).unwrap();
}

#[test]
fn match_never_ends_inside_a_picture_span() {
    let mut s = st();
    let k = pic(5, 100);
    let a = cat(&[&toks(0..500), &k, &toks(600..700)]);
    run_request(&mut s, &a, &[], 0.0, &opts(512)).unwrap();
    // prompt shares 40 units of the span then continues with text
    let b = cat(&[&toks(0..500), &k[..40], &toks(1..50)]);
    let plan = s.plan(&b);
    assert_eq!(plan.raw_match, 540);
    assert_eq!(plan.match_len, 500);
    assert_eq!(plan.cause, DiffCause::PictureInside);
    assert!(plan.restore.pos <= 500);
    run_request(&mut s, &b, &[], 1.0, &opts(512)).unwrap();
}

#[test]
fn stored_conversation_cut_inside_a_span_resumes_at_the_span_start() {
    let mut s = st();
    let k = pic(9, 100);
    let full = cat(&[&toks(0..500), &k, &toks(600..700)]);
    // a read that was cancelled with 40 units of the picture committed
    let part = &full[..540];
    let plan = s.plan(part);
    let open = s.open_seat(&plan, 0.0).unwrap();
    let ph = ds_state::page::fake::prefix_hashes(part);
    // a restore point inside a picture span is refused
    let mid = s.commit_rows(open.seat, RowsCommit { units: part, page: ds_state::page::fake::make_page(&ph, 0, 540, 8), points: vec![NewPoint { pos: 520, kind: PointKind::M, page: ds_state::page::fake::make_blob(520, 0, 16) }] }, 0.0);
    assert_eq!(mid, Err(StateError::MidSpan));
    assert_eq!(s.seat_pos(open.seat).unwrap(), 0, "a refused commit changes nothing");
    s.commit_rows(open.seat, RowsCommit { units: part, page: ds_state::page::fake::make_page(&ph, 0, 540, 8), points: vec![] }, 0.0).unwrap();
    s.cancel(open.seat, 0.0).unwrap();
    let plan = s.plan(&full);
    assert_eq!(plan.raw_match, 540);
    assert_eq!(plan.match_len, 500);
    run_request(&mut s, &full, &[], 1.0, &opts(512)).unwrap();
}

#[test]
fn cancel_mid_read_then_continue() {
    let mut s = st();
    let p = toks(0..5000);
    let mut o = opts(1024);
    o.cancel_at = Some(3000);
    let out = run_request(&mut s, &p, &[], 0.0, &o).unwrap();
    assert!(out.cancelled);
    assert_eq!(out.committed, 2048, "a cancel loses at most the current super-block");
    let plan = s.plan(&p);
    assert_eq!(plan.match_len, 2048);
    assert_eq!(plan.cause, DiffCause::Append);
    assert_eq!(plan.restore.kind, RestoreKind::M);
    assert_eq!(plan.restore.pos, 2048);
    assert_eq!(plan.reread, 5000 - 2048);
    let out2 = run_request(&mut s, &p, &toks(6000..6010), 1.0, &opts(1024)).unwrap();
    assert!(!out2.cancelled);
    assert_eq!(s.plan(&cat(&[&p, &toks(6000..6010), &toks(1..5)])).match_len, 5010);
}

#[test]
fn identical_prompt_still_reads_the_last_row() {
    let mut s = st();
    let p = toks(0..1000);
    run_request(&mut s, &p, &[], 0.0, &opts(512)).unwrap();
    let plan = s.plan(&p);
    assert_eq!(plan.match_len, 1000);
    assert_eq!(plan.cause, DiffCause::Prefix);
    assert!(plan.restore.pos <= 999, "the last row is always computed");
    assert!(plan.reread >= 1);
}

#[test]
fn side_buffers_commit_and_discard() {
    let mut s = st();
    let base = toks(0..600);
    let plan = s.plan(&base);
    let open = s.open_seat(&plan, 0.0).unwrap();
    let seat = open.seat;
    let all = cat(&[&base, &toks(1000..1100)]);
    let ph = ds_state::page::fake::prefix_hashes(&all);
    let pg = |a: usize, b: usize| ds_state::page::fake::make_page(&ph, a, b, 8);
    s.commit_rows(seat, RowsCommit { units: &base, page: pg(0, 600), points: vec![] }, 0.0).unwrap();
    assert_eq!(s.seat_pos(seat).unwrap(), 600);

    let w1 = s.side_begin(seat, false).unwrap();
    let w2 = s.side_begin(seat, true).unwrap();
    assert_eq!(s.side_begin(seat, true), Err(StateError::SideFull));
    s.side_stage(w1, &all[600..616], pg(600, 616), vec![]).unwrap();
    assert_eq!(s.side_stage(w2, &all[616..640], pg(616, 640), vec![]), Err(StateError::SideRows));
    s.side_stage(w2, &all[616..630], pg(616, 630), vec![]).unwrap();
    // nothing staged is visible
    assert_eq!(s.seat_pos(seat).unwrap(), 600);
    assert_eq!(s.plan(&all[..630]).match_len, 600);
    // out-of-order commit refused
    assert_eq!(s.side_commit(w2, 1.0), Err(StateError::SideOrder));
    s.side_commit(w1, 1.0).unwrap();
    assert_eq!(s.seat_pos(seat).unwrap(), 616);
    assert_eq!(s.plan(&all[..630]).match_len, 616);
    // window 1 passes, window 2 is a miss: discard it, rows never appear
    assert_eq!(s.side_discard(w2).unwrap(), 1);
    assert_eq!(s.seat_pos(seat).unwrap(), 616);
    assert_eq!(s.plan(&all[..630]).match_len, 616);
    // cascade: discarding the older window drops the later one too
    let a = s.side_begin(seat, false).unwrap();
    let b = s.side_begin(seat, true).unwrap();
    s.side_stage(a, &all[616..620], pg(616, 620), vec![]).unwrap();
    s.side_stage(b, &all[620..624], pg(620, 624), vec![]).unwrap();
    assert_eq!(s.side_discard(a).unwrap(), 2);
    assert_eq!(s.side_in_flight(seat), 0);
    assert_eq!(s.side_commit(b, 2.0), Err(StateError::SideUnknown));
    // a cancel discards whatever is in flight
    let c = s.side_begin(seat, false).unwrap();
    s.side_stage(c, &all[616..620], pg(616, 620), vec![]).unwrap();
    assert_eq!(s.cancel(seat, 3.0).unwrap(), 616);
    assert_eq!(s.plan(&all[..630]).match_len, 616);
    assert!(s.stats.side_discarded >= 4);
    assert_eq!(s.stats.side_committed, 1);
}

#[test]
fn seats_bounded_pool_eviction_and_never_a_busy_seat() {
    let mut s = st();
    let c1 = toks(0..5000);
    let c2 = toks(100_000..100_400);
    let c3 = toks(200_000..200_300);
    run_request(&mut s, &c1, &toks(1..5), 0.0, &opts(1024)).unwrap();
    run_request(&mut s, &c2, &toks(1..5), 1.0, &opts(1024)).unwrap();
    assert_eq!(s.seats_held(), 2);
    // the third conversation takes the seat that is cheapest to lose: the short one
    let o3 = run_request(&mut s, &c3, &[], 2.0, &opts(1024)).unwrap();
    assert!(o3.open.evicted);
    assert_eq!(s.stats.seat_evictions, 1);
    // the long conversation kept its seat: its next turn needs no seat swap
    let n1 = cat(&[&c1, &toks(1..5), &toks(7..60)]);
    let o1 = run_request(&mut s, &n1, &[], 3.0, &opts(1024)).unwrap();
    assert!(o1.open.seat_reuse >= 5000, "seat_reuse {}", o1.open.seat_reuse);
    assert!(!o1.open.evicted);
    // the evicted conversation is still in the store
    assert_eq!(s.plan(&cat(&[&c2, &toks(1..5), &toks(9..30)])).match_len, 404);

    // both seats in use: a third request cannot take either
    let pa = s.plan(&cat(&[&c1, &toks(1..5), &toks(7..60), &toks(2..9)]));
    let a = s.open_seat(&pa, 4.0).unwrap();
    let pb = s.plan(&c3);
    let b = s.open_seat(&pb, 4.0).unwrap();
    assert_ne!(a.seat, b.seat);
    assert_eq!(s.seats_in_use(), 2);
    let pc = s.plan(&c2);
    assert_eq!(s.open_seat(&pc, 4.0).unwrap_err(), StateError::NoSeat);
    assert!(s.seat_busy(a.seat) && s.seat_busy(b.seat));
    s.end_request(a.seat, 5.0).unwrap();
    assert!(s.open_seat(&pc, 5.0).is_ok());
}

#[test]
fn store_cap_evicts_leaves_and_never_a_seated_conversation() {
    let mut c = cfg(256, 256, 64);
    c.max_bytes = 400_000;
    let mut s = Store::new(c);
    for i in 0..8u32 {
        let p = toks(i * 100_000..i * 100_000 + 3000);
        let o = run_request(&mut s, &p, &[], i as f64, &opts(1024)).unwrap();
        assert!(!o.cancelled);
        assert!(s.ram_bytes() <= 400_000 || s.seats_held() > 0);
    }
    assert!(s.ram_bytes() <= 400_000, "ram {}", s.ram_bytes());
    assert!(s.stats.evicted_nodes > 0);
    // the newest conversations survive, the oldest are gone
    assert!(s.plan(&cat(&[&toks(7 * 100_000..7 * 100_000 + 3000), &toks(1..3)])).match_len >= 2048);
    assert!(s.plan(&toks(0..3000)).match_len < 3000);
    // a seated conversation is never evicted even when over the cap
    let last = toks(7 * 100_000..7 * 100_000 + 3000);
    let seated = s.seats_held() > 0;
    assert!(seated);
    assert!(s.plan(&last).match_len >= 2048);
}

#[test]
fn design_point_policy_thins_old_m_points() {
    let mut c = cfg(256, 256, 64);
    c.points = PointPolicy::design();
    let mut s = Store::new(c);
    let p = toks(0..100_000);
    run_request(&mut s, &p, &[], 0.0, &opts(2048)).unwrap();
    let pts = s.points_on_path(&p);
    let m: Vec<usize> = pts.iter().filter(|(_, k)| *k == PointKind::M).map(|(p, _)| *p).collect();
    assert!(m.iter().all(|&q| q > 100_000 - 8192 || q % 2048 == 0), "old M points must be multiples of 2048");
    let recent = m.iter().filter(|&&q| q > 100_000 - 8192).count();
    assert!(recent >= 30 && recent <= 33, "recent {}", recent);
    assert!(m.len() < 100_000 / 256 / 4, "thinned: {}", m.len());
    assert!(pts.iter().any(|(q, k)| *q == 100_000 && *k == PointKind::F));
    assert!(s.stats.points_thinned > 300);
}

#[test]
fn diagnostics_line_has_counts_only() {
    let mut s = st();
    let a = toks(0..1000);
    let o = run_request(&mut s, &a, &toks(5..8), 0.0, &opts(512)).unwrap();
    assert!(o.diag.starts_with("state n=1000 match=0 first_diff=0 cause=NoMatch restore=root@0 reread=1000"), "{}", o.diag);
    let o = run_request(&mut s, &cat(&[&a, &toks(5..8), &toks(9..20)]), &[], 1.0, &opts(512)).unwrap();
    assert!(o.diag.contains("cause=Append restore=F@1003"), "{}", o.diag);
    assert!(o.diag.chars().all(|c| c.is_ascii_graphic() || c == ' '));
}
