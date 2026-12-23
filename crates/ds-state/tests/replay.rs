use ds_state::replay::*;
use ds_state::*;

fn rc(policy: PointPolicy) -> ReplayCfg {
    ReplayCfg { policy, cost: CostModel::default(), seats: 2, super_block: 2048 }
}

#[test]
fn trace_text_round_trips() {
    let t = gen_trace(3, 6, 50);
    let back = parse_trace(&write_trace(&t)).unwrap();
    assert_eq!(t.len(), back.len());
    for (a, b) in t.iter().zip(back.iter()) {
        assert_eq!((a.conv, a.prompt_len, a.lcp, a.out, a.pics), (b.conv, b.prompt_len, b.lcp, b.out, b.pics));
    }
    assert!(parse_trace("1,2").is_err());
}

#[test]
fn append_only_trace_rereads_only_the_new_rows() {
    // three conversations, only appended turns, small reply: every request must re-read exactly its new part
    let mut recs = Vec::new();
    let mut len = [0usize; 3];
    for i in 0..30 {
        let c = i % 3;
        let grow = 500 + 40 * i;
        let lcp = len[c];
        let prompt_len = lcp + grow + if lcp == 0 { 2000 } else { 0 };
        recs.push(Record { conv: c as u32, prompt_len, lcp, gap_s: 20.0, out: 100, pics: 0 });
        len[c] = prompt_len + 100;
    }
    for p in [PointPolicy::uniform(256), PointPolicy::uniform(2048), PointPolicy::design()] {
        let s = replay(&recs, &rc(p), "t");
        assert_eq!(s.reread_rows, s.ideal_rows, "append-only: nothing but the new rows is read again");
        assert_eq!(s.restore_root, 3, "only the first turn of each conversation starts from nothing");
    }
}

#[test]
fn synthetic_trace_stride_table() {
    let t = gen_trace(11, 12, 500);
    let mut rows = Vec::new();
    for (label, p) in [("256", PointPolicy::uniform(256)), ("1024", PointPolicy::uniform(1024)), ("2048", PointPolicy::uniform(2048)), ("design", PointPolicy::design())] {
        rows.push(replay(&t, &rc(p), label));
    }
    for r in &rows {
        assert!(r.reread_rows >= r.ideal_rows, "{} below the ideal", r.label);
        assert!(r.reread_rows * 5 < r.prompt_rows, "{}: the store must beat re-reading everything by 5x", r.label);
        assert_eq!(r.requests, 500);
    }
    // a denser stride never makes the cost model's total worse by more than rounding
    assert!(rows[0].cost_rows <= rows[2].cost_rows * 1.001);
}
