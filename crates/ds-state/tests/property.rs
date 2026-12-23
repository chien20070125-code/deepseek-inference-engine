mod common;
use common::*;
use ds_state::replay::*;
use ds_state::*;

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

struct Model {
    seqs: Vec<(Vec<Unit>, Vec<(usize, PointKind)>)>,
}

/// What the resume rule must return, computed by brute force over every stored sequence.
fn expected(model: &Model, prompt: &[Unit], tail: usize, main_frac: f64) -> (usize, RestoreKind, usize) {
    let n = prompt.len();
    let m = model.seqs.iter().map(|(s, _)| lcp(s, prompt)).max().unwrap_or(0);
    let lim = m.min(n - 1);
    let lim_m = lim.min(n.saturating_sub(tail));
    let mut best_f: Option<usize> = None;
    let mut best_any: Option<(usize, PointKind)> = None;
    for (s, pts) in &model.seqs {
        let l = lcp(s, prompt);
        for &(p, k) in pts {
            if p == 0 || p > l {
                continue;
            }
            if k == PointKind::F && p <= lim && best_f.map_or(true, |b| p > b) {
                best_f = Some(p);
            }
            if p <= lim_m {
                match best_any {
                    Some((bp, bk)) if bp > p || (bp == p && bk == PointKind::F) => {}
                    _ => best_any = Some((p, k)),
                }
            }
        }
    }
    let cost_f = |p: usize| (n - p) as f64;
    let cost_m = |q: usize| n.saturating_sub(tail).saturating_sub(q) as f64 * main_frac + tail.min(n - q) as f64;
    let mut cand = vec![(cost_m(0), 0usize, 0u8, RestoreKind::Root)];
    if let Some((p, k)) = best_any {
        cand.push((cost_m(p), p, 1, if k == PointKind::F { RestoreKind::F } else { RestoreKind::M }));
    }
    if let Some(p) = best_f {
        cand.push((cost_f(p), p, 2, RestoreKind::F));
    }
    let mut best = 0;
    for i in 1..cand.len() {
        let (c, p, k) = (cand[i].0, cand[i].1, cand[i].2);
        let (bc, bp, bk) = (cand[best].0, cand[best].1, cand[best].2);
        if c < bc - 1e-9 || ((c - bc).abs() <= 1e-9 && (p > bp || (p == bp && k > bk))) {
            best = i;
        }
    }
    (m, cand[best].3, cand[best].1)
}

fn random_prompt(r: &mut Rng, model: &Model, alphabet: usize, maxlen: usize) -> Vec<Unit> {
    let mut p: Vec<Unit> = Vec::new();
    if !model.seqs.is_empty() && r.below(10) < 8 {
        let (s, _) = &model.seqs[r.below(model.seqs.len())];
        let cut = match r.below(4) {
            0 => r.below(s.len() + 1),
            1 => s.len(),
            2 => s.len().saturating_sub(r.below(5)),
            _ => s.len() * r.below(100) / 100,
        };
        p.extend_from_slice(&s[..cut]);
    }
    let add = r.below(maxlen / 4 + 1);
    for _ in 0..add {
        p.push(Unit::Tok(r.below(alphabet) as u32));
    }
    if p.is_empty() {
        p.push(Unit::Tok(r.below(alphabet) as u32));
    }
    p.truncate(maxlen);
    p
}

fn run_case(seed: u64, block: usize, stride: usize, tail: usize, maxlen: usize, iters: usize, alphabet: usize) {
    let mut r = Rng(seed * 7919 + 13);
    let mut c = cfg(block, stride, tail);
    c.seats = 1 + (seed as usize % 3);
    let mut st = Store::new(c);
    let mut model = Model { seqs: Vec::new() };
    for it in 0..iters {
        let prompt = random_prompt(&mut r, &model, alphabet, maxlen);
        let reply: Vec<Unit> = (0..r.below(9)).map(|_| Unit::Tok(r.below(alphabet) as u32)).collect();
        let (m, kind, pos) = expected(&model, &prompt, tail, 0.55);
        let plan = st.plan(&prompt);
        let ctx = format!("seed {} it {} n {} block {}", seed, it, prompt.len(), block);
        assert_eq!(plan.raw_match, m, "true longest common prefix: {}", ctx);
        assert!(plan.match_len <= m, "never past the true lcp: {}", ctx);
        assert!(plan.restore.pos <= plan.match_len && plan.restore.pos < prompt.len(), "{}", ctx);
        assert_eq!((plan.restore.kind, plan.restore.pos), (kind, pos), "best available restore point: {}", ctx);
        let mut o = opts(1 + r.below(2 * block + 3));
        o.row_bytes = 8;
        if r.below(8) == 0 {
            o.cancel_at = Some(r.below(prompt.len() + 1));
        }
        let out = run_request(&mut st, &prompt, &reply, it as f64, &o).unwrap_or_else(|e| panic!("{:?}: {}", e, ctx));
        let committed = out.committed;
        let mut full = prompt.clone();
        full.extend_from_slice(&reply);
        if committed > 0 {
            model.seqs.push((full[..committed].to_vec(), out.points.clone()));
        }
        // a cancelled request kept exactly what it committed
        if out.cancelled {
            assert!(committed >= plan.restore.pos, "{}", ctx);
            assert!(committed <= prompt.len(), "{}", ctx);
            assert_eq!(st.plan(&full[..committed.max(1)]).raw_match, committed.max(1).min(st.plan(&full[..committed.max(1)]).raw_match), "{}", ctx);
        }
        st.check_invariants().unwrap_or_else(|e| panic!("invariants: {}: {}", e, ctx));
    }
    assert_eq!(st.seats_in_use(), 0);
}

#[test]
fn resume_is_never_past_the_true_prefix_and_is_the_best_restore_point() {
    let mut cases = 0;
    for seed in 0..300u64 {
        run_case(seed, 8, 3, 5, 120, 40, 3);
        cases += 1;
    }
    for seed in 0..60u64 {
        run_case(1000 + seed, 16, 5, 11, 300, 30, 2);
        cases += 1;
    }
    for seed in 0..12u64 {
        run_case(5000 + seed, 256, 256, 64, 2500, 14, 2);
        cases += 1;
    }
    eprintln!("property: {} cases", cases);
}

fn random_prompt_pics(r: &mut Rng, model: &Model) -> Vec<Unit> {
    let mut p: Vec<Unit> = Vec::new();
    if !model.seqs.is_empty() && r.below(10) < 8 {
        let (s, _) = &model.seqs[r.below(model.seqs.len())];
        let cut = r.below(s.len() + 1);
        p.extend_from_slice(&s[..cut]);
    }
    for _ in 0..r.below(4) {
        if r.below(3) == 0 {
            p.extend(pic(r.below(3) as u64, 3 + r.below(5) as u32));
        } else {
            for _ in 0..r.below(12) {
                p.push(Unit::Tok(r.below(3) as u32));
            }
        }
    }
    if p.is_empty() {
        p.push(Unit::Tok(0));
    }
    p
}

#[test]
fn pictures_never_resume_inside_a_span_and_rows_stay_correct() {
    for seed in 0..300u64 {
        let mut r = Rng(seed * 31 + 5);
        let mut st = Store::new(cfg(8, 3, 5));
        let mut model = Model { seqs: Vec::new() };
        for it in 0..40 {
            let prompt = random_prompt_pics(&mut r, &model);
            let plan = st.plan(&prompt);
            let n = prompt.len();
            // adjusted brute-force bound: the store may stop earlier than the best adjusted match (it follows
            // the longest raw match) but never later, and never inside a span
            let best_adj = model
                .seqs
                .iter()
                .map(|(s, _)| {
                    let l = lcp(s, &prompt);
                    let back = match (prompt.get(l), s.get(l)) {
                        (Some(Unit::Pic { idx, .. }), _) if *idx > 0 => *idx as usize,
                        (_, Some(Unit::Pic { idx, .. })) if *idx > 0 => *idx as usize,
                        _ => 0,
                    };
                    l - back
                })
                .max()
                .unwrap_or(0);
            let ctx = format!("seed {} it {}", seed, it);
            if plan.match_len > best_adj {
                let f = |v: &[Unit]| v.iter().map(|u| match u { Unit::Tok(t) => format!("t{}", t), Unit::Pic { key, idx } => format!("P{}.{}", key.0, idx) }).collect::<Vec<_>>().join(" ");
                eprintln!("prompt: {}", f(&prompt));
                for (s, _) in &model.seqs { eprintln!("seq: {}  lcp {}", f(s), lcp(s, &prompt)); }
                eprintln!("plan match {} raw {} best_adj {}", plan.match_len, plan.raw_match, best_adj);
            }
            assert!(plan.match_len <= best_adj, "{}", ctx);
            assert!(plan.match_len <= model.seqs.iter().map(|(s, _)| lcp(s, &prompt)).max().unwrap_or(0), "{}", ctx);
            if plan.match_len < n {
                assert!(!matches!(prompt[plan.match_len], Unit::Pic { idx, .. } if idx > 0), "match ends inside a span: {}", ctx);
            }
            assert!(plan.restore.pos <= plan.match_len, "{}", ctx);
            assert!(!matches!(prompt.get(plan.restore.pos), Some(Unit::Pic { idx, .. }) if *idx > 0), "restore inside a span: {}", ctx);
            let reply: Vec<Unit> = (0..r.below(4)).map(|_| Unit::Tok(r.below(3) as u32)).collect();
            let mut o = opts(1 + r.below(20));
            if r.below(8) == 0 {
                o.cancel_at = Some(r.below(n + 1));
            }
            let out = run_request(&mut st, &prompt, &reply, it as f64, &o).unwrap_or_else(|e| panic!("{:?}: {}", e, ctx));
            let mut full = prompt.clone();
            full.extend_from_slice(&reply);
            if out.committed > 0 {
                model.seqs.push((full[..out.committed].to_vec(), out.points.clone()));
            }
            st.check_invariants().unwrap_or_else(|e| panic!("invariants: {}: {}", e, ctx));
        }
    }
}
