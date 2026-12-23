//! A stand-in for the engine's read loop (used by the tests and the replay simulator) and the replay
//! simulator itself: request records in, rows that must be read again per restore-point stride out.

use crate::key::Key128;
use crate::page::fake::{make_blob, make_page, prefix_hashes, row_hashes};
use crate::seats::SeatOpen;
use crate::store::*;
use crate::unit::{picture_units, Unit};

// ---------------------------------------------------------------- engine stand-in

#[derive(Clone)]
pub struct SimOpts {
    /// rows per committed super-block
    pub super_block: usize,
    pub row_bytes: usize,
    pub point_bytes: usize,
    /// check every row handed back by `kv_for` against the prefix being resumed
    pub verify: bool,
    /// stop (cancel) before the super-block that would pass this many rows from the start of the prompt
    pub cancel_at: Option<usize>,
}
impl Default for SimOpts {
    fn default() -> Self {
        SimOpts { super_block: 2048, row_bytes: 8, point_bytes: 16, verify: false, cancel_at: None }
    }
}

pub struct Outcome {
    pub plan: Resume,
    pub seat: SeatId,
    pub open: SeatOpen,
    pub committed: usize,
    pub cancelled: bool,
    /// restore points handed to the store by this request
    pub points: Vec<(usize, PointKind)>,
    pub diag: String,
}

/// One request as the engine would run it: plan, take a seat, bind the stored KV, recompute the rest in
/// super-blocks (M points per the policy, F point at the end of the read), then the reply (F point).
pub fn run_request(st: &mut Store, prompt: &[Unit], reply: &[Unit], now: f64, o: &SimOpts) -> Result<Outcome, StateError> {
    let plan = st.plan(prompt);
    let open = st.open_seat(&plan, now)?;
    let seat = open.seat;
    let diag = st.diag_line(&plan, Some(&open));
    let mut full: Vec<Unit> = prompt.to_vec();
    full.extend_from_slice(reply);
    let ph = prefix_hashes(&full);
    if o.verify {
        let runs = st.kv_for(&plan, plan.restore.pos);
        let mut at = 0usize;
        for r in &runs {
            assert_eq!(r.from, at, "kv runs must be contiguous");
            let hs = row_hashes(r.page.as_ref());
            assert_eq!(hs.len(), r.to - r.from);
            for (k, h) in hs.iter().enumerate() {
                assert_eq!(*h, ph[r.from + k], "stored row {} does not belong to this prefix", r.from + k);
            }
            at = r.to;
        }
        assert_eq!(at, plan.restore.pos, "kv runs must cover the restore position");
    }
    let n = prompt.len();
    let stride = st.cfg.points.recent_stride.max(1);
    let mut pos = plan.restore.pos;
    let mut cancelled = false;
    let mut made: Vec<(usize, PointKind)> = Vec::new();
    while pos < n {
        let end = (pos + o.super_block).min(n);
        if let Some(c) = o.cancel_at {
            if end > c {
                cancelled = true;
                break;
            }
        }
        let mut pts = Vec::new();
        let mut p = (pos / stride + 1) * stride;
        while p <= end {
            let span_ok = !matches!(full.get(p), Some(Unit::Pic { idx, .. }) if *idx > 0);
            if p < n && span_ok && st.cfg.points.wants_point(p, end) {
                pts.push(NewPoint { pos: p, kind: PointKind::M, page: make_blob(p, 0, o.point_bytes) });
            }
            p += stride;
        }
        if end == n && !matches!(full.get(n), Some(Unit::Pic { idx, .. }) if *idx > 0) {
            pts.push(NewPoint { pos: n, kind: PointKind::F, page: make_blob(n, 1, o.point_bytes) });
        }
        made.extend(pts.iter().map(|p| (p.pos, p.kind)));
        let page = make_page(&ph, pos, end, o.row_bytes);
        st.commit_rows(seat, RowsCommit { units: &full[pos..end], page, points: pts }, now)?;
        pos = end;
    }
    let mut committed = pos;
    if !cancelled && !reply.is_empty() {
        let end = full.len();
        let page = make_page(&ph, n, end, o.row_bytes);
        let pts = vec![NewPoint { pos: end, kind: PointKind::F, page: make_blob(end, 1, o.point_bytes) }];
        made.push((end, PointKind::F));
        st.commit_rows(seat, RowsCommit { units: &full[n..end], page, points: pts }, now)?;
        committed = end;
    }
    if cancelled {
        st.cancel(seat, now)?;
    } else {
        st.end_request(seat, now)?;
    }
    Ok(Outcome { plan, seat, open, committed, cancelled, points: made, diag })
}

// ---------------------------------------------------------------- replay simulator

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub conv: u32,
    pub prompt_len: usize,
    /// common prefix with the previous stored sequence (prompt + reply) of the same conversation
    pub lcp: usize,
    pub gap_s: f64,
    /// tokens generated for this request (they become part of the stored sequence)
    pub out: usize,
    /// pictures inside the new part of the prompt
    pub pics: usize,
}

pub const PIC_SPAN: usize = 256;

pub fn parse_trace(text: &str) -> Result<Vec<Record>, String> {
    let mut v = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("conv") {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if f.len() < 4 {
            return Err(format!("line {}: need conv,prompt_len,lcp,gap_s[,out[,pics]]", i + 1));
        }
        let p = |s: &str| s.parse::<usize>().map_err(|e| format!("line {}: {}", i + 1, e));
        v.push(Record {
            conv: f[0].parse::<u32>().map_err(|e| format!("line {}: {}", i + 1, e))?,
            prompt_len: p(f[1])?,
            lcp: p(f[2])?,
            gap_s: f[3].parse::<f64>().map_err(|e| format!("line {}: {}", i + 1, e))?,
            out: if f.len() > 4 { p(f[4])? } else { 0 },
            pics: if f.len() > 5 { p(f[5])? } else { 0 },
        });
    }
    Ok(v)
}

pub fn write_trace(rs: &[Record]) -> String {
    let mut s = String::from("conv,prompt_len,lcp,gap_s,out,pics\n");
    for r in rs {
        s.push_str(&format!("{},{},{},{:.0},{},{}\n", r.conv, r.prompt_len, r.lcp, r.gap_s, r.out, r.pics));
    }
    s
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub label: String,
    pub requests: u64,
    pub prompt_rows: u64,
    /// rows no store could avoid reading: n - min(lcp, n - 1)
    pub ideal_rows: u64,
    pub reread_rows: u64,
    pub cost_rows: f64,
    pub restore_root: u64,
    pub restore_m: u64,
    pub restore_f: u64,
    pub cause: [u64; 6],
    pub blocks: usize,
    pub points: usize,
    /// rows re-read per request, in trace order (filled by `replay_linked` only)
    pub per_request_reread: Vec<u32>,
}

pub struct ReplayCfg {
    pub policy: PointPolicy,
    pub cost: CostModel,
    pub seats: usize,
    pub super_block: usize,
}

/// A xorshift64* generator for the synthetic trace.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    pub fn range(&mut self, a: usize, b: usize) -> usize {
        a + self.below((b - a + 1) as u64) as usize
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

/// Replay a trace on the real store code with one restore-point policy.
pub fn replay(records: &[Record], rc: &ReplayCfg, label: &str) -> Summary {
    let mut cfg = StoreConfig::default();
    cfg.points = rc.policy.clone();
    cfg.cost = rc.cost.clone();
    cfg.seats = rc.seats;
    cfg.max_bytes = u64::MAX / 4;
    let mut st = Store::new(cfg);
    let opts = SimOpts { super_block: rc.super_block, ..Default::default() };
    let mut prev: std::collections::HashMap<u32, Vec<Unit>> = std::collections::HashMap::new();
    let mut counter: u64 = 0;
    let mut fresh_tok = move || {
        counter += 1;
        Unit::Tok(0x4000_0000 + counter as u32)
    };
    let mut pic_counter: u64 = 0;
    let mut s = Summary { label: label.into(), ..Default::default() };
    let mut now = 0.0;
    for r in records {
        now += r.gap_s;
        st.idle_tick(now);
        let empty = Vec::new();
        let base = prev.get(&r.conv).unwrap_or(&empty);
        let lcp = r.lcp.min(base.len()).min(r.prompt_len);
        let mut prompt: Vec<Unit> = base[..lcp].to_vec();
        let fresh = r.prompt_len.saturating_sub(lcp);
        let mut added = 0usize;
        for _ in 0..r.pics {
            if added + PIC_SPAN > fresh {
                break;
            }
            pic_counter += 1;
            prompt.extend(picture_units(Key128(0x5049_43, pic_counter), PIC_SPAN as u32));
            added += PIC_SPAN;
        }
        while added < fresh {
            prompt.push(fresh_tok());
            added += 1;
        }
        let reply: Vec<Unit> = (0..r.out).map(|_| fresh_tok()).collect();
        let out = run_request(&mut st, &prompt, &reply, now, &opts).expect("replay request");
        s.requests += 1;
        s.prompt_rows += prompt.len() as u64;
        s.ideal_rows += (prompt.len() - lcp.min(prompt.len().saturating_sub(1))) as u64;
        s.reread_rows += out.plan.reread as u64;
        s.cost_rows += out.plan.cost;
        match out.plan.restore.kind {
            RestoreKind::Root => s.restore_root += 1,
            RestoreKind::M => s.restore_m += 1,
            RestoreKind::F => s.restore_f += 1,
        }
        let ci = match out.plan.cause {
            DiffCause::NoMatch => 0,
            DiffCause::Append => 1,
            DiffCause::Prefix => 2,
            DiffCause::EditToken => 3,
            DiffCause::PictureStart => 4,
            DiffCause::PictureInside => 5,
        };
        s.cause[ci] += 1;
        let mut full = prompt;
        full.extend(reply);
        prev.insert(r.conv, full);
    }
    s.blocks = st.node_count();
    s.points = st.point_count();
    s
}

/// A synthetic trace: long conversations with appended turns, some edits, some pictures. Generic numbers
/// only (no real logs were available).
pub fn gen_trace(seed: u64, convs: usize, requests: usize) -> Vec<Record> {
    let mut rng = Rng(seed | 1);
    #[derive(Clone)]
    struct C {
        len: usize,
        turns: usize,
        pics: bool,
        agent: bool,
    }
    let mut cs: Vec<C> = (0..convs)
        .map(|i| C { len: 0, turns: 0, pics: i % 4 == 1, agent: i % 3 == 0 })
        .collect();
    let mut out = Vec::new();
    for _ in 0..requests {
        // long conversations get more of the traffic
        let ci = if rng.chance(0.5) { rng.below(((convs + 2) / 3) as u64) as usize } else { rng.below(convs as u64) as usize };
        let c = &mut cs[ci];
        let gap = if rng.chance(0.7) { rng.range(3, 60) } else { rng.range(120, 1800) } as f64;
        let mut rec = Record { conv: ci as u32, prompt_len: 0, lcp: 0, gap_s: gap, out: 0, pics: 0 };
        if c.turns == 0 {
            rec.prompt_len = rng.range(1500, 6000);
            rec.lcp = 0;
        } else {
            let grow = if c.agent { rng.range(1500, 9000) } else { rng.range(80, 1800) };
            if rng.chance(0.07) {
                // edit in the middle: keep a random part of the history
                let keep = (c.len as f64 * (0.2 + 0.75 * (rng.below(1000) as f64 / 1000.0))) as usize;
                rec.lcp = keep;
                rec.prompt_len = keep + grow;
            } else if rng.chance(0.04) {
                // edit near the end (the last user turn rewritten)
                let back = rng.range(200, 3000).min(c.len);
                rec.lcp = c.len - back;
                rec.prompt_len = rec.lcp + back + grow / 2;
            } else {
                rec.lcp = c.len;
                rec.prompt_len = c.len + grow;
            }
            if c.pics && rng.chance(0.35) {
                rec.pics = rng.range(1, 3);
                rec.prompt_len += rec.pics * PIC_SPAN;
            }
        }
        rec.out = if rng.chance(0.3) { rng.range(600, 3000) } else { rng.range(60, 500) };
        c.len = rec.prompt_len + rec.out;
        c.turns += 1;
        // keep conversations under ~250K tokens: start over when too long
        if c.len > 250_000 {
            c.turns = 0;
            c.len = 0;
        }
        out.push(rec);
    }
    out
}
