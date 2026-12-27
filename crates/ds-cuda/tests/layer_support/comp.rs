//! the compressor / indexer side of the layer harness (used by tests/layer.rs, tests/comp_layer.rs and `dsrs layer-check`).
//!
//! A layer with ratio > 0 gets a ds_cuda::comp::CompGpu attached. The source layers it depends on (its KV source and the index
//! source whose choice it uses) run first in every call, on the GPU, with their own dumped inputs, part A only; so the rows,
//! keys, candidate blocks and row lists the layer sees all come from the GPU, never from the dump. With a dump made before the compressor was added,
//! or when the dump of a reader layer has no source layer next to it, the layer uses the rows and lists of the dump, as before.
//!
//! State across positions (see super::KvMode): Chain (default) starts as NaN and holds only what the GPU wrote itself; Prefix
//! and Full, and the single calls of time_layer / run_repeat, get the reference rows, keys and compressor inputs before p0.

use super::{kv_mode, mutant, Dump, KvMode, Setup, StepErr};
use ds_cuda::comp::{CandRole, CompCfg, CompGpu, CompVal, KvSource, Selection, GRP_SLOTS, IX_HEADS, KEY, ROW};
use ds_cuda::layer::{Buf, Tensor};
use ds_gguf::GgufSet;
use std::path::Path;
use std::sync::Arc;

/// Rows swapped at the k-th place count as a near-tie when their reference scores are this close (relative to the k-th score).
/// Fixed before the first run.
pub const NEAR_TIE: f64 = 1e-5;

/// Does `got` equal the reference's choice `want` up to a swap at the k-th place? As many rows, strictly increasing, and every row
/// that only one of the two holds has a reference score within NEAR_TIE of the k-th score. A list that is one row short is never a
/// near-tie (the missing row IS the k-th one, so its score alone would pass: fault M5 got through an earlier version of this rule).
pub fn is_near_tie(want: &[i32], got: &[i32], score: &[f32], kth: f32) -> bool {
    let only = |a: &[i32], b: &[i32]| -> Vec<i32> { a.iter().copied().filter(|x| !b.contains(x)).collect() };
    let (lost, extra) = (only(want, got), only(got, want));
    let close = |g: &i32| usize::try_from(*g).ok().and_then(|g| score.get(g)).is_some_and(|v| (*v as f64 - kth as f64).abs() <= NEAR_TIE * (kth as f64).abs());
    got.len() == want.len() && got.windows(2).all(|w| w[0] < w[1]) && !lost.is_empty() && lost.len() == extra.len() && lost.iter().chain(&extra).all(close)
}

/// Roles and parameters from the GGUF metadata.
struct Roles {
    ratio: Vec<usize>,
    kv_src: Vec<usize>,
    ix_src: Vec<usize>,
    cand_src: usize,
    cand_block: usize,
}

impl Roles {
    fn read(set: &GgufSet) -> Result<Roles, String> {
        let arr = |k: &str| -> Result<Vec<usize>, String> {
            match set.read_array(&format!("deepseek41.attention.{k}")).map_err(|e| e.to_string())? {
                ds_gguf::MetaArray::U32(v) => Ok(v.into_iter().map(|x| x as usize).collect()),
                ds_gguf::MetaArray::I32(v) => Ok(v.into_iter().map(|x| x as usize).collect()),
                ds_gguf::MetaArray::U64(v) => Ok(v.into_iter().map(|x| x as usize).collect()),
                ds_gguf::MetaArray::I64(v) => Ok(v.into_iter().map(|x| x as usize).collect()),
                o => Err(format!("{k}: unexpected array type {}", o.elem_name())),
            }
        };
        Ok(Roles {
            ratio: arr("compress_ratios")?,
            kv_src: arr("kv_source_layers")?,
            ix_src: arr("indexer.source_layers")?,
            cand_src: super::meta_u(set, "attention.indexer.candidate_source_layer")? as usize,
            cand_block: super::meta_u(set, "attention.indexer.candidate_block_size")? as usize,
        })
    }
    fn latest(v: &[usize], l: usize) -> Option<usize> {
        v.iter().copied().filter(|&s| s <= l).max()
    }
    fn cfg(&self, s: &Setup) -> Result<CompCfg, String> {
        let l = s.dump.layer;
        Ok(CompCfg {
            eps: s.cfg.eps,
            ratio: self.ratio[l],
            is_source: self.kv_src.contains(&l),
            is_index: self.ix_src.contains(&l),
            cand: if l == self.cand_src { CandRole::Make } else if self.ix_src.contains(&l) && l > self.cand_src { CandRole::Use } else { CandRole::None },
            topk: s.dump.num("topk").map_or_else(|| super::meta_u(&s.set, "attention.indexer.top_k").map(|v| v as usize), Ok)?,
            cand_blocks: s.dump.num("cand_blocks").map_or_else(|| super::meta_u(&s.set, "attention.indexer.candidate_top_k_blocks").map(|v| v as usize), Ok)?,
            cand_block: self.cand_block,
            freqs: s.cfg.freqs.clone(), // the layer's table: the compressor one for every ratio > 0
        })
    }
}

/// What a [`Setup`] with an attached compressor / indexer holds besides the layer.
pub struct Sparse {
    store: Arc<KvSource>,
    sel: Arc<Selection>,
    /// Source layers that run before the layer under test (layer order).
    helpers: Vec<Setup>,
    /// False for the helpers: the shared state is prepared once per call, by the layer under test.
    owner: bool,
    kv_source: usize,
    ix_source: usize,
    /// Compressed rows per candidate block (8).
    cand_block: usize,
    /// The step runs with the fast kernels (see [`set_fast`]).
    fast: std::cell::Cell<bool>,
}

fn attach_gpu(s: &mut Setup, roles: &Roles, store: &Arc<KvSource>, sel: &Arc<Selection>, helpers: Vec<Setup>, owner: bool) -> Result<(), String> {
    let l = s.dump.layer;
    let cfg = roles.cfg(s)?;
    let set = &s.set;
    let c = CompGpu::new(&cfg, store.clone(), sel.clone(), &mut |n: &str| match set.tensor(&format!("blk.{l}.{n}")) {
        None => Ok(None),
        Some(t) => Ok(Some(Tensor { fmt: t.ty.id(), bytes: set.read_tensor(t).map_err(|e| e.to_string())? })),
    })?;
    s.gpu.attach_comp(c)?;
    // the rows of the dump must not be used any more
    s.gpu.put_rows(Buf::Comp, 0, &vec![f32::NAN; s.dump.n_comp * ROW])?;
    s.comp = Some(Sparse {
        store: store.clone(),
        sel: sel.clone(),
        helpers,
        owner,
        kv_source: Roles::latest(&roles.kv_src, l).unwrap(),
        ix_source: Roles::latest(&roles.ix_src, l).unwrap(),
        cand_block: roles.cand_block,
        fast: false.into(),
    });
    Ok(())
}

/// Attach the compressor / indexer to a layer with ratio > 0 and set up the source layers it needs.
pub fn attach(s: &mut Setup, gguf: &Path, dump_dir: &Path) -> Result<(), String> {
    // window-only layers; and dumps made before the compressor was added, which have no compressor / indexer values: rows and lists of the dump, as before
    if s.dump.ratio == 0 || s.dump.num("topk").is_none() {
        return Ok(());
    }
    let roles = Roles::read(&s.set)?;
    let l = s.dump.layer;
    if roles.ratio[l] != s.dump.ratio {
        return Err(format!("layer {l}: the dump has ratio {}, the model {}", s.dump.ratio, roles.ratio[l]));
    }
    let (Some(src), Some(ix)) = (Roles::latest(&roles.kv_src, l), Roles::latest(&roles.ix_src, l)) else {
        return Err(format!("layer {l}: no source layer"));
    };
    let mut need = vec![src, ix];
    need.retain(|&h| h != l);
    need.dedup();
    let missing: Vec<usize> = need.iter().copied().filter(|h| !dump_dir.join(format!("L{h}")).join("meta.txt").exists()).collect();
    let reader = !roles.kv_src.contains(&l) && !roles.ix_src.contains(&l);
    if mutant() == 1 || !missing.is_empty() {
        if reader {
            return Ok(()); // rows and lists of the dump, as before
        }
        return Err(format!("layer {l} needs the dumps of layers {missing:?} next to its own (mutant 1 only works on reader layers)"));
    }
    let max_rows = s.dump.positions / s.dump.ratio;
    let store = KvSource::new(max_rows)?;
    let sel = Selection::new(max_rows.div_ceil(roles.cand_block))?;
    let mut helpers = Vec::new();
    for h in need {
        let mut hs = super::setup_alone(gguf, dump_dir, h)?;
        if hs.dump.meta.get("tokens") != s.dump.meta.get("tokens") {
            return Err(format!("the dumps of layers {l} and {h} are of different prompts"));
        }
        attach_gpu(&mut hs, &roles, &store, &sel, Vec::new(), false)?;
        helpers.push(hs);
    }
    attach_gpu(s, &roles, &store, &sel, helpers, true)
}

impl Sparse {
    pub fn helpers(&self) -> &[Setup] {
        &self.helpers
    }
    pub fn kv_source(&self) -> usize {
        self.kv_source
    }
    /// Source layers that run first.
    pub fn helper_layers(&self) -> Vec<usize> {
        self.helpers.iter().map(|h| h.dump.layer).collect()
    }
    fn setup_of<'a>(&'a self, own: &'a Setup, l: usize) -> &'a Setup {
        self.helpers.iter().find(|h| h.dump.layer == l).unwrap_or(own)
    }
}

/// The kernels of trunk.cu and of the fast step instead of the simple ones, for the layer and the source layers before it.
pub fn set_fast(s: &Setup, k: super::Kernels) -> Result<(), String> {
    let on = k != super::Kernels::Simple;
    s.gpu.set_fast(on, k == super::Kernels::Once)?;
    match &s.comp {
        None => Ok(()),
        Some(c) => {
            c.fast.set(on);
            c.helpers.iter().try_for_each(|h| set_fast(h, k))
        }
    }
}

/// Forget the state (start of a chain).
pub fn restart(s: &Setup) -> Result<(), String> {
    match &s.comp {
        Some(c) if c.owner => {
            c.store.reset()?;
            c.sel.reset()
        }
        _ => Ok(()),
    }
}

/// Reference state before position p0: compressed rows and keys of the groups completed before p0, the last compressor inputs,
/// NaN everywhere else.
pub fn fill_ref(s: &Setup, p0: usize) -> Result<(), String> {
    let Some(c) = s.comp.as_ref().filter(|c| c.owner) else {
        return Ok(());
    };
    let d = &c.setup_of(s, c.kv_source).dump;
    c.store.reset()?;
    c.sel.reset()?;
    let n = p0 / d.ratio;
    c.store.put_rows(0, &d.all("comp")?[..n * ROW])?;
    c.store.put_keys(0, &d.all("ik")?[..n * KEY])?;
    let ckr = d.all("ckr")?;
    let cgr = if d.ratio > 1 { Some(d.all("cgr")?) } else { None };
    for p in p0.saturating_sub(GRP_SLOTS)..p0 {
        c.store.put_group(p, &ckr[p * ROW..(p + 1) * ROW], cgr.as_ref().map_or(&[][..], |g| &g[p * ROW..(p + 1) * ROW]))?;
    }
    Ok(())
}

/// The new steps alone (no part A): rows p0 .. p0 + t of the source layers and of the layer itself on the given inputs, one
/// (x_attn, qr) pair per layer in that order, each t rows.
pub fn step_only(s: &Setup, p0: usize, t: usize, inputs: &[(Vec<f32>, Vec<f32>)]) -> Result<(), String> {
    let c = s.comp.as_ref().ok_or("no compressor / indexer attached")?;
    c.sel.reset()?;
    for (l, (x, q)) in c.helpers.iter().chain([s]).zip(inputs) {
        let g = l.gpu.comp().unwrap();
        g.poison_values()?;
        let dev = |v: &[f32]| ds_cuda::DevBuf::from_slice(v).map_err(|e| e.to_string());
        g.step(&dev(x)?, &dev(q)?, t, p0)?;
    }
    Ok(())
}

/// Called at the end of Setup::load_inputs: clear the values of the last call, then run the source layers for rows p0 .. p0 + t.
pub fn before_part_a(s: &Setup, p0: usize, t: usize) -> Result<(), String> {
    let Some(c) = &s.comp else {
        return Ok(());
    };
    s.gpu.comp().unwrap().poison_values()?;
    if !c.owner {
        return Ok(());
    }
    c.sel.reset()?;
    for h in &c.helpers {
        let nc = h.load_inputs(p0, t)?;
        h.gpu.part_a(t, p0, &nc)?;
    }
    Ok(())
}

/// The calls of a check: (first position, rows, start of a new chain). T = 2 with a compressor attached runs twice: pairs (0,1)
/// (2,3) .. and, after position 0 alone, (1,2) (3,4) ..: at ratio 2 only the second kind has a second row that must see the
/// compressed row its first row completes.
pub fn calls(s: &Setup, t: usize) -> Vec<(usize, usize, bool)> {
    let np = s.dump.positions;
    let starts: &[usize] = if s.comp.is_some() && t == 2 { &[0, 1] } else { &[0] };
    let mut v = Vec::new();
    for &st in starts {
        for p in 0..st {
            v.push((p, 1, p == 0));
        }
        let mut p = st;
        while p + t <= np {
            v.push((p, t, p == 0));
            p += t;
        }
        if t > 2 && p < np {
            v.push((p, np - p, p == 0)); // T = 2 reaches the last position in one of its two passes
        }
    }
    v
}

/// One position where the GPU chose other compressed rows than the reference.
#[derive(Clone, Debug)]
pub struct ChoiceDiff {
    pub pos: usize,
    /// (row, chosen by the reference, reference score, GPU score) of the rows only one of them chose
    pub rows: Vec<(usize, bool, f32, f32)>,
    /// reference score at the k-th place
    pub kth: f32,
    pub near_tie: bool,
    /// The GPU's list is well formed and as long as the reference's (every row lost has a row taken instead).
    pub one_for_one: bool,
    /// By the GPU's own scores the rows it took are at least as good as the ones it left.
    pub best_of_own: bool,
}

/// A position whose h_out misses the 1e-3 line or whose router picks differ, with what differs there from the reference.
#[derive(Clone, Debug)]
pub struct OverLimit {
    pub pos: usize,
    pub t: usize,
    /// relative L2 errors at this position: the layer's output, the attention's output, the router's scores
    pub h_out: f64,
    pub attn_out: f64,
    pub rscore: f64,
    /// values of the position's own FP8 window row / of the FP8 attention output that differ
    pub kv_values: usize,
    pub o_values: usize,
    /// earlier window rows in view (at most 127) that the GPU wrote differently (one FP8 step somewhere)
    pub window_rows: usize,
    pub same_picks: bool,
    /// same six experts in another order: the ones that moved (expert, reference biased score, GPU biased score)
    pub moved: Vec<(usize, f32, f32)>,
}

#[derive(Default)]
pub struct CompReport {
    pub over: Vec<OverLimit>,
    pub helpers: Vec<usize>,
    pub steps: Vec<StepErr>,
    /// Row lists compared / of these: chosen by score; and the ones that differ.
    pub lists: usize,
    pub scored: usize,
    pub diffs: Vec<ChoiceDiff>,
    /// Candidate block masks compared / different.
    pub masks: usize,
    pub mask_diffs: Vec<usize>,
    /// Rows of a call that had a compressed row completed by an earlier row of the same call.
    pub same_call: usize,
    /// Smallest gap between the k-th and the next reference score: (relative to the k-th, absolute, position).
    pub margin: Option<(f64, f64, usize)>,
    /// Whole history at the end of each chain: (name, rows that differ, rows, values that differ, values, max |d| / max |ref|).
    pub history: Vec<(String, usize, usize, usize, usize, f64)>,
    /// The values of compressed rows / keys that differ (the first 50 of each chain): (name, row, element, reference, GPU).
    pub steps_off: Vec<(String, usize, usize, f32, f32)>,
    /// The values of index queries that differ (the first 50 of each position): (position, element, reference, GPU).
    pub query_off: Vec<(usize, usize, f32, f32)>,
    /// The index layer whose queries and choice were compared.
    pub ix_source: usize,
}

impl CompReport {
    pub fn step(&self, name: &str) -> Option<&StepErr> {
        self.steps.iter().find(|s| s.name == name)
    }
    /// Positions whose choice differs by more than a near-tie.
    pub fn wrong_choices(&self) -> Vec<&ChoiceDiff> {
        self.diffs.iter().filter(|d| !d.near_tie).collect()
    }
    fn add(&mut self, name: &str, g: &[f32], r: &[f32]) {
        if !self.steps.iter().any(|s| s.name == name) {
            self.steps.push(StepErr { name: name.into(), ..Default::default() });
        }
        self.steps.iter_mut().find(|s| s.name == name).unwrap().add(g, r);
    }
    pub fn text(&self) -> String {
        let mut s = String::from("compressor / indexer (P4c): ");
        s += &if self.helpers.is_empty() { "the layer's own rows, keys and choice\n".to_string() } else { format!("source layers {:?} run first on the GPU in every call\n", self.helpers) };
        for e in &self.steps {
            s += &format!("{:<13} {:>7} {:>12.3e} {:>12.3e} {:>12.3e} {:>8}/{:<8} ({} rows)\n", e.name, e.total / e.n.max(1), e.max_rel(), e.mean_rel(), e.max_elem(), e.differ, e.total, e.n);
        }
        s += &format!("chosen compressed rows: {} of {} lists identical ({} of them chosen by score)", self.lists - self.diffs.len(), self.lists, self.scored);
        if let Some((rel, abs, p)) = self.margin {
            s += &format!("; smallest reference margin at the k-th place: {rel:.3e} relative, {abs:.3e} absolute (position {p})");
        }
        s += "\n";
        for d in &self.diffs {
            s += &format!("  position {}: {}; k-th reference score {:.6e}; (row, in reference, ref score, gpu score): {:?}\n", d.pos, if d.near_tie { "near-tie" } else { "DIFFERENT" }, d.kth, d.rows);
        }
        if self.masks > 0 {
            s += &format!("candidate blocks: {} of {} masks identical{}\n", self.masks - self.mask_diffs.len(), self.masks, if self.mask_diffs.is_empty() { String::new() } else { format!("; different at positions {:?}", self.mask_diffs) });
        }
        s += &format!("rows that needed a compressed row completed by an earlier row of the same call: {}\n", self.same_call);
        for o in &self.over {
            s += &format!(
                "{} at position {} (T = {}): {:.3e}; FP8 values that differ: own window row {}, attention output {}; earlier window rows in view that differ: {}; router picks {}; errors of attn_out {:.3e}, rscore {:.3e}{}\n",
                if o.h_out <= 1e-3 { "h_out within 1e-3 but other picks" } else { "h_out over 1e-3" },
                o.pos, o.t, o.h_out, o.kv_values, o.o_values, o.window_rows, if o.same_picks { "identical" } else { "DIFFERENT" }, o.attn_out, o.rscore,
                if o.moved.is_empty() { String::new() } else { format!("; same six, moved (expert, ref score+bias, gpu score+bias): {:?}", o.moved) }
            );
        }
        for h in &self.history {
            s += &format!("history {:<9} {} of {} rows differ, {} of {} values, max |d|/max {:.3e}\n", h.0, h.1, h.2, h.3, h.4, h.5);
        }
        for o in &self.steps_off {
            s += &format!("  {} row {}, element {}: reference {:e}, GPU {:e}\n", o.0, o.1, o.2, o.3, o.4);
        }
        s
    }
}

/// Reference scores of position `p` (None when the reference took all rows without scoring).
fn ref_scores(d: &Dump, p: usize) -> Result<Option<Vec<f32>>, String> {
    let Some(n) = d.num(&format!("score_n.{p}")) else {
        return Ok(None);
    };
    let off: usize = (0..p).filter_map(|q| d.num(&format!("score_n.{q}"))).sum();
    Ok(Some(d.all("score")?[off..off + n].to_vec()))
}

/// Compare what the call for rows p0 .. p0 + t computed with the dump.
pub fn check_call(s: &Setup, p0: usize, t: usize, rep: &mut CompReport) -> Result<(), String> {
    let Some(c) = &s.comp else {
        return Ok(());
    };
    let own = s.gpu.comp().unwrap();
    let (r, d) = (s.dump.ratio, &s.dump);
    if rep.helpers.is_empty() {
        rep.helpers = c.helper_layers();
    }
    for i in 0..t {
        let p = p0 + i;
        if own.is_source() {
            rep.add("ckr", &own.read(CompVal::Ckr, i, ROW)?, &d.all("ckr")?[p * ROW..(p + 1) * ROW]);
            if r > 1 {
                rep.add("cgr", &own.read(CompVal::Cgr, i, ROW)?, &d.all("cgr")?[p * ROW..(p + 1) * ROW]);
            }
            if (p + 1) % r == 0 {
                let g = p / r;
                rep.add("latent", &own.read(CompVal::Lat, i, ROW)?, &d.all("lat")?[g * ROW..(g + 1) * ROW]);
            }
        }
        if (p0..p).any(|q| q % r == r - 1) {
            rep.same_call += 1;
        }
        // the scores of the index source whose choice this layer uses
        let ix = c.setup_of(s, c.ix_source);
        let refs = ref_scores(&ix.dump, p)?;
        let ixc = ix.gpu.comp().unwrap();
        if refs.is_some() != ixc.needs_scores(p) {
            return Err(format!("position {p}: the reference {} scores, the GPU rule says otherwise", if refs.is_some() { "used" } else { "did not need" }));
        }
        let gs = match &refs {
            Some(_) => ixc.scores(i, p, c.fast.get())?,
            None => Vec::new(),
        };
        rep.ix_source = c.ix_source;
        let k = (0..p).filter(|q| ix.dump.meta.contains_key(&format!("score_n.{q}"))).count(); // record number
        let nq = IX_HEADS * KEY;
        let known = rep.query_off.len();
        let query = match &refs {
            Some(_) => ixc.read(CompVal::Iq, i, nq)?,
            None => Vec::new(),
        };
        if refs.is_some() {
            let r = &ix.dump.all("iq")?[k * nq..(k + 1) * nq];
            rep.query_off.extend(query.iter().zip(r).enumerate().filter(|(_, (x, y))| x != y).take(50).map(|(e, (x, y))| (p, e, *y, *x)));
        }
        if let (Some(v), true) = (&refs, own.is_index()) {
            rep.add("ix_query", &query, &d.all("iq")?[k * nq..(k + 1) * nq]);
            rep.add("ix_weights", &own.read(CompVal::Iw, i, IX_HEADS)?, &d.all("iw")?[k * IX_HEADS..(k + 1) * IX_HEADS]);
            // rows outside the candidate blocks are -inf on both sides: compare that pattern exactly, then the finite values
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (x, y) in gs.iter().zip(v) {
                match (*x == f32::NEG_INFINITY, *y == f32::NEG_INFINITY) {
                    (true, true) => continue,
                    (false, false) => a.push(*x),
                    _ => a.push(f32::NAN), // masked on one side only: never a small error
                }
                b.push(if y.is_finite() { *y } else { 0.0 });
            }
            // a value of the query that took another step moves all scores of the position
            rep.add(if rep.query_off.len() > known { "score, q off" } else { "score" }, &a, &b);
            if ixc.cand_in_force(p) {
                let nb = v.len().div_ceil(c.cand_block);
                let mut want = vec![0u8; nb];
                d.list(&format!("cand.{p}")).ok_or_else(|| format!("position {p}: no candidate blocks in the dump"))?.iter().for_each(|&b| want[b as usize] = 1);
                rep.masks += 1;
                if c.sel.cand(i, nb)? != want {
                    rep.mask_diffs.push(p);
                }
            } else if d.meta.contains_key(&format!("cand.{p}")) {
                return Err(format!("position {p}: the reference had candidate blocks, the GPU rule says none"));
            }
        }
        // the choice itself: the same rows in the same (increasing) order
        let (got, want) = (c.sel.rows(i)?, &d.comp_rows[p]);
        rep.lists += 1;
        rep.scored += refs.is_some() as usize;
        let kth = refs.as_ref().map(|v| {
            let mut o: Vec<f32> = v.iter().copied().filter(|x| *x > f32::NEG_INFINITY).collect();
            o.sort_by(|a, b| b.partial_cmp(a).unwrap());
            (o.get(want.len().max(1) - 1).copied().unwrap_or(0.0), o.get(want.len()).copied())
        });
        if let Some((k, Some(next))) = kth {
            let m = ((k as f64 - next as f64) / (k as f64).abs().max(1e-30), k as f64 - next as f64, p);
            if rep.margin.map_or(true, |o| m.0 < o.0) {
                rep.margin = Some(m);
            }
        }
        if &got != want {
            let kv = kth.map_or(0.0, |k| k.0);
            let mut rows = Vec::new();
            for &x in want.iter().chain(&got) {
                let (iw, ig) = (want.contains(&x), got.contains(&x));
                if iw != ig {
                    let at = |v: &[f32]| v.get(x as usize).copied().unwrap_or(f32::NAN);
                    rows.push((x as usize, iw, refs.as_deref().map_or(f32::NAN, at), at(&gs)));
                }
            }
            let near = is_near_tie(want, &got, refs.as_deref().unwrap_or(&[]), kv);
            let one_for_one = got.len() == want.len() && got.windows(2).all(|w| w[0] < w[1]);
            let of = |lost: bool| rows.iter().filter(move |r| r.1 == lost).map(|r| r.3);
            let best_of_own = of(false).fold(f32::INFINITY, f32::min) >= of(true).fold(f32::NEG_INFINITY, f32::max);
            rep.diffs.push(ChoiceDiff { pos: p, rows, kth: kv, near_tie: near, one_for_one, best_of_own });
        }
    }
    Ok(())
}

/// For the rows of a call with per-step values whose h_out error is above 1e-3 or whose picks differ: what differs there (called
/// after the steps were compared, so the last t errors of every step belong to this call).
pub fn check_over(s: &Setup, p0: usize, t: usize, steps: &[StepErr], picks: &[[usize; 6]], rep: &mut CompReport) -> Result<(), String> {
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    for i in 0..t {
        let p = p0 + i;
        let err = |name: &str| {
            let v = &steps.iter().find(|s| s.name == name).unwrap().rel;
            v[v.len() - t + i]
        };
        let want: Vec<usize> = s.dump.rec("picks", p, 6)?.iter().map(|&v| v as usize).collect();
        let same_picks = want == picks[i];
        if err("h_out") <= 1e-3 && same_picks {
            continue;
        }
        let mut moved = Vec::new();
        if !same_picks && want.iter().all(|e| picks[i].contains(e)) {
            let tns = s.set.require_tensor(&format!("blk.{}.exp_probs_b.bias", s.dump.layer)).map_err(|e| e.to_string())?;
            let bias: Vec<f32> = s.set.read_tensor(tns).map_err(|e| e.to_string())?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let rs = s.dump.rec("rscore", p, 384)?;
            let mut gs = vec![0.0f32; t * 384];
            s.gpu.download(Buf::Score, &mut gs)?;
            moved.extend((0..6).filter(|&k| want[k] != picks[i][k]).map(|k| want[k]).map(|e| (e, rs[e] + bias[e], gs[i * 384 + e] + bias[e])));
        }
        let win = s.gpu.rows(Buf::Win, p + 1)?;
        let mut o = vec![0.0f32; t * 32768];
        s.gpu.download(Buf::O, &mut o)?;
        let r = s.dump.all("win")?;
        let bad = |q: usize| differ(&win[q * ROW..(q + 1) * ROW], &r[q * ROW..(q + 1) * ROW]);
        rep.over.push(OverLimit {
            pos: p,
            t,
            h_out: err("h_out"),
            attn_out: err("attn_out"),
            rscore: err("rscore"),
            kv_values: bad(p),
            o_values: differ(&o[i * 32768..(i + 1) * 32768], &s.dump.rec("o", p, 32768)?),
            window_rows: (p.saturating_sub(127)..p).filter(|&q| bad(q) > 0).count(),
            same_picks,
            moved,
        });
    }
    Ok(())
}

/// At the end of a chain (`n` positions done): everything the GPU kept against the reference.
pub fn check_history(s: &Setup, n: usize, rep: &mut CompReport) -> Result<(), String> {
    let Some(c) = &s.comp else {
        return Ok(());
    };
    let mut one = |name: &str, g: &[f32], r: &[f32], w: usize| {
        if name != "window" {
            let off = g.iter().zip(r).enumerate().filter(|(_, (x, y))| x != y).take(50);
            rep.steps_off.extend(off.map(|(i, (x, y))| (name.to_string(), i / w, i % w, *y, *x)));
        }
        let (mut rows, mut vals, mut md, mut mr) = (0, 0, 0.0f64, 0.0f64);
        for (a, b) in g.chunks(w).zip(r.chunks(w)) {
            let k = a.iter().zip(b).filter(|(x, y)| x != y).count();
            rows += (k > 0) as usize;
            vals += k;
            for (x, y) in a.iter().zip(b) {
                md = super::nan_max(md, (*x as f64 - *y as f64).abs());
                mr = mr.max((*y as f64).abs());
            }
        }
        rep.history.push((name.into(), rows, g.len() / w, vals, g.len(), md / mr.max(1e-30)));
    };
    let win = s.gpu.rows(Buf::Win, n)?;
    if kv_mode() == KvMode::Chain {
        one("window", &win, &s.dump.all("win")?[..n * ROW], ROW);
        let g = n / s.dump.ratio;
        one("rows", &c.store.rows(g)?, &s.dump.all("comp")?[..g * ROW], ROW);
        one("keys", &c.store.keys(g)?, &c.setup_of(s, c.kv_source).dump.all("ik")?[..g * KEY], KEY);
    }
    Ok(())
}

/// Bits of everything the step wrote (repeat test).
pub fn snapshot(s: &Setup, p0: usize, t: usize) -> Result<Vec<Vec<u8>>, String> {
    let Some(c) = &s.comp else {
        return Ok(Vec::new());
    };
    let bits = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let own = s.gpu.comp().unwrap();
    let mut out = Vec::new();
    for i in 0..t {
        let p = p0 + i;
        for (v, n, on) in [
            (CompVal::Ckr, ROW, own.is_source()),
            (CompVal::Cgr, ROW, own.is_source()),
            (CompVal::Lat, ROW, own.is_source()),
            (CompVal::Iq, IX_HEADS * KEY, own.is_index()),
            (CompVal::Iw, IX_HEADS, own.is_index()),
        ] {
            if on {
                out.push(bits(&own.read(v, i, n)?));
            }
        }
        if own.is_index() && own.needs_scores(p) {
            out.push(bits(&own.scores(i, p, c.fast.get())?));
        }
        out.push(c.sel.rows(i)?.iter().flat_map(|v| v.to_le_bytes()).collect());
        out.push(c.sel.cand(i, ((p + 1) / s.dump.ratio).div_ceil(c.cand_block))?);
    }
    let g = (p0 + t) / s.dump.ratio;
    out.push(bits(&c.store.rows(g)?));
    out.push(bits(&c.store.keys(g)?));
    Ok(out)
}
