//! The conversation store: a prefix tree of blocks (256 units each by default) with KV segments and
//! restore points, shared by every conversation with the same prefix. Blocks are content-addressed
//! (key = hash(parent key, units)) and a hit is always confirmed by comparing the units.

use crate::key::{Hasher128, Key128};
use crate::page::{Blob, KvPage, PageCodec};
use crate::persist::Writer;
use crate::unit::{chain_key, lcp, Unit};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

pub type NodeId = u32;
pub const ROOT: NodeId = 0;
pub const UNIT_BYTES: u64 = 24;
pub type SeatId = usize;

#[derive(Debug, Clone, PartialEq)]
pub enum StateError {
    NoSeat,
    BadSeat,
    NotBusy,
    BadPage,
    BadPoint,
    MidSpan,
    SideFull,
    SideRows,
    SideOrder,
    SideUnknown,
    AlreadyStaged,
    Io(String),
    /// the plan was made before nodes it names were removed or replaced: plan again
    StalePlan,
}
impl std::fmt::Display for StateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}
impl std::error::Error for StateError {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PointKind {
    /// main-valid: rings of layers 0-20 + compressor partials
    M,
    /// full: M + worker rings + draft rings (also usable as an M point)
    F,
}

#[derive(Clone, Debug)]
pub struct PointPolicy {
    /// The newest `recent_span` positions keep one M point every `recent_stride`; older M points are
    /// thinned to one every `old_stride`. F points are never thinned.
    pub recent_span: usize,
    pub recent_stride: usize,
    pub old_stride: usize,
    pub thin: bool,
}
impl PointPolicy {
    /// Every 256 in the newest 8K, every 2,048 before.
    pub fn design() -> Self {
        PointPolicy { recent_span: 8192, recent_stride: 256, old_stride: 2048, thin: true }
    }
    pub fn uniform(stride: usize) -> Self {
        PointPolicy { recent_span: 0, recent_stride: stride, old_stride: stride, thin: false }
    }
    /// Should the engine capture an M point at `pos` while its tail is at `tail`?
    pub fn wants_point(&self, pos: usize, tail: usize) -> bool {
        if tail.saturating_sub(pos) <= self.recent_span {
            pos % self.recent_stride == 0
        } else {
            pos % self.old_stride == 0
        }
    }
}

#[derive(Clone, Debug)]
pub struct CostModel {
    /// cost of one row that runs layers 0-20 only, relative to a full row
    pub main_frac: f64,
    /// rows at the end of the prompt that must run all layers after an M restore
    pub tail_rows: usize,
}
impl Default for CostModel {
    fn default() -> Self {
        CostModel { main_frac: 0.55, tail_rows: 2816 }
    }
}

#[derive(Clone, Debug)]
pub struct Identity {
    pub engine_version: String,
    pub tensor_table: Key128,
    pub settings: Key128,
}
impl Identity {
    pub fn key(&self) -> Key128 {
        let mut h = Hasher128::new(Key128(0x4944, 0x454e_5449));
        h.write_bytes(self.engine_version.as_bytes());
        h.write_key(self.tensor_table);
        h.write_key(self.settings);
        h.finish()
    }
}

#[derive(Clone)]
pub struct StoreConfig {
    pub block: usize,
    pub points: PointPolicy,
    pub cost: CostModel,
    /// cap on the bytes held in memory (pages + points + units)
    pub max_bytes: u64,
    /// cap on the bytes persisted (0 = unlimited); same eviction as `max_bytes`
    pub disk_max_bytes: u64,
    pub seats: usize,
    /// seat eviction score = rows / (1 + age_ticks / seat_age_scale); the lowest is evicted
    pub seat_age_scale: f64,
    pub side_rows: usize,
    pub side_windows: usize,
    pub identity: Identity,
    pub dir: Option<PathBuf>,
    pub flush_idle_s: f64,
    pub flush_on_commit: bool,
    pub max_age_s: f64,
    pub delete_stale: bool,
}
impl Default for StoreConfig {
    fn default() -> Self {
        StoreConfig {
            block: 256,
            points: PointPolicy::design(),
            cost: CostModel::default(),
            max_bytes: 8 << 30,
            disk_max_bytes: 8 << 30,
            seats: 2,
            seat_age_scale: 8.0,
            side_rows: 16,
            side_windows: 2,
            identity: Identity { engine_version: "ds-rs-test".into(), tensor_table: Key128(1, 2), settings: Key128(3, 4) },
            dir: None,
            flush_idle_s: 5.0,
            flush_on_commit: true,
            max_age_s: 7.0 * 86400.0,
            delete_stale: true,
        }
    }
}

#[derive(Clone)]
pub struct Seg {
    pub from: usize,
    pub to: usize,
    pub page: Arc<dyn KvPage>,
}
#[derive(Clone)]
pub struct Point {
    pub kind: PointKind,
    pub page: Arc<dyn Blob>,
}

pub struct Node {
    pub parent: Option<NodeId>,
    pub key: Key128,
    pub start: usize,
    pub units: Vec<Unit>,
    pub children: Vec<NodeId>,
    pub segs: Vec<Seg>,
    /// key = offset (units) from the node start at which the state is taken (1..=len)
    pub points: BTreeMap<usize, Point>,
    pub refs: u32,
    pub last_used: u64,
    pub wall: u64,
    pub disk_bytes: u64,
    /// never reused (node ids are): a plan names (id, uid) pairs and is refused if one no longer matches
    pub uid: u64,
}
impl Node {
    pub fn len(&self) -> usize {
        self.units.len()
    }
    pub fn bytes(&self) -> u64 {
        self.units.len() as u64 * UNIT_BYTES
            + self.segs.iter().map(|s| s.page.bytes() as u64).sum::<u64>()
            + self.points.values().map(|p| p.page.bytes() as u64).sum::<u64>()
    }
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub requests: u64,
    pub prompt_rows: u64,
    pub matched_rows: u64,
    pub reread_rows: u64,
    pub evicted_nodes: u64,
    pub seat_evictions: u64,
    pub side_committed: u64,
    pub side_discarded: u64,
    pub loaded_nodes: u64,
    pub skipped_corrupt: u64,
    pub skipped_identity: u64,
    pub skipped_orphan: u64,
    pub tmp_removed: u64,
    pub expired: u64,
    pub points_thinned: u64,
    /// bytes queued to the writer (write amplification: compare with the live disk size)
    pub disk_written: u64,
    pub files_written: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RestoreKind {
    Root,
    M,
    F,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiffCause {
    /// nothing in the store shares the first unit
    NoMatch,
    /// the prompt continues a stored conversation at its end
    Append,
    /// the prompt is a prefix of what is stored (or identical)
    Prefix,
    /// a token differs
    EditToken,
    /// a picture starts here that differs (different key) or a picture is where a token was
    PictureStart,
    /// inside a picture span: backed up to the span start
    PictureInside,
}

#[derive(Clone, Debug)]
pub struct Restore {
    pub kind: RestoreKind,
    pub pos: usize,
    pub page: Option<Arc<dyn Blob>>,
}

#[derive(Clone, Debug)]
pub struct Resume {
    pub n: usize,
    /// longest stored prefix, backed up to a picture-span start where needed
    pub match_len: usize,
    /// before the span back-up
    pub raw_match: usize,
    pub cause: DiffCause,
    pub restore: Restore,
    /// rows to compute again: n - restore.pos
    pub reread: usize,
    pub cost: f64,
    pub(crate) path: Vec<NodeId>,
    pub(crate) path_uids: Vec<u64>,
    pub(crate) last_matched: usize,
}

/// One run of KV rows handed back for a resumed prefix.
pub struct KvRun {
    pub from: usize,
    pub to: usize,
    pub page: Arc<dyn KvPage>,
}

pub struct Store {
    pub cfg: StoreConfig,
    pub(crate) nodes: Vec<Option<Node>>,
    pub(crate) free: Vec<NodeId>,
    pub(crate) by_key: HashMap<Key128, NodeId>,
    #[allow(dead_code)]
    pub(crate) root_key: Key128,
    pub(crate) tick: u64,
    pub(crate) ram_bytes: u64,
    pub(crate) disk_bytes: u64,
    pub(crate) seats: Vec<Option<crate::seats::SeatSlot>>,
    pub(crate) dirty: BTreeSet<NodeId>,
    pub(crate) writer: Option<Writer>,
    #[allow(dead_code)]
    pub(crate) codec: Arc<dyn PageCodec>,
    pub stats: Stats,
    pub(crate) last_activity: f64,
    pub(crate) uid_counter: u64,
    pub(crate) side_counter: u64,
}

/// How far a match that ends where the prompt's next unit is `new_next` and the stored next unit is
/// `stored_next` must be pulled back so that it does not end inside a picture span.
fn back_of(new_next: Option<Unit>, stored_next: Option<Unit>) -> usize {
    match (new_next, stored_next) {
        (Some(Unit::Pic { idx, .. }), _) if idx > 0 => idx as usize,
        (_, Some(Unit::Pic { idx, .. })) if idx > 0 => idx as usize,
        _ => 0,
    }
}

fn slice_segs(segs: &[Seg], upto: usize) -> Vec<Seg> {
    let mut out = Vec::new();
    for s in segs {
        if s.from >= upto {
            break;
        }
        if s.to <= upto {
            out.push(s.clone());
        } else {
            out.push(Seg { from: s.from, to: upto, page: s.page.slice(0, upto - s.from) });
        }
    }
    out
}

fn slice_page(page: &Arc<dyn KvPage>, a: usize, b: usize, total: usize) -> Arc<dyn KvPage> {
    if a == 0 && b == total {
        page.clone()
    } else {
        page.slice(a, b)
    }
}

pub struct NewPoint {
    /// absolute position (number of units processed)
    pub pos: usize,
    pub kind: PointKind,
    pub page: Arc<dyn Blob>,
}

pub struct RowsCommit<'a> {
    /// the units of the rows just computed, starting at the seat's committed position
    pub units: &'a [Unit],
    /// KV rows for exactly these units
    pub page: Arc<dyn KvPage>,
    pub points: Vec<NewPoint>,
}

impl Store {
    /// A store whose pages are the fake pages of `page::fake` (tests, simulator).
    pub fn new(cfg: StoreConfig) -> Store {
        Store::with_codec(cfg, Arc::new(crate::page::fake::FakeCodec))
    }

    pub fn with_codec(cfg: StoreConfig, codec: Arc<dyn PageCodec>) -> Store {
        let root_key = Hasher128::new(cfg.identity.key()).finish();
        let root = Node {
            parent: None,
            key: root_key,
            start: 0,
            units: Vec::new(),
            children: Vec::new(),
            segs: Vec::new(),
            points: BTreeMap::new(),
            refs: 0,
            last_used: 0,
            wall: 0,
            disk_bytes: 0,
            uid: 0,
        };
        let mut by_key = HashMap::new();
        by_key.insert(root_key, ROOT);
        let seats = (0..cfg.seats).map(|_| None).collect();
        Store {
            cfg,
            nodes: vec![Some(root)],
            free: Vec::new(),
            by_key,
            root_key,
            tick: 0,
            ram_bytes: 0,
            disk_bytes: 0,
            seats,
            dirty: BTreeSet::new(),
            writer: None,
            codec,
            stats: Stats::default(),
            last_activity: 0.0,
            uid_counter: 0,
            side_counter: 0,
        }
    }

    pub(crate) fn n(&self, id: NodeId) -> &Node {
        self.nodes[id as usize].as_ref().expect("live node")
    }
    pub(crate) fn nm(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id as usize].as_mut().expect("live node")
    }
    pub(crate) fn is_full(&self, id: NodeId) -> bool {
        id == ROOT || self.n(id).units.len() == self.cfg.block
    }

    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count() - 1
    }
    pub fn ram_bytes(&self) -> u64 {
        self.ram_bytes
    }
    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }
    pub fn point_count(&self) -> usize {
        self.nodes.iter().flatten().map(|n| n.points.len()).sum()
    }

    /// All restore points on the matched path of `units` (test and diagnostics helper): (pos, kind).
    pub fn points_on_path(&self, units: &[Unit]) -> Vec<(usize, PointKind)> {
        let (path, last, _) = self.locate(units);
        let mut v = Vec::new();
        for (i, &id) in path.iter().enumerate() {
            let nd = self.n(id);
            let lim = if i + 1 == path.len() { last } else { nd.len() };
            for (&off, p) in nd.points.range(..=lim) {
                v.push((nd.start + off, p.kind));
            }
        }
        v
    }

    /// Walk the tree along `units`. Returns (nodes from the root exclusive, units matched inside the last
    /// node, the stored unit at the first mismatch if any). At the last step the child that leaves the
    /// longest match after the picture-span back-up wins (ties: the longer raw match).
    pub(crate) fn locate(&self, units: &[Unit]) -> (Vec<NodeId>, usize, Option<Unit>) {
        let b = self.cfg.block;
        let n = units.len();
        let mut cur = ROOT;
        let mut pos = 0usize;
        let mut path: Vec<NodeId> = Vec::new();
        let mut last = 0usize;
        loop {
            if pos < n && pos + b <= n {
                let k = chain_key(self.n(cur).key, &units[pos..pos + b]);
                if let Some(&id) = self.by_key.get(&k) {
                    let nd = self.n(id);
                    if nd.parent == Some(cur) && nd.units == units[pos..pos + b] {
                        path.push(id);
                        cur = id;
                        pos += b;
                        last = b;
                        continue;
                    }
                }
            }
            break;
        }
        let mut best: Option<(usize, usize, NodeId, usize)> = None; // (adjusted, raw, child, l)
        let mut stored_next: Option<Unit> = None;
        for &c in &self.n(cur).children {
            let cn = self.n(c);
            let l = if pos < n { lcp(&cn.units, &units[pos..]) } else { 0 };
            if l == 0 && pos < n {
                continue;
            }
            let raw = pos + l;
            let back = back_of(units.get(raw).copied(), cn.units.get(l).copied());
            let adj = raw.saturating_sub(back);
            if best.map_or(true, |(ba, br, _, _)| (adj, raw) > (ba, br)) {
                best = Some((adj, raw, c, l));
            }
        }
        match best {
            Some((_, _, c, l)) => {
                if l > 0 {
                    path.push(c);
                    last = l;
                }
                stored_next = self.n(c).units.get(l).copied();
            }
            None => {
                if let Some(&c) = self.n(cur).children.first() {
                    stored_next = Some(self.n(c).units[0]);
                }
            }
        }
        (path, last, stored_next)
    }

    fn matched_total(&self, path: &[NodeId], last: usize) -> usize {
        match path.last() {
            None => 0,
            Some(&id) => self.n(id).start + last,
        }
    }

    /// The resume rule. Read-only.
    pub fn plan(&self, units: &[Unit]) -> Resume {
        let n = units.len();
        let (path, last, stored_next) = self.locate(units);
        let raw = self.matched_total(&path, last);
        let mut m = raw;
        let mut cause = if raw == 0 {
            DiffCause::NoMatch
        } else if raw == n {
            DiffCause::Prefix
        } else if stored_next.is_none() {
            DiffCause::Append
        } else {
            DiffCause::EditToken
        };
        let new_next = units.get(raw).copied();
        let back = back_of(new_next, stored_next);
        if back > 0 {
            m = raw.saturating_sub(back);
            cause = DiffCause::PictureInside;
        } else if cause == DiffCause::EditToken || cause == DiffCause::NoMatch {
            if matches!(new_next, Some(Unit::Pic { .. })) || matches!(stored_next, Some(Unit::Pic { .. })) {
                cause = DiffCause::PictureStart;
            }
        }
        let lim = m.min(n.saturating_sub(1));
        let t = self.cfg.cost.tail_rows;
        let lim_m = lim.min(n.saturating_sub(t));
        let cost_f = |p: usize| (n - p) as f64;
        let cost_m = |q: usize| n.saturating_sub(t).saturating_sub(q) as f64 * self.cfg.cost.main_frac + t.min(n - q) as f64;
        // candidates: (cost, pos, rank, restore); rank breaks ties: F > M > Root
        let mut cand: Vec<(f64, usize, u8, Restore)> = vec![(cost_m(0), 0, 0, Restore { kind: RestoreKind::Root, pos: 0, page: None })];
        if let Some((pos, kind, page)) = self.best_point(&path, last, lim_m, false, units) {
            let k = if kind == PointKind::F { RestoreKind::F } else { RestoreKind::M };
            cand.push((cost_m(pos), pos, 1, Restore { kind: k, pos, page: Some(page) }));
        }
        if let Some((pos, _k, page)) = self.best_point(&path, last, lim, true, units) {
            cand.push((cost_f(pos), pos, 2, Restore { kind: RestoreKind::F, pos, page: Some(page) }));
        }
        let mut best = 0usize;
        for i in 1..cand.len() {
            let (c, p, k) = (cand[i].0, cand[i].1, cand[i].2);
            let (bc, bp, bk) = (cand[best].0, cand[best].1, cand[best].2);
            if c < bc - 1e-9 || ((c - bc).abs() <= 1e-9 && (p > bp || (p == bp && k > bk))) {
                best = i;
            }
        }
        let (cost, _, _, restore) = cand.swap_remove(best);
        Resume { n, match_len: m, raw_match: raw, cause, reread: n - restore.pos, cost, restore, path_uids: path.iter().map(|&i| self.n(i).uid).collect(), path, last_matched: last }
    }

    /// Latest usable point at absolute position <= lim on the matched path. `f_only`: F points only.
    fn best_point(&self, path: &[NodeId], last: usize, lim: usize, f_only: bool, units: &[Unit]) -> Option<(usize, PointKind, Arc<dyn Blob>)> {
        if lim == 0 {
            return None;
        }
        for (i, &id) in path.iter().enumerate().rev() {
            let nd = self.n(id);
            if nd.start >= lim {
                continue;
            }
            let covered = if i + 1 == path.len() { last } else { nd.len() };
            let maxoff = covered.min(lim - nd.start);
            for (&off, p) in nd.points.range(..=maxoff).rev() {
                if off == 0 || (f_only && p.kind != PointKind::F) {
                    continue;
                }
                // a state taken at the end of a cut-short picture span is no start for a prompt that
                // continues the span
                if matches!(units.get(nd.start + off), Some(Unit::Pic { idx, .. }) if *idx > 0) {
                    continue;
                }
                return Some((nd.start + off, p.kind, p.page.clone()));
            }
        }
        None
    }

    /// In how many ways do stored conversations go on behind the beginning that a prompt shares with them ([`Resume::raw_match`])? The prompt itself goes on in another one.
    pub fn ways(&self, r: &Resume) -> usize {
        let Some(&id) = r.path.last().filter(|_| self.plan_is_current(r)) else { return 0 };
        let (nd, at) = (self.n(id), r.last_matched);
        let beside = nd.parent.map_or(&[][..], |p| &self.n(p).children[..]).iter().map(|&c| &self.n(c).units).filter(|u| u.len() > at && u[..at] == nd.units[..at]).map(|u| u[at]);
        let behind = nd.children.iter().filter(|_| at == nd.len()).map(|&c| self.n(c).units[0]);
        let mut next: Vec<Unit> = Vec::new();
        for u in beside.chain(behind) {
            if !next.contains(&u) {
                next.push(u);
            }
        }
        next.len()
    }

    /// Are all nodes the plan names still the same nodes? (ids are recycled, uids are not)
    pub fn plan_is_current(&self, r: &Resume) -> bool {
        r.path.len() == r.path_uids.len()
            && r.path.iter().zip(&r.path_uids).all(|(&id, &uid)| self.nodes.get(id as usize).and_then(|n| n.as_ref()).map_or(false, |n| n.uid == uid))
    }

    /// KV runs covering positions [0, upto) of the resumed prefix, in order. Call it after `open_seat`
    /// (which pins the path); on a plan that is no longer current it returns nothing.
    pub fn kv_for(&self, r: &Resume, upto: usize) -> Vec<KvRun> {
        if !self.plan_is_current(r) {
            return Vec::new();
        }
        let upto = upto.min(r.match_len);
        let mut out = Vec::new();
        for (i, &id) in r.path.iter().enumerate() {
            let nd = self.n(id);
            if nd.start >= upto {
                break;
            }
            let covered = if i + 1 == r.path.len() { r.last_matched } else { nd.len() };
            for s in &nd.segs {
                let a = s.from;
                let b = s.to.min(covered).min(upto - nd.start);
                if a >= b {
                    continue;
                }
                let page = if b == s.to { s.page.clone() } else { s.page.slice(0, b - a) };
                out.push(KvRun { from: nd.start + a, to: nd.start + b, page });
            }
        }
        out
    }

    pub(crate) fn touch_path(&mut self, path: &[NodeId], now: f64) {
        self.tick += 1;
        let t = self.tick;
        for &id in path {
            let nd = self.nm(id);
            nd.last_used = t;
            nd.wall = now as u64;
        }
    }

    // ---- node creation and removal ----

    /// Create (or find) the child of `parent` with exactly `units`. Points are merged into an existing node.
    pub(crate) fn insert_node(&mut self, parent: NodeId, units: Vec<Unit>, segs: Vec<Seg>, points: BTreeMap<usize, Point>, now: f64) -> NodeId {
        let key = chain_key(self.n(parent).key, &units);
        if let Some(&id) = self.by_key.get(&key) {
            if self.n(id).parent == Some(parent) && self.n(id).units == units {
                for (off, p) in points {
                    if self.merge_point(id, off, p.clone()) {
                        self.sync_siblings(id, off, &p);
                    }
                }
                return id;
            }
        }
        let start = self.n(parent).start + self.n(parent).len();
        let node = Node {
            parent: Some(parent),
            key,
            start,
            units,
            children: Vec::new(),
            segs,
            points,
            refs: 0,
            last_used: self.tick,
            wall: now as u64,
            disk_bytes: 0,
            uid: {
                self.uid_counter += 1;
                self.uid_counter
            },
        };
        self.ram_bytes += node.bytes();
        let id = if let Some(f) = self.free.pop() {
            self.nodes[f as usize] = Some(node);
            f
        } else {
            self.nodes.push(Some(node));
            (self.nodes.len() - 1) as NodeId
        };
        self.nm(parent).children.push(id);
        self.by_key.insert(key, id);
        self.dirty.insert(id);
        let sibs: Vec<NodeId> = self.n(parent).children.iter().copied().filter(|&s| s != id).collect();
        // states of siblings that cover units this node shares with them are valid here too
        for &s in &sibs {
            let l = lcp(&self.n(s).units, &self.n(id).units);
            let pts: Vec<(usize, Point)> = self.n(s).points.range(..=l).map(|(a, b)| (*a, b.clone())).collect();
            for (off, p) in pts {
                self.merge_point(id, off, p);
            }
        }
        // partial siblings that are a strict prefix of this node and unused are dominated
        for s in sibs {
            self.gc_if_dominated(s);
        }
        id
    }

    fn add_point_raw(&mut self, id: NodeId, off: usize, p: Point) {
        self.ram_bytes += p.page.bytes() as u64;
        self.nm(id).points.insert(off, p);
    }

    /// Put a point on a node unless a point of equal or higher rank is already there (F beats M).
    /// Returns true if the node changed.
    fn merge_point(&mut self, id: NodeId, off: usize, p: Point) -> bool {
        let put = match self.n(id).points.get(&off).map(|e| e.kind) {
            None => true,
            Some(PointKind::M) => p.kind == PointKind::F,
            Some(PointKind::F) => false,
        };
        if put {
            if let Some(old) = self.n(id).points.get(&off) {
                self.ram_bytes -= old.page.bytes() as u64;
            }
            self.add_point_raw(id, off, p);
            self.dirty.insert(id);
        }
        put
    }

    /// A state taken after `off` units of a block is valid for every sibling block that starts with the
    /// same `off` units (they hold their own copy of those rows).
    fn sync_siblings(&mut self, id: NodeId, off: usize, p: &Point) {
        let parent = match self.n(id).parent {
            Some(p) => p,
            None => return,
        };
        let sibs: Vec<NodeId> = self.n(parent).children.iter().copied().filter(|&s| s != id).collect();
        for s in sibs {
            if lcp(&self.n(s).units, &self.n(id).units) >= off {
                self.merge_point(s, off, p.clone());
            }
        }
    }

    /// Remove a partial leaf with no seat that is a prefix of a sibling; its points move to the sibling.
    pub(crate) fn gc_if_dominated(&mut self, id: NodeId) {
        if id == ROOT || self.nodes.get(id as usize).map_or(true, |n| n.is_none()) {
            return;
        }
        let nd = self.n(id);
        if nd.refs > 0 || !nd.children.is_empty() || nd.units.len() >= self.cfg.block {
            return;
        }
        let parent = nd.parent.unwrap();
        let mut dom: Option<NodeId> = None;
        for &s in &self.n(parent).children {
            if s != id {
                let sn = self.n(s);
                if sn.units.len() >= nd.units.len() && sn.units[..nd.units.len()] == nd.units[..] {
                    dom = Some(s);
                    break;
                }
            }
        }
        if let Some(d) = dom {
            let pts: Vec<(usize, Point)> = self.n(id).points.iter().map(|(a, b)| (*a, b.clone())).collect();
            for (off, p) in pts {
                self.merge_point(d, off, p);
            }
            self.remove_node(id);
        }
    }

    pub(crate) fn remove_node(&mut self, id: NodeId) {
        let nd = self.nodes[id as usize].take().expect("live node");
        debug_assert!(nd.children.is_empty() && nd.refs == 0);
        if let Some(p) = nd.parent {
            self.nm(p).children.retain(|&c| c != id);
        }
        if self.by_key.get(&nd.key) == Some(&id) {
            self.by_key.remove(&nd.key);
        }
        self.ram_bytes -= nd.bytes();
        self.disk_bytes = self.disk_bytes.saturating_sub(nd.disk_bytes);
        self.dirty.remove(&id);
        if let (Some(w), Some(dir)) = (&self.writer, &self.cfg.dir) {
            w.delete(dir.join(format!("{}.blk", nd.key.hex())));
        }
        self.free.push(id);
    }

    // ---- caps ----

    pub(crate) fn enforce_caps(&mut self) {
        loop {
            let over_ram = self.ram_bytes > self.cfg.max_bytes;
            let over_disk = self.cfg.disk_max_bytes > 0 && self.disk_bytes > self.cfg.disk_max_bytes;
            if !over_ram && !over_disk {
                break;
            }
            let mut victim: Option<(u64, usize, NodeId)> = None;
            for (i, n) in self.nodes.iter().enumerate().skip(1) {
                if let Some(n) = n {
                    if n.children.is_empty() && n.refs == 0 {
                        let key = (n.last_used, n.units.len());
                        if victim.map_or(true, |(t, l, _)| key < (t, l)) {
                            victim = Some((key.0, key.1, i as NodeId));
                        }
                    }
                }
            }
            match victim {
                Some((_, _, id)) => {
                    self.remove_node(id);
                    self.stats.evicted_nodes += 1;
                }
                None => {
                    // nothing but seated conversations is left: an idle seat gives its conversation up
                    match self.cheapest_idle_seat() {
                        Some(i) => {
                            self.release_seat_slot(i);
                            self.stats.seat_evictions += 1;
                        }
                        None => break,
                    }
                }
            }
        }
    }

    /// Drop everything (the purge command). Seats are reset.
    pub fn purge(&mut self) {
        for s in self.seats.iter_mut() {
            *s = None;
        }
        loop {
            let leaves: Vec<NodeId> = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(i, n)| n.as_ref().filter(|n| n.children.is_empty()).map(|_| i as NodeId))
                .collect();
            if leaves.is_empty() {
                break;
            }
            for id in leaves {
                self.nm(id).refs = 0;
                self.remove_node(id);
            }
        }
    }

    /// Remove nodes whose whole subtree was last used before `now - max_age_s`.
    pub fn expire(&mut self, now: f64) {
        let cutoff = (now - self.cfg.max_age_s).max(0.0) as u64;
        loop {
            let victims: Vec<NodeId> = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(i, n)| n.as_ref().filter(|n| n.children.is_empty() && n.refs == 0 && n.wall < cutoff).map(|_| i as NodeId))
                .collect();
            if victims.is_empty() {
                break;
            }
            for id in victims {
                self.remove_node(id);
                self.stats.expired += 1;
            }
        }
    }

    // ---- commit ----

    fn attach_points(&mut self, id: NodeId, from_excl: usize, to_incl: usize, pts: &[NewPoint]) {
        let start = self.n(id).start;
        for p in pts {
            if p.pos > from_excl && p.pos <= to_incl {
                let off = p.pos - start;
                let pt = Point { kind: p.kind, page: p.page.clone() };
                if self.merge_point(id, off, pt.clone()) {
                    self.sync_siblings(id, off, &pt);
                }
            }
        }
    }

    /// Publish rows computed by the seat's request: they extend the seat's committed prefix.
    pub fn commit_rows(&mut self, seat: SeatId, rc: RowsCommit, now: f64) -> Result<(), StateError> {
        let (cur0, off0) = {
            let s = self.seat_ref(seat)?;
            if !s.busy {
                return Err(StateError::NotBusy);
            }
            (s.cur, s.off)
        };
        let pos0 = self.n(cur0).start + off0;
        Self::fits(&rc, pos0)?;
        self.tick += 1;
        self.last_activity = now;
        let (cur, off) = self.append(cur0, off0, &rc, now);
        self.seat_move(seat, cur, off, now);
        self.thin_points(seat);
        self.enforce_caps();
        if self.cfg.flush_on_commit {
            self.flush_dirty();
        }
        Ok(())
    }

    /// Rows that no seat has written, as those kept on the disk. `before`: the units in front of them, which are stored.
    pub fn put_rows(&mut self, before: &[Unit], rc: RowsCommit, now: f64) -> Result<(), StateError> {
        let (path, last, _) = self.locate(before);
        let cur = path.last().copied().unwrap_or(ROOT);
        let off = if cur == ROOT { 0 } else { last };
        if self.n(cur).start + off != before.len() {
            return Err(StateError::BadPoint);
        }
        Self::fits(&rc, before.len())?;
        self.tick += 1;
        self.append(cur, off, &rc, now);
        self.enforce_caps();
        if self.cfg.flush_on_commit {
            self.flush_dirty();
        }
        Ok(())
    }

    /// Are the page and the points of rows from `pos0` on as they have to be?
    fn fits(rc: &RowsCommit, pos0: usize) -> Result<(), StateError> {
        let total = rc.units.len();
        if rc.page.rows() != total {
            return Err(StateError::BadPage);
        }
        for p in &rc.points {
            if p.pos <= pos0 || p.pos > pos0 + total {
                return Err(StateError::BadPoint);
            }
            if p.pos < pos0 + total {
                if let Unit::Pic { idx, .. } = rc.units[p.pos - pos0] {
                    if idx > 0 {
                        return Err(StateError::MidSpan);
                    }
                }
            }
        }
        Ok(())
    }

    /// Store the rows behind the first `off` units of block `cur`; returns where they end.
    fn append(&mut self, mut cur: NodeId, mut off: usize, rc: &RowsCommit, now: f64) -> (NodeId, usize) {
        let (total, b, mut i) = (rc.units.len(), self.cfg.block, 0usize);
        while i < total {
            let len = self.n(cur).len();
            let abs = self.n(cur).start + off;
            if off < len {
                let take = (len - off).min(total - i);
                let c = lcp(&self.n(cur).units[off..off + take], &rc.units[i..i + take]);
                if c == take {
                    self.attach_points(cur, abs, abs + take, &rc.points);
                    let t = self.tick;
                    self.nm(cur).last_used = t;
                    off += take;
                    i += take;
                } else {
                    // diverges inside an existing block: a sibling block that shares the first `off` units
                    let parent = self.n(cur).parent.unwrap();
                    let k = (b - off).min(total - i);
                    let mut units = self.n(cur).units[..off].to_vec();
                    units.extend_from_slice(&rc.units[i..i + k]);
                    let mut segs = slice_segs(&self.n(cur).segs, off);
                    segs.push(Seg { from: off, to: off + k, page: slice_page(&rc.page, i, i + k, total) });
                    let pts: BTreeMap<usize, Point> = self.n(cur).points.range(..=off).map(|(a, p)| (*a, p.clone())).collect();
                    let d = self.insert_node(parent, units, segs, pts, now);
                    self.attach_points(d, abs, abs + k, &rc.points);
                    let t = self.tick;
                    self.nm(d).last_used = t;
                    cur = d;
                    off += k;
                    i += k;
                }
            } else if self.is_full(cur) {
                let k = b.min(total - i);
                let mut best: Option<(NodeId, usize)> = None;
                for &c in &self.n(cur).children {
                    let l = lcp(&self.n(c).units, &rc.units[i..i + k]);
                    if l > 0 && best.map_or(true, |(_, bl)| l > bl) {
                        best = Some((c, l));
                    }
                }
                if let Some((c, _)) = best {
                    cur = c;
                    off = 0;
                    continue;
                }
                let segs = vec![Seg { from: 0, to: k, page: slice_page(&rc.page, i, i + k, total) }];
                let nid = self.insert_node(cur, rc.units[i..i + k].to_vec(), segs, BTreeMap::new(), now);
                self.attach_points(nid, abs, abs + k, &rc.points);
                let t = self.tick;
                self.nm(nid).last_used = t;
                cur = nid;
                off = k;
                i += k;
            } else {
                // extend a partial tail block: a new block object (the old one may still be seated)
                let k = (b - len).min(total - i);
                let parent = self.n(cur).parent.unwrap();
                let mut units = self.n(cur).units.clone();
                units.extend_from_slice(&rc.units[i..i + k]);
                let mut segs = self.n(cur).segs.clone();
                segs.push(Seg { from: len, to: len + k, page: slice_page(&rc.page, i, i + k, total) });
                let pts = self.n(cur).points.clone();
                let nid = self.insert_node(parent, units, segs, pts, now);
                self.attach_points(nid, abs, abs + k, &rc.points);
                let t = self.tick;
                self.nm(nid).last_used = t;
                cur = nid;
                off = len + k;
                i += k;
            }
        }
        (cur, off)
    }

    fn thin_points(&mut self, seat: SeatId) {
        if !self.cfg.points.thin {
            return;
        }
        let (cur, off, thin_pos) = {
            let s = self.seats[seat].as_ref().unwrap();
            (s.cur, s.off, s.thin_pos)
        };
        let tail = self.n(cur).start + off;
        let limit = tail.saturating_sub(self.cfg.points.recent_span);
        if limit <= thin_pos {
            return;
        }
        let old = self.cfg.points.old_stride.max(1);
        let mut id = cur;
        let mut removed = 0u64;
        while id != ROOT {
            let (start, end, parent) = {
                let nd = self.n(id);
                (nd.start, nd.start + nd.len(), nd.parent.unwrap())
            };
            if end > thin_pos && start < limit {
                let drop: Vec<usize> = self
                    .n(id)
                    .points
                    .iter()
                    .filter(|(o, p)| p.kind == PointKind::M && start + **o > thin_pos && start + **o <= limit && (start + **o) % old != 0)
                    .map(|(o, _)| *o)
                    .collect();
                if !drop.is_empty() {
                    for o in drop {
                        let p = self.nm(id).points.remove(&o).unwrap();
                        self.ram_bytes -= p.page.bytes() as u64;
                        removed += 1;
                    }
                    self.dirty.insert(id);
                }
            }
            if end <= thin_pos {
                break;
            }
            id = parent;
        }
        self.stats.points_thinned += removed;
        self.seats[seat].as_mut().unwrap().thin_pos = limit;
    }
}

impl Store {
    /// Structural self-check (tests): byte accounting, tree links, seat references.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut bytes = 0u64;
        let mut refs: HashMap<NodeId, u32> = HashMap::new();
        for s in self.seats.iter().flatten() {
            *refs.entry(s.cur).or_default() += 1;
            for &p in &s.pins {
                *refs.entry(p).or_default() += 1;
            }
        }
        for (i, n) in self.nodes.iter().enumerate() {
            let n = match n {
                Some(n) => n,
                None => continue,
            };
            let id = i as NodeId;
            bytes += n.bytes();
            if n.refs != refs.get(&id).copied().unwrap_or(0) {
                return Err(format!("node {} refs {} != {}", id, n.refs, refs.get(&id).copied().unwrap_or(0)));
            }
            if id == ROOT {
                continue;
            }
            let p = n.parent.ok_or("no parent")?;
            let pn = self.nodes[p as usize].as_ref().ok_or("dead parent")?;
            if !pn.children.contains(&id) {
                return Err(format!("node {} not in parent's children", id));
            }
            if n.start != pn.start + pn.units.len() {
                return Err(format!("node {} start", id));
            }
            if p != ROOT && pn.units.len() != self.cfg.block {
                return Err(format!("node {} under a partial parent", id));
            }
            if n.units.is_empty() || n.units.len() > self.cfg.block {
                return Err(format!("node {} len {}", id, n.units.len()));
            }
            if n.units.len() < self.cfg.block && !n.children.is_empty() {
                return Err(format!("partial node {} has children", id));
            }
            if n.key != chain_key(pn.key, &n.units) {
                return Err(format!("node {} key", id));
            }
            if self.by_key.get(&n.key) != Some(&id) {
                return Err(format!("node {} not in by_key", id));
            }
            let mut at = 0;
            for s in &n.segs {
                if s.from != at || s.page.rows() != s.to - s.from {
                    return Err(format!("node {} segs", id));
                }
                at = s.to;
            }
            if at != n.units.len() {
                return Err(format!("node {} segs do not cover", id));
            }
            if n.points.keys().any(|&o| o == 0 || o > n.units.len()) {
                return Err(format!("node {} point offset", id));
            }
        }
        if bytes != self.ram_bytes {
            return Err(format!("ram_bytes {} != {}", self.ram_bytes, bytes));
        }
        Ok(())
    }
}
