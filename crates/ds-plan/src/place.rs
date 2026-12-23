//! Placement: what sits on which GPU and in which PC's RAM, how many expert slots of which layer, and what does
//! not fit. Nothing is allocated. Items are placed in a fixed order; one that does not fit is reported and left
//! out, so no plan is ever over budget. Experts take what is left, in the order of the [`Ranking`].

use crate::model::ModelFacts;
use crate::resident::Ranking;
use crate::settings::Settings;
use crate::MIB;
use std::ops::Range;

#[derive(Clone, Debug)]
pub struct Gpu {
    pub name: String,
    pub total: u64,
    /// Free bytes measured before loading, if known.
    pub free: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Hardware {
    /// The main PC's GPU. It also drives the desktop.
    pub main: Gpu,
    /// The worker's GPUs: none (one PC), one or two. More are not used.
    pub worker: Vec<Gpu>,
    pub main_ram: u64,
    pub worker_ram: u64,
}

impl Hardware {
    /// The hardware the engine was designed for. Main RAM is 127.4 GiB as Windows reports it; the worker's 63.3 GB is the
    /// design's own figure and unit.
    pub fn design() -> Hardware {
        let gpu = |name: &str, mib: u64| Gpu { name: name.into(), total: mib * MIB, free: None };
        Hardware {
            main: gpu("RTX 5090", 32607),
            worker: vec![gpu("RTX 5080", 16303), gpu("RTX 5070 Ti", 16303)],
            main_ram: (127.4 * (1u64 << 30) as f64) as u64,
            worker_ram: 63_300_000_000,
        }
    }
}

/// Everything placement needs beside the model and the hardware; all of it is in the settings file.
#[derive(Clone, Debug)]
pub struct Params {
    pub context: u64,
    pub seats: u64,
    pub cut: usize,
    pub split: usize,
    pub desktop_reserve: u64,
    pub main_context: u64,
    pub main_scratch: u64,
    pub main_margin: u64,
    pub ring_slots: u64,
    pub main_ram_other: u64,
    pub main_staging: u64,
    pub main_pin_max: u64,
    pub main_pin_piece: u64,
    pub worker_context: u64,
    pub worker_scratch: u64,
    pub worker_margin: u64,
    pub worker_link_rows: u64,
    pub worker_ram_other: u64,
    pub worker_ram_free: u64,
    pub worker_pin_piece: u64,
}

impl Params {
    pub fn from_settings(s: &Settings) -> Params {
        let n = |k: &str| {
            let (section, key) = k.split_once('.').unwrap_or_default();
            s.uint(section, key)
        };
        let mib = |k: &str| n(k).saturating_mul(MIB);
        Params {
            context: n("model.context"),
            seats: n("model.seats"),
            cut: n("model.cut") as usize,
            split: n("model.worker_split") as usize,
            desktop_reserve: mib("main.desktop_reserve_mib"),
            main_context: mib("main.context_mib"),
            main_scratch: mib("main.scratch_mib"),
            main_margin: mib("main.margin_mib"),
            ring_slots: n("main.ring_slots"),
            main_ram_other: mib("main.ram_other_mib"),
            main_staging: mib("main.staging_mib"),
            main_pin_max: mib("main.pin_max_mib"),
            main_pin_piece: mib("main.pin_piece_mib"),
            worker_context: mib("worker.context_mib"),
            worker_scratch: mib("worker.scratch_mib"),
            worker_margin: mib("worker.margin_mib"),
            worker_link_rows: mib("worker.link_rows_mib"),
            worker_ram_other: mib("worker.ram_other_mib"),
            worker_ram_free: mib("worker.ram_free_mib"),
            worker_pin_piece: mib("worker.pin_piece_mib"),
        }
    }
}

impl Default for Params {
    fn default() -> Params {
        Params::from_settings(&Settings::default())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub what: String,
    pub bytes: u64,
}

/// Expert slots of one layer on one GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSlots {
    pub layer: usize,
    pub slots: usize,
    pub slot_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct GpuPlan {
    pub name: String,
    /// "main" or "worker"
    pub pc: &'static str,
    pub layers: Range<usize>,
    pub total: u64,
    /// Left out on purpose: the desktop (or what other programs already hold) and the free margin.
    pub reserved: Vec<Item>,
    pub items: Vec<Item>,
    pub slots: Vec<LayerSlots>,
}

impl GpuPlan {
    pub fn n_slots(&self) -> usize {
        self.slots.iter().map(|s| s.slots).sum()
    }
    pub fn slot_bytes(&self) -> u64 {
        self.slots.iter().map(|s| s.slots as u64 * s.slot_bytes).sum()
    }
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved.iter().map(|i| i.bytes).sum()
    }
    /// Items and expert slots.
    pub fn used(&self) -> u64 {
        self.items.iter().map(|i| i.bytes).sum::<u64>() + self.slot_bytes()
    }
    pub fn left(&self) -> u64 {
        self.total - self.reserved_bytes() - self.used()
    }
}

#[derive(Clone, Debug)]
pub struct HostPlan {
    pub pc: &'static str,
    pub ram: u64,
    /// Engine process and operating system.
    pub other: u64,
    /// Page-locked buffers, the expert arena among them.
    pub pinned_items: Vec<Item>,
    pub pageable_items: Vec<Item>,
    /// The expert arena (part of the items above).
    pub arena_bytes: u64,
    pub arena_experts: usize,
    /// Page-locked and pageable totals.
    pub pinned: u64,
    pub pageable: u64,
    /// Sizes of the page-locked allocations.
    pub pinned_pieces: Vec<u64>,
    /// Experts that are neither in VRAM nor in RAM.
    pub disk_experts: usize,
    /// RAM nothing above claims (the file cache for table rows).
    pub free: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub place: String,
    pub what: String,
    pub need: u64,
    pub have: u64,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.place, self.what)?;
        // a wrong setting has no sizes
        if self.need > 0 {
            write!(f, " (needs {} MiB, {} MiB there)", self.need.div_ceil(MIB), self.have / MIB)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Placement {
    /// The main GPU, then the worker's.
    pub gpus: Vec<GpuPlan>,
    /// The main PC, then the worker if there is one.
    pub hosts: Vec<HostPlan>,
    /// Per trunk layer: the experts with a VRAM slot, most used first.
    pub resident: Vec<Vec<u16>>,
    /// Per trunk layer: the experts in its PC's RAM arena. The worker holds only those without a slot; the main
    /// PC holds all of its layers' experts (the source of refills).
    pub in_ram: Vec<Vec<u16>>,
    pub problems: Vec<Problem>,
    pub notes: Vec<String>,
}

impl Placement {
    pub fn fits(&self) -> bool {
        self.problems.is_empty()
    }
}

struct Budget<'a> {
    plan: GpuPlan,
    left: u64,
    problems: &'a mut Vec<Problem>,
}

impl Budget<'_> {
    fn new<'a>(gpu: &Gpu, pc: &'static str, layers: Range<usize>, desktop: u64, margin: u64, problems: &'a mut Vec<Problem>) -> Budget<'a> {
        let open = gpu.total.saturating_sub(desktop).min(gpu.free.unwrap_or(u64::MAX));
        let mut plan = GpuPlan { name: gpu.name.clone(), pc, layers, total: gpu.total, reserved: Vec::new(), items: Vec::new(), slots: Vec::new() };
        if gpu.total > open {
            plan.reserved.push(Item { what: if desktop > 0 { "desktop and other programs" } else { "other programs" }.into(), bytes: gpu.total - open });
        }
        let mut b = Budget { plan, left: open, problems };
        if margin > b.left {
            b.problem("the free margin does not fit", margin);
        }
        let take = margin.min(b.left);
        b.left -= take;
        b.plan.reserved.push(Item { what: "free margin".into(), bytes: take });
        b
    }

    fn problem(&mut self, what: &str, need: u64) {
        let place = format!("{} {}", self.plan.pc, self.plan.name);
        self.problems.push(Problem { place, what: what.into(), need, have: self.left });
    }

    fn put(&mut self, what: impl Into<String>, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let what = what.into();
        if bytes > self.left {
            self.problem(&format!("{what} does not fit"), bytes);
        } else {
            self.left -= bytes;
            self.plan.items.push(Item { what, bytes });
        }
    }

    /// Slots for the experts of this GPU's layers, best first, as long as any fits.
    fn experts(&mut self, facts: &ModelFacts, ranking: &Ranking, resident: &mut [Vec<u16>]) {
        let r = self.plan.layers.clone();
        let size = |l: usize| facts.layers[l].expert.as_ref().map_or(0, |e| e.blob_bytes());
        let Some(smallest) = r.clone().map(size).filter(|&s| s > 0).min() else { return };
        for &(l, e) in &ranking.order {
            if self.left < smallest {
                break;
            }
            let l = l as usize;
            if r.contains(&l) && size(l) <= self.left {
                self.left -= size(l);
                resident[l].push(e);
            }
        }
        self.plan.slots = r.filter(|&l| size(l) > 0).map(|l| LayerSlots { layer: l, slots: resident[l].len(), slot_bytes: size(l) }).collect();
    }
}

/// The experts of `layers` without a slot, in ranking order.
fn not_resident(ranking: &Ranking, resident: &[Vec<u16>], layers: Range<usize>) -> Vec<(u16, u16)> {
    let mut there: Vec<Vec<bool>> = vec![Vec::new(); resident.len()];
    for l in layers.clone() {
        there[l] = vec![false; resident[l].iter().max().map_or(0, |&m| m as usize + 1)];
        for &e in &resident[l] {
            there[l][e as usize] = true;
        }
    }
    ranking.order.iter().copied().filter(|&(l, e)| layers.contains(&(l as usize)) && !there[l as usize].get(e as usize).copied().unwrap_or(false)).collect()
}

fn pieces(mut bytes: u64, piece: u64) -> Vec<u64> {
    let mut out = Vec::new();
    // a piece size of 0 (or an absurdly small one) means one allocation
    let piece = if piece == 0 || bytes / piece > 65536 { bytes.max(1) } else { piece };
    while bytes > 0 {
        out.push(bytes.min(piece));
        bytes -= bytes.min(piece);
    }
    out
}

/// Adds experts to a host arena while they fit in `room`; returns how many did not and their bytes.
fn fill_arena(facts: &ModelFacts, list: &[(u16, u16)], room: &mut u64, host: &mut (u64, usize), in_ram: &mut [Vec<u16>]) -> (usize, u64) {
    let mut out = (0, 0);
    for &(l, e) in list {
        let size = facts.layers[l as usize].expert.as_ref().map_or(0, |x| x.blob_bytes());
        if size <= *room {
            *room -= size;
            host.0 += size;
            host.1 += 1;
            in_ram[l as usize].push(e);
        } else {
            out.0 += 1;
            out.1 += size;
        }
    }
    out
}

pub fn place(facts: &ModelFacts, ranking: &Ranking, hw: &Hardware, p: &Params) -> Placement {
    let n = facts.layers.len();
    let mut problems = Vec::new();
    let mut notes = Vec::new();
    let workers = &hw.worker[..hw.worker.len().min(2)];
    if hw.worker.len() > 2 {
        notes.push("only two worker GPUs are used".into());
    }
    let cut = if workers.is_empty() { n } else { p.cut.min(n) };
    let split = if workers.len() < 2 { n } else { p.split.clamp(cut, n) };
    if !workers.is_empty() && (p.cut > n || (workers.len() == 2 && split != p.split)) {
        problems.push(Problem { place: "settings".into(), what: format!("cut {} and split {} do not suit {n} layers", p.cut, p.split), need: 0, have: 0 });
    }
    let context = p.context.min(facts.context_max);
    if context < p.context {
        notes.push(format!("context limited to the model's {context}"));
    }
    let mut resident: Vec<Vec<u16>> = vec![Vec::new(); n];
    let mut in_ram: Vec<Vec<u16>> = vec![Vec::new(); n];
    let kv = |r: Range<usize>, extra: u64| {
        let rows = ModelFacts::kv_row_bytes(&facts.sources_read(r.clone()), context);
        rows.saturating_add(facts.seat_fixed_bytes(r)).saturating_add(extra).saturating_mul(p.seats)
    };
    // A KV source on the cut layer is made on the main PC too (DeepSeek's reads run up to it there).
    let cut_source = facts.kv.iter().copied().find(|s| s.layer == cut && cut < n && facts.family == crate::model::Family::DeepSeek41);

    let mut gpus = Vec::new();
    {
        let mut b = Budget::new(&hw.main, "main", 0..cut, p.desktop_reserve, p.main_margin, &mut problems);
        b.put("context and graphs", p.main_context);
        b.put("dense weights of its layers", facts.dense_bytes(0..cut));
        if cut_source.is_some() {
            b.put(format!("layer {cut} attention part"), facts.layers[cut].attn_bytes + facts.layers[cut].indexer_bytes);
        }
        b.put("head", facts.head_bytes);
        if let Some(d) = &facts.drafter {
            b.put("drafter dense", d.dense_bytes);
            b.put("drafter experts", d.expert_bytes);
        }
        b.put("KV and states of all seats", kv(0..cut, facts.drafter.as_ref().map_or(0, |d| d.seat_bytes)));
        b.put("decode scratch", p.main_scratch);
        let largest = facts.layers[..cut].iter().filter_map(|l| l.expert.as_ref()).map(|e| e.blob_bytes()).max().unwrap_or(0);
        b.put("landing ring", p.ring_slots.saturating_mul(largest));
        b.experts(facts, ranking, &mut resident);
        gpus.push(b.plan);
    }
    for (i, gpu) in workers.iter().enumerate() {
        let r = if i == 0 { cut..split } else { split..n };
        let mut b = Budget::new(gpu, "worker", r.clone(), 0, p.worker_margin, &mut problems);
        b.put("context and graphs", p.worker_context);
        b.put("dense weights of its layers", facts.dense_bytes(r.clone()));
        b.put("KV and states of all seats", kv(r, 0));
        b.put("decode scratch and side buffers", p.worker_scratch);
        // the last GPU also holds the rows that go out over the link
        if i + 1 == workers.len() {
            b.put("link rows", p.worker_link_rows);
        }
        b.experts(facts, ranking, &mut resident);
        gpus.push(b.plan);
    }

    let mut hosts = Vec::new();
    {
        let mut pinned_items = vec![
            Item { what: "token embedding (BF16)".into(), bytes: facts.embed_bf16_bytes },
            Item { what: "picture encoder weights".into(), bytes: facts.vision.as_ref().map_or(0, |v| v.bytes) },
            Item { what: "staging, link and ring buffers".into(), bytes: p.main_staging },
        ];
        pinned_items.retain(|i| i.bytes > 0);
        let kv_copy = cut_source.map_or(0, |s| ModelFacts::kv_row_bytes(&[s], context).saturating_mul(p.seats));
        let mut pageable_items = vec![Item { what: format!("KV rows of layer {cut} (copy)"), bytes: kv_copy }];
        pageable_items.retain(|i| i.bytes > 0);
        let mut room = hw.main_ram;
        let mut claim = |what: &str, bytes: u64, problems: &mut Vec<Problem>| -> bool {
            if bytes > room {
                problems.push(Problem { place: "main RAM".into(), what: format!("{what} does not fit"), need: bytes, have: room });
                return false;
            }
            room -= bytes;
            true
        };
        let other = if claim("engine and operating system", p.main_ram_other, &mut problems) { p.main_ram_other } else { 0 };
        pinned_items.retain(|i| claim(&i.what, i.bytes, &mut problems));
        pageable_items.retain(|i| claim(&i.what, i.bytes, &mut problems));
        // experts without a slot first: the CPU lane needs them
        let cold = not_resident(ranking, &resident, 0..cut);
        let mut arena = (0u64, 0usize);
        let (disk, need) = fill_arena(facts, &cold, &mut room, &mut arena, &mut in_ram);
        if disk > 0 {
            problems.push(Problem { place: "main RAM".into(), what: format!("{disk} experts without a VRAM slot stay on the SSD"), need, have: room });
        }
        let hot: Vec<(u16, u16)> = (0..cut).flat_map(|l| resident[l].iter().map(move |&e| (l as u16, e))).collect();
        let (refill, _) = fill_arena(facts, &hot, &mut room, &mut arena, &mut in_ram);
        if refill > 0 {
            notes.push(format!("main RAM: {refill} experts that have a VRAM slot are not kept in RAM; a refill reads the SSD"));
        }
        if arena.0 > 0 {
            pinned_items.insert(0, Item { what: "expert arena".into(), bytes: arena.0 });
        }
        let wanted: u64 = pinned_items.iter().map(|i| i.bytes).sum();
        let pinned = wanted.min(p.main_pin_max);
        let pageable = wanted - pinned + pageable_items.iter().map(|i| i.bytes).sum::<u64>();
        if wanted > pinned {
            notes.push(format!("main RAM: {} MiB above the page-lock limit stay pageable", (wanted - pinned).div_ceil(MIB)));
        }
        hosts.push(HostPlan {
            pc: "main",
            ram: hw.main_ram,
            other,
            pinned_items,
            pageable_items,
            arena_bytes: arena.0,
            arena_experts: arena.1,
            pinned,
            pageable,
            pinned_pieces: pieces(pinned, p.main_pin_piece),
            disk_experts: disk,
            free: room,
        });
    }
    if !workers.is_empty() {
        let mut other = p.worker_ram_other;
        if other > hw.worker_ram {
            problems.push(Problem { place: "worker RAM".into(), what: "engine and operating system do not fit".into(), need: other, have: hw.worker_ram });
            other = 0;
        }
        let mut room = hw.worker_ram - other;
        let cold = not_resident(ranking, &resident, cut..n);
        let mut arena = (0u64, 0usize);
        let (disk, need) = fill_arena(facts, &cold, &mut room, &mut arena, &mut in_ram);
        if disk > 0 {
            problems.push(Problem { place: "worker RAM".into(), what: format!("{disk} experts without a VRAM slot stay on the SSD"), need, have: room });
        }
        let pinned = arena.0.min((hw.worker_ram - other).saturating_sub(p.worker_ram_free));
        if disk == 0 && room < p.worker_ram_free && arena.0 > pinned {
            notes.push(format!(
                "worker RAM: {} MiB left free (wanted {}), so {} MiB of the arena stay pageable",
                room / MIB,
                p.worker_ram_free / MIB,
                (arena.0 - pinned).div_ceil(MIB)
            ));
        }
        let mut pinned_items = vec![Item { what: "expert arena".into(), bytes: arena.0 }];
        pinned_items.retain(|i| i.bytes > 0);
        hosts.push(HostPlan {
            pc: "worker",
            ram: hw.worker_ram,
            other,
            pinned_items,
            pageable_items: Vec::new(),
            arena_bytes: arena.0,
            arena_experts: arena.1,
            pinned,
            pageable: arena.0 - pinned,
            pinned_pieces: pieces(pinned, p.worker_pin_piece),
            disk_experts: disk,
            free: room,
        });
    }
    if let Some(v) = &facts.vision {
        if v.bytes > p.main_margin {
            notes.push("the picture encoder's weights are larger than the main GPU's free margin it is loaded into".into());
        } else {
            notes.push("the picture encoder is loaded into the main GPU's free margin only while a picture is read".into());
        }
    }
    Placement { gpus, hosts, resident, in_ram, problems, notes }
}
