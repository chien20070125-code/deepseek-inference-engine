//! Placement properties on random models and random hardware: never over budget, every expert somewhere, nothing
//! that would still fit left out.

use ds_plan::model::{Drafter, Expert, Family, KvSource, Layer, Vision};
use ds_plan::{place, Gpu, Hardware, ModelFacts, Params, Placement, Ranking, UseCounts, MIB};

struct Rng(u64);
impl Rng {
    /// splitmix64
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn mib(&mut self, n: u64) -> u64 {
        self.below(n * MIB)
    }
}

fn model(r: &mut Rng) -> ModelFacts {
    let n = 1 + r.below(8) as usize;
    let layers: Vec<Layer> = (0..n)
        .map(|l| {
            let experts = r.below(13) as usize;
            Layer {
                dense_bytes: r.mib(60),
                attn_bytes: r.mib(10),
                indexer_bytes: r.mib(2),
                n_experts: experts,
                expert: (experts > 0).then(|| Expert { bytes: [r.mib(4), r.mib(4), r.mib(4)], types: Default::default() }),
                seat_bytes: r.mib(2),
                source: (l > 0).then(|| l / 2 * 2),
            }
        })
        .collect();
    let kv = (0..n).step_by(2).map(|l| KvSource { layer: l, row_bytes: 1 + r.below(2000), ratio: 1 + r.below(2) }).collect();
    ModelFacts {
        family: if r.below(2) == 0 { Family::DeepSeek41 } else { Family::Qwen4 },
        name: "random".into(),
        hidden: 1,
        top_k: 1,
        context_max: 1 + r.below(1 << 20),
        layers,
        kv,
        head_bytes: r.mib(30),
        embed_file_bytes: r.mib(30),
        embed_bf16_bytes: r.mib(60),
        tables: Vec::new(),
        drafter: (r.below(2) == 0).then(|| Drafter { layers: 1, dense_bytes: r.mib(30), expert_bytes: r.mib(60), n_experts: 4, seat_bytes: r.mib(1) }),
        vision: (r.below(2) == 0).then(|| Vision { bytes: r.mib(100), tensors: 1, layers: 1 }),
        identity: [0; 32],
    }
}

fn hardware(r: &mut Rng) -> (Hardware, Params) {
    // one case in eight gets numbers of any size, to look for overflow
    let wild = r.below(8) == 0;
    let mut size = |r: &mut Rng, n: u64| if wild && r.below(4) == 0 { r.next() >> r.below(20) } else { r.mib(n) };
    let gpu = |r: &mut Rng, size: &mut dyn FnMut(&mut Rng, u64) -> u64| {
        let total = size(r, 1200);
        Gpu { name: "g".into(), total, free: (r.below(3) == 0).then(|| size(r, 1200)) }
    };
    let main = gpu(r, &mut size);
    let worker = (0..r.below(4)).map(|_| gpu(r, &mut size)).collect();
    let hw = Hardware { main, worker, main_ram: size(r, 3000), worker_ram: size(r, 2000) };
    let p = Params {
        context: if wild { r.next() >> r.below(40) } else { 1 + r.below(100_000) },
        seats: r.below(5),
        cut: r.below(10) as usize,
        split: r.below(10) as usize,
        desktop_reserve: size(r, 200),
        main_context: size(r, 100),
        main_scratch: size(r, 30),
        main_margin: size(r, 80),
        ring_slots: r.below(20),
        main_ram_other: size(r, 300),
        main_staging: size(r, 100),
        main_pin_max: size(r, 2000),
        main_pin_piece: size(r, 500),
        worker_context: size(r, 100),
        worker_scratch: size(r, 30),
        worker_margin: size(r, 80),
        worker_link_rows: size(r, 30),
        worker_ram_other: size(r, 300),
        worker_ram_free: size(r, 200),
        worker_pin_piece: size(r, 500),
    };
    (hw, p)
}

fn sum(v: impl IntoIterator<Item = u64>) -> u128 {
    v.into_iter().map(u128::from).sum()
}

fn check(f: &ModelFacts, hw: &Hardware, p: &Params, plan: &Placement) {
    let n = f.layers.len();
    let size = |l: usize| f.layers[l].expert.as_ref().map_or(0, |e| e.blob_bytes());
    assert_eq!(plan.gpus.len(), 1 + hw.worker.len().min(2));
    let mut next = 0;
    for (i, g) in plan.gpus.iter().enumerate() {
        let (gpu, desktop, margin) = if i == 0 { (&hw.main, p.desktop_reserve, p.main_margin) } else { (&hw.worker[i - 1], 0, p.worker_margin) };
        // the layers go to the GPUs in order, each once
        assert_eq!(g.layers.start, next);
        next = g.layers.end;
        let used = sum(g.items.iter().map(|x| x.bytes).chain([g.slot_bytes()]));
        assert!(used + sum(g.reserved.iter().map(|x| x.bytes)) <= gpu.total as u128, "over the card");
        let open = gpu.total.saturating_sub(desktop).min(gpu.free.unwrap_or(u64::MAX)).saturating_sub(margin);
        assert!(used <= open as u128, "over budget: {used} > {open}");
        for s in &g.slots {
            assert!(g.layers.contains(&s.layer));
            assert_eq!((s.slots, s.slot_bytes), (plan.resident[s.layer].len(), size(s.layer)));
        }
        for l in g.layers.clone() {
            if plan.resident[l].len() < f.layers[l].n_experts {
                assert!(size(l) > g.left(), "layer {l}: a slot still fits");
            }
        }
    }
    assert_eq!(next, n);
    let cut = plan.gpus[0].layers.end;
    assert_eq!(plan.hosts.len(), if hw.worker.is_empty() { 1 } else { 2 });
    for (i, h) in plan.hosts.iter().enumerate() {
        let ram = if i == 0 { hw.main_ram } else { hw.worker_ram };
        let items = sum(h.pinned_items.iter().chain(&h.pageable_items).map(|x| x.bytes));
        assert!(items + h.other as u128 <= ram as u128, "RAM over budget");
        assert_eq!(items + h.other as u128 + h.free as u128, ram as u128);
        assert_eq!(h.pinned as u128 + h.pageable as u128, items);
        assert_eq!(sum(h.pinned_pieces.iter().copied()), h.pinned as u128);
        if i == 0 {
            assert!(h.pinned <= p.main_pin_max);
        }
        let layers = if i == 0 { 0..cut } else { cut..n };
        let in_ram: usize = plan.in_ram[layers.clone()].iter().map(Vec::len).sum();
        assert_eq!(in_ram, h.arena_experts);
        assert_eq!(sum(layers.clone().map(|l| plan.in_ram[l].len() as u64 * size(l))), h.arena_bytes as u128);
        for l in layers {
            for list in [&plan.resident[l], &plan.in_ram[l]] {
                let mut ids = list.clone();
                ids.sort();
                ids.dedup();
                assert!(ids.len() == list.len() && ids.iter().all(|&e| (e as usize) < f.layers[l].n_experts));
            }
            // every expert without a slot is in RAM, or counted as left on the SSD
            let cold = (0..f.layers[l].n_experts as u16).filter(|e| !plan.resident[l].contains(e));
            if h.disk_experts == 0 {
                assert!(cold.clone().all(|e| plan.in_ram[l].contains(&e)));
            }
            if i == 1 {
                assert!(plan.in_ram[l].iter().all(|e| !plan.resident[l].contains(e)), "the worker keeps only cold experts");
            }
        }
    }
    // a plan that fits has all of its required items
    if plan.fits() {
        let has = |g: usize, what: &str| plan.gpus[g].items.iter().any(|x| x.what == what);
        for (g, plan_g) in plan.gpus.iter().enumerate() {
            let (context, scratch) = if g == 0 { (p.main_context, p.main_scratch) } else { (p.worker_context, p.worker_scratch) };
            assert_eq!(has(g, "context and graphs"), context > 0);
            assert_eq!(has(g, "dense weights of its layers"), f.dense_bytes(plan_g.layers.clone()) > 0);
            assert!(scratch == 0 || plan_g.items.iter().any(|x| x.what.starts_with("decode scratch")));
        }
        assert_eq!(has(0, "head"), f.head_bytes > 0);
        assert_eq!(has(0, "drafter experts"), f.drafter.as_ref().is_some_and(|d| d.expert_bytes > 0));
        assert!(plan.hosts.iter().all(|h| h.disk_experts == 0));
    }
}

#[test]
fn never_over_budget_on_100_000_machines() {
    let mut r = Rng(1);
    let (mut fit, mut slots, mut spill) = (0, 0usize, 0);
    let mut facts = model(&mut r);
    for case in 0..100_000 {
        if case % 20 == 0 {
            facts = model(&mut r);
        }
        let mut counts = UseCounts::zero(&facts);
        if r.below(2) == 0 {
            counts.counts.iter_mut().flatten().for_each(|c| *c = r.below(5));
        }
        let (hw, p) = hardware(&mut r);
        let plan = place(&facts, &Ranking::new(&facts, &counts), &hw, &p);
        check(&facts, &hw, &p, &plan);
        fit += plan.fits() as u32;
        slots += plan.gpus.iter().map(|g| g.n_slots()).sum::<usize>();
        spill += plan.hosts.iter().any(|h| h.disk_experts > 0) as u32;
    }
    // the random cases must reach both sides
    assert!(fit > 5_000 && fit < 95_000 && slots > 100_000 && spill > 1_000, "{fit} {slots} {spill}");
    println!("100,000 machines: {fit} fit, {slots} expert slots in all, {spill} leave experts on the SSD");
}

#[test]
fn use_counts_decide_and_even_without_them() {
    let mut r = Rng(7);
    let mut f = model(&mut r);
    f.layers = (0..4)
        .map(|_| Layer { n_experts: 8, expert: Some(Expert { bytes: [MIB; 3], types: Default::default() }), ..Layer::default() })
        .collect();
    (f.kv, f.drafter, f.vision, f.head_bytes) = (Vec::new(), None, None, 0);
    let gpu = Gpu { name: "g".into(), total: 33 * MIB, free: None };
    let hw = Hardware { main: gpu, worker: Vec::new(), main_ram: 1000 * MIB, worker_ram: 0 };
    let p = Params { desktop_reserve: 0, main_context: 0, main_scratch: 0, main_margin: 0, ring_slots: 0, main_ram_other: 0, main_staging: 0, ..Params::default() };
    let p = Params { main_pin_max: 1000 * MIB, ..p };
    let even = place(&f, &Ranking::new(&f, &UseCounts::zero(&f)), &hw, &p);
    assert_eq!(even.resident.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 3, 2]);

    let text = "# picks\n2 7 90\n2 6 80\n2 5 70\n0 1 60\n";
    let counts = UseCounts::parse(text, &f).unwrap();
    assert_eq!(UseCounts::parse(&counts.to_text(), &f).unwrap(), counts);
    let plan = place(&f, &Ranking::new(&f, &counts), &hw, &p);
    assert_eq!(plan.resident[2][..3], [7, 6, 5]);
    assert_eq!(plan.resident[0][0], 1);
    assert_eq!(plan.gpus[0].n_slots(), 11);
    for (bad, line) in [("0 0", 1), ("0 0 1 2", 1), ("\n4 0 1", 2), ("0 8 1", 1), ("0 0 1\n0 0 2", 2), ("0 0 -1", 1), ("a 0 1", 1)] {
        let e = UseCounts::parse(bad, &f).unwrap_err();
        assert!(e.starts_with(&format!("line {line}:")), "{bad:?}: {e}");
    }
}

/// A two-layer model with a KV source on layer 1, small enough to add up by hand.
fn hand_model() -> ModelFacts {
    let layer = |mib: u64, experts: usize, expert_mib: u64, source: usize| Layer {
        dense_bytes: 4 * MIB,
        attn_bytes: 2 * MIB,
        indexer_bytes: MIB,
        n_experts: experts,
        expert: Some(Expert { bytes: [expert_mib * MIB / 4, expert_mib * MIB / 4, expert_mib * MIB / 2], types: Default::default() }),
        seat_bytes: mib * MIB,
        source: Some(source),
    };
    ModelFacts {
        family: Family::DeepSeek41,
        name: "hand".into(),
        hidden: 1,
        top_k: 1,
        context_max: 1000,
        layers: vec![layer(1, 2, 8, 0), layer(2, 2, 4, 1)],
        kv: vec![KvSource { layer: 0, row_bytes: 1024, ratio: 2 }, KvSource { layer: 1, row_bytes: 2048, ratio: 1 }],
        head_bytes: 0,
        embed_file_bytes: 0,
        embed_bf16_bytes: 0,
        tables: Vec::new(),
        drafter: Some(Drafter { layers: 1, dense_bytes: 0, expert_bytes: 0, n_experts: 0, seat_bytes: 7 * MIB }),
        vision: None,
        identity: [0; 32],
    }
}

fn bare() -> Params {
    Params {
        context: 1 << 40,
        seats: 3,
        cut: 1,
        split: 2,
        desktop_reserve: 0,
        main_context: 0,
        main_scratch: 0,
        main_margin: 0,
        ring_slots: 3,
        main_ram_other: 0,
        main_staging: 0,
        main_pin_max: 1 << 40,
        worker_context: 0,
        worker_scratch: 0,
        worker_margin: 0,
        worker_link_rows: 5 * MIB,
        worker_ram_other: 0,
        worker_ram_free: 0,
        ..Params::default()
    }
}

fn hand_plan(f: &ModelFacts, main_vram: u64, main_ram: u64, p: &Params) -> Placement {
    let gpu = |mib: u64| Gpu { name: "g".into(), total: mib * MIB, free: None };
    let hw = Hardware { main: gpu(main_vram), worker: vec![gpu(100), gpu(100)], main_ram: main_ram * MIB, worker_ram: 100 * MIB };
    place(f, &Ranking::new(f, &UseCounts::zero(f)), &hw, p)
}

#[test]
fn item_sizes_of_a_hand_model() {
    let mut f = hand_model();
    let plan = hand_plan(&f, 100, 100, &bare());
    let item = |g: usize, what: &str| plan.gpus[g].items.iter().find(|i| i.what.starts_with(what)).map_or(0, |i| i.bytes);
    // the context is the model's 1,000 positions: 501 rows of 1,024 B and 1,001 rows of 2,048 B
    let (rows0, rows1) = (501 * 1024, 1001 * 2048);
    assert_eq!(item(0, "KV"), 3 * (rows0 + MIB + 7 * MIB));
    assert_eq!(item(1, "KV"), 3 * (rows1 + 2 * MIB));
    assert_eq!(item(0, "layer 1 attention part"), 3 * MIB);
    assert_eq!(item(0, "landing ring"), 3 * 8 * MIB);
    // the link rows are on the last GPU only
    assert_eq!((item(1, "link rows"), item(2, "link rows")), (0, 5 * MIB));
    let copy = &plan.hosts[0].pageable_items;
    assert_eq!((copy.len(), copy[0].bytes), (1, 3 * rows1));
    // only DeepSeek makes the cut layer's rows on the main PC
    f.family = Family::Qwen4;
    let qwen = hand_plan(&f, 100, 100, &bare());
    assert!(qwen.hosts[0].pageable_items.is_empty() && qwen.gpus[0].items.iter().all(|i| !i.what.contains("attention")));
}

#[test]
fn short_ram_keeps_cold_experts_first_and_says_what_is_missing() {
    let mut f = hand_model();
    (f.kv, f.drafter) = (Vec::new(), None);
    // both layers on the main PC, one VRAM slot for the 8 MiB layer and none else
    let p = Params { cut: 2, ring_slots: 0, ..bare() };
    let vram = 8 + 9 + 8 + 3; // dense, seat states of 3 seats, one 8 MiB slot, 3 spare
    let plan = hand_plan(&f, vram, 100, &p);
    assert_eq!((plan.resident[0].len(), plan.resident[1].len()), (1, 0));
    // cold experts are 4, 8 and 4 MiB in ranking order
    let short = hand_plan(&f, vram, 9, &p);
    assert_eq!((&short.in_ram[0][..], short.in_ram[1].len()), (&[][..], 2), "cold first");
    assert_eq!(short.hosts[0].disk_experts, 1);
    // the 8 MiB expert is the one missing, not the last of the list
    let e = short.problems.iter().find(|x| x.place == "main RAM").unwrap();
    assert_eq!((e.need, e.have), (8 * MIB, MIB), "{e}");
    // two missing: their sizes are added
    let shorter = hand_plan(&f, vram, 5, &p);
    let e = shorter.problems.iter().find(|x| x.place == "main RAM").unwrap();
    assert_eq!((shorter.hosts[0].disk_experts, e.need), (2, 12 * MIB), "{e}");
    // a wrong setting has no sizes to print
    let e = hand_plan(&f, 100, 100, &Params { cut: 9, ..bare() }).problems[0].to_string();
    assert_eq!(e, "settings: cut 9 and split 2 do not suit 2 layers");
}
