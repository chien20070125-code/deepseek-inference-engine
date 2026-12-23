//! The real model headers against the design's numbers. Those on real headers are ignored
//! unless asked for; then they fail, not skip, when a model folder is missing. A tiny written GGUF covers the identity without the models.

use ds_plan::{place, Hardware, ModelFacts, ModelFiles, Params, Placement, Ranking, UseCounts, MIB};
use std::path::{Path, PathBuf};

/// A model folder named by an environment variable.
fn folder(var: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| panic!("set {var} to that model's folder"))
}

fn facts(dir: &str) -> ModelFacts {
    ModelFacts::from_dir(Path::new(dir)).unwrap()
}

fn run(f: &ModelFacts, hw: &Hardware, p: &Params) -> Placement {
    place(f, &Ranking::new(f, &UseCounts::zero(f)), hw, p)
}

fn experts(f: &ModelFacts, r: std::ops::Range<usize>) -> u64 {
    f.layers[r].iter().map(|l| l.expert.as_ref().unwrap().file_bytes() * l.n_experts as u64).sum()
}

#[test]
#[ignore = "needs DSRS_GGUF"]
fn deepseek_bytes_and_slots() {
    let f = facts(&folder("DSRS_GGUF"));
    assert_eq!(f.layers.len(), 40);
    // byte for byte
    assert_eq!(experts(&f, 0..20), 63_205_539_840);
    assert_eq!(experts(&f, 20..30), 34_009_251_840);
    assert_eq!(experts(&f, 30..40), 34_858_598_400);
    // The expected dense sums pad each of the two 12-byte hc scale vectors of a block to 32 bytes
    let pad = |layers: u64| 2 * 20 * layers;
    assert_eq!(f.dense_bytes(0..20) + pad(20), 2_814_076_416);
    assert_eq!(f.dense_bytes(20..30) + pad(10), 1_304_489_472);
    assert_eq!(f.dense_bytes(30..40) + pad(10), 1_288_299_520);
    assert_eq!(f.head_bytes, 455_065_600 + 20_480);
    let d = f.drafter.as_ref().unwrap();
    assert_eq!((d.n_experts, d.expert_bytes), (384, 7_219_445_760));
    assert_eq!(d.dense_bytes + pad(3), 1_281_569_792);
    assert_eq!(f.vision.as_ref().unwrap().bytes, 972_189_696);
    assert_eq!(f.tables[0].bytes, 110_595_290_400);
    assert_eq!((f.tables[0].row_bytes, f.tables[0].layers.as_slice()), (144, &[1, 14][..]));
    // expert sizes
    let blob = |l: usize| f.layers[l].expert.as_ref().unwrap().blob_bytes();
    assert_eq!(((0..40).map(blob).min(), blob(39)), (Some(7_741_440), 10_231_808));
    // KV: 552 bytes a position on the main PC, 368 on each worker card
    assert_eq!(f.kv_bytes_per_position(0..20), 552.0);
    assert_eq!(f.kv_bytes_per_position(20..30), 368.0);
    assert_eq!(f.kv_bytes_per_position(30..40), 368.0);

    let p = run(&f, &Hardware::design(), &Params::default());
    assert!(p.fits(), "{:?}", p.problems);
    let slots: Vec<usize> = p.gpus.iter().map(|g| g.n_slots()).collect();
    // design: 1,810 / 1,434 / 1,389
    assert_eq!(slots, [1808, 1434, 1389]);
    // The two missing main slots: the design counts 86 MiB for layer 20 (the five attention matrices) and 432 for the ring;
    // here layer 20 has its compressor and indexer too, and the ring is 48 x the largest blob of layers 0-19.
    let g = &p.gpus[0];
    let item = |what: &str| g.items.iter().find(|i| i.what == what).unwrap().bytes as f64 / MIB as f64;
    let budget = (g.slot_bytes() + g.left()) as f64 / MIB as f64;
    let as_design = budget + (item("layer 20 attention part") - 86.0) + (item("landing ring") - 432.0);
    assert!((as_design - 14207.0).abs() < 1.5, "{as_design}");
    let mean = 63_205_539_840.0 / 7680.0 / MIB as f64;
    assert_eq!((as_design / mean) as usize, 1810);
    // design: main 62.2 GiB pinned, worker about 43 GB of 43.6 GB
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    assert!((gib(p.hosts[0].pinned) - 62.2).abs() < 0.05, "{}", gib(p.hosts[0].pinned));
    // the file bytes and the 4 KiB rounding of the blobs
    assert_eq!(p.hosts[0].arena_bytes, 63_205_539_840 + 3_145_728);
    assert!((p.hosts[1].arena_bytes as f64 / 1e9 - 43.6).abs() < 0.05, "{}", p.hosts[1].arena_bytes);
    assert!((p.hosts[1].pinned as f64 / 1e9 - 43.2).abs() < 0.05, "{}", p.hosts[1].pinned);
    assert_eq!(p.hosts.iter().map(|h| h.disk_experts).sum::<usize>(), 0);
}

#[test]
#[ignore = "needs DSRS_QW4_DIR"]
fn qwen4_35b_q8() {
    let f = facts(&folder("DSRS_QW4_DIR"));
    let d = f.drafter.as_ref().unwrap();
    assert_eq!((f.layers.len(), d.layers, d.n_experts), (40, 1, 256));
    // expected bytes
    assert_eq!(experts(&f, 0..40) + d.expert_bytes, 35_081_158_656);
    assert_eq!(f.tables[0].bytes, 21_760_487_424);
    assert_eq!(f.dense_bytes(0..40) + d.dense_bytes + f.head_bytes + f.embed_file_bytes, 3_140_578_816);
    // 10 QSA layers in the trunk: 10,560 bytes of K and V a position (the Strata engine's fp8 figure) and 1,440 of keys
    assert_eq!(f.kv.len(), 10);
    assert_eq!(f.kv_bytes_per_position(0..40), 12_000.0);
    // design: about 63 MB of recurrent state
    assert_eq!(f.seat_fixed_bytes(0..40), 30 * (2_097_152 + 98_304));

    let hw = Hardware { worker: Vec::new(), ..Hardware::design() };
    let long = run(&f, &hw, &Params::default());
    assert!(!long.fits() && long.problems[0].what.starts_with("KV"), "{:?}", long.problems);
    let p = run(&f, &hw, &Params { context: 131_072, ..Params::default() });
    assert!(p.fits(), "{:?}", p.problems);
    assert_eq!((p.gpus.len(), p.hosts.len(), p.gpus[0].layers.clone()), (1, 1, 0..40));
    assert!(p.gpus[0].n_slots() > 6000 && p.gpus[0].n_slots() < 10240);
}

#[test]
#[ignore = "needs DSRS_QW38_DIR"]
fn qwen38_q6() {
    let f = facts(&folder("DSRS_QW38_DIR"));
    assert_eq!((f.layers.len(), f.kv.len(), f.drafter.is_none()), (48, 12, true));
    // expected bytes
    assert_eq!(experts(&f, 0..48), 109_248_512_000);
    assert_eq!(f.tables[0].bytes, 54_400_261_120);
    assert_eq!(f.dense_bytes(0..48) + f.head_bytes + f.embed_file_bytes, 5_505_584_640);
    // design: about 113 MB (MiB) of recurrent state
    assert_eq!(f.seat_fixed_bytes(0..48), 36 * (3_145_728 + 122_880));
    let p = run(&f, &Hardware::design(), &Params { cut: 24, split: 36, context: 262_144, ..Params::default() });
    assert!(p.fits(), "{:?}", p.problems);
    assert!(p.gpus.iter().all(|g| g.n_slots() > 2000));
}

/// A GGUF v3 file with u32 and u32-array metadata and F32 tensors.
fn gguf(path: &Path, arch: &str, meta: &[(&str, &[u32], bool)], tensors: &[(&str, Vec<f32>)]) {
    let mut b = b"GGUF".to_vec();
    let put_str = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((meta.len() as u64 + 1).to_le_bytes());
    put_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    put_str(&mut b, arch);
    for (key, values, array) in meta {
        put_str(&mut b, &format!("{arch}.{key}"));
        if *array {
            b.extend(9u32.to_le_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend((values.len() as u64).to_le_bytes());
        } else {
            b.extend(4u32.to_le_bytes());
        }
        values.iter().for_each(|v| b.extend(v.to_le_bytes()));
    }
    let mut at = 0u64;
    for (name, data) in tensors {
        put_str(&mut b, name);
        b.extend(1u32.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(at.to_le_bytes());
        at += (data.len() as u64 * 4).next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    for (_, data) in tensors {
        data.iter().for_each(|v| b.extend(v.to_le_bytes()));
        b.resize(b.len().next_multiple_of(32), 0);
    }
    std::fs::write(path, b).unwrap();
}

#[test]
fn identity_sees_edited_weights_and_settings() {
    let dir: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join("identity");
    std::fs::create_dir_all(&dir).unwrap();
    let meta: &[(&str, &[u32], bool)] = &[
        ("block_count", &[1], false),
        ("embedding_length", &[8], false),
        ("expert_used_count", &[1], false),
        ("context_length", &[64], false),
        ("attention.sliding_window", &[4], false),
        ("attention.kv_source_layers", &[], true),
        ("attention.compress_ratios", &[0], true),
        ("ple.layers", &[0], true),
    ];
    let load = |edit: f32, rope: u32| {
        let mut w = vec![1.0f32; 1000];
        w[500] = edit;
        let rope = [rope];
        let meta: Vec<_> = meta.iter().copied().chain([("rope.dimension_count", &rope[..], false)]).collect();
        gguf(&dir.join("m.gguf"), "deepseek41", &meta, &[("token_embd.weight", vec![0.0; 16]), ("blk.0.attn_q_a.weight", w)]);
        ModelFacts::from_dir(&dir).unwrap()
    };
    let a = load(1.0, 64);
    assert_eq!(a.identity, load(1.0, 64).identity);
    // same names and shapes: an edited weight and a changed constant both show
    assert_ne!(a.identity, load(2.0, 64).identity);
    assert_ne!(a.identity, load(1.0, 32).identity);
    assert_eq!((a.dense_bytes(0..1), a.layers[0].seat_bytes, a.embed_bf16_bytes), (4000, 4 * 528, 32));
    // a folder with two unnumbered model files is refused
    gguf(&dir.join("n.gguf"), "deepseek41", meta, &[]);
    assert!(ModelFacts::from_dir(&dir).is_err());
    std::fs::remove_file(dir.join("n.gguf")).unwrap();
}

#[test]
fn identity_covers_every_file_and_sample_and_bad_folders_are_refused() {
    let dir: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join("files");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let meta: &[(&str, &[u32], bool)] = &[
        ("block_count", &[1], false),
        ("embedding_length", &[8], false),
        ("expert_used_count", &[1], false),
        ("context_length", &[64], false),
        ("attention.sliding_window", &[4], false),
        ("attention.kv_source_layers", &[], true),
        ("attention.compress_ratios", &[0], true),
        ("ple.layers", &[0], true),
    ];
    let trunk = |at: usize| {
        let mut w = vec![1.0f32; 1000];
        w[at] = 2.0;
        gguf(&dir.join("m.gguf"), "deepseek41", meta, &[("token_embd.weight", vec![0.0; 16]), ("blk.0.attn_q_a.weight", w)]);
        ModelFacts::from_dir(&dir).unwrap().identity
    };
    // one edited value in each of the three samples, against an edit no sample sees (the documented limit)
    let (first, middle, last, unseen) = (trunk(0), trunk(500), trunk(999), trunk(700));
    assert!(first != unseen && middle != unseen && last != unseen);

    let drafter = |name: &str, v: f32| {
        let meta: &[(&str, &[u32], bool)] = &[("block_count", &[1], false), ("attention.sliding_window", &[4], false)];
        gguf(&dir.join(name), "dflash", meta, &[("blk.0.attn_q.weight", vec![v; 8])]);
    };
    drafter("d.gguf", 1.0);
    let with = ModelFacts::from_dir(&dir).unwrap();
    assert_ne!(with.identity, last);
    assert_eq!(with.drafter.as_ref().unwrap().seat_bytes, 4 * 528);
    drafter("d.gguf", 2.0);
    assert_ne!(ModelFacts::from_dir(&dir).unwrap().identity, with.identity, "an edited drafter");
    drafter("e.gguf", 1.0);
    assert!(ModelFiles::find(&dir).unwrap_err().contains("two files"));

    let shards = dir.join("shards");
    std::fs::create_dir_all(&shards).unwrap();
    gguf(&shards.join("a-00001-of-00003.gguf"), "deepseek41", meta, &[]);
    gguf(&shards.join("a-00003-of-00003.gguf"), "deepseek41", meta, &[]);
    assert!(ModelFiles::find(&shards).unwrap_err().contains("shards 1..3"));
}
