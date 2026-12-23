//! What the tests of the whole engine share.
#![allow(dead_code)]

use ds_engine::{Engine, EngineOpts};
use std::path::PathBuf;
use std::sync::Arc;

/// The model's folder (env DSRS_GGUF).
pub fn dir() -> PathBuf {
    std::env::var_os("DSRS_GGUF").map(PathBuf::from).unwrap_or_else(|| panic!("set DSRS_GGUF to the model's folder"))
}

/// `v` bytes, or what the environment variable allows (in 1e9 bytes) if that is less.
pub fn limit(name: &str, v: usize) -> usize {
    std::env::var(name).map_or(v, |s| v.min((s.parse::<f64>().unwrap() * 1e9) as usize))
}

/// The engine, within the limits DSRS_TEST_EXPERT_GB (VRAM), DSRS_TEST_RAM_GB and DSRS_TEST_THREADS of a smaller PC, or of one that runs
/// two tests. A 16 GB card has room for all layers and about 5 GB of experts, without the drafter. DSRS_TEST_DEVICES=0+1: both of these cards
/// compute half of every layer. DSRS_TEST_BYTES: the experts of reads in 8 bits (`Sub::bytes`).
pub fn load(mut o: EngineOpts) -> Engine {
    o.sub.bytes |= std::env::var_os("DSRS_TEST_BYTES").is_some();
    o.threads = std::env::var("DSRS_TEST_THREADS").map_or(o.threads, |s| s.parse().unwrap());
    o.expert_bytes = limit("DSRS_TEST_EXPERT_GB", o.expert_bytes);
    o.ram_bytes = limit("DSRS_TEST_RAM_GB", o.ram_bytes);
    if let Ok(d) = std::env::var("DSRS_TEST_DEVICES") {
        o.devices = d.split('+').map(|d| d.parse().unwrap()).collect();
    }
    Engine::load(&dir(), &o, &mut |s| println!("{s}")).unwrap()
}

pub fn tokenizer(set: &ds_gguf::GgufSet) -> ds_tok::Tokenizer {
    let m = set.metadata();
    let tokens = set.read_string_array("tokenizer.ggml.tokens").unwrap();
    let types = set.read_array("tokenizer.ggml.token_type").unwrap().into_i32().unwrap();
    let merges = set.read_string_array("tokenizer.ggml.merges").unwrap();
    let mut cfg = ds_tok::TokenizerConfig::new(m.get_str("tokenizer.ggml.pre").unwrap());
    cfg.bos_id = m.get_uint("tokenizer.ggml.bos_token_id").ok().map(|v| v as u32);
    cfg.eos_id = m.get_uint("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);
    ds_tok::Tokenizer::new(&tokens, &types, &merges, &cfg).unwrap()
}

/// The ids of a text behind <bos>.
pub fn tokens(e: &Engine, text: &str) -> Vec<u32> {
    tokenizer(&e.host().set).encode(&format!("<｜begin▁of▁sentence｜>{text}"), true)
}

/// Picks per expert in recorded traffic: the experts used most get the host memory.
fn counts() -> Option<Arc<Vec<Vec<u64>>>> {
    let mut c = vec![vec![0u64; 384]; 40];
    for l in include_str!("../../../ds-plan/data/deepseek-1214.counts").lines().filter(|l| !l.starts_with('#')) {
        let v: Vec<u64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
        c[v[0] as usize][v[1] as usize] = v[2];
    }
    Some(Arc::new(c))
}

/// Every expert on the CPU: where an expert is computed decides the last bits of a sum, and with VRAM slots that depends on what has
/// been copied so far. Without them two runs of the same tokens must agree bit by bit. All prompts are read in windows.
pub fn exact() -> EngineOpts {
    EngineOpts { expert_bytes: 0, counts: counts(), read_from: usize::MAX, ..EngineOpts::default() }
}
