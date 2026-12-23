#![allow(dead_code)]
use ds_state::replay::*;
use ds_state::*;
use std::path::PathBuf;

pub fn toks(r: std::ops::Range<u32>) -> Vec<Unit> {
    r.map(Unit::Tok).collect()
}

pub fn cat(parts: &[&[Unit]]) -> Vec<Unit> {
    let mut v = Vec::new();
    for p in parts {
        v.extend_from_slice(p);
    }
    v
}

pub fn cfg(block: usize, stride: usize, tail: usize) -> StoreConfig {
    let mut c = StoreConfig::default();
    c.block = block;
    c.points = PointPolicy::uniform(stride);
    c.cost = CostModel { main_frac: 0.55, tail_rows: tail };
    c.max_bytes = 1 << 40;
    c.disk_max_bytes = 0;
    c
}

pub fn opts(sb: usize) -> SimOpts {
    SimOpts { super_block: sb, row_bytes: 8, point_bytes: 16, verify: true, cancel_at: None }
}

pub fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ds-state-test-{}-{}", std::process::id(), name));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn dir_bytes(d: &PathBuf) -> u64 {
    std::fs::read_dir(d).unwrap().flatten().map(|e| e.metadata().map(|m| m.len()).unwrap_or(0)).sum()
}

pub fn pic(key: u64, len: u32) -> Vec<Unit> {
    picture_units(Key128(key, 0xabc), len)
}
