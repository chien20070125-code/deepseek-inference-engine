//! Small hashing helpers (std only).

use std::hash::{BuildHasherDefault, Hasher};

/// Multiplicative hasher for integer keys (pair of token ids).
#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
        self.0 ^= self.0 >> 29;
    }
}

pub(crate) type FxBuild = BuildHasherDefault<FxHasher>;

#[inline]
pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (b.len() as u64);
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ v).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(23);
    }
    let mut tail = 0u64;
    for (i, &x) in chunks.remainder().iter().enumerate() {
        tail |= (x as u64) << (8 * i);
    }
    h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^ (h >> 32)
}

/// Open-addressing map from the byte string of a token to its id. The keys live in a shared arena that the
/// caller passes in through `text_of` (id -> bytes).
pub(crate) struct StrMap {
    table: Vec<u32>, // id + 1, 0 = empty
    mask: usize,
}

impl StrMap {
    pub(crate) fn with_capacity(n: usize) -> StrMap {
        let cap = (n * 2 + 16).next_power_of_two();
        StrMap { table: vec![0; cap], mask: cap - 1 }
    }

    /// Insert `id` for `key`; returns the id already stored for an equal key (then nothing changes).
    pub(crate) fn insert<'a>(&mut self, key: &[u8], id: u32, text_of: impl Fn(u32) -> &'a [u8]) -> Option<u32> {
        let mut i = hash_bytes(key) as usize & self.mask;
        loop {
            let e = self.table[i];
            if e == 0 {
                self.table[i] = id + 1;
                return None;
            }
            if text_of(e - 1) == key {
                return Some(e - 1);
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn get<'a>(&self, key: &[u8], text_of: impl Fn(u32) -> &'a [u8]) -> Option<u32> {
        let mut i = hash_bytes(key) as usize & self.mask;
        loop {
            let e = self.table[i];
            if e == 0 {
                return None;
            }
            if text_of(e - 1) == key {
                return Some(e - 1);
            }
            i = (i + 1) & self.mask;
        }
    }
}
