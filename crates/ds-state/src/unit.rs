//! Units: a prompt is a list of token ids and picture units.

use crate::key::{Hasher128, Key128};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Unit {
    Tok(u32),
    /// A position inside a picture span: content key of the picture (resized RGB + w + h + encoder version)
    /// and the index inside the span (0 = first unit of the span).
    Pic { key: Key128, idx: u32 },
}

impl Unit {
    #[inline]
    pub fn feed(&self, h: &mut Hasher128) {
        match *self {
            Unit::Tok(t) => h.write_u64(t as u64),
            Unit::Pic { key, idx } => {
                h.write_u64((1u64 << 40) | idx as u64);
                h.write_key(key);
            }
        }
    }
    pub fn pic_idx(&self) -> Option<u32> {
        match self {
            Unit::Pic { idx, .. } => Some(*idx),
            _ => None,
        }
    }
}

pub fn units_from_tokens(t: &[u32]) -> Vec<Unit> {
    t.iter().map(|&x| Unit::Tok(x)).collect()
}

/// Key of a picture: SHA-256 (first 128 bits) of a domain tag, the size, the encoder version and the
/// resized RGB bytes. Cryptographic on purpose: a picture hit is decided by this key alone (there is no
/// stored copy of the pixels to compare), so it must not be forgeable by a key holder.
pub fn picture_key(rgb: &[u8], w: u32, h: u32, encoder_version: u32) -> Key128 {
    let mut hs = crate::sha256::Sha256::new();
    hs.update(b"ds-state picture key v2");
    hs.update(&w.to_le_bytes());
    hs.update(&h.to_le_bytes());
    hs.update(&encoder_version.to_le_bytes());
    hs.update(&(rgb.len() as u64).to_le_bytes());
    hs.update(rgb);
    Key128::from_bytes(&hs.finish()[..16])
}

/// The `span_len` units of one picture.
pub fn picture_units(key: Key128, span_len: u32) -> Vec<Unit> {
    (0..span_len).map(|idx| Unit::Pic { key, idx }).collect()
}

/// Test hook (review): AND-mask applied to every block key, to force collisions with a weak hash.
/// Production value is all ones; do not touch outside tests.
#[doc(hidden)]
pub static BLOCK_KEY_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Key of a block: hash of the parent key and the units.
pub fn chain_key(parent: Key128, units: &[Unit]) -> Key128 {
    let mut h = Hasher128::new(Key128(0x424c_4f43, 0x4b00_0001));
    h.write_key(parent);
    for u in units {
        u.feed(&mut h);
    }
    h.write_u64(units.len() as u64);
    let k = h.finish();
    let m = BLOCK_KEY_MASK.load(std::sync::atomic::Ordering::Relaxed);
    if m == u64::MAX {
        k
    } else {
        Key128(k.0 & m, k.1 & m)
    }
}

pub fn lcp(a: &[Unit], b: &[Unit]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}
