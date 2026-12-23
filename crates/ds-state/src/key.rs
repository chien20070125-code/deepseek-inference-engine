//! 128-bit content keys. Not cryptographic (see NOTICE.md). The store never trusts a key alone: a hit
//! is confirmed by comparing the units themselves, so a collision can cost a miss, never a wrong hit.

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct Key128(pub u64, pub u64);

impl Key128 {
    pub const ZERO: Key128 = Key128(0, 0);
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&self.0.to_le_bytes());
        b[8..].copy_from_slice(&self.1.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8]) -> Key128 {
        let mut x = [0u8; 8];
        let mut y = [0u8; 8];
        x.copy_from_slice(&b[..8]);
        y.copy_from_slice(&b[8..16]);
        Key128(u64::from_le_bytes(x), u64::from_le_bytes(y))
    }
    pub fn hex(self) -> String {
        format!("{:016x}{:016x}", self.0, self.1)
    }
}

const K1: u64 = 0x9E37_79B9_7F4A_7C15;
const K2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const K3: u64 = 0x1656_67B1_9E37_79F9;
const K4: u64 = 0x85EB_CA77_C2B2_AE63;

#[inline]
fn fold(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

/// Streaming 128-bit hasher over u64 words.
#[derive(Clone)]
pub struct Hasher128 {
    a: u64,
    b: u64,
    n: u64,
}

impl Hasher128 {
    pub fn new(seed: Key128) -> Self {
        Hasher128 { a: seed.0 ^ K3, b: seed.1 ^ K4, n: 0 }
    }
    #[inline]
    pub fn write_u64(&mut self, w: u64) {
        self.a = fold(self.a ^ w, K1);
        self.b = fold(self.b.rotate_left(23) ^ w ^ self.a, K2);
        self.n += 1;
    }
    pub fn write_key(&mut self, k: Key128) {
        self.write_u64(k.0);
        self.write_u64(k.1);
    }
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let mut x = [0u8; 8];
            x.copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(x));
        }
        let rem = chunks.remainder();
        let mut x = [0u8; 8];
        x[..rem.len()].copy_from_slice(rem);
        self.write_u64(u64::from_le_bytes(x) ^ ((rem.len() as u64) << 56));
        self.write_u64(bytes.len() as u64);
    }
    pub fn finish(&self) -> Key128 {
        let x = fold(self.a ^ self.n.wrapping_mul(K3), K1);
        let y = fold(self.b ^ x, K2);
        let x2 = fold(x ^ y.rotate_left(31), K4);
        Key128(x2, fold(y ^ x2, K3))
    }
}

pub fn hash_bytes(bytes: &[u8]) -> Key128 {
    let mut h = Hasher128::new(Key128::ZERO);
    h.write_bytes(bytes);
    h.finish()
}
