//! SipHash-2-4 with a 64-bit tag, incremental. Used as the per-frame MAC
//! (key = per-direction session key derived in the handshake).

#[derive(Clone)]
pub struct Sip24 {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    tail: u64,
    ntail: usize,
    len: u64,
}

macro_rules! round {
    ($s:expr) => {{
        $s.v0 = $s.v0.wrapping_add($s.v1);
        $s.v1 = $s.v1.rotate_left(13);
        $s.v1 ^= $s.v0;
        $s.v0 = $s.v0.rotate_left(32);
        $s.v2 = $s.v2.wrapping_add($s.v3);
        $s.v3 = $s.v3.rotate_left(16);
        $s.v3 ^= $s.v2;
        $s.v0 = $s.v0.wrapping_add($s.v3);
        $s.v3 = $s.v3.rotate_left(21);
        $s.v3 ^= $s.v0;
        $s.v2 = $s.v2.wrapping_add($s.v1);
        $s.v1 = $s.v1.rotate_left(17);
        $s.v1 ^= $s.v2;
        $s.v2 = $s.v2.rotate_left(32);
    }};
}

impl Sip24 {
    pub fn new(key: &[u8; 16]) -> Self {
        let k0 = u64::from_le_bytes(key[..8].try_into().unwrap());
        let k1 = u64::from_le_bytes(key[8..].try_into().unwrap());
        Sip24 {
            v0: k0 ^ 0x736f6d6570736575,
            v1: k1 ^ 0x646f72616e646f6d,
            v2: k0 ^ 0x6c7967656e657261,
            v3: k1 ^ 0x7465646279746573,
            tail: 0,
            ntail: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn word(&mut self, m: u64) {
        self.v3 ^= m;
        round!(self);
        round!(self);
        self.v0 ^= m;
    }

    pub fn write(&mut self, mut d: &[u8]) {
        self.len += d.len() as u64;
        if self.ntail > 0 {
            let take = (8 - self.ntail).min(d.len());
            for (i, b) in d[..take].iter().enumerate() {
                self.tail |= (*b as u64) << (8 * (self.ntail + i));
            }
            self.ntail += take;
            d = &d[take..];
            if self.ntail == 8 {
                let m = self.tail;
                self.word(m);
                self.tail = 0;
                self.ntail = 0;
            } else {
                return;
            }
        }
        let mut chunks = d.chunks_exact(8);
        for c in &mut chunks {
            self.word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let r = chunks.remainder();
        for (i, b) in r.iter().enumerate() {
            self.tail |= (*b as u64) << (8 * i);
        }
        self.ntail = r.len();
    }

    pub fn finish(mut self) -> u64 {
        let m = self.tail | ((self.len & 0xff) << 56);
        self.word(m);
        self.v2 ^= 0xff;
        round!(self);
        round!(self);
        round!(self);
        round!(self);
        self.v0 ^ self.v1 ^ self.v2 ^ self.v3
    }
}

pub fn siphash24(key: &[u8; 16], data: &[u8]) -> u64 {
    let mut s = Sip24::new(key);
    s.write(data);
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_vectors() {
        let key: [u8; 16] = core::array::from_fn(|i| i as u8);
        assert_eq!(siphash24(&key, b""), 0x726fdb47dd0e0e31);
        let m: Vec<u8> = (0..15u8).collect();
        assert_eq!(siphash24(&key, &m), 0xa129ca6149be45e5);
    }

    #[test]
    fn incremental_equals_one_shot() {
        let key: [u8; 16] = core::array::from_fn(|i| (i * 7 + 1) as u8);
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 % 251) as u8).collect();
        let want = siphash24(&key, &data);
        for split in [1usize, 3, 7, 8, 9, 100, 999] {
            let mut s = Sip24::new(&key);
            s.write(&data[..split]);
            s.write(&data[split..]);
            assert_eq!(s.finish(), want, "split {split}");
        }
    }
}
